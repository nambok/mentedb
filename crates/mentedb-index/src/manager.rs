//! Composite index manager that owns and coordinates all index types.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mentedb_core::MemoryNode;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};

use crate::bitmap::BitmapIndex;
use crate::bm25::Bm25Index;
use crate::hnsw::{HnswConfig, HnswIndex};
use crate::passages::PassageIndex;
use crate::salience::SalienceIndex;
use crate::temporal::TemporalIndex;

/// Canonical browse string for a memory type: the lowercased debug name with
/// `antipattern` normalized to `anti_pattern`. Kept identical to the platform's
/// `type_str` and the engine's scope-count type name so an index lookup returns
/// exactly the set a per-node type filter would.
pub fn type_name(t: MemoryType) -> String {
    format!("{t:?}")
        .to_lowercase()
        .replace("antipattern", "anti_pattern")
}

/// Reserved bitmap key for a memory type. The NUL prefix cannot occur in a user
/// tag, so these keys never collide with tags and never surface in tag listings.
pub fn type_index_key(t: MemoryType) -> String {
    format!("\0type:{}", type_name(t))
}

/// Reserved bitmap key for a memory type given its already-canonical string,
/// so callers holding the browse string (not the enum) build the same key.
pub fn type_index_key_str(type_name: &str) -> String {
    format!("\0type:{type_name}")
}

/// Reserved bitmap key for an owner user.
pub fn user_index_key(user: UserId) -> String {
    format!("\0user:{user}")
}

/// Reserved bitmap key for an owner agent.
pub fn agent_index_key(agent: AgentId) -> String {
    format!("\0agent:{agent}")
}

/// Reserved bitmap key for a provenance session id.
pub fn session_index_key(session_id: &str) -> String {
    format!("\0session:{session_id}")
}

/// Reserved bitmap key for a provenance source kind, given its stored name
/// (see `SourceKind::as_str`).
pub fn source_index_key(source: &str) -> String {
    format!("\0source:{source}")
}

/// How the hybrid-search legs (vector, keyword) are fused into one relevance
/// score in `[0, 1]`.
#[derive(Debug, Clone)]
pub struct FusionConfig {
    /// When true (the default), fuse the legs by score magnitude: a clearly
    /// closer vector or a clearly better keyword match keeps its lead. When
    /// false, use rank only Reciprocal Rank Fusion, which reduces a 0.95 and a
    /// 0.55 cosine to neighbouring ranks.
    pub magnitude_aware: bool,
    /// Weight on the vector similarity leg (magnitude aware path).
    pub w_vector: f32,
    /// Weight on the BM25 keyword leg (magnitude aware path).
    pub w_bm25: f32,
    /// Weight on the salience recorded at index time. Zero by default: the
    /// engine applies salience once, at recall, as a bounded tie breaker
    /// computed from the memory's current state.
    pub w_salience: f32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            magnitude_aware: true,
            w_vector: 1.0,
            w_bm25: 1.0,
            w_salience: 0.0,
        }
    }
}

/// What counts as a full step from the best vector match to the worst, in
/// cosine, on the magnitude aware path. The step is the spread of the matches
/// found, held between these limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimilaritySpread {
    /// Keeps a pool of nearly equal matches from being stretched until noise
    /// looks like a decisive gap.
    pub min: f32,
    /// Keeps one far away candidate from squeezing the differences between
    /// the good ones.
    pub max: f32,
}

impl Default for SimilaritySpread {
    fn default() -> Self {
        Self { min: 0.2, max: 0.5 }
    }
}

/// Fraction of the ideal keyword score (every query term present once in a
/// document of average length) below which the best keyword match is not
/// treated as a full match.
const KEYWORD_FULL_MATCH_SHARE: f32 = 0.5;

/// Largest filtered candidate set scanned directly instead of filtered out of
/// a global search.
const PREFILTER_MAX_CANDIDATES: usize = 500_000;

/// Rank constant of Reciprocal Rank Fusion.
const RRF_K: f32 = 60.0;

/// Spread of cosines between unrelated texts when nothing was measured.
const DEFAULT_COSINE_NOISE: f32 = 0.08;

/// One ranked candidate, with the parts of its relevance kept separate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankedHit {
    /// The memory.
    pub id: MemoryId,
    /// Fused relevance in `[0, 1]`, comparable only within one search.
    pub relevance: f32,
    /// True cosine similarity to the query vector, whichever leg found the
    /// memory. `None` when the memory has no vector of the query's dimension.
    pub similarity: Option<f32>,
}

/// The scale one search normalized its candidates by, so a memory outside the
/// candidate pool can be scored on the same scale.
#[derive(Debug, Clone, Copy, Default)]
pub struct RankScale {
    best_similarity: Option<f32>,
    similarity_spread: f32,
    keyword_full: f32,
}

impl RankScale {
    /// The share of the best similarity that a full step of relevance stands
    /// for. `1 - share * (1 - relevance)` turns a relevance, which has no true
    /// zero, into a fraction of the best match, so it can be multiplied.
    pub fn spread_share(&self) -> f32 {
        match self.best_similarity {
            Some(best) if best > self.similarity_spread => self.similarity_spread / best,
            _ => 1.0,
        }
    }
}

/// The result of [`IndexManager::ranked_search`].
#[derive(Debug, Clone, Default)]
pub struct RankedSearch {
    /// Candidates, most relevant first.
    pub hits: Vec<RankedHit>,
    /// The normalization scale of this search.
    pub scale: RankScale,
    /// Whether more candidates may exist than were returned.
    pub saturated: bool,
}

/// Configuration for the composite index manager.
#[derive(Default)]
pub struct IndexManagerConfig {
    /// HNSW configuration parameters.
    pub hnsw: HnswConfig,
    /// Hybrid-search fusion strategy.
    pub fusion: FusionConfig,
}

/// Owns all index types and provides unified indexing and hybrid search.
pub struct IndexManager {
    /// Vector similarity index.
    pub hnsw: HnswIndex,
    /// Extra vectors of long memories.
    pub passages: PassageIndex,
    /// BM25 full-text index for keyword search.
    pub bm25: Bm25Index,
    /// Tag and attribute bitmap index.
    pub bitmap: BitmapIndex,
    /// Timestamp range index.
    pub temporal: TemporalIndex,
    /// Importance score index.
    pub salience: SalienceIndex,
    /// Hybrid-search fusion strategy.
    fusion: FusionConfig,
    /// Limits of the vector leg's scale.
    spread: SimilaritySpread,
    /// See [`IndexManager::passages_outdated`].
    passages_outdated: bool,
    /// See [`IndexManager::set_cosine_noise`].
    cosine_noise: f32,
}

impl IndexManager {
    /// Create a new index manager with the given configuration.
    pub fn new(config: IndexManagerConfig) -> Self {
        Self {
            hnsw: HnswIndex::new(config.hnsw),
            passages: PassageIndex::default(),
            bm25: Bm25Index::new(),
            bitmap: BitmapIndex::new(),
            temporal: TemporalIndex::new(),
            salience: SalienceIndex::new(),
            fusion: config.fusion,
            spread: SimilaritySpread::default(),
            passages_outdated: false,
            cosine_noise: DEFAULT_COSINE_NOISE,
        }
    }

    /// Set the standard deviation of cosines between unrelated texts for the
    /// embedder in use. A memory with many passages has as many chances to
    /// look similar, and this is what those chances are worth.
    pub fn set_cosine_noise(&mut self, std_dev: f32) {
        self.cosine_noise = std_dev.max(0.0);
    }

    /// True when the saved passage vectors did not belong to the saved main
    /// vectors and were left out: the write was cut short, or an older release
    /// changed the database in between. Fill them in from the stored records.
    pub fn passages_outdated(&self) -> bool {
        self.passages_outdated
    }

    /// Set the limits of the vector leg's scale (see [`SimilaritySpread`]).
    pub fn set_similarity_spread(&mut self, spread: SimilaritySpread) {
        self.spread = spread;
    }

    /// Set the hybrid-search fusion strategy after `load` or `default`, so a
    /// host can choose it from its own config without a rebuild.
    pub fn set_fusion(&mut self, fusion: FusionConfig) {
        self.fusion = fusion;
    }

    /// Save all indexes to the given directory (bincode format).
    pub fn save(&self, dir: &Path) -> MenteResult<()> {
        std::fs::create_dir_all(dir)?;
        let vectors = self.hnsw.serialize()?;
        // Passages first: cut short in between, the two do not match and the
        // next open rebuilds the passages.
        let passages = dir.join("passages.bin");
        if !self.passages.is_empty() || passages.exists() {
            self.passages.save(&passages, stamp(&vectors))?;
        }
        crate::write_atomic(&dir.join("hnsw.bin"), &vectors)?;
        self.bm25.save(&dir.join("bm25.bin"))?;
        self.bitmap.save(&dir.join("bitmap.bin"))?;
        self.temporal.save(&dir.join("temporal.bin"))?;
        self.salience.save(&dir.join("salience.bin"))?;
        Ok(())
    }

    /// Mark the passage vectors saved in `dir` as outdated until the next
    /// [`Self::save`], so that a crash in between rebuilds them.
    pub fn outdate_saved_passages(&self, dir: &Path) -> MenteResult<()> {
        std::fs::create_dir_all(dir)?;
        PassageIndex::default().save(&dir.join("passages.bin"), [0; 32])
    }

    /// Load all indexes from the given directory. Tries `.bin` first, falls back to `.json`.
    pub fn load(dir: &Path) -> MenteResult<Self> {
        let hnsw_path = Self::resolve_path(dir, "hnsw");
        let ef_search = HnswConfig::default().ef_search;
        let vectors = std::fs::read(&hnsw_path)?;
        let hnsw = HnswIndex::deserialize(&vectors, ef_search)?;
        let saved = dir.join("passages.bin");
        let passages = saved
            .exists()
            .then(|| PassageIndex::load(&saved, stamp(&vectors), ef_search));
        let passages_outdated = matches!(passages, Some(None));
        let passages = passages.flatten().unwrap_or_default();

        let bm25_bin = dir.join("bm25.bin");
        let bm25_json = dir.join("bm25.json");
        let bm25 = if bm25_bin.exists() {
            Bm25Index::load(&bm25_bin)?
        } else if bm25_json.exists() {
            Bm25Index::load(&bm25_json)?
        } else {
            Bm25Index::new()
        };

        let bitmap = BitmapIndex::load(&Self::resolve_path(dir, "bitmap"))?;
        let temporal = TemporalIndex::load(&Self::resolve_path(dir, "temporal"))?;
        let salience = SalienceIndex::load(&Self::resolve_path(dir, "salience"))?;
        Ok(Self {
            hnsw,
            passages,
            passages_outdated,
            cosine_noise: DEFAULT_COSINE_NOISE,
            bm25,
            bitmap,
            temporal,
            salience,
            fusion: FusionConfig::default(),
            spread: SimilaritySpread::default(),
        })
    }

    /// Resolve index file path: prefer `.bin`, fall back to `.json`.
    fn resolve_path(dir: &Path, name: &str) -> std::path::PathBuf {
        let bin = dir.join(format!("{name}.bin"));
        if bin.exists() {
            bin
        } else {
            dir.join(format!("{name}.json"))
        }
    }

    /// Replace a memory's bitmap entries (its tags plus the reserved type,
    /// user and agent keys) with its current state. Used on its own when only
    /// the tags of a stored memory change.
    pub fn reindex_tags(&self, node: &MemoryNode) {
        self.bitmap.remove_all(node.id);
        for tag in &node.tags {
            self.bitmap.add_tag(node.id, tag);
        }
        // Structured-browse dimensions (memory type, owner user, owner agent) are
        // indexed as reserved bitmap keys so the dashboard can narrow by them in
        // O(matches), the same way it narrows by a tag, instead of scanning every
        // memory. The NUL prefix keeps them from ever colliding with a user tag
        // and out of every tag-enumeration path (none of which use a NUL prefix).
        // remove_all above clears these too, so a re-index reflects current state.
        self.bitmap
            .add_tag(node.id, &type_index_key(node.memory_type));
        self.bitmap.add_tag(node.id, &user_index_key(node.user_id));
        self.bitmap
            .add_tag(node.id, &agent_index_key(node.agent_id));
        // Provenance (session and source kind) the same way, so a session's
        // memories are found, listed and erased in O(matches). A memory
        // written before provenance existed carries neither key.
        if let Some(p) = &node.provenance {
            if let Some(session) = &p.session_id {
                self.bitmap.add_tag(node.id, &session_index_key(session));
            }
            self.bitmap
                .add_tag(node.id, &source_index_key(p.source.as_str()));
        }
    }

    /// Index a memory node across all indexes.
    ///
    /// Indexing an id that is already indexed replaces its entries with the
    /// node's current state, so a re store after an edit, a re embed, or a
    /// store after a forget all leave the memory findable by its new vector.
    pub fn index_memory(&self, node: &MemoryNode) {
        // Vector index. Upsert, not insert: callers re index live ids on
        // purpose (edits, re embedding), and a plain insert would reject them
        // with a duplicate id error and keep the stale vector.
        if !node.embedding.is_empty() {
            self.hnsw.upsert(node.id, &node.embedding);
        }
        self.index_passages(node);

        // BM25 full-text index, over the context-prefixed text so contextual
        // retrieval also matches the caller's situating blurb.
        let indexed = node.indexed_text();
        if !indexed.is_empty() {
            self.bm25.insert(node.id, &indexed);
        }

        // Tag bitmap index. Clear this id's existing tags first, so a re-index
        // after an edit (e.g. un-pinning, which removes scope:always and re-stores
        // the node) reflects the node's CURRENT tags exactly, not the union across
        // every stored version. Without this, a removed tag lingers in the index
        // and over-counts on query_tag. Harmless no-op on a first insert.
        self.reindex_tags(node);

        // Temporal index
        self.temporal.insert(node.id, node.created_at);

        // Salience index
        self.salience.insert(node.id, node.salience);
    }

    /// Index the passage vectors a memory's record carries, replacing any
    /// indexed before.
    pub fn index_passages(&self, node: &MemoryNode) {
        match &node.passages {
            Some(p) => self.passages.set(node.id, &p.vectors()),
            None => self.passages.remove(node.id),
        }
    }

    /// True when the memory's vector is indexed and live.
    pub fn contains_vector(&self, id: MemoryId) -> bool {
        self.hnsw.contains(id)
    }

    /// All live vector indexed memory ids.
    pub fn vector_ids(&self) -> Vec<MemoryId> {
        self.hnsw.ids()
    }

    /// Tombstone a vector whose backing page no longer exists; used by open
    /// time reconciliation when a snapshot is newer than the last forget.
    pub fn remove_vector_only(&self, id: MemoryId) {
        let _ = self.hnsw.remove(id);
        self.passages.remove(id);
        self.bm25.remove(id);
    }

    /// Remove a memory from all indexes.
    pub fn remove_memory(&self, id: MemoryId, node: &MemoryNode) {
        let _ = self.hnsw.remove(id);
        self.passages.remove(id);
        self.bm25.remove(id);
        self.bitmap.remove_all(id);
        self.temporal.remove(id, node.created_at);
        self.salience.remove(id, node.salience);
    }

    /// [`Self::erase_memory`] for an id whose memory is no longer stored, so
    /// its creation time and salience are unknown: every entry for the id
    /// goes, found by id.
    pub fn erase_orphan(&self, id: MemoryId, erasing: &HashSet<MemoryId>) -> usize {
        let scrubbed = self.hnsw.erase_among(id, erasing) + self.passages.erase(id, erasing);
        self.bm25.remove(id);
        self.bitmap.erase(id);
        self.temporal.remove_by_id(id);
        if let Some(s) = self.salience.get_salience(id) {
            self.salience.remove(id, s);
        }
        scrubbed
    }

    /// Remove a memory from all indexes and overwrite what they kept of it:
    /// every HNSW vector stored for the id (see [`HnswIndex::erase`]), its
    /// BM25 postings, and tags no other memory carries. `erasing` is everything
    /// the same erase removes (see [`HnswIndex::erase_among`]). Returns the
    /// HNSW nodes whose vector was overwritten.
    pub fn erase_memory(
        &self,
        id: MemoryId,
        node: &MemoryNode,
        erasing: &HashSet<MemoryId>,
    ) -> usize {
        let scrubbed = self.hnsw.erase_among(id, erasing) + self.passages.erase(id, erasing);
        self.bm25.remove(id);
        self.bitmap.erase(id);
        self.temporal.remove(id, node.created_at);
        self.temporal.remove_by_id(id);
        // The indexed salience can trail the stored node's; remove by the
        // indexed value so no entry is left behind.
        let indexed = self.salience.get_salience(id).unwrap_or(node.salience);
        self.salience.remove(id, indexed);
        scrubbed
    }

    /// Hybrid search combining vector similarity, BM25 keyword matching,
    /// tag filtering, time range, and salience.
    ///
    /// Strategy:
    /// 1. Vector search (HNSW) for top candidates
    /// 2. BM25 keyword search for top candidates
    /// 3. Filter by tags and time range
    /// 4. Fuse into one relevance score (see [`FusionConfig`])
    /// 5. Return top k results
    pub fn hybrid_search(
        &self,
        query_embedding: &[f32],
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
        k: usize,
    ) -> Vec<(MemoryId, f32)> {
        self.hybrid_search_with_query(query_embedding, None, tags, time_range, k)
    }

    /// Hybrid search with an optional text query for BM25 matching.
    ///
    /// When `query_text` is provided, BM25 results are merged with vector
    /// results (see [`FusionConfig`]). When None, behaves like vector-only search.
    pub fn hybrid_search_with_query(
        &self,
        query_embedding: &[f32],
        query_text: Option<&str>,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
        k: usize,
    ) -> Vec<(MemoryId, f32)> {
        self.hybrid_search_with_query_mode(query_embedding, query_text, tags, false, time_range, k)
    }

    /// Hybrid search with configurable tag mode (AND vs OR).
    pub fn hybrid_search_with_query_mode(
        &self,
        query_embedding: &[f32],
        query_text: Option<&str>,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        k: usize,
    ) -> Vec<(MemoryId, f32)> {
        self.hybrid_search_restricted(
            query_embedding,
            query_text,
            tags,
            tags_or,
            time_range,
            None,
            k,
        )
    }

    /// [`Self::hybrid_search_with_query_mode`] limited to the ids in
    /// `restrict` as well (when set), intersected with the tag and time
    /// filters before the search, so a narrow restriction (one session's
    /// memories) is searched directly instead of filtered out of a global
    /// top k.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_search_restricted(
        &self,
        query_embedding: &[f32],
        query_text: Option<&str>,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        restrict: Option<&HashSet<MemoryId>>,
        k: usize,
    ) -> Vec<(MemoryId, f32)> {
        self.ranked_search(
            query_embedding,
            query_text,
            tags,
            tags_or,
            time_range,
            restrict,
            k,
        )
        .hits
        .into_iter()
        .map(|h| (h.id, h.relevance))
        .collect()
    }

    /// [`Self::hybrid_search_restricted`], keeping each candidate's true
    /// cosine similarity next to its fused relevance.
    #[allow(clippy::too_many_arguments)]
    pub fn ranked_search(
        &self,
        query_embedding: &[f32],
        query_text: Option<&str>,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        restrict: Option<&HashSet<MemoryId>>,
        k: usize,
    ) -> RankedSearch {
        if k == 0 {
            return RankedSearch::default();
        }

        // Combine the tag, time and caller restrictions into one candidate set.
        let mut candidate_set: Option<HashSet<MemoryId>> = tags.map(|t| {
            if t.is_empty() {
                HashSet::new()
            } else if tags_or {
                self.bitmap.query_tags_or(t).into_iter().collect()
            } else {
                self.bitmap.query_tags_and(t).into_iter().collect()
            }
        });
        if let Some((start, end)) = time_range {
            let in_range = self.temporal.range(start, end);
            candidate_set = Some(match candidate_set {
                Some(cs) => in_range.into_iter().filter(|id| cs.contains(id)).collect(),
                None => in_range.into_iter().collect(),
            });
        }
        if let Some(r) = restrict {
            candidate_set = Some(match candidate_set {
                Some(cs) => cs.intersection(r).copied().collect(),
                None => r.clone(),
            });
        }
        if candidate_set.as_ref().is_some_and(HashSet::is_empty) {
            return RankedSearch::default();
        }

        // A filtered search of manageable size scans its candidates directly,
        // so a narrow filter is never lost behind a global top k. A larger one
        // searches globally and drops what the filter excludes.
        let scan = candidate_set
            .as_ref()
            .filter(|cs| cs.len() <= PREFILTER_MAX_CANDIDATES);
        let fetch_k = k.saturating_mul(4);
        let text = query_text.filter(|_| !self.bm25.is_empty());
        let (mut vector_leg, mut keyword_leg) = match scan {
            Some(cs) => (
                closest(
                    self.hnsw.search_filtered(query_embedding, cs, fetch_k),
                    self.passages.search(query_embedding, fetch_k, Some(cs)),
                    fetch_k,
                ),
                text.map(|qt| self.bm25.search_filtered(qt, fetch_k, cs))
                    .unwrap_or_default(),
            ),
            None => (
                closest(
                    self.hnsw.search(query_embedding, fetch_k),
                    self.passages.search(query_embedding, fetch_k, None),
                    fetch_k,
                ),
                text.map(|qt| self.bm25.search(qt, fetch_k))
                    .unwrap_or_default(),
            ),
        };
        let mut saturated = vector_leg.len() >= fetch_k || keyword_leg.len() >= fetch_k;
        if scan.is_none()
            && let Some(cs) = &candidate_set
        {
            vector_leg.retain(|(id, _)| cs.contains(id));
            keyword_leg.retain(|(id, _)| cs.contains(id));
        }
        if vector_leg.is_empty() && keyword_leg.is_empty() {
            return RankedSearch {
                saturated,
                ..Default::default()
            };
        }

        let mut seen: HashSet<MemoryId> = HashSet::with_capacity(vector_leg.len());
        let ids: Vec<MemoryId> = vector_leg
            .iter()
            .chain(keyword_leg.iter())
            .map(|(id, _)| *id)
            .filter(|id| seen.insert(*id))
            .collect();
        let similarity = self.similarities(query_embedding, &ids);
        let keyword: HashMap<MemoryId, f32> = keyword_leg.iter().copied().collect();
        let fair = self.fair_similarities(query_embedding, &ids, &similarity);
        let scale = self.scale_of(&vector_leg, &fair, &keyword_leg, text);

        let mut hits: Vec<RankedHit> = if self.fusion.magnitude_aware {
            ids.iter()
                .map(|id| self.rank_one(*id, &scale, &similarity, &fair, &keyword))
                .collect()
        } else {
            let legs = [&vector_leg, &keyword_leg];
            let active = legs.iter().filter(|l| !l.is_empty()).count() as f32;
            let mut rrf: HashMap<MemoryId, f32> = HashMap::with_capacity(ids.len());
            for leg in legs {
                for (rank, (id, _)) in leg.iter().enumerate() {
                    *rrf.entry(*id).or_insert(0.0) += RRF_K / (RRF_K + rank as f32);
                }
            }
            ids.iter()
                .map(|id| RankedHit {
                    id: *id,
                    relevance: self.with_salience(*id, rrf.get(id).map_or(0.0, |r| r / active)),
                    similarity: similarity.get(id).copied(),
                })
                .collect()
        };
        // Equal scores fall back to the id, so one query always gives one order.
        hits.sort_unstable_by(|a, b| {
            b.relevance
                .total_cmp(&a.relevance)
                .then_with(|| b.id.cmp(&a.id))
        });
        saturated |= hits.len() > k;
        hits.truncate(k);
        RankedSearch {
            hits,
            scale,
            saturated,
        }
    }

    /// Score `ids` for the same query on the scale of an earlier search, for
    /// candidates that search did not return itself.
    pub fn rank_ids(
        &self,
        query_embedding: &[f32],
        query_text: Option<&str>,
        ids: &[MemoryId],
        scale: &RankScale,
    ) -> Vec<RankedHit> {
        if ids.is_empty() {
            return Vec::new();
        }
        let similarity = self.similarities(query_embedding, ids);
        let fair = self.fair_similarities(query_embedding, ids, &similarity);
        let keyword: HashMap<MemoryId, f32> = match query_text {
            Some(qt) if scale.keyword_full > 0.0 => {
                let set: HashSet<MemoryId> = ids.iter().copied().collect();
                self.bm25
                    .search_filtered(qt, ids.len(), &set)
                    .into_iter()
                    .collect()
            }
            _ => HashMap::new(),
        };
        ids.iter()
            .map(|id| self.rank_one(*id, scale, &similarity, &fair, &keyword))
            .collect()
    }

    /// True cosine between the query and the closest part of each memory.
    fn similarities(&self, query: &[f32], ids: &[MemoryId]) -> HashMap<MemoryId, f32> {
        let mut best = self.hnsw.similarities(query, ids);
        self.passages.raise(query, ids, &mut best);
        best
    }

    /// The similarities to rank by. A memory of ten passages is compared with
    /// the query ten times, so by luck alone its best is higher than that of a
    /// short memory. That much is taken off, but never below what the vector
    /// of the whole text gives.
    fn fair_similarities(
        &self,
        query: &[f32],
        ids: &[MemoryId],
        best: &HashMap<MemoryId, f32>,
    ) -> HashMap<MemoryId, f32> {
        let mut fair = best.clone();
        if self.passages.is_empty() {
            return fair;
        }
        let whole = self.hnsw.similarities(query, ids);
        for (id, s) in &mut fair {
            let luck = crate::stats::lift_of_best(self.passages.count(*id)) as f32;
            let lowered = *s - luck * self.cosine_noise;
            *s = whole.get(id).map_or(lowered, |w| w.max(lowered));
        }
        fair
    }

    fn scale_of(
        &self,
        vector_leg: &[(MemoryId, f32)],
        similarity: &HashMap<MemoryId, f32>,
        keyword_leg: &[(MemoryId, f32)],
        text: Option<&str>,
    ) -> RankScale {
        let mut best: Option<f32> = None;
        let mut worst = f32::INFINITY;
        for s in vector_leg.iter().filter_map(|(id, _)| similarity.get(id)) {
            best = Some(best.map_or(*s, |b| b.max(*s)));
            worst = worst.min(*s);
        }
        let low = self.spread.min.max(f32::EPSILON);
        let high = self.spread.max.max(low);
        let keyword_best = keyword_leg.iter().map(|(_, s)| *s).fold(0.0f32, f32::max);
        let keyword_full = match text {
            Some(qt) if keyword_best > 0.0 => {
                keyword_best.max(KEYWORD_FULL_MATCH_SHARE * self.bm25.ideal_score(qt))
            }
            _ => 0.0,
        };
        RankScale {
            best_similarity: best,
            similarity_spread: best.map_or(low, |b| (b - worst).clamp(low, high)),
            keyword_full,
        }
    }

    fn rank_one(
        &self,
        id: MemoryId,
        scale: &RankScale,
        similarity: &HashMap<MemoryId, f32>,
        fair: &HashMap<MemoryId, f32>,
        keyword: &HashMap<MemoryId, f32>,
    ) -> RankedHit {
        let sim = fair.get(&id).copied();
        let mut sum = 0.0;
        let mut weight = 0.0;
        if let Some(best) = scale.best_similarity {
            weight += self.fusion.w_vector;
            sum += self.fusion.w_vector
                * sim.map_or(0.0, |s| {
                    (1.0 - (best - s) / scale.similarity_spread).clamp(0.0, 1.0)
                });
        }
        if scale.keyword_full > 0.0 {
            weight += self.fusion.w_bm25;
            let score = keyword.get(&id).copied().unwrap_or(0.0);
            sum += self.fusion.w_bm25 * (score / scale.keyword_full).clamp(0.0, 1.0);
        }
        let relevance = if weight > 0.0 { sum / weight } else { 0.0 };
        RankedHit {
            id,
            relevance: self.with_salience(id, relevance),
            similarity: similarity.get(&id).copied(),
        }
    }

    /// Blend in the salience recorded at index time when a host asked for it.
    fn with_salience(&self, id: MemoryId, relevance: f32) -> f32 {
        let w = self.fusion.w_salience.max(0.0);
        if w == 0.0 {
            return relevance;
        }
        let salience = self.salience.get_salience(id).unwrap_or(0.5);
        (relevance + w * salience) / (1.0 + w)
    }
}

/// Merge two lists of `(memory, distance)`, keeping each memory once at its
/// smaller distance, nearest first.
fn closest(
    whole: Vec<(MemoryId, f32)>,
    parts: Vec<(MemoryId, f32)>,
    k: usize,
) -> Vec<(MemoryId, f32)> {
    if parts.is_empty() {
        return whole;
    }
    let mut all = whole;
    all.extend(parts);
    all.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut seen = HashSet::with_capacity(all.len());
    all.retain(|(id, _)| seen.insert(*id));
    all.truncate(k);
    all
}

/// Identifies one saved `hnsw.bin`.
fn stamp(vectors: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(vectors).into()
}

impl Default for IndexManager {
    fn default() -> Self {
        Self::new(IndexManagerConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mentedb_core::memory::MemoryType;
    use mentedb_core::types::AgentId;

    fn make_node(
        embedding: Vec<f32>,
        tags: Vec<String>,
        salience: f32,
        created_at: u64,
    ) -> MemoryNode {
        let mut node = MemoryNode::new(
            AgentId::new(),
            MemoryType::Episodic,
            "test".into(),
            embedding,
        );
        node.tags = tags;
        node.salience = salience;
        node.created_at = created_at;
        node
    }

    #[test]
    fn test_index_and_search() {
        let mgr = IndexManager::default();
        let node = make_node(vec![1.0, 0.0, 0.0, 0.0], vec!["test".into()], 0.8, 1000);
        mgr.index_memory(&node);

        let results = mgr.hybrid_search(&[1.0, 0.0, 0.0, 0.0], None, None, 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, node.id);
    }

    #[test]
    fn test_tag_filter() {
        let mgr = IndexManager::default();
        let a = make_node(vec![1.0, 0.0, 0.0, 0.0], vec!["alpha".into()], 0.8, 1000);
        let b = make_node(vec![0.9, 0.1, 0.0, 0.0], vec!["beta".into()], 0.8, 1000);
        mgr.index_memory(&a);
        mgr.index_memory(&b);

        let results = mgr.hybrid_search(&[1.0, 0.0, 0.0, 0.0], Some(&["alpha"]), None, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, a.id);
    }

    #[test]
    fn test_time_filter() {
        let mgr = IndexManager::default();
        let a = make_node(vec![1.0, 0.0, 0.0, 0.0], vec![], 0.8, 100);
        let b = make_node(vec![0.9, 0.1, 0.0, 0.0], vec![], 0.8, 500);
        mgr.index_memory(&a);
        mgr.index_memory(&b);

        let results = mgr.hybrid_search(&[1.0, 0.0, 0.0, 0.0], None, Some((400, 600)), 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, b.id);
    }

    #[test]
    fn test_remove_memory() {
        let mgr = IndexManager::default();
        let node = make_node(vec![1.0, 0.0, 0.0, 0.0], vec!["t".into()], 0.5, 100);
        let id = node.id;
        mgr.index_memory(&node);
        mgr.remove_memory(id, &node);

        let results = mgr.hybrid_search(&[1.0, 0.0, 0.0, 0.0], None, None, 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_empty_search() {
        let mgr = IndexManager::default();
        let results = mgr.hybrid_search(&[1.0, 0.0], None, None, 5);
        assert!(results.is_empty());
    }

    fn magnitude_aware_manager() -> IndexManager {
        IndexManager::new(IndexManagerConfig {
            hnsw: HnswConfig::default(),
            fusion: FusionConfig {
                magnitude_aware: true,
                ..Default::default()
            },
        })
    }

    fn rank_only_manager() -> IndexManager {
        IndexManager::new(IndexManagerConfig {
            hnsw: HnswConfig::default(),
            fusion: FusionConfig {
                magnitude_aware: false,
                ..Default::default()
            },
        })
    }

    // Both nodes are unit vectors, so the cosine to the query is the first
    // component: 0.95 (strong) against 0.55 (weak but salient).
    #[test]
    fn stronger_match_stays_above_a_salient_weaker_one() {
        let query = [1.0f32, 0.0];
        let strong = make_node(vec![0.95, 0.312_25], vec![], 0.0, 100);
        let weak = make_node(vec![0.55, 0.835_16], vec![], 1.0, 100);
        for mgr in [
            IndexManager::default(),
            magnitude_aware_manager(),
            rank_only_manager(),
        ] {
            mgr.index_memory(&strong);
            mgr.index_memory(&weak);
            let r = mgr.hybrid_search(&query, None, None, 10);
            assert_eq!(r.len(), 2);
            assert_eq!(r[0].0, strong.id);
        }
    }

    // A host may still ask for salience at the index, and set_fusion applies
    // to an already loaded manager.
    #[test]
    fn set_fusion_changes_the_ranking() {
        let query = [1.0f32, 0.0];
        let strong = make_node(vec![0.95, 0.312_25], vec![], 0.0, 100);
        let weak = make_node(vec![0.9, 0.435_89], vec![], 1.0, 100);
        let mut mgr = IndexManager::default();
        mgr.index_memory(&strong);
        mgr.index_memory(&weak);
        assert_eq!(mgr.hybrid_search(&query, None, None, 10)[0].0, strong.id);
        mgr.set_fusion(FusionConfig {
            w_salience: 5.0,
            ..Default::default()
        });
        assert_eq!(mgr.hybrid_search(&query, None, None, 10)[0].0, weak.id);
    }

    #[test]
    fn ranked_search_reports_the_true_cosine_of_every_hit() {
        let mgr = IndexManager::default();
        let near = make_node(vec![0.8, 0.6], vec![], 0.5, 1);
        let mut worded = make_node(vec![0.0, 1.0], vec![], 0.5, 2);
        worded.content = "quarterly revenue".into();
        mgr.index_memory(&near);
        mgr.index_memory(&worded);
        let out = mgr.ranked_search(
            &[1.0, 0.0],
            Some("quarterly revenue"),
            None,
            false,
            None,
            None,
            10,
        );
        let sim = |id| {
            out.hits
                .iter()
                .find(|h| h.id == id)
                .and_then(|h| h.similarity)
        };
        assert!((sim(near.id).unwrap() - 0.8).abs() < 1e-5);
        assert!(sim(worded.id).unwrap().abs() < 1e-5);
        let again = mgr.rank_ids(
            &[1.0, 0.0],
            Some("quarterly revenue"),
            &[near.id, worded.id],
            &out.scale,
        );
        for h in again {
            assert!(out.hits.contains(&h), "same scale, same score: {h:?}");
        }
    }

    // Candidates a hair apart must not be stretched to opposite ends.
    #[test]
    fn near_equal_matches_stay_near_equal() {
        let mgr = IndexManager::default();
        let a = make_node(vec![0.90, (1.0f32 - 0.81).sqrt()], vec![], 0.5, 1);
        let b = make_node(vec![0.89, (1.0f32 - 0.7921).sqrt()], vec![], 0.5, 2);
        mgr.index_memory(&a);
        mgr.index_memory(&b);
        let r = mgr.hybrid_search(&[1.0, 0.0], None, None, 10);
        assert_eq!(r[0].0, a.id);
        assert!(r[0].1 - r[1].1 < 0.06, "gap {}", r[0].1 - r[1].1);
    }

    // The refactor pulled the tag/time filter into a shared closure used by both
    // paths. Prove the magnitude-aware path still filters exactly like v1 does.
    #[test]
    fn magnitude_aware_respects_tag_and_time_filters() {
        let by_tag = magnitude_aware_manager();
        let a = make_node(vec![1.0, 0.0, 0.0, 0.0], vec!["alpha".into()], 0.8, 1000);
        let b = make_node(vec![0.9, 0.1, 0.0, 0.0], vec!["beta".into()], 0.8, 1000);
        by_tag.index_memory(&a);
        by_tag.index_memory(&b);
        let tagged = by_tag.hybrid_search(&[1.0, 0.0, 0.0, 0.0], Some(&["alpha"]), None, 10);
        assert_eq!(tagged.len(), 1);
        assert_eq!(tagged[0].0, a.id);

        let by_time = magnitude_aware_manager();
        let c = make_node(vec![1.0, 0.0, 0.0, 0.0], vec![], 0.8, 100);
        let d = make_node(vec![0.9, 0.1, 0.0, 0.0], vec![], 0.8, 500);
        by_time.index_memory(&c);
        by_time.index_memory(&d);
        let ranged = by_time.hybrid_search(&[1.0, 0.0, 0.0, 0.0], None, Some((400, 600)), 10);
        assert_eq!(ranged.len(), 1);
        assert_eq!(ranged[0].0, d.id);
    }

    // A keyword-only hit still surfaces under the magnitude path.
    #[test]
    fn magnitude_aware_matches_keyword_only_hits() {
        let mgr = magnitude_aware_manager();
        let mut hit = make_node(vec![0.0, 1.0, 0.0, 0.0], vec![], 0.5, 1);
        hit.content = "quarterly revenue projection".into();
        let mut other = make_node(vec![1.0, 0.0, 0.0, 0.0], vec![], 0.5, 2);
        other.content = "unrelated note".into();
        mgr.index_memory(&hit);
        mgr.index_memory(&other);

        // Query vector points at `other`, but the text only matches `hit`.
        let results = mgr.hybrid_search_with_query(
            &[1.0, 0.0, 0.0, 0.0],
            Some("quarterly revenue"),
            None,
            None,
            10,
        );
        assert!(
            results.iter().any(|(id, _)| *id == hit.id),
            "keyword-only match must survive magnitude-aware fusion"
        );
    }

    #[test]
    fn many_passages_do_not_win_by_luck_but_a_real_match_does() {
        let mut m = IndexManager::default();
        m.set_cosine_noise(0.1);
        let whole = |c: f32| vec![c, (1.0 - c * c).sqrt(), 0.0];
        let mut long = make_node(whole(0.1), vec![], 0.5, 1000);
        let short = MemoryNode {
            id: MemoryId::new(),
            embedding: whole(0.45),
            ..long.clone()
        };
        let q = [1.0, 0.0, 0.0];
        let parts = |best: f32| {
            let mut v = vec![whole(0.0); 9];
            v.push(whole(best));
            Some(mentedb_core::Passages::new("x", &v))
        };
        for (best, winner) in [(0.5, short.id), (0.9, long.id)] {
            long.passages = parts(best);
            m.index_memory(&long);
            m.index_memory(&short);
            let hits = m.ranked_search(&q, None, None, false, None, None, 2).hits;
            assert_eq!(hits[0].id, winner, "best passage {best}");
            let sim = hits.iter().find(|h| h.id == long.id).unwrap().similarity;
            assert!(
                (sim.unwrap() - best).abs() < 0.02,
                "true cosine is reported"
            );
        }
    }
}
