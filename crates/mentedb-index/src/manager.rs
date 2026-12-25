//! Composite index manager that owns and coordinates all index types.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mentedb_core::MemoryNode;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};

use crate::bitmap::BitmapIndex;
use crate::bm25::Bm25Index;
use crate::bm25::QueryTerms;
use crate::hnsw::{HnswConfig, HnswIndex};
use crate::owners::{OwnerIndex, OwnerView, Scope};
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
    /// Weight on the BM25 keyword leg (magnitude aware path). The keyword part
    /// only reaches 1 when a memory holds every word asked for, so it weighs
    /// more than the vector part, whose best match always does.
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
            w_bm25: 1.5,
            w_salience: 0.0,
        }
    }
}

/// What counts as a full step from the best vector match to the worst, in
/// cosine, on the magnitude aware path. The step follows how far apart the
/// embedder places unrelated texts, held between these limits. It does not
/// follow the matches found: in a large store those lie close together, and
/// small differences between them would decide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimilaritySpread {
    /// Keeps a pool of nearly equal matches from being stretched until noise
    /// looks like a decisive gap.
    pub min: f32,
    /// Keeps the differences between good matches from being squeezed.
    pub max: f32,
}

impl Default for SimilaritySpread {
    fn default() -> Self {
        Self { min: 0.2, max: 0.5 }
    }
}

/// How much less than its share a partial keyword match counts. In a large
/// store some memory always holds one or two of the words by chance.
const KEYWORD_SHARE_POWER: f32 = 1.5;

/// A full step of similarity, in spreads of the cosines of unrelated texts.
const SPREADS_PER_STEP: f32 = 6.0;

/// Largest filtered candidate set scanned directly instead of filtered out of
/// a global search.
const PREFILTER_MAX_CANDIDATES: usize = 500_000;

/// Up to this many vectors are compared one by one, which finds the true
/// nearest. More are searched through the graph, which is approximate. Counts
/// what the caller sees, so what others store never changes the method.
const EXACT_MAX_VECTORS: usize = 5_000;

/// File of the situation vectors, next to `hnsw.bin`.
pub const SITUATIONS_FILE: &str = "situations.bin";

/// Relevance left at the end of the spread. From there to the opposite
/// direction it falls to zero, so matches far behind the best keep their order
/// and never outweigh one that is close.
const TAIL_RELEVANCE: f32 = 0.05;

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

/// What to order the candidates of a search by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SearchOrder {
    /// Vector and keyword matches fused into one relevance.
    #[default]
    Relevance,
    /// The true cosine to the query vector, and nothing else.
    Similarity,
}

/// One search of the index. Build it with [`SearchRequest::new`].
#[derive(Clone, Copy)]
pub struct SearchRequest<'a> {
    /// The query's vector.
    pub embedding: &'a [f32],
    /// The query's text, for the keyword leg.
    pub text: Option<&'a str>,
    /// Only memories with these tags.
    pub tags: Option<&'a [&'a str]>,
    /// Match any of `tags` instead of all of them.
    pub tags_or: bool,
    /// Only memories created in this range.
    pub time_range: Option<(Timestamp, Timestamp)>,
    /// Only these memories.
    pub restrict: Option<&'a HashSet<MemoryId>>,
    /// Who asks. Nothing outside it is returned or influences the ranking.
    pub scope: Scope,
    /// What to order by.
    pub order: SearchOrder,
    /// Most candidates to return.
    pub pool: usize,
}

impl<'a> SearchRequest<'a> {
    /// An unfiltered search for `pool` candidates.
    pub fn new(embedding: &'a [f32], pool: usize) -> Self {
        Self {
            embedding,
            text: None,
            tags: None,
            tags_or: false,
            time_range: None,
            restrict: None,
            scope: Scope::default(),
            order: SearchOrder::Relevance,
            pool,
        }
    }
}

/// What a search measured about one memory, before anything is put on a scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    /// The memory.
    pub id: MemoryId,
    /// True cosine of its closest part.
    pub similarity: Option<f32>,
    /// The cosine to rank by, see `IndexManager::fair_similarities`.
    fair: Option<f32>,
    /// Keyword score.
    keyword: f32,
    /// Rank only fusion of the legs, used when magnitudes are not.
    by_rank: f32,
    /// Whether the vector leg found it.
    near: bool,
}

impl Match {
    /// Rank this match as at least `similarity` close to the query, because
    /// something kept beside the memory is. Its own similarity is unchanged.
    pub fn raise_to(&mut self, similarity: f32) {
        self.fair = Some(self.fair.map_or(similarity, |s| s.max(similarity)));
    }
}

/// The result of [`IndexManager::matches`].
#[derive(Debug, Clone, Default)]
pub struct Matches {
    /// The best candidates, best first.
    pub found: Vec<Match>,
    /// Candidates both legs brought but the pool had no room for. They still
    /// say how far matches spread.
    rest: Vec<Match>,
    /// The query's words, when it has a text.
    pub terms: Option<QueryTerms>,
    /// Whether more candidates may exist than were found.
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
    /// Vectors of the situations memories are for. They have rules of their
    /// own (see [`IndexManager::situations_near`]) and take no part in a
    /// search by meaning.
    pub situations: PassageIndex,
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
    /// Who owns what.
    pub owners: OwnerIndex,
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
            situations: PassageIndex::default(),
            bm25: Bm25Index::new(),
            bitmap: BitmapIndex::new(),
            temporal: TemporalIndex::new(),
            salience: SalienceIndex::new(),
            fusion: config.fusion,
            owners: OwnerIndex::default(),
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

    /// True when the saved passage or situation vectors did not belong to the
    /// saved main vectors: the write was cut short, or an older release changed
    /// the database in between. Some may be missing or out of date, so set them
    /// again from the stored records and call [`Self::keep_parts_of`].
    pub fn passages_outdated(&self) -> bool {
        self.passages_outdated
    }

    /// Drop the passages of every memory not in `passages`, and the situations
    /// of every one not in `situations`.
    pub fn keep_parts_of(&self, passages: &HashSet<MemoryId>, situations: &HashSet<MemoryId>) {
        for (index, keep) in [(&self.passages, passages), (&self.situations, situations)] {
            for owner in index.owners() {
                if !keep.contains(&owner) {
                    index.remove(owner);
                }
            }
        }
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
        let situations = dir.join(SITUATIONS_FILE);
        if !self.situations.is_empty() || situations.exists() {
            self.situations.save(&situations, stamp(&vectors))?;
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
        self.passages.outdate(&dir.join("passages.bin"))
    }

    /// [`Self::outdate_saved_passages`] for the situation vectors.
    pub fn outdate_saved_situations(&self, dir: &Path) -> MenteResult<()> {
        std::fs::create_dir_all(dir)?;
        self.situations.outdate(&dir.join(SITUATIONS_FILE))
    }

    /// Load all indexes from the given directory. Tries `.bin` first, falls back to `.json`.
    pub fn load(dir: &Path) -> MenteResult<Self> {
        let hnsw_path = Self::resolve_path(dir, "hnsw");
        let ef_search = HnswConfig::default().ef_search;
        let vectors = std::fs::read(&hnsw_path)?;
        let hnsw = HnswIndex::deserialize(&vectors, ef_search)?;
        let parts = |name: &str| {
            let saved = dir.join(name);
            saved
                .exists()
                .then(|| PassageIndex::load(&saved, stamp(&vectors), ef_search))
        };
        let (passages, situations) = (parts("passages.bin"), parts(SITUATIONS_FILE));
        let outdated = |part: &Option<Option<(PassageIndex, bool)>>| {
            !matches!(part, None | Some(Some((_, true))))
        };
        let passages_outdated = outdated(&passages) || outdated(&situations);
        let vectors_of = |part: Option<Option<(PassageIndex, bool)>>| {
            part.flatten().map(|(index, _)| index).unwrap_or_default()
        };
        let (passages, situations) = (vectors_of(passages), vectors_of(situations));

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
        let loaded = Self {
            hnsw,
            passages,
            situations,
            passages_outdated,
            cosine_noise: DEFAULT_COSINE_NOISE,
            bm25,
            bitmap,
            temporal,
            salience,
            fusion: FusionConfig::default(),
            owners: OwnerIndex::default(),
            spread: SimilaritySpread::default(),
        };
        loaded.rebuild_owners();
        Ok(loaded)
    }

    /// Read the owner index back from the owner keys of the bitmap index.
    /// Memories without them are left out (see [`Self::reindex_owner`]).
    pub fn rebuild_owners(&self) {
        fn owned<T>(
            bitmap: &BitmapIndex,
            prefix: &str,
            parse: impl Fn(&str) -> Option<T>,
        ) -> Vec<(T, Vec<MemoryId>)> {
            bitmap
                .tags_with_prefix(prefix)
                .into_iter()
                .filter_map(|key| Some((parse(&key[prefix.len()..])?, bitmap.query_tag(&key))))
                .collect()
        }
        let users = owned(&self.bitmap, "\0user:", |s| s.parse().ok().map(UserId));
        let agents = owned(&self.bitmap, "\0agent:", |s| s.parse().ok().map(AgentId));
        let user_of: HashMap<MemoryId, UserId> = users
            .into_iter()
            .flat_map(|(u, ids)| ids.into_iter().map(move |id| (id, u)))
            .collect();
        for (agent, ids) in agents {
            for id in ids {
                if let Some(user) = user_of.get(&id) {
                    self.set_owner(id, agent, *user);
                }
            }
        }
    }

    /// Record who owns a memory.
    pub fn reindex_owner(&self, node: &MemoryNode) {
        self.set_owner(node.id, node.agent_id, node.user_id);
    }

    fn set_owner(&self, id: MemoryId, agent: AgentId, user: UserId) {
        let (words, passages) = (self.bm25.words(id), self.passages.count(id));
        self.owners.set(id, agent, user, words, passages);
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
        // A memory that lost its vector must not be found by the old one.
        if node.embedding.is_empty() {
            let _ = self.hnsw.remove(node.id);
        } else {
            self.hnsw.upsert(node.id, &node.embedding);
        }
        self.index_passages(node);
        self.index_situations(node);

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

        // Last, since it counts what the others hold.
        self.reindex_owner(node);
    }

    /// Index the passage vectors a memory's record carries, replacing any
    /// indexed before.
    pub fn index_passages(&self, node: &MemoryNode) {
        match &node.passages {
            Some(p) => self.passages.set(node.id, &p.vectors()),
            None => {
                self.passages.remove(node.id);
            }
        }
        self.owners
            .set_passages(node.id, self.passages.count(node.id));
    }

    /// Index the situation vectors a memory's record carries, replacing any
    /// indexed before. Those of something to do later are compared apart, so
    /// that reminders do not raise the bar for rules.
    pub fn index_situations(&self, node: &MemoryNode) {
        match node
            .situation_vectors
            .as_ref()
            .filter(|_| node.intention.is_none())
        {
            Some(v) => self.situations.set(node.id, &v.vectors()),
            None => {
                self.situations.remove(node.id);
            }
        }
    }

    /// The memories seen by `scope` with a situation closest to `query`, with
    /// its similarity, nearest first, and how many situations were compared.
    pub fn situations_near(
        &self,
        query: &[f32],
        k: usize,
        scope: Scope,
    ) -> (Vec<(MemoryId, f32)>, usize) {
        if k == 0 || self.situations.is_empty() {
            return (Vec::new(), 0);
        }
        let view = self.owners.view(scope);
        self.situations
            .closest(query, k, EXACT_MAX_VECTORS, |id| view.sees(id))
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
        self.situations.remove(id);
        self.bm25.remove(id);
        self.owners.remove(id);
    }

    /// Remove a memory from all indexes.
    pub fn remove_memory(&self, id: MemoryId, node: &MemoryNode) {
        let _ = self.hnsw.remove(id);
        self.passages.remove(id);
        self.situations.remove(id);
        self.bm25.remove(id);
        self.owners.remove(id);
        self.bitmap.remove_all(id);
        self.temporal.remove(id, node.created_at);
        self.salience.remove(id, node.salience);
    }

    /// [`Self::erase_memory`] for an id whose memory is no longer stored, so
    /// its creation time and salience are unknown: every entry for the id
    /// goes, found by id.
    pub fn erase_orphan(&self, id: MemoryId, erasing: &HashSet<MemoryId>) -> usize {
        let scrubbed = self.hnsw.erase_among(id, erasing)
            + self.passages.erase(id, erasing)
            + self.situations.erase(id, erasing);
        self.bm25.remove(id);
        self.owners.remove(id);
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
        let scrubbed = self.hnsw.erase_among(id, erasing)
            + self.passages.erase(id, erasing)
            + self.situations.erase(id, erasing);
        self.bm25.remove(id);
        self.owners.remove(id);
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
        let matches = self.matches(
            &SearchRequest {
                text: query_text,
                tags,
                tags_or,
                time_range,
                restrict,
                ..SearchRequest::new(query_embedding, k)
            },
            |_| false,
        );
        let scale = self.scale(&matches, |_| false);
        let mut hits: Vec<RankedHit> = matches.found.iter().map(|m| self.rank(m, &scale)).collect();
        sort_hits(&mut hits);
        RankedSearch {
            hits,
            scale,
            saturated: matches.saturated,
        }
    }

    /// The candidates of a search, with what was measured about each.
    /// `hidden` names memories the caller will not be shown; they are left out
    /// before the best are chosen. It is called without a lock of this index
    /// held.
    pub fn matches(&self, req: &SearchRequest<'_>, hidden: impl Fn(MemoryId) -> bool) -> Matches {
        if req.pool == 0 {
            return Matches::default();
        }

        // Combine the tag, time and caller restrictions into one candidate set.
        let mut candidate_set: Option<HashSet<MemoryId>> = req.tags.map(|t| {
            if t.is_empty() {
                HashSet::new()
            } else if req.tags_or {
                self.bitmap.query_tags_or(t).into_iter().collect()
            } else {
                self.bitmap.query_tags_and(t).into_iter().collect()
            }
        });
        if let Some((start, end)) = req.time_range {
            let in_range = self.temporal.range(start, end);
            candidate_set = Some(match candidate_set {
                Some(cs) => in_range.into_iter().filter(|id| cs.contains(id)).collect(),
                None => in_range.into_iter().collect(),
            });
        }
        if let Some(r) = req.restrict {
            candidate_set = Some(match candidate_set {
                Some(cs) => cs.intersection(r).copied().collect(),
                None => r.clone(),
            });
        }

        let view = self.owners.view(req.scope);
        if let Some(cs) = &mut candidate_set {
            cs.retain(|id| view.sees(*id));
            if cs.is_empty() {
                return Matches::default();
            }
        }

        let fetch = req.pool.saturating_mul(4);
        let near = self.nearest(req.embedding, fetch, candidate_set.as_ref(), &view);
        let by_similarity = req.order == SearchOrder::Similarity;
        let terms = req
            .text
            .filter(|_| !by_similarity)
            .map(|text| self.bm25.weigh(text, &view));
        let worded = terms.as_ref().map_or_else(Vec::new, |terms| {
            self.bm25.matches(terms, fetch, |id| {
                view.sees(id) && candidate_set.as_ref().is_none_or(|cs| cs.contains(&id))
            })
        });
        drop(view);
        let mut saturated = near.len() >= fetch || worded.len() >= fetch;

        let kept = |leg: Vec<(MemoryId, f32)>| -> Vec<(MemoryId, f32)> {
            leg.into_iter().filter(|(id, _)| !hidden(*id)).collect()
        };
        let (near, worded) = (kept(near), kept(worded));
        let mut place: HashMap<MemoryId, usize> = HashMap::with_capacity(near.len());
        let mut all: Vec<Match> = Vec::with_capacity(near.len());
        let legs = usize::from(!near.is_empty()) + usize::from(!worded.is_empty());
        for (leg, is_near) in [(&near, true), (&worded, false)] {
            for (rank, (id, score)) in leg.iter().enumerate() {
                let i = *place.entry(*id).or_insert_with(|| {
                    all.push(Match {
                        id: *id,
                        similarity: None,
                        fair: None,
                        keyword: 0.0,
                        by_rank: 0.0,
                        near: is_near,
                    });
                    all.len() - 1
                });
                all[i].by_rank += RRF_K / (RRF_K + rank as f32) / legs as f32;
                if !is_near {
                    all[i].keyword = *score;
                }
            }
        }
        self.measure(req.embedding, &mut all);
        if by_similarity {
            all.sort_unstable_by(|a, b| {
                b.similarity
                    .partial_cmp(&a.similarity)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.id.cmp(&b.id))
            });
        } else {
            // A first ranking picks the pool. The caller ranks it again once
            // it knows which of these it may use.
            let scale = scale_of(self.similarity_step(), all.iter(), terms.as_ref());
            let mut keyed: Vec<(f32, Match)> = all
                .into_iter()
                .map(|m| (self.rank(&m, &scale).relevance, m))
                .collect();
            keyed.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.id.cmp(&a.1.id)));
            all = keyed.into_iter().map(|(_, m)| m).collect();
        }
        let rest = all.split_off(req.pool.min(all.len()));
        saturated |= !rest.is_empty();
        Matches {
            found: all,
            rest,
            terms,
            saturated,
        }
    }

    /// The scale of a search, leaving out the matches `dropped` names.
    pub fn scale(&self, matches: &Matches, dropped: impl Fn(MemoryId) -> bool) -> RankScale {
        scale_of(
            self.similarity_step(),
            matches
                .found
                .iter()
                .chain(&matches.rest)
                .filter(|m| !dropped(m.id)),
            matches.terms.as_ref(),
        )
    }

    /// Measure `ids` for the same query as an earlier search, for candidates
    /// that search did not return itself.
    pub fn match_ids(
        &self,
        query_embedding: &[f32],
        terms: Option<&QueryTerms>,
        ids: &[MemoryId],
    ) -> Vec<Match> {
        let worded: HashMap<MemoryId, f32> = terms.map_or_else(HashMap::new, |terms| {
            let set: HashSet<MemoryId> = ids.iter().copied().collect();
            self.bm25
                .matches(terms, ids.len(), |id| set.contains(&id))
                .into_iter()
                .collect()
        });
        let mut out: Vec<Match> = ids
            .iter()
            .map(|id| Match {
                id: *id,
                similarity: None,
                fair: None,
                keyword: worded.get(id).copied().unwrap_or(0.0),
                by_rank: 0.0,
                near: false,
            })
            .collect();
        self.measure(query_embedding, &mut out);
        out
    }

    fn measure(&self, query: &[f32], matches: &mut [Match]) {
        let ids: Vec<MemoryId> = matches.iter().map(|m| m.id).collect();
        let similarity = self.similarities(query, &ids);
        let fair = self.fair_similarities(query, &ids, &similarity);
        for m in matches {
            m.similarity = similarity.get(&m.id).copied();
            m.fair = fair.get(&m.id).copied();
        }
    }

    /// The `k` memories nearest to `query` that `view` sees and `among`
    /// names, each at the distance of its closest part.
    fn nearest(
        &self,
        query: &[f32],
        k: usize,
        among: Option<&HashSet<MemoryId>>,
        view: &OwnerView<'_>,
    ) -> Vec<(MemoryId, f32)> {
        if let Some(cs) = among.filter(|cs| cs.len() <= PREFILTER_MAX_CANDIDATES) {
            return closest(
                self.hnsw.search_filtered(query, cs, k),
                self.passages.search_among(query, k, cs.iter()),
                k,
            );
        }
        let accept = |id: MemoryId| view.sees(id) && among.is_none_or(|cs| cs.contains(&id));
        let seen = view.totals();
        let graph = |count: usize| count > EXACT_MAX_VECTORS;
        let whole = graph(seen.memories)
            .then(|| self.hnsw.search_where(query, k, seen.memories, accept))
            .flatten()
            .unwrap_or_else(|| {
                self.hnsw
                    .scan(query, view.ids().filter(|id| accept(**id)), k)
            });
        let parts = graph(seen.passages)
            .then(|| self.passages.search_where(query, k, seen.passages, accept))
            .flatten()
            .unwrap_or_else(|| {
                self.passages
                    .search_among(query, k, view.ids().filter(|id| accept(**id)))
            });
        closest(whole, parts, k)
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

    /// The gap in cosine that counts as a full step of relevance.
    fn similarity_step(&self) -> f32 {
        let low = self.spread.min.max(f32::EPSILON);
        (SPREADS_PER_STEP * self.cosine_noise).clamp(low, self.spread.max.max(low))
    }

    /// Put one match on a scale.
    pub fn rank(&self, m: &Match, scale: &RankScale) -> RankedHit {
        let relevance = if self.fusion.magnitude_aware {
            let mut sum = 0.0;
            let mut weight = 0.0;
            if let Some(best) = scale.best_similarity {
                weight += self.fusion.w_vector;
                sum += self.fusion.w_vector
                    * m.fair
                        .map_or(0.0, |s| closeness(best - s, scale.similarity_spread));
            }
            if scale.keyword_full > 0.0 {
                weight += self.fusion.w_bm25;
                sum += self.fusion.w_bm25
                    * (m.keyword / scale.keyword_full)
                        .clamp(0.0, 1.0)
                        .powf(KEYWORD_SHARE_POWER);
            }
            if weight > 0.0 { sum / weight } else { 0.0 }
        } else {
            m.by_rank
        };
        RankedHit {
            id: m.id,
            relevance: self.with_salience(m.id, relevance),
            similarity: m.similarity,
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

/// Relevance of a match `gap` below the best one: from 1 down to
/// [`TAIL_RELEVANCE`] over the spread, then down to 0 at the opposite direction.
fn closeness(gap: f32, spread: f32) -> f32 {
    if gap <= spread {
        1.0 - (1.0 - TAIL_RELEVANCE) * (gap / spread).max(0.0)
    } else {
        TAIL_RELEVANCE * (1.0 - (gap - spread) / (2.0 - spread).max(f32::EPSILON)).max(0.0)
    }
}

/// The scale the given matches of one search are ranked on.
fn scale_of<'a>(
    similarity_step: f32,
    matches: impl Iterator<Item = &'a Match>,
    terms: Option<&QueryTerms>,
) -> RankScale {
    let mut best: Option<f32> = None;
    let mut worded = false;
    for m in matches {
        if let Some(s) = m.fair.filter(|_| m.near) {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        worded |= m.keyword > 0.0;
    }
    RankScale {
        best_similarity: best,
        similarity_spread: similarity_step,
        keyword_full: terms
            .filter(|_| worded)
            .map_or(0.0, QueryTerms::ideal_score),
    }
}

/// Best first. Equal scores fall back to the id, so one query always gives
/// one order.
fn sort_hits(hits: &mut [RankedHit]) {
    hits.sort_unstable_by(|a, b| {
        b.relevance
            .total_cmp(&a.relevance)
            .then_with(|| b.id.cmp(&a.id))
    });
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
        let terms = mgr
            .bm25
            .weigh("quarterly revenue", &mgr.owners.view(Scope::default()));
        for m in mgr.match_ids(&[1.0, 0.0], Some(&terms), &[near.id, worded.id]) {
            let h = mgr.rank(&m, &out.scale);
            assert!(out.hits.contains(&h), "same scale, same score: {h:?}");
        }
    }

    // In a crowded store the best matches lie close together. A small lead in
    // cosine must not outweigh holding every word asked for.
    #[test]
    fn holding_every_word_beats_a_slightly_closer_partial_match() {
        let mgr = IndexManager::default();
        let at = |c: f32, text: &str| MemoryNode {
            content: text.into(),
            ..make_node(vec![c, (1.0 - c * c).sqrt()], vec![], 0.5, 1)
        };
        let whole = at(0.55, "The harbour ferry timetable changed");
        let part = at(0.70, "The harbour restaurant was lovely");
        mgr.index_memory(&whole);
        mgr.index_memory(&part);
        for i in 0..200 {
            mgr.index_memory(&at(0.5 + 0.0002 * i as f32, "Something else entirely"));
        }
        let r = mgr.hybrid_search_with_query(
            &[1.0, 0.0],
            Some("harbour ferry timetable"),
            None,
            None,
            10,
        );
        assert_eq!(r[0].0, whole.id);
    }

    // The same two memories get the same scores whatever else is stored.
    #[test]
    fn the_similarity_step_does_not_follow_the_matches_found() {
        let gap = |others: &[f32]| {
            let mgr = IndexManager::default();
            let unit = |c: f32| make_node(vec![c, (1.0 - c * c).sqrt()], vec![], 0.5, 1);
            let (a, b) = (unit(0.9), unit(0.8));
            mgr.index_memory(&a);
            mgr.index_memory(&b);
            for c in others {
                mgr.index_memory(&unit(*c));
            }
            let r = mgr.hybrid_search(&[1.0, 0.0], None, None, 10);
            r[0].1 - r[1].1
        };
        assert!((gap(&[]) - gap(&[0.5, 0.1])).abs() < 1e-5);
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
