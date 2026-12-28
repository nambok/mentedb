//! The recall core every search path runs through.
//!
//! One request goes through four steps, each with one job:
//!
//! 1. The index fuses vector and keyword matches into a relevance in `[0, 1]`
//!    and reports each candidate's true cosine similarity beside it.
//! 2. Candidates that are superseded, outside their validity, not yet stored
//!    at the asked time, or owned by someone else are dropped. When that
//!    leaves too few, the search widens instead of returning short.
//! 3. Turns next to a strong match, or from the same session, get a weak
//!    boost (see [`ContextBoostConfig`]).
//! 4. Decayed salience settles near ties: `score = (1 - w) * relevance +
//!    w * salience`. With `w` = 0.05 a memory can only be overtaken by one
//!    whose relevance is within 0.053 of its own, whatever their ages.
//!
//! Similarity and score answer different questions. The score orders results
//! of one query. The similarity is a cosine and is the only value to compare
//! with a similarity threshold.

use std::collections::{HashMap, HashSet};

use mentedb_cognitive::write_inference::ContradictionPolicy;
use mentedb_core::MemoryNode;
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::{MemoryType, check_vector};
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};
use mentedb_graph::csr::StoredEdge;
use mentedb_index::bm25::QueryTerms;
use mentedb_index::manager::{Match, Matches, RankScale, SearchOrder, SearchRequest};
use mentedb_index::owners::Scope;

use crate::hosting::HybridOptions;
use crate::reranker::{RerankCandidate, Reranker};
use crate::situations::waits_for_its_situation;
use crate::{MenteDb, agent_visible, mmr, user_visible};

/// Candidate over-fetch for results the validity and owner checks drop.
const POOL_FACTOR: usize = 3;
/// How much a widened search grows the pool each round.
const WIDEN_FACTOR: usize = 4;
/// Strongest candidates compared pairwise when ordering versions of a fact.
const VERSION_WINDOW: usize = 32;
/// How rare a word of the question must be to tell what two memories are about.
/// In a conversation every message may name the same person, which says nothing
/// about its subject.
const SUBJECT_WORD_RARITY: f32 = 0.4;
/// Words held by no more memories than this always tell. In a store of a few
/// memories nothing is rare, least of all the subject two versions share.
const SUBJECT_WORD_HOLDERS: usize = 5;
/// Strongest candidates looked through for two values of one sentence. Of
/// those that start alike, at most `VERSION_WINDOW` are compared pairwise.
const SENTENCE_WINDOW: usize = 256;
/// Texts longer than this many bytes are not taken for one sentence with a
/// value in it.
const MAX_SENTENCE_BYTES: usize = 1024;
/// How far into a text the words of a question are looked for when deciding
/// which of two memories is newer about its subject.
const MAX_COMPARED_BYTES: usize = 4096;
/// Most memories one round of a recall loads, unless more results are asked
/// for than this.
const MAX_POOL: usize = 4096;
/// Most times one recall widens its search.
const WIDEN_ROUNDS: usize = 3;

/// How strongly a match lifts the turns around it.
///
/// A turn's relevance `r` becomes `r + (1 - r) * boost`, where `boost` is
/// `neighbor_weight` times the relevance of the better adjacent turn plus
/// `session_weight` times the best relevance in the same session, at most
/// `max_boost`. A turn is only lifted by a stronger one and its relevance
/// never passes that one's.
/// Memories without a session, and turns without a position, are untouched.
///
/// The defaults are weak on purpose: they help when an answer sits beside the
/// matching turn, while larger values pull in unrelated chat.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContextBoostConfig {
    /// Lift from the turn directly before or after. 0 disables it.
    pub neighbor_weight: f32,
    /// Lift from the best match in the same session. 0 disables it.
    pub session_weight: f32,
    /// Largest total lift.
    pub max_boost: f32,
    /// How many of the strongest matches also bring their adjacent turns in
    /// as candidates when the search did not find them itself.
    pub expand_top: usize,
    /// Most turns of one session that may be lifted in one recall, so a
    /// session never arrives as a block.
    pub max_per_session: usize,
}

impl Default for ContextBoostConfig {
    fn default() -> Self {
        Self {
            neighbor_weight: 0.10,
            session_weight: 0.05,
            max_boost: 0.15,
            expand_top: 3,
            max_per_session: 3,
        }
    }
}

impl ContextBoostConfig {
    /// No boost at all.
    pub const OFF: Self = Self {
        neighbor_weight: 0.0,
        session_weight: 0.0,
        max_boost: 0.0,
        expand_top: 0,
        max_per_session: 0,
    };

    fn is_off(&self) -> bool {
        self.max_boost <= 0.0
            || self.max_per_session == 0
            || (self.neighbor_weight <= 0.0 && self.session_weight <= 0.0)
    }
}

/// Cosine similarity between unrelated texts for one embedder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseLevel {
    /// Mean cosine of unrelated pairs.
    pub mean: f32,
    /// Standard deviation of the same.
    pub std_dev: f32,
}

/// When a recall that may come back empty does so.
///
/// The best of many unrelated memories looks more similar than the best of a
/// few, so a fixed cosine cannot decide whether a match means anything.
/// Instead the bar rises with the number of memories searched: with `n`
/// memories it is the cosine the best of `n` unrelated ones would exceed with
/// probability `chance`. A match below the bar still counts when its words
/// carry it. Below the bar fewer results come back the weaker the best one is
/// (see [`RecallOutcome::share_of`]), since a cosine alone cannot tell a right
/// answer to a short question from a chance match and the reader can. Recall
/// comes back empty only when even that is ruled out.
/// The comparison uses the cosine, never the ranking score, which says how
/// matches compare with each other and nothing about how good the best one is.
///
/// Without a noise level (no embedder, or one that could not be calibrated)
/// there is nothing to compare with, and recall never comes back empty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbstentionConfig {
    /// Whether injection and turn recall may come back empty. Explicit
    /// searches opt in with [`HybridOptions::may_abstain`].
    pub enabled: bool,
    /// Probability that unrelated memories alone would pass the bar. Higher
    /// is more permissive. A very strict value costs real matches as the
    /// store grows.
    pub chance: f32,
    /// Share of the query's term weight a memory must hold to count as a
    /// match by its words.
    pub keyword_coverage: f32,
    /// A memory also counts by its words when fewer than this many would be
    /// expected to match as well by chance. The same error rate as `chance`
    /// by default.
    pub keyword_expected_max: f32,
    /// Noise level to use instead of the calibrated one.
    pub noise: Option<NoiseLevel>,
}

impl Default for AbstentionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            chance: 0.05,
            keyword_coverage: 0.6,
            keyword_expected_max: 0.05,
            noise: None,
        }
    }
}

/// How well the best candidate of a search fits.
enum Fit {
    /// Better than unrelated memories would: return everything found.
    Clear,
    /// It may be the answer. Return the best half and let the reader judge.
    Plausible,
    /// Weak, but answers do look like this at times. Return the best quarter.
    Faint,
    /// Nothing worth returning.
    None,
}

impl Fit {
    /// The part of the results asked for that is returned: one in this many.
    fn one_in(&self) -> usize {
        match self {
            Fit::Plausible => 2,
            Fit::Faint => 4,
            Fit::Clear | Fit::None => 1,
        }
    }
}

/// The chance at which unrelated memories alone would do as well.
const EVEN_CHANCE: f32 = 0.5;
/// How sure it is that unrelated memories alone would do as well before a
/// match counts as nothing.
const NEARLY_SURE: f32 = 0.95;

/// The cosine the best of `n` unrelated memories exceeds with probability
/// `chance`.
pub fn noise_ceiling(noise: NoiseLevel, n: usize, chance: f32) -> f32 {
    let chance = f64::from(chance.clamp(1e-6, 1.0 - 1e-6));
    let q = (1.0 - chance).powf(1.0 / n.max(1) as f64);
    noise.mean + noise.std_dev * mentedb_index::stats::inverse_normal(q) as f32
}

/// What recall orders results by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecallOrder {
    /// The ranking score: relevance, context boost, bounded salience.
    #[default]
    Score,
    /// True cosine similarity. The score of each hit is its similarity.
    Similarity,
}

/// One recall. Build it with [`RecallRequest::new`] and set what differs.
#[derive(Clone, Copy)]
pub struct RecallRequest<'a> {
    /// Embedding of the query.
    pub embedding: &'a [f32],
    /// Query text for the keyword leg.
    pub query_text: Option<&'a str>,
    /// Most results to return.
    pub k: usize,
    /// The time to recall as of. None is now.
    pub at: Option<Timestamp>,
    /// Only memories with these tags.
    pub tags: Option<&'a [&'a str]>,
    /// Match any of `tags` instead of all of them.
    pub tags_or: bool,
    /// Only memories created in this range.
    pub time_range: Option<(Timestamp, Timestamp)>,
    /// Only this agent's memories and those owned by no agent.
    pub agent: Option<AgentId>,
    /// Only this user's memories and those owned by no user.
    pub user: Option<UserId>,
    /// Weigh down memories of other projects.
    pub current_project: Option<&'a str>,
    /// What to order by.
    pub order: RecallOrder,
    /// Per call options.
    pub options: HybridOptions<'a>,
}

impl<'a> RecallRequest<'a> {
    /// A request for the `k` best matches of `embedding`, now, unfiltered.
    pub fn new(embedding: &'a [f32], k: usize) -> Self {
        Self {
            embedding,
            query_text: None,
            k,
            at: None,
            tags: None,
            tags_or: false,
            time_range: None,
            agent: None,
            user: None,
            current_project: None,
            order: RecallOrder::Score,
            options: HybridOptions::default(),
        }
    }

    pub(crate) fn scope(&self) -> Scope {
        Scope {
            agent: self.agent,
            user: self.user,
        }
    }
}

/// One recalled memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecallHit {
    /// The memory.
    pub id: MemoryId,
    /// Ranking score. Orders the results of one query; not a similarity.
    pub score: f32,
    /// True cosine similarity to the query, None when the memory has no
    /// vector of the query's dimension.
    pub similarity: Option<f32>,
    /// Relevance from the index, before boost and salience.
    pub relevance: f32,
    /// How much a neighbouring or same session match raised the relevance.
    pub context_boost: f32,
    /// Similarity of the query to a situation this memory is for, when that
    /// woke it (see [`crate::situations`]).
    pub situation: Option<f32>,
    /// True when it owes its place to a match it is often used with (see
    /// [`crate::use_links`]).
    pub linked: bool,
}

/// The result of [`MenteDb::recall_detailed`].
#[derive(Debug, Clone, Default)]
pub struct RecallOutcome {
    /// Results, best first.
    pub hits: Vec<RecallHit>,
    /// For recall nobody asked for: memories woken by the situation, closest
    /// first, whatever `hits` holds. At most
    /// `SituationConfig::max_woken` of them are meant to be shown.
    pub woken: Vec<RecallHit>,
    /// True when matches existed but none stood out from what unrelated
    /// memories would give, so nothing was returned.
    pub abstained: bool,
    /// The similarity bar abstention compared with, when it applied.
    pub similarity_bar: Option<f32>,
    /// See [`RecallOutcome::fraction_of_best`].
    pub(crate) spread_share: f32,
    /// True when the best match is weak and only the best quarter came back.
    pub(crate) faint: bool,
}

impl RecallOutcome {
    /// A score as a fraction of the best match, on the scale of the
    /// similarities themselves. Scores only order one result list; a caller
    /// that multiplies them (to favour one source, say) multiplies this.
    pub fn fraction_of_best(&self, score: f32) -> f32 {
        (1.0 - self.spread_share * (1.0 - score)).max(0.0)
    }

    /// How many of `max` results a caller that recalls a larger pool and
    /// chooses from it should return: a quarter when the best match is weak.
    pub fn share_of(&self, max: usize) -> usize {
        if self.faint {
            max.div_ceil(Fit::Faint.one_in())
        } else {
            max
        }
    }
}

/// A match that passed every visibility check, with its memory loaded.
struct Found {
    matched: Match,
    node: MemoryNode,
    salience: f32,
}

/// One of these with its place on the scale of the search.
struct Candidate {
    hit: RecallHit,
    node: MemoryNode,
    salience: f32,
}

/// Turn positions of the sessions recall and ingest touched, by session and
/// owner. Derived from stored memories: a missing entry is rebuilt from the
/// session index, so dropping one is always safe.
#[derive(Default)]
pub(crate) struct SessionLines {
    lines: HashMap<SessionKey, Vec<(u64, MemoryId)>>,
}

type SessionKey = (String, AgentId, UserId);

/// Sessions kept in memory at once.
const MAX_SESSION_LINES: usize = 1024;

pub(crate) fn now_micros() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn turn_place(node: &MemoryNode) -> Option<(SessionKey, Option<u64>)> {
    if !node.is_raw_turn() {
        return None;
    }
    let p = node.provenance.as_ref()?;
    let session = p.session_id.clone()?;
    Some(((session, node.agent_id, node.user_id), p.position))
}

/// Whether an edge was in force at `at`. An edge that names no start began
/// when it was created; that only matters when looking back.
pub(crate) fn edge_active_at(edge: &StoredEdge, at: Timestamp, now: Timestamp) -> bool {
    if !edge.is_valid_at(at) {
        return false;
    }
    at >= now || edge.valid_from.is_some() || edge.created_at <= at
}

/// Whether a memory existed and was valid at `at`. The creation check only
/// applies when looking back, so a clock running slightly ahead on the writer
/// never hides a fresh memory.
pub(crate) fn node_active_at(node: &MemoryNode, at: Timestamp, now: Timestamp) -> bool {
    node.is_valid_at(at) && (at >= now || node.start_time() <= at)
}

/// Memories that can be versions of one another: same owner, scope tags, kind
/// (turn or fact) and session.
type VersionGroup<'a> = (AgentId, UserId, Vec<&'a str>, bool, String);

/// Id of the other half of a conversation turn. What the user said and the
/// reply are separate memories for search and one turn for removal, so their
/// ids are made to name each other and nothing extra is stored.
pub(crate) fn paired_turn_id(id: MemoryId) -> MemoryId {
    MemoryId(uuid::Uuid::from_u128(id.0.as_u128() ^ 1))
}

impl MenteDb {
    /// The other half of the turn a memory belongs to, when it was stored
    /// with one.
    pub(crate) fn other_half(&self, id: MemoryId) -> Option<MemoryId> {
        let other = paired_turn_id(id);
        self.page_of(other)?;
        let (this, that) = (self.get_memory(id).ok()?, self.get_memory(other).ok()?);
        (this.is_raw_turn() && that.is_raw_turn()).then_some(other)
    }

    /// One recall by the words given, without the other names of what they
    /// mention (see [`MenteDb::recall_detailed`]).
    pub(crate) fn recall_by_these_words(
        &self,
        req: &RecallRequest<'_>,
    ) -> MenteResult<RecallOutcome> {
        let started = std::time::Instant::now();
        let cfg = &self.cognitive_config;
        let opts = &req.options;
        let now = now_micros();
        let at = req.at.unwrap_or(now);
        let by_score = req.order == RecallOrder::Score;
        if req.k == 0 {
            return Ok(RecallOutcome::default());
        }
        check_vector(req.embedding)?;

        let reranker: Option<&dyn Reranker> = opts
            .reranker
            .or(self.reranker.as_deref())
            .filter(|_| req.query_text.is_some_and(|q| !q.is_empty()));
        let mmr_lambda = opts.mmr_lambda.unwrap_or(cfg.mmr_lambda);
        let want_mmr = mmr_lambda < 1.0;
        // A reranker or the diversity pass chooses among a larger pool.
        let factor = if reranker.is_some() || want_mmr {
            cfg.rerank_pool_factor.max(1)
        } else {
            POOL_FACTOR
        };
        let widest = req.k.max(MAX_POOL);
        let mut pool = req.k.saturating_mul(factor).min(widest);
        let restrict = opts.provenance.and_then(|f| self.memory_ids_matching(f));

        let woken: HashMap<MemoryId, f32>;
        let mut apart: Vec<RecallHit> = Vec::new();
        {
            let near = if by_score {
                self.woken_by(req)
            } else {
                Vec::new()
            };
            let near: Vec<(MemoryId, f32)> = near
                .into_iter()
                .filter(|(id, _)| {
                    restrict.as_ref().is_none_or(|allowed| allowed.contains(id))
                        && !self.hidden_by_edge(*id, at, now)
                })
                .collect();
            if opts.unasked {
                apart = self.current_among(&near, req, at, now);
                woken = HashMap::new();
            } else {
                woken = near.into_iter().take(cfg.situations.max_woken).collect();
            }
        }
        let mut found: Vec<Found>;
        // Replaced memories the search came across. What took their place
        // answers what they matched.
        let replaced = std::cell::RefCell::new(HashSet::new());
        let mut round = 0;
        // Matches this caller may not see or that are no longer current take
        // no part: neither in the pool nor in the scale the rest is ranked on.
        let (matches, scale) = loop {
            let matches = self.index.matches(
                &SearchRequest {
                    text: req.query_text,
                    tags: req.tags,
                    tags_or: req.tags_or,
                    time_range: req.time_range,
                    restrict: restrict.as_ref(),
                    scope: req.scope(),
                    order: match req.order {
                        RecallOrder::Score => SearchOrder::Relevance,
                        RecallOrder::Similarity => SearchOrder::Similarity,
                    },
                    ..SearchRequest::new(req.embedding, pool)
                },
                |id| {
                    let hidden = self.hidden_by_edge(id, at, now);
                    if hidden && by_score {
                        replaced.borrow_mut().insert(id);
                    }
                    hidden
                },
            );
            found = self.load_visible(&matches.found, req, at, now);
            if found.len() >= req.k || !matches.saturated || round == WIDEN_ROUNDS || pool == widest
            {
                let loaded: HashSet<MemoryId> = found.iter().map(|f| f.matched.id).collect();
                let dropped: HashSet<MemoryId> = matches
                    .found
                    .iter()
                    .map(|m| m.id)
                    .filter(|id| !loaded.contains(id))
                    .collect();
                let scale = self.index.scale(&matches, |id| dropped.contains(&id));
                break (matches, scale);
            }
            // The pool filled up with memories that are no longer current.
            pool = pool.saturating_mul(WIDEN_FACTOR).min(widest);
            round += 1;
        };
        let inherited =
            self.places_of_the_replaced(replaced.into_inner(), req, &matches, &scale, at, now);
        let on_scale = |found: Vec<Found>| -> Vec<Candidate> {
            found
                .into_iter()
                .map(|mut f| {
                    let situation = woken.get(&f.matched.id).copied();
                    if let Some(s) = situation {
                        f.matched.raise_to(s);
                    }
                    let mut hit = self.index.rank(&f.matched, &scale);
                    if let Some(place) = inherited.get(&f.matched.id) {
                        hit.relevance = hit.relevance.max(*place);
                    }
                    Candidate {
                        hit: RecallHit {
                            id: hit.id,
                            score: hit.relevance,
                            similarity: hit.similarity,
                            relevance: hit.relevance,
                            context_boost: 0.0,
                            situation,
                            linked: false,
                        },
                        salience: f.salience,
                        node: f.node,
                    }
                })
                .collect()
        };
        let mut candidates = on_scale(found);
        candidates.sort_by(|a, b| {
            b.hit
                .relevance
                .total_cmp(&a.hit.relevance)
                .then_with(|| b.hit.id.cmp(&a.hit.id))
        });

        let boost = opts.context_boost.unwrap_or(cfg.context_boost);
        let boosting = by_score && !boost.is_off();
        let mut extra: Vec<MemoryId> = opts.candidates.unwrap_or_default().to_vec();
        extra.extend(woken.keys());
        extra.extend(inherited.keys());
        if boosting && boost.neighbor_weight > 0.0 {
            extra.extend(self.adjacent_turns(candidates.iter().take(boost.expand_top)));
        }
        // A fact worded unlike the question is found through its message.
        if opts.unasked && by_score {
            extra.extend(self.drawn_from(candidates.iter().take(req.k)).take(pool));
        }
        if !extra.is_empty() {
            let mut seen: HashSet<MemoryId> = candidates.iter().map(|c| c.hit.id).collect();
            extra.retain(|id| {
                seen.insert(*id)
                    && restrict.as_ref().is_none_or(|allowed| allowed.contains(id))
                    && !self.hidden_by_edge(*id, at, now)
            });
            let more = self
                .index
                .match_ids(req.embedding, matches.terms.as_ref(), &extra);
            let mut more = self.load_visible(&more, req, at, now);
            more.retain(|f| passes_filters(&f.node, req));
            candidates.extend(on_scale(more));
        }
        if boosting {
            apply_context_boost(&mut candidates, &boost);
        }

        let salience_weight = if by_score && cfg.decay_on_recall {
            opts.salience_weight
                .unwrap_or(cfg.recall_salience_weight)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let blend = |relevance: f32, salience: f32| {
            (1.0 - salience_weight) * relevance + salience_weight * salience
        };
        let project_tag = req
            .current_project
            .filter(|p| !p.is_empty())
            .map(|p| format!("scope:project:{p}"));
        for c in &mut candidates {
            let base = if by_score {
                c.hit.relevance + c.hit.context_boost
            } else {
                c.hit.similarity.unwrap_or(0.0)
            };
            c.hit.score = if opts.relevance_first {
                base
            } else {
                blend(base, c.salience)
            };
            // Weigh down a memory of another project. Global memories and
            // those of the current project are untouched.
            if let Some(current) = &project_tag
                && c.node
                    .tags
                    .iter()
                    .any(|t| t.starts_with("scope:project:") && t != current)
            {
                c.hit.score *= 1.0 - cfg.project_scope_penalty;
            }
        }
        if let (Some(reranker), Some(text)) = (reranker, req.query_text) {
            let scores: HashMap<MemoryId, f32> = {
                let list: Vec<RerankCandidate<'_>> = candidates
                    .iter()
                    .map(|c| RerankCandidate {
                        id: c.hit.id,
                        content: &c.node.content,
                        score: c.hit.score,
                    })
                    .collect();
                reranker.rerank(text, &list).into_iter().collect()
            };
            for c in &mut candidates {
                if let Some(s) = scores.get(&c.hit.id) {
                    c.hit.score = *s;
                }
            }
        }
        sort_candidates(&mut candidates);

        let mut similarity_bar = None;
        let mut limit = req.k;
        let mut faint = false;
        if opts.may_abstain && !candidates.is_empty() {
            let (fit, bar) = self.best_fit(
                &candidates,
                req,
                matches.terms.as_ref(),
                cfg.abstention.chance,
            );
            similarity_bar = bar;
            if matches!(fit, Fit::None) {
                Self::record_latency(&self.search_latency_us, started.elapsed());
                return Ok(RecallOutcome {
                    hits: Vec::new(),
                    woken: apart,
                    abstained: true,
                    similarity_bar,
                    spread_share: scale.spread_share(),
                    faint: false,
                });
            }
            limit = req.k.div_ceil(fit.one_in());
            faint = matches!(fit, Fit::Faint);
        }

        if by_score {
            let more = self.partners_to_add(
                &mut candidates,
                req,
                matches.terms.as_ref(),
                &on_scale,
                (at, now),
            );
            candidates.extend(more);
            if opts.unasked {
                self.facts_for_their_messages(&mut candidates);
            }
            sort_candidates(&mut candidates);
        }
        if by_score {
            self.newest_version_first(&mut candidates, at, matches.terms.as_ref());
            self.newest_on_subject_first(&mut candidates, at, matches.terms.as_ref());
        }
        if want_mmr && candidates.len() > 1 {
            let rel: Vec<f32> = candidates.iter().map(|c| c.hit.score).collect();
            let emb: Vec<Option<&[f32]>> = candidates
                .iter()
                .map(|c| Some(c.node.embedding.as_slice()).filter(|e| !e.is_empty()))
                .collect();
            let picked = mmr::mmr_select(&rel, &emb, mmr_lambda, limit);
            let mut slots: Vec<Option<Candidate>> = candidates.into_iter().map(Some).collect();
            candidates = picked.into_iter().filter_map(|i| slots[i].take()).collect();
            candidates.extend(slots.into_iter().flatten());
        }
        if opts.unasked {
            crate::places::cut(&mut candidates, limit, req.k, |c| c.node.is_raw_turn());
        } else {
            candidates.truncate(limit);
        }
        // Relevance first: the results were chosen without salience, which
        // now only orders them.
        if opts.relevance_first && salience_weight > 0.0 {
            for c in &mut candidates {
                c.hit.score = blend(c.hit.score, c.salience);
            }
            sort_candidates(&mut candidates);
            self.newest_version_first(&mut candidates, at, matches.terms.as_ref());
            self.newest_on_subject_first(&mut candidates, at, matches.terms.as_ref());
        }

        let hits: Vec<RecallHit> = candidates.into_iter().map(|c| c.hit).collect();
        // Only searches made on a caller's behalf count as an access.
        if opts.record_access && cfg.refresh_access_on_search {
            self.note_access(hits.iter().map(|h| h.id));
        }
        Self::record_latency(&self.search_latency_us, started.elapsed());
        Ok(RecallOutcome {
            hits,
            woken: apart,
            abstained: false,
            similarity_bar,
            spread_share: scale.spread_share(),
            faint,
        })
    }

    /// Those of `ids` this recall could return: current, and let through by
    /// its filters.
    pub(crate) fn memories_in_force(
        &self,
        ids: &[MemoryId],
        req: &RecallRequest<'_>,
    ) -> Vec<MemoryId> {
        let now = now_micros();
        let at = req.at.unwrap_or(now);
        ids.iter()
            .copied()
            .filter(|id| !self.hidden_by_edge(*id, at, now))
            .filter(|id| {
                self.get_memory(*id)
                    .is_ok_and(|n| node_active_at(&n, at, now) && passes_filters(&n, req))
            })
            .collect()
    }

    /// The `k` current memories nearest to `embedding` by true cosine that
    /// `agent` and `user` can see. What every internal similarity decision
    /// (duplicates, contradictions, consolidation) compares against.
    pub(crate) fn nearest(
        &self,
        embedding: &[f32],
        k: usize,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        let req = RecallRequest {
            agent,
            user,
            order: RecallOrder::Similarity,
            options: HybridOptions {
                mmr_lambda: Some(1.0),
                ..Default::default()
            },
            ..RecallRequest::new(embedding, k)
        };
        Ok(self
            .recall_detailed(&req)?
            .hits
            .into_iter()
            .map(|h| (h.id, h.score))
            .collect())
    }

    /// The relevance the best matching replaced memories would have had, given
    /// to the memory that stands in their place. "The rule changed to 13.5
    /// degrees" may match "what sets off the alarm?" worse than the outdated
    /// rule did, which is hidden. Only for replacements a judge has read: a
    /// rule may have linked two memories about different things.
    fn places_of_the_replaced(
        &self,
        replaced: HashSet<MemoryId>,
        req: &RecallRequest<'_>,
        matches: &Matches,
        scale: &RankScale,
        at: Timestamp,
        now: Timestamp,
    ) -> HashMap<MemoryId, f32> {
        /// Replaced memories that pass on their place, best first.
        const MOST: usize = 4;
        /// Versions followed from an old one to the current one.
        const STEPS: usize = 16;
        let mut places = HashMap::new();
        if replaced.is_empty() {
            return places;
        }
        let ids: Vec<MemoryId> = replaced.into_iter().collect();
        let found = self
            .index
            .match_ids(req.embedding, matches.terms.as_ref(), &ids);
        let mut ranked: Vec<(MemoryId, f32)> = found
            .iter()
            .map(|m| (m.id, self.index.rank(m, scale).relevance))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let graph = self.graph.graph();
        for (old, relevance) in ranked.into_iter().take(MOST) {
            let mut current = old;
            for _ in 0..STEPS {
                let next = graph
                    .incoming(current)
                    .into_iter()
                    .filter(|(_, e)| {
                        e.edge_type == EdgeType::Supersedes
                            && e.label.is_some()
                            && edge_active_at(e, at, now)
                    })
                    .max_by_key(|(id, e)| (e.created_at, *id));
                let Some((newer, _)) = next else { break };
                current = newer;
            }
            if current != old {
                let place = places.entry(current).or_insert(relevance);
                *place = place.max(relevance);
            }
        }
        places
    }

    /// Whether an active edge hides `id` from recall at `at`. Under the Flag
    /// contradiction policy a Contradicts edge only marks a pair, so just
    /// Supersedes hides.
    pub(crate) fn hidden_by_edge(&self, id: MemoryId, at: Timestamp, now: Timestamp) -> bool {
        let contradicts_hides = self.cognitive_config.inference_config.contradiction_policy
            == ContradictionPolicy::Supersede;
        self.graph.graph().incoming(id).iter().any(|(_, e)| {
            (e.edge_type == EdgeType::Supersedes
                || (e.edge_type == EdgeType::Contradicts && contradicts_hides))
                && edge_active_at(e, at, now)
        })
    }

    /// Whether a memory was known and true at `at`: not closed, and nothing in
    /// force had replaced it.
    pub(crate) fn true_at(&self, node: &MemoryNode, at: Timestamp, now: Timestamp) -> bool {
        node_active_at(node, at, now) && !self.hidden_by_edge(node.id, at, now)
    }

    /// Load the matches a request may return, in order. No lock is held while
    /// a memory is read from storage, so a waiting writer (and the readers
    /// queued behind it) never waits for this recall's I/O.
    fn load_visible(
        &self,
        matches: &[Match],
        req: &RecallRequest<'_>,
        at: Timestamp,
        now: Timestamp,
    ) -> Vec<Found> {
        let hold_below = req.options.unasked.then(|| self.restated_floor()).flatten();
        let pages: HashMap<MemoryId, _> = self
            .pages_of(matches.iter().map(|m| &m.id))
            .into_iter()
            .collect();
        matches
            .iter()
            .filter_map(|m| {
                let node = self.storage.load_memory(*pages.get(&m.id)?).ok()?;
                // What is to be done later comes up when its time or moment
                // does, never because a message resembles it.
                if req.options.unasked && node.intention.is_some() {
                    return None;
                }
                if (hold_below.is_some_and(|floor| m.similarity.is_none_or(|s| s < floor))
                    && waits_for_its_situation(&node))
                    || !node_active_at(&node, at, now)
                    || !agent_visible(node.agent_id, req.agent)
                    || !user_visible(node.user_id, req.user)
                {
                    return None;
                }
                Some(Found {
                    matched: *m,
                    salience: self.decayed_salience_at(&node, at),
                    node,
                })
            })
            .collect()
    }

    /// The woken memories a request may return, closest first.
    fn current_among(
        &self,
        near: &[(MemoryId, f32)],
        req: &RecallRequest<'_>,
        at: Timestamp,
        now: Timestamp,
    ) -> Vec<RecallHit> {
        near.iter()
            .filter_map(|(id, s)| {
                let node = self.get_memory(*id).ok()?;
                let other_project = req.current_project.is_some_and(|p| {
                    let own = format!("scope:project:{p}");
                    let mut scopes = node
                        .tags
                        .iter()
                        .filter(|t| t.starts_with("scope:project:"))
                        .peekable();
                    !p.is_empty() && scopes.peek().is_some() && !scopes.any(|t| *t == own)
                });
                (!other_project
                    && node_active_at(&node, at, now)
                    && agent_visible(node.agent_id, req.agent)
                    && user_visible(node.user_id, req.user)
                    && passes_filters(&node, req))
                .then_some(RecallHit {
                    id: *id,
                    score: *s,
                    similarity: None,
                    relevance: *s,
                    context_boost: 0.0,
                    situation: Some(*s),
                    linked: false,
                })
            })
            .collect()
    }

    /// Lift the memories the best matches are used with to the place that
    /// earns them, and return those the search had not found. Only a match
    /// that stands out from unrelated memories brings its partners.
    fn partners_to_add(
        &self,
        candidates: &mut [Candidate],
        req: &RecallRequest<'_>,
        terms: Option<&QueryTerms>,
        on_scale: &dyn Fn(Vec<Found>) -> Vec<Candidate>,
        (at, now): (Timestamp, Timestamp),
    ) -> Vec<Candidate> {
        let cfg = &self.cognitive_config.use_links;
        if !cfg.enabled || candidates.is_empty() {
            return Vec::new();
        }
        let top = cfg.from_top.min(candidates.len());
        let strong = candidates[..top].iter().filter(|c| {
            c.node.use_links.is_some()
                && matches!(
                    self.best_fit(std::slice::from_ref(c), req, terms, cfg.chance),
                    (Fit::Clear, _)
                )
        });
        let claims = self.partners_of(strong.map(|c| (&c.node, c.hit.score)));
        if claims.is_empty() {
            return Vec::new();
        }
        let mut left = cfg.max_added;
        let mut more = Vec::new();
        for (id, claim) in claims {
            if left == 0 {
                break;
            }
            if let Some(c) = candidates.iter_mut().find(|c| c.hit.id == id) {
                if c.hit.score < claim {
                    c.hit.score = claim;
                    c.hit.linked = true;
                    left -= 1;
                }
                continue;
            }
            if self.hidden_by_edge(id, at, now) {
                continue;
            }
            let matched = self.index.match_ids(req.embedding, terms, &[id]);
            let mut found = self.load_visible(&matched, req, at, now);
            found.retain(|f| passes_filters(&f.node, req));
            for mut c in on_scale(found) {
                c.hit.score = c.hit.score.max(claim);
                c.hit.linked = true;
                more.push(c);
                left -= 1;
            }
        }
        more
    }

    /// Ids visible to this scope from the owner index, or None when the scope
    /// is open on both axes.
    pub(crate) fn visible_ids(
        &self,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> Option<HashSet<MemoryId>> {
        let view = self.index.owners.view(Scope { agent, user });
        (!view.is_open()).then(|| view.ids().copied().collect())
    }

    /// How well the best candidate fits, and the similarity a clear match
    /// needs: more than the best of this many unrelated memories would have.
    ///
    /// Many a right answer to a short question stays below that, the more so
    /// the larger the store. So below it, a match that is as similar as
    /// answers to questions usually are still counts as plausible, and one
    /// that only few answers fall below as faint.
    fn best_fit(
        &self,
        candidates: &[Candidate],
        req: &RecallRequest<'_>,
        terms: Option<&QueryTerms>,
        chance: f32,
    ) -> (Fit, Option<f32>) {
        let cfg = &self.cognitive_config.abstention;
        let Some(noise) = cfg.noise.or_else(|| self.calibration.as_ref()?.noise()) else {
            return (Fit::Clear, None);
        };
        let searched = self.index.owners.totals(req.scope());
        let searched = searched.memories + searched.passages;
        let bar = noise_ceiling(noise, searched, chance);
        let reaches = |bar: f32| {
            candidates
                .iter()
                .any(|c| c.hit.similarity.is_some_and(|s| s >= bar))
        };
        if candidates.iter().any(|c| c.hit.situation.is_some()) || reaches(bar) {
            return (Fit::Clear, Some(bar));
        }
        let ids: Vec<MemoryId> = candidates.iter().map(|c| c.hit.id).collect();
        let by_words = terms.is_some_and(|terms| {
            self.index.bm25.evidence(terms, &ids).iter().any(|(_, e)| {
                e.coverage >= cfg.keyword_coverage
                    || e.expected_by_chance <= cfg.keyword_expected_max
            })
        });
        if by_words {
            return (Fit::Clear, Some(bar));
        }
        let measured = self
            .calibration
            .as_ref()
            .filter(|_| cfg.noise.is_none())
            .and_then(|c| c.questions);
        // Reached by unrelated memories alone with this chance, or by all but
        // the answers this many deviations below the usual one.
        let level = |chance: f32, deviations: f32| match measured {
            Some(q) => {
                let noise = NoiseLevel {
                    mean: q.noise_mean,
                    std_dev: q.noise_std_dev,
                };
                noise_ceiling(noise, searched, chance)
                    .min(q.answer_mean - deviations * q.answer_std_dev)
            }
            None => noise_ceiling(noise, searched, chance),
        };
        let fit = if reaches(level(EVEN_CHANCE, 1.0)) {
            Fit::Plausible
        } else if reaches(level(NEARLY_SURE, 2.0)) {
            Fit::Faint
        } else {
            Fit::None
        };
        (fit, Some(bar))
    }

    /// Where two candidates state the same fact with different values, place
    /// the newer directly above the older. Both stay in the result: the pair
    /// was never resolved at write time, so the caller sees the value and
    /// what it replaced, current one first. Two turns of the same shape may
    /// be two events rather than two values, so among turns the newer only
    /// moves up when it is about as relevant
    /// (`CognitiveConfig::turn_version_gap`).
    ///
    /// The part that differs may also name another subject ("My friend Ana
    /// works at the hospital", then the same of Ben). So the newer must hold
    /// every word the question shares with the older, and without a question
    /// in words the two may only differ at the end of the sentence.
    fn newest_version_first(
        &self,
        candidates: &mut Vec<Candidate>,
        at: Timestamp,
        terms: Option<&QueryTerms>,
    ) {
        let asked: Vec<&str> = terms.iter().flat_map(|t| t.words()).collect();
        let same_subject = |new: &str, old: &str| {
            if asked.is_empty() {
                last_word(new) != last_word(old)
            } else {
                holds_all_of(&words_held(&asked, new), &words_held(&asked, old))
            }
        };
        // A value update keeps the sentence's opening words, so only memories
        // that share an owner, a scope and their first two words can pair up.
        let mut groups: HashMap<VersionGroup<'_>, Vec<MemoryId>> = HashMap::new();
        for c in candidates.iter().take(SENTENCE_WINDOW) {
            if c.node.content.len() > MAX_SENTENCE_BYTES {
                continue;
            }
            let words: Vec<String> = c
                .node
                .content
                .split(|ch: char| !ch.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .take(2)
                .map(str::to_lowercase)
                .collect();
            if words.len() < 2 || c.node.effective_time() > at {
                continue;
            }
            let group = groups
                .entry((
                    c.node.agent_id,
                    c.node.user_id,
                    scope_tags(&c.node),
                    c.node.is_raw_turn(),
                    words.join(" "),
                ))
                .or_default();
            if group.len() < VERSION_WINDOW {
                group.push(c.hit.id);
            }
        }
        let groups: Vec<Vec<MemoryId>> = groups.into_values().filter(|g| g.len() > 1).collect();
        for group in groups {
            for a in 0..group.len() {
                for b in a + 1..group.len() {
                    let place = |id: MemoryId| candidates.iter().position(|c| c.hit.id == id);
                    let (Some(i), Some(j)) = (place(group[a]), place(group[b])) else {
                        continue;
                    };
                    let (above, below) = (i.min(j), i.max(j));
                    let lead = candidates[above].hit.relevance - candidates[below].hit.relevance;
                    if candidates[above].node.is_raw_turn()
                        && lead > self.cognitive_config.turn_version_gap
                    {
                        continue;
                    }
                    if self
                        .write_inference
                        .newer_version(&candidates[above].node, &candidates[below].node)
                        == Some(candidates[below].hit.id)
                        && same_subject(
                            &candidates[below].node.content,
                            &candidates[above].node.content,
                        )
                    {
                        let mut newer = candidates.remove(below);
                        newer.hit.score = newer.hit.score.max(candidates[above].hit.score);
                        candidates.insert(above, newer);
                    }
                }
            }
        }
    }

    /// Among memories about one subject that answer the query about equally
    /// well, place the newest first. This catches a change told in other words
    /// ("Osei runs the clinic", then "Brandt has taken over the clinic"),
    /// which no comparison of sentences can recognize. Order is all it
    /// changes: both stay in the result, and a memory only passes one whose
    /// relevance leads by at most `CognitiveConfig::subject_version_gap`
    /// (`turn_version_gap` for events, which are more often both true).
    ///
    /// Vectors alone cannot tell "Ben works at Meta" from news about Ana, so
    /// the newer must also hold every word the question shares with the older,
    /// and one of those must be rare in the store, or held by a handful.
    /// Without a question in words nothing moves.
    fn newest_on_subject_first(
        &self,
        candidates: &mut Vec<Candidate>,
        at: Timestamp,
        terms: Option<&QueryTerms>,
    ) {
        let asked: Vec<&str> = terms.iter().flat_map(|t| t.words()).collect();
        if asked.is_empty() {
            return;
        }
        let telling: Vec<bool> = terms
            .iter()
            .flat_map(|t| t.rarity().zip(t.holders()))
            .map(|(rarity, held_by)| {
                rarity >= SUBJECT_WORD_RARITY || held_by <= SUBJECT_WORD_HOLDERS
            })
            .collect();
        let names_subject = |held: &[bool]| held.iter().zip(&telling).any(|(h, t)| *h && *t);
        let floor = self.same_subject_floor();
        let apart = self.cognitive_config.subject_version_min_apart_us.max(1);
        let window = candidates.len().min(VERSION_WINDOW);
        let mut held: Vec<Vec<bool>> = candidates[..window]
            .iter()
            .map(|c| words_held(&asked, &c.node.content))
            .collect();
        let mut above = 0;
        while above < window {
            let old = &candidates[above];
            let event = old.node.memory_type == MemoryType::Episodic;
            let gap = if event {
                self.cognitive_config.turn_version_gap
            } else {
                self.cognitive_config.subject_version_gap
            };
            let scope = scope_tags(&old.node);
            let newest = (above + 1..window)
                .filter(|&j| {
                    let new = &candidates[j];
                    let t = new.node.effective_time();
                    t >= old.node.effective_time().saturating_add(apart)
                        && t <= at
                        && (new.node.memory_type == MemoryType::Episodic) == event
                        && new.node.agent_id == old.node.agent_id
                        && new.node.user_id == old.node.user_id
                        && old.hit.relevance - new.hit.relevance <= gap
                        && scope_tags(&new.node) == scope
                        && names_subject(&held[above])
                        && holds_all_of(&held[j], &held[above])
                        && Self::cosine(&new.node.embedding, &old.node.embedding) >= floor
                })
                .max_by_key(|&j| candidates[j].node.effective_time());
            if let Some(j) = newest {
                let mut newer = candidates.remove(j);
                newer.hit.score = newer.hit.score.max(candidates[above].hit.score);
                candidates.insert(above, newer);
                held[above..=j].rotate_right(1);
            }
            above += 1;
        }
    }

    /// Cosine from which two memories are taken to be about one subject:
    /// halfway between unrelated texts and rewordings of one text, as measured
    /// for the installed embedder.
    pub(crate) fn same_subject_floor(&self) -> f32 {
        self.calibration
            .as_ref()
            .and_then(|c| Some((c.noise()?.mean + c.paraphrase_p25) / 2.0))
            .unwrap_or(self.cognitive_config.inference_config.related_min)
    }

    /// Run `f` on the turn line of a session, building it on first use. The
    /// session is read without holding the lock all sessions share, unless
    /// turns keep arriving in it meanwhile.
    fn with_session_line<T>(
        &self,
        key: &SessionKey,
        f: impl FnOnce(&mut Vec<(u64, MemoryId)>) -> T,
    ) -> T {
        let read = || -> (Vec<MemoryId>, Vec<(u64, MemoryId)>) {
            let ids = self.memory_ids_in_session(&key.0);
            let mut line: Vec<(u64, MemoryId)> = ids
                .iter()
                .filter_map(|id| {
                    let node = self.get_memory(*id).ok()?;
                    let (k, position) = turn_place(&node)?;
                    (k == *key).then_some((position?, *id))
                })
                .collect();
            line.sort_unstable();
            (ids, line)
        };
        let known = self.session_lines.lock().lines.contains_key(key);
        let built = (!known).then(read);
        let mut lines = self.session_lines.lock();
        if !lines.lines.contains_key(key) {
            let line = match built {
                Some((ids, line)) if self.memory_ids_in_session(&key.0) == ids => line,
                _ => read().1,
            };
            if lines.lines.len() >= MAX_SESSION_LINES {
                lines.lines.clear();
            }
            lines.lines.insert(key.clone(), line);
        }
        f(lines.lines.entry(key.clone()).or_default())
    }

    /// Give a new conversation turn the next place in its session. Turns that
    /// carry a position keep it.
    pub(crate) fn assign_position(&self, node: &mut MemoryNode) {
        let Some((key, position)) = turn_place(node) else {
            return;
        };
        let id = node.id;
        let position = self.with_session_line(&key, |line| {
            let position =
                position.unwrap_or_else(|| line.last().map_or(0, |(p, _)| p.saturating_add(1)));
            line.push((position, id));
            line.sort_unstable();
            position
        });
        if let Some(p) = &mut node.provenance {
            p.position = Some(position);
        }
    }

    /// Forget the cached line of the session `node` was a turn of.
    pub(crate) fn drop_session_line(&self, node: &MemoryNode) {
        if let Some((key, _)) = turn_place(node) {
            self.session_lines.lock().lines.remove(&key);
        }
    }

    /// The latest turn stored in the session of `node`, by the same owner and
    /// with the same tags.
    pub(crate) fn last_turn_like(&self, node: &MemoryNode) -> Option<MemoryNode> {
        let (key, _) = turn_place(node)?;
        let recent: Vec<MemoryId> = self.with_session_line(&key, |line| {
            line.iter().rev().take(4).map(|(_, id)| *id).collect()
        });
        recent
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .find(|n| n.tags == node.tags)
    }

    /// Memories drawn from the messages among `from`.
    fn drawn_from<'c>(
        &self,
        from: impl Iterator<Item = &'c Candidate>,
    ) -> impl Iterator<Item = MemoryId> {
        let graph = self.graph.graph();
        let mut out = Vec::new();
        for c in from.filter(|c| c.node.is_raw_turn()) {
            for id in [c.hit.id, paired_turn_id(c.hit.id)] {
                let edges = graph.incoming(id).into_iter();
                out.extend(
                    edges
                        .filter(|(_, e)| e.edge_type == EdgeType::Derived)
                        .map(|(source, _)| source),
                );
            }
        }
        out.into_iter()
    }

    /// Let the best fact drawn from a message change places with it where the
    /// message ranks higher (see [`crate::places`]).
    fn facts_for_their_messages(&self, candidates: &mut [Candidate]) {
        let nodes: Vec<&MemoryNode> = candidates.iter().map(|c| &c.node).collect();
        let mut restated = crate::places::restated(&nodes, |id| self.get_memory(id).ok());
        let scores: Vec<f32> = candidates.iter().map(|c| c.hit.score).collect();
        restated.sort_by(|a, b| scores[b.fact].total_cmp(&scores[a.fact]));
        let mut stood_for: HashSet<usize> = HashSet::new();
        for r in restated {
            if !stood_for.insert(r.message) {
                continue;
            }
            let own = scores[r.fact];
            let other = r.other_half.map_or(f32::MIN, |m| scores[m]);
            let place = scores[r.message].max(other);
            if place >= own {
                candidates[r.fact].hit.score = place.next_up();
            }
            if scores[r.message] > own {
                candidates[r.message].hit.score = own;
            }
        }
    }

    /// The turns directly before and after each of `from`.
    fn adjacent_turns<'c>(&self, from: impl Iterator<Item = &'c Candidate>) -> Vec<MemoryId> {
        let mut out = Vec::new();
        for c in from {
            let Some((key, Some(position))) = turn_place(&c.node) else {
                continue;
            };
            self.with_session_line(&key, |line| {
                out.extend(
                    line.iter()
                        .filter(|(p, _)| p.abs_diff(position) == 1)
                        .map(|(_, id)| *id),
                );
            });
        }
        out
    }
}

/// For each word asked for, whether `text` holds it or another form of it.
/// Forms are told by a shared start of at least four letters that covers all
/// but two of the shorter word ("works" and "work", "moved" and "moving").
fn words_held(asked: &[&str], text: &str) -> Vec<bool> {
    let mut text = text;
    if text.len() > MAX_COMPARED_BYTES {
        text = &text[..text.floor_char_boundary(MAX_COMPARED_BYTES)];
    }
    let words: HashSet<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_lowercase())
        .collect();
    let same = |a: &str, b: &str| {
        let shared = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
        let (a, b) = (a.chars().count(), b.chars().count());
        shared >= 4 && shared + 2 >= a.min(b) && shared + 3 >= a.max(b)
    };
    asked
        .iter()
        .map(|a| words.contains(*a) || words.iter().any(|w| same(a, w)))
        .collect()
}

fn holds_all_of(new: &[bool], old: &[bool]) -> bool {
    old.iter().zip(new).all(|(old, new)| *new || !*old)
}

fn last_word(text: &str) -> Option<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .rfind(|w| !w.is_empty())
        .map(str::to_lowercase)
}

/// The scope tags of a memory, in a stable order.
pub(crate) fn scope_tags(node: &MemoryNode) -> Vec<&str> {
    let mut tags: Vec<&str> = node
        .tags
        .iter()
        .map(String::as_str)
        .filter(|t| t.starts_with("scope:"))
        .collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

fn sort_candidates(candidates: &mut [Candidate]) {
    candidates.sort_by(|a, b| {
        b.hit
            .score
            .total_cmp(&a.hit.score)
            .then_with(|| b.salience.total_cmp(&a.salience))
            .then_with(|| b.node.created_at.cmp(&a.node.created_at))
            .then_with(|| b.hit.id.cmp(&a.hit.id))
    });
}

/// The tag and time filters of a request, for a candidate the index did not
/// filter itself.
fn passes_filters(node: &MemoryNode, req: &RecallRequest<'_>) -> bool {
    let has = |t: &&str| node.tags.iter().any(|n| n == t);
    let tags = req.tags.is_none_or(|tags| {
        if req.tags_or {
            tags.iter().any(has)
        } else {
            !tags.is_empty() && tags.iter().all(has)
        }
    });
    tags && req
        .time_range
        .is_none_or(|(start, end)| node.created_at >= start && node.created_at <= end)
}

/// Lift turns near a stronger match, see [`ContextBoostConfig`].
fn apply_context_boost(candidates: &mut [Candidate], cfg: &ContextBoostConfig) {
    let mut sessions: HashMap<SessionKey, Vec<(usize, Option<u64>)>> = HashMap::new();
    for (i, c) in candidates.iter().enumerate() {
        if let Some((key, position)) = turn_place(&c.node) {
            sessions.entry(key).or_default().push((i, position));
        }
    }
    for turns in sessions.into_values().filter(|t| t.len() > 1) {
        let relevance = |i: usize| candidates[i].hit.relevance;
        let mut lifts: Vec<(usize, f32)> = Vec::new();
        for &(i, position) in &turns {
            let own = relevance(i);
            let mut nearest = 0.0f32;
            let mut session = 0.0f32;
            for &(j, other) in &turns {
                if j == i || relevance(j) <= own {
                    continue;
                }
                session = session.max(relevance(j));
                if let (Some(p), Some(o)) = (position, other)
                    && p.abs_diff(o) == 1
                {
                    nearest = nearest.max(relevance(j));
                }
            }
            let boost = (cfg.neighbor_weight.max(0.0) * nearest
                + cfg.session_weight.max(0.0) * session)
                .min(cfg.max_boost);
            // Never past the match it is lifted by.
            let lift = ((1.0 - own) * boost).min(session - own);
            if lift > 0.0 {
                lifts.push((i, lift));
            }
        }
        lifts.sort_by(|a, b| {
            (relevance(b.0) + b.1)
                .total_cmp(&(relevance(a.0) + a.1))
                .then(a.0.cmp(&b.0))
        });
        lifts.truncate(cfg.max_per_session);
        for (i, lift) in lifts {
            candidates[i].hit.context_boost = lift;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_normal_matches_known_quantiles() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959_963_985),
            (0.01, -2.326_347_874),
            (0.9999, 3.719_016_485),
        ] {
            assert!(
                (mentedb_index::stats::inverse_normal(p) - z).abs() < 1e-6,
                "{p}"
            );
        }
    }

    #[test]
    fn the_noise_ceiling_rises_with_store_size_and_strictness() {
        let noise = NoiseLevel {
            mean: 0.1,
            std_dev: 0.05,
        };
        assert!((noise_ceiling(noise, 1, 0.5) - 0.1).abs() < 1e-6);
        let small = noise_ceiling(noise, 100, 0.5);
        let large = noise_ceiling(noise, 100_000, 0.5);
        assert!(small > 0.1 && large > small, "{small} {large}");
        assert!(noise_ceiling(noise, 100, 0.05) > small);
    }

    /// The noise of a large store passes the level of right answers. A match
    /// that answers do reach then still comes back, however large it is.
    #[test]
    fn a_large_store_does_not_silence_what_answers_look_like() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = MenteDb::open(dir.path()).unwrap();
        db.calibration = Some(crate::calibration::EmbedderCalibration {
            model: "test".into(),
            dimensions: 64,
            probe_version: crate::calibration::PROBE_VERSION,
            paraphrase_p25: 0.7,
            unrelated_p95: 0.2,
            dedup_cosine: 0.65,
            topical_floor: 0.2,
            noise_mean: Some(0.05),
            noise_std_dev: Some(0.08),
            questions: Some(crate::calibration::QuestionLevel {
                answer_mean: 0.44,
                answer_std_dev: 0.17,
                noise_mean: 0.05,
                noise_std_dev: 0.08,
            }),
        });
        let at = |cos: f32, axis: usize| {
            let mut e = vec![0.0f32; 64];
            e[0] = cos;
            e[axis] = (1.0 - cos * cos).sqrt();
            e
        };
        let nodes = (0..2_000)
            .map(|i| {
                MemoryNode::new(
                    AgentId::nil(),
                    MemoryType::Semantic,
                    format!("subject{i} detail{i}"),
                    at(if i == 0 { 0.15 } else { 0.02 }, 1 + i % 63),
                )
            })
            .collect();
        let ids = db.store_batch(nodes).unwrap();
        let mut query = vec![0.0f32; 64];
        query[0] = 1.0;
        let search = |query: &[f32]| {
            db.recall_detailed(&RecallRequest {
                options: HybridOptions {
                    may_abstain: true,
                    ..Default::default()
                },
                ..RecallRequest::new(query, 10)
            })
            .unwrap()
        };
        let out = search(&query);
        assert_eq!(out.hits.len(), 3);
        assert_eq!(out.hits[0].id, ids[0]);
        // No answer is this far off.
        query.iter_mut().for_each(|x| *x = -*x);
        assert!(search(&query).abstained);
    }
}
