//! # MenteDB: The Mind Database for AI Agents
//!
//! MenteDB is a purpose-built database engine for AI agent memory.
//! It's a cognition preparation engine that pre-digests knowledge
//! for single-pass transformer consumption.
//!
//! ## Core Concepts
//!
//! - **MemoryNode**: The atomic unit of knowledge (embeddings, graph, temporal, attributes)
//! - **MemoryEdge**: Typed, weighted relationships between memories
//! - **MemoryTier**: Cognitive inspired storage hierarchy (working, episodic, semantic, procedural, archival)
//! - **Context Assembly**: Token budget aware context building that respects attention patterns
//! - **MQL**: Mente Query Language for memory retrieval and manipulation
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use mentedb::prelude::*;
//! use mentedb::MenteDb;
//! use std::path::Path;
//!
//! let mut db = MenteDb::open(Path::new("./my-agent-memory")).unwrap();
//! // store, recall, relate, forget...
//! db.close().unwrap();
//! ```
//!
//! ## Feature Highlights
//!
//! - **Unified `process_turn`** pipeline: single call handles context retrieval,
//!   pain signals, episodic storage, write inference, phantom
//!   tracking, trajectory, speculative caching, and auto-maintenance (decay / archival / consolidation)
//! - Seven cognitive features: interference detection, pain signals, phantom tracking,
//!   speculative caching, stream monitoring, trajectory tracking, write inference
//! - HNSW vector index with hybrid search (vector + tags + temporal + salience)
//! - CSR/CSC knowledge graph with belief propagation
//! - Token budget aware context assembly with attention curve optimization
//! - MQL query language with vector, tag, temporal, and graph traversal support
//! - WAL based crash recovery with LZ4 compressed pages
//!
//! ## Repository
//!
//! Source code: <https://github.com/nambok/mentedb>

use std::path::{Path, PathBuf};

use mentedb_cognitive::EntityResolver;
use mentedb_cognitive::interference::{InterferenceDetector, InterferencePair};
use mentedb_cognitive::llm::EntityMergeGroup;
use mentedb_cognitive::pain::{PainRegistry, PainSignal};
use mentedb_cognitive::phantom::{PhantomConfig, PhantomMemory, PhantomTracker};
use mentedb_cognitive::speculative::{CacheEntry, CacheStats, SpeculativeCache};
use mentedb_cognitive::stream::{CognitionStream, StreamAlert, StreamConfig};
use mentedb_cognitive::trajectory::{TrajectoryNode, TrajectoryTracker};
use mentedb_cognitive::write_inference::{
    InferredAction, WriteInferenceConfig, WriteInferenceEngine,
};
use mentedb_consolidation::archival::{ArchivalConfig, ArchivalDecision, ArchivalPipeline};
use mentedb_consolidation::compression::{CompressedMemory, MemoryCompressor};
use mentedb_consolidation::consolidation::{ConsolidationCandidate, ConsolidationEngine};
use mentedb_consolidation::decay::{DecayConfig, DecayEngine};
use mentedb_context::{AssemblyConfig, ContextAssembler, ContextWindow, ScoredMemory};
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::{MemoryType, check_vector};
use mentedb_core::text::split_windows;
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};
use mentedb_core::{MemoryEdge, MemoryNode, MenteError, Passages};
use mentedb_embedding::provider::EmbeddingProvider;
use mentedb_graph::{GraphManager, PropagationConfig};
use mentedb_index::{FusionConfig, IndexManager, SimilaritySpread};
use mentedb_query::{Condition, Field, Filter, Mql, Operator, OrderBy, QueryPlan, Value};
use mentedb_storage::StorageEngine;
use parking_lot::RwLock;
use tracing::{debug, info, warn};

// Re-export sub-crates for direct access.

/// Engine version, derived from Cargo.toml at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Cognitive pipeline: speculative caching, trajectory tracking, inference.
pub use mentedb_cognitive as cognitive;
/// Consolidation, decay, and memory lifecycle management.
pub use mentedb_consolidation as consolidation;
/// Context assembly engine.
pub use mentedb_context as context;
/// Core types: MemoryNode, MemoryEdge, errors, config.
pub use mentedb_core as core;
/// Knowledge graph engine.
pub use mentedb_graph as graph;
/// Index structures for vector, tag, temporal, and salience search.
pub use mentedb_index as index;
/// MQL parser and query planner.
pub use mentedb_query as query;
/// Page based storage engine with WAL and buffer pool.
pub use mentedb_storage as storage;

/// What a change to one fact means for the memories that leaned on it.
pub mod aftermath;

/// Keeping forgotten what somebody asked to have forgotten.
pub mod forgotten;
/// What is known already, and how a project went.
pub mod history;
mod names;
pub use mentedb_core::names::Renamed;

mod places;
/// Unified process_turn orchestration.
pub mod process_turn;

/// The recall core: ranking, similarity, context boost, abstention.
pub mod recall;
pub use recall::{
    AbstentionConfig, ContextBoostConfig, NoiseLevel, RecallHit, RecallOrder, RecallOutcome,
    RecallRequest,
};

/// Engine-native injection attention (selection policy for context injection).
pub mod injection;

/// Embedder self-calibration: cosine thresholds derived from measured score
/// distributions instead of embedder-coupled absolute constants.
pub mod calibration;

/// LLM-driven memory consolidation (semantic dedup via a pluggable LlmJudge).
pub mod llm_consolidation;
pub use llm_consolidation::ConsolidationParams;

/// Sleeptime enrichment pipeline (requires `enrichment` feature).
#[cfg(feature = "enrichment")]
pub mod enrichment;

/// Optional second-pass reranking of recall results (off by default).
pub mod reranker;

/// Field updates, supersession, paged listing, per call hybrid recall options
/// and batched access statistics: the primitives a hosting server needs.
pub mod hosting;
pub use hosting::{HybridOptions, MemoryPage, MemoryPatch};
pub use in_view::{Correction, InView, ViewChange};
pub use intentions::IntentionConfig;
pub use opening::OpeningConfig;
pub use situations::SituationConfig;
pub use use_links::{InjectionOutcome, UseLinkConfig};

/// Maximal Marginal Relevance: an optional diversity pass over recall results
/// (off by default; enabled by `CognitiveConfig::mmr_lambda` below 1.0).
pub(crate) mod mmr;

/// Memories that come up in the situations they are for.
pub mod situations;

/// Things to do later, and when they come up.
pub mod intentions;
/// Questions about the memories themselves: what was done last, what is known
/// about the user.
pub mod opening;

/// What a reader was told that is no longer so.
pub mod in_view;

/// Links between memories, learned from replies that used them together.
pub mod use_links;

/// Top k for `ORDER BY salience DESC LIMIT k` MQL scans without loading
/// every candidate.
pub(crate) mod salience_topk;
pub use salience_topk::{SalienceWarmConfig, SalienceWarmReport};

/// Structured export: fill a JSON schema from memories via an embedder-supplied LLM.
pub mod export;

/// Agent file ingestion: instruction files become on demand memories.
pub mod agent_file;

/// Verified erase: cascade over derived memories, on disk scrub, receipt.
pub mod erase;
pub use erase::{
    EraseOptions, EraseReason, ErasedMemory, ErasureReceipt, OnRemoved, OwnerErasureReceipt,
    ScrubSteps, SessionErasureReceipt, Verification,
};

/// Backend for the client side memory tool: `/memories` file commands mapped
/// onto memories, scoped per agent and user.
pub mod memory_tool;

/// Write time provenance: stamping it on first write, keeping it on every
/// later one, deriving it for engine made memories, and finding memories by
/// session and source through the bitmap index.
pub mod provenance;
pub use mentedb_core::change::{Change, ChangeKind, ChangedBy};
pub use mentedb_core::forgotten::Forgotten;
pub use mentedb_core::intention::{Intention, IntentionChange, IntentionState};
pub use mentedb_core::provenance::{Provenance, SourceKind, Speaker, Status};
pub use provenance::ProvenanceFilter;

/// Lease-based elastic sharding: places each account on exactly one node and
/// coordinates ownership so a fleet can scale horizontally. The engine owns the
/// placement and coordination logic; the embedder supplies the lease and
/// membership storage via the `LeaseStore` and `NodeRegistry` traits.
pub mod sharding;

/// Commonly used types, re-exported for convenience.
pub mod prelude {
    pub use mentedb_core::edge::EdgeType;
    pub use mentedb_core::error::MenteResult;
    pub use mentedb_core::memory::MemoryType;
    pub use mentedb_core::types::*;
    pub use mentedb_core::{MemoryEdge, MemoryNode, MemoryTier, MenteError};

    pub use crate::MenteDb;
}

use mentedb_storage::PageId;
/// Mapping from MemoryId to the storage PageId where it lives.
use std::collections::HashMap;

/// Configuration for sleeptime enrichment pipeline.
///
/// Enrichment runs BETWEEN conversations, never in the hot path.
/// The engine tracks state and provides candidates; callers invoke
/// the async LLM pipeline when ready.
#[derive(Debug, Clone)]
pub struct EnrichmentConfig {
    /// Whether enrichment is enabled. Default: false (opt-in).
    pub enabled: bool,
    /// Run enrichment after this many process_turn calls. Default: 50.
    pub trigger_interval: u64,
    /// Minimum confidence for extracted memories to be stored. Default: 0.6.
    pub min_confidence: f32,
    /// Maximum confidence for enrichment-generated memories. Default: 0.7.
    pub max_enrichment_confidence: f32,
    /// Whether to generate a user model summary. Default: false.
    pub enable_user_model: bool,
    /// Embedding similarity threshold to merge entities. Default: 0.7.
    pub entity_merge_threshold: f32,
    /// Embedding similarity below which entities are kept separate. Default: 0.4.
    pub entity_separate_threshold: f32,
    /// Attribute keys copied from the source memories onto every derived
    /// memory (facts, entities, communities), so caller supplied provenance
    /// (a document id, a channel) follows the knowledge derived from it. The
    /// first source carrying a key wins. Default: none.
    pub copy_source_attributes: Vec<String>,
    /// Memory types enrichment reads as candidates. Default: episodic only.
    /// Derived memories (tagged `source:enrichment`) are never candidates.
    pub candidate_types: Vec<MemoryType>,
    /// Most bytes of conversation sent to extraction in one call. A longer
    /// batch is read in several calls, never cut. Default: 24000.
    pub max_extraction_bytes: usize,
}

impl Default for EnrichmentConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            trigger_interval: 50,
            min_confidence: 0.6,
            max_enrichment_confidence: 0.7,
            enable_user_model: false,
            entity_merge_threshold: 0.7,
            entity_separate_threshold: 0.4,
            copy_source_attributes: Vec::new(),
            candidate_types: vec![MemoryType::Episodic],
            max_extraction_bytes: 24_000,
        }
    }
}

/// Result of running the enrichment pipeline.
#[derive(Debug, Clone, Default)]
pub struct EnrichmentResult {
    /// Number of new memories stored from extraction.
    pub memories_stored: usize,
    /// Number of entity nodes created or updated.
    pub entities_processed: usize,
    /// Number of edges created (Derived, Related, PartOf).
    pub edges_created: usize,
    /// Number of memories skipped as duplicates.
    pub duplicates_skipped: usize,
    /// Number of contradictions detected.
    pub contradictions_found: usize,
    /// Turn ID at which enrichment was completed.
    pub completed_at_turn: u64,
    /// Number of entity links created (Related edges between same-name entities).
    pub entities_linked: usize,
    /// Number of entity pairs left ambiguous (below merge threshold).
    pub entities_ambiguous: usize,
}

/// Result of a single entity linking run.
#[derive(Debug, Clone, Default)]
pub struct EntityLinkResult {
    /// Number of entity pairs linked with Related edges.
    pub linked: usize,
    /// Number of entity pairs tagged as ambiguous (MaybeRelated).
    pub ambiguous: usize,
    /// Number of edges created.
    pub edges_created: usize,
}

/// Outcome of a standing-rules (`scope:always`) cleanup pass.
#[derive(Debug, Clone, Default)]
pub struct PruneReport {
    /// Total `scope:always` memories found before cleanup.
    pub total_always: usize,
    /// Number of exact-content duplicate groups collapsed.
    pub duplicate_groups: usize,
    /// Exact-duplicate always-rules removed (the healthiest copy was kept).
    pub pruned: Vec<MemoryId>,
    /// Auto-pinned always-rules un-pinned (the `scope:always` tag removed, the
    /// memory kept so it is still recalled by relevance).
    pub unpinned: Vec<MemoryId>,
    /// Standing rules demoted because the list exceeded `always_max` (lowest
    /// salience first). Included in `unpinned`; counted separately for visibility.
    pub capped: usize,
}

/// EMA smoothing window for the op-latency metrics:
/// `new = (cur * (N-1) + sample) / N`. Larger N is smoother and lets a one-off
/// spike (e.g. a cold path) decay more slowly. Metrics-only, not a cognitive
/// heuristic.
const LATENCY_EMA_WINDOW: u64 = 8;

/// A point-in-time snapshot of engine metrics for a `/metrics` exporter. Cheap to
/// take: counters are atomic loads and sizes are O(1) index/graph/page lookups, so
/// a scrape does not scan the corpus.
#[derive(Debug, Clone, Copy, Default)]
pub struct DbMetrics {
    /// Memories stored on this node.
    pub memory_count: u64,
    /// Lifetime store operations (writes).
    pub stores: u64,
    /// Lifetime memories loaded from storage by id (`get_memory`).
    pub memory_loads: u64,
    /// Lifetime recall/query operations (reads).
    pub recalls: u64,
    /// EMA of recent store op latency, microseconds. 0 until the first store.
    pub avg_store_latency_us: u64,
    /// EMA of recent hybrid-search op latency, microseconds. 0 until the first
    /// search.
    pub avg_search_latency_us: u64,
    /// Record cache hits.
    pub buffer_pool_hits: u64,
    /// Record cache misses (reads from the record file).
    pub buffer_pool_misses: u64,
    /// Record cache CLOCK evictions.
    pub buffer_pool_evictions: u64,
    /// Records currently cached.
    pub buffer_pool_pages: u64,
    /// Bytes charged by the cached records.
    pub cache_bytes: u64,
    /// Record cache capacity in bytes.
    pub cache_capacity_bytes: u64,
    /// On-disk size of the record file in bytes.
    pub storage_bytes: u64,
    /// Blocks in the record file (`mentedb_storage::BLOCK_SIZE` bytes each).
    pub page_count: u64,
    /// Bytes read from the record file since open.
    pub storage_bytes_read: u64,
    /// Vectors in the HNSW index.
    pub vector_index_size: u64,
    /// Nodes in the memory graph.
    pub graph_nodes: u64,
    /// Pinned standing rules (scope:always).
    pub standing_rules: u64,
}

/// A confirmed entity resolution from an external resolver (LLM).
///
/// Used to feed LLM entity resolution results back into the engine
/// so it can create graph edges and update the EntityResolver cache.
#[derive(Debug, Clone)]
pub struct EntityLinkResolution {
    /// The canonical entity name decided by the resolver.
    pub canonical: String,
    /// All aliases that map to this canonical name.
    pub aliases: Vec<String>,
    /// Confidence in this resolution (0.0 to 1.0).
    pub confidence: f32,
}

/// A pair of entity names that the LLM confirmed are DIFFERENT entities.
#[derive(Debug, Clone)]
pub struct EntitySeparation {
    pub name_a: String,
    pub name_b: String,
}

/// What [`MenteDb::store_with_outcome`] did with a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOutcome {
    /// Written under its own id.
    Stored,
    /// Not written: it duplicates the existing memory `of`.
    Duplicate { of: MemoryId },
}
/// Most texts sent to the embedder in one call. Providers limit both the
/// number of inputs and the size of a request.
const EMBED_CHUNK: usize = 64;

/// Embed `texts` in one call, one usable vector for each or an error.
fn embed_exactly(embedder: &dyn EmbeddingProvider, texts: &[&str]) -> MenteResult<Vec<Vec<f32>>> {
    let vectors = embedder.embed_batch(texts)?;
    if vectors.len() != texts.len() {
        return Err(MenteError::Storage(format!(
            "embedder returned {} vectors for {} texts",
            vectors.len(),
            texts.len()
        )));
    }
    vectors.iter().try_for_each(|v| check_vector(v))?;
    Ok(vectors)
}

/// Most memories a vector query with a WHERE clause loads while looking for
/// enough that pass it.
const MAX_FILTERED_FETCH: usize = 4096;

/// Agents and users whose conversation is followed at once, and how many of
/// their turns.
const MAX_OWNED_TRAJECTORIES: usize = 512;
const MAX_OWNED_TURNS: usize = 50;
/// Nearest memories a new memory is compared with for contradictions and links.
const WRITE_INFERENCE_CANDIDATES: usize = 20;
/// Nearest memories a new memory is compared with for duplicates.
const DUPLICATE_CANDIDATES: usize = 5;

/// Configuration for the cognitive engine subsystems.
#[derive(Debug, Clone)]
pub struct CognitiveConfig {
    /// Whether write inference (auto-edges, contradiction detection) is enabled on store.
    pub write_inference: bool,
    /// Whether salience decay is applied during retrieval.
    pub decay_on_recall: bool,
    /// Whether pain tracking is enabled.
    pub pain_tracking: bool,
    /// Whether interference detection is available.
    pub interference_detection: bool,
    /// Whether phantom tracking is enabled.
    pub phantom_tracking: bool,
    /// Whether speculative caching is enabled.
    pub speculative_cache: bool,
    /// Whether archival evaluation is available.
    pub archival_evaluation: bool,
    /// Similar memories are merged by themselves, on the first turn after this
    /// many hours since the last time. 0 turns it off, for a host that calls
    /// [`MenteDb::consolidate_similar`] on its own schedule.
    pub consolidate_every_hours: u64,
    /// Memories carrying any of these tags never fade and are never archived
    /// (pinned memories). Default: `scope:always`.
    pub decay_exempt_tags: Vec<String>,
    /// Configuration for the write inference engine. Its
    /// `belief_propagation_enabled` and `belief_propagation_min_delta` decide
    /// when a confidence change is propagated.
    pub inference_config: WriteInferenceConfig,
    /// How a propagated confidence change spreads: which edge types it walks
    /// (default `Caused` and `Supports`), the damping per edge type, the
    /// depth limit, the smallest per memory change, and the most memories one
    /// change may touch.
    pub belief_propagation: PropagationConfig,
    /// Configuration for the decay engine.
    pub decay_config: DecayConfig,
    /// Configuration for phantom tracking.
    pub phantom_config: PhantomConfig,
    /// Configuration for the archival pipeline.
    pub archival_config: ArchivalConfig,
    /// Configuration for the cognition stream.
    pub stream_config: StreamConfig,
    /// Configuration for sleeptime enrichment.
    pub enrichment_config: EnrichmentConfig,
    /// Similarity threshold for interference detection.
    pub interference_threshold: f32,
    /// Maximum trajectory turns to track.
    pub trajectory_max_turns: usize,
    /// Maximum speculative cache entries.
    pub speculative_cache_size: usize,
    /// Cosine similarity threshold for a query to hit a speculative cache entry.
    pub speculative_embedding_threshold: f32,
    /// Keyword-overlap threshold for a query to hit a speculative cache entry.
    pub speculative_keyword_threshold: f32,
    /// Share of the ranking score that comes from decayed salience, in
    /// `[0, 1]`. Relevance makes up the rest, so with weight `w` salience and
    /// age can only reorder memories whose relevance differs by less than
    /// `w / (1 - w)`. Ignored when `decay_on_recall` is off.
    pub recall_salience_weight: f32,
    /// Among conversation turns of the same shape with different values, or
    /// events about one subject, the newer is placed above the older only when
    /// its relevance is at most this much lower. Facts of the same shape always come newest first.
    pub turn_version_gap: f32,
    /// Among facts about the same subject, the newer is placed above the older
    /// when its relevance is at most this much lower. A change told in other
    /// words often matches the question a little less well than the old value.
    pub subject_version_gap: f32,
    /// How far apart in time, in microseconds, two such memories must be.
    /// Facts taken from one message are stored moments apart, and which of
    /// them was written first means nothing.
    pub subject_version_min_apart_us: u64,
    /// How strongly a match lifts the turns around it in recall.
    pub context_boost: ContextBoostConfig,
    /// When a long memory gets a vector per passage.
    pub passages: PassageConfig,
    /// How memories that say when they matter are woken.
    pub situations: SituationConfig,
    /// When things to do later come up.
    pub intentions: IntentionConfig,
    /// What a new session opens with (see [`opening`]).
    pub opening: OpeningConfig,
    /// How memories used together bring each other along.
    pub use_links: UseLinkConfig,
    /// When injection and turn recall return nothing instead of a weak match.
    pub abstention: AbstentionConfig,
    /// Recall relevance penalty for a memory from a DIFFERENT project than the
    /// query's current project (0.0 = off, 1.0 = hard isolation). A weighted
    /// signal, not a filter: a strongly-relevant cross-project memory still
    /// surfaces, ranked below the current project's; global (un-projected) and
    /// same-project memories are never penalized. Applied only when the caller
    /// passes a current project (None = search across all projects).
    pub project_scope_penalty: f32,
    /// Candidate-pool multiplier for the optional hybrid-recall reranker: when a
    /// reranker is installed, recall fetches `rerank_pool_factor * k` candidates
    /// before reranking and truncating to k, so the reranker can promote a
    /// relevant hit that the first pass ranked outside the top k. Ignored when no
    /// reranker is installed. Minimum effective value is 1.
    pub rerank_pool_factor: usize,
    /// Diversity weight for the optional MMR pass on hybrid recall, in `[0, 1]`.
    /// `1.0` (the default) disables it, ranking on relevance alone. Below 1.0,
    /// recall greedily balances relevance against novelty so near-duplicate
    /// memories do not all fill the context budget: `0.7` trims obvious
    /// duplicates, `0.5` diversifies harder. Runs after any reranker, over the
    /// same over-fetched pool, so it can pull a distinct memory into the top k.
    pub mmr_lambda: f32,
    /// An injection recall at or above this many milliseconds logs its phase
    /// timings and how many memories each phase loaded.
    pub slow_recall_log_ms: u64,
    /// Maximum pain signals to retain.
    pub pain_max_warnings: usize,
    /// Configuration for injection attention selection.
    pub injection_config: injection::InjectionConfig,
    /// How many hot flushes may pass before index and graph snapshots are
    /// rewritten. Durability comes from the WAL checkpoint on every flush;
    /// snapshots only accelerate reopen, and open reconciles stale ones, so
    /// rewriting them per flush just multiplies fsync cost.
    pub flush_snapshot_interval: u32,
    /// Whether recall boosts memories linked (in the graph) to an entity named in
    /// the query. Off by default: it only helps corpora that have run enrichment
    /// (so entity nodes and their `Derived` edges exist), and its ranking effect
    /// should be A/B measured before it is turned on broadly.
    pub entity_boost_enabled: bool,
    /// Score added to a candidate that a query-named entity links to. Applied on
    /// top of the fused recall score, so it is calibrated against that scale.
    pub entity_boost_weight: f32,
    /// Whether storing a `scope:always` (standing rule) memory that is near
    /// identical to an existing standing rule is skipped instead of inserted, so
    /// re-pinning the same rule can never grow the always-list.
    pub always_dedup: bool,
    /// Cosine similarity at or above which a new standing rule counts as a
    /// duplicate of an existing one.
    pub always_dedup_threshold: f32,
    /// Maximum standing rules (`scope:always`) to keep pinned. `prune_standing_rules`
    /// demotes the excess (lowest salience first) to ordinary memories, and
    /// injection never force-injects more than this, so the always-list, and the
    /// prompt budget it consumes, stay bounded. The `user_profile` rule is always
    /// kept and does not count against this.
    pub always_max: usize,
    /// Whether storing a regular memory that is a near-identical paraphrase of
    /// an existing same-owner memory is skipped instead of inserted. Repeated
    /// extraction of the same conversation produces reworded copies of one fact
    /// ("User is building TaskPilot with Next.js" / "The user builds TaskPilot
    /// using Next.js"); without this they pile up, dilute recall, and waste
    /// context tokens. Two gates must BOTH pass, so a genuine value update
    /// (high cosine but a changed value token) is never swallowed and still
    /// reaches the write-inference supersession rule.
    pub memory_dedup: bool,
    /// Cosine similarity at or above which a regular memory can count as a
    /// paraphrase duplicate (first gate).
    pub memory_dedup_threshold: f32,
    /// Minimum token-set jaccard overlap between the two contents (second
    /// gate). Value updates share a frame but swap a value token, which drops
    /// them below this and keeps them storable.
    pub memory_dedup_token_overlap: f32,
    /// Token-set jaccard overlap gate for the OFFLINE dedup sweep, looser than
    /// the write-time gate so it catches reworded paraphrases that already
    /// accumulated. Safe to loosen here only because the sweep also applies a
    /// value-update structural guard, so a correction is never merged even
    /// when its overlap clears this bar. The write hot path keeps the strict
    /// `memory_dedup_token_overlap`.
    pub sweep_dedup_token_overlap: f32,
    /// Whether to derive the cosine-based thresholds (paraphrase dedup,
    /// standing-rule dedup, value-update floor) from the installed embedder's
    /// measured score distributions at open. Absolute cosine constants are
    /// embedder-coupled and have twice silently disabled cognition in
    /// production; calibration replaces them with distribution-derived values
    /// and keeps the configured defaults when the embedder cannot separate
    /// paraphrase from noise.
    pub calibration_enabled: bool,
    /// Action recall: minimum semantic similarity between the meaning of an
    /// action about to happen and a memory, below which the memory does not
    /// bear on the action. `recall_for_action` is ordinary semantic recall
    /// re-ranked by how strongly a memory governs behavior, never a tag lookup.
    pub action_min_similarity: f32,
    /// Action recall: candidate over-fetch multiple. Recall pulls
    /// `action_overfetch * k` by raw similarity, then re-ranks by governing
    /// weight and truncates to k, so a strongly-governing memory ranked just
    /// outside the top-k by cosine alone can still surface.
    pub action_overfetch: usize,
    /// Action recall: per memory-type weight for how strongly that kind of
    /// memory governs an action about to happen. Procedures, corrections, and
    /// anti-patterns govern; facts inform; past events least. This encodes
    /// "what I know that bears on doing this" as cognition over the type
    /// system, not a hardcoded action vocabulary. Order matches `MemoryType`:
    /// [episodic, semantic, procedural, anti_pattern, reasoning, correction].
    pub action_type_weights: [f32; 6],
    /// Action recall: relevance added to a candidate that shares a keyword
    /// with the action text (a BM25/lexical signal). This is what keeps action
    /// recall working when the embedder is weak or a non-semantic fallback: a
    /// rule about "git commit" is still found by the words when the vector is
    /// noise. A candidate is admitted on EITHER a semantic signal (cosine over
    /// `action_min_similarity`) OR a lexical one (a shared keyword).
    pub action_keyword_weight: f32,
    /// Action recall: minimum token length for a word to count as a shared
    /// keyword, so short glue tokens ("to", "-c") do not create matches.
    pub action_keyword_min_len: usize,
    /// Tags that mark a memory as internal working material to leave out of the
    /// dashboard scope counts (raw turns, action captures, entity index nodes).
    /// The host supplies its own spellings; the engine does not hardcode them.
    pub hidden_count_tags: Vec<String>,
    /// Result count for an MQL scan plan that carries no LIMIT. The parser
    /// always fills one in, so this applies to plans built or deserialized
    /// directly.
    pub mql_default_limit: usize,
    /// A memory whose attribute of this name is boolean `true` is exempt from
    /// decay and archival, like one carrying a `decay_exempt_tags` tag.
    /// `None` turns the attribute check off. Default: `decay_exempt`.
    pub decay_exempt_attribute: Option<String>,
    /// Whether hybrid search hits refresh `accessed_at` and `access_count`.
    /// Off by default. The refresh is batched in memory and written at the
    /// next flush, never per hit, so a crash before that flush loses only
    /// these access statistics.
    pub refresh_access_on_search: bool,
    /// Whether `ORDER BY salience DESC` MQL scans take the top k walk
    /// (candidates visited in descending order of their decayed salience,
    /// computed from cached decay inputs, stopping once none can enter the
    /// top k) instead of loading every candidate. Results are identical
    /// either way. Default on.
    pub mql_salience_top_k: bool,
    /// Storage engine settings: record cache budget in bytes, WAL checkpoint
    /// threshold, largest record. A host with spare memory raises
    /// `storage.cache_bytes` toward the database size so maintenance sweeps,
    /// salience warms and MQL scans read each memory from disk once.
    pub storage: mentedb_core::config::StorageConfig,
}

/// How a long text is cut into passages, each with a vector of its own.
///
/// An embedding model reads the start of a text and averages it, so one vector
/// says little about a fact late in a long reply.
#[derive(Debug, Clone, PartialEq)]
pub struct PassageConfig {
    /// Texts longer than this many bytes get passages.
    pub from_bytes: usize,
    /// Length of a passage in bytes. Cuts fall on line breaks or spaces.
    pub bytes: usize,
    /// Most passages per memory; longer texts get longer ones. 0 turns
    /// passages off.
    pub max: usize,
}

impl Default for PassageConfig {
    fn default() -> Self {
        Self {
            from_bytes: 768,
            bytes: 512,
            max: 64,
        }
    }
}

impl Default for CognitiveConfig {
    fn default() -> Self {
        Self {
            write_inference: true,
            decay_on_recall: true,
            pain_tracking: true,
            interference_detection: true,
            phantom_tracking: true,
            speculative_cache: true,
            archival_evaluation: true,
            consolidate_every_hours: 24,
            decay_exempt_tags: vec!["scope:always".to_string()],
            inference_config: WriteInferenceConfig::default(),
            belief_propagation: PropagationConfig::default(),
            decay_config: DecayConfig::default(),
            phantom_config: PhantomConfig::default(),
            archival_config: ArchivalConfig::default(),
            stream_config: StreamConfig::default(),
            enrichment_config: EnrichmentConfig::default(),
            interference_threshold: 0.8,
            trajectory_max_turns: 100,
            speculative_cache_size: 32,
            speculative_embedding_threshold: 0.5,
            speculative_keyword_threshold: 0.4,
            recall_salience_weight: 0.05,
            turn_version_gap: 0.1,
            subject_version_gap: 0.2,
            subject_version_min_apart_us: 1_000_000,
            context_boost: ContextBoostConfig::default(),
            passages: PassageConfig::default(),
            situations: SituationConfig::default(),
            intentions: IntentionConfig::default(),
            opening: OpeningConfig::default(),
            use_links: UseLinkConfig::default(),
            abstention: AbstentionConfig::default(),
            project_scope_penalty: 0.5,
            rerank_pool_factor: 4,
            mmr_lambda: 1.0,
            slow_recall_log_ms: 1000,
            pain_max_warnings: 5,
            injection_config: injection::InjectionConfig::default(),
            flush_snapshot_interval: 8,
            entity_boost_enabled: false,
            entity_boost_weight: 0.15,
            always_dedup: true,
            always_dedup_threshold: 0.95,
            always_max: 30,
            memory_dedup: true,
            memory_dedup_threshold: 0.97,
            memory_dedup_token_overlap: 0.85,
            sweep_dedup_token_overlap: 0.55,
            calibration_enabled: true,
            action_min_similarity: 0.3,
            action_overfetch: 5,
            // episodic, semantic, procedural, anti_pattern, reasoning, correction
            action_type_weights: [0.3, 0.5, 1.0, 1.0, 0.7, 1.0],
            action_keyword_weight: 0.5,
            action_keyword_min_len: 3,
            hidden_count_tags: Vec::new(),
            mql_default_limit: 20,
            decay_exempt_attribute: Some("decay_exempt".to_string()),
            refresh_access_on_search: false,
            mql_salience_top_k: true,
            storage: mentedb_core::config::StorageConfig::default(),
        }
    }
}

/// The unified database facade for MenteDB.
///
/// `MenteDb` coordinates storage, indexing, graph relationships, query parsing,
/// context assembly, and cognitive subsystems into a single coherent API.
///
/// All internal state is protected by fine-grained locks, so every public method
/// takes `&self`. This allows `Arc<MenteDb>` to be shared across threads without
/// an external `RwLock`.
/// Per-owner/type/scope memory counts, excluding hidden (internal working)
/// tags, maintained incrementally so the dashboard scope tree and stats read
/// them in O(1) rather than scanning every memory. String keys keep it
/// JSON-persistable; it is grounded by a full recount only when no snapshot
/// exists (owner and type are not otherwise indexed, so a recount costs a full
/// load and must be avoided on the read path and on every open).
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScopeCounts {
    /// Non-hidden memories in total.
    pub total: u64,
    /// Memories with no owner (nil user and agent): the shared/global pool.
    pub global: u64,
    /// Memories tagged `scope:always`.
    pub always: u64,
    /// Count by memory type name (lowercased, `anti_pattern` normalized).
    pub by_type: HashMap<String, u64>,
    /// Count by end-user owner (uuid string).
    pub by_user: HashMap<String, u64>,
    /// Count by agent owner (uuid string).
    pub by_agent: HashMap<String, u64>,
    /// Count by `"user_uuid|agent_uuid"` pair.
    pub by_user_agent: HashMap<String, u64>,
    /// Count by project name (from `scope:project:` tags).
    pub by_project: HashMap<String, u64>,
    /// Count by creation month (`YYYY-MM`, UTC) for the growth timeline. A
    /// memory's creation month never changes, so this is exact and maintained
    /// incrementally like the rest, giving the dashboard an O(1) growth chart
    /// and an exact "this month" figure without a scan.
    pub growth: HashMap<String, u64>,
}

impl ScopeCounts {
    fn type_name(t: MemoryType) -> String {
        format!("{t:?}")
            .to_lowercase()
            .replace("antipattern", "anti_pattern")
    }

    /// `YYYY-MM` (UTC) for a microsecond timestamp, computed without a calendar
    /// dependency via Howard Hinnant's `civil_from_days`. Matches the platform's
    /// `chrono` `%Y-%m` formatting so the growth keys line up across the wire.
    fn month_key(micros: u64) -> String {
        let days = (micros / 1_000_000) as i64 / 86_400;
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if m <= 2 { y + 1 } else { y };
        format!("{y:04}-{m:02}")
    }

    /// Fold one node into the counts with `sign` (+1 on store, -1 on forget).
    /// Nodes carrying any `hidden` tag are internal working material and are
    /// never counted, exactly as the dashboard excludes them.
    fn apply(&mut self, node: &MemoryNode, sign: i64, hidden: &[String]) {
        if node.tags.iter().any(|t| hidden.iter().any(|h| h == t)) {
            return;
        }
        fn bump(m: &mut HashMap<String, u64>, k: String, sign: i64) {
            let e = m.entry(k).or_insert(0);
            *e = (*e as i64 + sign).max(0) as u64;
            if *e == 0 {
                // Keep the map bounded: a dimension that empties is dropped.
            }
        }
        let adj = |v: u64| -> u64 { (v as i64 + sign).max(0) as u64 };
        self.total = adj(self.total);
        bump(&mut self.by_type, Self::type_name(node.memory_type), sign);
        bump(&mut self.growth, Self::month_key(node.created_at), sign);
        if node.user_id.is_nil() && node.agent_id.is_nil() {
            self.global = adj(self.global);
        } else {
            bump(&mut self.by_user, node.user_id.to_string(), sign);
            bump(&mut self.by_agent, node.agent_id.to_string(), sign);
            bump(
                &mut self.by_user_agent,
                format!("{}|{}", node.user_id, node.agent_id),
                sign,
            );
        }
        for tag in &node.tags {
            if tag == "scope:always" {
                self.always = adj(self.always);
            } else if let Some(p) = tag.strip_prefix("scope:project:") {
                bump(&mut self.by_project, p.to_string(), sign);
            }
        }
    }
}

/// The whole-tenant analytics that cannot be a pure count: the decayed-salience
/// health distribution (a continuous function of now, so it drifts with no write
/// event and has no exact sub-linear real-time aggregate under the decay +
/// access-bonus + clamp formula), the recall-count usage sums, and the entity and
/// community totals. These require one pass over the tenant, so instead of
/// scanning on the read path they are materialized by the background maintenance
/// sweep (which already walks every node for archival) and served O(1). With a
/// multi-day salience half-life the histogram moves under a percent per hour, so a
/// snapshot refreshed each sweep is exact on the chart. Persisted per tenant so a
/// cold reopen serves it from disk rather than rescanning.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct StatsSnapshot {
    /// When this snapshot was computed (micros since epoch).
    pub computed_at_us: u64,
    /// Non-hidden memories counted at snapshot time (for staleness/debug).
    pub count: u64,
    /// Mean decayed salience across non-hidden memories.
    pub avg_health: f64,
    /// Decayed-salience histogram: 5 buckets from 0.0-0.2 up to 0.8-1.0.
    pub health_distribution: Vec<u64>,
    /// Total recalls (access counts summed) per project scope.
    pub project_usage: HashMap<String, u64>,
    /// Total recalls per scope kind (always vs contextual).
    pub scope_usage: HashMap<String, u64>,
    /// Distinct entity names in the tenant (nil-owner pool).
    pub entities: u64,
    /// Community summary memories in the tenant (nil-owner pool).
    pub communities: u64,
}

pub struct MenteDb {
    storage: StorageEngine,
    index: IndexManager,
    graph: GraphManager,
    /// O(1) dashboard counts (scope tree, stats, non-internal total),
    /// maintained on store/forget. See [`ScopeCounts`].
    scope_counts: RwLock<ScopeCounts>,
    /// False until [`Self::scope_counts`] has grounded the counts by a one-time
    /// recount; store/forget only adjust the counts once they are ready, so a
    /// write before the first read is folded in by that recount, not lost.
    scope_counts_ready: std::sync::atomic::AtomicBool,
    /// Serializes the grounding recount: concurrent first readers wait for one
    /// recount instead of each walking every memory at once.
    scope_recount: parking_lot::Mutex<()>,
    /// Maps memory IDs to their storage page IDs for retrieval.
    page_map: RwLock<HashMap<MemoryId, PageId>>,
    /// Embedding, validity and owner of the memories that decide whether an
    /// activity mode is active (`trigger:` rules and `mode-exemplar:` turns),
    /// so mode activation on every injection recall is dot products in memory
    /// instead of a storage load per memory (thousands on large accounts).
    /// Filled on first use, dropped for a memory whenever it is written.
    mode_probes: RwLock<HashMap<MemoryId, crate::injection::ProbeSlot>>,
    /// Per memory decay inputs (base salience, timestamps, access count,
    /// exemption) that the `ORDER BY salience DESC` top k walk orders by.
    /// Filled when a walk loads a memory, dropped whenever it is written.
    salience_bounds: RwLock<HashMap<MemoryId, crate::salience_topk::BoundSlot>>,
    /// Serializes writes of `salience_bounds.bin` (snapshots, quick close and
    /// a finished warm can each write it, and they share one temp file).
    salience_bounds_save: parking_lot::Mutex<()>,
    /// Hot flushes since the last snapshot write; see flush_snapshot_interval.
    flushes_since_snapshot: std::sync::atomic::AtomicU32,
    /// Lifetime count of store operations (metrics).
    stores: std::sync::atomic::AtomicU64,
    memory_loads: std::sync::atomic::AtomicU64,
    /// Lifetime count of recall/query operations (metrics).
    recalls: std::sync::atomic::AtomicU64,
    /// EMA of store op latency, microseconds (metrics). 0 until the first store.
    store_latency_us: std::sync::atomic::AtomicU64,
    /// EMA of hybrid-search op latency, microseconds (metrics). 0 until the first
    /// search.
    search_latency_us: std::sync::atomic::AtomicU64,
    /// Expected embedding dimension (0 = no validation).
    embedding_dim: usize,
    /// Database directory path for persistence.
    path: PathBuf,
    /// Optional embedding provider for auto-embedding on store and search.
    embedder: Option<Box<dyn EmbeddingProvider>>,
    /// Distribution-derived thresholds for the installed embedder, when
    /// calibration succeeded. None means configured defaults are in effect.
    calibration: Option<calibration::EmbedderCalibration>,
    /// Optional second-pass reranker applied to the fused candidate pool on the
    /// hybrid recall path. None (the default) leaves recall a pure vector/BM25 +
    /// decay ranking; when set, a larger pool is fetched and reordered by this
    /// reranker before truncating to k. See [`reranker`](crate::reranker).
    reranker: Option<Box<dyn crate::reranker::Reranker>>,
    /// Cognitive engine configuration.
    cognitive_config: CognitiveConfig,
    /// Write inference engine for auto-edge creation and contradiction detection.
    write_inference: WriteInferenceEngine,
    /// Decay engine for salience management.
    decay: DecayEngine,
    /// Consolidation engine for memory merging.
    consolidation: ConsolidationEngine,
    /// Pain registry for tracking recurring failures.
    pain: RwLock<PainRegistry>,
    /// Trajectory tracker for conversation patterns.
    trajectory: RwLock<TrajectoryTracker>,
    /// The same for turns of one agent or user, so that what is expected next
    /// for one never tells another what they talked about.
    owned_trajectories: RwLock<HashMap<(AgentId, UserId), TrajectoryTracker>>,
    /// Cognition stream for token-level monitoring.
    stream: CognitionStream,
    /// Phantom tracker for detecting referenced-but-missing knowledge.
    phantom: RwLock<PhantomTracker>,
    /// Speculative cache for pre-fetching likely-needed memories.
    speculative: RwLock<SpeculativeCache>,
    /// Interference detector for finding confusable memories.
    interference: InterferenceDetector,
    /// Entity resolver for canonical name resolution.
    entity_resolver: RwLock<EntityResolver>,
    /// Memory compressor for content summarization.
    compressor: MemoryCompressor,
    /// Archival pipeline for lifecycle evaluation.
    archival: ArchivalPipeline,
    /// Turn ID of the last completed enrichment cycle.
    last_enrichment_turn: RwLock<u64>,
    /// When similar memories were last merged (microseconds).
    consolidated_at: std::sync::atomic::AtomicU64,
    /// Whether enrichment is currently pending (set by maintenance trigger).
    enrichment_pending: RwLock<bool>,
    /// Search hits waiting to have their access statistics written:
    /// id to (latest access time, hits). Applied at the next flush.
    pending_access: parking_lot::Mutex<HashMap<MemoryId, (Timestamp, u32)>>,
    /// Serializes [`Self::erase`] calls, which share snapshot temp files and
    /// the free space scrub.
    erase_serial: parking_lot::Mutex<()>,
    /// Turn order of recently touched sessions (see [`recall`]).
    session_lines: parking_lot::Mutex<recall::SessionLines>,
}

/// The `AS OF` time of a query, when it has one.
fn as_of(filters: &[Filter], condition: Option<&Condition>) -> Option<Timestamp> {
    let time = |f: &Filter| match (f.field, &f.value) {
        (Field::ValidAt, Value::Integer(i)) => Some((*i).max(0) as Timestamp),
        _ => None,
    };
    filters.iter().find_map(time).or_else(|| match condition? {
        Condition::Leaf(f) => time(f),
        Condition::And(parts) => parts.iter().find_map(|c| as_of(&[], Some(c))),
        _ => None,
    })
}

/// Agent visibility rule for scoped retrieval: a node is visible to an agent
/// when it is owned by that agent or owned by no agent (nil, shared
/// knowledge). No scope means global visibility.
/// Split text into lowercase alphanumeric tokens of at least `min_len`, the
/// unit of the lexical (keyword) admit signal for action recall.
fn keyword_tokens(text: &str, min_len: usize) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= min_len)
        .map(str::to_lowercase)
        .collect()
}

/// True when `content` contains any of `action_tokens`, so a rule about "git
/// commit" is found by the words even when the vector similarity is noise.
fn shares_keyword(action_tokens: &[String], content: &str, min_len: usize) -> bool {
    let set: std::collections::HashSet<&str> = action_tokens.iter().map(String::as_str).collect();
    content
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= min_len)
        .any(|t| set.contains(t.to_lowercase().as_str()))
}

/// Index into `CognitiveConfig::action_type_weights` for a memory type. The
/// order is fixed alongside the weights array; keep the two in lockstep.
fn action_type_index(t: MemoryType) -> usize {
    match t {
        MemoryType::Episodic => 0,
        MemoryType::Semantic => 1,
        MemoryType::Procedural => 2,
        MemoryType::AntiPattern => 3,
        MemoryType::Reasoning => 4,
        MemoryType::Correction => 5,
    }
}

pub(crate) fn agent_visible(owner: AgentId, scope: Option<AgentId>) -> bool {
    match scope {
        None => true,
        Some(a) => owner == a || owner.is_nil(),
    }
}

/// User visibility rule for scoped retrieval, orthogonal to [`agent_visible`]:
/// a node is visible to a user when it is owned by that user or owned by no
/// user (nil, shared knowledge). No scope means global visibility. A scoped
/// query at (user U, agent A) requires BOTH `user_visible(owner_user, U)` and
/// `agent_visible(owner_agent, A)`.
pub(crate) fn user_visible(owner: UserId, scope: Option<UserId>) -> bool {
    match scope {
        None => true,
        Some(u) => owner == u || owner.is_nil(),
    }
}

impl MenteDb {
    /// Opens (or creates) a MenteDB instance at the given path.
    pub fn open(path: &Path) -> MenteResult<Self> {
        Self::open_with_config(path, CognitiveConfig::default())
    }

    /// Set the hybrid-search fusion strategy for this instance, after `open`,
    /// from the host's own configuration.
    pub fn set_fusion(&mut self, fusion: FusionConfig) {
        self.index.set_fusion(fusion);
    }

    /// Set the limits of the vector leg's scale in magnitude aware fusion.
    pub fn set_similarity_spread(&mut self, spread: SimilaritySpread) {
        self.index.set_similarity_spread(spread);
    }

    /// Opens a MenteDB instance with custom cognitive configuration.
    pub fn open_with_config(path: &Path, cognitive_config: CognitiveConfig) -> MenteResult<Self> {
        info!("Opening MenteDB at {}", path.display());
        let storage = StorageEngine::open_with_config(path, &cognitive_config.storage)?;

        let index_dir = path.join("indexes");
        let graph_dir = path.join("graph");

        // The indexes are derived data: every entry is rebuilt from storage by
        // the reconcile pass below. So a snapshot that fails to load (left
        // truncated by a process killed mid-write, before snapshots were
        // written atomically) costs a rebuild, never the whole database.
        let index = if index_dir.join("hnsw.bin").exists() || index_dir.join("hnsw.json").exists() {
            debug!("Loading indexes from {}", index_dir.display());
            match IndexManager::load(&index_dir) {
                Ok(index) => index,
                Err(e) => {
                    warn!(
                        path = %index_dir.display(),
                        error = %e,
                        "index snapshot unreadable, rebuilding the indexes from storage"
                    );
                    IndexManager::default()
                }
            }
        } else {
            IndexManager::default()
        };

        // Directory-backed graph: loads the snapshot and replays the edge log,
        // so edges created since the last flush survive a crash.
        let graph = GraphManager::open(&graph_dir)?;

        // The page map comes from the persisted memory map rolled forward over
        // the WAL, which reads only the pages the WAL touched. Without a
        // usable snapshot storage scans every page once and persists the map.
        // Entries arrive in page order, so a memory id on two pages resolves
        // to the later page, as the full scan always did.
        let mut mapped = storage.memory_map()?;
        let mut page_map = HashMap::with_capacity(mapped.len());
        for m in &mapped {
            page_map.insert(m.id, m.page);
        }
        // Engines before 0.47.1 stored a memory again under its own id as a new
        // record and kept the old one. The later page is the memory; free the
        // stale copies once, or a delete of the memory would bring them back.
        let stale: Vec<PageId> = mapped
            .iter()
            .filter(|m| page_map.get(&m.id) != Some(&m.page))
            .map(|m| m.page)
            .collect();
        if !stale.is_empty() {
            let freed = storage.delete_memories(&stale)?;
            mapped.retain(|m| page_map.get(&m.id) == Some(&m.page));
            info!(
                freed,
                "freed stale copies of memories stored more than once"
            );
        }
        if !page_map.is_empty() {
            info!(memories = page_map.len(), "loaded page map from storage");
        }

        // Mode probes persisted with the snapshots, kept only where the memory
        // was not written since (same page, same write stamp), so the first
        // injection recall after open does not load every mode rule.
        let mode_probes = Self::load_mode_probes(path, &mapped);
        let salience_bounds = Self::load_salience_bounds(path, &mapped, &cognitive_config);

        // Every stored memory must be a graph node, even when the graph
        // snapshot/log is missing or behind storage (e.g. after a crash);
        // otherwise relate() and write inference fail for surviving memories.
        for memory_id in page_map.keys() {
            if !graph.read_graph().contains_node(*memory_id) {
                graph.add_memory(*memory_id);
            }
        }

        // Snapshots are written every few flushes, not every flush, so they
        // can trail storage. Heal both directions: index memories the
        // snapshot missed, and tombstone vectors whose pages are gone
        // (forgotten after the last snapshot).
        let mut reindexed = 0usize;
        for (memory_id, page_id) in &page_map {
            if !index.contains_vector(*memory_id)
                && let Ok(node) = storage.load_memory(*page_id)
                && !node.embedding.is_empty()
            {
                index.index_memory(&node);
                reindexed += 1;
            }
        }
        // Passage vectors are kept in the records, so they are read back, never
        // made again.
        if index.passages_outdated() {
            Self::read_parts_back(&storage, &index, page_map.values().copied().collect());
        }
        // After an erase a crash interrupted, the vectors are scrubbed too,
        // not only tombstoned (see `erase::finish_pending_erase`).
        let erase_pending = erase::pending(path);
        let mut retired = 0usize;
        let vector_ids = index.vector_ids();
        let orphans: std::collections::HashSet<MemoryId> = vector_ids
            .iter()
            .copied()
            .filter(|id| !page_map.contains_key(id))
            .collect();
        for id in vector_ids {
            if !page_map.contains_key(&id) {
                if erase_pending {
                    index.erase_orphan(id, &orphans);
                } else {
                    index.remove_vector_only(id);
                }
                retired += 1;
            }
        }
        if reindexed > 0 || retired > 0 {
            info!(reindexed, retired, "reconciled index with storage");
        }

        // One-time backfill of the reserved browse keys (memory type, owner user,
        // owner agent). Memories stored before this index existed carry their tags
        // in the bitmap but none of the reserved keys, so a type or owner browse
        // filter would come back empty. If no reserved type key is present while
        // memories are, the persisted bitmap predates the browse index: rebuild
        // the reserved keys for every memory once. The keys then persist with the
        // next snapshot, so this pass is skipped on subsequent opens.
        if !page_map.is_empty() && index.bitmap.tags_with_prefix("\0type:").is_empty() {
            let mut backfilled = 0usize;
            for page_id in page_map.values() {
                if let Ok(node) = storage.load_memory(*page_id) {
                    index.bitmap.add_tag(
                        node.id,
                        &mentedb_index::manager::type_index_key(node.memory_type),
                    );
                    index.bitmap.add_tag(
                        node.id,
                        &mentedb_index::manager::user_index_key(node.user_id),
                    );
                    index.bitmap.add_tag(
                        node.id,
                        &mentedb_index::manager::agent_index_key(node.agent_id),
                    );
                    backfilled += 1;
                }
            }
            if backfilled > 0 {
                info!(backfilled, "backfilled browse index reserved keys");
            }
        }

        // The owner index is derived from those keys. A memory it still lacks
        // (stored without a vector after the last snapshot) is indexed now.
        index.rebuild_owners();
        for (memory_id, page_id) in &page_map {
            if !index.owners.contains(*memory_id)
                && let Ok(node) = storage.load_memory(*page_id)
            {
                index.index_memory(&node);
            }
        }

        let write_inference =
            WriteInferenceEngine::with_config(cognitive_config.inference_config.clone());
        let decay = DecayEngine::new(cognitive_config.decay_config.clone());
        let consolidation = ConsolidationEngine::new();
        let pain = RwLock::new(PainRegistry::new(cognitive_config.pain_max_warnings));
        let owned_trajectories = RwLock::new(HashMap::new());
        let trajectory = RwLock::new(TrajectoryTracker::new(
            cognitive_config.trajectory_max_turns,
        ));
        let stream = CognitionStream::with_config(cognitive_config.stream_config.clone());
        let phantom = RwLock::new(PhantomTracker::new(cognitive_config.phantom_config.clone()));
        let speculative = RwLock::new(SpeculativeCache::new(
            cognitive_config.speculative_cache_size,
            cognitive_config.speculative_embedding_threshold,
            cognitive_config.speculative_keyword_threshold,
        ));
        let interference = InterferenceDetector::new(cognitive_config.interference_threshold);
        let entity_resolver = RwLock::new(EntityResolver::new());
        let compressor = MemoryCompressor::new();
        let archival = ArchivalPipeline::new(cognitive_config.archival_config.clone());

        // Load persisted state for subsystems that support it.
        let cognitive_dir = path.join("cognitive");
        if cognitive_dir.exists() {
            let _ = trajectory
                .write()
                .transitions
                .load(&cognitive_dir.join("transitions.json"));
            let _ = speculative
                .write()
                .load(&cognitive_dir.join("speculative.json"));
            let _ = entity_resolver
                .write()
                .load(&cognitive_dir.join("entities.json"));
        }

        // Load the persisted scope counts so a cold reopen is O(1). A snapshot
        // whose stamped memory count no longer matches (writes landed after it
        // via WAL replay) is kept as the approximate value for
        // `scope_counts_approx` but left ungrounded, so the next grounding read
        // recounts and re-persists. A missing snapshot starts at zero.
        let current_count = page_map.len();
        let (scope_counts, scope_counts_ready) = std::fs::read(path.join("scope_counts.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<(usize, ScopeCounts)>(&b).ok())
            .map(|(count, c)| (c, count == current_count))
            .unwrap_or_else(|| (ScopeCounts::default(), false));

        let db = Self {
            storage,
            index,
            graph,
            scope_counts: RwLock::new(scope_counts),
            scope_counts_ready: std::sync::atomic::AtomicBool::new(scope_counts_ready),
            scope_recount: parking_lot::Mutex::new(()),
            page_map: RwLock::new(page_map),
            mode_probes: RwLock::new(mode_probes),
            salience_bounds: RwLock::new(salience_bounds),
            salience_bounds_save: parking_lot::Mutex::new(()),
            flushes_since_snapshot: std::sync::atomic::AtomicU32::new(0),
            stores: std::sync::atomic::AtomicU64::new(0),
            memory_loads: std::sync::atomic::AtomicU64::new(0),
            recalls: std::sync::atomic::AtomicU64::new(0),
            store_latency_us: std::sync::atomic::AtomicU64::new(0),
            search_latency_us: std::sync::atomic::AtomicU64::new(0),
            embedding_dim: 0,
            path: path.to_path_buf(),
            embedder: None,
            calibration: None,
            reranker: None,
            cognitive_config,
            write_inference,
            decay,
            consolidation,
            pain,
            trajectory,
            owned_trajectories,
            stream,
            phantom,
            speculative,
            interference,
            entity_resolver,
            compressor,
            archival,
            last_enrichment_turn: RwLock::new(hosting::read_enrichment_watermark(path)),
            consolidated_at: hosting::read_consolidated_at(path).into(),
            enrichment_pending: RwLock::new(false),
            pending_access: parking_lot::Mutex::new(HashMap::new()),
            erase_serial: parking_lot::Mutex::new(()),
            session_lines: parking_lot::Mutex::new(recall::SessionLines::default()),
        };
        if erase_pending {
            db.finish_pending_erase()?;
        }
        Ok(db)
    }

    /// Opens a MenteDB instance with a configured embedding provider.
    pub fn open_with_embedder(
        path: &Path,
        embedder: Box<dyn EmbeddingProvider>,
    ) -> MenteResult<Self> {
        let mut db = Self::open(path)?;
        db.embedding_dim = embedder.dimensions();
        db.embedder = Some(embedder);
        db.apply_calibration();
        Ok(db)
    }

    /// Opens a MenteDB instance with both embedder and cognitive config.
    pub fn open_with_embedder_and_config(
        path: &Path,
        embedder: Box<dyn EmbeddingProvider>,
        cognitive_config: CognitiveConfig,
    ) -> MenteResult<Self> {
        let mut db = Self::open_with_config(path, cognitive_config)?;
        db.embedding_dim = embedder.dimensions();
        db.embedder = Some(embedder);
        db.apply_calibration();
        Ok(db)
    }

    /// Set the embedding provider after construction.
    pub fn set_embedder(&mut self, embedder: Box<dyn EmbeddingProvider>) {
        self.embedding_dim = embedder.dimensions();
        self.embedder = Some(embedder);
        self.apply_calibration();
    }

    /// The distribution-derived thresholds in effect for the installed
    /// embedder, when calibration succeeded. None means configured defaults.
    pub fn calibration(&self) -> Option<&calibration::EmbedderCalibration> {
        self.calibration.as_ref()
    }

    /// Replace the cosine-coupled thresholds with values derived from the
    /// installed embedder's measured score distributions (see [`calibration`]).
    /// The stored file makes this a one-time cost per embedder; a swap to a
    /// different model or dimension recomputes automatically. On any failure
    /// (embedder down, or a provider whose paraphrase and noise distributions
    /// overlap, like the hash test provider) the configured defaults stay in
    /// effect, so tests and degraded environments keep deterministic behavior.
    fn apply_calibration(&mut self) {
        if !self.cognitive_config.calibration_enabled {
            return;
        }
        let Some(embedder) = self.embedder.as_deref() else {
            return;
        };
        match calibration::load_or_calibrate(&self.path, embedder) {
            Ok(cal) => {
                self.cognitive_config.memory_dedup_threshold = cal.dedup_cosine;
                self.cognitive_config.always_dedup_threshold = cal.dedup_cosine;
                self.cognitive_config
                    .inference_config
                    .value_update_min_similarity = cal.topical_floor;
                self.write_inference = WriteInferenceEngine::with_config(
                    self.cognitive_config.inference_config.clone(),
                );
                if let Some(noise) = cal.noise() {
                    self.index.set_cosine_noise(noise.std_dev);
                }
                self.calibration = Some(cal);
            }
            Err(e) => {
                tracing::warn!(error = %e, "embedder calibration unavailable, keeping configured thresholds");
            }
        }
    }

    /// Install a second-pass [`Reranker`](crate::reranker::Reranker) applied to
    /// the fused candidate pool on the hybrid recall path. Once set, hybrid recall
    /// over-fetches `rerank_pool_factor * k` candidates, reorders them by the
    /// reranker over the query text, then truncates to k, so exact-term or
    /// model-scored relevance can lift results that vector/BM25 ranking buried.
    /// The engine ships a dependency-free [`LexicalReranker`](crate::reranker::LexicalReranker);
    /// an embedder can supply a stronger model without the engine taking the dependency.
    pub fn set_reranker(&mut self, reranker: Box<dyn crate::reranker::Reranker>) {
        self.reranker = Some(reranker);
    }

    /// Remove any installed reranker, returning hybrid recall to its first-pass
    /// vector/BM25 + decay ranking.
    pub fn clear_reranker(&mut self) {
        self.reranker = None;
    }

    /// Whether a second-pass reranker is currently installed.
    pub fn has_reranker(&self) -> bool {
        self.reranker.is_some()
    }

    /// Generate an embedding for the given text using the configured provider.
    /// Returns None if no provider is configured.
    pub fn embed_text(&self, text: &str) -> MenteResult<Option<Vec<f32>>> {
        match &self.embedder {
            Some(e) => Ok(Some(e.embed(text)?)),
            None => Ok(None),
        }
    }

    /// Generate embeddings for a batch of texts in a single provider call.
    ///
    /// Remote embedders accept many inputs per request, so batching amortizes
    /// the network round trip that otherwise dominates per item insert latency.
    /// The returned vectors are in the same order as the inputs. Returns None
    /// if no provider is configured.
    pub fn embed_batch(&self, texts: &[&str]) -> MenteResult<Option<Vec<Vec<f32>>>> {
        match &self.embedder {
            Some(e) => Ok(Some(e.embed_batch(texts)?)),
            None => Ok(None),
        }
    }

    /// Persist an updated memory. Every in place update goes through here so
    /// derived in memory state (the mode activation probes) stays current.
    ///
    /// The stored provenance always wins: an update whose node carries a
    /// different one is written with the stored one instead, so no update
    /// path can change where a memory came from.
    fn update_node(&self, page_id: PageId, node: &MemoryNode) -> MenteResult<()> {
        match self.record_to_keep(page_id, node)? {
            Some((provenance, changes)) => {
                let mut kept = node.clone();
                kept.provenance = provenance;
                kept.changes = changes;
                self.storage.update_memory(page_id, &kept)?;
            }
            None => self.storage.update_memory(page_id, node)?,
        }
        self.note_write(node.id);
        Ok(())
    }

    /// Record that memory `id` was written: drop its cached mode probe.
    pub(crate) fn note_write(&self, id: MemoryId) {
        // Removing the slot also cancels a load in flight for this memory,
        // so a copy read before this write is never cached.
        self.mode_probes.write().remove(&id);
        // Same contract for the cached decay inputs: a pending load is
        // cancelled and a stale entry is never kept.
        self.salience_bounds.write().remove(&id);
    }

    /// Stores a memory node into the database.
    ///
    /// The node is persisted to storage, added to all indexes, and registered
    /// in the graph for relationship traversal.
    ///
    /// When cognitive features are enabled (the default), write inference
    /// automatically runs to:
    /// - Detect contradictions with existing memories
    /// - Create relationship edges (Related, Supersedes, Contradicts)
    /// - Invalidate superseded memories
    /// - Propagate confidence changes through the graph
    pub fn store(&self, node: MemoryNode) -> MenteResult<()> {
        self.store_with_outcome(node).map(|_| ())
    }

    /// [`Self::store`], reporting whether the memory was written or skipped as
    /// a duplicate of an existing one. Callers that hand the id back to a user
    /// must use this: a skipped memory's own id does not exist afterwards.
    pub fn store_with_outcome(&self, mut node: MemoryNode) -> MenteResult<StoreOutcome> {
        let started = std::time::Instant::now();
        // A memory stored without a vector is invisible to semantic search,
        // contradiction checks and dedup. Embed it here when an embedder is
        // configured, so callers that send only text are still searchable.
        self.embed_nodes(std::slice::from_mut(&mut node))?;
        check_vector(&node.embedding)?;
        let id = node.id;
        debug!("Storing memory {}", id);

        // Validate embedding dimension when configured.
        if self.embedding_dim > 0
            && !node.embedding.is_empty()
            && node.embedding.len() != self.embedding_dim
        {
            return Err(MenteError::EmbeddingDimensionMismatch {
                got: node.embedding.len(),
                expected: self.embedding_dim,
            });
        }

        // Standing-rule dedup: re-pinning a rule that already exists must not grow
        // the always-list. Only the rare scope:always write pays for the lookup.
        if self.cognitive_config.always_dedup
            && !node.embedding.is_empty()
            && node.tags.iter().any(|t| t == "scope:always")
            && let Some(of) = self.find_duplicate_standing_rule(&node)
        {
            debug!("scope:always dedup: {id} matches an existing standing rule, skipping insert");
            self.lend_situations(&node, of)?;
            return Ok(StoreOutcome::Duplicate { of });
        }

        // Regular-memory paraphrase dedup: repeated extraction produces reworded
        // copies of the same fact; skip the insert when a near-identical
        // same-owner memory already exists. Both gates (embedding cosine AND
        // token overlap) must pass, so a value update, which shares the frame
        // but swaps a value token, stays storable and reaches the
        // write-inference supersession rule instead.
        if self.cognitive_config.memory_dedup
            && !node.embedding.is_empty()
            && !node.tags.iter().any(|t| t == "scope:always")
            && let Some(of) = self.find_paraphrase_duplicate_of(&node)
        {
            debug!("memory dedup: {id} is a paraphrase of an existing memory, skipping insert");
            self.lend_situations(&node, of)?;
            return Ok(StoreOutcome::Duplicate { of });
        }

        let existing = self.page_map.read().get(&id).copied();
        let is_new = existing.is_none();
        // First write of an id stamps its provenance; a re-store keeps the
        // stored one, whatever the node carries.
        self.settle_provenance(&mut node, existing)?;
        // Storing an existing id replaces its record in the same logged write.
        let page_id = self
            .storage
            .store_memory_batch_replacing(std::slice::from_ref(&node), &[existing])?[0];
        self.note_write(id);
        self.page_map.write().insert(id, page_id);
        self.index.index_memory(&node);
        self.graph.add_memory(id);
        // Keep the O(1) dashboard counts current for genuinely new memories.
        // Re-stores (updates) are left to the read-time drift check, which
        // recounts if the maintained total ever diverges from the store.
        if is_new
            && self
                .scope_counts_ready
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.scope_counts
                .write()
                .apply(&node, 1, &self.cognitive_config.hidden_count_tags);
        }
        self.stores
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // Run write inference to auto-create edges and detect contradictions.
        if self.cognitive_config.write_inference {
            let links = self.run_write_inference(&node);
            self.add_inferred_links(&links);
        }

        Self::record_latency(&self.store_latency_us, started.elapsed());
        Ok(StoreOutcome::Stored)
    }

    /// Whether `node` (a `scope:always` memory) duplicates an existing standing
    /// rule, by exact content or embedding cosine at/above the dedup threshold.
    /// Compared only against the standing-rule set (fetched directly from the tag
    /// index), which the cap keeps small, so this stays cheap and exact rather
    /// than relying on approximate recall ranking.
    /// The existing standing rule `node` duplicates, if any.
    fn find_duplicate_standing_rule(&self, node: &MemoryNode) -> Option<MemoryId> {
        let threshold = self.cognitive_config.always_dedup_threshold;
        for id in self.index.bitmap.query_tag("scope:always") {
            if id == node.id {
                continue;
            }
            let Ok(existing) = self.get_memory(id) else {
                continue;
            };
            // Dedup only within the same owner: another user or agent pinning the
            // same rule is a separate standing rule, and collapsing across owners
            // would break isolation.
            if existing.user_id != node.user_id || existing.agent_id != node.agent_id {
                continue;
            }
            if existing.content.trim() == node.content.trim() {
                return Some(id);
            }
            if !existing.embedding.is_empty()
                && Self::cosine(&node.embedding, &existing.embedding) >= threshold
                && Self::number_sequence(&node.content) == Self::number_sequence(&existing.content)
            {
                return Some(id);
            }
        }
        None
    }

    /// The stored memory `node` duplicates, if any: same owner, same scope
    /// tags, cosine at the (calibrated) dedup gate AND token-set jaccard at
    /// the overlap gate. Shared by the write-time skip and the retroactive
    /// sweep so both apply identical policy.
    fn find_paraphrase_duplicate_of(&self, node: &MemoryNode) -> Option<MemoryId> {
        self.find_duplicate_of(
            node,
            self.cognitive_config.memory_dedup_token_overlap,
            false,
        )
    }

    /// Offline dedup sweep variant of the paraphrase finder: a looser
    /// token-overlap gate catches the reworded paraphrases that pile up below
    /// the strict write-time gate ("User builds X with Y" vs "the user is
    /// building X using Y"), while a value-update structural guard ensures a
    /// correction is never merged into the fact it corrects.
    fn find_sweep_duplicate_of(&self, node: &MemoryNode) -> Option<MemoryId> {
        self.find_duplicate_of(node, self.cognitive_config.sweep_dedup_token_overlap, true)
    }

    /// Shared duplicate finder for the write-time paraphrase gate and the
    /// offline sweep: a same-owner, same-scope candidate whose embedding cosine
    /// reaches the (calibrated) dedup threshold AND whose token-set jaccard
    /// reaches `min_overlap`. With `guard_value_update` set, a candidate that
    /// reads as a value update (shared frame, changed value tail) is skipped,
    /// so a correction is never collapsed into the fact it supersedes.
    fn find_duplicate_of(
        &self,
        node: &MemoryNode,
        min_overlap: f32,
        guard_value_update: bool,
    ) -> Option<MemoryId> {
        if node.is_raw_turn() {
            return self.find_repeated_turn(node);
        }
        let Ok(candidates) = self.nearest(
            &node.embedding,
            DUPLICATE_CANDIDATES,
            Some(node.agent_id),
            Some(node.user_id),
        ) else {
            return None;
        };
        let new_tokens = Self::token_set(&node.content);
        if new_tokens.is_empty() {
            return None;
        }
        let now = Self::now_micros();
        for (id, _) in candidates {
            if id == node.id {
                continue;
            }
            let Ok(existing) = self.get_memory(id) else {
                continue;
            };
            // Exact-owner only: a shared/global memory must never absorb an
            // owned one, or vice versa.
            if existing.agent_id != node.agent_id || existing.user_id != node.user_id {
                continue;
            }
            // A conversation turn is a source, never a copy of the fact drawn
            // from it. And the same words are another memory when someone else
            // said them or meant them otherwise: the user deciding on what the
            // assistant had only suggested must not be lost in the suggestion.
            if existing.is_raw_turn() || !existing.same_origin(node) {
                continue;
            }
            // Something to do later is the same only as one that is still
            // open for the same moment: asked for again after it was done, it
            // is to be done again.
            let open = |n: &MemoryNode| n.intention.as_ref().filter(|i| i.is_open_at(now)).cloned();
            if (node.intention.is_some() || existing.intention.is_some())
                && !matches!((open(node), open(&existing)), (Some(a), Some(b)) if (&a.when, a.due) == (&b.when, b.due))
            {
                continue;
            }
            // Scope tags are part of a memory's identity: the same sentence
            // scoped globally and scoped to a project are two memories, never
            // duplicates of each other.
            if recall::scope_tags(&existing) != recall::scope_tags(node) {
                continue;
            }
            // What holds for a day is no copy of what holds for good.
            if existing.valid_until != node.valid_until {
                continue;
            }
            if existing.embedding.is_empty()
                || Self::cosine(&node.embedding, &existing.embedding)
                    < self.cognitive_config.memory_dedup_threshold
            {
                continue;
            }
            let old_tokens = Self::token_set(&existing.content);
            if old_tokens.is_empty() {
                continue;
            }
            // Same words with different numbers ("May 3 at 4pm" and "May 4
            // at 3pm", "record 3-4" and "record 4-3") are different facts: the
            // token set ignores order, so require the numbers to match in
            // order before calling two memories the same.

            if Self::number_sequence(&node.content) != Self::number_sequence(&existing.content) {
                continue;
            }
            let inter = new_tokens.intersection(&old_tokens).count() as f32;
            let union = new_tokens.union(&old_tokens).count() as f32;
            if union > 0.0 && inter / union >= min_overlap {
                if guard_value_update
                    && self
                        .write_inference
                        .looks_like_value_update(&node.content, &existing.content)
                {
                    continue;
                }
                return Some(id);
            }
        }
        None
    }

    /// The stored turn `node` repeats, if any. Turns are kept as said, so only
    /// the same words sent again count: identical to the latest such turn of
    /// the same session (a retried write), or, without a session, to a nearest
    /// turn of the same owner.
    fn find_repeated_turn(&self, node: &MemoryNode) -> Option<MemoryId> {
        if node.session_id().is_some() {
            return self
                .last_turn_like(node)
                .filter(|n| n.id != node.id && n.content == node.content)
                .map(|n| n.id);
        }
        self.nearest(
            &node.embedding,
            DUPLICATE_CANDIDATES,
            Some(node.agent_id),
            Some(node.user_id),
        )
        .ok()?
        .into_iter()
        .filter_map(|(id, _)| self.get_memory(id).ok())
        .find(|n| {
            n.id != node.id
                && n.is_raw_turn()
                && n.session_id().is_none()
                && n.agent_id == node.agent_id
                && n.user_id == node.user_id
                && n.tags == node.tags
                && n.content == node.content
        })
        .map(|n| n.id)
    }

    /// Retroactively merge paraphrase duplicates among the given memories,
    /// returning how many were merged away. For each memory that still exists,
    /// the same two-gate policy as write-time dedup finds a duplicate; the
    /// OLDER memory is kept (stable identity for edges and references), the
    /// newer one is forgotten after folding its tags, access count, and peak
    /// salience into the keeper. Idempotent, and work is bounded by the slice,
    /// so callers migrating a whole database chunk `memory_ids()` and release
    /// any external write lock between chunks, the same pattern as
    /// `reembed_ids`. Requires an embedder-backed index only insofar as the
    /// stored embeddings exist; no new embeddings are computed.
    pub fn dedup_sweep_ids(&self, ids: &[MemoryId]) -> MenteResult<usize> {
        let mut merged = 0usize;
        for id in ids {
            let Ok(node) = self.get_memory(*id) else {
                continue;
            };
            // A merge removes one of the two, and these are never removed.
            if node.stands_alone() {
                continue;
            }
            let Some(dup_id) = self.find_sweep_duplicate_of(&node) else {
                continue;
            };
            let Ok(dup) = self.get_memory(dup_id) else {
                continue;
            };
            // Keep the older memory; forget the newer restatement.
            let (keep, drop) = if node.created_at <= dup.created_at {
                (node, dup)
            } else {
                (dup, node)
            };
            let keep_pid = {
                let pm = self.page_map.read();
                match pm.get(&keep.id) {
                    Some(p) => *p,
                    None => continue,
                }
            };
            let mut keeper = match self.storage.load_memory(keep_pid) {
                Ok(k) => k,
                Err(_) => continue,
            };
            for tag in &drop.tags {
                if !keeper.tags.contains(tag) {
                    keeper.tags.push(tag.clone());
                }
            }
            keeper.access_count = keeper.access_count.saturating_add(drop.access_count);
            if drop.salience > keeper.salience {
                keeper.salience = drop.salience;
            }
            keeper.changes.push(Change {
                at: Self::now_micros(),
                what: ChangeKind::Absorbed,
                by: ChangedBy::Engine,
                other: Some(drop.id),
            });
            self.update_node(keep_pid, &keeper)?;
            self.forget(drop.id)?;
            merged += 1;
        }
        if merged > 0 {
            info!("dedup sweep merged {merged} paraphrase duplicates");
        }
        Ok(merged)
    }

    /// Lowercased alphanumeric token set of a content string, for the
    /// paraphrase-dedup overlap gate.
    /// The numbers in `s`, in order of appearance.
    fn number_sequence(s: &str) -> Vec<&str> {
        s.split(|c: char| !(c.is_ascii_digit() || c == '.'))
            .map(|t| t.trim_matches('.'))
            .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
            .collect()
    }

    fn token_set(s: &str) -> std::collections::HashSet<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(|t| t.to_lowercase())
            .collect()
    }

    /// Cosine similarity of two equal-length vectors; 0 for mismatched or zero
    /// vectors. Used for standing-rule dedup where a true similarity (not the
    /// fused recall score) is needed.
    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..a.len() {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    /// Store the halves of one conversation turn (what the user said, the
    /// reply) in one logged write, so a turn costs one flush and is never
    /// half kept. Returns the id each half has afterwards: a repeated one
    /// names the memory already stored.
    pub(crate) fn store_turn_halves(
        &self,
        mut halves: Vec<MemoryNode>,
    ) -> MenteResult<Vec<MemoryId>> {
        let started = std::time::Instant::now();
        self.embed_nodes(&mut halves)?;
        let repeats: Vec<Option<MemoryId>> = halves
            .iter()
            .map(|n| {
                self.cognitive_config
                    .memory_dedup
                    .then(|| self.find_repeated_turn(n))
                    .flatten()
            })
            .collect();
        if let ([said, reply], [None, None]) = (&mut halves[..], &repeats[..]) {
            reply.id = recall::paired_turn_id(said.id);
        }
        let ids = halves
            .iter()
            .zip(&repeats)
            .map(|(n, repeat)| repeat.unwrap_or(n.id))
            .collect();
        let fresh: Vec<MemoryNode> = halves
            .into_iter()
            .zip(&repeats)
            .filter_map(|(n, repeat)| repeat.is_none().then_some(n))
            .collect();
        if !fresh.is_empty() {
            self.store_batch(fresh)?;
        }
        Self::record_latency(&self.store_latency_us, started.elapsed());
        Ok(ids)
    }

    /// Embed what these nodes still lack: a vector for each that carries text
    /// and none, one per passage for each long text (see [`PassageConfig`]),
    /// and one per situation. Passages of a text that has changed since are
    /// dropped. Without an embedder nodes stay as they are.
    ///
    /// A memory needs its own vector, so failing to get one is an error. It
    /// can do without passages: when those fail the memory is stored as it is
    /// and [`Self::add_missing_passages`] can add them later.
    fn embed_nodes(&self, nodes: &mut [MemoryNode]) -> MenteResult<()> {
        let cfg = &self.cognitive_config.passages;
        let mut whole: Vec<(usize, String)> = Vec::new();
        let mut long: Vec<(usize, String)> = Vec::new();
        for (i, node) in nodes.iter_mut().enumerate() {
            intentions::settle_tags(node);
            if self.cognitive_config.situations.max_per_memory > 0 {
                situations::tidy(
                    &mut node.situations,
                    self.cognitive_config.situations.max_per_memory,
                );
            }
            let when = node.situation_text();
            if node
                .situation_vectors
                .as_ref()
                .is_some_and(|v| !v.are_of(&when))
            {
                node.situation_vectors = None;
            }
            let text = node.indexed_text().into_owned();
            if node.passages.as_ref().is_some_and(|p| !p.are_of(&text)) {
                node.passages = None;
            }
            // Vectors of another dimension than the memory's own could never
            // be found by the same query.
            let fits = node.embedding.is_empty()
                || self
                    .embedder
                    .as_ref()
                    .is_some_and(|e| e.dimensions() == node.embedding.len());
            if node.passages.is_none() && cfg.max > 0 && text.len() > cfg.from_bytes && fits {
                long.push((i, text.clone()));
            }
            if node.embedding.is_empty() && !text.is_empty() {
                whole.push((i, text));
            }
        }
        let Some(embedder) = &self.embedder else {
            return Ok(());
        };
        let texts: Vec<&str> = whole.iter().map(|(_, text)| text.as_str()).collect();
        let mut vectors = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(EMBED_CHUNK) {
            vectors.extend(embed_exactly(embedder.as_ref(), chunk)?);
        }
        for ((i, _), vector) in whole.iter().zip(vectors) {
            nodes[*i].embedding = vector;
        }

        let parts: Vec<(usize, &str)> = long
            .iter()
            .enumerate()
            .flat_map(|(l, (_, text))| {
                // A text too long for `max` passages gets longer ones, so its
                // end is never left out. A cut may fall halfway a passage.
                split_windows(text, cfg.bytes.max((text.len() * 2).div_ceil(cfg.max)))
                    .into_iter()
                    .map(move |part| (l, part))
            })
            .collect();
        let mut own: Vec<Vec<Vec<f32>>> = vec![Vec::new(); long.len()];
        let mut wanted = vec![0usize; long.len()];
        parts.iter().for_each(|(l, _)| wanted[*l] += 1);
        for chunk in parts.chunks(EMBED_CHUNK) {
            let texts: Vec<&str> = chunk.iter().map(|(_, part)| *part).collect();
            match embed_exactly(embedder.as_ref(), &texts) {
                Ok(vectors) => {
                    for ((l, _), v) in chunk.iter().zip(vectors) {
                        own[*l].push(v);
                    }
                }
                Err(e) => {
                    warn!(error = %e, "stored without the vectors of some passages");
                    break;
                }
            }
        }
        for (((i, text), own), wanted) in long.iter().zip(&own).zip(wanted) {
            let node = &mut nodes[*i];
            if own.len() == wanted && own.iter().all(|v| v.len() == node.embedding.len()) {
                node.passages = Some(Passages::new(text, own));
            }
        }
        self.embed_situations(nodes, embedder.as_ref());
        Ok(())
    }

    /// Embed the situations of these nodes that have no vectors yet. Like
    /// passages they can be added later, so failing is not an error.
    fn embed_situations(&self, nodes: &mut [MemoryNode], embedder: &dyn EmbeddingProvider) {
        let wanting: Vec<usize> = (0..nodes.len())
            .filter(|i| self.lacks_situation_vectors(&nodes[*i]))
            .collect();
        let texts: Vec<&str> = wanting
            .iter()
            .flat_map(|i| nodes[*i].situations.iter().map(String::as_str))
            .collect();
        let mut vectors = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(EMBED_CHUNK) {
            match embed_exactly(embedder, chunk) {
                Ok(v) => vectors.extend(v),
                Err(e) => {
                    warn!(error = %e, "stored without the vectors of some situations");
                    break;
                }
            }
        }
        let mut vectors = vectors.into_iter();
        for i in wanting {
            let node = &mut nodes[i];
            let own: Vec<Vec<f32>> = vectors.by_ref().take(node.situations.len()).collect();
            if own.len() == node.situations.len()
                && own
                    .iter()
                    .all(|v| v.len() == node.embedding.len() && check_vector(v).is_ok())
            {
                node.situation_vectors = Some(Passages::new(&node.situation_text(), &own));
            }
        }
    }

    /// A skipped duplicate may say when the memory it repeats matters, where
    /// that one does not yet.
    fn lend_situations(&self, duplicate: &MemoryNode, of: MemoryId) -> MenteResult<()> {
        if duplicate.situations.is_empty() || !self.get_memory(of)?.situations.is_empty() {
            return Ok(());
        }
        let patch = MemoryPatch {
            situations: Some(duplicate.situations.clone()),
            ..MemoryPatch::default()
        };
        self.update_memory_fields(of, &patch).map(|_| ())
    }

    /// Replace the text of a stored memory everywhere: its record, its vector
    /// and passages, and every index. Without an embedder it keeps its vector,
    /// which is all a search by meaning could still find it with. When the
    /// embedder fails it has none until [`Self::reembed_ids`] makes one.
    fn rewrite_text(&self, page: PageId, mut node: MemoryNode, text: String) -> MenteResult<()> {
        node.content = text;
        node.changes.push(Change {
            at: Self::now_micros(),
            what: ChangeKind::Edited,
            by: ChangedBy::Engine,
            other: None,
        });
        if self.embedder.is_some() {
            node.embedding = Vec::new();
        }
        if let Err(e) = self.embed_nodes(std::slice::from_mut(&mut node)) {
            warn!(error = %e, id = %node.id, "changed a text without a vector for it");
        }
        self.update_node(page, &node)?;
        self.index.index_memory(&node);
        Ok(())
    }

    /// Store multiple memories in a single batch transaction.
    ///
    /// Uses a single WAL lock for all writes, avoiding per-write overhead of
    /// flock acquisition, header reload, and LSN scan. Significantly faster
    /// for bulk inserts.
    pub fn store_batch(&self, mut nodes: Vec<MemoryNode>) -> MenteResult<Vec<MemoryId>> {
        self.embed_nodes(&mut nodes)?;
        // Validate all embeddings upfront
        for node in &nodes {
            check_vector(&node.embedding)?;
            if self.embedding_dim > 0
                && !node.embedding.is_empty()
                && node.embedding.len() != self.embedding_dim
            {
                return Err(MenteError::EmbeddingDimensionMismatch {
                    got: node.embedding.len(),
                    expected: self.embedding_dim,
                });
            }
        }

        let replaces: Vec<Option<PageId>> = {
            let page_map = self.page_map.read();
            nodes.iter().map(|n| page_map.get(&n.id).copied()).collect()
        };
        for (node, existing) in nodes.iter_mut().zip(&replaces) {
            self.settle_provenance(node, *existing)?;
        }
        let page_ids = self
            .storage
            .store_memory_batch_replacing(&nodes, &replaces)?;
        for node in &nodes {
            self.note_write(node.id);
        }

        // Lock order: never hold `page_map` while taking the graph lock. Recall
        // holds both for reading, so a writer holding `page_map` while waiting
        // on the graph deadlocks against it (and every later call queues).
        {
            let mut page_map = self.page_map.write();
            for (node, page_id) in nodes.iter().zip(page_ids.iter()) {
                page_map.insert(node.id, *page_id);
            }
        }
        let mut ids = Vec::with_capacity(nodes.len());
        for node in &nodes {
            self.index.index_memory(node);
            ids.push(node.id);
        }
        self.graph.add_memories(&ids);
        // Keep the O(1) dashboard counts current, as `store` does.
        if self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            let mut counts = self.scope_counts.write();
            for (node, _) in nodes.iter().zip(&replaces).filter(|(_, r)| r.is_none()) {
                counts.apply(node, 1, &self.cognitive_config.hidden_count_tags);
            }
        }
        self.stores
            .fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);

        // Batch inserts get the same auto-linking, contradiction detection,
        // and invalidation as single stores.
        if self.cognitive_config.write_inference {
            let links: Vec<MemoryEdge> = nodes
                .iter()
                .flat_map(|node| self.run_write_inference(node))
                .collect();
            self.add_inferred_links(&links);
        }

        Ok(ids)
    }

    /// Recalls memories using an MQL query string.
    ///
    /// Parses the query, builds an execution plan, runs it against the
    /// appropriate indexes/graph, and assembles the results into a
    /// token-budget-aware context window.
    ///
    /// Reads the whole database. Use [`recall_scoped`](Self::recall_scoped)
    /// on behalf of one agent or user.
    pub fn recall(&self, query: &str) -> MenteResult<ContextWindow> {
        self.recall_scoped(query, None, None)
    }

    /// [`recall`](Self::recall) limited to what `agent` and `user` may see:
    /// their own memories and those owned by nobody. None leaves an axis open.
    pub fn recall_scoped(
        &self,
        query: &str,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> MenteResult<ContextWindow> {
        debug!("Recalling with query: {}", query);
        self.recalls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let plan = Mql::parse(query)?;

        let scored = self.execute_plan(&plan, Self::now_micros(), (agent, user))?;
        let config = AssemblyConfig::default();
        let window = ContextAssembler::assemble(scored, vec![], &config);
        Ok(window)
    }

    /// Run an MQL query and return the scored matches directly, without assembling
    /// a context window. This is the raw query primitive behind `recall` (which
    /// additionally packs the results into a token-budgeted context), and it powers
    /// the `mentedb` CLI and the admin query endpoint.
    ///
    /// Reads the whole database. Use [`query_scoped`](Self::query_scoped) on
    /// behalf of one agent or user.
    pub fn query(&self, mql: &str) -> MenteResult<Vec<ScoredMemory>> {
        self.query_scoped(mql, None, None)
    }

    /// [`query`](Self::query) limited to what `agent` and `user` may see:
    /// their own memories and those owned by nobody. LIMIT counts visible
    /// memories. None leaves an axis open.
    pub fn query_scoped(
        &self,
        mql: &str,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> MenteResult<Vec<ScoredMemory>> {
        self.recalls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.execute_plan(&Mql::parse(mql)?, Self::now_micros(), (agent, user))
    }

    /// [`query`](Self::query) evaluated as of `now` (microseconds since the
    /// epoch): every `salience` comparison and `ORDER BY salience` in the
    /// query reads the memory's decayed salience at this one instant.
    #[cfg(test)]
    pub(crate) fn query_at(&self, mql: &str, now: u64) -> MenteResult<Vec<ScoredMemory>> {
        let plan = Mql::parse(mql)?;
        self.execute_plan(&plan, now, (None, None))
    }

    /// The current time in microseconds since the epoch.
    fn now_micros() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64
    }

    /// Like [`recall`](Self::recall), but runs an optional second pass through a
    /// [`Reranker`](crate::reranker::Reranker) before assembling the context
    /// window. The reranker reorders the first-pass candidates by `query_text`
    /// (typically the natural-language query behind the MQL), so exact-term or
    /// model-scored relevance can lift results that pure vector/BM25 ranking
    /// buried. Reranking is entirely opt-in: plain `recall` never invokes it.
    pub fn recall_reranked(
        &self,
        query: &str,
        query_text: &str,
        reranker: &dyn crate::reranker::Reranker,
    ) -> MenteResult<ContextWindow> {
        use crate::reranker::RerankCandidate;
        let plan = Mql::parse(query)?;
        let mut scored = self.execute_plan(&plan, Self::now_micros(), (None, None))?;

        let candidates: Vec<RerankCandidate<'_>> = scored
            .iter()
            .map(|s| RerankCandidate {
                id: s.memory.id,
                content: &s.memory.content,
                score: s.score,
            })
            .collect();
        let new_scores: std::collections::HashMap<MemoryId, f32> = reranker
            .rerank(query_text, &candidates)
            .into_iter()
            .collect();
        for s in &mut scored {
            if let Some(&ns) = new_scores.get(&s.memory.id) {
                s.score = ns;
            }
        }
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));

        let config = AssemblyConfig::default();
        Ok(ContextAssembler::assemble(scored, vec![], &config))
    }

    /// Shortcut for vector similarity search.
    ///
    /// Returns the top-k most similar memory IDs with their true cosine
    /// similarity, highest first, so the value can be compared with a
    /// similarity threshold. Age and salience play no part.
    /// Memories that have been superseded, contradicted, or temporally
    /// invalidated are automatically excluded from results.
    pub fn recall_similar(&self, embedding: &[f32], k: usize) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_similar_filtered(embedding, k, None, None)
    }

    /// Vector similarity search with optional tag and time range filters.
    pub fn recall_similar_filtered(
        &self,
        embedding: &[f32],
        k: usize,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        self.recall_similar_filtered_at(embedding, k, now, tags, time_range)
    }

    /// Standing rules for a class of agent actions: memories tagged
    /// `trigger:<action>` (for example `trigger:git-commit`), scoped to the
    /// querying agent and user, temporally valid now, newest first, capped
    /// at `k`.
    ///
    /// This is the action-cued recall channel. Preferences about how to
    /// perform an action ("no co-author trailers in commits") share no
    /// semantic overlap with the conversation topic, so similarity recall
    /// cannot surface them at the moment they apply, and `scope:always` would
    /// inject them into every turn. Clients call this right before
    /// performing the action (for example from a pre-tool hook) and inject
    /// the results.
    ///
    /// Guarantees, chosen so the call is safe on any path:
    /// - Read only: no counters or decay clocks are touched.
    /// - O(matching rules), not a corpus scan: candidates come from the tag
    ///   index and only candidates are loaded from storage.
    /// - Same visibility semantics as every other scoped recall
    ///   (`agent_visible` and `user_visible`): the agent's own rules plus
    ///   account-global (nil-owned) rules, never another agent's.
    /// - Superseded or invalidated rules are excluded via temporal validity,
    ///   so a corrected preference stops firing the moment the correction
    ///   lands.
    /// - Newest first (tie-broken by id) so when write-time reconciliation
    ///   kept both an old rule and its correction, the correction leads.
    ///
    /// An unknown or empty trigger returns an empty vec.
    /// Recall the memories that bear on an action the agent is about to take.
    ///
    /// This is ordinary semantic recall, not a tag lookup: the caller passes the
    /// embedding of the MEANING of the action about to happen (the command, the
    /// tool call, the intent), and the engine returns memories that are both
    /// semantically near that meaning and of a kind that GOVERNS behavior. A
    /// procedure ("sign commits with 1Password"), a correction, or an
    /// anti-pattern outranks a merely topical fact or a past event, because the
    /// type system says which memories govern an action, not a hardcoded
    /// vocabulary of action names. There is no `trigger:` tag, no command
    /// classifier, and no string equality anywhere in the path: a git commit
    /// surfaces the commit-signing rule by understanding, and `ls` surfaces
    /// nothing because nothing is meaningfully about listing files.
    ///
    /// The caller passes both the embedding of the action's meaning AND the
    /// action text. Candidates come from HYBRID recall (vector nearest
    /// neighbors fused with BM25 keyword matches on the text), and a candidate
    /// is admitted on EITHER a semantic signal (true cosine over
    /// `action_min_similarity`) OR a lexical one (a shared keyword). The
    /// lexical path is deliberate robustness: when the embedder is weak or a
    /// non-semantic fallback, the vector is noise and only the words find the
    /// rule, so the old tag lookup's embedder-independence is preserved without
    /// its hardcoded action vocabulary. Ranking is
    /// `(cosine + keyword_bonus) * type_weight`, truncated to `k`. All knobs in
    /// [`CognitiveConfig`].
    pub fn recall_for_action(
        &self,
        action_embedding: &[f32],
        action_text: Option<&str>,
        agent_id: Option<AgentId>,
        user_id: Option<UserId>,
        k: usize,
    ) -> MenteResult<Vec<MemoryNode>> {
        if action_embedding.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let cfg = &self.cognitive_config;
        // Searched within the caller's scope, so another owner's memories
        // never take the places of the caller's rules.
        let hits = self
            .recall_detailed(&RecallRequest {
                query_text: action_text,
                agent: agent_id,
                user: user_id,
                ..RecallRequest::new(
                    action_embedding,
                    k.saturating_mul(cfg.action_overfetch.max(1)),
                )
            })?
            .hits;

        let action_tokens: Vec<String> = action_text
            .map(|t| keyword_tokens(t, cfg.action_keyword_min_len))
            .unwrap_or_default();

        let mut scored: Vec<(MemoryNode, f32)> = Vec::new();
        for hit in hits {
            let Ok(node) = self.get_memory(hit.id) else {
                continue;
            };
            // Something to do later shows when its moment has come, not because
            // it resembles what is being done.
            if node.intention.is_some() {
                continue;
            }
            let weight = cfg.action_type_weights[action_type_index(node.memory_type)];
            if weight <= 0.0 {
                continue;
            }
            // True cosine is the semantic signal; a shared keyword is the
            // lexical one. Absolute cosine thresholds are embedder-coupled, so
            // the keyword path is what carries recall when the vector is weak.
            // An action that is a situation the memory is for counts the same.
            let woken = hit.situation.is_some();
            let sim = hit
                .similarity
                .unwrap_or(0.0)
                .max(hit.situation.unwrap_or(0.0));
            let keyword = !action_tokens.is_empty()
                && shares_keyword(&action_tokens, &node.content, cfg.action_keyword_min_len);
            if sim < cfg.action_min_similarity && !keyword && !woken {
                continue;
            }
            let relevance = sim
                + if keyword {
                    cfg.action_keyword_weight
                } else {
                    0.0
                };
            scored.push((node, relevance * weight));
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.0.created_at.cmp(&a.0.created_at))
                .then(b.0.id.cmp(&a.0.id))
        });
        scored.truncate(k);
        Ok(scored.into_iter().map(|(node, _)| node).collect())
    }

    /// Vector similarity search at a specific point in time.
    ///
    /// Only returns memories that were temporally valid at the given timestamp.
    /// Superseded/contradicted memories are excluded unless the edge itself
    /// was not yet valid at that time.
    pub fn recall_similar_at(
        &self,
        embedding: &[f32],
        k: usize,
        at: Timestamp,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_similar_filtered_at(embedding, k, at, None, None)
    }

    /// Vector similarity search at a specific point in time with optional filters.
    ///
    /// Only returns memories that were temporally valid at the given timestamp.
    /// Superseded/contradicted memories are excluded unless the edge itself
    /// was not yet valid at that time. Optionally filters by tags and time range.
    pub fn recall_similar_filtered_at(
        &self,
        embedding: &[f32],
        k: usize,
        at: Timestamp,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        let req = RecallRequest {
            at: Some(at),
            tags,
            time_range,
            order: RecallOrder::Similarity,
            ..RecallRequest::new(embedding, k)
        };
        Ok(self
            .recall_detailed(&req)?
            .hits
            .into_iter()
            .map(|h| (h.id, h.score))
            .collect())
    }

    /// Hybrid search combining vector similarity and BM25 keyword matching.
    ///
    /// When `query_text` is provided, BM25 results are fused with vector
    /// results for better recall on exact entity names, dates, and specific
    /// terms. The returned value is a ranking score, not a similarity: use
    /// [`Self::recall_detailed`] for both.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_hybrid_at(
        &self,
        embedding: &[f32],
        query_text: Option<&str>,
        k: usize,
        at: Timestamp,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
        current_project: Option<&str>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_hybrid_at_mode(
            embedding,
            query_text,
            k,
            at,
            tags,
            false,
            time_range,
            current_project,
        )
    }

    /// Hybrid recall with configurable tag mode (AND vs OR).
    #[allow(clippy::too_many_arguments)]
    pub fn recall_hybrid_at_mode(
        &self,
        embedding: &[f32],
        query_text: Option<&str>,
        k: usize,
        at: Timestamp,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        current_project: Option<&str>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_hybrid_scoped_at_mode(
            embedding,
            query_text,
            k,
            at,
            tags,
            tags_or,
            time_range,
            None,
            None,
            current_project,
        )
    }

    /// Hybrid recall visible to one (user, agent) scope: a node passes only
    /// when it is visible on BOTH axes, i.e. owned by `agent` or no agent AND
    /// owned by `user` or no user (nil, shared knowledge). `agent: None` /
    /// `user: None` recall globally on that axis, preserving single-owner
    /// behavior. The two axes are orthogonal: agent scoping never widens or
    /// narrows user scoping, and vice versa.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_hybrid_scoped_at_mode(
        &self,
        embedding: &[f32],
        query_text: Option<&str>,
        k: usize,
        at: Timestamp,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        agent: Option<AgentId>,
        user: Option<UserId>,
        current_project: Option<&str>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_hybrid_scoped_with(
            embedding,
            query_text,
            k,
            at,
            tags,
            tags_or,
            time_range,
            agent,
            user,
            current_project,
            &HybridOptions::default(),
        )
    }

    /// [`Self::recall_hybrid_scoped_at_mode`] with per call options: an MMR
    /// weight and a reranker that override the configured ones for this call
    /// only, and relevance first selection (see [`HybridOptions`]).
    #[allow(clippy::too_many_arguments)]
    pub fn recall_hybrid_scoped_with(
        &self,
        embedding: &[f32],
        query_text: Option<&str>,
        k: usize,
        at: Timestamp,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
        agent: Option<AgentId>,
        user: Option<UserId>,
        current_project: Option<&str>,
        opts: &HybridOptions<'_>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        let req = RecallRequest {
            query_text,
            at: Some(at),
            tags,
            tags_or,
            time_range,
            agent,
            user,
            current_project,
            options: *opts,
            ..RecallRequest::new(embedding, k)
        };
        Ok(self
            .recall_detailed(&req)?
            .hits
            .into_iter()
            .map(|h| (h.id, h.score))
            .collect())
    }

    /// Multi-query search with Reciprocal Rank Fusion (RRF).
    ///
    /// Runs multiple vector searches (one per embedding) and merges results
    /// using RRF: score = Σ 1/(k + rank_i). This improves recall by matching
    /// on different semantic aspects of a query.
    /// When `query_texts` is provided, each search also runs BM25 matching.
    pub fn recall_similar_multi(
        &self,
        embeddings: &[Vec<f32>],
        k: usize,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_hybrid_multi(embeddings, None, k, tags, time_range)
    }

    /// Multi-query hybrid search with BM25 + vector fusion.
    ///
    /// Each query text is searched via both BM25 and vector, then all results
    /// are merged via RRF.
    pub fn recall_hybrid_multi(
        &self,
        embeddings: &[Vec<f32>],
        query_texts: Option<&[String]>,
        k: usize,
        tags: Option<&[&str]>,
        time_range: Option<(Timestamp, Timestamp)>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        self.recall_hybrid_multi_mode(embeddings, query_texts, k, tags, false, time_range)
    }

    /// Multi-query hybrid search with configurable tag mode.
    pub fn recall_hybrid_multi_mode(
        &self,
        embeddings: &[Vec<f32>],
        query_texts: Option<&[String]>,
        k: usize,
        tags: Option<&[&str]>,
        tags_or: bool,
        time_range: Option<(Timestamp, Timestamp)>,
    ) -> MenteResult<Vec<(MemoryId, f32)>> {
        use std::collections::HashMap;

        let rrf_k: f32 = 60.0;
        let mut rrf_scores: HashMap<MemoryId, f32> = HashMap::new();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        for (i, emb) in embeddings.iter().enumerate() {
            let qt = query_texts.and_then(|texts| texts.get(i).map(|s| s.as_str()));
            let results =
                self.recall_hybrid_at_mode(emb, qt, k, now, tags, tags_or, time_range, None)?;
            for (rank, (id, _score)) in results.iter().enumerate() {
                *rrf_scores.entry(*id).or_insert(0.0) += 1.0 / (rrf_k + rank as f32);
            }
        }

        let mut merged: Vec<(MemoryId, f32)> = rrf_scores.into_iter().collect();
        merged.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        merged.truncate(k);
        Ok(merged)
    }

    /// Invalidate a memory by setting its valid_until timestamp.
    ///
    /// The memory remains in storage for historical queries but is excluded
    /// from current recall results. This is how to retire one that is out of
    /// date; [`Self::forget`] deletes it.
    pub fn invalidate_memory(&self, id: MemoryId, at: Timestamp) -> MenteResult<()> {
        self.close_memory(id, at, ChangeKind::Ended, ChangedBy::Request, None)
    }

    /// Close a memory at `at` and keep on record what happened to it.
    pub(crate) fn close_memory(
        &self,
        id: MemoryId,
        at: Timestamp,
        what: ChangeKind,
        by: ChangedBy,
        other: Option<MemoryId>,
    ) -> MenteResult<()> {
        debug!("Invalidating memory {} at {}", id, at);
        let page_id = self
            .page_map
            .read()
            .get(&id)
            .copied()
            .ok_or(MenteError::MemoryNotFound(id))?;
        let mut node = self.storage.load_memory(page_id)?;
        node.invalidate(at);
        // The same thing told twice (the engine saw it first, then the caller
        // asked for it) is one change.
        let told = |c: &Change| c.what == what && c.other.is_some() && c.other == other;
        if !node.changes.last().is_some_and(told) {
            node.changes.push(Change {
                at: Self::now_micros(),
                what,
                by,
                other,
            });
        }
        self.update_node(page_id, &node)?;
        Ok(())
    }

    /// Adds a typed, weighted edge between two memories in the graph.
    pub fn relate(&self, edge: MemoryEdge) -> MenteResult<()> {
        debug!("Relating {} -> {}", edge.source, edge.target);
        self.graph.add_relationship(&edge)?;
        Ok(())
    }

    /// Memories loaded from storage since open, whether the page was cached
    /// or read from disk.
    pub fn storage_memory_loads(&self) -> u64 {
        self.storage.memory_loads()
    }

    /// Change the storage record cache budget in bytes at runtime, evicting
    /// as needed when it shrinks. Set at open with `CognitiveConfig::storage`.
    pub fn set_storage_cache_bytes(&self, bytes: u64) {
        self.storage.set_cache_capacity(bytes);
    }

    /// Reads issued to the record file since open (cache misses and scans).
    pub fn storage_page_reads(&self) -> u64 {
        self.storage.page_reads()
    }

    /// Resolve ids to pages under a brief page map read, dropping ids with no
    /// page. Callers load the pages after the lock is released: a page load
    /// can take milliseconds on network storage, and a reader holding the
    /// page map across thousands of them stalls every writer, and with the
    /// lock's writer preference every later reader too (recall included).
    fn pages_of<'a>(&self, ids: impl IntoIterator<Item = &'a MemoryId>) -> Vec<(MemoryId, PageId)> {
        let pm = self.page_map.read();
        ids.into_iter()
            .filter_map(|id| pm.get(id).map(|p| (*id, *p)))
            .collect()
    }

    /// The page of one memory, with the page map lock already released (an
    /// `if let` on a guard expression would hold it through the whole block,
    /// WAL fsync included).
    fn page_of(&self, id: MemoryId) -> Option<PageId> {
        self.page_map.read().get(&id).copied()
    }

    /// Every page in the page map, copied out under a brief read lock.
    fn all_pages(&self) -> Vec<PageId> {
        self.page_map.read().values().copied().collect()
    }

    /// Retrieves a single memory by its ID.
    pub fn get_memory(&self, id: MemoryId) -> MenteResult<MemoryNode> {
        let page_id = self
            .page_map
            .read()
            .get(&id)
            .copied()
            .ok_or(MenteError::MemoryNotFound(id))?;
        self.memory_loads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.storage.load_memory(page_id)
    }

    /// The supersession history of a memory: the chain of older versions this
    /// fact replaced, newest predecessor first, walked over `Supersedes` edges
    /// (source = newer, target = replaced) up to `max_depth` hops.
    ///
    /// The engine keeps superseded memories bi-temporally but recall hides
    /// them, which makes "what was my previous X" unanswerable downstream even
    /// though the answer is stored. This surfaces it: callers can attach the
    /// predecessors of a recalled fact ("phone number is 4321, previously
    /// 1234") without re-deriving graph internals. Cycle-guarded; a memory
    /// with no history returns an empty vec.
    pub fn supersession_history(
        &self,
        id: MemoryId,
        max_depth: usize,
    ) -> MenteResult<Vec<MemoryNode>> {
        let graph = self.graph.graph();
        let mut history = Vec::new();
        let mut seen = std::collections::HashSet::from([id]);
        let mut current = id;
        for _ in 0..max_depth {
            let mut next: Option<MemoryId> = None;
            for (target, edge) in graph.outgoing(current) {
                if edge.edge_type == EdgeType::Supersedes && !seen.contains(&target) {
                    next = Some(target);
                    break;
                }
            }
            let Some(prev) = next else { break };
            seen.insert(prev);
            match self.get_memory(prev) {
                Ok(node) => history.push(node),
                // A dangling edge (predecessor forgotten) ends the chain.
                Err(_) => break,
            }
            current = prev;
        }
        Ok(history)
    }

    /// The version of a fact that `id` replaced last, for showing it beside
    /// the current one. Recall hides a replaced memory, so without this "what
    /// was it before" cannot be answered. None when nothing was replaced, or
    /// when the older one belongs to another owner, says the same, or was never
    /// so itself (a suggestion, a plan).
    pub fn earlier_version(&self, id: MemoryId) -> Option<MemoryNode> {
        let node = self.get_memory(id).ok()?;
        self.graph
            .graph()
            .outgoing(id)
            .into_iter()
            .filter(|(_, edge)| {
                edge.edge_type == EdgeType::Supersedes && edge.valid_until.is_none()
            })
            .filter_map(|(older, _)| self.get_memory(older).ok())
            .filter(|older| {
                older.agent_id == node.agent_id
                    && older.user_id == node.user_id
                    && !older.stands_alone()
                    && older.is_settled()
                    && older.content.trim() != node.content.trim()
            })
            .max_by_key(MemoryNode::effective_time)
    }

    /// Returns all memory IDs currently stored in the database.
    pub fn memory_ids(&self) -> Vec<MemoryId> {
        self.page_map.read().keys().copied().collect()
    }

    /// Returns the number of memories currently stored.
    pub fn memory_count(&self) -> usize {
        self.page_map.read().len()
    }

    /// O(1) dashboard counts (scope tree, stats): non-internal total and counts
    /// by type, owner, and project. Grounded by a one-time recount on the first
    /// read (which also folds in any writes made before that read) and kept
    /// current by store/forget thereafter, so a read is a lock and a clone. The
    /// counts are re-grounded whenever the database is reopened, which bounds any
    /// drift from an edit path the incremental hook does not cover to a single
    /// process lifetime.
    pub fn scope_counts(&self) -> ScopeCounts {
        if !self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.recompute_scope_counts();
        }
        self.scope_counts.read().clone()
    }

    /// The dashboard counts without ever blocking on a recount: the grounded
    /// counts when ready, otherwise the last persisted value (possibly a little
    /// stale, or zero on a database that never persisted them). The bool is
    /// whether they are grounded. Request paths use this and ground the counts
    /// off the request, so an open never makes a dashboard read walk the tenant.
    pub fn scope_counts_approx(&self) -> (ScopeCounts, bool) {
        let ready = self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed);
        (self.scope_counts.read().clone(), ready)
    }

    /// Rebuild the scope counts from every stored memory (one load each). Runs
    /// only on the first read or when drift is detected, never on the hot path.
    /// Single flight: callers that arrive while a recount runs wait for it and
    /// reuse its result instead of starting their own.
    fn recompute_scope_counts(&self) {
        let _one = self.scope_recount.lock();
        if self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        let hidden = self.cognitive_config.hidden_count_tags.clone();
        let mut counts = ScopeCounts::default();
        for id in self.memory_ids() {
            if let Ok(node) = self.get_memory(id) {
                counts.apply(&node, 1, &hidden);
            }
        }
        *self.scope_counts.write() = counts;
        self.scope_counts_ready
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    const STATS_SNAPSHOT_BLOB: &'static str = "stats_snapshot_v1";

    /// Recompute the materialized [`StatsSnapshot`] in one pass over the tenant
    /// and persist it. This is the ONLY place the whole-tenant health/usage scan
    /// happens: it is driven by the background maintenance sweep (which already
    /// walks every node for archival), never the dashboard read path, so no
    /// request ever pays O(N). Uses the same hidden-tag exclusion as the scope
    /// counts so the two agree.
    pub fn refresh_stats_snapshot(&self) -> StatsSnapshot {
        let hidden = &self.cognitive_config.hidden_count_tags;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();

        let mut total_health = 0.0f64;
        let mut count = 0u64;
        let mut health_hist = [0u64; 5];
        let mut project_usage: HashMap<String, u64> = HashMap::new();
        let mut scope_usage: HashMap<String, u64> = HashMap::new();
        let mut entity_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut communities = 0u64;

        for pid in &page_ids {
            let Ok(node) = self.storage.load_memory(*pid) else {
                continue;
            };
            // Entity and community totals count the tenant's nil-owner pool, the
            // same scope the dashboard's entity/community reads use.
            if node.user_id.is_nil() && node.agent_id.is_nil() {
                for tag in &node.tags {
                    if let Some(name) = tag.strip_prefix("entity:") {
                        entity_names.insert(name.to_lowercase().trim().to_string());
                    } else if tag == "community_summary" {
                        communities += 1;
                    }
                }
            }
            // Analytics reflect curated knowledge, not internal working material.
            if node.tags.iter().any(|t| hidden.iter().any(|h| h == t)) {
                continue;
            }
            let health = self.decayed_salience_at(&node, now) as f64;
            total_health += health;
            count += 1;
            health_hist[((health * 5.0) as usize).min(4)] += 1;

            let recalls = node.access_count as u64;
            let scope = if node.tags.iter().any(|t| t == "scope:always") {
                "always"
            } else {
                "contextual"
            };
            *scope_usage.entry(scope.to_string()).or_insert(0) += recalls;
            for tag in &node.tags {
                if let Some(project) = tag.strip_prefix("scope:project:") {
                    *project_usage.entry(project.to_string()).or_insert(0) += recalls;
                }
            }
        }

        let snapshot = StatsSnapshot {
            computed_at_us: now,
            count,
            avg_health: if count > 0 {
                total_health / count as f64
            } else {
                1.0
            },
            health_distribution: health_hist.to_vec(),
            project_usage,
            scope_usage,
            entities: entity_names.len() as u64,
            communities,
        };
        if let Ok(bytes) = serde_json::to_vec(&snapshot) {
            self.write_blob(Self::STATS_SNAPSHOT_BLOB, &bytes);
        }
        snapshot
    }

    /// The last materialized analytics snapshot, or None if the maintenance sweep
    /// has not produced one yet (a brand-new tenant). O(1): a small blob read, no
    /// scan. Callers serve the exact O(1) scope counts alongside this and, on a
    /// None, kick a background [`Self::refresh_stats_snapshot`] rather than
    /// blocking the request on the scan.
    pub fn stats_snapshot(&self) -> Option<StatsSnapshot> {
        self.read_blob(Self::STATS_SNAPSHOT_BLOB)
            .and_then(|b| serde_json::from_slice::<StatsSnapshot>(&b).ok())
    }

    /// Read a persisted per-tenant blob by key (under `<path>/blobs/`), or None
    /// if absent. Lets the host cache an expensive derived result (e.g. the
    /// stats page) on the tenant's own storage, so a cold reopen serves it
    /// without recomputing.
    pub fn read_blob(&self, key: &str) -> Option<Vec<u8>> {
        std::fs::read(self.blob_path(key)).ok()
    }

    /// Persist a per-tenant blob by key. Best effort; a failed write just makes
    /// the next read a miss.
    pub fn write_blob(&self, key: &str, data: &[u8]) {
        let path = self.blob_path(key);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(path, data);
    }

    fn blob_path(&self, key: &str) -> PathBuf {
        // Collapse the key to one safe path segment so it cannot escape the dir.
        let safe: String = key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.path.join("blobs").join(safe)
    }

    /// Ids of the newest `limit` memories (descending by creation time),
    /// excluding any tagged with an `exclude_tags` entry and beginning after
    /// `after` when given. Resolved entirely from the temporal and bitmap
    /// indexes: no memory content is loaded and no full scan runs, so serving a
    /// page of a dashboard list costs the size of the page, not the size of the
    /// store. The caller loads only the returned ids with [`Self::get_memory`].
    pub fn recent_memory_ids(
        &self,
        limit: usize,
        exclude_tags: &[&str],
        after: Option<MemoryId>,
    ) -> Vec<MemoryId> {
        let skip = self.ids_with_any_tag(exclude_tags);
        self.index.temporal.latest_filtered(limit, &skip, after)
    }

    /// Oldest-first page of memory ids, excluding any carrying an `exclude_tags`
    /// tag, beginning after `after`. The ascending mirror of
    /// [`Self::recent_memory_ids`], served from the temporal index with no scan,
    /// so oldest-first browse (and contextual browse, by excluding `scope:always`)
    /// is bounded by the page.
    pub fn oldest_memory_ids(
        &self,
        limit: usize,
        exclude_tags: &[&str],
        after: Option<MemoryId>,
    ) -> Vec<MemoryId> {
        let skip = self.ids_with_any_tag(exclude_tags);
        self.index.temporal.oldest_filtered(limit, &skip, after)
    }

    /// The most recent `k` memories, newest first, straight from the temporal
    /// index. Unlike browse, this includes internal turns (empty skip set): the
    /// point is "what just happened / where did we leave off", which is the raw
    /// activity. It is a separate recency channel, so it never touches semantic
    /// recall or its ranking; the temporal index is per tenant and persisted, so
    /// a fresh session sees the full history with no lag.
    pub fn recall_recent(&self, k: usize) -> Vec<MemoryNode> {
        let empty = std::collections::HashSet::new();
        self.index
            .temporal
            .latest_filtered(k, &empty, None)
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .collect()
    }

    /// Ids of every memory carrying `tag`, straight from the bitmap index. No
    /// content is loaded and no scan runs, so a small tagged set (standing
    /// rules, the profile node, a project) is found in time proportional to the
    /// set, not the store.
    pub fn memory_ids_with_tag(&self, tag: &str) -> Vec<MemoryId> {
        self.index.bitmap.query_tag(tag)
    }

    /// Ids of memories of a given type, from the reserved type key in the bitmap
    /// index (O(matches), no scan). `type_str` is the canonical browse string
    /// (e.g. `semantic`, `anti_pattern`); it must match [`mentedb_index::manager::type_name`]
    /// so the set equals a per-node type filter's.
    pub fn memory_ids_of_type_str(&self, type_str: &str) -> Vec<MemoryId> {
        self.index
            .bitmap
            .query_tag(&mentedb_index::manager::type_index_key_str(type_str))
    }

    /// Ids of memories owned by a given user, from the reserved owner key in the
    /// bitmap index (O(matches), no scan).
    pub fn memory_ids_for_user(&self, user: UserId) -> Vec<MemoryId> {
        self.index
            .bitmap
            .query_tag(&mentedb_index::manager::user_index_key(user))
    }

    /// Whether memories of more than one user are stored here. Shared memories
    /// belong to nobody and do not count.
    pub fn has_several_users(&self) -> bool {
        let nobody = mentedb_index::manager::user_index_key(UserId::nil());
        let prefix = mentedb_index::manager::USER_KEY_PREFIX;
        self.index.bitmap.count_used(prefix, &nobody, 2) > 1
    }

    /// Ids of memories owned by a given agent, from the reserved owner key in the
    /// bitmap index (O(matches), no scan).
    pub fn memory_ids_for_agent(&self, agent: AgentId) -> Vec<MemoryId> {
        self.index
            .bitmap
            .query_tag(&mentedb_index::manager::agent_index_key(agent))
    }

    /// Count of memories that carry none of `exclude_tags`, from the O(1) total
    /// and the bitmap index. Never loads content or scans; the union of the
    /// excluded tag sets is computed in memory.
    pub fn count_excluding_tags(&self, exclude_tags: &[&str]) -> usize {
        let excluded = self.ids_with_any_tag(exclude_tags).len();
        self.memory_count().saturating_sub(excluded)
    }

    /// The union of the id sets for `tags`, from the bitmap index. In memory,
    /// no storage loads.
    fn ids_with_any_tag(&self, tags: &[&str]) -> std::collections::HashSet<MemoryId> {
        let mut set = std::collections::HashSet::new();
        for tag in tags {
            for id in self.index.bitmap.query_tag(tag) {
                set.insert(id);
            }
        }
        set
    }

    /// `(contradicts, supersedes)` conflict-edge counts from the in-memory
    /// graph, deduping undirected contradiction pairs so A<->B counts once.
    /// One O(edges) pass, no node content loaded and no per-node delta-log
    /// rescan, so a conflict badge costs a graph tally rather than a full scan.
    /// Byte-identical re-saves are routed to `Derived` edges at write time, so
    /// they never appear here.
    pub fn conflict_edge_counts(&self) -> (usize, usize) {
        self.graph().conflict_edge_counts()
    }

    /// Every live conflict-class edge as `(source, target, type, weight)`, read
    /// in O(conflicts) from the graph's maintained pair list. The dashboard
    /// conflict view uses this to enumerate the actual pairs without walking
    /// every node's out-edges (which rescans the delta log per node).
    pub fn conflict_edges(&self) -> Vec<(MemoryId, MemoryId, EdgeType, f32)> {
        self.graph().conflict_edges()
    }

    /// Fold one op's latency into an exponentially-weighted moving average, in
    /// microseconds. An EMA (not a lifetime mean) so a one-off slow op, e.g. right
    /// after a cold open, decays out over the next few ops instead of permanently
    /// skewing the number; it tracks recent, warm engine performance. Lock-free.
    fn record_latency(ema: &std::sync::atomic::AtomicU64, elapsed: std::time::Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let sample = elapsed.as_micros() as u64;
        let n = LATENCY_EMA_WINDOW;
        let mut cur = ema.load(Relaxed);
        loop {
            let next = if cur == 0 {
                sample
            } else {
                (cur * (n - 1) + sample) / n
            };
            match ema.compare_exchange_weak(cur, next, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Snapshot the engine's operational metrics (writes, reads, cache, storage,
    /// index, graph, standing rules) for a `/metrics` exporter. O(1), no scan.
    pub fn metrics(&self) -> DbMetrics {
        use std::sync::atomic::Ordering::Relaxed;
        let bp = self.storage.buffer_stats();
        let page_count = self.storage.page_count();
        DbMetrics {
            memory_count: self.memory_count() as u64,
            stores: self.stores.load(Relaxed),
            memory_loads: self.memory_loads.load(Relaxed),
            recalls: self.recalls.load(Relaxed),
            avg_store_latency_us: self.store_latency_us.load(Relaxed),
            avg_search_latency_us: self.search_latency_us.load(Relaxed),
            buffer_pool_hits: bp.hits,
            buffer_pool_misses: bp.misses,
            buffer_pool_evictions: bp.evictions,
            buffer_pool_pages: bp.resident_pages,
            cache_bytes: bp.resident_bytes,
            cache_capacity_bytes: bp.capacity_bytes,
            storage_bytes: page_count * mentedb_storage::BLOCK_SIZE as u64,
            page_count,
            storage_bytes_read: self.storage.bytes_read(),
            vector_index_size: self.index.hnsw.len() as u64,
            graph_nodes: self.graph.graph().node_count() as u64,
            standing_rules: self.count_standing_rules() as u64,
        }
    }

    /// Accurate count of pinned standing rules. The tag index can over-count after
    /// an un-pin re-indexed on an older engine (the tag was removed from the node
    /// but lingered in the bitmap), so verify each candidate still carries the tag.
    /// Cheap: it loads only the (few, capped) candidates, not the whole corpus.
    fn count_standing_rules(&self) -> usize {
        self.index
            .bitmap
            .query_tag("scope:always")
            .into_iter()
            .filter(|id| {
                self.get_memory(*id)
                    .map(|n| n.tags.iter().any(|t| t == "scope:always"))
                    .unwrap_or(false)
            })
            .count()
    }

    /// A bounded, paginated page of stored memories for admin browsing, ordered by
    /// id so pagination is stable. Only `limit` nodes are loaded from storage per
    /// call (paginate over the id set first, then load), so it stays cheap even on
    /// a large store. Optional filters narrow the loaded page by owning agent,
    /// memory type, and a case-insensitive content substring. Returns the total
    /// memory count (for the pager) alongside the page.
    pub fn list_memories(
        &self,
        limit: usize,
        offset: usize,
        agent: Option<AgentId>,
        memory_type: Option<MemoryType>,
        content_query: Option<&str>,
    ) -> MenteResult<(usize, Vec<MemoryNode>)> {
        let (total, window) = {
            let pm = self.page_map.read();
            let mut ids: Vec<(MemoryId, PageId)> = pm.iter().map(|(i, p)| (*i, *p)).collect();
            ids.sort_unstable_by_key(|(i, _)| *i);
            let window: Vec<PageId> = ids
                .into_iter()
                .skip(offset)
                .take(limit)
                .map(|(_, p)| p)
                .collect();
            (pm.len(), window)
        };
        let needle = content_query.map(|q| q.to_lowercase());
        let mut out = Vec::new();
        for page_id in window {
            if let Ok(node) = self.storage.load_memory(page_id) {
                if agent.is_some_and(|a| node.agent_id != a) {
                    continue;
                }
                if memory_type.is_some_and(|t| node.memory_type != t) {
                    continue;
                }
                if let Some(n) = &needle
                    && !node.content.to_lowercase().contains(n)
                {
                    continue;
                }
                out.push(node);
            }
        }
        Ok((total, out))
    }

    /// Removes a memory from storage, indexes, and the graph.
    ///
    /// One half of a conversation turn takes the other with it: what the user
    /// said and the reply are stored apart but are one turn.
    pub fn forget(&self, id: MemoryId) -> MenteResult<()> {
        if let Some(other) = self.other_half(id) {
            self.forget_one(other)?;
        }
        self.forget_one(id)
    }

    fn forget_one(&self, id: MemoryId) -> MenteResult<()> {
        debug!("Forgetting memory {}", id);

        if let Some(page_id) = self.page_of(id) {
            if let Ok(node) = self.storage.load_memory(page_id) {
                self.index.remove_memory(id, &node);
                self.drop_session_line(&node);
                if self
                    .scope_counts_ready
                    .load(std::sync::atomic::Ordering::Relaxed)
                {
                    self.scope_counts.write().apply(
                        &node,
                        -1,
                        &self.cognitive_config.hidden_count_tags,
                    );
                }
            }
            // Durable delete: WAL-logged page free, so the memory does not
            // resurrect when the page map is rebuilt on reopen.
            self.storage.delete_memory(page_id)?;
        }
        self.note_write(id);

        self.graph.remove_memory(id);
        self.page_map.write().remove(&id);
        Ok(())
    }

    /// Clean up the standing-rules (`scope:always`) set: remove exact-content
    /// duplicates (keeping the healthiest copy) and un-pin every auto-pinned
    /// always-rule, keeping only rules the user explicitly pinned
    /// (`source:manual`) and the user profile (which the engine pins deliberately
    /// so it injects every session).
    ///
    /// `scope:always` force-injects a memory into every assembled context
    /// regardless of relevance, so the set must stay tiny; distilled facts belong
    /// in relevance-based recall, not a fixed always-list. This is the single
    /// source of truth for the policy, shared by the hosted platform, the local
    /// daemon, and any SDK consumer, so behavior cannot drift between them.
    pub fn prune_standing_rules(&self) -> MenteResult<PruneReport> {
        use std::collections::{HashMap, HashSet};

        // Candidates come from the tag index, not a load of every memory: on a
        // large database that full load took minutes, and callers hold the
        // account write lock while this runs. The tag is re-checked on the
        // loaded node in case the index lags a write.
        let always: Vec<MemoryNode> = self
            .memory_ids_with_tag("scope:always")
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .filter(|n| n.tags.iter().any(|t| t == "scope:always"))
            .collect();

        let mut report = PruneReport {
            total_always: always.len(),
            ..Default::default()
        };

        // Collapse exact-content duplicates of one owner: keep the healthiest
        // copy, forget the rest.
        let mut by_content: HashMap<_, Vec<&MemoryNode>> = HashMap::new();
        for n in &always {
            by_content
                .entry((n.agent_id, n.user_id, n.content.as_str()))
                .or_default()
                .push(n);
        }
        let mut prune_ids: HashSet<MemoryId> = HashSet::new();
        for (_content, mut group) in by_content {
            if group.len() > 1 {
                report.duplicate_groups += 1;
                group.sort_by(|a, b| {
                    b.salience
                        .partial_cmp(&a.salience)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for n in group.into_iter().skip(1) {
                    prune_ids.insert(n.id);
                }
            }
        }

        // Un-pin every auto-pinned always-rule (not source:manual, not the
        // profile). Keep the memory, drop the pin.
        let mut to_unpin: Vec<MemoryNode> = Vec::new();
        for n in &always {
            if prune_ids.contains(&n.id) {
                continue;
            }
            let is_manual = n.tags.iter().any(|t| t == "source:manual");
            let is_profile = n.tags.iter().any(|t| t == "user_profile");
            if !is_manual && !is_profile {
                to_unpin.push(n.clone());
            }
        }

        // Cap the count. Whatever survives dedup and un-pinning is manual pins
        // plus the profile; the profile is always kept and does not count. If the
        // remaining manual pins exceed always_max, demote the lowest-salience
        // excess to ordinary memories so the always-list stays bounded even when a
        // user has pinned hundreds of rules by hand.
        let unpin_ids: HashSet<MemoryId> = to_unpin.iter().map(|n| n.id).collect();
        let mut survivors: Vec<&MemoryNode> = always
            .iter()
            .filter(|n| !prune_ids.contains(&n.id) && !unpin_ids.contains(&n.id))
            .filter(|n| !n.tags.iter().any(|t| t == "user_profile"))
            .collect();
        if survivors.len() > self.cognitive_config.always_max {
            survivors.sort_by(|a, b| {
                b.salience
                    .partial_cmp(&a.salience)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for n in survivors.into_iter().skip(self.cognitive_config.always_max) {
                report.capped += 1;
                to_unpin.push(n.clone());
            }
        }

        for id in prune_ids {
            self.forget(id)?;
            report.pruned.push(id);
        }
        for mut n in to_unpin {
            n.tags.retain(|t| t != "scope:always");
            let id = n.id;
            self.store(n)?;
            report.unpinned.push(id);
        }

        Ok(report)
    }

    /// Returns a reference to the underlying graph manager.
    pub fn graph(&self) -> &GraphManager {
        &self.graph
    }

    /// Returns a mutable reference to the underlying graph manager.
    #[deprecated(note = "GraphManager now uses interior mutability; use graph() instead")]
    pub fn graph_mut(&mut self) -> &mut GraphManager {
        &mut self.graph
    }

    /// Returns a reference to the cognitive configuration.
    pub fn cognitive_config(&self) -> &CognitiveConfig {
        &self.cognitive_config
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Write Inference
    // -----------------------------------------------------------------------

    /// Run write inference on a newly stored memory.
    ///
    /// Finds semantically similar existing memories, runs the inference engine
    /// to detect contradictions and relationships, then applies the actions
    /// (creating edges, invalidating superseded memories, etc.).
    /// Compare a new memory with its neighbours and act on what that shows.
    /// Returns the plain links it implies, for the caller to add with those of
    /// the other memories of the same write.
    #[must_use]
    fn run_write_inference(&self, new_memory: &MemoryNode) -> Vec<MemoryEdge> {
        // Find candidate memories to compare against via vector search.
        // We load a small set of the most similar memories.
        let candidates = if !new_memory.embedding.is_empty() {
            // Scope to the new memory's owner on BOTH axes: contradiction and
            // relationship inference must never compare against another user's
            // or another agent's memories. Nil owned (shared/global) memories
            // stay in scope. Nearest by true cosine, so an old memory this one
            // replaces is found however much fresher everything else is. One
            // extra because the new memory finds itself.
            self.nearest(
                &new_memory.embedding,
                WRITE_INFERENCE_CANDIDATES + 1,
                Some(new_memory.agent_id),
                Some(new_memory.user_id),
            )
            .unwrap_or_default()
        } else {
            vec![]
        };

        if candidates.is_empty() {
            return Vec::new();
        }

        // Load the actual MemoryNode data for each candidate.
        let pages = self.pages_of(
            candidates
                .iter()
                .map(|(id, _)| id)
                .filter(|id| **id != new_memory.id),
        );
        let existing: Vec<MemoryNode> = pages
            .into_iter()
            .filter_map(|(_, pid)| self.storage.load_memory(pid).ok())
            .collect();

        if existing.is_empty() {
            return Vec::new();
        }

        // A memory may be linked to a shared one, but only its own owner's
        // memories are its copies or can be corrected by it: a shared one
        // still holds for everybody else.
        let (own, shared): (Vec<MemoryNode>, Vec<MemoryNode>) = existing
            .into_iter()
            .partition(|m| m.agent_id == new_memory.agent_id && m.user_id == new_memory.user_id);
        let mut actions = self.write_inference.infer_on_write(new_memory, &own, &[]);
        actions.extend(
            self.write_inference
                .infer_on_write(new_memory, &shared, &[])
                .into_iter()
                .filter(|a| {
                    matches!(
                        a,
                        InferredAction::CreateEdge {
                            edge_type: EdgeType::Related,
                            ..
                        }
                    )
                }),
        );

        let action_count = actions.len();
        let (links, others): (Vec<_>, Vec<_>) = actions
            .into_iter()
            .partition(|a| matches!(a, InferredAction::CreateEdge { .. }));
        let mut links: Vec<MemoryEdge> = links
            .into_iter()
            .filter_map(|a| match a {
                InferredAction::CreateEdge {
                    source,
                    target,
                    edge_type,
                    weight,
                } => Some(Self::inferred_edge(source, target, edge_type, weight)),
                _ => None,
            })
            .collect();
        // A belief change spreads along links, so they go in before it.
        if !others.is_empty() {
            self.add_inferred_links(&std::mem::take(&mut links));
        }
        for action in others {
            if let Err(e) = self.apply_inferred_action(action) {
                warn!("Failed to apply inferred action: {}", e);
            }
        }
        if action_count > 0 {
            debug!(
                "Write inference for {} produced {} actions",
                new_memory.id, action_count
            );
        }
        links
    }

    /// Add links the engine inferred, in one logged write. Links already in
    /// the graph are left as they are. Failing to link is not a failure to
    /// store.
    fn add_inferred_links(&self, links: &[MemoryEdge]) {
        let links: Vec<MemoryEdge> = {
            let graph = self.graph.graph();
            links
                .iter()
                .filter(|l| {
                    !graph
                        .outgoing(l.source)
                        .iter()
                        .any(|(target, e)| *target == l.target && e.edge_type == l.edge_type)
                })
                .cloned()
                .collect()
        };
        if self.graph.add_relationships(&links).is_ok() {
            return;
        }
        // One end was forgotten meanwhile: keep the links that still hold.
        for link in &links {
            if let Err(e) = self.graph.add_relationship(link) {
                warn!("Failed to add inferred link: {}", e);
            }
        }
    }

    /// Set one memory's confidence through the durable update path. Returns
    /// whether the memory exists (a memory forgotten meanwhile is skipped).
    pub(crate) fn set_memory_confidence(&self, id: MemoryId, confidence: f32) -> MenteResult<bool> {
        let Some(pid) = self.page_of(id) else {
            return Ok(false);
        };
        let mut node = self.storage.load_memory(pid)?;
        node.confidence = confidence.clamp(0.0, 1.0);
        self.update_node(pid, &node)?;
        Ok(true)
    }

    /// Spread a change of `delta` in `root`'s confidence to the memories that
    /// depend on it, as configured by `CognitiveConfig::belief_propagation`.
    /// The root itself is not touched: the `UpdateConfidence` that precedes a
    /// `PropagateBeliefChange` already set it. Returns how many memories
    /// changed.
    ///
    /// The graph walk runs under the graph read lock alone and returns plain
    /// ids, so neither the graph lock nor the page map lock is held while a
    /// dependent is loaded or written. Each write goes through `update_node`,
    /// which also drops the memory's cached mode probe and decay inputs.
    pub(crate) fn apply_belief_propagation(
        &self,
        root: MemoryId,
        delta: f32,
    ) -> MenteResult<usize> {
        let changes = self.graph.propagate_belief_delta(
            root,
            delta,
            &self.cognitive_config.belief_propagation,
        );
        let mut changed = 0;
        for (id, change) in changes {
            let Some(pid) = self.page_of(id) else {
                continue;
            };
            let mut node = self.storage.load_memory(pid)?;
            let confidence = (node.confidence + change).clamp(0.0, 1.0);
            if confidence == node.confidence {
                continue;
            }
            node.confidence = confidence;
            self.update_node(pid, &node)?;
            changed += 1;
        }
        if changed > 0 {
            debug!("Belief change at {root} (delta={delta}) moved {changed} dependent memories");
        }
        Ok(changed)
    }

    fn inferred_edge(
        source: MemoryId,
        target: MemoryId,
        edge_type: EdgeType,
        weight: f32,
    ) -> MemoryEdge {
        MemoryEdge {
            source,
            target,
            edge_type,
            weight,
            created_at: Self::now_micros(),
            valid_from: None,
            valid_until: None,
            label: None,
        }
    }

    /// Apply a single inferred action from the write inference engine.
    pub(crate) fn apply_inferred_action(&self, action: InferredAction) -> MenteResult<()> {
        match action {
            InferredAction::CreateEdge {
                source,
                target,
                edge_type,
                weight,
            } => {
                debug!(
                    "Auto-creating {:?} edge {} -> {}",
                    edge_type, source, target
                );
                self.graph
                    .add_relationship(&Self::inferred_edge(source, target, edge_type, weight))?;
            }
            InferredAction::InvalidateMemory {
                memory,
                superseded_by,
                valid_until,
            } => {
                debug!(
                    "Invalidating memory {} (superseded by {})",
                    memory, superseded_by
                );
                let by = Some(superseded_by);
                self.close_memory(
                    memory,
                    valid_until,
                    ChangeKind::Replaced,
                    ChangedBy::Engine,
                    by,
                )?;
                // Also create the Supersedes edge, in force from the moment
                // the old value stopped being current.
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                let edge = MemoryEdge {
                    source: superseded_by,
                    target: memory,
                    edge_type: EdgeType::Supersedes,
                    weight: 1.0,
                    created_at: now,
                    valid_from: Some(valid_until),
                    valid_until: None,
                    label: None,
                };
                self.graph.add_relationship(&edge)?;
            }
            InferredAction::DeduplicateExact { duplicate, keeper } => {
                debug!("Deduplicating exact copy {duplicate} into {keeper}");
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                self.close_memory(
                    duplicate,
                    now,
                    ChangeKind::Merged,
                    ChangedBy::Engine,
                    Some(keeper),
                )?;
                // Derived edge (dedup lineage), NOT Supersedes: an exact copy is
                // deduplicated, not a meaningful supersession, so it must not
                // surface in the contradiction/supersession view.
                let edge = MemoryEdge {
                    source: keeper,
                    target: duplicate,
                    edge_type: EdgeType::Derived,
                    weight: 1.0,
                    created_at: now,
                    valid_from: None,
                    valid_until: None,
                    label: None,
                };
                self.graph.add_relationship(&edge)?;
            }
            InferredAction::MarkObsolete {
                memory,
                superseded_by,
            } => {
                debug!(
                    "Marking {} obsolete (superseded by {})",
                    memory, superseded_by
                );
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                let by = Some(superseded_by);
                self.close_memory(memory, now, ChangeKind::Replaced, ChangedBy::Engine, by)?;
                let edge = MemoryEdge {
                    source: superseded_by,
                    target: memory,
                    edge_type: EdgeType::Supersedes,
                    weight: 1.0,
                    created_at: now,
                    valid_from: None,
                    valid_until: None,
                    label: None,
                };
                self.graph.add_relationship(&edge)?;
            }
            InferredAction::FlagContradiction {
                existing,
                new,
                reason,
            } => {
                debug!(
                    "Contradiction detected: {} vs {} — {}",
                    existing, new, reason
                );
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                let edge = MemoryEdge {
                    source: new,
                    target: existing,
                    edge_type: EdgeType::Contradicts,
                    weight: 1.0,
                    created_at: now,
                    valid_from: None,
                    valid_until: None,
                    label: Some(reason),
                };
                self.graph.add_relationship(&edge)?;
            }
            InferredAction::UpdateConfidence {
                memory,
                new_confidence,
            } => {
                debug!("Updating confidence for {} to {}", memory, new_confidence);
                self.set_memory_confidence(memory, new_confidence)?;
            }
            InferredAction::PropagateBeliefChange { root, delta } => {
                debug!("Propagating belief change from {} (delta={})", root, delta);
                self.apply_belief_propagation(root, delta)?;
            }
            InferredAction::UpdateContent {
                memory,
                new_content,
                reason,
            } => {
                debug!("Updating content of {}: {}", memory, reason);
                if let Ok(node) = self.get_memory(memory)
                    && let Some(page) = self.page_of(memory)
                {
                    self.rewrite_text(page, node, new_content)?;
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Salience Decay
    // -----------------------------------------------------------------------

    /// Apply salience decay to a batch of memories in-place.
    ///
    /// Call this during retrieval to ensure scores reflect temporal relevance,
    /// or periodically to maintain salience accuracy across the database.
    pub fn apply_decay(&self, memories: &mut [MemoryNode]) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        for m in memories.iter_mut() {
            if !self.is_decay_exempt(m) {
                self.decay.apply_decay_batch(std::slice::from_mut(m), now);
            }
        }
    }

    /// Whether a memory is pinned against decay and archival: it carries a
    /// `CognitiveConfig::decay_exempt_tags` tag, or its
    /// `CognitiveConfig::decay_exempt_attribute` attribute is boolean `true`.
    pub fn is_decay_exempt(&self, memory: &MemoryNode) -> bool {
        let tagged = memory.tags.iter().any(|t| {
            self.cognitive_config
                .decay_exempt_tags
                .iter()
                .any(|e| e == t)
        });
        tagged
            || memory.intention.is_some()
            || self
                .cognitive_config
                .decay_exempt_attribute
                .as_ref()
                .and_then(|key| memory.attributes.get(key))
                .is_some_and(|v| matches!(v, mentedb_core::memory::AttributeValue::Boolean(true)))
    }

    /// Salience decayed to `at`, or the stored salience for a pinned memory.
    fn decayed_salience_at(&self, memory: &MemoryNode, at: u64) -> f32 {
        self.decayed_salience_of(
            self.is_decay_exempt(memory),
            memory.salience,
            memory.created_at,
            memory.accessed_at,
            memory.access_count,
            at,
        )
    }

    /// [`Self::decayed_salience_at`] from the fields it reads, so a cache of
    /// those fields yields the identical value without loading the memory.
    pub(crate) fn decayed_salience_of(
        &self,
        exempt: bool,
        salience: f32,
        created_at: u64,
        accessed_at: u64,
        access_count: u32,
        at: u64,
    ) -> f32 {
        if exempt {
            return salience;
        }
        self.decay
            .compute_decay(salience, created_at, accessed_at, access_count, at)
    }

    /// Compute the decayed salience for a single memory at the current time.
    pub fn compute_decayed_salience(&self, memory: &MemoryNode) -> f32 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        self.decayed_salience_at(memory, now)
    }

    /// Retained for API compatibility. Does nothing and persists nothing.
    ///
    /// Salience decay is derived on read, not materialized. The stored
    /// `salience` field is the base value as of a memory's last reinforcement
    /// (`accessed_at`); the current, decayed strength is computed on demand via
    /// `compute_decayed_salience` (used by recall scoring and archival).
    ///
    /// This method previously recomputed decay from the stored salience and
    /// wrote the result back. That fed each pass's output in as the next pass's
    /// input, so the effective decay rate scaled with how often maintenance ran
    /// rather than with elapsed time: frequent passes aged and forgot memories
    /// far faster than the configured half-life. Deriving on read removes that
    /// coupling entirely, so it is safe to run maintenance at any cadence.
    pub fn apply_decay_global(&self) -> MenteResult<usize> {
        Ok(0)
    }

    /// One-time repair for databases whose stored salience was corrupted by the
    /// old compounding decay pass, which overwrote each memory's base salience
    /// with a repeatedly re-decayed value. Reset every memory's salience to the
    /// configured maximum and restart its decay clock (`accessed_at = now`), in
    /// place, without re-running write inference, so every surviving memory gets
    /// a fresh, correct decay lease from now. Access counts and every other field
    /// are preserved. Returns the number of memories reset.
    ///
    /// This is idempotent in effect (running it twice just resets an already
    /// healthy base again) and safe to gate behind a one-shot migration flag.
    pub fn reset_decay_state(&self) -> MenteResult<usize> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let max_salience = self.decay.config.max_salience;
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();

        let mut reset = 0;
        for pid in &page_ids {
            if let Ok(mut node) = self.storage.load_memory(*pid) {
                node.salience = max_salience;
                node.accessed_at = now;
                self.update_node(*pid, &node)?;
                reset += 1;
            }
        }
        if reset > 0 {
            info!("Reset decay state for {} memories", reset);
        }
        Ok(reset)
    }

    /// Re-embed every memory at the embedder's current dimension and reindex it.
    ///
    /// This migrates a database whose stored vectors were produced by an
    /// embedder of a different dimension (for example 256 to 1024): each memory's
    /// content is re-embedded with the currently configured embedder, its stored
    /// vector is replaced, and it is removed from and re-added to the vector
    /// index. Memories already at the current dimension are skipped, so it is
    /// idempotent and safe to re-run.
    ///
    /// The migration is safe to run on a live database: the HNSW index checks
    /// vector dimension at query time, so a memory that has not been re-embedded
    /// yet is simply skipped by recall (never returned, never crashing) until
    /// this reaches it. Runs synchronously and re-embeds one memory at a time;
    /// the caller should run it on a blocking pool.
    pub fn reembed_all(&self) -> MenteResult<usize> {
        let reembedded = self.reembed_ids(&self.memory_ids())?;
        if reembedded > 0 {
            info!(
                "Re-embedded {reembedded} memories at dimension {}",
                self.embedding_dim
            );
        }
        Ok(reembedded)
    }

    /// Re-embed the given memories to the current embedding dimension, returning
    /// how many were changed. Memories already at the target dimension, missing,
    /// or not yet embeddable at the target dimension are skipped, so this is
    /// idempotent. Each call's work and its hold on any external write lock are
    /// bounded by `ids.len()`.
    ///
    /// To migrate a whole database without blocking foreground writes for the
    /// entire migration, snapshot `memory_ids()` once and feed it here in
    /// fixed-size chunks, releasing the external write lock between chunks so
    /// foreground writes can interleave. `reembed_all` is the single-call form.
    pub fn reembed_ids(&self, ids: &[MemoryId]) -> MenteResult<usize> {
        let target = self.embedding_dim;
        if target == 0 {
            return Ok(0);
        }
        // Resolve pages up front, then drop the page-map lock before the (slow)
        // load / embed / update loop, matching reembed_all's old structure.
        let pids: Vec<PageId> = {
            let pm = self.page_map.read();
            ids.iter().filter_map(|id| pm.get(id).copied()).collect()
        };

        let mut reembedded = 0usize;
        for pid in &pids {
            let Ok(mut node) = self.storage.load_memory(*pid) else {
                continue;
            };
            // Already at the target dimension: nothing to do.
            let text = node.indexed_text();
            if node.embedding.len() == target || text.is_empty() {
                continue;
            }
            let Some(embedding) = self.embed_text(&text)? else {
                continue;
            };
            // The embedder is not yet producing the target dimension; leave the
            // memory as-is rather than store a second wrong-dimension vector.
            if embedding.len() != target {
                continue;
            }
            check_vector(&embedding)?;
            self.index.remove_vector_only(node.id);
            node.embedding = embedding;
            node.passages = None;
            node.situation_vectors = None;
            self.embed_nodes(std::slice::from_mut(&mut node))?;
            self.update_node(*pid, &node)?;
            self.index.index_memory(&node);
            reembedded += 1;
        }
        Ok(reembedded)
    }

    /// Bring the passage and situation vectors in line with the records. Every
    /// record is read, which on network storage is mostly waiting, so several
    /// are read at once.
    fn read_parts_back(storage: &StorageEngine, index: &IndexManager, pages: Vec<PageId>) {
        const READERS: usize = 8;
        let started = std::time::Instant::now();
        let read = |pages: &[PageId]| {
            let (mut passages, mut situations) = (Vec::new(), Vec::new());
            for page in pages {
                let Ok(node) = storage.load_memory(*page) else {
                    continue;
                };
                if node.passages.is_some() {
                    index.index_passages(&node);
                    passages.push(node.id);
                }
                if node.situation_vectors.is_some() {
                    index.index_situations(&node);
                    situations.push(node.id);
                }
            }
            (passages, situations)
        };
        let share = pages.len().div_ceil(READERS).max(1);
        let (mut passages, mut situations) = (
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
        );
        std::thread::scope(|scope| {
            let readers: Vec<_> = pages
                .chunks(share)
                .map(|some| scope.spawn(move || read(some)))
                .collect();
            for reader in readers {
                match reader.join() {
                    Ok((p, s)) => {
                        passages.extend(p);
                        situations.extend(s);
                    }
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
        index.keep_parts_of(&passages, &situations);
        info!(
            memories = pages.len(),
            with_passages = passages.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "passage vectors brought in line with the records"
        );
    }

    /// Give long memories stored before passages existed their passage
    /// vectors (see [`PassageConfig`]), and memories whose situations could not
    /// be embedded when they were stored the vectors of those. Returns how many were changed. Nothing
    /// runs this on its own, since it costs embedding calls. Safe to repeat;
    /// feed ids in chunks to bound each call's work, as with
    /// [`Self::reembed_ids`].
    pub fn add_missing_passages(&self, ids: &[MemoryId]) -> MenteResult<usize> {
        let mut changed = 0;
        for id in ids {
            let Some(page) = self.page_map.read().get(id).copied() else {
                continue;
            };
            let Ok(mut node) = self.storage.load_memory(page) else {
                continue;
            };
            let lacks_situations = self.lacks_situation_vectors(&node);
            if (node.passages.is_some() && !lacks_situations) || node.embedding.is_empty() {
                continue;
            }
            let had_passages = node.passages.is_some();
            self.embed_nodes(std::slice::from_mut(&mut node))?;
            let passages = !had_passages && node.passages.is_some();
            let situations = lacks_situations && node.situation_vectors.is_some();
            if passages || situations {
                if changed == 0 {
                    let saved = self.path.join("indexes");
                    self.index.outdate_saved_passages(&saved)?;
                    self.index.outdate_saved_situations(&saved)?;
                }
                self.update_node(page, &node)?;
                self.index.index_passages(&node);
                self.index.index_situations(&node);
                changed += 1;
            }
        }
        Ok(changed)
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Consolidation
    // -----------------------------------------------------------------------

    /// Merge similar memories now, and return how many groups were merged.
    ///
    /// [`MenteDb::process_turn`] does this by itself, see
    /// [`CognitiveConfig::consolidate_every_hours`]. Every candidate is
    /// compared with every other one, so one call looks at the newest
    /// [`Self::CONSOLIDATE_AT_ONCE`] of them.
    pub fn consolidate_similar(&self) -> MenteResult<usize> {
        // Marked first, so turns arriving meanwhile do not start it again.
        let now = Self::now_micros();
        self.consolidated_at
            .store(now, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = hosting::write_consolidated_at(&self.path, now) {
            warn!(error = %e, "saving when memories were last merged failed");
        }
        let mut eligible = self.consolidation_eligible();
        eligible.sort_by_key(|m| std::cmp::Reverse(m.created_at));
        eligible.truncate(Self::CONSOLIDATE_AT_ONCE);
        let mut merged = 0;
        for c in self.similar_groups(&eligible, 2, 0.85) {
            // Similar to the next one is not similar to all, so a long chain
            // becomes several short texts, not one long one.
            for group in c.memories.chunks(Self::CONSOLIDATE_GROUP) {
                match self.consolidate_cluster(group) {
                    Ok(_) => merged += 1,
                    Err(e) => debug!(error = %e, "a group of similar memories was not merged"),
                }
            }
        }
        Ok(merged)
    }

    /// How many memories one [`Self::consolidate_similar`] compares.
    pub const CONSOLIDATE_AT_ONCE: usize = 1_000;
    /// How many memories one [`Self::consolidate_similar`] merges into one.
    const CONSOLIDATE_GROUP: usize = 8;

    /// [`Self::consolidate_similar`] when it is time to, else None. Of several
    /// callers at once, one does it. A long running host can call this from a
    /// background task, so that no turn has to.
    pub fn consolidate_if_due(&self) -> MenteResult<Option<usize>> {
        use std::sync::atomic::Ordering::Relaxed;
        const HOUR_US: u64 = 3_600_000_000;
        let every = self.cognitive_config.consolidate_every_hours;
        let last = self.consolidated_at.load(Relaxed);
        let now = Self::now_micros();
        let due = every > 0 && now.saturating_sub(last) >= every.saturating_mul(HOUR_US);
        if !due
            || self
                .consolidated_at
                .compare_exchange(last, now, Relaxed, Relaxed)
                .is_err()
        {
            return Ok(None);
        }
        self.consolidate_similar().map(Some)
    }

    /// Find groups of similar memories that are candidates for consolidation.
    ///
    /// Returns clusters of memories that share high semantic similarity and
    /// could be merged into unified knowledge.
    pub fn find_consolidation_candidates(
        &self,
        min_cluster_size: usize,
        similarity_threshold: f32,
    ) -> MenteResult<Vec<ConsolidationCandidate>> {
        Ok(self.similar_groups(
            &self.consolidation_eligible(),
            min_cluster_size,
            similarity_threshold,
        ))
    }

    /// Load all memories eligible for consolidation.
    fn consolidation_eligible(&self) -> Vec<MemoryNode> {
        let now = Self::now_micros();
        // The page ids are copied out first: this visits every memory, which on
        // a large database on network storage takes minutes, and must not hold
        // the page map.
        self.all_pages()
            .into_iter()
            .filter_map(|pid| self.storage.load_memory(pid).ok())
            .filter(|node| {
                ConsolidationEngine::should_consolidate(node, now)
                    && !node.has_an_end()
                    && !self.has_summary(node.id)
            })
            .collect()
    }

    fn similar_groups(
        &self,
        eligible: &[MemoryNode],
        min_cluster_size: usize,
        similarity_threshold: f32,
    ) -> Vec<ConsolidationCandidate> {
        let by_id: HashMap<MemoryId, &MemoryNode> = eligible.iter().map(|m| (m.id, m)).collect();
        let mut clusters =
            self.consolidation
                .find_candidates(eligible, min_cluster_size, similarity_threshold);
        // A cluster holding two values of one fact would be summarized as if
        // both were true.
        clusters.retain(|c| {
            let members: Vec<&MemoryNode> = c
                .memories
                .iter()
                .filter_map(|id| by_id.get(id).copied())
                .collect();
            !members.iter().enumerate().any(|(i, a)| {
                members[i + 1..].iter().any(|b| {
                    self.write_inference
                        .looks_like_value_update(&a.content, &b.content)
                })
            })
        });
        clusters
    }

    /// Whether a stored memory was already derived from `id`, so maintenance
    /// does not summarize the same turns again on every pass.
    fn has_summary(&self, id: MemoryId) -> bool {
        self.graph
            .graph()
            .incoming(id)
            .iter()
            .any(|(_, e)| e.edge_type == EdgeType::Derived && !e.is_invalidated())
    }

    /// Consolidate a cluster of memories into a single merged memory.
    ///
    /// A new consolidated semantic memory is stored, in the scope its sources
    /// share, with Derived edges back to them. Episodic sources stay
    /// recallable: they are the full record the summary was made from. Other
    /// sources are invalidated (not deleted). Sources in different scopes are
    /// refused.
    pub fn consolidate_cluster(&self, memory_ids: &[MemoryId]) -> MenteResult<MemoryId> {
        let cluster: Vec<MemoryNode> = self
            .pages_of(memory_ids)
            .into_iter()
            .filter_map(|(_, pid)| self.storage.load_memory(pid).ok())
            .collect();

        if cluster.len() < 2 {
            return Err(MenteError::Query(
                "consolidation requires at least 2 memories".into(),
            ));
        }

        // Never merge across owners. find_candidates already groups by both
        // owner axes, but if a caller hands us a hand-built mixed cluster,
        // refuse rather than leak one owner's content into another's
        // consolidated memory. Both axes are checked independently.
        let owner_agent = cluster[0].agent_id;
        if cluster.iter().any(|m| m.agent_id != owner_agent) {
            return Err(MenteError::Query(
                "consolidation cluster mixes agents; refusing to merge across owners".into(),
            ));
        }
        let owner_user = cluster[0].user_id;
        if cluster.iter().any(|m| m.user_id != owner_user) {
            return Err(MenteError::Query(
                "consolidation cluster mixes users; refusing to merge across owners".into(),
            ));
        }

        let scope: Vec<String> = recall::scope_tags(&cluster[0])
            .into_iter()
            .map(str::to_string)
            .collect();
        if cluster.iter().any(|m| recall::scope_tags(m) != scope) {
            return Err(MenteError::Query(
                "consolidation cluster mixes scopes; refusing to merge".into(),
            ));
        }

        // One text cannot say that part of it was only suggested.
        if cluster.iter().any(|m| !m.same_origin(&cluster[0])) {
            return Err(MenteError::Query(
                "consolidation cluster mixes who said it or how it was meant; refusing to merge"
                    .into(),
            ));
        }

        let result = self.consolidation.consolidate(&cluster);

        // Create the consolidated memory node, stamped with BOTH owner axes of
        // the cluster so the derived memory stays scoped exactly as its sources.
        let agent_id = cluster[0].agent_id;
        let user_id = cluster[0].user_id;
        let mut consolidated = MemoryNode::new(
            agent_id,
            result.new_type,
            result.summary,
            result.combined_embedding,
        )
        .with_user_id(user_id);
        consolidated.confidence = result.combined_confidence;
        self.stamp_derived(&mut consolidated, &result.source_memories);

        // A summary is recalled where its sources were, but is never pinned.
        consolidated.tags = scope.into_iter().filter(|t| t != "scope:always").collect();

        let consolidated_id = consolidated.id;
        // An identical summary may exist already; link the sources to that one.
        let consolidated_id = match self.store_with_outcome(consolidated)? {
            StoreOutcome::Stored => consolidated_id,
            StoreOutcome::Duplicate { of } => of,
        };

        // Invalidate source memories and create Derived edges.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        for source in &cluster {
            let source_id = &source.id;
            if *source_id == consolidated_id {
                continue;
            }
            if source.memory_type != MemoryType::Episodic {
                let into = Some(consolidated_id);
                let _ =
                    self.close_memory(*source_id, now, ChangeKind::Merged, ChangedBy::Engine, into);
            }
            let edge = MemoryEdge {
                source: consolidated_id,
                target: *source_id,
                edge_type: EdgeType::Derived,
                weight: 1.0,
                created_at: now,
                valid_from: None,
                valid_until: None,
                label: None,
            };
            let _ = self.graph.add_relationship(&edge);
        }

        info!(
            "Consolidated {} memories into {}",
            result.source_memories.len(),
            consolidated_id
        );
        Ok(consolidated_id)
    }

    /// Flushes all data and closes the database.
    pub fn close(&self) -> MenteResult<()> {
        info!("Closing MenteDB");
        self.flush_full()?;
        self.storage.close()?;
        Ok(())
    }

    /// Close with durability only: checkpoint the WAL and release the
    /// process lock without rewriting snapshots. Reopen reconciles stale
    /// snapshots, so this trades a slower next open for a shutdown fast
    /// enough to release every user's lock inside a deploy drain window.
    ///
    /// The salience decay input cache is the one snapshot it still writes,
    /// before the lock is released: one sequential file of a few dozen bytes
    /// per memory, which keeps `ORDER BY salience DESC LIMIT k` warm across a
    /// deploy instead of loading every memory again on the first query.
    pub fn close_quick(&self) -> MenteResult<()> {
        info!("Quick closing MenteDB");
        self.storage.checkpoint()?;
        // Derived cache: a failure only costs loads after the next open.
        if let Err(e) = self.save_salience_bounds() {
            warn!(error = %e, "salience bound snapshot write failed");
        }
        self.storage.close()?;
        Ok(())
    }

    /// Simulate a process crash for tests: releases the storage process lock
    /// exactly as the operating system would when a process dies, then drops
    /// the instance without flushing or closing anything.
    #[doc(hidden)]
    pub fn simulate_crash(self) {
        self.storage.release_process_lock();
        std::mem::forget(self);
    }

    /// Rebuild all indexes by scanning every memory in storage.
    ///
    /// Use this after index corruption or when index files were overwritten.
    /// Returns the number of memories re-indexed.
    pub fn rebuild_indexes(&self) -> MenteResult<usize> {
        info!("Rebuilding indexes from storage...");
        let ids: Vec<MemoryId> = self.page_map.read().keys().copied().collect();
        let total = ids.len();
        let mut indexed = 0usize;
        for id in ids {
            if let Ok(node) = self.get_memory(id) {
                self.index.index_memory(&node);
                indexed += 1;
            }
        }
        self.index.save(&self.path.join("indexes"))?;
        info!(indexed, total, "index rebuild complete");
        Ok(indexed)
    }

    /// Flush indexes, graph, and storage to disk without closing.
    ///
    /// Call this periodically to ensure cross-session persistence.
    /// Unlike `close()`, the database remains usable after flushing.
    pub fn flush(&self) -> MenteResult<()> {
        debug!("Flushing MenteDB to disk");
        // Durability is the WAL checkpoint, paid on every flush. Index,
        // graph, and cognitive snapshots only accelerate reopen (open
        // reconciles stale ones against storage), so they are amortized
        // across flush_snapshot_interval hot flushes instead of multiplying
        // fsync cost on every write batch.
        self.apply_pending_access();
        self.storage.checkpoint()?;

        let n = self
            .flushes_since_snapshot
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if n >= self.cognitive_config.flush_snapshot_interval {
            self.write_snapshots()?;
        }
        Ok(())
    }

    /// Flush everything including index, graph, and cognitive snapshots.
    /// Used by close and by maintenance, where reopen speed matters more
    /// than write latency.
    pub fn flush_full(&self) -> MenteResult<()> {
        debug!("Full flush of MenteDB to disk");
        self.apply_pending_access();
        self.storage.checkpoint()?;
        self.write_snapshots()
    }

    fn write_snapshots(&self) -> MenteResult<()> {
        self.index.save(&self.path.join("indexes"))?;
        self.graph.save(&self.path.join("graph"))?;
        // Derived cache: a failure only costs probe loads after the next open.
        if let Err(e) = self.save_mode_probes() {
            warn!(error = %e, "mode probe snapshot write failed");
        }
        // Derived cache: a failure only costs loads after the next open.
        if let Err(e) = self.save_salience_bounds() {
            warn!(error = %e, "salience bound snapshot write failed");
        }

        // Persist the dashboard scope counts so a cold reopen loads them in O(1)
        // instead of recounting every memory. Only once they have been grounded;
        // an ungrounded snapshot would just be zeros.
        if self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            // Stamp the memory count so a reopen can tell whether writes landed
            // after this snapshot (WAL replay) and the counts are stale.
            let stamped = (self.memory_count(), &*self.scope_counts.read());
            if let Ok(bytes) = serde_json::to_vec(&stamped) {
                let _ = std::fs::write(self.path.join("scope_counts.json"), bytes);
            }
        }

        self.save_cognitive_snapshots();
        self.flushes_since_snapshot
            .store(0, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Persist cognitive subsystem state (best effort: derived caches).
    fn save_cognitive_snapshots(&self) {
        let cognitive_dir = self.path.join("cognitive");
        if std::fs::create_dir_all(&cognitive_dir).is_ok() {
            let _ = self
                .trajectory
                .read()
                .transitions
                .save(&cognitive_dir.join("transitions.json"), 1);
            let _ = self
                .speculative
                .read()
                .save(&cognitive_dir.join("speculative.json"), 0);
            let _ = self
                .entity_resolver
                .read()
                .save(&cognitive_dir.join("entities.json"));
        }
    }

    /// Executes a query plan against the indexes and graph, returning scored memories.
    ///
    /// `now` is the single instant the whole query is evaluated at: salience
    /// filters, `ORDER BY salience`, and the recall decay blend all read the
    /// memory's decayed salience as of `now`, so one query never mixes two
    /// clocks.
    ///
    /// Every branch applies `scope`, the agent and user the query runs for:
    /// the owner index narrows candidates before LIMIT, and each memory
    /// returned is checked again.
    fn execute_plan(
        &self,
        plan: &QueryPlan,
        now: u64,
        scope: (Option<AgentId>, Option<UserId>),
    ) -> MenteResult<Vec<ScoredMemory>> {
        let mut scored = self.execute_plan_within(plan, now, scope)?;
        scored.retain(|sm| Self::in_scope(&sm.memory, scope));
        Ok(scored)
    }

    fn in_scope(node: &MemoryNode, (agent, user): (Option<AgentId>, Option<UserId>)) -> bool {
        agent_visible(node.agent_id, agent) && user_visible(node.user_id, user)
    }

    fn execute_plan_within(
        &self,
        plan: &QueryPlan,
        now: u64,
        scope: (Option<AgentId>, Option<UserId>),
    ) -> MenteResult<Vec<ScoredMemory>> {
        // None when the query is open on both axes.
        let visible = match plan {
            QueryPlan::TagScan { .. } | QueryPlan::TemporalScan { .. } => {
                self.visible_ids(scope.0, scope.1)
            }
            _ => None,
        };
        let narrow = |ids: Option<std::collections::HashSet<MemoryId>>| match (ids, &visible) {
            (Some(ids), Some(v)) => Some(ids.intersection(v).copied().collect()),
            (ids, v) => ids.or_else(|| v.clone()),
        };
        // A list shows what was true then, `AS OF` a time, or what is true now.
        let at = match plan {
            QueryPlan::VectorSearch {
                filters, condition, ..
            }
            | QueryPlan::TagScan {
                filters, condition, ..
            } => as_of(filters, condition.as_ref()),
            QueryPlan::TemporalScan { filters, .. } => as_of(filters, None),
            _ => None,
        }
        .unwrap_or(now);
        match plan {
            QueryPlan::VectorSearch {
                query,
                k,
                filters,
                condition,
                order_by,
            } => {
                // `content ~> "text"` arrives with an empty vector and the
                // SimilarTo filter left in place for us to embed now (no embedder
                // at plan time). NEAR arrives with the vector already filled in.
                let embedded;
                let qvec: &[f32] = if query.is_empty() {
                    match filters
                        .iter()
                        .find(|f| f.op == Operator::SimilarTo)
                        .map(|f| &f.value)
                    {
                        Some(Value::Text(text)) => {
                            match self.embedder.as_ref().and_then(|e| e.embed(text).ok()) {
                                Some(v) => {
                                    embedded = v;
                                    &embedded
                                }
                                // No embedder configured: a semantic query can't run.
                                None => return Ok(vec![]),
                            }
                        }
                        _ => query,
                    }
                } else {
                    query
                };
                // The SimilarTo filter is the query itself; apply any others. A
                // boolean tree (NEAR combined with OR/NOT) takes over the whole
                // post-filter when present.
                let matches = |m: &MemoryNode| match condition {
                    Some(cond) => self.condition_matches(cond, m, now),
                    None => filters
                        .iter()
                        .filter(|f| f.op != Operator::SimilarTo)
                        .all(|f| self.filter_matches(f, m, now)),
                };
                let filtered =
                    condition.is_some() || filters.iter().any(|f| f.op != Operator::SimilarTo);
                // LIMIT counts results that pass the WHERE clause, so fetch
                // deeper until enough do, nothing is left, or the limit on
                // how many memories one query may load is reached.
                let deepest = MAX_FILTERED_FETCH.max(*k);
                let mut fetch = if filtered {
                    k.saturating_mul(4).min(deepest)
                } else {
                    *k
                };
                let mut scored = loop {
                    let hits = self
                        .recall_detailed(&RecallRequest {
                            at: Some(at),
                            agent: scope.0,
                            user: scope.1,
                            ..RecallRequest::new(qvec, fetch)
                        })?
                        .hits;
                    let exhausted = hits.len() < fetch;
                    let mut scored = self.load_scored_memories(&hits);
                    scored.retain(|sm| matches(&sm.memory));
                    if scored.len() >= *k || exhausted || !filtered || fetch >= deepest {
                        break scored;
                    }
                    fetch = fetch.saturating_mul(4).min(deepest);
                };
                scored.truncate(*k);
                // Optional entity leg: boost candidates linked to an entity the
                // query names. The SimilarTo filter carries the query text.
                if self.cognitive_config.entity_boost_enabled
                    && let Some(qtext) = filters
                        .iter()
                        .find(|f| f.op == Operator::SimilarTo)
                        .and_then(|f| match &f.value {
                            Value::Text(t) => Some(t.clone()),
                            _ => None,
                        })
                {
                    self.apply_entity_boost(&mut scored, &qtext);
                }
                if let Some(ob) = order_by {
                    self.apply_order_by(&mut scored, ob, now);
                }
                Ok(scored)
            }
            QueryPlan::TagScan {
                tags,
                filters,
                limit,
                condition,
                order_by,
            } => {
                let k = limit.unwrap_or(self.cognitive_config.mql_default_limit);
                // ORDER BY salience DESC: walk candidates from the highest
                // decayed salience (computed from cached inputs) and stop once
                // none can enter the top k, instead of loading every
                // candidate. Same results.
                if tags.is_empty()
                    && let Some(ob) = order_by
                    && self.salience_top_k_applies(ob)
                {
                    let candidates = narrow(if condition.is_none() {
                        self.indexed_candidates(filters)
                    } else {
                        None
                    });
                    if let Some(top) = self.salience_top_k(
                        candidates.as_ref(),
                        filters,
                        condition.as_ref(),
                        k,
                        (at, now),
                        false,
                    ) {
                        return Ok(top);
                    }
                }
                let mut scored = if tags.is_empty() {
                    // No tag constraint: a bare RECALL, or a metadata-only filter
                    // like `WHERE type = semantic`. Narrow by the browse index
                    // where the filters allow, and without an ORDER BY stop
                    // loading once k memories match.
                    let stop_at = if order_by.is_none() { Some(k) } else { None };
                    let candidates = narrow(if condition.is_none() {
                        self.indexed_candidates(filters)
                    } else {
                        None
                    });
                    self.load_matching(
                        candidates.as_ref(),
                        filters,
                        condition.as_ref(),
                        stop_at,
                        (at, now),
                    )
                } else {
                    // No query to be relevant to: the freshest of the tagged
                    // memories first.
                    let tag_refs: Vec<&str> = tags.iter().map(|s| s.as_str()).collect();
                    let tagged = narrow(Some(
                        self.index
                            .bitmap
                            .query_tags_and(&tag_refs)
                            .into_iter()
                            .collect(),
                    ));
                    let by_salience = order_by
                        .as_ref()
                        .is_none_or(|ob| self.salience_top_k_applies(ob));
                    if self.cognitive_config.mql_salience_top_k
                        && by_salience
                        && let Some(top) = self.salience_top_k(
                            tagged.as_ref(),
                            filters,
                            condition.as_ref(),
                            k,
                            (at, now),
                            true,
                        )
                    {
                        return Ok(top);
                    }
                    let mut scored =
                        self.load_matching(tagged.as_ref(), &[], None, None, (at, now));
                    for sm in &mut scored {
                        sm.score = self.decayed_salience_at(&sm.memory, now);
                    }
                    scored.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| b.memory.created_at.cmp(&a.memory.created_at))
                    });
                    scored
                };
                // Apply the WHERE clause: a boolean tree when present (OR/NOT/
                // grouping), otherwise the flat AND of metadata filters.
                match condition {
                    Some(cond) => {
                        scored.retain(|sm| self.condition_matches(cond, &sm.memory, now));
                    }
                    None => {
                        scored.retain(|sm| {
                            filters
                                .iter()
                                .all(|f| self.filter_matches(f, &sm.memory, now))
                        });
                    }
                }
                // ORDER BY sorts before LIMIT so the top-k reflects the requested
                // order, not relevance.
                if let Some(ob) = order_by {
                    self.apply_order_by(&mut scored, ob, now);
                }
                scored.truncate(k);
                Ok(scored)
            }
            QueryPlan::TemporalScan {
                start,
                end,
                filters,
                limit,
                order_by,
            } => {
                let k = limit.unwrap_or(self.cognitive_config.mql_default_limit);
                // The creation range from the temporal index, intersected with
                // whatever the bitmap index admits for the other filters.
                let in_range: std::collections::HashSet<MemoryId> = self
                    .index
                    .temporal
                    .range(*start, *end)
                    .into_iter()
                    .collect();
                let candidates = narrow(Some(match self.indexed_candidates(filters) {
                    Some(ids) => ids.intersection(&in_range).copied().collect(),
                    None => in_range,
                }));
                // Every filter, the range ones included, is re-checked on load.
                if let Some(ob) = order_by
                    && self.salience_top_k_applies(ob)
                    && let Some(top) =
                        self.salience_top_k(candidates.as_ref(), filters, None, k, (at, now), false)
                {
                    return Ok(top);
                }
                let stop_at = if order_by.is_none() { Some(k) } else { None };
                let mut scored =
                    self.load_matching(candidates.as_ref(), filters, None, stop_at, (at, now));
                if let Some(ob) = order_by {
                    self.apply_order_by(&mut scored, ob, now);
                }
                scored.truncate(k);
                Ok(scored)
            }
            QueryPlan::GraphTraversal {
                start,
                depth,
                edge_types,
            } => {
                let ids: Vec<MemoryId> = if edge_types.is_empty() {
                    self.graph.get_context_subgraph(*start, *depth).0
                } else {
                    let graph = self.graph.graph();
                    mentedb_graph::bfs_filtered(&graph, *start, *depth, edge_types)
                        .into_iter()
                        .map(|(id, _)| id)
                        .collect()
                };
                let scored: Vec<ScoredMemory> = self
                    .pages_of(&ids)
                    .into_iter()
                    .filter_map(|(_, pid)| {
                        self.storage.load_memory(pid).ok().map(|node| ScoredMemory {
                            memory: node,
                            score: 1.0,
                        })
                    })
                    .collect();
                Ok(scored)
            }
            QueryPlan::PointLookup { id } => {
                let page_id = self
                    .page_map
                    .read()
                    .get(id)
                    .copied()
                    .ok_or(MenteError::MemoryNotFound(*id))?;
                let node = self.storage.load_memory(page_id)?;
                if !Self::in_scope(&node, scope) {
                    return Err(MenteError::MemoryNotFound(*id));
                }
                Ok(vec![ScoredMemory {
                    memory: node,
                    score: 1.0,
                }])
            }
            // Queries only read. An empty result here would look like success.
            QueryPlan::EdgeInsert { .. } => Err(MenteError::Query(
                "RELATE cannot run as a query and linked nothing: use relate \
                 (POST /v1/edges on the server)"
                    .into(),
            )),
            QueryPlan::Delete { .. } => Err(MenteError::Query(
                "FORGET cannot run as a query and deleted nothing: use forget \
                 (DELETE /v1/memories/{id} on the server)"
                    .into(),
            )),
            QueryPlan::Consolidate { .. } => Err(MenteError::Query(
                "CONSOLIDATE cannot run as a query and merged nothing: use \
                 consolidate_cluster (POST /v1/consolidate on the server)"
                    .into(),
            )),
        }
    }

    /// Load the memories among `candidates` (every memory when None) that
    /// satisfy the WHERE clause as of `now` and were true at `at`, in page
    /// order, stopping after `stop_at` matches when given.
    ///
    /// Page ids are copied out of the page map before any load, so writers
    /// (which take the page map for writing) never wait on this scan.
    fn load_matching(
        &self,
        candidates: Option<&std::collections::HashSet<MemoryId>>,
        filters: &[Filter],
        condition: Option<&Condition>,
        stop_at: Option<usize>,
        (at, now): (Timestamp, Timestamp),
    ) -> Vec<ScoredMemory> {
        let mut pages: Vec<PageId> = {
            let pm = self.page_map.read();
            match candidates {
                Some(ids) => ids.iter().filter_map(|id| pm.get(id).copied()).collect(),
                None => pm.values().copied().collect(),
            }
        };
        pages.sort_unstable_by_key(|p| p.0);

        let mut out = Vec::new();
        for pid in pages {
            if stop_at.is_some_and(|cap| out.len() >= cap) {
                break;
            }
            let Ok(memory) = self.storage.load_memory(pid) else {
                continue;
            };
            let keep = match condition {
                Some(cond) => self.condition_matches(cond, &memory, now),
                None => filters.iter().all(|f| self.filter_matches(f, &memory, now)),
            };
            if keep && self.true_at(&memory, at, now) {
                out.push(ScoredMemory { memory, score: 1.0 });
            }
        }
        out
    }

    /// The ids the bitmap index admits for the AND of `filters`, or None when
    /// no filter is answerable from it. Only filters `filter_matches` treats
    /// as membership tests qualify: type, tag, or agent compared with any
    /// operator but `!=`, or an `IN` list whose every element is a type (for
    /// type), text (for tag), or UUID (for agent). Any other operator on these
    /// fields either reads as equality in `filter_matches` (type, tag) or
    /// matches nothing there (agent), so narrowing by the key never drops a
    /// match. Anything else is left to the post-load check.
    fn indexed_candidates(
        &self,
        filters: &[Filter],
    ) -> Option<std::collections::HashSet<MemoryId>> {
        fn key(field: Field, v: &Value) -> Option<String> {
            match (field, v) {
                (Field::Type, Value::MemoryType(t)) => {
                    Some(mentedb_index::manager::type_index_key(*t))
                }
                (Field::Tag, Value::Text(t)) => Some(t.clone()),
                (Field::Agent, Value::Uuid(u)) => {
                    Some(mentedb_index::manager::agent_index_key(AgentId::from(*u)))
                }
                (Field::Session, Value::Text(s)) => {
                    Some(mentedb_index::manager::session_index_key(s))
                }
                (Field::Source, Value::Text(s)) => Some(mentedb_index::manager::source_index_key(
                    SourceKind::parse(s).as_str(),
                )),
                _ => None,
            }
        }
        let mut acc: Option<std::collections::HashSet<MemoryId>> = None;
        for f in filters {
            let keys: Option<Vec<String>> = match &f.value {
                // IN (and any operator over a list) matches any element.
                Value::List(items) => items.iter().map(|v| key(f.field, v)).collect(),
                v if f.op != Operator::Neq => key(f.field, v).map(|k| vec![k]),
                _ => None,
            };
            let Some(keys) = keys else {
                continue;
            };
            let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            let ids: std::collections::HashSet<MemoryId> =
                self.index.bitmap.query_tags_or(&refs).into_iter().collect();
            acc = Some(match acc {
                Some(prev) => prev.intersection(&ids).copied().collect(),
                None => ids,
            });
        }
        acc
    }

    /// Memory ids that an entity named in the query links to. Tokenizes the query,
    /// looks up each token as an `entity:<name>` node in the tag index, and
    /// collects the memories those entity nodes were derived from (their outgoing
    /// `Derived` neighbors). Cheap: a bitmap lookup per token plus one graph
    /// adjacency read per hit, no LLM. Only non-empty once enrichment has created
    /// entity nodes and linked them, so a raw store simply gets no boost.
    fn entity_boost_ids(&self, query_text: &str) -> std::collections::HashSet<MemoryId> {
        let mut ids = std::collections::HashSet::new();
        let graph = self.graph.graph();
        let mut seen_tokens = std::collections::HashSet::new();
        for token in query_text
            .split(|c: char| !c.is_alphanumeric())
            .map(|w| w.to_lowercase())
            .filter(|w| w.len() >= 2)
        {
            if !seen_tokens.insert(token.clone()) {
                continue;
            }
            for entity_id in self.index.bitmap.query_tag(&format!("entity:{token}")) {
                for (mid, edge) in graph.outgoing(entity_id) {
                    if edge.edge_type == EdgeType::Derived {
                        ids.insert(mid);
                    }
                }
            }
        }
        ids
    }

    /// Add `entity_boost_weight` to any candidate a query-named entity links to,
    /// then re-sort. A no-op when nothing in the query resolves to an entity.
    fn apply_entity_boost(&self, scored: &mut [ScoredMemory], query_text: &str) {
        let ids = self.entity_boost_ids(query_text);
        if ids.is_empty() {
            return;
        }
        let w = self.cognitive_config.entity_boost_weight;
        for sm in scored.iter_mut() {
            if ids.contains(&sm.memory.id) {
                sm.score += w;
            }
        }
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Sort recall results by an `ORDER BY` clause, applied before `LIMIT`. Only
    /// the numeric and temporal fields (salience, confidence, created, accessed)
    /// carry a meaningful order; ordering by any other field is a no-op that keeps
    /// the existing (relevance) order.
    ///
    /// `salience` orders by the decayed salience as of `now` (the value
    /// dashboards show as health), not the stored base. Each memory's key is
    /// computed once, then the sort is stable on those keys.
    fn apply_order_by(&self, scored: &mut Vec<ScoredMemory>, ob: &OrderBy, now: u64) {
        let key = |n: &MemoryNode| -> f64 {
            match ob.field {
                Field::Salience => self.decayed_salience_at(n, now) as f64,
                Field::Confidence => n.confidence as f64,
                Field::Created => n.created_at as f64,
                Field::Accessed => n.access_count as f64,
                _ => 0.0,
            }
        };
        let mut keyed: Vec<(f64, ScoredMemory)> = std::mem::take(scored)
            .into_iter()
            .map(|sm| (key(&sm.memory), sm))
            .collect();
        keyed.sort_by(|a, b| {
            let ord = a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal);
            if ob.descending { ord.reverse() } else { ord }
        });
        scored.extend(keyed.into_iter().map(|(_, sm)| sm));
    }

    /// Whether a memory satisfies a boolean WHERE tree (OR/NOT/grouping). Leaves
    /// defer to `filter_matches`, so a leaf that `filter_matches` treats as
    /// permissive stays permissive; `And`/`Or`/`Not` compose those results.
    fn condition_matches(&self, c: &Condition, node: &MemoryNode, now: u64) -> bool {
        match c {
            Condition::Leaf(f) => self.filter_matches(f, node, now),
            Condition::And(children) => children
                .iter()
                .all(|ch| self.condition_matches(ch, node, now)),
            Condition::Or(children) => children
                .iter()
                .any(|ch| self.condition_matches(ch, node, now)),
            Condition::Not(inner) => !self.condition_matches(inner, node, now),
        }
    }

    /// Whether a memory satisfies a single MQL filter. Applies the metadata
    /// filters the planner attaches to a plan (type, tag, content, owner agent,
    /// space, salience, confidence, time), so `WHERE type = semantic`,
    /// `WHERE agent = <uuid>`, `WHERE salience > 0.5` and similar clauses
    /// actually narrow results instead of being ignored.
    ///
    /// `agent` and `space` compare the memory's `agent_id` and `space_id` with
    /// `=`, `!=`, or `IN`; `salience` and `confidence` compare a score with
    /// `=`, `!=`, `<`, `<=`, `>`, `>=`, or `IN`, at `f32` precision. The
    /// salience compared is the memory's decayed salience as of `now`, the
    /// same value `compute_decayed_salience` reports (a decay exempt memory
    /// keeps its stored value); the stored base salience is internal and is
    /// never compared. Confidence does not decay and is compared as stored. The
    /// planner rejects any other operator or value type, and a plan built
    /// around it that still carries one matches nothing.
    fn filter_matches(&self, f: &Filter, node: &MemoryNode, now: u64) -> bool {
        // IN: the field matches any element of the list (reusing per-field
        // equality, so `type IN [...]`, `tag IN [...]`, `content IN [...]` all work).
        if let Value::List(items) = &f.value {
            return items.iter().any(|v| {
                self.filter_matches(
                    &Filter {
                        field: f.field,
                        op: Operator::Eq,
                        value: v.clone(),
                    },
                    node,
                    now,
                )
            });
        }
        match (&f.field, &f.value) {
            (Field::Type, Value::MemoryType(t)) => {
                if f.op == Operator::Neq {
                    node.memory_type != *t
                } else {
                    node.memory_type == *t
                }
            }
            (Field::Tag, Value::Text(tag)) => {
                let has = node.tags.iter().any(|x| x == tag);
                if f.op == Operator::Neq { !has } else { has }
            }
            (Field::Content, Value::Text(s)) => {
                let hit = node.content.to_lowercase().contains(&s.to_lowercase());
                if f.op == Operator::Neq { !hit } else { hit }
            }
            (Field::Created, v) => Self::num_cmp(node.created_at as f64, f.op, Self::value_f64(v)),
            (Field::Accessed, v) => {
                Self::num_cmp(node.accessed_at as f64, f.op, Self::value_f64(v))
            }
            (Field::Agent, Value::Uuid(u)) => {
                Self::id_cmp(node.agent_id == AgentId::from(*u), f.op)
            }
            (Field::Space, Value::Uuid(u)) => Self::id_cmp(
                node.space_id == mentedb_core::types::SpaceId::from(*u),
                f.op,
            ),
            (Field::Agent | Field::Space, _) => false,
            (Field::Session, Value::Text(s)) => {
                Self::id_cmp(node.session_id() == Some(s.as_str()), f.op)
            }
            (Field::Source, Value::Text(s)) => Self::id_cmp(
                node.provenance
                    .as_ref()
                    .is_some_and(|p| p.source == SourceKind::parse(s)),
                f.op,
            ),
            (Field::Session | Field::Source, _) => false,
            (Field::Salience, v) => Self::score_cmp(self.decayed_salience_at(node, now), f.op, v),
            (Field::Confidence, v) => Self::score_cmp(node.confidence, f.op, v),
            // AS OF <t>: what was known and true at t.
            (Field::ValidAt, v) => {
                Self::value_f64(v).is_some_and(|t| recall::node_active_at(node, t as u64, now))
            }
            // The planner refuses these. One that arrives anyway matches
            // nothing: a filter that is not understood must not open the store.
            (Field::Type | Field::Tag | Field::Content, _) => false,
        }
    }

    /// An id comparison: `=` (and an `IN` element) keeps a match, `!=` keeps
    /// a mismatch, and no other operator applies to an id.
    fn id_cmp(same: bool, op: Operator) -> bool {
        match op {
            Operator::Eq | Operator::In => same,
            Operator::Neq => !same,
            _ => false,
        }
    }

    /// A comparison on an `f32` score (salience, confidence). The literal is
    /// rounded to `f32` first, so `salience = 0.3` matches a stored `0.3f32`.
    /// A non-numeric literal or a non-comparison operator matches nothing.
    fn score_cmp(score: f32, op: Operator, v: &Value) -> bool {
        if matches!(op, Operator::SimilarTo | Operator::Contains) {
            return false;
        }
        match Self::value_f64(v) {
            Some(b) => Self::num_cmp(score as f64, op, Some(b as f32 as f64)),
            None => false,
        }
    }

    fn value_f64(v: &Value) -> Option<f64> {
        match v {
            Value::Number(n) => Some(*n),
            Value::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    fn num_cmp(a: f64, op: Operator, b: Option<f64>) -> bool {
        let Some(b) = b else { return true };
        match op {
            Operator::Gt => a > b,
            Operator::Gte => a >= b,
            Operator::Lt => a < b,
            Operator::Lte => a <= b,
            Operator::Eq => (a - b).abs() < f64::EPSILON,
            Operator::Neq => (a - b).abs() >= f64::EPSILON,
            Operator::SimilarTo => true,
            // Set/substring operators do not apply to a numeric comparison; the
            // `IN` list case is handled before num_cmp is ever reached.
            Operator::In | Operator::Contains => false,
        }
    }

    /// Load recalled memories and pair them with their ranking scores, in order.
    fn load_scored_memories(&self, hits: &[RecallHit]) -> Vec<ScoredMemory> {
        hits.iter()
            .filter_map(|h| {
                Some(ScoredMemory {
                    memory: self.get_memory(h.id).ok()?,
                    score: h.score,
                })
            })
            .collect()
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Pain Registry
    // -----------------------------------------------------------------------

    /// Record a pain signal — a recurring failure or frustration pattern.
    ///
    /// Pain signals are tracked by keywords and surfaced as warnings when
    /// similar contexts arise in future queries.
    pub fn record_pain(&self, signal: PainSignal) {
        if self.cognitive_config.pain_tracking {
            self.pain.write().record_pain(signal);
        }
    }

    /// Get pain warnings relevant to the given context keywords.
    ///
    /// Returns formatted warning text if any pain signals match the keywords.
    /// Use this before answering to warn about past failures.
    pub fn get_pain_warnings(&self, context_keywords: &[String]) -> Vec<PainSignal> {
        if !self.cognitive_config.pain_tracking {
            return vec![];
        }
        let registry = self.pain.read();
        registry
            .get_pain_for_context(context_keywords)
            .into_iter()
            .cloned()
            .collect()
    }

    /// Format pain warnings as a human-readable string.
    pub fn format_pain_warnings(&self, signals: &[&PainSignal]) -> String {
        self.pain.read().format_pain_warnings(signals)
    }

    /// Decay all pain signals to reduce intensity over time.
    pub fn decay_pain(&self) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        self.pain.write().decay_all(now);
    }

    /// Get all recorded pain signals.
    pub fn all_pain_signals(&self) -> Vec<PainSignal> {
        self.pain.read().all_signals().to_vec()
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Trajectory Tracking
    // -----------------------------------------------------------------------

    /// Record a conversation turn in the trajectory tracker.
    ///
    /// Tracks the evolution of topics, decisions, and open questions across
    /// a conversation. Used for resume context and topic prediction.
    pub fn record_trajectory_turn(&self, turn: TrajectoryNode) {
        self.trajectory.write().record_turn(turn);
    }

    /// Canonicalize recent trajectory topics via the LLM, populating the learned
    /// topic cache so future turns collapse phrasings to one canonical label.
    /// That label then flows into topic prediction, resume context, and the
    /// speculative pre-assembly cache, which is why raw message text stops
    /// showing up as a "topic".
    ///
    /// Runs OFF the per-turn hot path: call it from an async post-turn step or
    /// the maintenance sweep. No lock is held across the LLM calls. The engine
    /// stays LLM-optional: pass any judge, or do not call this and topics simply
    /// stay at their normalized-raw form. Returns the number of new canonical
    /// labels learned this pass.
    pub async fn canonicalize_trajectory_topics<J: mentedb_cognitive::llm::LlmJudge>(
        &self,
        judge: J,
        limit: usize,
    ) -> usize {
        // 1. Collect recent uncached topics + the known label set (read lock).
        let (pending, mut known) = {
            let traj = self.trajectory.read();
            (traj.pending_canonicalization(limit), traj.known_topics())
        };
        if pending.is_empty() {
            return 0;
        }
        // 2. Ask the LLM for a canonical label per topic (no lock held).
        let svc = mentedb_cognitive::llm::CognitiveLlmService::new(judge);
        let mut learned = Vec::new();
        for raw in pending {
            if let Ok(label) = svc.canonicalize_topic(&raw, &known).await {
                known.push(label.topic.clone());
                learned.push((raw, label.topic));
            }
        }
        // 3. Store the learned mappings (write lock).
        let n = learned.len();
        if n > 0 {
            let mut traj = self.trajectory.write();
            for (raw, canonical) in learned {
                traj.learn_canonical(&raw, &canonical);
            }
        }
        n
    }

    /// Get a resume context string summarizing the conversation so far.
    ///
    /// Returns None if no trajectory has been recorded.
    pub fn get_resume_context(&self) -> Option<String> {
        self.trajectory.read().get_resume_context()
    }

    /// Record a turn of one owner and predict their next topics. The turns of
    /// nobody in particular are those of [`Self::record_trajectory_turn`].
    pub(crate) fn follow_turn(
        &self,
        agent: AgentId,
        user: UserId,
        turn: TrajectoryNode,
    ) -> Vec<String> {
        if agent.is_nil() && user.is_nil() {
            self.record_trajectory_turn(turn);
            return self.predict_next_topics();
        }
        let mut owned = self.owned_trajectories.write();
        if owned.len() >= MAX_OWNED_TRAJECTORIES && !owned.contains_key(&(agent, user)) {
            // The one silent longest makes room.
            let last = |t: &TrajectoryTracker| t.get_trajectory().last().map_or(0, |n| n.timestamp);
            if let Some(oldest) = owned.iter().min_by_key(|(_, t)| last(t)).map(|(k, _)| *k) {
                owned.remove(&oldest);
            }
        }
        let tracker = owned
            .entry((agent, user))
            .or_insert_with(|| TrajectoryTracker::new(MAX_OWNED_TURNS));
        tracker.record_turn(turn);
        tracker.predict_next_topics()
    }

    /// Predict the next likely topics based on conversation trajectory.
    ///
    /// Returns up to 3 predicted topic strings based on transition patterns.
    pub fn predict_next_topics(&self) -> Vec<String> {
        self.trajectory.read().predict_next_topics()
    }

    /// Get the full trajectory of recorded turns.
    pub fn get_trajectory(&self) -> Vec<TrajectoryNode> {
        self.trajectory.read().get_trajectory().to_vec()
    }

    /// Reinforce a transition that led to a speculative cache hit.
    pub fn reinforce_transition(&self, hit_topic: &str) {
        self.trajectory.write().reinforce_transition(hit_topic);
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Cognition Stream
    // -----------------------------------------------------------------------

    /// Feed a token to the cognition stream for real-time monitoring.
    ///
    /// Tokens are buffered and compared with known facts when
    /// `check_stream_alerts()` is called.
    pub fn feed_stream_token(&self, token: &str) {
        self.stream.feed_token(token);
    }

    /// Ask `judge`, in one call, which of the known facts the buffered text
    /// contradicts and which it restates. See [`CognitionStream::check_alerts`].
    pub async fn check_stream_alerts<J: mentedb_cognitive::llm::LlmJudge>(
        &self,
        known_facts: &[(MemoryId, String)],
        judge: J,
    ) -> Result<Vec<StreamAlert>, mentedb_cognitive::llm::LlmJudgeError> {
        self.stream.check_alerts(known_facts, judge).await
    }

    /// Drain the token buffer, returning accumulated text.
    pub fn drain_stream_buffer(&self) -> String {
        self.stream.drain_buffer()
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Phantom Tracking
    // -----------------------------------------------------------------------

    /// Registered names that `content` mentions and `known_entities` lacks,
    /// flagged as knowledge gaps to fill.
    pub fn detect_phantoms(
        &self,
        content: &str,
        known_entities: &[String],
        turn_id: u64,
    ) -> Vec<PhantomMemory> {
        if !self.cognitive_config.phantom_tracking {
            return vec![];
        }
        self.phantom
            .write()
            .detect_gaps(content, known_entities, turn_id)
    }

    /// Resolve a phantom memory (mark it as no longer a gap).
    pub fn resolve_phantom(&self, phantom_id: MemoryId) {
        self.phantom.write().resolve(phantom_id.into());
    }

    /// Get all active (unresolved) phantom memories, sorted by priority.
    pub fn get_active_phantoms(&self) -> Vec<PhantomMemory> {
        self.phantom
            .read()
            .get_active_phantoms()
            .into_iter()
            .cloned()
            .collect()
    }

    /// Format phantom warnings as a human-readable string.
    pub fn format_phantom_warnings(&self) -> String {
        self.phantom.read().format_phantom_warnings()
    }

    /// Register an entity so the phantom tracker knows it exists.
    pub fn register_entity(&self, entity: &str) {
        self.phantom.write().register_entity(entity);
    }

    /// Register multiple entities at once.
    pub fn register_entities(&self, entities: &[&str]) {
        self.phantom.write().register_entities(entities);
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Speculative Cache
    // -----------------------------------------------------------------------

    /// Try to hit the speculative cache for a query.
    ///
    /// If a previous prediction matches the current query (by keyword overlap
    /// or embedding similarity), returns the pre-assembled context.
    pub fn try_speculative_hit(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
    ) -> Option<CacheEntry> {
        if !self.cognitive_config.speculative_cache {
            return None;
        }
        self.speculative.write().try_hit(query, query_embedding)
    }

    /// Pre-assemble speculative cache entries for predicted topics.
    ///
    /// The builder function should return `(context_text, memory_ids, optional_embedding)`
    /// for each topic prediction.
    pub fn pre_assemble_speculative<F>(&self, predictions: Vec<String>, builder: F)
    where
        F: Fn(&str) -> Option<(String, Vec<MemoryId>, Option<Vec<f32>>)>,
    {
        if !self.cognitive_config.speculative_cache {
            return;
        }
        // The builder embeds, recalls and loads memories, which can take
        // seconds or hang on the network. Build with no lock held so recall's
        // cache check and flush never wait on it; lock only to insert.
        let pending: Vec<String> = {
            let cache = self.speculative.read();
            predictions
                .into_iter()
                .filter(|t| !cache.contains_topic(t))
                .collect()
        };
        let built: Vec<_> = pending
            .into_iter()
            .filter_map(|topic| builder(&topic).map(|b| (topic, b)))
            .collect();
        if built.is_empty() {
            return;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let mut cache = self.speculative.write();
        for (topic, b) in built {
            cache.insert_built(topic, b, now);
        }
    }

    /// Evict stale entries from the speculative cache.
    pub fn evict_stale_speculative(&self, max_age_us: u64) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        self.speculative.write().evict_stale(max_age_us, now);
    }

    /// Get speculative cache statistics.
    pub fn speculative_cache_stats(&self) -> CacheStats {
        self.speculative.read().stats()
    }

    /// Get the current speculative cache entries (predicted topic, pre-assembled
    /// context, source memory ids, hit count, and age), for introspection and
    /// dashboards. This is the live pre-assembly cache, not aggregate stats.
    pub fn speculative_cache_entries(&self) -> Vec<CacheEntry> {
        self.speculative.read().entries().to_vec()
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Interference Detection
    // -----------------------------------------------------------------------

    /// Detect interference between a set of memories.
    ///
    /// Returns pairs of memories that are similar enough to cause confusion,
    /// along with disambiguation hints. Use this during context assembly to
    /// add disambiguation notes or separate confusable memories.
    pub fn detect_interference(&self, memories: &[MemoryNode]) -> Vec<InterferencePair> {
        if !self.cognitive_config.interference_detection {
            return vec![];
        }
        self.interference.detect_interference(memories)
    }

    /// Generate a disambiguation hint for two confusable memories.
    pub fn generate_disambiguation(&self, a: &MemoryNode, b: &MemoryNode) -> String {
        self.interference.generate_disambiguation(a, b)
    }

    /// Arrange memory IDs to maximize separation between interfering pairs.
    pub fn arrange_with_separation(
        memories: Vec<MemoryId>,
        pairs: &[InterferencePair],
    ) -> Vec<MemoryId> {
        InterferenceDetector::arrange_with_separation(memories, pairs)
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Entity Resolution
    // -----------------------------------------------------------------------

    /// Resolve an entity name to its canonical form.
    ///
    /// Uses cached aliases and rule-based matching (no LLM).
    pub fn resolve_entity(&self, name: &str) -> mentedb_cognitive::ResolvedEntity {
        self.entity_resolver.read().resolve(name)
    }

    /// Add an alias mapping for entity resolution.
    pub fn add_entity_alias(&self, alias: &str, canonical: &str, confidence: f32) {
        self.entity_resolver
            .write()
            .add_alias(alias, canonical, confidence);
    }

    /// Get the canonical name for an entity, if known.
    pub fn get_canonical_entity(&self, name: &str) -> Option<String> {
        self.entity_resolver.read().get_canonical(name).cloned()
    }

    /// List all known entities in the resolver.
    pub fn known_entities(&self) -> Vec<String> {
        self.entity_resolver.read().known_entities()
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Memory Compression
    // -----------------------------------------------------------------------

    /// Shorten a memory to the sentences that carry what it says, judged by
    /// how close each is to the memory's embedding. Without an embedder every
    /// sentence stays.
    pub fn compress_memory(&self, memory: &MemoryNode) -> CompressedMemory {
        let sentences = MemoryCompressor::sentences(&memory.content);
        let vectors = self
            .embedder
            .as_deref()
            .and_then(|e| embed_exactly(e, &sentences).ok())
            .unwrap_or_default();
        self.compressor.compress(memory, &vectors)
    }

    /// Compress a batch of memories.
    pub fn compress_memories(&self, memories: &[MemoryNode]) -> Vec<CompressedMemory> {
        memories.iter().map(|m| self.compress_memory(m)).collect()
    }

    /// Estimate token count for a text string.
    pub fn estimate_tokens(text: &str) -> usize {
        MemoryCompressor::estimate_tokens(text)
    }

    // -----------------------------------------------------------------------
    // Cognitive Engine: Archival Evaluation
    // -----------------------------------------------------------------------

    /// Evaluate whether a memory should be kept, archived, or deleted.
    ///
    /// Uses age, salience, and access patterns to make lifecycle decisions.
    pub fn evaluate_archival(&self, memory: &MemoryNode) -> ArchivalDecision {
        if !self.cognitive_config.archival_evaluation || self.is_decay_exempt(memory) {
            return ArchivalDecision::Keep;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        // Judge on the salience decayed to `now`, not the stored base. Stored
        // salience only changes on reinforcement, so a never-reinforced memory
        // keeps its base value and archival must derive the current strength.
        let effective = self.decayed_salience_at(memory, now);
        self.archival.evaluate_effective(
            effective,
            memory.memory_type,
            memory.created_at,
            memory.access_count,
            now,
        )
    }

    /// Evaluate archival decisions for a batch of memories.
    pub fn evaluate_archival_batch(
        &self,
        memories: &[MemoryNode],
    ) -> Vec<(MemoryId, ArchivalDecision)> {
        if !self.cognitive_config.archival_evaluation {
            return memories
                .iter()
                .map(|m| (m.id, ArchivalDecision::Keep))
                .collect();
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        memories
            .iter()
            .map(|m| {
                if self.is_decay_exempt(m) {
                    return (m.id, ArchivalDecision::Keep);
                }
                let effective = self.decayed_salience_at(m, now);
                (
                    m.id,
                    self.archival.evaluate_effective(
                        effective,
                        m.memory_type,
                        m.created_at,
                        m.access_count,
                        now,
                    ),
                )
            })
            .collect()
    }

    /// Run archival evaluation on all memories in the database.
    ///
    /// Returns decisions for each memory. Does NOT apply them — call
    /// `invalidate_memory` or `forget` to act on the decisions.
    pub fn evaluate_archival_global(&self) -> MenteResult<Vec<(MemoryId, ArchivalDecision)>> {
        // Copy the page ids out first: this loads every memory, minutes on a
        // large database on network storage, and holding the page map that
        // long blocked every store and, queued behind them, every recall.
        let memories: Vec<MemoryNode> = self
            .all_pages()
            .into_iter()
            .filter_map(|pid| self.storage.load_memory(pid).ok())
            .collect();
        // Delegate so decisions use each memory's salience decayed to now, not
        // its stored base (see evaluate_archival_batch).
        Ok(self.evaluate_archival_batch(&memories))
    }

    // -----------------------------------------------------------------------
    // Sleeptime Enrichment Pipeline
    // -----------------------------------------------------------------------

    /// Check whether enrichment is pending (triggered by turn count or manual).
    pub fn needs_enrichment(&self) -> bool {
        if !self.cognitive_config.enrichment_config.enabled {
            return false;
        }
        *self.enrichment_pending.read()
    }

    /// Get the turn ID when enrichment last completed.
    pub fn last_enrichment_turn(&self) -> u64 {
        *self.last_enrichment_turn.read()
    }

    /// Manually trigger enrichment on the next check.
    pub fn request_enrichment(&self) {
        *self.enrichment_pending.write() = true;
    }

    /// Distinct (user_id, agent_id) owner pairs that own at least one memory.
    ///
    /// Enrichment partitions by BOTH owner axes: it runs once per distinct pair
    /// so derived knowledge (extracted facts, entities, communities, profile)
    /// stays scoped to exactly the user AND agent that owned the source
    /// memories, never mixing across either axis.
    fn distinct_owner_pairs(&self) -> Vec<(UserId, AgentId)> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut pairs: Vec<(UserId, AgentId)> = Vec::new();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                let pair = (mem.user_id, mem.agent_id);
                if !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
        }
        pairs
    }

    /// Get episodic memories that haven't been enriched yet.
    ///
    /// Returns all Episodic memories created after the last enrichment turn,
    /// owned by exactly this (`user`, `agent`) pair (exact match on BOTH owner
    /// axes, so one owner's episodics are never enriched into another's
    /// knowledge), sorted by creation time. These are the candidates for LLM
    /// extraction.
    pub fn enrichment_candidates(&self, user: UserId, agent: AgentId) -> Vec<MemoryNode> {
        let last_turn = *self.last_enrichment_turn.read();
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut candidates: Vec<MemoryNode> = page_ids
            .iter()
            .filter_map(|pid| self.storage.load_memory(*pid).ok())
            .filter(|m| {
                m.agent_id == agent
                    && m.user_id == user
                    && self
                        .cognitive_config
                        .enrichment_config
                        .candidate_types
                        .contains(&m.memory_type)
                    && !m.tags.contains(&"source:enrichment".to_string())
                    && m.created_at > last_turn
            })
            .collect();
        candidates.sort_by_key(|m| m.created_at);
        candidates
    }

    /// All unenriched episodic candidates across every owner, sorted by creation
    /// time. This is an owner-agnostic introspection view (the enrichment
    /// pipeline itself scopes per owner via [`Self::enrichment_candidates`]); it
    /// exists so SDK callers can list pending work without an agent argument.
    pub fn all_enrichment_candidates(&self) -> Vec<MemoryNode> {
        let mut candidates: Vec<MemoryNode> = self
            .distinct_owner_pairs()
            .into_iter()
            .flat_map(|(user, agent)| self.enrichment_candidates(user, agent))
            .collect();
        candidates.sort_by_key(|m| m.created_at);
        candidates
    }

    /// Store enrichment results: extracted memories with provenance tracking.
    ///
    /// Each stored memory gets:
    /// - `source:enrichment` tag for identification
    /// - Confidence capped at `max_enrichment_confidence`
    /// - `Derived` edges back to source episodic memories
    ///
    /// Returns (memories_stored, edges_created).
    pub fn store_enrichment_memories(
        &self,
        memories: Vec<MemoryNode>,
        source_ids: &[MemoryId],
    ) -> MenteResult<(usize, usize)> {
        let max_conf = self
            .cognitive_config
            .enrichment_config
            .max_enrichment_confidence;
        let mut stored = 0usize;
        let mut edges = 0usize;

        let inherited = self.inherited_attributes(source_ids);
        // A fact is as recent as the conversation it came from, not as the
        // run that extracted it, so extracting an old conversation late never
        // replaces a newer value.
        let said_at = source_ids
            .iter()
            .filter_map(|id| self.get_memory(*id).ok())
            .map(|m| m.effective_time())
            .max();
        for mut mem in memories {
            mem.event_time = mem.event_time.or(said_at);
            // Tag as enrichment-generated
            if !mem.tags.contains(&"source:enrichment".to_string()) {
                mem.tags.push("source:enrichment".to_string());
            }
            let kind = if mem.tags.iter().any(|t| t.starts_with("entity:")) {
                hosting::DerivedKind::Entity
            } else {
                hosting::DerivedKind::Fact
            };
            hosting::mark_derived(&mut mem, kind, &inherited);
            self.stamp_derived(&mut mem, source_ids);
            // Cap confidence
            if mem.confidence > max_conf {
                mem.confidence = max_conf;
            }

            let mem_id = mem.id;
            self.store(mem)?;
            stored += 1;

            // Create Derived edges back to source episodics
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            for src_id in source_ids {
                let edge = MemoryEdge {
                    source: mem_id,
                    target: *src_id,
                    edge_type: EdgeType::Derived,
                    weight: 0.8,
                    created_at: now,
                    valid_from: None,
                    valid_until: None,
                    label: Some("enrichment".to_string()),
                };
                if self.relate(edge).is_ok() {
                    edges += 1;
                }
            }
        }

        debug!(stored, edges, "enrichment memories stored");
        Ok((stored, edges))
    }

    /// Mark enrichment as complete for the given turn.
    pub fn mark_enrichment_complete(&self, turn_id: u64) {
        *self.last_enrichment_turn.write() = turn_id;
        // Persisted so a reopen (or an evicted and reopened database) does
        // not re-enrich everything since zero.
        if let Err(e) = hosting::write_enrichment_watermark(&self.path, turn_id) {
            warn!(error = %e, "persisting the enrichment watermark failed");
        }
        *self.enrichment_pending.write() = false;
        debug!(turn_id, "enrichment cycle complete");
    }

    /// Get the enrichment configuration.
    pub fn enrichment_config(&self) -> &EnrichmentConfig {
        &self.cognitive_config.enrichment_config
    }

    /// Get all unique entity names from stored entity memories owned by `agent`.
    ///
    /// Returns deduplicated, normalized entity names extracted from
    /// `entity:{name}` tags across this agent's stored memories only, so one
    /// user's entities never bleed into another's resolution.
    pub fn all_entity_names(&self, user: UserId, agent: AgentId) -> Vec<String> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut names = std::collections::HashSet::new();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                if mem.agent_id != agent || mem.user_id != user {
                    continue;
                }
                for tag in &mem.tags {
                    if let Some(name) = tag.strip_prefix("entity:") {
                        names.insert(name.to_lowercase().trim().to_string());
                    }
                }
            }
        }
        let mut sorted: Vec<String> = names.into_iter().collect();
        sorted.sort();
        sorted
    }

    /// Get entity names that the EntityResolver hasn't resolved yet.
    ///
    /// These are the entities that need LLM resolution. The EntityResolver
    /// cache handles known entities for free.
    pub fn unresolved_entity_names(&self, user: UserId, agent: AgentId) -> Vec<String> {
        let all_names = self.all_entity_names(user, agent);
        self.entity_resolver.read().unresolved_names(&all_names)
    }

    /// Get entity names with their memory content for LLM context.
    ///
    /// Returns (name, content) pairs for entities that need resolution.
    /// The content helps the LLM disambiguate (e.g., "Python" near
    /// "web framework" vs "Python" near "Monty Python").
    pub fn entity_names_with_context(
        &self,
        user: UserId,
        agent: AgentId,
    ) -> Vec<(String, Option<String>)> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut entity_contexts: HashMap<String, String> = HashMap::new();

        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                if mem.agent_id != agent || mem.user_id != user {
                    continue;
                }
                for tag in &mem.tags {
                    if let Some(name) = tag.strip_prefix("entity:") {
                        let normalized = name.to_lowercase().trim().to_string();
                        // One entity tag per memory (enrichment creates separate memories per entity)
                        entity_contexts
                            .entry(normalized)
                            .and_modify(|existing| {
                                // Append content from multiple mentions, cap at ~500 chars
                                if existing.len() < 300 {
                                    existing.push_str(" | ");
                                    let remaining = 500usize.saturating_sub(existing.len());
                                    existing.push_str(
                                        mentedb_core::text::truncate_on_char_boundary(
                                            &mem.content,
                                            remaining,
                                        ),
                                    );
                                }
                            })
                            .or_insert_with(|| {
                                mentedb_core::text::truncate_on_char_boundary(&mem.content, 300)
                                    .to_string()
                            });
                        break;
                    }
                }
            }
        }

        entity_contexts
            .into_iter()
            .map(|(name, ctx)| (name, Some(ctx)))
            .collect()
    }

    /// Apply LLM entity resolution results: create graph edges and update cache.
    ///
    /// Takes merge groups from the LLM (via `CognitiveLlmService.resolve_entities()`)
    /// and confirmed-different pairs. Creates `entity_link:` edges between entity
    /// memories that belong to the same group, learns aliases in the EntityResolver,
    /// and negative-caches confirmed-different pairs.
    pub fn apply_entity_link_resolutions(
        &self,
        merge_groups: &[EntityLinkResolution],
        separations: &[EntitySeparation],
        user: UserId,
        agent: AgentId,
    ) -> MenteResult<EntityLinkResult> {
        let mut result = EntityLinkResult::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        // Build a map: normalized entity name → list of memory IDs (this
        // (user, agent) pair's entities only, so links never span either owner
        // axis).
        let entity_memory_map = self.build_entity_memory_map(user, agent);

        let mut resolver = self.entity_resolver.write();

        for group in merge_groups {
            // Learn the group in the resolver cache
            let mut aliases: Vec<String> = group.aliases.clone();
            aliases.retain(|a| a.to_lowercase() != group.canonical.to_lowercase());
            resolver.learn_group(&EntityMergeGroup {
                canonical: group.canonical.clone(),
                aliases,
                confidence: group.confidence,
            });

            // Collect all memory IDs for this merge group
            let mut group_memory_ids: Vec<MemoryId> = Vec::new();

            // Add memories for the canonical name
            let canonical_norm = group.canonical.to_lowercase();
            if let Some(ids) = entity_memory_map.get(&canonical_norm) {
                group_memory_ids.extend(ids);
            }

            // Add memories for each alias
            for alias in &group.aliases {
                let alias_norm = alias.to_lowercase();
                if let Some(ids) = entity_memory_map.get(&alias_norm) {
                    group_memory_ids.extend(ids);
                }
            }

            group_memory_ids.sort();
            group_memory_ids.dedup();

            // Create edges between all pairs in the group
            let label = format!("entity_link:{}", canonical_norm);
            for i in 0..group_memory_ids.len() {
                for j in (i + 1)..group_memory_ids.len() {
                    let a_id = group_memory_ids[i];
                    let b_id = group_memory_ids[j];

                    // Check for existing edge
                    let graph = self.graph.read_graph();
                    let already_linked = graph.outgoing(a_id).iter().any(|(tid, e)| {
                        *tid == b_id
                            && e.edge_type == EdgeType::Related
                            && e.label
                                .as_ref()
                                .is_some_and(|l| l.starts_with("entity_link:"))
                    });
                    drop(graph);

                    if already_linked {
                        continue;
                    }

                    let edge = MemoryEdge {
                        source: a_id,
                        target: b_id,
                        edge_type: EdgeType::Related,
                        weight: group.confidence,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: Some(label.clone()),
                    };
                    if self.relate(edge).is_ok() {
                        result.edges_created += 1;
                    }
                    result.linked += 1;
                }
            }

            debug!(
                canonical = group.canonical,
                aliases = ?group.aliases,
                memories = group_memory_ids.len(),
                "entity resolution: merged group"
            );
        }

        // Process negative cache entries
        for sep in separations {
            resolver.mark_different(&sep.name_a, &sep.name_b);
            debug!(
                a = sep.name_a,
                b = sep.name_b,
                "entity resolution: confirmed different"
            );
        }

        // Persist resolver state
        let cognitive_dir = self.path.join("cognitive");
        if cognitive_dir.exists() || std::fs::create_dir_all(&cognitive_dir).is_ok() {
            let _ = resolver.save(&cognitive_dir.join("entities.json"));
        }

        debug!(
            linked = result.linked,
            edges = result.edges_created,
            groups = merge_groups.len(),
            separations = separations.len(),
            "entity link resolutions applied"
        );
        Ok(result)
    }

    /// Link entities using only the sync EntityResolver (cache + rules, no LLM).
    ///
    /// This is the fast path — links entities that are already known to be
    /// the same from previous LLM resolutions. Runs once per owner so entity
    /// links never span users; each owner's entities are linked in isolation
    /// (nil owned / global entities are linked among themselves).
    pub fn link_entities(&self) -> MenteResult<EntityLinkResult> {
        let mut total = EntityLinkResult::default();
        for (user, agent) in self.distinct_owner_pairs() {
            let r = self.link_entities_for(user, agent)?;
            total.linked += r.linked;
            total.edges_created += r.edges_created;
        }
        Ok(total)
    }

    /// Sync entity linking scoped to a single (user, agent) owner pair. See
    /// [`Self::link_entities`].
    pub(crate) fn link_entities_for(
        &self,
        user: UserId,
        agent: AgentId,
    ) -> MenteResult<EntityLinkResult> {
        let entity_memory_map = self.build_entity_memory_map(user, agent);
        let resolver = self.entity_resolver.read();

        // Group entity names by their resolved canonical name
        let mut canonical_groups: HashMap<String, Vec<String>> = HashMap::new();
        for entity_name in entity_memory_map.keys() {
            let resolved = resolver.resolve(entity_name);
            if resolved.source != mentedb_cognitive::ResolutionSource::Identity {
                canonical_groups
                    .entry(resolved.canonical.clone())
                    .or_default()
                    .push(entity_name.clone());
            }
        }

        drop(resolver);

        let mut result = EntityLinkResult::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        for (canonical, names) in &canonical_groups {
            // Collect all memory IDs across all aliases in this group
            let mut group_memory_ids: Vec<MemoryId> = Vec::new();
            for name in names {
                if let Some(ids) = entity_memory_map.get(name) {
                    group_memory_ids.extend(ids);
                }
            }
            // Also include the canonical name itself
            if let Some(ids) = entity_memory_map.get(canonical) {
                group_memory_ids.extend(ids);
            }
            group_memory_ids.sort();
            group_memory_ids.dedup();

            if group_memory_ids.len() < 2 {
                continue;
            }

            let label = format!("entity_link:{}", canonical);
            for i in 0..group_memory_ids.len() {
                for j in (i + 1)..group_memory_ids.len() {
                    let a_id = group_memory_ids[i];
                    let b_id = group_memory_ids[j];

                    let graph = self.graph.read_graph();
                    let already_linked = graph.outgoing(a_id).iter().any(|(tid, e)| {
                        *tid == b_id
                            && e.edge_type == EdgeType::Related
                            && e.label
                                .as_ref()
                                .is_some_and(|l| l.starts_with("entity_link:"))
                    });
                    drop(graph);

                    if already_linked {
                        continue;
                    }

                    let edge = MemoryEdge {
                        source: a_id,
                        target: b_id,
                        edge_type: EdgeType::Related,
                        weight: 1.0,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: Some(label.clone()),
                    };
                    if self.relate(edge).is_ok() {
                        result.edges_created += 1;
                    }
                    result.linked += 1;
                }
            }
        }

        debug!(
            linked = result.linked,
            edges = result.edges_created,
            groups = canonical_groups.len(),
            "sync entity linking complete"
        );
        Ok(result)
    }

    /// Build a map of normalized entity name → list of MemoryIds, restricted to
    /// entity memories owned by exactly this (`user`, `agent`) pair so links and
    /// community membership never cross either owner axis.
    fn build_entity_memory_map(
        &self,
        user: UserId,
        agent: AgentId,
    ) -> HashMap<String, Vec<MemoryId>> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut map: HashMap<String, Vec<MemoryId>> = HashMap::new();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                if mem.agent_id != agent || mem.user_id != user {
                    continue;
                }
                for tag in &mem.tags {
                    if let Some(name) = tag.strip_prefix("entity:") {
                        let normalized = name.to_lowercase().trim().to_string();
                        // One entity tag per memory (enrichment creates separate memories per entity)
                        map.entry(normalized).or_default().push(mem.id);
                        break;
                    }
                }
            }
        }
        map
    }

    /// Get all entity memory nodes (memories tagged with `entity:{name}`).
    pub fn entity_memories(&self) -> Vec<MemoryNode> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        page_ids
            .iter()
            .filter_map(|pid| self.storage.load_memory(*pid).ok())
            .filter(|m| m.tags.iter().any(|t| t.starts_with("entity:")))
            .collect()
    }

    /// Get entity categories with their member entities for community detection.
    ///
    /// Returns a map of category → list of (entity_name, context_snippet).
    /// Categories come from `entity_type:` tags on entity memories.
    pub fn entity_communities(
        &self,
        user: UserId,
        agent: AgentId,
    ) -> HashMap<String, Vec<(String, String)>> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut categories: HashMap<String, Vec<(String, String)>> = HashMap::new();

        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                // Only cluster this (user, agent) pair's entities so communities
                // never mix across either owner axis.
                if mem.agent_id != agent || mem.user_id != user {
                    continue;
                }
                // Skip non-entity memories and existing community summaries
                if mem.tags.iter().any(|t| t == "community_summary") {
                    continue;
                }

                let entity_name = mem
                    .tags
                    .iter()
                    .find_map(|t| t.strip_prefix("entity:"))
                    .map(|n| n.to_string());

                if let Some(name) = entity_name {
                    let entity_type = mem
                        .tags
                        .iter()
                        .find_map(|t| t.strip_prefix("entity_type:"))
                        .unwrap_or("general")
                        .to_lowercase();

                    let context: String = mem.content.chars().take(200).collect();
                    categories
                        .entry(entity_type)
                        .or_default()
                        .push((name, context));
                }
            }
        }

        // Only return categories with 2+ entities (meaningful clusters)
        categories.retain(|_, members| members.len() >= 2);
        categories
    }

    /// Store a community summary memory with edges to member entities.
    ///
    /// Creates a `community_summary` tagged memory and `Derived` edges
    /// from the summary to each member entity in the category.
    pub fn store_community_summary(
        &self,
        category: &str,
        summary: &str,
        member_names: &[String],
        user: UserId,
        agent: AgentId,
    ) -> MenteResult<MemoryId> {
        if category.is_empty() {
            return Err(MenteError::Storage(
                "community category cannot be empty".into(),
            ));
        }

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        // Member entity memories: the summary's sources, for provenance and
        // for the Derived edges written below.
        let entity_map = self.build_entity_memory_map(user, agent);
        let member_sources: Vec<MemoryId> = member_names
            .iter()
            .filter_map(|n| entity_map.get(&n.to_lowercase()))
            .flatten()
            .copied()
            .collect();
        let inherited = self.inherited_attributes(&member_sources);

        // Check if a community summary already exists for this category AND both
        // owner axes, so one owner's summary never overwrites another's.
        let community_tag = format!("community:{}", category);
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut existing_id = None;
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid)
                && mem.agent_id == agent
                && mem.user_id == user
                && mem.tags.iter().any(|t| t == &community_tag)
            {
                // Update existing summary content
                let mut updated = mem.clone();
                hosting::mark_derived(&mut updated, hosting::DerivedKind::Community, &inherited);
                existing_id = Some(updated.id);
                self.rewrite_text(*pid, updated, summary.to_string())?;
                break;
            }
        }

        let node_id = if let Some(id) = existing_id {
            id
        } else {
            // Create new community summary
            let embedding = self
                .embedder
                .as_ref()
                .and_then(|e| e.embed(summary).ok())
                .unwrap_or_default();

            let mut node =
                MemoryNode::new(agent, MemoryType::Semantic, summary.to_string(), embedding)
                    .with_user_id(user);
            node.tags = vec![
                "community_summary".to_string(),
                community_tag,
                "source:enrichment".to_string(),
            ];
            node.confidence = 0.7;
            hosting::mark_derived(&mut node, hosting::DerivedKind::Community, &inherited);
            self.stamp_derived(&mut node, &member_sources);
            let id = node.id;
            self.store(node)?;
            id
        };

        // (Re)create Derived edges from summary to member entity memories.
        // On update this refreshes edges to reflect current membership.
        for name in member_names {
            let normalized = name.to_lowercase();
            if let Some(member_ids) = entity_map.get(&normalized) {
                for member_id in member_ids {
                    self.relate(MemoryEdge {
                        source: node_id,
                        target: *member_id,
                        edge_type: EdgeType::Derived,
                        weight: 0.8,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: Some(format!("community_member:{}", category)),
                    })?;
                }
            }
        }

        Ok(node_id)
    }

    /// Get existing community summaries owned by exactly this (`user`, `agent`)
    /// pair, so each owner only sees its own community summaries.
    pub fn community_summaries(&self, user: UserId, agent: AgentId) -> Vec<MemoryNode> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        page_ids
            .iter()
            .filter_map(|pid| self.storage.load_memory(*pid).ok())
            .filter(|m| {
                m.agent_id == agent
                    && m.user_id == user
                    && m.tags.iter().any(|t| t == "community_summary")
            })
            .collect()
    }

    /// Collect all semantic/procedural facts for user profile generation.
    ///
    /// Returns high-confidence memories suitable for profile building.
    pub fn profile_facts(&self, user: UserId, agent: AgentId) -> Vec<String> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut facts = Vec::new();

        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid) {
                // Only this (user, agent) pair's facts, so a profile is built
                // from one owner's knowledge and never mixes in another owner's
                // memories on either axis.
                if mem.agent_id != agent || mem.user_id != user {
                    continue;
                }
                // Only semantic and procedural memories with decent confidence
                if mem.confidence < 0.5 {
                    continue;
                }
                // A profile says who the user is, so only what is theirs and so
                // today belongs in it, never a suggestion or a plan.
                if !mem.is_settled() || mem.intention.is_some() {
                    continue;
                }
                match mem.memory_type {
                    MemoryType::Semantic | MemoryType::Procedural => {
                        // Skip community summaries and entity nodes
                        if mem
                            .tags
                            .iter()
                            .any(|t| t == "community_summary" || t.starts_with("entity:"))
                        {
                            continue;
                        }
                        facts.push(mem.content.chars().take(300).collect());
                    }
                    _ => {}
                }
            }
        }

        // Cap at 100 most relevant facts to fit in LLM context
        facts.truncate(100);
        facts
    }

    /// Store or update the user profile as an always-scoped memory owned by
    /// exactly this (`user`, `agent`) pair.
    ///
    /// There is exactly one user profile memory (tagged `user_profile`) per
    /// owner pair. If one already exists for this pair, it's replaced entirely;
    /// one owner's profile never overwrites another's.
    pub fn store_user_profile(
        &self,
        profile: &str,
        user: UserId,
        agent: AgentId,
    ) -> MenteResult<MemoryId> {
        // Find existing profile for this owner pair
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid)
                && mem.agent_id == agent
                && mem.user_id == user
                && mem.tags.iter().any(|t| t == "user_profile")
            {
                // Update in place, bumping created_at so it reflects when the
                // profile was last rebuilt. `profile_updated_at` reads created_at;
                // without this the "updated" time stayed frozen at first creation
                // (a regenerated profile still showed "updated N days ago").
                let mut updated = mem.clone();
                hosting::mark_derived(&mut updated, hosting::DerivedKind::Profile, &HashMap::new());
                updated.created_at = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                let id = updated.id;
                self.rewrite_text(*pid, updated, profile.to_string())?;
                return Ok(id);
            }
        }

        // Create new profile
        let embedding = self
            .embedder
            .as_ref()
            .and_then(|e| e.embed(profile).ok())
            .unwrap_or_default();

        let mut node = MemoryNode::new(agent, MemoryType::Semantic, profile.to_string(), embedding)
            .with_user_id(user);
        node.tags = vec![
            "user_profile".to_string(),
            "scope:always".to_string(),
            "source:enrichment".to_string(),
        ];
        node.confidence = 0.8;
        hosting::mark_derived(&mut node, hosting::DerivedKind::Profile, &HashMap::new());
        // Written across all of the owner's memories with no link to each,
        // so it names no origins and no session.
        self.stamp_derived(&mut node, &[]);
        let node_id = node.id;
        self.store(node)?;

        Ok(node_id)
    }

    /// Get the account-level user profile: the one owned by neither a user nor
    /// an agent (both owner axes nil).
    ///
    /// Deterministic. Since enrichment now builds one profile per (user, agent)
    /// owner pair, an account may hold many; this returns only the shared,
    /// unowned one, never an arbitrary owner's. A multi-user app that keeps only
    /// per-owner profiles gets `None` here; use [`user_profile_for`] to read a
    /// specific owner's, and [`profile_owners`] to list which owners have one.
    pub fn user_profile(&self) -> Option<MemoryNode> {
        self.user_profile_for(UserId::nil(), AgentId::nil())
    }

    /// Get the user profile owned by exactly this (`user`, `agent`) pair, if one
    /// exists. One owner's profile is never returned for another, so a dashboard
    /// or a per-turn context primer can show the right profile for a scope.
    pub fn user_profile_for(&self, user: UserId, agent: AgentId) -> Option<MemoryNode> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid)
                && mem.user_id == user
                && mem.agent_id == agent
                && mem.tags.iter().any(|t| t == "user_profile")
            {
                return Some(mem);
            }
        }
        None
    }

    /// List the owner pairs that have a user profile, most recently built first.
    /// Lets a dashboard enumerate the profiles it can show without scanning
    /// memory bodies itself.
    pub fn profile_owners(&self) -> Vec<(UserId, AgentId)> {
        let page_ids: Vec<PageId> = self.page_map.read().values().copied().collect();
        let mut owners: Vec<(UserId, AgentId, u64)> = Vec::new();
        for pid in &page_ids {
            if let Ok(mem) = self.storage.load_memory(*pid)
                && mem.tags.iter().any(|t| t == "user_profile")
            {
                owners.push((mem.user_id, mem.agent_id, mem.created_at));
            }
        }
        owners.sort_by_key(|(_, _, ts)| std::cmp::Reverse(*ts));
        owners.into_iter().map(|(u, a, _)| (u, a)).collect()
    }
}

#[cfg(test)]
mod mql_execution_tests {
    use super::*;

    /// Regression: a bare `RECALL` and a `WHERE type = ...` filter must return
    /// the matching memories. Before the executor fix these produced an empty
    /// TagScan (empty tags, filters ignored) and returned nothing.
    #[test]
    fn recall_bare_and_by_type_return_matches() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        db.store(MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "the sky is blue".into(),
            vec![0.1_f32; 8],
        ))
        .unwrap();
        db.store(MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "water is wet".into(),
            vec![0.2_f32; 8],
        ))
        .unwrap();
        db.store(MemoryNode::new(
            AgentId::nil(),
            MemoryType::Procedural,
            "how to tie a knot".into(),
            vec![0.3_f32; 8],
        ))
        .unwrap();

        // Bare RECALL returns all memories (previously empty).
        let all = db.recall("RECALL memories LIMIT 50").unwrap();
        let all_n: usize = all.blocks.iter().map(|b| b.memories.len()).sum();
        assert_eq!(all_n, 3, "bare RECALL should return all three memories");

        // A type filter narrows to just that type (previously empty).
        let sem = db
            .recall("RECALL memories WHERE type = semantic LIMIT 50")
            .unwrap();
        let sem_mems: Vec<&ScoredMemory> = sem.blocks.iter().flat_map(|b| &b.memories).collect();
        assert_eq!(
            sem_mems.len(),
            2,
            "type = semantic should return two memories"
        );
        assert!(
            sem_mems
                .iter()
                .all(|sm| sm.memory.memory_type == MemoryType::Semantic),
            "only semantic memories should come back"
        );
    }

    /// Build a small fixture: three types, two of them tagged "keep", so boolean
    /// WHERE clauses have something to include and exclude.
    fn boolean_fixture() -> (tempfile::TempDir, MenteDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let mut sem_keep = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "semantic kept".into(),
            vec![0.1_f32; 8],
        );
        sem_keep.tags = vec!["keep".into()];
        let sem_plain = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "semantic plain".into(),
            vec![0.2_f32; 8],
        );
        let mut proc_keep = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Procedural,
            "procedural kept".into(),
            vec![0.3_f32; 8],
        );
        proc_keep.tags = vec!["keep".into()];
        let anti = MemoryNode::new(
            AgentId::nil(),
            MemoryType::AntiPattern,
            "antipattern plain".into(),
            vec![0.4_f32; 8],
        );
        for n in [sem_keep, sem_plain, proc_keep, anti] {
            db.store(n).unwrap();
        }
        (dir, db)
    }

    fn contents(db: &MenteDb, mql: &str) -> Vec<String> {
        let mut v: Vec<String> = db
            .query(mql)
            .unwrap()
            .into_iter()
            .map(|s| s.memory.content)
            .collect();
        v.sort();
        v
    }

    /// OR must union the branches: `type = semantic OR type = procedural` returns
    /// exactly the semantic and procedural rows, never the antipattern.
    #[test]
    fn or_unions_branches() {
        let (_d, db) = boolean_fixture();
        let got = contents(
            &db,
            "RECALL WHERE type = semantic OR type = procedural LIMIT 50",
        );
        assert_eq!(
            got,
            vec![
                "procedural kept".to_string(),
                "semantic kept".to_string(),
                "semantic plain".to_string()
            ],
            "OR should return semantic and procedural, excluding antipattern"
        );
    }

    /// NOT must exclude: `NOT type = semantic` returns everything that is not
    /// semantic.
    #[test]
    fn not_excludes() {
        let (_d, db) = boolean_fixture();
        let got = contents(&db, "RECALL WHERE NOT type = semantic LIMIT 50");
        assert_eq!(
            got,
            vec![
                "antipattern plain".to_string(),
                "procedural kept".to_string()
            ],
            "NOT type = semantic should drop both semantic rows"
        );
    }

    /// AND with NOT: `type = semantic AND NOT tag = keep` isolates the untagged
    /// semantic row, proving NOT composes under AND.
    #[test]
    fn and_not_composes() {
        let (_d, db) = boolean_fixture();
        let got = contents(
            &db,
            r#"RECALL WHERE type = semantic AND NOT tag = "keep" LIMIT 50"#,
        );
        assert_eq!(
            got,
            vec!["semantic plain".to_string()],
            "only the untagged semantic row should remain"
        );
    }

    /// Grouping changes meaning: `(type = semantic OR type = procedural) AND tag =
    /// keep` must return only the kept rows of those two types, not the plain
    /// semantic one. This is the precedence case a flat AND list cannot express.
    #[test]
    fn grouping_binds_before_and() {
        let (_d, db) = boolean_fixture();
        let got = contents(
            &db,
            r#"RECALL WHERE (type = semantic OR type = procedural) AND tag = "keep" LIMIT 50"#,
        );
        assert_eq!(
            got,
            vec!["procedural kept".to_string(), "semantic kept".to_string()],
            "grouping must apply the tag filter to both OR branches"
        );
    }

    /// Regression: a pure AND clause still returns the intersection (and stays on
    /// the flat-filter fast path, which this exercises end to end).
    #[test]
    fn pure_and_still_intersects() {
        let (_d, db) = boolean_fixture();
        let got = contents(
            &db,
            r#"RECALL WHERE type = semantic AND tag = "keep" LIMIT 50"#,
        );
        assert_eq!(got, vec!["semantic kept".to_string()]);
    }
}

#[cfg(test)]
mod order_by_tests {
    use super::*;

    fn contents(db: &MenteDb, mql: &str) -> Vec<String> {
        db.query(mql)
            .unwrap()
            .into_iter()
            .map(|s| s.memory.content)
            .collect()
    }

    /// ORDER BY sorts by the field and applies before LIMIT, both directions.
    #[test]
    fn order_by_salience_sorts_before_limit() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        for (content, sal) in [("low", 0.2_f32), ("high", 0.9), ("mid", 0.5)] {
            let mut n = MemoryNode::new(
                AgentId::nil(),
                MemoryType::Semantic,
                content.into(),
                vec![0.1_f32; 8],
            );
            n.salience = sal;
            db.store(n).unwrap();
        }

        // DESC: highest salience first, LIMIT keeps the top 2.
        assert_eq!(
            contents(
                &db,
                "RECALL WHERE type = semantic ORDER BY salience DESC LIMIT 2"
            ),
            vec!["high".to_string(), "mid".to_string()]
        );
        // ASC: lowest first.
        assert_eq!(
            contents(
                &db,
                "RECALL WHERE type = semantic ORDER BY salience ASC LIMIT 2"
            ),
            vec!["low".to_string(), "mid".to_string()]
        );
        // No direction defaults to ASC.
        assert_eq!(
            contents(
                &db,
                "RECALL WHERE type = semantic ORDER BY salience LIMIT 1"
            ),
            vec!["low".to_string()]
        );
    }
}

#[cfg(test)]
mod update_content_tests {
    use super::*;
    use mentedb_embedding::HashEmbeddingProvider;

    #[test]
    fn a_changed_text_gets_its_own_vector_and_passages() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open_with_embedder(dir.path(), Box::new(HashEmbeddingProvider::new(64)))
            .unwrap();
        let old: String = (0..300).map(|i| format!("cellar{i} ")).collect();
        let node = MemoryNode::new(AgentId::nil(), MemoryType::Semantic, old, Vec::new());
        let id = node.id;
        db.store(node).unwrap();
        let new: String = (0..300).map(|i| format!("garden{i} ")).collect();
        db.apply_inferred_action(InferredAction::UpdateContent {
            memory: id,
            new_content: new.clone(),
            reason: "test".into(),
        })
        .unwrap();
        let kept = db.get_memory(id).unwrap();
        let vector = db.embed_text(&new).unwrap().unwrap();
        assert_eq!(kept.embedding, vector);
        assert!(kept.passages.is_some_and(|p| p.are_of(&new)));
        assert!(db.recall_similar(&vector, 1).unwrap()[0].1 > 0.99);
    }
}

#[cfg(test)]
mod metrics_snapshot_tests {
    use super::*;

    /// The metrics snapshot counts writes and reads, sizes the store and index,
    /// and reflects buffer-pool activity.
    #[test]
    fn metrics_track_writes_reads_and_cache() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        for i in 0..3 {
            db.store(MemoryNode::new(
                AgentId::nil(),
                MemoryType::Semantic,
                format!("fact {i}"),
                vec![0.1_f32 + i as f32 * 0.1; 8],
            ))
            .unwrap();
        }
        // Read paths: recall (assembles a window) and query (raw).
        let _ = db.recall("RECALL memories LIMIT 10").unwrap();
        let _ = db.query("RECALL LIMIT 10").unwrap();
        // Exercise the hybrid vector-search path so search latency is recorded
        // (this path is not counted in recalls, only timed).
        let _ = db.recall_similar(&[0.15_f32; 8], 3).unwrap();

        let m = db.metrics();
        assert_eq!(m.stores, 3, "three writes counted");
        assert_eq!(m.recalls, 2, "recall + query counted as reads");
        assert!(
            m.avg_store_latency_us > 0,
            "store latency EMA populated after writes"
        );
        assert!(
            m.avg_search_latency_us > 0,
            "search latency EMA populated after a hybrid search"
        );
        assert_eq!(m.memory_count, 3);
        assert_eq!(m.vector_index_size, 3, "three vectors indexed");
        assert_eq!(m.graph_nodes, 3, "three graph nodes");
        assert!(m.storage_bytes > 0, "pages written to disk");
        assert!(
            m.buffer_pool_hits + m.buffer_pool_misses > 0,
            "reads exercised the buffer pool"
        );
        assert_eq!(m.standing_rules, 0, "no pins yet");
    }
}

#[cfg(test)]
mod entity_boost_tests {
    use super::*;

    /// With a query-named entity linked (via a `Derived` edge) to a lower-ranked
    /// memory, the boost lifts that memory above an unrelated higher-scored one.
    /// This exercises the whole leg: `entity:<name>` tag lookup, graph adjacency,
    /// score bump, and re-sort, on a synthetic corpus with no LLM.
    #[test]
    fn boost_lifts_entity_linked_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();

        let kafka_mem = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Episodic,
            "we chose kafka for the pipeline".into(),
            vec![0.1_f32; 8],
        );
        let kafka_id = kafka_mem.id;
        let other_mem = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Episodic,
            "the sky is blue".into(),
            vec![0.2_f32; 8],
        );
        let other_id = other_mem.id;
        let mut entity = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "Kafka, a message broker".into(),
            vec![0.3_f32; 8],
        );
        entity.tags.push("entity:kafka".into());
        let entity_id = entity.id;

        db.store(kafka_mem.clone()).unwrap();
        db.store(other_mem.clone()).unwrap();
        db.store(entity).unwrap();
        // Entity node -> Derived -> the episodic it was extracted from, exactly as
        // enrichment records it.
        db.relate(MemoryEdge {
            source: entity_id,
            target: kafka_id,
            edge_type: EdgeType::Derived,
            weight: 1.0,
            created_at: 0,
            valid_from: None,
            valid_until: None,
            label: Some("enrichment".into()),
        })
        .unwrap();

        // Baseline ranking puts the unrelated memory ahead.
        let mut scored = vec![
            ScoredMemory {
                memory: other_mem,
                score: 0.50,
            },
            ScoredMemory {
                memory: kafka_mem,
                score: 0.40,
            },
        ];
        db.apply_entity_boost(&mut scored, "did we pick kafka");

        assert_eq!(
            scored[0].memory.id, kafka_id,
            "the kafka-linked memory should rank first after the entity boost"
        );
        let boosted = scored.iter().find(|s| s.memory.id == kafka_id).unwrap();
        assert!(
            (boosted.score - 0.55).abs() < 1e-6,
            "the linked memory should gain exactly the boost weight"
        );
        assert!(
            scored.iter().any(|s| s.memory.id == other_id),
            "the unrelated memory is kept, just reordered"
        );
    }

    /// A query that names no known entity leaves ranking untouched.
    #[test]
    fn no_entity_in_query_is_a_noop() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let a = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Episodic,
            "alpha".into(),
            vec![0.1_f32; 8],
        );
        let b = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Episodic,
            "beta".into(),
            vec![0.2_f32; 8],
        );
        let (aid, bid) = (a.id, b.id);
        let mut scored = vec![
            ScoredMemory {
                memory: a,
                score: 0.50,
            },
            ScoredMemory {
                memory: b,
                score: 0.40,
            },
        ];
        db.apply_entity_boost(&mut scored, "nothing here resolves to an entity");
        assert_eq!(scored[0].memory.id, aid);
        assert_eq!(scored[1].memory.id, bid);
    }
}

#[cfg(test)]
mod standing_rule_policy_tests {
    use super::*;

    fn always_rule(content: &str, emb: Vec<f32>, manual: bool) -> MemoryNode {
        let mut n = MemoryNode::new(AgentId::nil(), MemoryType::Semantic, content.into(), emb);
        n.tags.push("scope:always".into());
        if manual {
            n.tags.push("source:manual".into());
        }
        n
    }

    fn always_count(db: &MenteDb) -> usize {
        db.memory_ids()
            .iter()
            .filter_map(|id| db.get_memory(*id).ok())
            .filter(|n| n.tags.iter().any(|t| t == "scope:always"))
            .count()
    }

    /// Regression: un-pinning a rule (removing scope:always and re-storing) must
    /// drop the standing-rule count. The tag index used to only add tags, so the
    /// count stayed stale (the admin dashboard showed 261 when the account had 0).
    #[test]
    fn standing_rule_count_drops_after_unpin() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let rule = always_rule("always use tabs", vec![0.2_f32; 8], false);
        let id = rule.id;
        db.store(rule).unwrap();
        assert_eq!(db.metrics().standing_rules, 1);

        // Un-pin exactly as the prune does: strip the tag, re-store the same id.
        let mut m = db.get_memory(id).unwrap();
        m.tags.retain(|t| t != "scope:always");
        db.store(m).unwrap();

        assert_eq!(
            db.metrics().standing_rules,
            0,
            "un-pinned rule must not be counted"
        );
        assert_eq!(
            always_count(&db),
            0,
            "the node itself no longer carries the tag"
        );
    }

    /// Re-pinning a rule that already exists (same embedding, reworded) does not
    /// grow the always-list.
    #[test]
    fn dedup_skips_near_identical_standing_rule() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        db.store(always_rule("always use tabs", vec![0.5_f32; 8], true))
            .unwrap();
        db.store(always_rule("tabs, always", vec![0.5_f32; 8], true))
            .unwrap();
        assert_eq!(
            always_count(&db),
            1,
            "a near-identical standing rule must not be inserted twice"
        );
    }

    /// A genuinely different standing rule is still pinned.
    #[test]
    fn dedup_allows_a_distinct_standing_rule() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let mut e1 = vec![0.0_f32; 8];
        e1[0] = 1.0;
        let mut e2 = vec![0.0_f32; 8];
        e2[1] = 1.0;
        db.store(always_rule("always use tabs", e1, true)).unwrap();
        db.store(always_rule("never deploy on friday", e2, true))
            .unwrap();
        assert_eq!(
            always_count(&db),
            2,
            "a distinct standing rule is still stored"
        );
    }

    /// A hand-pinned always-list beyond the cap is demoted down to always_max.
    #[test]
    fn prune_caps_the_always_list() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = CognitiveConfig {
            always_max: 3,
            always_dedup: false, // isolate the cap from dedup
            ..Default::default()
        };
        let db = MenteDb::open_with_config(dir.path(), cfg).unwrap();
        for i in 0..5 {
            let mut e = vec![0.0_f32; 8];
            e[i] = 1.0;
            db.store(always_rule(&format!("manual rule {i}"), e, true))
                .unwrap();
        }
        assert_eq!(always_count(&db), 5);
        let report = db.prune_standing_rules().unwrap();
        assert_eq!(report.capped, 2, "two rules over the cap are demoted");
        assert_eq!(
            always_count(&db),
            3,
            "the always-list is bounded at always_max"
        );
    }
}

#[cfg(test)]
mod distinct_owner_tests {
    use super::*;

    /// `distinct_owner_pairs` must enumerate every (user, agent) pair that holds
    /// a memory, since enrichment loops over its result to scope derived
    /// knowledge per owner pair. This is a unit test (not an integration test)
    /// because the method is private.
    #[test]
    fn distinct_owner_pairs_returns_all_owner_agents() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let alice = AgentId::new();
        let bob = AgentId::new();

        db.store(MemoryNode::new(
            alice,
            MemoryType::Semantic,
            "alice likes falcons".into(),
            vec![0.1_f32; 8],
        ))
        .unwrap();
        db.store(MemoryNode::new(
            bob,
            MemoryType::Semantic,
            "bob likes turtles".into(),
            vec![0.2_f32; 8],
        ))
        .unwrap();

        let pairs = db.distinct_owner_pairs();
        let agents: Vec<AgentId> = pairs.iter().map(|(_, a)| *a).collect();
        assert!(
            agents.contains(&alice),
            "distinct owners must include alice"
        );
        assert!(agents.contains(&bob), "distinct owners must include bob");
    }

    /// Owner pairs are distinguished on BOTH axes: the same agent with two
    /// different users yields two distinct pairs, so enrichment partitions per
    /// user even under a shared agent.
    #[test]
    fn distinct_owner_pairs_splits_by_user_under_same_agent() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let agent = AgentId::new();
        let ua = UserId::new();
        let ub = UserId::new();

        db.store(
            MemoryNode::new(
                agent,
                MemoryType::Semantic,
                "user a fact".into(),
                vec![0.1_f32; 8],
            )
            .with_user_id(ua),
        )
        .unwrap();
        db.store(
            MemoryNode::new(
                agent,
                MemoryType::Semantic,
                "user b fact".into(),
                vec![0.2_f32; 8],
            )
            .with_user_id(ub),
        )
        .unwrap();

        let pairs = db.distinct_owner_pairs();
        assert!(
            pairs.contains(&(ua, agent)),
            "must include (user a, agent) pair"
        );
        assert!(
            pairs.contains(&(ub, agent)),
            "must include (user b, agent) pair"
        );
        assert_ne!(
            (ua, agent),
            (ub, agent),
            "same agent, different users are distinct owner pairs"
        );
    }

    /// A user profile belongs to exactly one (user, agent) owner. Reading one
    /// owner's profile must never return another's, the account-level
    /// `user_profile()` must return only the unowned/global one (never an
    /// arbitrary owner's), and `profile_owners` must enumerate them all. This is
    /// the fix for the owner-blind `user_profile()` that returned whichever
    /// profile happened to be scanned first once several owners had one.
    #[test]
    fn profile_is_owner_scoped_and_enumerable() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let agent = AgentId::new();
        let alice = UserId::new();
        let bob = UserId::new();

        db.store_user_profile("alice's profile", alice, agent)
            .unwrap();
        db.store_user_profile("bob's profile", bob, agent).unwrap();
        db.store_user_profile("the shared profile", UserId::nil(), AgentId::nil())
            .unwrap();

        // Each owner reads exactly its own, never the other's.
        assert_eq!(
            db.user_profile_for(alice, agent).unwrap().content,
            "alice's profile"
        );
        assert_eq!(
            db.user_profile_for(bob, agent).unwrap().content,
            "bob's profile"
        );

        // The account-level accessor returns only the unowned/global profile,
        // deterministically, not alice's or bob's.
        assert_eq!(db.user_profile().unwrap().content, "the shared profile");

        // An owner with no profile gets None, never a fallback to someone else's.
        assert!(db.user_profile_for(UserId::new(), agent).is_none());

        // Every owner with a profile is enumerable.
        let owners = db.profile_owners();
        assert_eq!(owners.len(), 3);
        assert!(owners.contains(&(alice, agent)));
        assert!(owners.contains(&(bob, agent)));
        assert!(owners.contains(&(UserId::nil(), AgentId::nil())));
    }
}

#[cfg(test)]
mod reranker_integration_tests {
    use super::*;
    use crate::reranker::{RerankCandidate, Reranker};

    fn now_us() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64
    }

    /// A test reranker that promotes whichever candidate mentions "gardening",
    /// regardless of its first-pass score, so the assertion isolates the rerank
    /// stage from the vector/BM25 signals.
    struct PromoteGardening;
    impl Reranker for PromoteGardening {
        fn rerank(&self, _query: &str, candidates: &[RerankCandidate<'_>]) -> Vec<(MemoryId, f32)> {
            candidates
                .iter()
                .map(|c| {
                    let s = if c.content.contains("gardening") {
                        1.0
                    } else {
                        0.0
                    };
                    (c.id, s)
                })
                .collect()
        }
    }

    #[test]
    fn reranker_overrides_first_pass_order() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = MenteDb::open(dir.path()).unwrap();

        // A is far from the query vector and lacks the query term; B is closest to
        // the query vector AND contains "espresso", so the first pass favors B on
        // both signals.
        let a = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "gardening soil and a trowel".into(),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let b = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "espresso machine and grinder".into(),
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let a_id = a.id;
        let b_id = b.id;
        db.store(a).unwrap();
        db.store(b).unwrap();

        let query_emb = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let at = now_us();

        // First pass: no reranker installed, B wins.
        let base = db
            .recall_hybrid_at(&query_emb, Some("espresso"), 2, at, None, None, None)
            .unwrap();
        assert_eq!(
            base[0].0, b_id,
            "without a reranker the first pass favors B"
        );

        // Install the reranker; it must override the first-pass order and lift A.
        db.set_reranker(Box::new(PromoteGardening));
        assert!(db.has_reranker());
        let reranked = db
            .recall_hybrid_at(&query_emb, Some("espresso"), 2, at, None, None, None)
            .unwrap();
        assert_eq!(
            reranked[0].0, a_id,
            "the installed reranker must drive the final order"
        );

        // Clearing it restores the first-pass order.
        db.clear_reranker();
        let restored = db
            .recall_hybrid_at(&query_emb, Some("espresso"), 2, at, None, None, None)
            .unwrap();
        assert_eq!(
            restored[0].0, b_id,
            "clearing the reranker restores first pass"
        );
    }

    /// With no query text the rerank stage is skipped even when a reranker is
    /// installed, so a text-blind vector recall is unaffected.
    #[test]
    fn no_query_text_skips_rerank() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = MenteDb::open(dir.path()).unwrap();
        let a = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "gardening soil".into(),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let b = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "espresso machine".into(),
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let b_id = b.id;
        db.store(a).unwrap();
        db.store(b).unwrap();
        db.set_reranker(Box::new(PromoteGardening));

        // No query text: pure vector recall closest to B, rerank not applied.
        let out = db
            .recall_hybrid_at(
                &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                None,
                2,
                now_us(),
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(out[0].0, b_id, "no query text means no rerank");
    }

    /// With MMR enabled, recall should pull a distinct memory into the top-k
    /// ahead of a near-duplicate of the top hit; with MMR off (default), the
    /// near-duplicate keeps its by-relevance slot.
    #[test]
    fn mmr_diversifies_top_k() {
        // The query covers two subjects. a: closest to it. b: a near-duplicate
        // of a, slightly less relevant. c: the other subject, relevant too but
        // less than b.
        let a_emb = vec![1.0, 0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b_emb = vec![0.98, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let c_emb = vec![0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let query = vec![1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let fill = |db: &MenteDb| -> (MemoryId, MemoryId, MemoryId) {
            let a = MemoryNode::new(
                AgentId::nil(),
                MemoryType::Semantic,
                "alpha".into(),
                a_emb.clone(),
            );
            let b = MemoryNode::new(
                AgentId::nil(),
                MemoryType::Semantic,
                "alpha prime".into(),
                b_emb.clone(),
            );
            let c = MemoryNode::new(
                AgentId::nil(),
                MemoryType::Semantic,
                "distinct".into(),
                c_emb.clone(),
            );
            let (ai, bi, ci) = (a.id, b.id, c.id);
            db.store(a).unwrap();
            db.store(b).unwrap();
            db.store(c).unwrap();
            (ai, bi, ci)
        };

        // Default (mmr_lambda = 1.0): the two nearest fill the top 2, diverse c is out.
        let dir1 = tempfile::tempdir().unwrap();
        let db1 = MenteDb::open(dir1.path()).unwrap();
        let (_a1, _b1, c1) = fill(&db1);
        let base = db1
            .recall_hybrid_at(&query, None, 2, now_us(), None, None, None)
            .unwrap();
        let base_ids: Vec<MemoryId> = base.iter().map(|(id, _)| *id).collect();
        assert!(
            !base_ids.contains(&c1),
            "without MMR the diverse memory is out of the top 2"
        );

        // MMR on (lambda = 0.5): the diverse memory is pulled into the top 2.
        let dir2 = tempfile::tempdir().unwrap();
        let cfg = CognitiveConfig {
            mmr_lambda: 0.5,
            ..CognitiveConfig::default()
        };
        let db2 = MenteDb::open_with_config(dir2.path(), cfg).unwrap();
        let (a2, _b2, c2) = fill(&db2);
        let mmr = db2
            .recall_hybrid_at(&query, None, 2, now_us(), None, None, None)
            .unwrap();
        let mmr_ids: Vec<MemoryId> = mmr.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            mmr_ids.first().copied(),
            Some(a2),
            "most relevant is still first"
        );
        assert!(
            mmr_ids.contains(&c2),
            "MMR pulls the diverse memory into the top 2"
        );
    }

    /// The contextual-retrieval hook: a term that appears only in a memory's
    /// context (not its content) still finds it via BM25, and the stored content
    /// is unchanged.
    #[test]
    fn contextual_hook_makes_context_terms_findable() {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();

        // "kubernetes" is in the context, never in the content.
        let node = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "rolled the pods back to the previous tag".into(),
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        )
        .with_context("incident in the kubernetes cluster");
        let id = node.id;
        db.store(node).unwrap();
        // A decoy sharing neither the content nor the context terms.
        db.store(MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            "lunch plans for friday".into(),
            vec![0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        ))
        .unwrap();

        let hits = db
            .recall_hybrid_at(
                &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                Some("kubernetes"),
                5,
                now_us(),
                None,
                None,
                None,
            )
            .unwrap();
        let ids: Vec<MemoryId> = hits.iter().map(|(id, _)| *id).collect();
        assert!(
            ids.contains(&id),
            "a term only in the context must find the memory via BM25"
        );
        // The stored content is exactly what was written, no context leaked in.
        assert_eq!(
            db.get_memory(id).unwrap().content,
            "rolled the pods back to the previous tag"
        );
    }
}

#[cfg(test)]
mod scan_tests;

#[cfg(test)]
mod mql_filter_tests;

#[cfg(test)]
mod salience_topk_tests;
