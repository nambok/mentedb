use std::path::Path;
use std::sync::Mutex;

use mentedb::CognitiveConfig;
use mentedb::MenteDb;
use mentedb::process_turn::ProcessTurnInput;
use mentedb_cognitive::stream::CognitionStream as RustCognitionStream;
use mentedb_cognitive::trajectory::{
    DecisionState, TrajectoryNode, TrajectoryTracker as RustTrajectoryTracker,
};
use mentedb_context::DeltaTracker;
use mentedb_core::MemoryEdge;
use mentedb_core::edge::EdgeType;
use mentedb_core::memory::{MemoryNode, MemoryType};
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_extraction::{
    ExtractionConfig, ExtractionPipeline, HttpExtractionProvider, LlmProvider,
    map_extraction_type_to_memory_type,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_memory_type(s: &str) -> Result<MemoryType> {
    match s {
        "episodic" => Ok(MemoryType::Episodic),
        "semantic" => Ok(MemoryType::Semantic),
        "procedural" => Ok(MemoryType::Procedural),
        "anti_pattern" => Ok(MemoryType::AntiPattern),
        "reasoning" => Ok(MemoryType::Reasoning),
        "correction" => Ok(MemoryType::Correction),
        other => Err(Error::from_reason(format!("Unknown memory type: {other}"))),
    }
}

fn parse_edge_type(s: &str) -> Result<EdgeType> {
    match s {
        "caused" => Ok(EdgeType::Caused),
        "before" => Ok(EdgeType::Before),
        "related" => Ok(EdgeType::Related),
        "contradicts" => Ok(EdgeType::Contradicts),
        "supports" => Ok(EdgeType::Supports),
        "supersedes" => Ok(EdgeType::Supersedes),
        "derived" => Ok(EdgeType::Derived),
        "part_of" => Ok(EdgeType::PartOf),
        other => Err(Error::from_reason(format!("Unknown edge type: {other}"))),
    }
}

fn parse_uuid(s: &str) -> Result<Uuid> {
    Uuid::parse_str(s).map_err(|e| Error::from_reason(format!("Invalid UUID: {e}")))
}

/// The owners a call names. A write without one is shared; a read without one
/// is open on that side.
fn parse_owners(
    agent_id: Option<String>,
    user_id: Option<String>,
) -> Result<(Option<AgentId>, Option<UserId>)> {
    Ok((
        agent_id.map(|s| parse_uuid(&s).map(AgentId)).transpose()?,
        user_id.map(|s| parse_uuid(&s).map(UserId)).transpose()?,
    ))
}

fn mente_err(e: mentedb_core::MenteError) -> Error {
    Error::from_reason(format!("{e}"))
}

// ---------------------------------------------------------------------------
// RecallResult
// ---------------------------------------------------------------------------

#[napi(object)]
pub struct RecallResult {
    pub text: String,
    pub total_tokens: u32,
    pub memory_count: u32,
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

#[napi(object)]
pub struct SearchResult {
    pub id: String,
    pub score: f64,
    /// Cosine similarity to the query, the value to compare with a threshold.
    pub similarity: Option<f64>,
}

fn search_results(hits: &[mentedb::RecallHit]) -> Vec<SearchResult> {
    hits.iter()
        .map(|h| SearchResult {
            id: h.id.to_string(),
            score: f64::from(h.score),
            similarity: h.similarity.map(f64::from),
        })
        .collect()
}

/// Options of `searchHybrid`. Anything unset keeps the engine's default.
#[napi(object)]
#[derive(Default)]
pub struct HybridSearchOptions {
    /// Query text for the keyword side of the search.
    pub query: Option<String>,
    pub agent_id: Option<String>,
    pub user_id: Option<String>,
    pub tags: Option<Vec<String>>,
    /// Weigh down memories of other projects.
    pub project: Option<String>,
    /// Recall what was known then, in microseconds since the Unix epoch.
    pub as_of: Option<i64>,
    /// False turns off the weak lift for turns beside a match.
    pub context_boost: Option<bool>,
    /// How much freshness and use count, 0 to 1.
    pub salience_weight: Option<f64>,
    /// Allow an empty result when nothing stands out.
    pub may_abstain: Option<bool>,
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

/// Where a memory came from, recorded when it was first written.
#[napi(object)]
pub struct JsProvenance {
    pub session_id: Option<String>,
    /// Position of a conversation turn within its session, from 0.
    pub position: Option<f64>,
    pub source: String,
    pub source_ref: Option<String>,
    pub written_by: String,
    /// Microseconds since the Unix epoch.
    pub written_at: f64,
    pub derived_from: Vec<String>,
    /// Whose word it is: user, assistant or other.
    pub said_by: Option<String>,
    /// How it was meant: stated, planned, suggested, quoted or rejected.
    pub status: Option<String>,
}

/// One stored memory.
#[napi(object)]
pub struct JsMemory {
    pub id: String,
    pub content: String,
    pub memory_type: String,
    pub agent_id: String,
    pub user_id: String,
    pub tags: Vec<String>,
    /// Microseconds since the Unix epoch.
    pub created_at: f64,
    /// When what it says happened or became true, if given.
    pub event_time: Option<f64>,
    /// When it would matter, as its writer put it.
    pub situations: Vec<String>,
    /// Set for something to do later.
    pub intention: Option<JsIntention>,
    /// None for a memory written before provenance existed.
    pub provenance: Option<JsProvenance>,
}

/// When something is to be done and what became of it. Times are microseconds.
#[napi(object)]
pub struct JsIntention {
    /// waiting, shown, moved, done, cancelled or expired.
    pub state: String,
    pub when: Option<String>,
    pub due: Option<f64>,
    pub expires: Option<f64>,
    pub shown_count: u32,
}

fn memory_to_js(node: &MemoryNode) -> JsMemory {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    JsMemory {
        id: node.id.to_string(),
        content: node.content.clone(),
        memory_type: format!("{:?}", node.memory_type).to_lowercase(),
        agent_id: node.agent_id.to_string(),
        user_id: node.user_id.to_string(),
        tags: node.tags.clone(),
        created_at: node.created_at as f64,
        event_time: node.event_time.map(|v| v as f64),
        situations: node.situations.clone(),
        intention: node.intention.as_ref().map(|i| JsIntention {
            state: i.state_at(now).as_str().to_string(),
            when: i.when.clone(),
            due: i.due.map(|v| v as f64),
            expires: i.ends().map(|v| v as f64),
            shown_count: i.shown_count,
        }),
        provenance: node.provenance.as_ref().map(provenance_to_js),
    }
}

fn provenance_to_js(p: &mentedb::Provenance) -> JsProvenance {
    JsProvenance {
        session_id: p.session_id.clone(),
        position: p.position.map(|v| v as f64),
        source: p.source.as_str().to_string(),
        source_ref: p.source_ref.clone(),
        written_by: p.written_by.to_string(),
        written_at: p.written_at as f64,
        derived_from: p.derived_from.iter().map(|id| id.to_string()).collect(),
        said_by: p.said_by.clone().map(String::from),
        status: p.status.clone().map(String::from),
    }
}

fn provenance_filter(
    session_id: Option<String>,
    source: Option<String>,
) -> mentedb::ProvenanceFilter {
    mentedb::ProvenanceFilter {
        session_id: session_id.filter(|s| !s.is_empty()),
        source: source
            .filter(|s| !s.is_empty())
            .map(|s| mentedb::SourceKind::parse(&s)),
    }
}

// ---------------------------------------------------------------------------
// IngestResult
// ---------------------------------------------------------------------------

#[napi(object)]
pub struct IngestResult {
    pub memories_stored: u32,
    pub rejected_low_quality: u32,
    pub rejected_duplicate: u32,
    pub contradictions: u32,
    pub stored_ids: Vec<String>,
}

// ---------------------------------------------------------------------------
// ProcessTurn result types
// ---------------------------------------------------------------------------

#[napi(object)]
pub struct JsContextItem {
    pub id: String,
    pub content: String,
    pub score: f64,
}

#[napi(object)]
pub struct JsPainWarning {
    pub signal_id: String,
    pub intensity: f64,
    pub description: String,
}

#[napi(object)]
pub struct JsDetectedAction {
    pub action_type: String,
    pub detail: String,
}

#[napi(object)]
pub struct JsProactiveRecall {
    pub memory_id: String,
    pub content: String,
    pub relevance: f64,
    pub action_type: String,
}

#[napi(object)]
pub struct JsProcessTurnResult {
    pub context: Vec<JsContextItem>,
    pub stored_ids: Vec<String>,
    pub episodic_id: Option<String>,
    pub pain_warnings: Vec<JsPainWarning>,
    pub cache_hit: bool,
    pub inference_actions: u32,
    pub detected_actions: Vec<JsDetectedAction>,
    pub proactive_recalls: Vec<JsProactiveRecall>,
    pub correction_id: Option<String>,
    pub sentiment: f64,
    pub phantom_count: u32,
    pub contradiction_count: u32,
    pub predicted_topics: Vec<String>,
    pub facts_extracted: u32,
    pub edges_created: u32,
    pub enrichment_pending: bool,
    pub delta_added: Vec<String>,
    pub delta_removed: Vec<String>,
}

#[napi(object)]
pub struct JsEntityLinkResult {
    pub linked: u32,
    pub ambiguous: u32,
    pub edges_created: u32,
}

// ---------------------------------------------------------------------------
// MenteDB
// ---------------------------------------------------------------------------

#[napi]
pub struct MenteDB {
    inner: MenteDb,
    delta_tracker: Mutex<DeltaTracker>,
}

#[napi]
impl MenteDB {
    /// Open (or create) a MenteDB instance backed by the given directory.
    #[napi(constructor)]
    pub fn new(data_dir: String) -> Result<Self> {
        let db = MenteDb::open_with_config(Path::new(&data_dir), CognitiveConfig::default())
            .map_err(mente_err)?;
        Ok(Self {
            inner: db,
            delta_tracker: Mutex::new(DeltaTracker::new()),
        })
    }

    /// Store a memory and return its UUID. `session_id`, `source` (chat,
    /// file, api, mcp, import, or another name; default api) and
    /// `source_ref` are recorded as its provenance on the first write.
    /// `event_time` (microseconds) is when what it says happened or became
    /// true; of two values of a fact the later one is current. `situations`
    /// says when the memory would matter, in a few short texts. `said_by`
    /// (user, assistant, other) is whose word it is and `status` (stated,
    /// planned, suggested, quoted, rejected) how it was meant. `when` (a
    /// moment, in words) or `due` (microseconds) make it something to do
    /// later, until `expires`. Without `agent_id` every agent sees the
    /// memory, and without `user_id` every user does.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        content: String,
        memory_type: String,
        embedding: Vec<f64>,
        agent_id: Option<String>,
        tags: Option<Vec<String>>,
        session_id: Option<String>,
        source: Option<String>,
        source_ref: Option<String>,
        event_time: Option<i64>,
        situations: Option<Vec<String>>,
        said_by: Option<String>,
        status: Option<String>,
        when: Option<String>,
        due: Option<i64>,
        expires: Option<i64>,
        user_id: Option<String>,
    ) -> Result<String> {
        let mt = parse_memory_type(&memory_type)?;
        let unknown = |field: &str, v: &str| Error::from_reason(format!("unknown {field}: {v}"));
        let said_by = said_by
            .map(|v| mentedb::Speaker::parse(&v).ok_or_else(|| unknown("saidBy", &v)))
            .transpose()?;
        let status = status
            .map(|v| mentedb::Status::parse(&v).ok_or_else(|| unknown("status", &v)))
            .transpose()?;
        let emb: Vec<f32> = embedding.iter().map(|&v| v as f32).collect();

        let (agent, user) = parse_owners(agent_id, user_id)?;
        let aid = agent.unwrap_or_else(AgentId::nil);

        let mut node =
            MemoryNode::new(aid, mt, content, emb).with_user_id(user.unwrap_or_else(UserId::nil));
        if let Some(t) = tags {
            node.tags = t;
        }
        node.situations = situations.unwrap_or_default();
        let time = |t: Option<i64>| t.and_then(|v| u64::try_from(v).ok());
        node.intention = mentedb::Intention::for_moment_or_time(when, time(due), time(expires));
        node.event_time = event_time.and_then(|v| u64::try_from(v).ok());
        let kind = source
            .filter(|s| !s.is_empty())
            .map(|s| mentedb::SourceKind::parse(&s))
            .unwrap_or(mentedb::SourceKind::Api);
        node.provenance = Some(
            mentedb::Provenance::new(kind, aid)
                .with_session(session_id.unwrap_or_default())
                .with_source_ref(source_ref.unwrap_or_default())
                .with_origin(said_by, status),
        );
        let id = node.id;

        self.inner.store(node).map_err(mente_err)?;
        Ok(id.to_string())
    }

    /// Report what became of the memories shown for a prompt: the ids shown,
    /// the reply, those known to have been used, and an embedding of the
    /// reply. Memories one reply drew on bring each other along later. Returns
    /// how many were counted as shown and as used.
    #[napi]
    pub fn record_outcome(
        &self,
        shown: Vec<String>,
        reply: Option<String>,
        used: Option<Vec<String>>,
        reply_embedding: Option<Vec<f64>>,
    ) -> Result<Vec<u32>> {
        let ids = |of: Vec<String>| {
            of.iter()
                .map(|s| parse_uuid(s).map(MemoryId))
                .collect::<Result<Vec<_>>>()
        };
        let (shown, used) = (ids(shown)?, ids(used.unwrap_or_default())?);
        let embedding: Option<Vec<f32>> =
            reply_embedding.map(|v| v.iter().map(|x| *x as f32).collect());
        let (shown, used) = self
            .inner
            .record_outcome(&mentedb::InjectionOutcome {
                shown: &shown,
                used: &used,
                reply: reply.as_deref(),
                reply_embedding: embedding.as_deref(),
            })
            .map_err(mente_err)?;
        Ok(vec![shown as u32, used as u32])
    }

    /// One stored memory, with its provenance.
    #[napi]
    pub fn get_memory(&self, memory_id: String) -> Result<JsMemory> {
        let id = MemoryId(parse_uuid(&memory_id)?);
        let node = self.inner.get_memory(id).map_err(mente_err)?;
        Ok(memory_to_js(&node))
    }

    /// The things to do later, open ones by their time and then the newest
    /// first. With `closed`, those done, cancelled and expired follow.
    #[napi]
    pub fn intentions(
        &self,
        closed: Option<bool>,
        agent_id: Option<String>,
        user_id: Option<String>,
    ) -> Result<Vec<JsMemory>> {
        let (agent, user) = parse_owners(agent_id, user_id)?;
        let found = self.inner.intentions(agent, user, closed.unwrap_or(false));
        Ok(found.iter().map(memory_to_js).collect())
    }

    /// Say what became of something to do later: `state` is done, cancelled,
    /// waiting (open again) or moved, which needs the new `when` or `due`.
    #[napi]
    pub fn change_intention(
        &self,
        memory_id: String,
        state: String,
        when: Option<String>,
        due: Option<i64>,
        situations: Option<Vec<String>>,
    ) -> Result<JsMemory> {
        let id = MemoryId(parse_uuid(&memory_id)?);
        let due = due.and_then(|v| u64::try_from(v).ok());
        let change =
            mentedb::IntentionChange::from_words(&state, when, due, situations.unwrap_or_default())
                .map_err(Error::from_reason)?;
        let node = self
            .inner
            .change_intention(id, &change)
            .map_err(mente_err)?;
        Ok(memory_to_js(&node))
    }

    /// Ids of every memory written in `session_id`, from the index.
    #[napi]
    pub fn memory_ids_in_session(&self, session_id: String) -> Vec<String> {
        self.inner
            .memory_ids_in_session(&session_id)
            .into_iter()
            .map(|id| id.to_string())
            .collect()
    }

    /// Verified erase of every memory written in `session_id` and everything
    /// derived from them, in one erase. Returns the combined receipt as a
    /// JSON string (hashes and ids, never content).
    #[napi]
    pub fn erase_session(
        &self,
        session_id: String,
        include_sources: Option<bool>,
        verify: Option<bool>,
    ) -> Result<String> {
        let opts = mentedb::EraseOptions {
            include_sources: include_sources.unwrap_or(false),
            verify: verify.unwrap_or(true),
            ..Default::default()
        };
        let receipt = self
            .inner
            .erase_session(&session_id, opts)
            .map_err(mente_err)?;
        serde_json::to_string(&receipt).map_err(|e| Error::from_reason(e.to_string()))
    }

    /// Recall memories using an MQL query string, limited to what `agent_id`
    /// and `user_id` may see: their own memories and shared ones.
    #[napi]
    pub fn recall(
        &self,
        query: String,
        agent_id: Option<String>,
        user_id: Option<String>,
    ) -> Result<RecallResult> {
        let (agent, user) = parse_owners(agent_id, user_id)?;
        let window = self
            .inner
            .recall_scoped(&query, agent, user)
            .map_err(mente_err)?;
        let text = window
            .blocks
            .iter()
            .flat_map(|b| b.memories.iter())
            .map(|m| m.memory.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let memory_count: u32 = window.blocks.iter().map(|b| b.memories.len() as u32).sum();

        Ok(RecallResult {
            text,
            total_tokens: window.total_tokens as u32,
            memory_count,
        })
    }

    /// Vector similarity search returning the top-k results, optionally
    /// narrowed to memories written in `session_id` and/or from `source`, and
    /// to what `agent_id` and `user_id` may see.
    #[napi]
    pub fn search(
        &self,
        embedding: Vec<f64>,
        k: u32,
        session_id: Option<String>,
        source: Option<String>,
        agent_id: Option<String>,
        user_id: Option<String>,
    ) -> Result<Vec<SearchResult>> {
        let (agent, user) = parse_owners(agent_id, user_id)?;
        let emb: Vec<f32> = embedding.iter().map(|&v| v as f32).collect();
        let filter = provenance_filter(session_id, source);
        let out = self
            .inner
            .recall_detailed(&mentedb::RecallRequest {
                agent,
                user,
                order: mentedb::RecallOrder::Similarity,
                options: mentedb::HybridOptions {
                    provenance: (!filter.is_empty()).then_some(&filter),
                    ..Default::default()
                },
                ..mentedb::RecallRequest::new(&emb, k as usize)
            })
            .map_err(mente_err)?;
        Ok(search_results(&out.hits))
    }

    /// Vector and keyword search ranked by relevance. Each result has its
    /// `score`, which orders this list, and its cosine `similarity`.
    #[napi]
    pub fn search_hybrid(
        &self,
        embedding: Vec<f64>,
        k: u32,
        options: Option<HybridSearchOptions>,
    ) -> Result<Vec<SearchResult>> {
        let emb: Vec<f32> = embedding.iter().map(|&v| v as f32).collect();
        let o = options.unwrap_or_default();
        let (agent, user) = parse_owners(o.agent_id, o.user_id)?;
        let tags: Vec<&str> = o.tags.iter().flatten().map(String::as_str).collect();
        let out = self
            .inner
            .recall_detailed(&mentedb::RecallRequest {
                query_text: o.query.as_deref(),
                at: o.as_of.and_then(|v| u64::try_from(v).ok()),
                tags: (!tags.is_empty()).then_some(tags.as_slice()),
                agent,
                user,
                current_project: o.project.as_deref(),
                options: mentedb::HybridOptions {
                    record_access: true,
                    context_boost: (o.context_boost == Some(false))
                        .then_some(mentedb::ContextBoostConfig::OFF),
                    salience_weight: o.salience_weight.map(|w| w as f32),
                    may_abstain: o.may_abstain.unwrap_or(false),
                    ..Default::default()
                },
                ..mentedb::RecallRequest::new(&emb, k as usize)
            })
            .map_err(mente_err)?;
        Ok(search_results(&out.hits))
    }

    /// Create a typed, weighted edge between two memories.
    #[napi]
    pub fn relate(
        &self,
        source: String,
        target: String,
        edge_type: String,
        weight: f64,
        valid_from: Option<i64>,
        valid_until: Option<i64>,
    ) -> Result<()> {
        let src = MemoryId(parse_uuid(&source)?);
        let tgt = MemoryId(parse_uuid(&target)?);
        let et = parse_edge_type(&edge_type)?;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        let edge = MemoryEdge {
            source: src,
            target: tgt,
            edge_type: et,
            weight: weight as f32,
            created_at: now,
            valid_from: valid_from.map(|v| v as u64),
            valid_until: valid_until.map(|v| v as u64),
            label: None,
        };
        self.inner.relate(edge).map_err(mente_err)
    }

    /// Remove a memory by ID.
    #[napi]
    pub fn forget(&self, memory_id: String) -> Result<()> {
        let id = MemoryId(parse_uuid(&memory_id)?);
        self.inner.forget(id).map_err(mente_err)
    }

    /// Verified erase: remove the memory, everything derived from it, and
    /// every copy of their bytes in the database directory. Returns the
    /// erasure receipt as a JSON string (hashes and ids, never content).
    #[napi]
    pub fn erase(
        &self,
        memory_id: String,
        include_sources: Option<bool>,
        verify: Option<bool>,
    ) -> Result<String> {
        let id = MemoryId(parse_uuid(&memory_id)?);
        let opts = mentedb::EraseOptions {
            include_sources: include_sources.unwrap_or(false),
            verify: verify.unwrap_or(true),
            ..Default::default()
        };
        let receipt = self.inner.erase(id, opts).map_err(mente_err)?;
        serde_json::to_string(&receipt).map_err(|e| Error::from_reason(e.to_string()))
    }

    /// Extract memories from a conversation and store them.
    ///
    /// Requires `MENTEDB_LLM_PROVIDER` and `MENTEDB_LLM_API_KEY` env vars to be set,
    /// or pass `provider` ("openai", "anthropic", "ollama") explicitly.
    #[napi]
    pub fn ingest(
        &self,
        conversation: String,
        provider: Option<String>,
        agent_id: Option<String>,
        user_id: Option<String>,
    ) -> Result<IngestResult> {
        let (agent, user) = parse_owners(agent_id, user_id)?;
        let aid = agent.unwrap_or_else(AgentId::nil);
        let uid = user.unwrap_or_else(UserId::nil);
        let config = build_ts_extraction_config(provider.as_deref())?;

        let http_provider = HttpExtractionProvider::new(config.clone())
            .map_err(|e| Error::from_reason(format!("{e}")))?;
        let pipeline = ExtractionPipeline::new(http_provider, config.clone());

        let rt = tokio::runtime::Runtime::new().map_err(|e| Error::from_reason(format!("{e}")))?;
        let all_memories = rt
            .block_on(pipeline.extract_from_conversation(&conversation))
            .map_err(|e| Error::from_reason(format!("{e}")))?;

        let total = all_memories.len();
        let quality_passed = pipeline.filter_quality(&all_memories);
        let rejected_low_quality = (total - quality_passed.len()) as u32;

        let mut stored_ids = Vec::new();
        for memory in &quality_passed {
            let mt = map_extraction_type_to_memory_type(&memory.memory_type);
            let mut node =
                MemoryNode::new(aid, mt, memory.content.clone(), vec![]).with_user_id(uid);
            node.tags = memory.tags.clone();
            node.salience = memory.confidence;
            node.confidence = memory.confidence;
            let id = node.id;
            self.inner.store(node).map_err(mente_err)?;
            stored_ids.push(id.to_string());
        }

        Ok(IngestResult {
            memories_stored: stored_ids.len() as u32,
            rejected_low_quality,
            rejected_duplicate: 0,
            contradictions: 0,
            stored_ids,
        })
    }

    /// Process a conversation turn through the full cognitive pipeline.
    ///
    /// Returns context, stored memories, pain warnings, detected actions,
    /// sentiment, phantom count, predictions, and more.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn process_turn(
        &self,
        user_message: String,
        assistant_response: Option<String>,
        turn_id: u32,
        project_context: Option<String>,
        agent_id: Option<String>,
        session_id: Option<String>,
        user_id: Option<String>,
    ) -> Result<JsProcessTurnResult> {
        let aid = match agent_id {
            Some(ref s) => Some(parse_uuid(s)?),
            None => None,
        };

        // Orthogonal user owner axis; defaults to None (nil / global user) so
        // existing callers that pass only agent_id are unaffected.
        let uid = match user_id {
            Some(ref s) => Some(parse_uuid(s)?),
            None => None,
        };

        let input = ProcessTurnInput {
            user_message,
            assistant_response,
            turn_id: turn_id as u64,
            project_context,
            agent_id: aid,
            user_id: uid,
            session_id,
        };

        let mut delta = self
            .delta_tracker
            .lock()
            .map_err(|e| Error::from_reason(format!("lock poisoned: {e}")))?;

        let result = self
            .inner
            .process_turn(&input, &mut delta)
            .map_err(mente_err)?;

        Ok(JsProcessTurnResult {
            context: result
                .context
                .iter()
                .map(|sm| JsContextItem {
                    id: sm.memory.id.to_string(),
                    content: sm.memory.content.clone(),
                    score: sm.score as f64,
                })
                .collect(),
            stored_ids: result.stored_ids.iter().map(|id| id.to_string()).collect(),
            episodic_id: result.episodic_id.map(|id| id.to_string()),
            pain_warnings: result
                .pain_warnings
                .iter()
                .map(|pw| JsPainWarning {
                    signal_id: pw.signal_id.to_string(),
                    intensity: pw.intensity as f64,
                    description: pw.description.clone(),
                })
                .collect(),
            cache_hit: result.cache_hit,
            inference_actions: result.inference_actions,
            detected_actions: result
                .detected_actions
                .iter()
                .map(|a| JsDetectedAction {
                    action_type: a.action_type.clone(),
                    detail: a.detail.clone(),
                })
                .collect(),
            proactive_recalls: result
                .proactive_recalls
                .iter()
                .map(|pr| JsProactiveRecall {
                    memory_id: pr.memory_id.to_string(),
                    content: pr.content.clone(),
                    relevance: pr.relevance as f64,
                    action_type: pr.action_type.clone(),
                })
                .collect(),
            correction_id: result.correction_id.map(|id| id.to_string()),
            sentiment: result.sentiment as f64,
            phantom_count: result.phantom_count as u32,
            contradiction_count: result.contradiction_count as u32,
            predicted_topics: result.predicted_topics,
            facts_extracted: result.facts_extracted as u32,
            edges_created: result.edges_created,
            enrichment_pending: result.enrichment_pending,
            delta_added: result.delta_added.iter().map(|id| id.to_string()).collect(),
            delta_removed: result
                .delta_removed
                .iter()
                .map(|id| id.to_string())
                .collect(),
        })
    }

    /// Flush and close the database.
    #[napi]
    pub fn close(&self) -> Result<()> {
        self.inner.close().map_err(mente_err)
    }

    /// Give long memories that lack them the vectors of their passages, so a
    /// fact late in a long text is found by its meaning. Costs embedding
    /// calls. Returns how many memories were changed.
    #[napi]
    pub fn add_missing_passages(&self) -> Result<u32> {
        self.inner
            .add_missing_passages(&self.inner.memory_ids())
            .map(|n| n as u32)
            .map_err(mente_err)
    }

    /// Check if enrichment is pending.
    #[napi]
    pub fn needs_enrichment(&self) -> Result<bool> {
        Ok(self.inner.needs_enrichment())
    }

    /// Get the turn ID of the last completed enrichment.
    #[napi]
    pub fn last_enrichment_turn(&self) -> Result<u32> {
        Ok(self.inner.last_enrichment_turn() as u32)
    }

    /// Manually request enrichment on the next check.
    #[napi]
    pub fn request_enrichment(&self) -> Result<()> {
        self.inner.request_enrichment();
        Ok(())
    }

    /// Get episodic memories that need enrichment.
    #[napi]
    pub fn enrichment_candidates(&self) -> Result<Vec<JsContextItem>> {
        let candidates = self.inner.all_enrichment_candidates();
        Ok(candidates
            .iter()
            .map(|m| JsContextItem {
                id: m.id.to_string(),
                content: m.content.clone(),
                score: 1.0,
            })
            .collect())
    }

    /// Mark enrichment as complete at the given turn.
    #[napi]
    pub fn mark_enrichment_complete(&self, turn_id: u32) -> Result<()> {
        self.inner.mark_enrichment_complete(turn_id as u64);
        Ok(())
    }

    /// Link entities across sessions by name + embedding similarity.
    #[napi]
    pub fn link_entities(&self) -> Result<JsEntityLinkResult> {
        let result = self.inner.link_entities().map_err(mente_err)?;
        Ok(JsEntityLinkResult {
            linked: result.linked as u32,
            ambiguous: result.ambiguous as u32,
            edges_created: result.edges_created as u32,
        })
    }

    /// Get all entity memory nodes (memories tagged with `entity:{name}`).
    #[napi]
    pub fn entity_memories(&self) -> Result<Vec<JsContextItem>> {
        let entities = self.inner.entity_memories();
        Ok(entities
            .iter()
            .map(|m| JsContextItem {
                id: m.id.to_string(),
                content: m.content.clone(),
                score: 1.0,
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Extraction config helper
// ---------------------------------------------------------------------------

fn build_ts_extraction_config(provider_override: Option<&str>) -> Result<ExtractionConfig> {
    let provider_str = match provider_override {
        Some(p) => p.to_string(),
        None => std::env::var("MENTEDB_LLM_PROVIDER").unwrap_or_default(),
    };

    let provider = match provider_str.to_lowercase().as_str() {
        "openai" => LlmProvider::OpenAI,
        "anthropic" => LlmProvider::Anthropic,
        "ollama" => LlmProvider::Ollama,
        _ => {
            return Err(Error::from_reason(
                "LLM provider not configured. Set MENTEDB_LLM_PROVIDER env var or pass provider argument.",
            ));
        }
    };

    let api_key = std::env::var("MENTEDB_LLM_API_KEY").ok();
    let api_url = std::env::var("MENTEDB_LLM_BASE_URL")
        .unwrap_or_else(|_| provider.default_url().to_string());
    let model =
        std::env::var("MENTEDB_LLM_MODEL").unwrap_or_else(|_| provider.default_model().to_string());
    let quality_threshold = std::env::var("MENTEDB_EXTRACTION_QUALITY_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.7);
    // AWS region for the Bedrock provider (ignored by other providers).
    let region = std::env::var("MENTEDB_LLM_REGION")
        .or_else(|_| std::env::var("AWS_REGION"))
        .ok();

    Ok(ExtractionConfig {
        provider,
        api_key,
        api_url,
        model,
        region,
        max_extractions_per_conversation: 50,
        quality_threshold,
        deduplication_threshold: 0.85,
        enable_contradiction_check: true,
        enable_deduplication: true,
        extraction_passes: 1,
        ..ExtractionConfig::default()
    }
    .with_output_env())
}

// ---------------------------------------------------------------------------
// CognitionStream
// ---------------------------------------------------------------------------

#[napi]
pub struct JsCognitionStream {
    inner: RustCognitionStream,
}

#[napi]
impl JsCognitionStream {
    #[napi(constructor)]
    pub fn new(buffer_size: Option<u32>) -> Self {
        let size = buffer_size.unwrap_or(1000) as usize;
        Self {
            inner: RustCognitionStream::new(size),
        }
    }

    /// Push a token into the stream buffer.
    #[napi]
    pub fn feed_token(&self, token: String) {
        self.inner.feed_token(&token);
    }

    /// Drain the accumulated buffer and return its content.
    #[napi]
    pub fn drain_buffer(&self) -> String {
        self.inner.drain_buffer()
    }
}

// ---------------------------------------------------------------------------
// TrajectoryTracker
// ---------------------------------------------------------------------------

#[napi]
pub struct JsTrajectoryTracker {
    inner: RustTrajectoryTracker,
    next_turn_id: u64,
}

#[napi]
impl JsTrajectoryTracker {
    #[napi(constructor)]
    pub fn new(max_turns: Option<u32>) -> Self {
        let mt = max_turns.unwrap_or(100) as usize;
        Self {
            inner: RustTrajectoryTracker::new(mt),
            next_turn_id: 0,
        }
    }

    /// Record a conversation turn.
    #[napi]
    pub fn record_turn(
        &mut self,
        topic: String,
        decision_state: String,
        open_questions: Vec<String>,
    ) {
        let state = match decision_state.as_str() {
            "investigating" => DecisionState::Investigating,
            "interrupted" => DecisionState::Interrupted,
            "completed" => DecisionState::Completed,
            s if s.starts_with("narrowed:") => {
                DecisionState::NarrowedTo(s.trim_start_matches("narrowed:").to_string())
            }
            s if s.starts_with("decided:") => {
                DecisionState::Decided(s.trim_start_matches("decided:").to_string())
            }
            _ => DecisionState::Investigating,
        };

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        let node = TrajectoryNode {
            turn_id: self.next_turn_id,
            topic_embedding: vec![],
            topic_summary: topic,
            decision_state: state,
            open_questions,
            timestamp: now,
        };
        self.next_turn_id += 1;
        self.inner.record_turn(node);
    }

    /// Get a resume context string for the current trajectory.
    #[napi]
    pub fn get_resume_context(&self) -> Option<String> {
        self.inner.get_resume_context()
    }

    /// Predict the next likely topics based on trajectory.
    #[napi]
    pub fn predict_next_topics(&self) -> Vec<String> {
        self.inner.predict_next_topics()
    }
}
