use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use mentedb::CognitiveConfig;
use mentedb::MenteDb;
use mentedb::process_turn::ProcessTurnInput;
use mentedb_cognitive::pain::{PainRegistry as RustPainRegistry, PainSignal};
use mentedb_cognitive::stream::{
    CognitionStream as RustCognitionStream, StreamAlert as RustStreamAlert,
};
use mentedb_cognitive::trajectory::{
    DecisionState, TrajectoryNode, TrajectoryTracker as RustTrajectoryTracker,
};
use mentedb_context::DeltaTracker;
use mentedb_core::edge::EdgeType;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, Embedding, MemoryId, Timestamp, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};
use mentedb_embedding::bedrock_provider::{BedrockEmbeddingConfig, BedrockEmbeddingProvider};
use mentedb_embedding::candle_provider::CandleEmbeddingProvider;
use mentedb_embedding::hash_provider::HashEmbeddingProvider;
use mentedb_embedding::http_provider::HttpEmbeddingConfig;
use mentedb_embedding::http_provider::HttpEmbeddingProvider;
use mentedb_embedding::provider::EmbeddingProvider;
use mentedb_extraction::{
    ExtractionConfig, ExtractionLlmJudge, ExtractionPipeline, HttpExtractionProvider, LlmProvider,
    map_extraction_type_to_memory_type, question,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn to_pyerr<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_uuid(s: &str) -> PyResult<Uuid> {
    Uuid::parse_str(s).map_err(|e| PyRuntimeError::new_err(format!("invalid UUID: {e}")))
}

fn parse_agent_id(s: &str) -> PyResult<AgentId> {
    Ok(AgentId(parse_uuid(s)?))
}

/// The user a write belongs to; nil, which every user sees, when none is named.
fn parse_owner_user(s: Option<&str>) -> PyResult<UserId> {
    s.map_or(Ok(UserId::nil()), |s| Ok(UserId(parse_uuid(s)?)))
}

fn parse_memory_id(s: &str) -> PyResult<MemoryId> {
    Ok(MemoryId(parse_uuid(s)?))
}

/// A provenance filter from optional session and source names.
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

/// When something is to be done and what became of it, None for a memory that
/// is not something to do later.
fn intention_to_py(py: Python<'_>, node: &MemoryNode) -> PyResult<Py<PyAny>> {
    let Some(i) = &node.intention else {
        return Ok(py.None());
    };
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("state", i.state_at(now_us()).as_str())?;
    dict.set_item("when", i.when.as_deref())?;
    dict.set_item("due", i.due)?;
    dict.set_item("expires", i.ends())?;
    dict.set_item("shown_count", i.shown_count)?;
    Ok(dict.into())
}

/// A memory's provenance as a Python dict, or None for a memory written
/// before provenance existed.
fn provenance_to_py(py: Python<'_>, p: Option<&mentedb::Provenance>) -> PyResult<Py<PyAny>> {
    let Some(p) = p else {
        return Ok(py.None());
    };
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("session_id", p.session_id.as_deref())?;
    dict.set_item("position", p.position)?;
    dict.set_item("source", p.source.as_str())?;
    dict.set_item("source_ref", p.source_ref.as_deref())?;
    dict.set_item("written_by", p.written_by.to_string())?;
    dict.set_item("written_at", p.written_at)?;
    let origins: Vec<String> = p.derived_from.iter().map(|id| id.to_string()).collect();
    dict.set_item("derived_from", origins)?;
    dict.set_item("said_by", p.said_by.as_ref().map(|s| s.as_str()))?;
    dict.set_item("status", p.status.as_ref().map(|s| s.as_str()))?;
    Ok(dict.into_any().unbind())
}

/// Format a microsecond timestamp as "YYYY-MM-DD" for human-readable evidence.
fn format_timestamp_date(us: u64) -> Option<String> {
    if us == 0 {
        return None;
    }
    let secs = (us / 1_000_000) as i64;
    // Manual date calculation from unix timestamp (no chrono dependency)
    let days = secs / 86400;
    // Civil date from days since epoch (algorithm from Howard Hinnant)
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    Some(format!("{:04}-{:02}-{:02}", y, m, d))
}

fn parse_memory_type(s: &str) -> PyResult<MemoryType> {
    match s {
        "episodic" => Ok(MemoryType::Episodic),
        "semantic" => Ok(MemoryType::Semantic),
        "procedural" => Ok(MemoryType::Procedural),
        "anti_pattern" => Ok(MemoryType::AntiPattern),
        "reasoning" => Ok(MemoryType::Reasoning),
        "correction" => Ok(MemoryType::Correction),
        other => Err(PyRuntimeError::new_err(format!(
            "unknown memory type: {other}"
        ))),
    }
}

fn parse_edge_type(s: &str) -> PyResult<EdgeType> {
    match s {
        "caused" => Ok(EdgeType::Caused),
        "before" => Ok(EdgeType::Before),
        "related" => Ok(EdgeType::Related),
        "contradicts" => Ok(EdgeType::Contradicts),
        "supports" => Ok(EdgeType::Supports),
        "supersedes" => Ok(EdgeType::Supersedes),
        "derived" => Ok(EdgeType::Derived),
        "part_of" => Ok(EdgeType::PartOf),
        other => Err(PyRuntimeError::new_err(format!(
            "unknown edge type: {other}"
        ))),
    }
}

fn now_us() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as Timestamp
}

// ---------------------------------------------------------------------------
// MenteDB
// ---------------------------------------------------------------------------

/// Shares one embedding provider between the wrapper (which embeds queries
/// and store() content) and the engine (which embeds for ingest, anchors,
/// and calibration). Before this, the engine received a hash stand-in and
/// every engine side embedding for SDK users was non semantic.
struct SharedEmbedder(std::sync::Arc<dyn EmbeddingProvider>);

impl EmbeddingProvider for SharedEmbedder {
    fn embed(&self, text: &str) -> mentedb_core::error::MenteResult<Vec<f32>> {
        self.0.embed(text)
    }
    fn embed_batch(&self, texts: &[&str]) -> mentedb_core::error::MenteResult<Vec<Vec<f32>>> {
        self.0.embed_batch(texts)
    }
    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }
    fn model_name(&self) -> &str {
        self.0.model_name()
    }
}

#[pyclass]
struct MenteDB {
    db: Option<MenteDb>,
    embedder: Option<std::sync::Arc<dyn EmbeddingProvider>>,
    delta_tracker: Mutex<DeltaTracker>,
}

#[pymethods]
impl MenteDB {
    #[new]
    #[pyo3(signature = (data_dir, embedding_provider=None, embedding_api_key=None, embedding_model=None, dimension=None, injection_overrides=None))]
    fn new(
        data_dir: &str,
        embedding_provider: Option<&str>,
        embedding_api_key: Option<&str>,
        embedding_model: Option<&str>,
        dimension: Option<usize>,
        injection_overrides: Option<std::collections::HashMap<String, f64>>,
    ) -> PyResult<Self> {
        let embedder: Option<Box<dyn EmbeddingProvider>> = match embedding_provider {
            Some("openai") => {
                let key = embedding_api_key.ok_or_else(|| {
                    PyRuntimeError::new_err("openai provider requires embedding_api_key")
                })?;
                let model = embedding_model.unwrap_or("text-embedding-3-small");
                let config = HttpEmbeddingConfig::openai(key, model);
                Some(Box::new(HttpEmbeddingProvider::new(config)))
            }
            Some("cohere") => {
                let key = embedding_api_key.ok_or_else(|| {
                    PyRuntimeError::new_err("cohere provider requires embedding_api_key")
                })?;
                let model = embedding_model.unwrap_or("embed-english-v3.0");
                let config = HttpEmbeddingConfig::cohere(key, model);
                Some(Box::new(HttpEmbeddingProvider::new(config)))
            }
            Some("voyage") => {
                let key = embedding_api_key.ok_or_else(|| {
                    PyRuntimeError::new_err("voyage provider requires embedding_api_key")
                })?;
                let model = embedding_model.unwrap_or("voyage-2");
                let config = HttpEmbeddingConfig::voyage(key, model);
                Some(Box::new(HttpEmbeddingProvider::new(config)))
            }
            Some("bedrock") => {
                // Native AWS Bedrock (Amazon Titan) embeddings. Region comes from
                // AWS_REGION (default us-east-1); credentials from the standard AWS
                // environment variables (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY /
                // AWS_SESSION_TOKEN). embedding_model selects the Titan version.
                let region = std::env::var("AWS_REGION")
                    .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
                    .unwrap_or_else(|_| "us-east-1".to_string());
                let config = match embedding_model {
                    Some(m) if m.contains("v1") => BedrockEmbeddingConfig::titan_v1(region),
                    _ => BedrockEmbeddingConfig::titan_v2(region),
                }
                .map_err(|e| PyRuntimeError::new_err(format!("bedrock config: {e}")))?;
                let provider = BedrockEmbeddingProvider::new(config)
                    .map_err(|e| PyRuntimeError::new_err(format!("bedrock init: {e}")))?;
                Some(Box::new(provider))
            }
            Some("candle") | Some("local") => {
                let cache_dir = std::path::PathBuf::from(format!("{data_dir}/.candle-cache"));
                match CandleEmbeddingProvider::with_cache_dir(cache_dir) {
                    Ok(p) => Some(Box::new(p)),
                    Err(e) => {
                        return Err(PyRuntimeError::new_err(format!("candle init failed: {e}")));
                    }
                }
            }
            Some("hash") | None => Some(Box::new(HashEmbeddingProvider::new(384))),
            Some(other) => {
                return Err(PyRuntimeError::new_err(format!(
                    "unknown embedding provider: {other}. Use 'openai', 'candle', 'bedrock', 'cohere', 'voyage', or 'hash'"
                )));
            }
        };

        // Sweep and benchmark support: named injection knobs applied to the
        // config before open, so retrieval tuning can be proven locally
        // against the real selection pipeline before any default changes.
        let mut config = CognitiveConfig::default();
        if let Some(ov) = injection_overrides {
            let ic = &mut config.injection_config;
            for (k, v) in ov {
                match k.as_str() {
                    "cluster_dominant_fraction" => ic.cluster_dominant_fraction = v as f32,
                    "cluster_fill_max" => ic.cluster_fill_max = v as usize,
                    "cluster_max_span" => ic.cluster_max_span = v as usize,
                    "own_agent_boost" => ic.own_agent_boost = v as f32,
                    "mode_trigger_gate" => ic.mode_trigger_gate = v as f32,
                    "mode_rules_max" => ic.mode_rules_max = v as usize,
                    "candidate_pool" => ic.candidate_pool = v as usize,
                    "mmr_lambda" => ic.mmr_lambda = v as f32,
                    "use_lexical_leg" => ic.use_lexical_leg = v > 0.5,
                    other => {
                        return Err(PyRuntimeError::new_err(format!(
                            "unknown injection override: {other}"
                        )));
                    }
                }
            }
        }
        let mut db = MenteDb::open_with_config(Path::new(data_dir), config).map_err(to_pyerr)?;
        // An explicit `dimension` lets callers bring their own embeddings at an
        // arbitrary size (for example a 4096-dim external embedder), overriding
        // the provider-derived or default 384 vector dimension.
        let embedder: Option<std::sync::Arc<dyn EmbeddingProvider>> = if let Some(d) = dimension {
            // Explicit dimension means bring your own vectors: the engine
            // only needs the dimension, so a hash placeholder is correct.
            db.set_embedder(Box::new(HashEmbeddingProvider::new(d)));
            Some(std::sync::Arc::new(HashEmbeddingProvider::new(d)))
        } else {
            let shared: Option<std::sync::Arc<dyn EmbeddingProvider>> =
                embedder.map(std::sync::Arc::from);
            if let Some(ref e) = shared {
                // The engine gets the SAME provider, not a stand in, so
                // engine side embedding (agent file ingest, trigger anchors,
                // calibration) is as semantic as the wrapper side.
                db.set_embedder(Box::new(SharedEmbedder(e.clone())));
            }
            shared
        };
        Ok(Self {
            db: Some(db),
            embedder,
            delta_tracker: Mutex::new(DeltaTracker::new()),
        })
    }

    /// Store a memory and return its UUID string.
    ///
    /// `session_id`, `source` (chat, file, api, mcp, import, or another
    /// name; default api) and `source_ref` are recorded as the memory's
    /// provenance, once, on its first write. Without `agent_id` every agent
    /// sees the memory, and without `user_id` every user does. `event_time` (microseconds) is
    /// when what it says happened or became true; it decides which of two
    /// values of a fact is the current one. `situations` says when the memory
    /// would matter, in a few short texts. `said_by` (user, assistant, other)
    /// is whose word it is and `status` (stated, planned, suggested, quoted,
    /// rejected) how it was meant; leave out what is not known. `when` (a
    /// moment, in words) or `due` (microseconds) make it something to do
    /// later, until `expires`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (content, memory_type, embedding=None, agent_id=None, tags=None, created_at=None, session_id=None, source=None, source_ref=None, event_time=None, situations=None, said_by=None, status=None, when=None, due=None, expires=None, user_id=None))]
    fn store(
        &self,
        content: &str,
        memory_type: &str,
        embedding: Option<Vec<f32>>,
        agent_id: Option<&str>,
        tags: Option<Vec<String>>,
        created_at: Option<u64>,
        session_id: Option<String>,
        source: Option<String>,
        source_ref: Option<String>,
        event_time: Option<u64>,
        situations: Option<Vec<String>>,
        said_by: Option<String>,
        status: Option<String>,
        when: Option<String>,
        due: Option<u64>,
        expires: Option<u64>,
        user_id: Option<&str>,
    ) -> PyResult<String> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let aid = match agent_id {
            Some(s) => parse_agent_id(s)?,
            None => AgentId::nil(),
        };
        let uid = parse_owner_user(user_id)?;

        let mt = parse_memory_type(memory_type)?;
        let unknown = |field: &str, v: &str| {
            pyo3::exceptions::PyValueError::new_err(format!("unknown {field}: {v}"))
        };
        let said_by = said_by
            .map(|v| mentedb::Speaker::parse(&v).ok_or_else(|| unknown("said_by", &v)))
            .transpose()?;
        let status = status
            .map(|v| mentedb::Status::parse(&v).ok_or_else(|| unknown("status", &v)))
            .transpose()?;

        let emb: Embedding = match embedding {
            Some(e) if !e.is_empty() => e,
            _ => {
                if let Some(ref embedder) = self.embedder {
                    embedder.embed(content).map_err(to_pyerr)?
                } else {
                    hash_embedding(content, 384)
                }
            }
        };

        let mut node = MemoryNode::new(aid, mt, content.to_string(), emb).with_user_id(uid);
        if let Some(t) = tags {
            node.tags = t;
        }
        if let Some(ts) = created_at {
            node.created_at = ts;
            node.accessed_at = ts;
            node.valid_from = Some(ts);
        }
        node.event_time = event_time;
        node.situations = situations.unwrap_or_default();
        node.intention = mentedb::Intention::for_moment_or_time(when, due, expires);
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
        db.store(node).map_err(to_pyerr)?;
        Ok(id.to_string())
    }

    /// Recall memories using an MQL query string, limited to what `agent_id`
    /// and `user_id` may see: their own memories and shared ones.
    #[pyo3(signature = (query, agent_id=None, user_id=None))]
    fn recall(
        &self,
        query: &str,
        agent_id: Option<&str>,
        user_id: Option<&str>,
    ) -> PyResult<RecallResult> {
        let agent = agent_id.map(parse_uuid).transpose()?.map(AgentId);
        let user = user_id.map(parse_uuid).transpose()?.map(UserId);
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let window = db.recall_scoped(query, agent, user).map_err(to_pyerr)?;

        // Build a text representation from the context blocks.
        let mut text = String::new();
        let mut memory_count: usize = 0;
        for block in &window.blocks {
            for sm in &block.memories {
                if !text.is_empty() {
                    text.push_str("\n---\n");
                }
                text.push_str(&sm.memory.content);
                memory_count += 1;
            }
        }

        Ok(RecallResult {
            text,
            total_tokens: window.total_tokens,
            memory_count,
        })
    }

    /// Vector similarity search. Returns a list of SearchResult.
    fn search(&self, embedding: Vec<f32>, k: usize) -> PyResult<Vec<SearchResult>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let hits = db.recall_similar(&embedding, k).map_err(to_pyerr)?;
        Ok(hits
            .into_iter()
            .map(|(id, score)| SearchResult {
                id: id.to_string(),
                score,
                similarity: Some(score),
            })
            .collect())
    }

    /// Ingest an agent instruction file (CLAUDE.md, AGENTS.md, .cursorrules)
    /// as individual memories: atomic statements with section provenance,
    /// action trigger tags where rules govern an action, nothing pinned to
    /// every turn. Returns the ingest report as a dict.
    #[pyo3(signature = (content, agent_id=None, source_tag=None, sync=None))]
    fn ingest_agent_file(
        &self,
        content: &str,
        agent_id: Option<&str>,
        source_tag: Option<String>,
        sync: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let mut opts = mentedb::agent_file::AgentFileIngestOptions::default();
        if let Some(a) = agent_id {
            opts.agent_id = parse_agent_id(a)?;
        }
        if let Some(s) = source_tag {
            opts.source_tag = s;
        }
        if let Some(s) = sync {
            opts.sync = s;
        }
        let report = db.ingest_agent_file(content, &opts).map_err(to_pyerr)?;
        Python::attach(|py| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("candidates", report.candidates)?;
            dict.set_item("stored", report.stored)?;
            dict.set_item("removed", report.removed)?;
            dict.set_item("deduplicated", report.deduplicated)?;
            dict.set_item("semantic", report.semantic)?;
            dict.set_item("procedural", report.procedural)?;
            dict.set_item("anti_pattern", report.anti_pattern)?;
            dict.set_item("trigger_tagged", report.trigger_tagged)?;
            dict.set_item("sections", report.sections)?;
            dict.set_item("file_token_estimate", report.file_token_estimate)?;
            dict.set_item(
                "avg_memory_token_estimate",
                report.avg_memory_token_estimate,
            )?;
            dict.set_item("parsed_by", report.parsed_by)?;
            dict.set_item("llm_chunks", report.llm_chunks)?;
            dict.set_item("triggers", report.triggers.clone())?;
            Ok(dict.into())
        })
    }

    /// Nearest neighbours for an explicit embedding: query in whatever
    /// embedding space the caller stored with, independent of the engine's
    /// configured provider. Returns (id, score) pairs.
    #[pyo3(signature = (embedding, k = 10))]
    fn recall_similar(&self, embedding: Vec<f32>, k: usize) -> PyResult<Vec<(String, f32)>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let hits = db.recall_similar(&embedding, k).map_err(to_pyerr)?;
        Ok(hits
            .into_iter()
            .map(|(id, score)| (id.to_string(), score))
            .collect())
    }

    /// Injection ready context for a turn: relevance selection, pins, and
    /// mode rules, exactly what get_injection_context serves in production.
    /// Returns a list of dicts with content, reason, and score.
    ///
    /// With `report` the result is a dict instead: `items` (that list),
    /// `omitted_pins` (pinned memories left out, with the reason) and
    /// `abstained` (nothing relevant stood out). Pins are then bounded by
    /// the configured count and size. `exclude_ids` are left out: what the
    /// model has in front of it already.
    #[pyo3(signature = (query, k = 8, agent_id = None, query_embedding = None, report = false, exclude_ids = None))]
    fn recall_for_injection(
        &self,
        query: &str,
        k: usize,
        agent_id: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        report: bool,
        exclude_ids: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let aid = match agent_id {
            Some(s) => Some(parse_agent_id(s)?),
            None => None,
        };
        // An explicit embedding lets callers score injection in whatever
        // space they stored with (for example the hosted Cohere 1024 space),
        // independent of the engine's configured provider.
        let embedding = match query_embedding {
            Some(v) => v,
            None => db.embed_text(query).map_err(to_pyerr)?.unwrap_or_default(),
        };
        let exclude_ids = exclude_ids
            .unwrap_or_default()
            .iter()
            .map(|s| parse_memory_id(s))
            .collect::<PyResult<Vec<_>>>()?;
        let iq = mentedb::injection::InjectionQuery {
            embedding: &embedding,
            query_text: Some(query),
            session_id: None,
            exclude_ids: &exclude_ids,
            max_items: k,
            max_episodic: 2,
            agent_id: aid,
            user_id: None,
            current_project: None,
        };
        let out = if report {
            db.recall_for_injection_report(&iq)
        } else {
            db.recall_for_injection(&iq)
                .map(|items| mentedb::injection::InjectionReport {
                    items,
                    ..Default::default()
                })
        }
        .map_err(to_pyerr)?;
        Python::attach(|py| {
            let list = pyo3::types::PyList::empty(py);
            for c in &out.items {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("id", c.node.id.to_string())?;
                dict.set_item("content", &c.node.content)?;
                dict.set_item("score", c.score)?;
                dict.set_item("reason", c.reason.as_str())?;
                dict.set_item("version", db.version_in_view(&c.node))?;
                dict.set_item("intention", intention_to_py(py, &c.node)?)?;
                let tags: Vec<&str> = c.node.tags.iter().map(|s| s.as_str()).collect();
                dict.set_item("tags", tags)?;
                list.append(dict)?;
            }
            if report {
                let omitted = pyo3::types::PyList::empty(py);
                for pin in &out.omitted_pins {
                    let dict = pyo3::types::PyDict::new(py);
                    dict.set_item("id", pin.id.to_string())?;
                    dict.set_item("reason", pin.reason.as_str())?;
                    omitted.append(dict)?;
                }
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("items", list)?;
                dict.set_item("omitted_pins", omitted)?;
                dict.set_item("abstained", out.abstained)?;
                return Ok(dict.into());
            }
            Ok(list.into())
        })
    }

    /// Standing rules that apply to an agent action, described in plain text.
    /// The text is embedded and matched semantically and by keyword, ranked by
    /// relevance, superseded rules excluded. See the docs on action rules.
    #[pyo3(signature = (trigger, agent_id=None, k=6))]
    fn recall_for_action(
        &self,
        trigger: &str,
        agent_id: Option<&str>,
        k: usize,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let aid = match agent_id {
            Some(s) => Some(parse_agent_id(s)?),
            None => None,
        };
        let embedding = self.embed(trigger)?;
        let rules = db
            .recall_for_action(&embedding, Some(trigger), aid, None, k)
            .map_err(to_pyerr)?;
        Python::attach(|py| {
            let list = pyo3::types::PyList::empty(py);
            for node in rules {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("id", node.id.to_string())?;
                dict.set_item("content", &node.content)?;
                dict.set_item("created_at", node.created_at)?;
                let tags: Vec<&str> = node.tags.iter().map(|s| s.as_str()).collect();
                dict.set_item("tags", tags)?;
                list.append(dict)?;
            }
            Ok(list.into())
        })
    }

    /// Embed a single text with the configured provider (hash fallback when
    /// none is configured). Lets callers time embedding separately from the
    /// engine search, or precompute a vector to pass to `store(embedding=...)`.
    fn embed(&self, text: &str) -> PyResult<Vec<f32>> {
        Ok(match self.embedder {
            Some(ref e) => e.embed(text).map_err(to_pyerr)?,
            None => hash_embedding(text, 384),
        })
    }

    /// Embed many texts in a single provider call, returned in input order.
    /// Remote providers accept many inputs per request, so this amortizes the
    /// network round trip that otherwise dominates per item insert latency:
    /// embed a batch, then `store(content, embedding=vec)` for each.
    fn embed_batch(&self, texts: Vec<String>) -> PyResult<Vec<Vec<f32>>> {
        Ok(match self.embedder {
            Some(ref e) => {
                let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
                e.embed_batch(&refs).map_err(to_pyerr)?
            }
            None => texts.iter().map(|t| hash_embedding(t, 384)).collect(),
        })
    }

    /// Text-based similarity search using the configured embedding provider.
    /// Uses OpenAI/Cohere/Voyage if configured, falls back to hash embedding.
    ///
    /// `session_id` and `source` narrow the search to memories with that
    /// provenance, through the index, before the search runs.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query, k=10, tags=None, after=None, before=None, session_id=None, source=None))]
    fn search_text(
        &self,
        query: &str,
        k: usize,
        tags: Option<Vec<String>>,
        after: Option<u64>,
        before: Option<u64>,
        session_id: Option<String>,
        source: Option<String>,
    ) -> PyResult<Vec<SearchResult>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let embedding = if let Some(ref embedder) = self.embedder {
            embedder.embed(query).map_err(to_pyerr)?
        } else {
            hash_embedding(query, 384)
        };

        let tag_strs: Option<Vec<&str>> = tags
            .as_ref()
            .map(|t| t.iter().map(|s| s.as_str()).collect());
        let tag_refs: Option<&[&str]> = tag_strs.as_deref();
        let time_range = match (after, before) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };

        let filter = provenance_filter(session_id, source);
        let out = db
            .recall_detailed(&mentedb::RecallRequest {
                tags: tag_refs,
                time_range,
                order: mentedb::RecallOrder::Similarity,
                options: mentedb::HybridOptions {
                    provenance: (!filter.is_empty()).then_some(&filter),
                    ..Default::default()
                },
                ..mentedb::RecallRequest::new(&embedding, k)
            })
            .map_err(to_pyerr)?;
        Ok(out.hits.iter().map(SearchResult::from_hit).collect())
    }

    /// Hybrid vector and keyword search, ranked by relevance, with each
    /// result's cosine similarity beside its score.
    ///
    /// `context_boost` false turns off the weak lift for turns next to a
    /// match; `salience_weight` (0 to 1) sets how much freshness and use
    /// count; `may_abstain` lets the result be empty when nothing stands out
    /// from unrelated memories. Unset keeps the engine's defaults.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query, k=10, query_embedding=None, agent_id=None, user_id=None, tags=None, project=None, as_of=None, context_boost=None, salience_weight=None, may_abstain=false))]
    fn search_hybrid(
        &self,
        query: &str,
        k: usize,
        query_embedding: Option<Vec<f32>>,
        agent_id: Option<&str>,
        user_id: Option<&str>,
        tags: Option<Vec<String>>,
        project: Option<&str>,
        as_of: Option<u64>,
        context_boost: Option<bool>,
        salience_weight: Option<f32>,
        may_abstain: bool,
    ) -> PyResult<Vec<SearchResult>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let embedding = match query_embedding {
            Some(v) => v,
            None => self.embed(query)?,
        };
        let tag_strs: Vec<&str> = tags.iter().flatten().map(String::as_str).collect();
        let out = db
            .recall_detailed(&mentedb::RecallRequest {
                query_text: Some(query),
                at: as_of,
                tags: (!tag_strs.is_empty()).then_some(tag_strs.as_slice()),
                agent: agent_id.map(parse_agent_id).transpose()?,
                user: user_id
                    .map(parse_uuid)
                    .transpose()?
                    .map(mentedb_core::types::UserId),
                current_project: project,
                options: mentedb::HybridOptions {
                    record_access: true,
                    context_boost: (context_boost == Some(false))
                        .then_some(mentedb::ContextBoostConfig::OFF),
                    salience_weight,
                    may_abstain,
                    ..Default::default()
                },
                ..mentedb::RecallRequest::new(&embedding, k)
            })
            .map_err(to_pyerr)?;
        Ok(out.hits.iter().map(SearchResult::from_hit).collect())
    }

    /// Ids of every memory written in `session_id` (by provenance), from
    /// the index.
    fn memory_ids_in_session(&self, session_id: &str) -> PyResult<Vec<String>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        Ok(db
            .memory_ids_in_session(session_id)
            .into_iter()
            .map(|id| id.to_string())
            .collect())
    }

    /// Verified erase of every memory written in `session_id` and
    /// everything derived from them, in one erase. Returns the combined
    /// receipt as a JSON string (hashes and ids, never content).
    #[pyo3(signature = (session_id, include_sources=false, verify=true))]
    fn erase_session(
        &self,
        session_id: &str,
        include_sources: bool,
        verify: bool,
    ) -> PyResult<String> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let opts = mentedb::EraseOptions {
            include_sources,
            verify,
            ..Default::default()
        };
        let receipt = db.erase_session(session_id, opts).map_err(to_pyerr)?;
        serde_json::to_string(&receipt).map_err(to_pyerr)
    }

    /// Multi-query search with Reciprocal Rank Fusion.
    ///
    /// Takes multiple query strings, embeds each, and merges results via RRF
    /// for broader recall across different semantic aspects.
    #[pyo3(signature = (queries, k=10, tags=None, before=None))]
    fn search_multi(
        &self,
        queries: Vec<String>,
        k: usize,
        tags: Option<Vec<String>>,
        before: Option<u64>,
    ) -> PyResult<Vec<SearchResult>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let mut embeddings = Vec::with_capacity(queries.len());
        for q in &queries {
            let emb = if let Some(ref embedder) = self.embedder {
                embedder.embed(q).map_err(to_pyerr)?
            } else {
                hash_embedding(q, 384)
            };
            embeddings.push(emb);
        }

        let tag_strs: Option<Vec<&str>> = tags
            .as_ref()
            .map(|t| t.iter().map(|s| s.as_str()).collect());
        let tag_refs: Option<&[&str]> = tag_strs.as_deref();
        let time_range = before.map(|b| (0u64, b));

        let hits = db
            .recall_hybrid_multi(&embeddings, Some(&queries), k, tag_refs, time_range)
            .map_err(to_pyerr)?;
        Ok(hits
            .into_iter()
            .map(|(id, score)| SearchResult {
                id: id.to_string(),
                score,
                similarity: None,
            })
            .collect())
    }

    /// Search for everything a question needs and answer it from what is found.
    ///
    /// One LLM call reads the question (see `mentedb_extraction::question`):
    /// what to search for, the days it is about, and whether every matching
    /// memory is needed. Each search is a hybrid recall, and their rankings are
    /// fused. When everything is needed, a second call names what may still be
    /// missing. A last call answers from the best memories; the answer is
    /// stored as an ephemeral memory and comes first in the results.
    ///
    /// `before` (microseconds) is the time the question was asked, now when
    /// left out. When the LLM fails, the result is a plain recall.
    #[pyo3(signature = (query, k=10, provider=None, tags=None, tags_or=None, before=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_expanded(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        provider: Option<&str>,
        tags: Option<Vec<String>>,
        tags_or: Option<bool>,
        before: Option<u64>,
    ) -> PyResult<Vec<SearchResult>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let config = build_extraction_config_from_env(provider)?;
        // The answer may come from another model than the rest.
        let mut answer_config = config.clone();
        if let Ok(model) = std::env::var("MENTEDB_SYNTHESIS_MODEL") {
            answer_config.model = model;
        }
        let llm = HttpExtractionProvider::new(config).map_err(to_pyerr)?;
        let answer_llm = HttpExtractionProvider::new(answer_config).map_err(to_pyerr)?;
        let rt = tokio::runtime::Runtime::new().map_err(to_pyerr)?;
        let asked_at = before.unwrap_or_else(now_us);

        let plan = or_log(
            "reading the question",
            py.detach(|| rt.block_on(question::expand_query(&llm, query, asked_at))),
        );

        let tags: Option<Vec<&str>> = tags
            .as_ref()
            .map(|t| t.iter().map(|s| s.as_str()).collect());
        let mut search = FusedSearch {
            owner: self,
            db,
            tags: tags.as_deref(),
            tags_or: tags_or.unwrap_or(false),
            scores: HashMap::new(),
        };
        search.add(query, k * 2, 1.0, None)?;
        let Some(plan) = plan else {
            return Ok(search
                .best(k)
                .iter()
                .map(SearchResult::from_scored)
                .collect());
        };

        // What a person likes is rarely close to the wording of the question.
        let depth = if plan.advice { k * 3 } else { k };
        for text in &plan.queries {
            search.add(text, depth, 1.0, None)?;
        }
        if !plan.nouns.is_empty() {
            search.add(&plan.nouns.join(" "), k * 3, 1.0, None)?;
        }
        if let Some(range) = plan.span.as_ref().and_then(|s| s.range()) {
            // Being from the right time outweighs matching two other searches.
            search.add(query, k.max(30), 3.0, Some(range))?;
        }
        if plan.complete {
            for item in &plan.items {
                search.add(item, 15, 1.0, None)?;
            }
            // Wider terms also match much that does not count.
            for category in &plan.categories {
                search.add(category, 15, 0.4, None)?;
            }
        }

        // One missing memory makes a count or an order wrong.
        let limit = if plan.complete || plan.ordering {
            k.max(120)
        } else {
            k
        };
        search.add_entity_neighbors(limit);
        let mut found = search.best(limit);
        if plan.complete && !found.is_empty() {
            let contents: Vec<String> = found
                .iter()
                .take(30)
                .map(|(node, _)| {
                    let content = &node.content;
                    content[..content.floor_char_boundary(200)].to_string()
                })
                .collect();
            let missing = or_log(
                "looking for gaps",
                py.detach(|| rt.block_on(question::missing_items(&llm, query, &contents))),
            )
            .unwrap_or_default();
            if !missing.is_empty() {
                for item in &missing {
                    search.add(item, 8, 1.0, None)?;
                }
                found = search.best(limit);
            }
        }

        let mut results: Vec<SearchResult> = found.iter().map(SearchResult::from_scored).collect();
        let evidence = dated_evidence(&found);
        if evidence.is_empty() {
            return Ok(results);
        }
        let answer = or_log(
            "answering",
            py.detach(|| {
                rt.block_on(question::answer_from(
                    &answer_llm,
                    query,
                    &plan,
                    &evidence,
                    asked_at,
                ))
            }),
        );
        if let Some(answer) = answer {
            let embedding = self.embed(&answer)?;
            let mut node = MemoryNode::new(AgentId::nil(), MemoryType::Semantic, answer, embedding);
            node.tags = vec![ANSWER_TAG.to_string(), "ephemeral:true".to_string()];
            let id = node.id.to_string();
            db.store(node).map_err(to_pyerr)?;
            let score = results.first().map_or(1.0, |r| r.score) * 1.5;
            results.insert(
                0,
                SearchResult {
                    id,
                    score,
                    similarity: None,
                },
            );
        }
        Ok(results)
    }

    /// Add a typed, weighted edge between two memories.
    fn relate(
        &self,
        source: &str,
        target: &str,
        edge_type: &str,
        weight: f32,
        valid_from: Option<u64>,
        valid_until: Option<u64>,
    ) -> PyResult<()> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let edge = MemoryEdge {
            source: parse_memory_id(source)?,
            target: parse_memory_id(target)?,
            edge_type: parse_edge_type(edge_type)?,
            weight,
            created_at: now_us(),
            valid_from,
            valid_until,
            label: None,
        };

        db.relate(edge).map_err(to_pyerr)
    }

    /// Remove a memory by its UUID string.
    fn forget(&self, memory_id: &str) -> PyResult<()> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let id = parse_memory_id(memory_id)?;
        db.forget(id).map_err(to_pyerr)
    }

    /// Verified erase: remove the memory, everything derived from it, and
    /// every copy of their bytes in the database directory. Returns the
    /// erasure receipt as a JSON string (hashes and ids, never content).
    #[pyo3(signature = (memory_id, include_sources=false, verify=true))]
    fn erase(&self, memory_id: &str, include_sources: bool, verify: bool) -> PyResult<String> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let id = parse_memory_id(memory_id)?;
        let opts = mentedb::EraseOptions {
            include_sources,
            verify,
            ..Default::default()
        };
        let receipt = db.erase(id, opts).map_err(to_pyerr)?;
        serde_json::to_string(&receipt).map_err(to_pyerr)
    }

    /// Tell the engine what became of the memories shown for a prompt: the ids
    /// shown, those known to have been used, and the reply. Memories one reply
    /// drew on bring each other along later. Returns how many were counted as
    /// shown and as used.
    #[pyo3(signature = (shown, reply=None, used=None))]
    fn record_outcome(
        &self,
        shown: Vec<String>,
        reply: Option<String>,
        used: Option<Vec<String>>,
    ) -> PyResult<(usize, usize)> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let ids = |of: Vec<String>| {
            of.iter()
                .map(|s| parse_memory_id(s))
                .collect::<PyResult<Vec<_>>>()
        };
        let (shown, used) = (ids(shown)?, ids(used.unwrap_or_default())?);
        let embedding = match (&reply, &self.embedder) {
            (Some(text), Some(embedder)) => Some(embedder.embed(text).map_err(to_pyerr)?),
            _ => None,
        };
        db.record_outcome(&mentedb::InjectionOutcome {
            shown: &shown,
            used: &used,
            reply: reply.as_deref(),
            reply_embedding: embedding.as_deref(),
        })
        .map_err(to_pyerr)
    }

    /// The things to do later, open ones by their time and then the newest
    /// first. With `closed`, those done, cancelled and expired follow.
    #[pyo3(signature = (closed=false, agent_id=None))]
    fn intentions(&self, closed: bool, agent_id: Option<&str>) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let agent = agent_id.map(parse_agent_id).transpose()?;
        let found = db.intentions(agent, None, closed);
        Python::attach(|py| {
            let list = pyo3::types::PyList::empty(py);
            for node in &found {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("id", node.id.to_string())?;
                dict.set_item("content", &node.content)?;
                dict.set_item("intention", intention_to_py(py, node)?)?;
                list.append(dict)?;
            }
            Ok(list.into())
        })
    }

    /// Say what became of something to do later: `state` is done, cancelled,
    /// waiting (open again) or moved, which needs the new `when` or `due`.
    /// Returns its state afterwards.
    #[pyo3(signature = (memory_id, state, when=None, due=None, situations=None))]
    fn change_intention(
        &self,
        memory_id: &str,
        state: &str,
        when: Option<String>,
        due: Option<u64>,
        situations: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let id = parse_memory_id(memory_id)?;
        let change =
            mentedb::IntentionChange::from_words(state, when, due, situations.unwrap_or_default())
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let node = db.change_intention(id, &change).map_err(to_pyerr)?;
        Python::attach(|py| intention_to_py(py, &node))
    }

    /// Which memories in front of a model say something else now. `in_view`
    /// maps the id of each one shown to the `version` it was returned with.
    /// Returns dicts with id, change (edited, replaced, ended, removed),
    /// version (to keep from now on) and now (id, content and version of the
    /// memory that holds, or None).
    #[pyo3(signature = (in_view, agent_id=None))]
    fn corrections(
        &self,
        in_view: std::collections::HashMap<String, String>,
        agent_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let agent = agent_id.map(parse_agent_id).transpose()?;
        let shown = in_view
            .into_iter()
            .map(|(id, version)| {
                Ok(mentedb::InView {
                    id: parse_memory_id(&id)?,
                    version,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let found = db.corrections(&shown, agent, None);
        Python::attach(|py| {
            let list = pyo3::types::PyList::empty(py);
            for c in &found {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("id", c.id.to_string())?;
                dict.set_item("change", c.change.as_str())?;
                dict.set_item("version", &c.version)?;
                let now = match c.change.now() {
                    None => py.None(),
                    Some(n) => {
                        let now = pyo3::types::PyDict::new(py);
                        now.set_item("id", n.id.to_string())?;
                        now.set_item("content", &n.content)?;
                        now.set_item("version", db.version_in_view(n))?;
                        now.into()
                    }
                };
                dict.set_item("now", now)?;
                list.append(dict)?;
            }
            Ok(list.into())
        })
    }

    /// Retrieve a memory by its UUID string.
    /// Returns a dict with id, content, memory_type, tags, created_at and
    /// provenance (a dict, or None for a memory written before provenance).
    fn get_memory(&self, memory_id: &str) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let id = parse_memory_id(memory_id)?;
        let node = db.get_memory(id).map_err(to_pyerr)?;
        Python::attach(|py| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("id", node.id.to_string())?;
            dict.set_item("content", &node.content)?;
            dict.set_item("memory_type", format!("{:?}", node.memory_type))?;
            dict.set_item("agent_id", node.agent_id.to_string())?;
            dict.set_item("user_id", node.user_id.to_string())?;
            let tags: Vec<&str> = node.tags.iter().map(|s| s.as_str()).collect();
            dict.set_item("tags", tags)?;
            dict.set_item("created_at", node.created_at)?;
            dict.set_item("event_time", node.event_time)?;
            dict.set_item("situations", &node.situations)?;
            dict.set_item("intention", intention_to_py(py, &node)?)?;
            dict.set_item(
                "provenance",
                provenance_to_py(py, node.provenance.as_ref())?,
            )?;
            Ok(dict.into())
        })
    }

    /// Extract memories from a conversation and store them.
    ///
    /// Requires `MENTEDB_LLM_PROVIDER` and `MENTEDB_LLM_API_KEY` env vars to be set,
    /// or pass `provider` ("openai", "anthropic", "ollama") explicitly.
    #[pyo3(signature = (conversation, provider=None, agent_id=None, user_id=None))]
    fn ingest(
        &self,
        conversation: &str,
        provider: Option<&str>,
        agent_id: Option<&str>,
        user_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let config = build_extraction_config_from_env(provider)?;

        let http_provider = HttpExtractionProvider::new(config.clone()).map_err(to_pyerr)?;
        let pipeline = ExtractionPipeline::new(http_provider, config.clone());

        let rt = tokio::runtime::Runtime::new().map_err(to_pyerr)?;
        let extraction_result = rt
            .block_on(pipeline.extract_full(conversation))
            .map_err(to_pyerr)?;
        let all_memories = extraction_result.memories;
        let extracted_entities = extraction_result.entities;

        let total = all_memories.len();
        let quality_passed = pipeline.filter_quality(&all_memories);
        let rejected_low_quality = total - quality_passed.len();

        let aid = match agent_id {
            Some(s) => parse_agent_id(s)?,
            None => AgentId::nil(),
        };
        let uid = parse_owner_user(user_id)?;

        // Collect all texts to embed (extracted memories + user turns)
        let mut embed_texts: Vec<String> = Vec::new();
        struct MemEntry {
            content: String,
            mt: MemoryType,
            tags: Vec<String>,
            salience: f32,
            confidence: f32,
        }
        let mut entries: Vec<MemEntry> = Vec::new();

        // Build entity name → categories map for semantic enrichment of fact embeddings
        let mut entity_categories: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for entity in &extracted_entities {
            if let Some(cat) = entity.attributes.get("category") {
                let cats: Vec<String> = cat
                    .split(',')
                    .map(|c| c.trim().to_lowercase().replace('_', " "))
                    .filter(|c| !c.is_empty())
                    .collect();
                if !cats.is_empty() {
                    entity_categories.insert(entity.name.to_lowercase(), cats);
                }
            }
        }

        for memory in &quality_passed {
            let mt = map_extraction_type_to_memory_type(&memory.memory_type);
            let mut embed_key = memory.embedding_key();

            // Enrich fact embeddings with categories from mentioned entities
            // "User has Phonak hearing aids" + entity has category "health_device"
            // → embed key becomes "User has Phonak hearing aids [context: health device]"
            if !entity_categories.is_empty() {
                let mut injected_cats: Vec<String> = Vec::new();
                for entity_name in &memory.entities {
                    if let Some(cats) = entity_categories.get(&entity_name.to_lowercase()) {
                        injected_cats.extend(cats.iter().cloned());
                    }
                }
                if !injected_cats.is_empty() {
                    injected_cats.sort();
                    injected_cats.dedup();
                    embed_key.push_str(&format!(" [context: {}]", injected_cats.join(", ")));
                }
            }

            embed_texts.push(embed_key);
            // Merge context categories as context: tags for categorical retrieval
            let mut tags = memory.tags.clone();
            for ctx in &memory.context {
                let ctx_tag = format!("context:{}", ctx.to_lowercase().replace(' ', "_"));
                if !tags.contains(&ctx_tag) {
                    tags.push(ctx_tag);
                }
            }
            entries.push(MemEntry {
                content: memory.content.clone(),
                mt,
                tags,
                salience: memory.confidence,
                confidence: memory.confidence,
            });
        }

        for line in conversation.lines() {
            let trimmed = line.trim();
            let (content, role_tag) = if let Some(rest) = trimmed
                .strip_prefix("User:")
                .or_else(|| trimmed.strip_prefix("user:"))
            {
                (rest.trim(), "turn:user")
            } else if let Some(rest) = trimmed
                .strip_prefix("Assistant:")
                .or_else(|| trimmed.strip_prefix("assistant:"))
            {
                (rest.trim(), "turn:assistant")
            } else {
                continue;
            };
            if content.len() > 15 {
                embed_texts.push(content.to_string());
                entries.push(MemEntry {
                    content: content.to_string(),
                    mt: MemoryType::Episodic,
                    tags: vec!["turn".to_string(), role_tag.to_string()],
                    salience: 0.75,
                    confidence: 0.8,
                });
            }
        }

        // Batch embed in chunks (OpenAI has payload limits)
        let embed_refs: Vec<&str> = embed_texts.iter().map(|s| s.as_str()).collect();
        let embeddings = if let Some(ref embedder) = self.embedder {
            let mut all_embs = Vec::with_capacity(embed_refs.len());
            for chunk in embed_refs.chunks(100) {
                let mut batch = embedder.embed_batch(chunk).map_err(to_pyerr)?;
                all_embs.append(&mut batch);
            }
            all_embs
        } else {
            embed_refs.iter().map(|k| hash_embedding(k, 384)).collect()
        };

        // Store all memories with pre-computed embeddings
        let mut stored_ids = Vec::with_capacity(entries.len());
        for (entry, emb) in entries.into_iter().zip(embeddings.into_iter()) {
            let mut node = MemoryNode::new(aid, entry.mt, entry.content, emb).with_user_id(uid);
            node.tags = entry.tags;
            node.salience = entry.salience;
            node.confidence = entry.confidence;
            let id = node.id;
            db.store(node).map_err(to_pyerr)?;
            stored_ids.push(id.to_string());
        }

        Python::attach(|py| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("memories_stored", stored_ids.len())?;
            dict.set_item("rejected_low_quality", rejected_low_quality)?;
            dict.set_item("rejected_duplicate", 0)?;
            dict.set_item("contradictions", 0)?;
            dict.set_item("stored_ids", stored_ids)?;
            Ok(dict.into())
        })
    }

    /// Extract memories from a conversation without storing them.
    /// Returns a list of dicts with content, memory_type, tags, confidence.
    /// Use with store_extracted() for parallel extraction workflows.
    #[pyo3(signature = (conversation, provider=None))]
    fn extract(
        &self,
        py: Python<'_>,
        conversation: String,
        provider: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let config = build_extraction_config_from_env(provider.as_deref())?;
        let http_provider = HttpExtractionProvider::new(config.clone()).map_err(to_pyerr)?;
        let pipeline = ExtractionPipeline::new(http_provider, config.clone());

        // Release the GIL during the HTTP call so other threads can run
        let extraction_result = py.detach(|| {
            let rt = tokio::runtime::Runtime::new().map_err(to_pyerr)?;
            let result = rt
                .block_on(pipeline.extract_full(&conversation))
                .map_err(to_pyerr)?;
            Ok::<_, PyErr>(result)
        })?;

        let quality_passed = pipeline.filter_quality(&extraction_result.memories);

        let results = pyo3::types::PyList::empty(py);
        for memory in &quality_passed {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("content", &memory.content)?;
            dict.set_item("memory_type", &memory.memory_type)?;
            dict.set_item("tags", &memory.tags)?;
            dict.set_item("context", &memory.context)?;
            dict.set_item("confidence", memory.confidence)?;
            dict.set_item("embedding_key", memory.embedding_key())?;
            results.append(dict)?;
        }

        // Include extracted entities as special dicts with _entity marker
        for entity in &extraction_result.entities {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("content", entity.to_content())?;
            dict.set_item("memory_type", "entity")?;
            dict.set_item(
                "tags",
                vec![
                    format!("entity_type:{}", entity.entity_type),
                    format!("entity_name:{}", entity.name),
                ],
            )?;
            dict.set_item("confidence", 0.85)?;
            dict.set_item("embedding_key", entity.embedding_key())?;
            // Store entity attributes as a nested dict
            let attrs = pyo3::types::PyDict::new(py);
            for (k, v) in &entity.attributes {
                attrs.set_item(k, v)?;
            }
            dict.set_item("entity_attributes", attrs)?;
            dict.set_item("entity_name", &entity.name)?;
            dict.set_item("entity_type", &entity.entity_type)?;
            results.append(dict)?;
        }
        // Also include user AND assistant turns for episodic storage
        for line in conversation.lines() {
            let trimmed = line.trim();
            let (content, role_tag) = if let Some(rest) = trimmed
                .strip_prefix("User:")
                .or_else(|| trimmed.strip_prefix("user:"))
            {
                (rest.trim(), "turn:user")
            } else if let Some(rest) = trimmed
                .strip_prefix("Assistant:")
                .or_else(|| trimmed.strip_prefix("assistant:"))
            {
                (rest.trim(), "turn:assistant")
            } else {
                continue;
            };
            if content.len() > 15 {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("content", content)?;
                dict.set_item("memory_type", "episodic")?;
                let tags: Vec<String> = vec!["turn".to_string(), role_tag.to_string()];
                dict.set_item("tags", tags)?;
                dict.set_item("confidence", 0.8)?;
                dict.set_item("embedding_key", content)?;
                results.append(dict)?;
            }
        }
        Ok(results.into())
    }

    /// Store pre-extracted memories (from extract()) into the database.
    /// Uses batch embedding (1 API call for all memories) for speed.
    #[pyo3(signature = (memories, agent_id=None))]
    fn store_extracted(
        &self,
        memories: Vec<Py<pyo3::types::PyDict>>,
        agent_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let debug = std::env::var("MENTEDB_DEBUG").is_ok();

        let aid = match agent_id {
            Some(s) => parse_agent_id(s)?,
            None => AgentId::nil(),
        };

        // Phase 1: Parse all dicts and collect embed keys
        struct ParsedMemory {
            content: String,
            memory_type: String,
            tags: Vec<String>,
            confidence: f32,
            embed_key: String,
            // Optional timestamp override (microseconds since epoch)
            created_at: Option<u64>,
            // Entity-specific fields (None for regular memories)
            entity_name: Option<String>,
            entity_type: Option<String>,
            entity_attributes: Option<std::collections::HashMap<String, String>>,
        }
        let mut parsed = Vec::with_capacity(memories.len());

        Python::attach(|py| {
            for mem_ref in &memories {
                let mem_dict = mem_ref.bind(py);
                let content: String = mem_dict
                    .get_item("content")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                let memory_type: String = mem_dict
                    .get_item("memory_type")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_else(|| "semantic".to_string());
                let mut tags: Vec<String> = mem_dict
                    .get_item("tags")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                // Parse context categories and merge as context: tags
                let context: Vec<String> = mem_dict
                    .get_item("context")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                for ctx in &context {
                    let ctx_tag = format!("context:{}", ctx.to_lowercase().replace(' ', "_"));
                    if !tags.contains(&ctx_tag) {
                        tags.push(ctx_tag);
                    }
                }
                let confidence: f32 = mem_dict
                    .get_item("confidence")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(0.5);
                let embed_key: String = mem_dict
                    .get_item("embedding_key")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_else(|| content.clone());

                // Parse entity-specific fields if present
                let entity_name: Option<String> = mem_dict
                    .get_item("entity_name")?
                    .map(|v| v.extract())
                    .transpose()?;
                let entity_type: Option<String> = mem_dict
                    .get_item("entity_type")?
                    .map(|v| v.extract())
                    .transpose()?;
                let entity_attributes: Option<std::collections::HashMap<String, String>> = mem_dict
                    .get_item("entity_attributes")?
                    .map(|v| v.extract())
                    .transpose()?;

                // Optional timestamp override (microseconds since epoch)
                let created_at: Option<u64> = mem_dict
                    .get_item("created_at")?
                    .and_then(|v| v.extract().ok());

                parsed.push(ParsedMemory {
                    content,
                    memory_type,
                    tags,
                    confidence,
                    embed_key,
                    created_at,
                    entity_name,
                    entity_type,
                    entity_attributes,
                });
            }
            Ok::<_, PyErr>(())
        })?;

        if parsed.is_empty() {
            return Python::attach(|py| {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("stored_ids", Vec::<String>::new())?;
                Ok(dict.into())
            });
        }

        // Phase 1.5: Enrich embed keys with entity categories for semantic discoverability.
        // Build entity name → categories map from entity entries in this batch.
        {
            let mut entity_cats: std::collections::HashMap<String, Vec<String>> =
                std::collections::HashMap::new();
            for mem in &parsed {
                if let (Some(name), Some(attrs)) = (&mem.entity_name, &mem.entity_attributes)
                    && let Some(cat) = attrs.get("category")
                {
                    let cats: Vec<String> = cat
                        .split(',')
                        .map(|c| c.trim().to_lowercase().replace('_', " "))
                        .filter(|c| !c.is_empty())
                        .collect();
                    if !cats.is_empty() {
                        entity_cats.insert(name.to_lowercase(), cats);
                    }
                }
            }
            // For entity entries, ensure their embed_key includes categories
            if !entity_cats.is_empty() {
                for mem in &mut parsed {
                    if let Some(ref name) = mem.entity_name
                        && let Some(cats) = entity_cats.get(&name.to_lowercase())
                        && !mem.embed_key.contains("[categories:")
                    {
                        mem.embed_key
                            .push_str(&format!(" [categories: {}]", cats.join(", ")));
                    }
                }
            }
        }

        // Phase 2: Batch embed in chunks (OpenAI has payload limits)
        let embed_start = std::time::Instant::now();
        let embed_keys: Vec<&str> = parsed.iter().map(|p| p.embed_key.as_str()).collect();
        let embeddings = if let Some(ref embedder) = self.embedder {
            let mut all_embs = Vec::with_capacity(embed_keys.len());
            for chunk in embed_keys.chunks(100) {
                let mut batch = embedder.embed_batch(chunk).map_err(to_pyerr)?;
                all_embs.append(&mut batch);
            }
            all_embs
        } else {
            embed_keys.iter().map(|k| hash_embedding(k, 384)).collect()
        };
        let embed_ms = embed_start.elapsed().as_millis();

        // Phase 3: Store all memories with pre-computed embeddings.
        // Entity memories get attributes populated and graph edges created.
        // Entity resolution: merge attributes into existing entity if name+type match.
        let mut stored_ids = Vec::with_capacity(parsed.len());
        let mut entity_ids: Vec<(String, String, MemoryId)> = Vec::new(); // (name, type, id)

        // Build an index of existing entity nodes for resolution (only if batch has entities)
        let has_entities = parsed.iter().any(|m| m.entity_name.is_some());
        let mut existing_entities: std::collections::HashMap<String, MemoryId> =
            std::collections::HashMap::new();
        if has_entities {
            for mid in db.memory_ids() {
                if let Ok(node) = db.get_memory(mid)
                    && node.tags.iter().any(|t| t.starts_with("entity_name:"))
                {
                    let key = node
                        .tags
                        .iter()
                        .filter(|t| t.starts_with("entity_name:") || t.starts_with("entity_type:"))
                        .map(|t| t.to_lowercase())
                        .collect::<Vec<_>>()
                        .join("|");
                    existing_entities.insert(key, mid);
                }
            }
        }

        // Separate batch-storable nodes from entity-resolution nodes
        struct PendingNode {
            node: MemoryNode,
            entity_name: Option<String>,
            entity_type: Option<String>,
        }
        let mut batch_nodes: Vec<PendingNode> = Vec::with_capacity(parsed.len());

        for (mem, emb) in parsed.into_iter().zip(embeddings.into_iter()) {
            let is_entity = mem.entity_name.is_some() && mem.entity_attributes.is_some();

            // Entity resolution: check if this entity already exists
            if is_entity {
                let entity_key = [
                    format!(
                        "entity_name:{}",
                        mem.entity_name.as_ref().unwrap().to_lowercase()
                    ),
                    format!(
                        "entity_type:{}",
                        mem.entity_type
                            .as_ref()
                            .unwrap_or(&"unknown".to_string())
                            .to_lowercase()
                    ),
                ]
                .join("|");

                if let Some(&existing_id) = existing_entities.get(&entity_key) {
                    // Merge attributes into existing entity
                    if let Ok(mut existing_node) = db.get_memory(existing_id) {
                        if let Some(ref attrs) = mem.entity_attributes {
                            for (k, v) in attrs {
                                existing_node.attributes.insert(
                                    k.clone(),
                                    mentedb_core::memory::AttributeValue::String(v.clone()),
                                );
                            }
                        }
                        let _ = db.store(existing_node);
                        stored_ids.push(existing_id.to_string());
                        entity_ids.push((
                            mem.entity_name.unwrap_or_default(),
                            mem.entity_type.unwrap_or_default(),
                            existing_id,
                        ));
                        continue;
                    }
                }
            }

            let mt = map_extraction_type_to_memory_type(&mem.memory_type);
            let mut node = MemoryNode::new(aid, mt, mem.content, emb);
            node.tags = mem.tags;
            node.salience = mem.confidence;
            node.confidence = mem.confidence;
            // Override timestamp if caller provided one (e.g., session date)
            if let Some(ts) = mem.created_at {
                node.created_at = ts;
                node.accessed_at = ts;
            } else {
                // Fallback: derive timestamp from date: tag if present
                for tag in &node.tags {
                    if let Some(date_str) = tag.strip_prefix("date:") {
                        // Parse "YYYY/MM/DD" or "YYYY/MM/DD (Day) HH:MM" format
                        let parts: Vec<&str> = date_str.split('/').collect();
                        if parts.len() >= 3
                            && let (Ok(y), Ok(m), Ok(d)) = (
                                parts[0].parse::<i64>(),
                                parts[1].parse::<i64>(),
                                parts[2]
                                    .split_whitespace()
                                    .next()
                                    .unwrap_or("1")
                                    .split('(')
                                    .next()
                                    .unwrap_or("1")
                                    .trim()
                                    .parse::<i64>(),
                            )
                        {
                            // Approximate: days since epoch * microseconds per day
                            let days = (y - 1970) * 365
                                + (y - 1969) / 4
                                + match m {
                                    1 => 0,
                                    2 => 31,
                                    3 => 59,
                                    4 => 90,
                                    5 => 120,
                                    6 => 151,
                                    7 => 181,
                                    8 => 212,
                                    9 => 243,
                                    10 => 273,
                                    11 => 304,
                                    12 => 334,
                                    _ => 0,
                                }
                                + d
                                - 1;
                            let ts = (days as u64) * 86_400_000_000;
                            node.created_at = ts;
                            node.accessed_at = ts;
                        }
                        break;
                    }
                }
            }

            // If this is an entity, populate its attributes
            if let Some(ref attrs) = mem.entity_attributes {
                for (k, v) in attrs {
                    node.attributes.insert(
                        k.clone(),
                        mentedb_core::memory::AttributeValue::String(v.clone()),
                    );
                }
                if let Some(ref name) = mem.entity_name {
                    node.attributes.insert(
                        "entity_name".to_string(),
                        mentedb_core::memory::AttributeValue::String(name.clone()),
                    );
                }
                if let Some(ref etype) = mem.entity_type {
                    node.attributes.insert(
                        "entity_type".to_string(),
                        mentedb_core::memory::AttributeValue::String(etype.clone()),
                    );
                }
            }

            let _id = node.id;
            batch_nodes.push(PendingNode {
                node,
                entity_name: mem.entity_name,
                entity_type: mem.entity_type,
            });
        }

        // Batch store all collected nodes in a single transaction
        let store_start = std::time::Instant::now();
        {
            let nodes_vec: Vec<MemoryNode> = batch_nodes.iter().map(|p| p.node.clone()).collect();
            db.store_batch(nodes_vec).map_err(to_pyerr)?;
        }
        let store_ms = store_start.elapsed().as_millis();

        if debug {
            eprintln!(
                "[store_extracted] embed={}ms store={}ms count={}",
                embed_ms,
                store_ms,
                batch_nodes.len()
            );
        }

        // Update tracking structures after batch store
        for pending in &batch_nodes {
            let id = pending.node.id;
            stored_ids.push(id.to_string());
            if let (Some(name), Some(etype)) =
                (pending.entity_name.as_ref(), pending.entity_type.as_ref())
            {
                existing_entities.insert(
                    [
                        format!("entity_name:{}", name.to_lowercase()),
                        format!("entity_type:{}", etype.to_lowercase()),
                    ]
                    .join("|"),
                    id,
                );
                entity_ids.push((name.clone(), etype.clone(), id));
            }
        }

        // Phase 4: Create PartOf edges linking regular memories to their entities.
        // For each entity, link all memories that mention it.
        // Also propagate entity categories as context tags to linked facts,
        // enabling direct tag-based retrieval (e.g., context:health_device).
        // Use the entity's "relationship" attribute as the edge label.

        // Pre-load entity categories for tag propagation
        let mut entity_categories: std::collections::HashMap<MemoryId, Vec<String>> =
            std::collections::HashMap::new();
        for (_name, _etype, entity_id) in &entity_ids {
            if let Ok(node) = db.get_memory(*entity_id)
                && let Some(mentedb_core::memory::AttributeValue::String(cat)) =
                    node.attributes.get("category")
            {
                let cats: Vec<String> = cat
                    .split(',')
                    .map(|s| s.trim().to_lowercase().replace(' ', "_"))
                    .filter(|s| !s.is_empty())
                    .collect();
                entity_categories.insert(*entity_id, cats);
            }
        }

        for (entity_name, _etype, entity_id) in &entity_ids {
            let entity_name_lower = entity_name.to_lowercase();
            // Build name variants for flexible matching:
            // "Phonak BTE hearing aids" → also try "hearing aids", individual significant words
            let name_words: Vec<&str> = entity_name_lower.split_whitespace().collect();
            let mut match_patterns: Vec<String> = vec![entity_name_lower.clone()];
            // Add last N words as a pattern (e.g., "hearing aids" from "Phonak BTE hearing aids")
            if name_words.len() > 2 {
                for start in 1..name_words.len().saturating_sub(1) {
                    match_patterns.push(name_words[start..].join(" "));
                }
            }

            let edge_label = db.get_memory(*entity_id).ok().and_then(|node| {
                node.attributes.get("relationship").and_then(|v| match v {
                    mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                    _ => None,
                })
            });
            let cats = entity_categories
                .get(entity_id)
                .cloned()
                .unwrap_or_default();

            for sid in &stored_ids {
                let mem_id = parse_memory_id(sid)?;
                if mem_id == *entity_id {
                    continue;
                }
                if let Ok(mut mem_node) = db.get_memory(mem_id) {
                    // Skip other entity nodes
                    if mem_node.tags.iter().any(|t| t.starts_with("entity_name:")) {
                        continue;
                    }

                    let content_lower = mem_node.content.to_lowercase();
                    let mentions = match_patterns
                        .iter()
                        .any(|p| content_lower.contains(p.as_str()));
                    if mentions {
                        let edge = MemoryEdge {
                            source: mem_id,
                            target: *entity_id,
                            edge_type: EdgeType::PartOf,
                            weight: 0.8,
                            created_at: now_us(),
                            valid_from: None,
                            valid_until: None,
                            label: edge_label.clone(),
                        };
                        let _ = db.relate(edge);

                        // Propagate entity categories as context tags
                        let mut tags_changed = false;
                        for cat in &cats {
                            let ctx_tag = format!("context:{}", cat);
                            if !mem_node.tags.contains(&ctx_tag) {
                                mem_node.tags.push(ctx_tag);
                                tags_changed = true;
                            }
                        }
                        if tags_changed {
                            let _ = db.store(mem_node);
                        }
                    }
                }
            }
        }

        // Phase 5: Create entity-to-entity edges for entities sharing a category.
        // This creates the associative connections that make the graph mind-like.
        // Categories can be comma-separated (e.g., "health_device, wearable, fitness_tracker")
        // so we split and index each category individually.
        {
            // Build category → entity_id index (split comma-separated categories)
            let mut category_index: std::collections::HashMap<String, Vec<MemoryId>> =
                std::collections::HashMap::new();
            for (_name, _etype, eid) in &entity_ids {
                if let Ok(node) = db.get_memory(*eid)
                    && let Some(mentedb_core::memory::AttributeValue::String(cat)) =
                        node.attributes.get("category")
                {
                    for single_cat in cat.split(',') {
                        let trimmed = single_cat.trim().to_lowercase();
                        if !trimmed.is_empty() {
                            category_index.entry(trimmed).or_default().push(*eid);
                        }
                    }
                }
            }
            // Connect entities within the same category
            for (category, ids) in &category_index {
                if ids.len() < 2 {
                    continue;
                }
                let label = format!("same_category:{}", category);
                for i in 0..ids.len() {
                    for j in (i + 1)..ids.len() {
                        let edge = MemoryEdge {
                            source: ids[i],
                            target: ids[j],
                            edge_type: EdgeType::Related,
                            weight: 0.7,
                            created_at: now_us(),
                            valid_from: None,
                            valid_until: None,
                            label: Some(label.clone()),
                        };
                        let _ = db.relate(edge);
                    }
                }
                if debug {
                    eprintln!(
                        "[store_extracted] Connected {} entities in category '{}'",
                        ids.len(),
                        category
                    );
                }
            }
        }

        Python::attach(|py| {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("stored_ids", stored_ids)?;
            Ok(dict.into())
        })
    }

    /// Run consolidation: gist extraction for entities with many connected memories.
    /// Creates Derived summary nodes linked to entities via Derived edges.
    fn consolidate(&self, min_memories: usize) -> PyResult<Vec<String>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let debug = std::env::var("MENTEDB_DEBUG").is_ok();
        let rt =
            tokio::runtime::Runtime::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        // Set up LLM provider for gist generation
        let config = build_extraction_config_from_env(None)?;
        let http_provider =
            mentedb_extraction::provider::HttpExtractionProvider::new(config.clone())
                .map_err(to_pyerr)?;

        let min_memories = if min_memories == 0 { 5 } else { min_memories };
        let mut gist_ids = Vec::new();

        // Find all entity nodes by scanning graph node IDs
        let all_node_ids: Vec<MemoryId> = db.graph().graph().node_ids().to_vec();
        let entity_nodes: Vec<MemoryNode> = all_node_ids
            .iter()
            .filter_map(|id| db.get_memory(*id).ok())
            .filter(|m| m.tags.iter().any(|t| t.starts_with("entity_name:")))
            .filter(|m| !m.tags.iter().any(|t| t == "gist"))
            .collect();

        if debug {
            eprintln!("[consolidate] Found {} entity nodes", entity_nodes.len());
        }

        for entity in &entity_nodes {
            let entity_name = entity
                .attributes
                .get("entity_name")
                .and_then(|v| match v {
                    mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();

            // Get connected memories via PartOf edges
            let (neighbor_ids, _edges) = db.graph().get_context_subgraph(entity.id, 1);
            let connected_memories: Vec<String> = neighbor_ids
                .iter()
                .filter(|nid| **nid != entity.id)
                .filter_map(|nid| db.get_memory(*nid).ok())
                .filter(|m| !m.tags.iter().any(|t| t.starts_with("entity_name:")))
                .map(|m| m.content.clone())
                .collect();

            if connected_memories.len() < min_memories {
                continue;
            }

            // Check if gist already exists for this entity
            let has_gist = neighbor_ids.iter().any(|nid| {
                db.get_memory(*nid)
                    .ok()
                    .map(|m| m.tags.iter().any(|t| t == "gist"))
                    .unwrap_or(false)
            });
            if has_gist {
                continue;
            }

            if debug {
                eprintln!(
                    "[consolidate] Creating gist for '{}' ({} memories)",
                    entity_name,
                    connected_memories.len()
                );
            }

            let gist_prompt = format!(
                "Summarize everything known about '{}' based on these memories. Be factual and complete. \
                 Include all specific details (names, dates, amounts, relationships).\n\n{}",
                entity_name,
                connected_memories
                    .iter()
                    .enumerate()
                    .map(|(i, c)| format!("[{}] {}", i, c))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            let gist_system = "You create factual summaries from memory evidence. Be comprehensive — include every detail. One to three sentences.";

            match rt.block_on(http_provider.call_text_with_retry(&gist_prompt, gist_system)) {
                Ok(gist_text) => {
                    let gist_content = gist_text.trim().to_string();
                    if debug {
                        eprintln!(
                            "[consolidate] Gist: {}",
                            &gist_content[..gist_content
                                .floor_char_boundary(std::cmp::min(gist_content.len(), 100))]
                        );
                    }

                    let gist_emb = if let Some(ref embedder) = self.embedder {
                        embedder.embed(&gist_content).map_err(to_pyerr)?
                    } else {
                        hash_embedding(&gist_content, 384)
                    };

                    let mut gist_node = MemoryNode::new(
                        entity.agent_id,
                        MemoryType::Semantic,
                        gist_content,
                        gist_emb,
                    );
                    gist_node.tags = vec![
                        "gist".to_string(),
                        format!("gist_for:{}", entity_name.to_lowercase()),
                    ];
                    gist_node.confidence = 0.9;
                    let gist_id = gist_node.id;
                    db.store(gist_node).map_err(to_pyerr)?;

                    // Link gist → entity via Derived edge
                    let edge = MemoryEdge {
                        source: gist_id,
                        target: entity.id,
                        edge_type: EdgeType::Derived,
                        weight: 0.9,
                        created_at: now_us(),
                        valid_from: None,
                        valid_until: None,
                        label: Some("gist_summary".to_string()),
                    };
                    let _ = db.relate(edge);
                    gist_ids.push(gist_id.to_string());
                }
                Err(e) => {
                    if debug {
                        eprintln!("[consolidate] LLM call failed for '{}': {e}", entity_name);
                    }
                }
            }
        }

        if debug {
            eprintln!("[consolidate] Created {} gist nodes", gist_ids.len());
        }
        Ok(gist_ids)
    }

    /// State resolution: for entities with conflicting edge labels, keep latest and mark older edges.
    /// E.g., if user moved from NYC to SF, the "lives_in:NYC" edge gets valid_until set.
    fn resolve_states(&self) -> PyResult<usize> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let debug = std::env::var("MENTEDB_DEBUG").is_ok();
        let mut resolved_count = 0usize;

        let all_node_ids: Vec<MemoryId> = db.graph().graph().node_ids().to_vec();
        let entity_nodes: Vec<MemoryNode> = all_node_ids
            .iter()
            .filter_map(|id| db.get_memory(*id).ok())
            .filter(|m| m.tags.iter().any(|t| t.starts_with("entity_name:")))
            .collect();

        for entity in &entity_nodes {
            // Get all outgoing edges from this entity
            let outgoing = db.graph().graph().outgoing(entity.id);

            // Group edges by their relationship label prefix (e.g., "lives_in", "works_at")
            let mut label_groups: std::collections::HashMap<String, Vec<(MemoryId, u64, f32)>> =
                std::collections::HashMap::new();
            for (target_id, data) in &outgoing {
                if let Some(ref label) = data.label {
                    // Extract relationship type (before the colon or full label)
                    let rel_type = if let Some(pos) = label.find(':') {
                        &label[..pos]
                    } else {
                        label.as_str()
                    };
                    // Only resolve state-like relationships
                    let stateful = matches!(
                        rel_type,
                        "lives_in"
                            | "works_at"
                            | "has_role"
                            | "married_to"
                            | "dating"
                            | "owns"
                            | "uses"
                            | "drives"
                            | "studies_at"
                            | "located_in"
                            | "employed_by"
                            | "salary"
                            | "title"
                            | "status"
                    );
                    if stateful {
                        label_groups.entry(rel_type.to_string()).or_default().push((
                            *target_id,
                            data.created_at,
                            data.weight,
                        ));
                    }
                }
            }

            // For each relationship type with multiple edges, keep latest
            for (rel_type, mut edges) in label_groups {
                if edges.len() < 2 {
                    continue;
                }
                edges.sort_by(|a, b| b.1.cmp(&a.1)); // Sort by created_at descending
                let latest_time = edges[0].1;

                // Mark all but the latest with valid_until
                for &(target_id, created_at, _weight) in &edges[1..] {
                    // Create a superseding edge with valid_until set
                    let superseded = MemoryEdge {
                        source: entity.id,
                        target: target_id,
                        edge_type: EdgeType::PartOf,
                        weight: 0.1, // Downweight superseded edges
                        created_at,
                        valid_from: None,
                        valid_until: Some(latest_time),
                        label: Some(format!("{}:superseded", rel_type)),
                    };
                    let _ = db.relate(superseded);
                    resolved_count += 1;
                    if debug {
                        let entity_name = entity
                            .attributes
                            .get("entity_name")
                            .and_then(|v| match v {
                                mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                                _ => None,
                            })
                            .unwrap_or_default();
                        eprintln!(
                            "[resolve_states] Superseded '{}' edge for '{}'",
                            rel_type, entity_name
                        );
                    }
                }
            }
        }

        if debug {
            eprintln!(
                "[resolve_states] Resolved {} conflicting states",
                resolved_count
            );
        }
        Ok(resolved_count)
    }

    /// Embedding-based entity resolution: merge near-duplicate entities.
    /// Cosine >0.85 auto-merge, 0.7-0.85 merge if same entity_type, <0.7 keep separate.
    fn resolve_entities(&self) -> PyResult<usize> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let debug = std::env::var("MENTEDB_DEBUG").is_ok();
        let mut merge_count = 0usize;

        let all_node_ids: Vec<MemoryId> = db.graph().graph().node_ids().to_vec();
        let entity_nodes: Vec<MemoryNode> = all_node_ids
            .iter()
            .filter_map(|id| db.get_memory(*id).ok())
            .filter(|m| m.tags.iter().any(|t| t.starts_with("entity_name:")))
            .collect();

        if entity_nodes.len() < 2 {
            return Ok(0);
        }

        // Build list of (id, name, type, embedding)
        let entities: Vec<(MemoryId, String, String, Vec<f32>)> = entity_nodes
            .iter()
            .map(|m| {
                let name = m
                    .attributes
                    .get("entity_name")
                    .and_then(|v| match v {
                        mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let etype = m
                    .attributes
                    .get("entity_type")
                    .and_then(|v| match v {
                        mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                (m.id, name, etype, m.embedding.clone())
            })
            .collect();

        let mut merged_into: std::collections::HashMap<MemoryId, MemoryId> =
            std::collections::HashMap::new();

        for i in 0..entities.len() {
            if merged_into.contains_key(&entities[i].0) {
                continue;
            }
            for j in (i + 1)..entities.len() {
                if merged_into.contains_key(&entities[j].0) {
                    continue;
                }

                let sim = cosine_similarity(&entities[i].3, &entities[j].3);
                let should_merge =
                    sim > 0.85 || (sim > 0.7 && entities[i].2.eq_ignore_ascii_case(&entities[j].2));

                if should_merge {
                    // Merge j into i: redirect j's edges to i
                    let j_outgoing = db.graph().graph().outgoing(entities[j].0);
                    for (target, data) in j_outgoing {
                        if target == entities[i].0 {
                            continue;
                        }
                        let edge = MemoryEdge {
                            source: entities[i].0,
                            target,
                            edge_type: data.edge_type,
                            weight: data.weight,
                            created_at: data.created_at,
                            valid_from: data.valid_from,
                            valid_until: data.valid_until,
                            label: data.label.clone(),
                        };
                        let _ = db.relate(edge);
                    }
                    let j_incoming = db.graph().graph().incoming(entities[j].0);
                    for (source, data) in j_incoming {
                        if source == entities[i].0 {
                            continue;
                        }
                        let edge = MemoryEdge {
                            source,
                            target: entities[i].0,
                            edge_type: data.edge_type,
                            weight: data.weight,
                            created_at: data.created_at,
                            valid_from: data.valid_from,
                            valid_until: data.valid_until,
                            label: data.label.clone(),
                        };
                        let _ = db.relate(edge);
                    }

                    // Mark merged entity with tag
                    merged_into.insert(entities[j].0, entities[i].0);
                    merge_count += 1;

                    if debug {
                        eprintln!(
                            "[resolve_entities] Merged '{}' into '{}' (sim={:.3})",
                            entities[j].1, entities[i].1, sim
                        );
                    }
                }
            }
        }

        if debug {
            eprintln!(
                "[resolve_entities] Merged {} duplicate entities",
                merge_count
            );
        }
        Ok(merge_count)
    }

    /// Generate community summaries for clusters of related entities.
    /// Groups entities by shared categories, creates a summary node per cluster.
    /// These summaries are searchable at a higher level of abstraction.
    fn build_communities(&self) -> PyResult<Vec<String>> {
        // Allow skipping via env var for benchmarking
        if std::env::var("MENTEDB_SKIP_COMMUNITIES").is_ok() {
            return Ok(vec![]);
        }
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let debug = std::env::var("MENTEDB_DEBUG").is_ok();
        let rt =
            tokio::runtime::Runtime::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let config = build_extraction_config_from_env(None)?;
        let http_provider =
            mentedb_extraction::provider::HttpExtractionProvider::new(config.clone())
                .map_err(to_pyerr)?;

        // Build category → entity list index
        let all_node_ids: Vec<MemoryId> = db.graph().graph().node_ids().to_vec();
        let mut category_entities: std::collections::HashMap<
            String,
            Vec<(String, String, String)>,
        > = std::collections::HashMap::new();

        for nid in &all_node_ids {
            if let Ok(node) = db.get_memory(*nid) {
                if !node.tags.iter().any(|t| t.starts_with("entity_name:")) {
                    continue;
                }
                if node.tags.iter().any(|t| t == "community_summary") {
                    continue;
                }

                let name = node
                    .attributes
                    .get("entity_name")
                    .and_then(|v| match v {
                        mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let relationship = node
                    .attributes
                    .get("relationship")
                    .and_then(|v| match v {
                        mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "unknown".to_string());
                let etype = node
                    .attributes
                    .get("entity_type")
                    .and_then(|v| match v {
                        mentedb_core::memory::AttributeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();

                if let Some(mentedb_core::memory::AttributeValue::String(cat)) =
                    node.attributes.get("category")
                {
                    for single_cat in cat.split(',') {
                        let trimmed = single_cat.trim().to_lowercase();
                        if !trimmed.is_empty() {
                            category_entities.entry(trimmed).or_default().push((
                                name.clone(),
                                relationship.clone(),
                                etype.clone(),
                            ));
                        }
                    }
                }
            }
        }

        let mut community_ids = Vec::new();

        for (category, entities) in &category_entities {
            if entities.len() < 2 {
                continue;
            }

            // Check if community summary already exists for this category
            let community_tag = format!("community:{}", category);
            let already_exists = all_node_ids.iter().any(|nid| {
                db.get_memory(*nid)
                    .ok()
                    .map(|m| m.tags.iter().any(|t| t == &community_tag))
                    .unwrap_or(false)
            });
            if already_exists {
                continue;
            }

            let entity_list = entities
                .iter()
                .map(|(name, rel, etype)| {
                    format!("- {} ({}) — user relationship: {}", name, etype, rel)
                })
                .collect::<Vec<_>>()
                .join("\n");
            let readable_cat = category.replace('_', " ");

            let prompt = format!(
                "Create a brief summary of the user's {} based on these entities:\n{}\n\n\
                 Write 1-2 sentences listing ALL items and the user's relationship to each. \
                 Be specific — include every entity name. This summary should be findable \
                 when someone searches for '{}'.",
                readable_cat, entity_list, readable_cat
            );
            let system =
                "You create concise factual summaries. List every item mentioned. Be complete.";

            match rt.block_on(http_provider.call_text_with_retry(&prompt, system)) {
                Ok(summary) => {
                    let summary_text = summary.trim().to_string();
                    if debug {
                        eprintln!(
                            "[community] {}: {}",
                            category,
                            &summary_text[..summary_text
                                .floor_char_boundary(std::cmp::min(summary_text.len(), 120))]
                        );
                    }

                    let emb = if let Some(ref embedder) = self.embedder {
                        embedder.embed(&summary_text).map_err(to_pyerr)?
                    } else {
                        hash_embedding(&summary_text, 384)
                    };

                    let mut node =
                        MemoryNode::new(AgentId::nil(), MemoryType::Semantic, summary_text, emb);
                    node.tags = vec!["community_summary".to_string(), community_tag];
                    node.confidence = 0.95;
                    let node_id = node.id;
                    db.store(node).map_err(to_pyerr)?;
                    community_ids.push(node_id.to_string());
                }
                Err(e) => {
                    if debug {
                        eprintln!("[community] LLM failed for '{}': {e}", category);
                    }
                }
            }
        }

        if debug {
            eprintln!(
                "[community] Created {} community summaries",
                community_ids.len()
            );
        }
        Ok(community_ids)
    }

    /// Process a conversation turn through the full cognitive pipeline.
    ///
    /// Returns a dict with: context, stored_ids, episodic_id, pain_warnings,
    /// cache_hit, inference_actions, detected_actions, proactive_recalls,
    /// correction_id, sentiment, phantom_count, contradiction_count,
    /// predicted_topics, facts_extracted, edges_created.
    #[pyo3(signature = (user_message, assistant_response=None, turn_id=0, project_context=None, agent_id=None, session_id=None, user_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn process_turn(
        &self,
        py: Python<'_>,
        user_message: &str,
        assistant_response: Option<String>,
        turn_id: u64,
        project_context: Option<String>,
        agent_id: Option<&str>,
        session_id: Option<String>,
        user_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;

        let aid = match agent_id {
            Some(s) => Some(parse_uuid(s)?),
            None => None,
        };

        // Orthogonal user owner axis; defaults to None (nil / global user) so
        // existing callers that pass only agent_id are unaffected.
        let uid = match user_id {
            Some(s) => Some(parse_uuid(s)?),
            None => None,
        };

        let input = ProcessTurnInput {
            user_message: user_message.to_string(),
            assistant_response,
            turn_id,
            project_context,
            agent_id: aid,
            user_id: uid,
            session_id,
        };

        let mut delta = self
            .delta_tracker
            .lock()
            .map_err(|e| PyRuntimeError::new_err(format!("lock poisoned: {e}")))?;

        let result = db.process_turn(&input, &mut delta).map_err(to_pyerr)?;

        let dict = pyo3::types::PyDict::new(py);
        let context_list: Vec<Py<PyAny>> = result
            .context
            .iter()
            .map(|sm| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("id", sm.memory.id.to_string()).unwrap();
                d.set_item("content", &sm.memory.content).unwrap();
                d.set_item("score", sm.score).unwrap();
                d.into_any().unbind()
            })
            .collect();
        dict.set_item("context", context_list)?;
        dict.set_item(
            "stored_ids",
            result
                .stored_ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("episodic_id", result.episodic_id.map(|id| id.to_string()))?;
        let pain_list: Vec<Py<PyAny>> = result
            .pain_warnings
            .iter()
            .map(|pw| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("signal_id", pw.signal_id.to_string()).unwrap();
                d.set_item("intensity", pw.intensity).unwrap();
                d.set_item("description", &pw.description).unwrap();
                d.into_any().unbind()
            })
            .collect();
        dict.set_item("pain_warnings", pain_list)?;
        dict.set_item("cache_hit", result.cache_hit)?;
        dict.set_item("inference_actions", result.inference_actions)?;
        let actions_list: Vec<Py<PyAny>> = result
            .detected_actions
            .iter()
            .map(|a| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("action_type", &a.action_type).unwrap();
                d.set_item("detail", &a.detail).unwrap();
                d.into_any().unbind()
            })
            .collect();
        dict.set_item("detected_actions", actions_list)?;
        let recalls_list: Vec<Py<PyAny>> = result
            .proactive_recalls
            .iter()
            .map(|pr| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("memory_id", pr.memory_id.to_string()).unwrap();
                d.set_item("content", &pr.content).unwrap();
                d.set_item("relevance", pr.relevance).unwrap();
                d.set_item("action_type", &pr.action_type).unwrap();
                d.into_any().unbind()
            })
            .collect();
        dict.set_item("proactive_recalls", recalls_list)?;
        dict.set_item(
            "correction_id",
            result.correction_id.map(|id| id.to_string()),
        )?;
        dict.set_item("sentiment", result.sentiment)?;
        dict.set_item("phantom_count", result.phantom_count)?;
        dict.set_item("contradiction_count", result.contradiction_count)?;
        dict.set_item("predicted_topics", result.predicted_topics)?;
        dict.set_item("facts_extracted", result.facts_extracted)?;
        dict.set_item("edges_created", result.edges_created)?;
        dict.set_item(
            "delta_added",
            result
                .delta_added
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "delta_removed",
            result
                .delta_removed
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("enrichment_pending", result.enrichment_pending)?;

        Ok(dict.into_any().unbind())
    }

    /// Flush and close the database.
    fn close(&mut self) -> PyResult<()> {
        if let Some(db) = self.db.take() {
            db.close().map_err(to_pyerr)?;
        }
        Ok(())
    }

    /// Rebuild all indexes from storage. Use after index corruption.
    fn rebuild_indexes(&self) -> PyResult<usize> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        db.rebuild_indexes().map_err(to_pyerr)
    }

    /// Give long memories that lack them the vectors of their passages, so a
    /// fact late in a long text is found by its meaning. Costs embedding
    /// calls. Returns how many memories were changed.
    fn add_missing_passages(&self) -> PyResult<usize> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        db.add_missing_passages(&db.memory_ids()).map_err(to_pyerr)
    }

    /// Check if enrichment is pending.
    fn needs_enrichment(&self) -> PyResult<bool> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        Ok(db.needs_enrichment())
    }

    /// Get the turn ID of the last completed enrichment.
    fn last_enrichment_turn(&self) -> PyResult<u64> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        Ok(db.last_enrichment_turn())
    }

    /// Manually request enrichment on the next check.
    fn request_enrichment(&self) -> PyResult<()> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        db.request_enrichment();
        Ok(())
    }

    /// Get episodic memories that need enrichment.
    fn enrichment_candidates(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let candidates = db.all_enrichment_candidates();
        let result: Vec<Py<PyAny>> = candidates
            .iter()
            .map(|m| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("id", m.id.to_string()).unwrap();
                d.set_item("content", &m.content).unwrap();
                d.set_item("memory_type", format!("{:?}", m.memory_type))
                    .unwrap();
                d.set_item("created_at", m.created_at).unwrap();
                d.into_any().unbind()
            })
            .collect();
        Ok(result)
    }

    /// Mark enrichment as complete at the given turn.
    fn mark_enrichment_complete(&self, turn_id: u64) -> PyResult<()> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        db.mark_enrichment_complete(turn_id);
        Ok(())
    }

    /// Link entities across sessions by name + embedding similarity.
    ///
    /// Returns a dict with `linked`, `ambiguous`, and `edges_created` counts.
    fn link_entities(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let result = db.link_entities().map_err(to_pyerr)?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("linked", result.linked).unwrap();
        d.set_item("ambiguous", result.ambiguous).unwrap();
        d.set_item("edges_created", result.edges_created).unwrap();
        Ok(d.into_any().unbind())
    }

    /// Get all entity memory nodes (memories tagged with `entity:{name}`).
    fn entity_memories(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let entities = db.entity_memories();
        let result: Vec<Py<PyAny>> = entities
            .iter()
            .map(|m| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("id", m.id.to_string()).unwrap();
                d.set_item("content", &m.content).unwrap();
                d.set_item("memory_type", format!("{:?}", m.memory_type))
                    .unwrap();
                d.set_item("tags", &m.tags).unwrap();
                d.set_item("created_at", m.created_at).unwrap();
                d.into_any().unbind()
            })
            .collect();
        Ok(result)
    }

    /// Run the full 4-phase sleeptime enrichment pipeline.
    ///
    /// Phases:
    ///   1. Batch LLM extraction — episodic memories → semantic + entities
    ///   2. Entity linking — rule-based + LLM resolution
    ///   3. Community detection — category clustering + LLM summaries
    ///   4. User model — always-scoped profile from all knowledge
    ///
    /// Requires MENTEDB_LLM_PROVIDER and MENTEDB_LLM_API_KEY env vars.
    /// Returns a dict with enrichment statistics.
    #[pyo3(signature = (provider=None, current_turn=0, skip_extraction=false))]
    fn run_enrichment(
        &self,
        py: Python<'_>,
        provider: Option<&str>,
        current_turn: u64,
        skip_extraction: bool,
    ) -> PyResult<Py<PyAny>> {
        let db = self
            .db
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("database is closed"))?;
        let embedder = self
            .embedder
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no embedding provider configured"))?;

        let config = build_extraction_config_from_env(provider)?;
        let http_provider = HttpExtractionProvider::new(config.clone()).map_err(to_pyerr)?;
        let judge = ExtractionLlmJudge::new(http_provider);
        let cognitive_llm = mentedb_cognitive::CognitiveLlmService::new(judge);

        let rt = tokio::runtime::Runtime::new().map_err(to_pyerr)?;
        let enrichment_result = py.detach(|| {
            rt.block_on(mentedb::enrichment::run_enrichment(
                db,
                config,
                embedder.as_ref(),
                Some(&cognitive_llm),
                current_turn,
                skip_extraction,
            ))
        });

        let d = pyo3::types::PyDict::new(py);
        d.set_item("memories_stored", enrichment_result.memories_stored)?;
        d.set_item("edges_created", enrichment_result.edges_created)?;
        d.set_item("entities_extracted", enrichment_result.entities_extracted)?;
        d.set_item("duplicates_skipped", enrichment_result.duplicates_skipped)?;
        d.set_item(
            "contradictions_found",
            enrichment_result.contradictions_found,
        )?;
        d.set_item("sync_linked", enrichment_result.sync_linked)?;
        d.set_item("llm_linked", enrichment_result.llm_linked)?;
        d.set_item("communities_created", enrichment_result.communities_created)?;
        d.set_item("user_model_updated", enrichment_result.user_model_updated)?;
        Ok(d.into_any().unbind())
    }
}

// ---------------------------------------------------------------------------
// Helpers of search_expanded
// ---------------------------------------------------------------------------

/// Marks an answer `search_expanded` stored. Never evidence for a later one.
const ANSWER_TAG: &str = "synthesis:true";

/// Most memories an answer is written from.
const MAX_EVIDENCE: usize = 40;

/// The value, or None after noting why there is none when MENTEDB_DEBUG is set.
fn or_log<T, E: std::fmt::Display>(step: &str, result: Result<T, E>) -> Option<T> {
    result
        .inspect_err(|e| {
            if std::env::var("MENTEDB_DEBUG").is_ok() {
                eprintln!("[search_expanded] {step} failed: {e}");
            }
        })
        .ok()
}

fn is_entity(node: &MemoryNode) -> bool {
    node.tags.iter().any(|t| t.starts_with("entity_name:"))
}

/// Several recalls whose rankings are fused by reciprocal rank.
struct FusedSearch<'a> {
    owner: &'a MenteDB,
    db: &'a MenteDb,
    tags: Option<&'a [&'a str]>,
    tags_or: bool,
    scores: HashMap<MemoryId, f32>,
}

impl FusedSearch<'_> {
    /// Recall the `k` best matches of `text`, in `range` when one is given.
    fn add(
        &mut self,
        text: &str,
        k: usize,
        weight: f32,
        range: Option<(Timestamp, Timestamp)>,
    ) -> PyResult<()> {
        let embedding = self.owner.embed(text)?;
        let hits = self
            .db
            .recall_hybrid_at_mode(
                &embedding,
                Some(text),
                k,
                now_us(),
                self.tags,
                self.tags_or,
                range,
                None,
            )
            .map_err(to_pyerr)?;
        for (rank, (id, _)) in hits.into_iter().enumerate() {
            *self.scores.entry(id).or_insert(0.0) += weight / (60.0 + rank as f32);
        }
        Ok(())
    }

    fn ranked(&self) -> Vec<(MemoryId, f32)> {
        let mut ranked: Vec<(MemoryId, f32)> = self.scores.iter().map(|(i, s)| (*i, *s)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }

    /// Bring in the memories linked to the entities among the best `limit`
    /// matches, just below their entity.
    fn add_entity_neighbors(&mut self, limit: usize) {
        for (id, score) in self.ranked().into_iter().take(limit) {
            if !self.db.get_memory(id).is_ok_and(|node| is_entity(&node)) {
                continue;
            }
            let (neighbors, edges) = self.db.graph().get_context_subgraph(id, 1);
            for edge in &edges {
                self.db
                    .graph()
                    .strengthen_edge(edge.source, edge.target, 0.02);
            }
            for neighbor in neighbors {
                self.scores.entry(neighbor).or_insert(score * 0.9);
            }
        }
    }

    /// The `limit` best memories. Entity nodes only lead to memories, and
    /// answers of earlier searches are not memories of anything said.
    fn best(&self, limit: usize) -> Vec<(MemoryNode, f32)> {
        self.ranked()
            .into_iter()
            .filter_map(|(id, score)| Some((self.db.get_memory(id).ok()?, score)))
            .filter(|(node, _)| !is_entity(node) && !node.tags.iter().any(|t| t == ANSWER_TAG))
            .take(limit)
            .collect()
    }
}

/// The best memories as dated lines in order of time, without repeats and
/// without summaries, which repeat what other memories say.
fn dated_evidence(found: &[(MemoryNode, f32)]) -> Vec<String> {
    let mut lines: Vec<(String, u64, String)> = Vec::new();
    for (node, _) in found {
        let tagged = |tag: &str| node.tags.iter().any(|t| t == tag);
        if tagged("community_summary") || lines.iter().any(|(_, _, c)| *c == node.content) {
            continue;
        }
        let date = node
            .tags
            .iter()
            .find_map(|t| t.strip_prefix("date:").map(str::to_string))
            .or_else(|| format_timestamp_date(node.created_at))
            .unwrap_or_default();
        let said_by = if tagged("turn:assistant") {
            ", said by the assistant"
        } else {
            ""
        };
        lines.push((date + said_by, node.created_at, node.content.clone()));
        if lines.len() == MAX_EVIDENCE {
            break;
        }
    }
    lines.sort();
    lines
        .into_iter()
        .map(|(date, _, content)| format!("({date}) {content}"))
        .collect()
}

// ---------------------------------------------------------------------------
// RecallResult / SearchResult
// ---------------------------------------------------------------------------

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
struct RecallResult {
    text: String,
    total_tokens: usize,
    memory_count: usize,
}

#[pymethods]
impl RecallResult {
    fn __repr__(&self) -> String {
        format!(
            "RecallResult(tokens={}, memories={})",
            self.total_tokens, self.memory_count
        )
    }
}

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
struct SearchResult {
    id: String,
    score: f32,
    /// Cosine similarity to the query, None when the search does not report it.
    similarity: Option<f32>,
}

impl SearchResult {
    fn from_hit(hit: &mentedb::RecallHit) -> Self {
        Self {
            id: hit.id.to_string(),
            score: hit.score,
            similarity: hit.similarity,
        }
    }

    fn from_scored((node, score): &(MemoryNode, f32)) -> Self {
        Self {
            id: node.id.to_string(),
            score: *score,
            similarity: None,
        }
    }
}

#[pymethods]
impl SearchResult {
    fn __repr__(&self) -> String {
        format!("SearchResult(id='{}', score={:.4})", self.id, self.score)
    }
}

// ---------------------------------------------------------------------------
// CognitionStream
// ---------------------------------------------------------------------------

#[pyclass]
struct CognitionStream {
    inner: RustCognitionStream,
}

#[pymethods]
impl CognitionStream {
    #[new]
    #[pyo3(signature = (buffer_size=None))]
    fn new(buffer_size: Option<usize>) -> Self {
        let size = buffer_size.unwrap_or(1000);
        Self {
            inner: RustCognitionStream::new(size),
        }
    }

    /// Feed a single token into the stream buffer.
    fn feed_token(&self, token: &str) {
        self.inner.feed_token(token);
    }

    /// Ask the LLM, in one call, which known facts the buffered text
    /// contradicts and which it restates. Each fact is a
    /// (memory_id_str, fact_text) tuple. Without an LLM provider, from
    /// `provider` or MENTEDB_LLM_PROVIDER, there are no alerts.
    #[pyo3(signature = (known_facts, provider=None))]
    fn check_alerts(
        &self,
        py: Python<'_>,
        known_facts: Vec<(String, String)>,
        provider: Option<&str>,
    ) -> PyResult<Vec<StreamAlertPy>> {
        let facts = known_facts
            .into_iter()
            .map(|(id, text)| Ok((parse_memory_id(&id)?, text)))
            .collect::<PyResult<Vec<(MemoryId, String)>>>()?;
        let configured = std::env::var("MENTEDB_LLM_PROVIDER").is_ok_and(|p| !p.is_empty());
        if provider.is_none() && !configured {
            return Ok(Vec::new());
        }

        let config = build_extraction_config_from_env(provider)?;
        let judge = ExtractionLlmJudge::new(HttpExtractionProvider::new(config).map_err(to_pyerr)?);
        let rt = tokio::runtime::Runtime::new().map_err(to_pyerr)?;
        let alerts = py
            .detach(|| rt.block_on(self.inner.check_alerts(&facts, judge)))
            .map_err(to_pyerr)?;
        Ok(alerts.into_iter().map(StreamAlertPy::from_rust).collect())
    }

    /// Drain and return the accumulated buffer content.
    fn drain_buffer(&self) -> String {
        self.inner.drain_buffer()
    }
}

// ---------------------------------------------------------------------------
// StreamAlert
// ---------------------------------------------------------------------------

#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
struct StreamAlertPy {
    alert_type: String,
    memory_id: String,
    message: String,
}

#[pymethods]
impl StreamAlertPy {
    fn __repr__(&self) -> String {
        format!(
            "StreamAlert(type='{}', memory_id='{}')",
            self.alert_type, self.memory_id
        )
    }
}

impl StreamAlertPy {
    fn from_rust(alert: RustStreamAlert) -> Self {
        match alert {
            RustStreamAlert::Contradiction {
                memory_id,
                ai_said,
                stored,
            } => Self {
                alert_type: "contradiction".to_string(),
                memory_id: memory_id.to_string(),
                message: format!("AI said: {ai_said}; stored: {stored}"),
            },
            RustStreamAlert::Forgotten { memory_id, summary } => Self {
                alert_type: "forgotten".to_string(),
                memory_id: memory_id.to_string(),
                message: summary,
            },
            RustStreamAlert::Correction {
                memory_id,
                old,
                new,
            } => Self {
                alert_type: "correction".to_string(),
                memory_id: memory_id.to_string(),
                message: format!("old: {old}; new: {new}"),
            },
            RustStreamAlert::Reinforcement { memory_id } => Self {
                alert_type: "reinforcement".to_string(),
                memory_id: memory_id.to_string(),
                message: String::new(),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// TrajectoryTracker
// ---------------------------------------------------------------------------

#[pyclass]
struct TrajectoryTracker {
    inner: RustTrajectoryTracker,
}

#[pymethods]
impl TrajectoryTracker {
    #[new]
    #[pyo3(signature = (max_turns=None))]
    fn new(max_turns: Option<usize>) -> Self {
        let mt = max_turns.unwrap_or(100);
        Self {
            inner: RustTrajectoryTracker::new(mt),
        }
    }

    /// Record a conversation turn.
    fn record_turn(
        &mut self,
        topic: &str,
        decision_state: &str,
        open_questions: Vec<String>,
    ) -> PyResult<()> {
        let state = match decision_state {
            "investigating" => DecisionState::Investigating,
            "decided" => DecisionState::Decided("decided".to_string()),
            "interrupted" => DecisionState::Interrupted,
            "completed" => DecisionState::Completed,
            other => {
                if let Some(rest) = other.strip_prefix("narrowed_to:") {
                    DecisionState::NarrowedTo(rest.trim().to_string())
                } else if let Some(rest) = other.strip_prefix("decided:") {
                    DecisionState::Decided(rest.trim().to_string())
                } else {
                    DecisionState::Investigating
                }
            }
        };

        let turn_count = self.inner.get_trajectory().len() as u64;
        let node = TrajectoryNode {
            turn_id: turn_count,
            topic_embedding: vec![],
            topic_summary: topic.to_string(),
            decision_state: state,
            open_questions,
            timestamp: now_us(),
        };

        self.inner.record_turn(node);
        Ok(())
    }

    /// Get a resume context string for the current conversation trajectory.
    fn get_resume_context(&self) -> Option<String> {
        self.inner.get_resume_context()
    }

    /// Predict likely next topics based on the trajectory so far.
    fn predict_next_topics(&self) -> Vec<String> {
        self.inner.predict_next_topics()
    }
}

// ---------------------------------------------------------------------------
// PainRegistry
// ---------------------------------------------------------------------------

#[pyclass]
struct PainRegistry {
    inner: RustPainRegistry,
}

#[pymethods]
impl PainRegistry {
    #[new]
    #[pyo3(signature = (max_warnings=None))]
    fn new(max_warnings: Option<usize>) -> Self {
        let mw = max_warnings.unwrap_or(5);
        Self {
            inner: RustPainRegistry::new(mw),
        }
    }

    /// Record a pain signal associated with a memory.
    fn record_pain(
        &mut self,
        memory_id: &str,
        intensity: f32,
        triggers: Vec<String>,
        description: &str,
    ) -> PyResult<()> {
        let mid = parse_memory_id(memory_id)?;
        let signal = PainSignal {
            id: MemoryId::new(),
            memory_id: mid,
            intensity,
            trigger_keywords: triggers,
            description: description.to_string(),
            created_at: now_us(),
            decay_rate: 0.1,
        };
        self.inner.record_pain(signal);
        Ok(())
    }

    /// Check if any recorded pain signals match the given keywords.
    /// Returns formatted warning text.
    fn check_triggers(&self, keywords: Vec<String>) -> String {
        let signals = self.inner.get_pain_for_context(&keywords);
        self.inner.format_pain_warnings(&signals)
    }
}

// ---------------------------------------------------------------------------
// Simple hash embedding (fallback when no embedding is provided)
// ---------------------------------------------------------------------------

fn hash_embedding(text: &str, dims: usize) -> Vec<f32> {
    let mut emb = vec![0.0f32; dims];
    for (i, b) in text.bytes().enumerate() {
        emb[i % dims] += (b as f32 - 96.0) / 32.0;
    }
    // L2 normalize
    let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut emb {
            *v /= norm;
        }
    }
    emb
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

// ---------------------------------------------------------------------------
// Extraction config helper
// ---------------------------------------------------------------------------

fn build_extraction_config_from_env(provider_override: Option<&str>) -> PyResult<ExtractionConfig> {
    let provider_str = match provider_override {
        Some(p) => p.to_string(),
        None => std::env::var("MENTEDB_LLM_PROVIDER").unwrap_or_default(),
    };

    let provider = match provider_str.to_lowercase().as_str() {
        "openai" => LlmProvider::OpenAI,
        "anthropic" => LlmProvider::Anthropic,
        "ollama" => LlmProvider::Ollama,
        _ => {
            return Err(PyRuntimeError::new_err(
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
    let extraction_passes = std::env::var("MENTEDB_EXTRACTION_PASSES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1usize);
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
        extraction_passes,
        ..ExtractionConfig::default()
    }
    .with_output_env())
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

#[pymodule]
fn _mentedb_python(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MenteDB>()?;
    m.add_class::<RecallResult>()?;
    m.add_class::<SearchResult>()?;
    m.add_class::<CognitionStream>()?;
    m.add_class::<StreamAlertPy>()?;
    m.add_class::<TrajectoryTracker>()?;
    m.add_class::<PainRegistry>()?;
    Ok(())
}
