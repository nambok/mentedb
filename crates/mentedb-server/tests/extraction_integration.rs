//! Integration tests for the extraction endpoints and auto-extract mode.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use mentedb_extraction::{ExtractionConfig, LlmProvider};
use mentedb_server::routes;
use mentedb_server::state::AppState;
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;

fn test_state(
    extraction_config: Option<ExtractionConfig>,
    auto_extract: bool,
) -> (Arc<AppState>, TempDir) {
    let tmp = TempDir::new().unwrap();
    let databases = Arc::new(
        mentedb_server::databases::Databases::open(
            tmp.path(),
            None,
            Default::default(),
            Default::default(),
        )
        .unwrap(),
    );
    let state = Arc::new(AppState {
        db: databases.default_db(),
        databases: databases.clone(),
        verifier: None,
        spaces: Arc::new(tokio::sync::RwLock::new(mentedb_core::SpaceManager::new())),
        jwt_secret: None,
        admin_key: None,
        start_time: Instant::now(),
        extraction_config,
        auto_extract,
        extraction_tx: None,
        cluster: None,
        turn_trackers: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
    });
    (state, tmp)
}

fn mock_extraction_config() -> ExtractionConfig {
    // Use OpenAI provider type but with a dummy key — MockExtractionProvider
    // tests don't hit the network, so we only need valid config structure.
    ExtractionConfig {
        provider: LlmProvider::OpenAI,
        api_key: Some("test-key".to_string()),
        api_url: "http://localhost:0/fake".to_string(),
        model: "test-model".to_string(),
        region: None,
        max_extractions_per_conversation: 50,
        quality_threshold: 0.7,
        deduplication_threshold: 0.85,
        enable_contradiction_check: true,
        enable_deduplication: true,
        extraction_passes: 1,
        ..ExtractionConfig::default()
    }
}

// -----------------------------------------------------------------------
// POST /v1/ingest returns 503 when no LLM provider is configured
// -----------------------------------------------------------------------

#[tokio::test]
async fn ingest_returns_503_without_provider() {
    let (state, _tmp) = test_state(None, false);
    let app = routes::build_router(state);

    let body = json!({
        "conversation": "User: hello\nAssistant: hi",
        "agent_id": "00000000-0000-0000-0000-000000000001",
    });

    let req = Request::builder()
        .method("POST")
        .uri("/v1/ingest")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert!(
        json["error"]
            .as_str()
            .unwrap()
            .contains("LLM provider not configured")
    );
}

// -----------------------------------------------------------------------
// POST /v1/ingest returns 400 for missing conversation field
// -----------------------------------------------------------------------

#[tokio::test]
async fn ingest_returns_400_for_missing_conversation() {
    let (state, _tmp) = test_state(Some(mock_extraction_config()), false);
    let app = routes::build_router(state);

    let body = json!({
        "agent_id": "00000000-0000-0000-0000-000000000001",
    });

    let req = Request::builder()
        .method("POST")
        .uri("/v1/ingest")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

// -----------------------------------------------------------------------
// POST /v1/ingest returns 400 for missing agent_id
// -----------------------------------------------------------------------

#[tokio::test]
async fn ingest_returns_400_for_missing_agent_id() {
    let (state, _tmp) = test_state(Some(mock_extraction_config()), false);
    let app = routes::build_router(state);

    let body = json!({
        "conversation": "User: test\nAssistant: response",
    });

    let req = Request::builder()
        .method("POST")
        .uri("/v1/ingest")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

// -----------------------------------------------------------------------
// POST /v1/memories with auto_extract stores and returns extract stats
// -----------------------------------------------------------------------

#[tokio::test]
async fn store_memory_without_auto_extract_returns_normal() {
    let (state, _tmp) = test_state(Some(mock_extraction_config()), false);
    let app = routes::build_router(state);

    let body = json!({
        "agent_id": "00000000-0000-0000-0000-000000000001",
        "memory_type": "episodic",
        "content": "User: I love Rust\nAssistant: That's great!",
    });

    let req = Request::builder()
        .method("POST")
        .uri("/v1/memories")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);

    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(json["status"], "stored");
    // No auto_extract field when auto-extract is disabled
    assert!(json.get("auto_extract").is_none());
}

// -----------------------------------------------------------------------
// Provider config parsing from env vars
// -----------------------------------------------------------------------

#[test]
fn extraction_config_defaults() {
    let config = ExtractionConfig::openai("test-key");
    assert_eq!(config.provider, LlmProvider::OpenAI);
    assert_eq!(config.api_key, Some("test-key".to_string()));
    assert_eq!(config.model, "gpt-4o-mini");
}

#[test]
fn extraction_config_anthropic() {
    let config = ExtractionConfig::anthropic("anthropic-key");
    assert_eq!(config.provider, LlmProvider::Anthropic);
    assert_eq!(config.model, "claude-haiku-5-5");
}

#[test]
fn extraction_config_ollama() {
    let config = ExtractionConfig::ollama();
    assert_eq!(config.provider, LlmProvider::Ollama);
    assert!(config.api_key.is_none());
    assert_eq!(config.model, "llama3");
}

#[test]
fn extraction_config_quality_threshold() {
    let mut config = ExtractionConfig::openai("key");
    config.quality_threshold = 0.9;
    assert!((config.quality_threshold - 0.9).abs() < f32::EPSILON);
}

// -----------------------------------------------------------------------
// What is extracted belongs to the user the conversation belongs to
// -----------------------------------------------------------------------

const AGENT: &str = "00000000-0000-0000-0000-000000000001";
const USER: &str = "00000000-0000-0000-0000-0000000000a1";
const FACT: &str = "The office door code is 4711";

/// A local stand in for the LLM that always extracts [`FACT`].
async fn fake_llm() -> ExtractionConfig {
    let reply = json!({
        "memories": [{ "content": FACT, "memory_type": "correction", "confidence": 0.95 }],
        "entities": [],
    });
    let body = json!({ "choices": [{ "message": { "content": reply.to_string() } }] });
    let app = axum::Router::new().fallback(move || async move { axum::Json(body) });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    ExtractionConfig {
        api_url: format!("http://{addr}/v1/chat/completions"),
        ..mock_extraction_config()
    }
}

/// A state with an embedder, so copies and corrections are looked for, and
/// the extraction worker running.
async fn extracting_state() -> (Arc<AppState>, TempDir) {
    let (state, tmp) = test_state(Some(fake_llm().await), true);
    let named = tmp.path().join("with-embedder");
    std::fs::create_dir_all(&named).unwrap();
    let embedder: Arc<dyn mentedb_embedding::EmbeddingProvider> =
        Arc::new(mentedb_embedding::HashEmbeddingProvider::new(384));
    let databases = Arc::new(
        mentedb_server::databases::Databases::open(
            &named,
            Some(embedder),
            Default::default(),
            Default::default(),
        )
        .unwrap(),
    );
    let state = AppState {
        db: databases.default_db(),
        databases,
        extraction_tx: Some(mentedb_server::extraction_queue::spawn_worker().0),
        ..(*state).clone()
    };
    (Arc::new(state), tmp)
}

async fn post(app: &axum::Router, uri: &str, body: Value) -> Value {
    let req = Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(status.is_success(), "{status}: {json}");
    json
}

/// The memories that say [`FACT`], oldest first.
fn facts(state: &AppState) -> Vec<mentedb_core::MemoryNode> {
    let mut found: Vec<_> = state
        .db
        .memory_ids()
        .into_iter()
        .filter_map(|id| state.db.get_memory(id).ok())
        .filter(|m| m.content == FACT)
        .collect();
    found.sort_by_key(|m| m.created_at);
    found
}

#[tokio::test]
async fn extracted_facts_keep_their_user_and_leave_other_owners_alone() {
    for ingest in [true, false] {
        let (state, _tmp) = extracting_state().await;
        let app = routes::build_router(state.clone());
        // The same words, owned by the agent for every user.
        post(
            &app,
            "/v1/memories",
            json!({ "agent_id": AGENT, "memory_type": "semantic", "content": FACT }),
        )
        .await;
        let conversation = "User: the door code is 4711\nAssistant: noted";
        if ingest {
            post(
                &app,
                "/v1/ingest",
                json!({ "agent_id": AGENT, "user_id": USER, "conversation": conversation }),
            )
            .await;
        } else {
            post(
                &app,
                "/v1/memories",
                json!({
                    "agent_id": AGENT,
                    "user_id": USER,
                    "memory_type": "episodic",
                    "content": conversation,
                }),
            )
            .await;
            for _ in 0..200 {
                if facts(&state).len() == 2 {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
        }
        let facts = facts(&state);
        assert_eq!(facts.len(), 2, "ingest {ingest}: not a copy of the other");
        assert!(facts[0].user_id.is_nil());
        assert_eq!(facts[1].user_id.to_string(), USER);
        assert_eq!(facts[1].agent_id.to_string(), AGENT);
        assert_eq!(facts[0].valid_until, None, "still holds for other users");
        assert_eq!(facts[0].confidence, 1.0);
        assert!(
            state
                .db
                .supersession_history(facts[1].id, 5)
                .unwrap()
                .is_empty()
        );
    }
}

#[tokio::test]
async fn a_deleted_fact_is_noted_on_the_turn_that_told_it() {
    use mentedb_core::memory::MemoryType;
    use mentedb_core::types::AgentId;
    use mentedb_core::{MemoryNode, Provenance, SourceKind};

    let (state, _tmp) = test_state(None, false);
    let mut turn = MemoryNode::new(
        AgentId::nil(),
        MemoryType::Episodic,
        "User: we keep three bantams. Assistant: lovely".to_string(),
        vec![1.0, 0.0],
    );
    turn.tags = vec!["turn".to_string()];
    let mut fact = MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        "The user keeps three bantams".to_string(),
        vec![0.9, 0.1],
    );
    let mut from = Provenance::new(SourceKind::Derived, AgentId::nil());
    from.derived_from = vec![turn.id];
    fact.provenance = Some(from);
    let (told, id) = (turn.id, fact.id);
    state.db.store(turn).unwrap();
    state.db.store(fact).unwrap();

    let app = routes::build_router(state.clone());
    let req = Request::builder()
        .method("DELETE")
        .uri(format!("/v1/memories/{id}"))
        .body(Body::empty())
        .unwrap();
    assert_eq!(app.oneshot(req).await.unwrap().status(), StatusCode::OK);

    assert!(state.db.get_memory(id).is_err());
    let turn = state.db.get_memory(told).unwrap();
    assert!(turn.is_invalidated());
    assert_eq!(turn.forgotten[0].text, "The user keeps three bantams");
}
