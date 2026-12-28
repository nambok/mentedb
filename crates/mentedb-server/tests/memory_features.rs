//! Integration tests for the memory feature endpoints (hybrid search, context,
//! history, neighbors, conflicts, pins, profile, entities, batch store,
//! recent) on the default database and on named databases.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::middleware;
use http_body_util::BodyExt;
use mentedb_server::auth;
use mentedb_server::routes;
use mentedb_server::state::AppState;
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;

const AGENT: &str = "00000000-0000-0000-0000-000000000001";
const OTHER_AGENT: &str = "00000000-0000-0000-0000-000000000002";
const JWT_SECRET: &str = "memory-features-test-secret";

fn build_app(with_auth: bool) -> (axum::Router, TempDir) {
    let tmp = TempDir::new().unwrap();
    let embedder: Arc<dyn mentedb_embedding::EmbeddingProvider> =
        Arc::new(mentedb_embedding::HashEmbeddingProvider::new(384));
    let databases = Arc::new(
        mentedb_server::databases::Databases::open(
            tmp.path(),
            Some(embedder),
            Default::default(),
            Default::default(),
        )
        .unwrap(),
    );
    let state = Arc::new(AppState {
        db: databases.default_db(),
        databases: databases.clone(),
        verifier: with_auth.then(|| Arc::new(auth::TokenVerifier::shared_secret(JWT_SECRET))),
        spaces: Arc::new(tokio::sync::RwLock::new(mentedb_core::SpaceManager::new())),
        jwt_secret: with_auth.then(|| JWT_SECRET.to_string()),
        admin_key: None,
        start_time: Instant::now(),
        extraction_config: None,
        auto_extract: false,
        extraction_tx: None,
        cluster: None,
        turn_trackers: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
    });
    let app = routes::build_router(state.clone()).layer(middleware::from_fn_with_state(
        state.clone(),
        auth::auth_middleware,
    ));
    (app, tmp)
}

async fn send(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
    token: Option<&str>,
) -> (StatusCode, Value) {
    let mut req = Request::builder().method(method).uri(uri);
    if let Some(t) = token {
        req = req.header("authorization", format!("Bearer {t}"));
    }
    let req = match body {
        Some(b) => req
            .header("content-type", "application/json")
            .body(Body::from(b.to_string())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

fn memory(content: &str, memory_type: &str, tags: &[&str]) -> Value {
    json!({
        "agent_id": AGENT,
        "memory_type": memory_type,
        "content": content,
        "tags": tags,
        "confidence": 0.9,
    })
}

/// Store memories in one batch and return their ids.
async fn batch(app: &axum::Router, prefix: &str, items: Vec<Value>) -> Vec<String> {
    let (status, body) = send(
        app,
        "POST",
        &format!("{prefix}/memories/batch"),
        Some(json!({ "memories": items })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    body["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn ids_in(list: &Value) -> Vec<String> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect()
}

/// Every endpoint, driven against one database prefix.
async fn exercise_every_endpoint(app: &axum::Router, prefix: &str) {
    let ids = batch(
        app,
        prefix,
        vec![
            memory(
                "The kafka broker keeps three partitions per topic",
                "semantic",
                &["entity:kafka"],
            ),
            memory("My phone number is 1234", "semantic", &[]),
            memory("My phone number is 4321", "semantic", &[]),
            memory(
                "Always answer in plain words without jargon",
                "procedural",
                &[],
            ),
        ],
    )
    .await;
    assert_eq!(ids.len(), 4);
    let (kafka, old_phone, new_phone, rule) = (&ids[0], &ids[1], &ids[2], &ids[3]);

    // Hybrid search from text, embedded by the server.
    let (status, body) = send(
        app,
        "POST",
        &format!("{prefix}/search/hybrid"),
        Some(json!({ "query": "kafka broker partitions", "k": 5 })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let results = body["results"].as_array().unwrap();
    assert_eq!(results[0]["id"], kafka.as_str(), "{body}");
    assert!(results[0]["score"].is_number());
    assert!(results[0]["content"].as_str().unwrap().contains("kafka"));

    // Edges: the new phone supersedes the old one and contradicts it.
    for edge_type in ["supersedes", "contradicts"] {
        let (status, body) = send(
            app,
            "POST",
            &format!("{prefix}/edges"),
            Some(json!({ "source": new_phone, "target": old_phone, "edge_type": edge_type })),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
    }

    // History: the chain of facts the new number replaced.
    let (status, body) = send(
        app,
        "GET",
        &format!("{prefix}/memories/{new_phone}/history"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["memory"]["id"], new_phone.as_str());
    assert_eq!(ids_in(&body["history"]), vec![old_phone.clone()]);

    // Neighbors: both directions by default, filtered by edge type.
    let (status, body) = send(
        app,
        "GET",
        &format!("{prefix}/memories/{old_phone}/neighbors?depth=1&edge_types=supersedes"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(ids_in(&body["neighbors"]), vec![new_phone.clone()]);
    assert_eq!(body["neighbors"][0]["hops"], 1);
    let edges = body["edges"].as_array().unwrap();
    assert!(
        edges
            .iter()
            .all(|e| e["edge_type"] == "supersedes" && e["source"] == new_phone.as_str()),
        "{body}"
    );
    let (_, body) = send(
        app,
        "GET",
        &format!("{prefix}/memories/{old_phone}/neighbors?direction=out&edge_types=supersedes"),
        None,
        None,
    )
    .await;
    assert!(body["neighbors"].as_array().unwrap().is_empty(), "{body}");
    let (_, body) = send(
        app,
        "GET",
        &format!("{prefix}/memories/{old_phone}/neighbors?depth=99"),
        None,
        None,
    )
    .await;
    assert_eq!(body["depth"], 4, "depth is capped by the limits");
    let (status, _) = send(
        app,
        "GET",
        &format!("{prefix}/memories/{old_phone}/neighbors?edge_types=nonsense"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Conflicts: the contradiction pair with both memories.
    let (status, body) = send(app, "GET", &format!("{prefix}/conflicts"), None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["contradicts"].as_u64().unwrap() >= 1, "{body}");
    let pair = body["conflicts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["edge_type"] == "contradicts")
        .expect("contradiction listed");
    let pair_ids = [
        pair["source"]["id"].as_str().unwrap(),
        pair["target"]["id"].as_str().unwrap(),
    ];
    assert!(pair_ids.contains(&new_phone.as_str()) && pair_ids.contains(&old_phone.as_str()));
    assert!(pair["source"]["content"].is_string());

    // Pins: pin, list, see it in the heads-up context, unpin.
    let (status, body) = send(
        app,
        "POST",
        &format!("{prefix}/memories/{rule}/pin"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pinned"], true);
    assert!(
        body["tags"]
            .as_array()
            .unwrap()
            .contains(&json!("scope:always"))
    );
    let (_, body) = send(app, "GET", &format!("{prefix}/pins"), None, None).await;
    assert_eq!(ids_in(&body["pins"]), vec![rule.clone()]);

    let (status, body) = send(
        app,
        "POST",
        &format!("{prefix}/context"),
        Some(json!({ "query": "what does the kafka broker do", "max_items": 5 })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let selected = body["memories"].as_array().unwrap();
    let pinned = selected
        .iter()
        .find(|m| m["id"] == rule.as_str())
        .expect("pinned memory in context");
    assert_eq!(pinned["reason"], "pinned");
    assert!(
        selected
            .iter()
            .any(|m| m["id"] == kafka.as_str() && m["reason"] == "relevant"),
        "{body}"
    );

    let (status, body) = send(
        app,
        "DELETE",
        &format!("{prefix}/memories/{rule}/pin"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["pinned"], false);
    let (_, body) = send(app, "GET", &format!("{prefix}/pins"), None, None).await;
    assert!(body["pins"].as_array().unwrap().is_empty(), "{body}");

    // Profile facts for the owner pair.
    let (status, body) = send(
        app,
        "GET",
        &format!("{prefix}/profile?agent_id={AGENT}"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["agent_id"], AGENT);
    assert!(body["profile"].is_null());
    let facts = body["facts"].as_array().unwrap();
    // Entity memories are not profile facts; the phone facts are.
    assert!(
        facts
            .iter()
            .any(|f| f.as_str().unwrap().contains("phone number"))
    );
    assert!(!facts.iter().any(|f| f.as_str().unwrap().contains("kafka")));

    // Entities.
    let (status, body) = send(app, "GET", &format!("{prefix}/entities"), None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["entities"][0]["name"], "kafka", "{body}");
    assert_eq!(body["entities"][0]["memory_count"], 1);
    let (status, body) = send(
        app,
        "GET",
        &format!("{prefix}/entities/Kafka/memories"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(ids_in(&body["memories"]), vec![kafka.clone()]);

    // Recent, newest first, bounded by limit.
    let (status, body) = send(app, "GET", &format!("{prefix}/recent?limit=2"), None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["memories"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn every_endpoint_on_the_default_database() {
    let (app, _tmp) = build_app(false);
    exercise_every_endpoint(&app, "/v1").await;
}

#[tokio::test]
async fn every_endpoint_on_a_named_database() {
    let (app, _tmp) = build_app(false);
    exercise_every_endpoint(&app, "/v1/db/team").await;
}

#[tokio::test]
async fn named_databases_are_isolated() {
    let (app, _tmp) = build_app(false);
    let ids = batch(
        &app,
        "/v1/db/a",
        vec![memory(
            "The kafka broker keeps three partitions per topic",
            "semantic",
            &["entity:kafka"],
        )],
    )
    .await;
    let id = &ids[0];

    let (status, _) = send(&app, "GET", &format!("/v1/db/a/memories/{id}"), None, None).await;
    assert_eq!(status, StatusCode::OK);
    for path in [
        format!("/v1/db/b/memories/{id}"),
        format!("/v1/db/b/memories/{id}/history"),
        format!("/v1/db/b/memories/{id}/neighbors"),
        format!("/v1/memories/{id}/history"),
    ] {
        let (status, _) = send(&app, "GET", &path, None, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
    }
    let (status, _) = send(
        &app,
        "POST",
        &format!("/v1/db/b/memories/{id}/pin"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    for prefix in ["/v1/db/b", "/v1"] {
        let (_, body) = send(
            &app,
            "POST",
            &format!("{prefix}/search/hybrid"),
            Some(json!({ "query": "kafka broker partitions" })),
            None,
        )
        .await;
        assert!(body["results"].as_array().unwrap().is_empty(), "{body}");
        let (_, body) = send(&app, "GET", &format!("{prefix}/recent"), None, None).await;
        assert!(body["memories"].as_array().unwrap().is_empty(), "{body}");
        let (_, body) = send(&app, "GET", &format!("{prefix}/entities"), None, None).await;
        assert!(body["entities"].as_array().unwrap().is_empty(), "{body}");
    }
}

#[tokio::test]
async fn hybrid_search_takes_a_point_in_time_and_a_raw_embedding() {
    let (app, _tmp) = build_app(false);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64;
    let later = now + 3_600_000_000;
    let mut future = memory("The office moves to the river building", "semantic", &[]);
    future["valid_from"] = json!(later);
    let ids = batch(&app, "/v1", vec![future]).await;

    let search = |as_of: Option<u64>| {
        let mut body = json!({ "query": "office river building", "k": 3 });
        if let Some(t) = as_of {
            body["as_of"] = json!(t);
        }
        body
    };
    let (_, body) = send(&app, "POST", "/v1/search/hybrid", Some(search(None)), None).await;
    assert!(
        !ids_in(&body["results"]).contains(&ids[0]),
        "not valid yet: {body}"
    );
    let (_, body) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(search(Some(later + 1))),
        None,
    )
    .await;
    assert_eq!(ids_in(&body["results"]), vec![ids[0].clone()], "{body}");
    assert_eq!(body["as_of"], later + 1);

    let (status, body) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(json!({ "embedding": vec![0.1f32; 384], "k": 1, "as_of": later + 1 })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["results"].as_array().unwrap().len(), 1);

    let (status, _) = send(&app, "POST", "/v1/search/hybrid", Some(json!({})), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(json!({ "query": "x", "tags_mode": "xor" })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn batch_store_validates_every_item_before_storing() {
    let (app, _tmp) = build_app(false);
    let (status, body) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": [
            memory("first fact", "semantic", &[]),
            memory("second fact", "nonsense", &[]),
        ]})),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"].as_str().unwrap().starts_with("memories[1]"),
        "{body}"
    );
    let (_, body) = send(&app, "GET", "/v1/recent", None, None).await;
    assert!(
        body["memories"].as_array().unwrap().is_empty(),
        "nothing stored"
    );

    let too_many: Vec<Value> = (0..1001)
        .map(|i| memory(&format!("fact {i}"), "semantic", &[]))
        .collect();
    let (status, _) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": too_many })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": [] })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Fields carry through, and items without a vector are embedded.
    let mut item = memory("the deploy runs at noon", "episodic", &["ops"]);
    item["attributes"] = json!({ "env": "prod" });
    item["valid_until"] = json!(u64::MAX);
    let ids = batch(&app, "/v1", vec![item]).await;
    let (_, body) = send(
        &app,
        "GET",
        &format!("/v1/memories/{}?fields=embedding", ids[0]),
        None,
        None,
    )
    .await;
    assert_eq!(body["memory_type"], "episodic");
    assert_eq!(body["tags"], json!(["ops"]));
    assert_eq!(body["attributes"]["env"], "prod");
    assert_eq!(body["embedding"].as_array().unwrap().len(), 384);
}

#[tokio::test]
async fn token_scopes_apply_to_memory_endpoints() {
    let (app, _tmp) = build_app(true);
    let scoped = auth::create_scoped_token(
        JWT_SECRET,
        AGENT,
        false,
        1,
        Some(vec!["a".to_string()]),
        false,
    );
    let read_only = auth::create_scoped_token(JWT_SECRET, AGENT, false, 1, None, true);

    // A token scoped to database "a" cannot touch "b".
    let (status, body) = send(
        &app,
        "POST",
        "/v1/db/a/memories/batch",
        Some(json!({ "memories": [memory("scoped fact about kafka", "semantic", &[])] })),
        Some(&scoped),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    for (method, path, payload) in [
        ("GET", "/v1/db/b/recent", None),
        ("GET", "/v1/db/b/pins", None),
        ("GET", "/v1/db/b/conflicts", None),
        (
            "POST",
            "/v1/db/b/search/hybrid",
            Some(json!({ "query": "kafka" })),
        ),
        (
            "POST",
            "/v1/db/b/memories/batch",
            Some(json!({ "memories": [memory("x", "semantic", &[])] })),
        ),
    ] {
        let (status, _) = send(&app, method, path, payload, Some(&scoped)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}");
    }
    let (status, _) = send(&app, "GET", "/v1/db/a/recent", None, Some(&scoped)).await;
    assert_eq!(status, StatusCode::OK);

    // A read-only token searches but cannot write.
    let (status, body) = send(
        &app,
        "POST",
        "/v1/db/a/search/hybrid",
        Some(json!({ "query": "kafka" })),
        Some(&read_only),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["results"].as_array().unwrap().len(), 1, "{body}");
    let id = body["results"][0]["id"].as_str().unwrap().to_string();
    let (status, _) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(json!({ "query": "kafka" })),
        Some(&read_only),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(
        &app,
        "POST",
        "/v1/db/a/context",
        Some(json!({ "query": "kafka" })),
        Some(&read_only),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(
        &app,
        "POST",
        "/v1/db/a/memories/batch",
        Some(json!({ "memories": [memory("x", "semantic", &[])] })),
        Some(&read_only),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    for method in ["POST", "DELETE"] {
        let (status, _) = send(
            &app,
            method,
            &format!("/v1/db/a/memories/{id}/pin"),
            None,
            Some(&read_only),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} pin");
    }
}

#[tokio::test]
async fn agent_bound_tokens_only_reach_their_own_memories() {
    let (app, _tmp) = build_app(true);
    let mine = auth::create_token(JWT_SECRET, AGENT, false, 1);
    let theirs = auth::create_token(JWT_SECRET, OTHER_AGENT, false, 1);

    let (status, body) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": [memory("my private kafka note", "semantic", &[])] })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let id = body["ids"][0].as_str().unwrap().to_string();

    // Storing on behalf of another agent is refused.
    let (status, _) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": [memory("x", "semantic", &[])] })),
        Some(&theirs),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    for path in [
        format!("/v1/memories/{id}/history"),
        format!("/v1/memories/{id}/neighbors"),
    ] {
        let (status, _) = send(&app, "GET", &path, None, Some(&theirs)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{path}");
    }
    let (status, _) = send(
        &app,
        "POST",
        &format!("/v1/memories/{id}/pin"),
        None,
        Some(&theirs),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let (_, body) = send(&app, "GET", "/v1/recent", None, Some(&theirs)).await;
    assert!(body["memories"].as_array().unwrap().is_empty(), "{body}");
    let (_, body) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(json!({ "query": "kafka note" })),
        Some(&theirs),
    )
    .await;
    assert!(body["results"].as_array().unwrap().is_empty(), "{body}");
    let (status, _) = send(
        &app,
        "POST",
        "/v1/search/hybrid",
        Some(json!({ "query": "kafka note", "agent_id": AGENT })),
        Some(&theirs),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let (_, body) = send(&app, "GET", "/v1/recent", None, Some(&mine)).await;
    assert_eq!(ids_in(&body["memories"]), vec![id]);
}

#[tokio::test]
async fn storing_a_duplicate_returns_the_memory_that_holds_it() {
    let (app, _tmp) = build_app(false);
    let body = json!({
        "agent_id": AGENT,
        "memory_type": "semantic",
        "content": "The deploy pipeline runs on GitHub Actions",
    });
    let (status, first) = send(
        &app,
        "POST",
        "/v1/db/dup/memories",
        Some(body.clone()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(first["status"], "stored");
    let (status, again) = send(&app, "POST", "/v1/db/dup/memories", Some(body), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["status"], "duplicate");
    assert_eq!(
        again["id"], first["id"],
        "the existing memory, not a new id"
    );
    assert_eq!(again["duplicate_of"], first["id"]);
    let id = again["id"].as_str().unwrap();
    let (status, fetched) = send(
        &app,
        "GET",
        &format!("/v1/db/dup/memories/{id}"),
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "the returned id can be fetched");
    assert_eq!(
        fetched["content"],
        "The deploy pipeline runs on GitHub Actions"
    );
}

#[tokio::test]
async fn health_reports_the_crate_version() {
    let (app, _tmp) = build_app(false);
    let (status, body) = send(&app, "GET", "/v1/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
}

/// A token bound to an agent reads that agent's memories and the shared ones,
/// whichever read endpoint it uses.
#[tokio::test]
async fn an_agent_token_never_reads_another_agents_memories() {
    let (app, _tmp) = build_app(true);
    let token = |agent: &str| auth::create_token(JWT_SECRET, agent, false, 1);
    let mut stored = Vec::new();
    for (agent, text) in [(AGENT, "mine: kestrels"), (OTHER_AGENT, "theirs: kestrels")] {
        let (status, body) = send(
            &app,
            "POST",
            "/v1/memories",
            Some(json!({ "agent_id": agent, "memory_type": "semantic", "content": text })),
            Some(&token(agent)),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        stored.push(body["id"].as_str().unwrap().to_string());
    }
    let mine = token(AGENT);
    for query in [
        "RECALL memories LIMIT 10",
        "RECALL memories WHERE content ~> \"kestrels\" LIMIT 10",
    ] {
        let (status, body) = send(
            &app,
            "POST",
            "/v1/recall",
            Some(json!({ "query": query })),
            Some(&mine),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["memory_count"], 1, "{query}: {body}");
        assert!(!body["context"].as_str().unwrap().contains("theirs"));
    }
    let (status, body) = send(
        &app,
        "POST",
        "/v1/search",
        Some(json!({ "query": "kestrels", "k": 10 })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(ids_in(&body["results"]), [stored[0].clone()]);
    let (status, _) = send(
        &app,
        "POST",
        "/v1/recall",
        Some(json!({ "query": "RECALL memories", "agent_id": OTHER_AGENT })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn situations_and_outcomes_go_through_the_api() {
    let (app, _tmp) = build_app(true);
    let mine = auth::create_token(JWT_SECRET, AGENT, false, 1);
    let theirs = auth::create_token(JWT_SECRET, OTHER_AGENT, false, 1);
    let read_only = auth::create_scoped_token(JWT_SECRET, AGENT, false, 1, None, true);
    let when = "someone changes a large table";

    let mut rule = memory("Add new columns as nullable first.", "procedural", &[]);
    rule["situations"] = json!([when, when]);
    let (status, body) = send(
        &app,
        "POST",
        "/v1/memories",
        Some(rule.clone()),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let id = body["id"].as_str().unwrap().to_string();
    rule["content"] = json!("Doctor Osei checks every sum by hand.");
    let (status, body) = send(
        &app,
        "POST",
        "/v1/memories/batch",
        Some(json!({ "memories": [rule] })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let other = body["ids"][0].as_str().unwrap().to_string();

    let uri = format!("/v1/memories/{id}");
    let (_, body) = send(&app, "GET", &uri, None, Some(&mine)).await;
    assert_eq!(body["situations"], json!([when]));
    let change = json!({ "situations": ["guests arrive early"] });
    let (status, body) = send(&app, "PATCH", &uri, Some(change), Some(&mine)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["situations"], json!(["guests arrive early"]));
    let (status, _) = send(
        &app,
        "PATCH",
        &uri,
        Some(json!({ "situations": "one" })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A replacement is for the same situations unless it says otherwise.
    let (status, body) = send(
        &app,
        "POST",
        &format!("{uri}/supersede"),
        Some(json!({ "content": "Add new columns with a default." })),
        Some(&mine),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let id = body["id"].as_str().unwrap().to_string();
    let (_, body) = send(
        &app,
        "GET",
        &format!("/v1/memories/{id}"),
        None,
        Some(&mine),
    )
    .await;
    assert_eq!(body["situations"], json!(["guests arrive early"]));

    let outcome = json!({
        "shown": [id, other],
        "reply": "Add new columns with a default. Doctor Osei checks every sum by hand."
    });
    let post = |token| {
        send(
            &app,
            "POST",
            "/v1/context/outcome",
            Some(outcome.clone()),
            Some(token),
        )
    };
    let (status, body) = post(&mine).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!((&body["shown"], &body["used"]), (&json!(2), &json!(2)));
    assert_eq!(post(&theirs).await.0, StatusCode::FORBIDDEN);
    assert_eq!(post(&read_only).await.0, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn something_to_do_later_is_listed_shown_and_closed() {
    let (app, _tmp) = build_app(true);
    let mine = auth::create_token(JWT_SECRET, AGENT, false, 1);
    let theirs = auth::create_token(JWT_SECRET, OTHER_AGENT, false, 1);
    let read_only = auth::create_scoped_token(JWT_SECRET, AGENT, false, 1, None, true);

    let mut bad = memory("Renew the domain", "semantic", &[]);
    bad["intention"] = json!({ "due": "soon" });
    let (status, _) = send(&app, "POST", "/v1/memories", Some(bad), Some(&mine)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let mut todo = memory("Renew the domain", "semantic", &[]);
    todo["intention"] = json!({ "due": "2020-01-31T09:30:00Z", "expires": "2090-01-01" });
    let (status, body) = send(&app, "POST", "/v1/memories", Some(todo), Some(&mine)).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let id = body["id"].as_str().unwrap().to_string();

    let (_, body) = send(&app, "GET", "/v1/intentions", None, Some(&read_only)).await;
    assert_eq!(body["intentions"][0]["id"], id.as_str(), "{body}");
    assert_eq!(body["intentions"][0]["intention"]["state"], "waiting");
    let (_, body) = send(&app, "GET", "/v1/intentions", None, Some(&theirs)).await;
    assert_eq!(body["intentions"], json!([]));

    let ask = json!({ "query": "what is for lunch" });
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask), Some(&mine)).await;
    assert_eq!(body["memories"][0]["reason"], "due", "{body}");
    let version = body["memories"][0]["version"].clone();
    let ask = json!({
        "query": "what is for lunch",
        "in_view": [{ "id": id, "version": version }],
    });
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask.clone()), Some(&mine)).await;
    assert_eq!(body["memories"], json!([]), "{body}");
    assert_eq!(body["corrections"], json!([]));

    let uri = format!("/v1/memories/{id}/intention");
    let done = json!({ "state": "done" });
    for (token, want) in [
        (&theirs, StatusCode::FORBIDDEN),
        (&read_only, StatusCode::FORBIDDEN),
        (&mine, StatusCode::OK),
    ] {
        let (status, body) = send(&app, "POST", &uri, Some(done.clone()), Some(token)).await;
        assert_eq!(status, want, "{body}");
    }
    let bad = json!({ "state": "moved" });
    let (status, _) = send(&app, "POST", &uri, Some(bad), Some(&mine)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask), Some(&mine)).await;
    assert_eq!(body["corrections"][0]["now"]["intention"]["state"], "done");
    let (_, body) = send(&app, "GET", "/v1/intentions", None, Some(&mine)).await;
    assert_eq!(body["intentions"], json!([]));
    let closed = "/v1/intentions?closed=true";
    let (_, body) = send(&app, "GET", closed, None, Some(&mine)).await;
    assert_eq!(body["intentions"][0]["intention"]["state"], "done");
}

#[tokio::test]
async fn a_memory_in_view_that_was_replaced_is_corrected_once() {
    let (app, _tmp) = build_app(false);
    let old = memory("Deploys go out on Friday", "semantic", &["scope:always"]);
    let (_, body) = send(&app, "POST", "/v1/memories", Some(old), None).await;
    let old = body["id"].as_str().unwrap().to_string();
    let ask = |in_view: Value| json!({ "query": "when do deploys go out", "in_view": in_view });
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask(json!([]))), None).await;
    let shown = body["memories"][0]["version"].clone();
    assert!(shown.is_string(), "{body}");

    let new = json!({ "content": "Deploys go out on Monday" });
    let uri = format!("/v1/memories/{old}/supersede");
    let (status, body) = send(&app, "POST", &uri, Some(new), None).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let view = json!([{ "id": old, "version": shown }]);
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask(view)), None).await;
    let c = &body["corrections"][0];
    assert_eq!(c["change"], "replaced", "{body}");
    assert_eq!(c["now"]["content"], "Deploys go out on Monday");
    let view = json!([
        { "id": old, "version": c["version"] },
        { "id": c["now"]["id"], "version": c["now"]["version"] },
    ]);
    let (_, body) = send(&app, "POST", "/v1/context", Some(ask(view)), None).await;
    assert_eq!(body["corrections"], json!([]));
    let bad = json!({ "query": "x", "in_view": ["x"] });
    let (status, _) = send(&app, "POST", "/v1/context", Some(bad), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// A token no owner check limits.
fn admin_token() -> String {
    auth::create_token(JWT_SECRET, "", true, 1)
}

async fn store_for(app: &axum::Router, agent: &str, user: Option<&str>, text: &str) -> String {
    let mut body = json!({ "agent_id": agent, "memory_type": "semantic", "content": text });
    if let Some(user) = user {
        body["user_id"] = json!(user);
    }
    let (status, body) = send(
        app,
        "POST",
        "/v1/memories",
        Some(body),
        Some(&admin_token()),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    body["id"].as_str().unwrap().to_string()
}

const NOBODY: &str = "00000000-0000-0000-0000-000000000000";
const USER: &str = "00000000-0000-0000-0000-0000000000a1";
const OTHER_USER: &str = "00000000-0000-0000-0000-0000000000a2";

/// The owners of a turn: the request's, else the token's agent, else nobody.
#[tokio::test]
async fn a_turn_sees_and_stores_only_what_its_owners_may() {
    let (app, _tmp) = build_app(true);
    let shared = store_for(&app, NOBODY, None, "the kestrel nests on the north cliff").await;
    let mine = store_for(&app, AGENT, None, "my kestrel nests on the north cliff").await;
    let users = store_for(
        &app,
        AGENT,
        Some(USER),
        "her kestrel nests on the north cliff",
    )
    .await;
    store_for(
        &app,
        OTHER_AGENT,
        None,
        "their kestrel nests on the north cliff",
    )
    .await;

    let bound = auth::create_token(JWT_SECRET, AGENT, false, 1);
    let open = auth::create_token(JWT_SECRET, "", false, 1);
    let cases = [
        (&bound, None, AGENT, vec![&shared, &mine]),
        (&bound, Some(USER), AGENT, vec![&shared, &mine, &users]),
        (&open, None, NOBODY, vec![&shared]),
    ];
    // All the reads come first, so that no stored turn is among the results.
    for (token, user, agent, expected) in &cases {
        let mut turn = json!({
            "user_message": "the kestrel nests on the north cliff",
            "store": false,
        });
        if let Some(user) = user {
            turn["user_id"] = json!(user);
        }
        let (status, body) = send(&app, "POST", "/v1/process_turn", Some(turn), Some(token)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let mut got = ids_in(&body["context"]);
        got.sort();
        let mut expected: Vec<String> = expected.iter().map(|id| id.to_string()).collect();
        expected.sort();
        assert_eq!(got, expected, "agent {agent}, user {user:?}");
    }
    for (token, user, agent, _) in &cases {
        let mut turn = json!({ "user_message": format!("noted for {agent} and {user:?}") });
        if let Some(user) = user {
            turn["user_id"] = json!(user);
        }
        let (status, body) = send(&app, "POST", "/v1/process_turn", Some(turn), Some(token)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let id = body["episodic_id"].as_str().unwrap();
        let (_, stored) = send(
            &app,
            "GET",
            &format!("/v1/memories/{id}"),
            None,
            Some(&admin_token()),
        )
        .await;
        assert_eq!(stored["agent_id"], *agent);
        assert_eq!(stored["user_id"], user.unwrap_or(NOBODY));
    }
}

/// What one user was already served is still new to another user of the agent.
#[tokio::test]
async fn each_user_has_their_own_delta() {
    let (app, _tmp) = build_app(true);
    let shared = store_for(&app, NOBODY, None, "the kestrel nests on the north cliff").await;
    let token = auth::create_token(JWT_SECRET, AGENT, false, 1);
    for (user, added) in [(USER, true), (OTHER_USER, true), (USER, false)] {
        let (status, body) = send(
            &app,
            "POST",
            "/v1/process_turn",
            Some(json!({
                "user_message": "the kestrel nests on the north cliff",
                "user_id": user,
                "store": false,
            })),
            Some(&token),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let expected = if added { json!([shared]) } else { json!([]) };
        assert_eq!(body["delta_added"], expected, "{user}: {body}");
    }
}

/// An edge can retire a memory, so both ends must be the caller's own; and
/// history shows only the versions the caller may see.
#[tokio::test]
async fn edges_and_history_stay_within_the_callers_memories() {
    let (app, _tmp) = build_app(true);
    let mine = store_for(&app, AGENT, None, "the gate code is 1111").await;
    let older = store_for(&app, AGENT, None, "kestrels eat voles").await;
    let theirs = store_for(&app, OTHER_AGENT, None, "the vault code is 2222").await;
    let token = auth::create_token(JWT_SECRET, AGENT, false, 1);
    let link = |source: &str, target: &str| {
        Some(json!({ "source": source, "target": target, "edge_type": "supersedes" }))
    };
    let missing = uuid::Uuid::new_v4().to_string();
    for (source, target, expected) in [
        (&mine, &theirs, StatusCode::FORBIDDEN),
        (&theirs, &mine, StatusCode::FORBIDDEN),
        (&mine, &missing, StatusCode::NOT_FOUND),
        (&mine, &older, StatusCode::CREATED),
    ] {
        let (status, body) = send(
            &app,
            "POST",
            "/v1/edges",
            link(source, target),
            Some(&token),
        )
        .await;
        assert_eq!(status, expected, "{body}");
    }

    // An edge across agents that is already there, as an admin may make one.
    let (status, _) = send(
        &app,
        "POST",
        "/v1/edges",
        link(&older, &theirs),
        Some(&admin_token()),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let uri = format!("/v1/memories/{mine}/history");
    let (_, body) = send(&app, "GET", &uri, None, Some(&token)).await;
    assert_eq!(ids_in(&body["history"]), std::slice::from_ref(&older));
    let (_, body) = send(&app, "GET", &uri, None, Some(&admin_token())).await;
    assert_eq!(ids_in(&body["history"]), [older, theirs]);
}

/// A statement that a query cannot run is the caller's mistake, and says so.
#[tokio::test]
async fn statements_a_query_cannot_run_are_bad_requests() {
    let (app, _tmp) = build_app(false);
    let id = batch(
        &app,
        "/v1",
        vec![memory("kestrels hover over fields", "semantic", &[])],
    )
    .await
    .remove(0);
    for (query, instead) in [
        (format!("FORGET {id}"), "DELETE /v1/memories/{id}"),
        (format!("RELATE {id} -> {id} AS related"), "POST /v1/edges"),
        (
            "CONSOLIDATE WHERE type = semantic".into(),
            "POST /v1/consolidate",
        ),
        (
            format!("TRAVERSE {id} DEPTH 1 WHERE type = semantic"),
            "edge_type",
        ),
    ] {
        let (status, body) = send(
            &app,
            "POST",
            "/v1/recall",
            Some(json!({ "query": query })),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert!(
            body["error"].as_str().unwrap().contains(instead),
            "{query}: {body}"
        );
    }
    let (status, _) = send(&app, "GET", &format!("/v1/memories/{id}"), None, None).await;
    assert_eq!(status, StatusCode::OK, "FORGET deleted nothing");
}

/// A forgotten `user_id` must not put one user's memories in front of another.
#[tokio::test]
async fn a_search_that_names_no_user_never_mixes_users() {
    let (app, _tmp) = build_app(true);
    let token = admin_token();
    let shared = store_for(&app, NOBODY, None, "the ferry leaves from pier four").await;
    let first = store_for(&app, NOBODY, Some(USER), "her ferry leaves from pier nine").await;

    let ask = |path: &'static str, user: Option<&'static str>| {
        let (app, token) = (app.clone(), token.clone());
        async move {
            let mut body = match path {
                "/v1/recall" => json!({ "query": "RECALL memories LIMIT 10" }),
                _ => json!({ "query": "where does the ferry leave", "k": 10 }),
            };
            if let Some(user) = user {
                body["user_id"] = json!(user);
            }
            let (status, body) = send(&app, "POST", path, Some(body), Some(&token)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {body}");
            match path {
                "/v1/recall" => body["memory_count"].as_u64().unwrap() as usize,
                _ => ids_in(&body["results"]).len(),
            }
        }
    };
    let paths = ["/v1/recall", "/v1/search"];

    // One user: nobody to mix them up with, so nothing changes.
    for path in paths {
        assert_eq!(ask(path, None).await, 2, "{path}");
    }

    let second = store_for(&app, NOBODY, Some(OTHER_USER), "his ferry leaves at dawn").await;
    for path in paths {
        assert_eq!(ask(path, None).await, 1, "{path}");
        assert_eq!(ask(path, Some(USER)).await, 2, "{path}");
        assert_eq!(ask(path, Some("*")).await, 3, "{path}");
    }
    let (_, body) = send(
        &app,
        "POST",
        "/v1/search",
        Some(json!({ "query": "where does the ferry leave", "k": 10 })),
        Some(&token),
    )
    .await;
    assert_eq!(ids_in(&body["results"]), [shared]);

    // Erased, the second user no longer counts.
    let path = format!("/v1/memories/{second}");
    let (status, body) = send(&app, "DELETE", &path, None, Some(&token)).await;
    assert!(status.is_success(), "{body}");
    assert_eq!(ask("/v1/search", None).await, 2);
    assert!(!first.is_empty());
}

#[tokio::test]
async fn history_says_what_happened_to_a_memory() {
    let (app, _tmp) = build_app(true);
    let token = admin_token();
    let old = store_for(&app, NOBODY, None, "the workshop opens at nine").await;
    let (status, body) = send(
        &app,
        "POST",
        &format!("/v1/memories/{old}/supersede"),
        Some(json!({ "content": "summer hours begin, doors at seven" })),
        Some(&token),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let new = body["id"].clone();
    let path = format!("/v1/memories/{old}/history");
    let (status, body) = send(&app, "GET", &path, None, Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let changes = body["changes"].as_array().unwrap();
    assert_eq!(changes.len(), 1, "{body}");
    assert_eq!(changes[0]["what"], "replaced");
    assert_eq!(changes[0]["by"], "request");
    assert_eq!(changes[0]["other"], new);
    assert!(changes[0]["at"].as_u64().unwrap() > 0);
}
