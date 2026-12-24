//! Nodes of a sharded cluster only listen to each other.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::middleware;
use mentedb_server::auth::{self, NodeAuth, TokenVerifier};
use mentedb_server::cluster::{Cluster, GOSSIP_PATH};
use mentedb_server::routes;
use mentedb_server::state::AppState;
use serde_json::json;
use tempfile::TempDir;
use tower::ServiceExt;

const SECRET: &str = "cluster-test-secret";
const PUBLIC_KEY: &str = "MCowBQYDK2VwAyEAGb9ECWmEzf6FQbrBZ9w7lshQhqowtrbLDFw4rXAxZuE=";

struct TestNode {
    cluster: Cluster,
    app: axum::Router,
    addr: String,
    _tmp: TempDir,
}

/// A node listening on a local port, gossiping only when told to.
async fn node(
    id: &str,
    seeds: Vec<String>,
    verifier: Option<TokenVerifier>,
    secret: Option<&str>,
) -> TestNode {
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
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let cluster = Cluster::new(
        id.into(),
        addr.clone(),
        seeds,
        NodeAuth::new(verifier.as_ref(), secret),
    );
    let state = Arc::new(AppState {
        db: databases.default_db(),
        databases: databases.clone(),
        verifier: verifier.map(Arc::new),
        spaces: Arc::new(tokio::sync::RwLock::new(mentedb_core::SpaceManager::new())),
        jwt_secret: secret.map(String::from),
        admin_key: None,
        start_time: Instant::now(),
        extraction_config: None,
        auto_extract: false,
        extraction_tx: None,
        cluster: Some(cluster.clone()),
        turn_trackers: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
    });
    let app = routes::build_router(state.clone()).layer(middleware::from_fn_with_state(
        state.clone(),
        auth::auth_middleware,
    ));
    let served = app.clone();
    tokio::spawn(async move { axum::serve(listener, served).await });
    TestNode {
        cluster,
        app,
        addr,
        _tmp: tmp,
    }
}

fn shared(secret: &str) -> Option<TokenVerifier> {
    Some(TokenVerifier::shared_secret(secret))
}

/// Try to add a node by gossip.
async fn announce(to: &TestNode, token: Option<&str>) -> StatusCode {
    let mut req = Request::post(GOSSIP_PATH).header("content-type", "application/json");
    if let Some(t) = token {
        req = req.header("authorization", format!("Bearer {t}"));
    }
    let view = json!([
        { "id": "new", "addr": "http://127.0.0.1:1", "incarnation": 1, "departed": false }
    ]);
    let req = req.body(Body::from(view.to_string())).unwrap();
    to.app.clone().oneshot(req).await.unwrap().status()
}

#[tokio::test]
async fn gossip_needs_an_admin_token_when_auth_is_on() {
    let a = node("a", vec![], shared(SECRET), Some(SECRET)).await;
    let plain = auth::create_token(SECRET, "", false, 1);
    let foreign = auth::create_token("another-secret", "", true, 1);
    for token in [None, Some("nonsense"), Some(&*plain), Some(&*foreign)] {
        assert_eq!(announce(&a, token).await, StatusCode::UNAUTHORIZED);
    }
    assert_eq!(a.cluster.live_node_count().await, 1, "nobody was added");

    let admin = auth::create_token(SECRET, "", true, 1);
    assert_eq!(announce(&a, Some(&admin)).await, StatusCode::OK);
    assert_eq!(a.cluster.live_node_count().await, 2);
}

#[tokio::test]
async fn nodes_with_the_same_secret_find_each_other() {
    // With an issuer and audience too, which the nodes' own tokens must carry.
    let verifier = || {
        shared(SECRET)
            .map(|v| v.with_issuer_audience(Some("issuer".into()), Some("audience".into())))
    };
    let a = node("a", vec![], verifier(), Some(SECRET)).await;
    let b = node("b", vec![a.addr.clone()], verifier(), Some(SECRET)).await;
    b.cluster.gossip_once().await;
    assert_eq!(a.cluster.live_node_count().await, 2);
    assert_eq!(b.cluster.live_node_count().await, 2);

    let stranger = node("c", vec![a.addr.clone()], shared("other"), Some("other")).await;
    stranger.cluster.gossip_once().await;
    assert_eq!(a.cluster.live_node_count().await, 2);
    assert_eq!(stranger.cluster.live_node_count().await, 1);
}

#[tokio::test]
async fn a_public_key_alone_lets_no_node_in_and_a_secret_beside_it_does() {
    let key = || Some(TokenVerifier::public_key_text(PUBLIC_KEY).unwrap());
    let admin = auth::create_token(SECRET, "", true, 1);
    let closed = node("a", vec![], key(), None).await;
    assert_eq!(announce(&closed, None).await, StatusCode::UNAUTHORIZED);
    assert_eq!(
        announce(&closed, Some(&admin)).await,
        StatusCode::UNAUTHORIZED
    );

    let a = node("a", vec![], key(), Some(SECRET)).await;
    let b = node("b", vec![a.addr.clone()], key(), Some(SECRET)).await;
    b.cluster.gossip_once().await;
    assert_eq!(a.cluster.live_node_count().await, 2);
}

#[tokio::test]
async fn without_auth_gossip_stays_open() {
    let a = node("a", vec![], None, None).await;
    let b = node("b", vec![a.addr.clone()], None, None).await;
    b.cluster.gossip_once().await;
    assert_eq!(a.cluster.live_node_count().await, 2);
}
