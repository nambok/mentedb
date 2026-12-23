//! Things to do later: `GET /intentions` and `POST /memories/{id}/intention`,
//! and the `intention` field of a stored memory.
use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Path, Query};
use axum::routing::{get, post};
use axum::{Json, Router};
use mentedb::IntentionChange;
use mentedb_core::MemoryNode;
use mentedb_core::error::MenteError;
use mentedb_core::intention::{Intention, parse_time};
use mentedb_core::types::{Timestamp, UserId};
use serde_json::{Value, json};

use crate::databases::Db;
use crate::error::ApiError;
use crate::handlers::{memory_id_param, memory_node_to_json, parse_optional_uuid};
use crate::handlers_memory::{
    Caller, body_str, engine_error, load_owned, now_micros, scope_agent, string_array, task_failed,
};
use crate::state::AppState;

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/intentions", get(list))
        .route("/memories/{id}/intention", post(change))
}

/// A time field: microseconds, or text such as 2026-01-31T09:30:00Z.
fn time_field(obj: &Value, field: &str) -> Result<Option<Timestamp>, ApiError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .or_else(|| v.as_str().and_then(parse_time))
            .map(Some)
            .ok_or_else(|| {
                ApiError::BadRequest(format!(
                    "'{field}' must be microseconds or a time such as 2026-01-31T09:30:00Z"
                ))
            }),
    }
}

/// The `intention` object of a memory to store: `when`, `due`, `expires`.
pub(crate) fn parse_intention(req: &Value) -> Result<Option<Intention>, ApiError> {
    let Some(obj) = req.get("intention").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let intention = Intention {
        when: body_str(obj, "when"),
        due: time_field(obj, "due")?,
        expires: time_field(obj, "expires")?,
        ..Intention::default()
    };
    let has_moment = !string_array(req, "situations")?.is_empty();
    if intention.when.is_none() && intention.due.is_none() && !has_moment {
        return Err(ApiError::BadRequest(
            "'intention' must be an object with 'when' or 'due'".into(),
        ));
    }
    Ok(Some(intention))
}

pub(crate) fn intention_to_json(node: &MemoryNode) -> Value {
    let Some(i) = &node.intention else {
        return Value::Null;
    };
    json!({
        "state": i.state_at(now_micros()).as_str(),
        "when": i.when,
        "due": i.due,
        "expires": i.ends(),
        "shown_count": i.shown_count,
        "last_shown": i.last_shown,
        "changed_at": i.changed_at,
    })
}

/// Things to do later, open ones by default. Query: `closed=true` adds those
/// done, cancelled and expired; `agent_id`, `user_id`.
async fn list(
    agent: Caller,
    db: Db,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<Value>, ApiError> {
    let ids = json!({ "agent_id": query.get("agent_id"), "user_id": query.get("user_id") });
    let agent_scope = scope_agent(&agent, parse_optional_uuid(&ids, "agent_id")?)?;
    let user_scope = parse_optional_uuid(&ids, "user_id")?.map(UserId);
    let closed = query.get("closed").is_some_and(|v| v == "true" || v == "1");
    let handle = db.handle.clone();
    let found =
        tokio::task::spawn_blocking(move || handle.intentions(agent_scope, user_scope, closed))
            .await
            .map_err(task_failed)?;
    let found: Vec<Value> = found.iter().map(memory_node_to_json).collect();
    Ok(Json(json!({ "database": db.name, "intentions": found })))
}

/// Say what became of something to do later. Body: `state` (done, cancelled,
/// waiting or moved), and for moved the new `when`, `due` and `situations`.
async fn change(
    agent: Caller,
    db: Db,
    Path(params): Path<HashMap<String, String>>,
    Json(req): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let id = memory_id_param(&params)?;
    let node = load_owned(&agent, &db, id)?;
    if node.intention.is_none() {
        return Err(ApiError::BadRequest(format!(
            "memory {id} is not something to do later"
        )));
    }
    let change = IntentionChange::from_words(
        &body_str(&req, "state").unwrap_or_default(),
        body_str(&req, "when"),
        time_field(&req, "due")?,
        string_array(&req, "situations")?,
    )
    .map_err(|e| ApiError::BadRequest(e.into()))?;
    let handle = db.handle.clone();
    let node = tokio::task::spawn_blocking(move || handle.change_intention(id, &change))
        .await
        .map_err(task_failed)?
        .map_err(|e| match e {
            MenteError::MemoryNotFound(_) => ApiError::NotFound(format!("memory {id} not found")),
            e => engine_error("change intention", e),
        })?;
    Ok(Json(memory_node_to_json(&node)))
}
