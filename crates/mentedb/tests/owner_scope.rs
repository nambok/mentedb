//! Writes leave other owners' memories as they are, and queries say so when
//! they cannot do what was asked.

use mentedb::MenteDb;
use mentedb_core::edge::EdgeType;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};

fn open() -> (MenteDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    (MenteDb::open(dir.path()).unwrap(), dir)
}

fn fact(user: UserId, kind: MemoryType, text: &str, embedding: Vec<f32>) -> MemoryNode {
    MemoryNode::new(AgentId::nil(), kind, text.into(), embedding).with_user_id(user)
}

#[test]
fn a_users_copy_or_correction_leaves_the_shared_fact_alone() {
    let (db, _dir) = open();
    let user = UserId::new();
    let vector = vec![1.0, 0.0, 0.0, 0.0];
    let shared = fact(
        UserId::nil(),
        MemoryType::Semantic,
        "The door code is 1111",
        vector.clone(),
    );
    let id = shared.id;
    let confidence = shared.confidence;
    db.store(shared).unwrap();
    for (kind, text) in [
        (MemoryType::Semantic, "The door code is 1111"),
        (MemoryType::Correction, "The door code is 2222"),
    ] {
        let own = fact(user, kind, text, vector.clone());
        let own_id = own.id;
        db.store(own).unwrap();
        let now = db.get_memory(id).unwrap();
        assert_eq!(now.valid_until, None, "{text}");
        assert_eq!(now.confidence, confidence, "{text}");
        assert!(
            db.supersession_history(own_id, 5)
                .unwrap()
                .iter()
                .all(|m| m.user_id == user),
            "{text}"
        );
    }
}

fn link(db: &MenteDb, source: MemoryId, target: MemoryId, edge_type: EdgeType) {
    db.relate(MemoryEdge {
        source,
        target,
        edge_type,
        weight: 1.0,
        created_at: 1,
        valid_from: None,
        valid_until: None,
        label: None,
    })
    .unwrap();
}

#[test]
fn traverse_follows_only_the_edges_asked_for() {
    let (db, _dir) = open();
    let ids: Vec<MemoryId> = (0..4)
        .map(|i| {
            let mut v = vec![0.0; 4];
            v[i] = 1.0;
            let node = fact(UserId::nil(), MemoryType::Semantic, &format!("note {i}"), v);
            let id = node.id;
            db.store(node).unwrap();
            id
        })
        .collect();
    link(&db, ids[0], ids[1], EdgeType::Caused);
    link(&db, ids[1], ids[2], EdgeType::Caused);
    link(&db, ids[0], ids[3], EdgeType::Supports);
    let walk = |condition: &str| {
        let mut found: Vec<MemoryId> = db
            .query(&format!("TRAVERSE {} DEPTH 3{condition}", ids[0]))
            .unwrap()
            .iter()
            .map(|s| s.memory.id)
            .collect();
        found.sort();
        found
    };
    let sorted = |mut v: Vec<MemoryId>| {
        v.sort();
        v
    };
    assert_eq!(walk(""), sorted(ids.clone()));
    assert_eq!(walk(" WHERE edge_type = caused"), sorted(ids[..3].to_vec()));
    assert_eq!(
        walk(" WHERE edge_type = supports"),
        sorted(vec![ids[0], ids[3]])
    );
    for condition in [
        "WHERE type = semantic",
        "WHERE edge_type = caused AND type = semantic",
        "WHERE edge_type != caused",
        "LIMIT 1",
    ] {
        let query = format!("TRAVERSE {} DEPTH 3 {condition}", ids[0]);
        assert!(db.query(&query).is_err(), "{condition}");
    }
}

#[test]
fn statements_a_query_cannot_run_are_errors_and_change_nothing() {
    let (db, _dir) = open();
    let node = fact(
        UserId::nil(),
        MemoryType::Semantic,
        "kestrels hover",
        vec![1.0, 0.0],
    );
    let id = node.id;
    db.store(node).unwrap();
    for (query, instead) in [
        (format!("FORGET {id}"), "forget"),
        (format!("RELATE {id} -> {id} AS related"), "relate"),
        (
            "CONSOLIDATE WHERE type = semantic".to_string(),
            "consolidate_cluster",
        ),
    ] {
        let error = db.query(&query).unwrap_err().to_string();
        assert!(error.contains(instead), "{error}");
        assert!(db.recall(&query).is_err());
    }
    assert!(db.get_memory(id).is_ok());
}
