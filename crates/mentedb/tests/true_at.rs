//! A list and a search say the same about what is true: now, or `AS OF` a time.

use mentedb::MenteDb;
use mentedb::prelude::*;

const DAY: u64 = 86_400_000_000;

fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}

fn fact(content: &str, at: u64) -> MemoryNode {
    let mut n = MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        content.into(),
        vec![1.0, 0.1, 0.0, 0.0],
    );
    n.created_at = at;
    n.tags = vec!["city".into()];
    n
}

/// Each question about the city, asked as a list in every way the engine has.
fn answers(db: &MenteDb, as_of: Option<u64>) -> Vec<(String, Vec<String>)> {
    let at = as_of.map(|t| format!(" AS OF {t}")).unwrap_or_default();
    [
        "",
        "WHERE type = semantic",
        r#"WHERE tag = "city""#,
        r#"WHERE tag = "city" AND type = semantic"#,
        "WHERE created > 0",
        "WHERE type = semantic OR type = correction",
        r#"WHERE content CONTAINS "Ana lives""#,
    ]
    .iter()
    .flat_map(|w| {
        ["", " ORDER BY salience DESC", " ORDER BY created ASC"]
            .map(|order| format!("RECALL memories {w}{order} LIMIT 50{at}"))
    })
    .map(|q| {
        let mut found: Vec<String> = db
            .query(&q)
            .unwrap_or_else(|e| panic!("{q}: {e}"))
            .into_iter()
            .map(|sm| sm.memory.content)
            .collect();
        found.sort();
        (q, found)
    })
    .collect()
}

#[test]
fn a_list_shows_what_was_true_then() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let now = now_us();
    let (first, second) = (now - 30 * DAY, now - 10 * DAY);

    let old = fact("Ana lives in Lisbon", first);
    let old_id = old.id;
    db.store(old).unwrap();
    db.invalidate_memory(old_id, second).unwrap();
    db.store(fact("Ana lives in Porto", second)).unwrap();

    for (at, city) in [
        (None, Some("Porto")),
        (Some(second + DAY), Some("Porto")),
        (Some(first + DAY), Some("Lisbon")),
        (Some(first - DAY), None),
    ] {
        let expected: Vec<String> = city
            .map(|c| format!("Ana lives in {c}"))
            .into_iter()
            .collect();
        for (q, found) in answers(&db, at) {
            assert_eq!(found, expected, "{q}");
        }
    }
}

#[test]
fn a_fact_that_was_only_linked_as_replaced_is_not_listed() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let now = now_us();
    let old = fact("Ana lives in Lisbon", now - 2 * DAY);
    let mut new = fact("Ana lives in Porto", now - DAY);
    new.embedding = vec![0.0, 0.0, 1.0, 0.0];
    let (old_id, new_id) = (old.id, new.id);
    db.store(old).unwrap();
    db.store(new).unwrap();
    assert_eq!(answers(&db, None)[0].1.len(), 2);
    let edge = MemoryEdge {
        source: new_id,
        target: old_id,
        edge_type: EdgeType::Supersedes,
        weight: 1.0,
        created_at: now - DAY,
        valid_from: None,
        valid_until: None,
        label: None,
    };
    db.relate(edge).unwrap();
    for (q, found) in answers(&db, None) {
        assert_eq!(found, ["Ana lives in Porto"], "{q}");
    }
    // A limit counts what is shown, not what was left out.
    assert_eq!(db.query("RECALL memories LIMIT 1").unwrap().len(), 1);
}

#[test]
fn a_filter_that_means_nothing_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    db.store(fact("Ana lives in Porto", now_us())).unwrap();
    for wrong in [
        "type > semantic",
        "tag > \"a\"",
        "tag = 5",
        "content = 5",
        "content > \"a\"",
        "created = \"yesterday\"",
        "created CONTAINS 5",
        "accessed > \"noon\"",
        "salience = \"high\"",
        "agent = \"ana\"",
    ] {
        for q in [
            format!("RECALL memories WHERE {wrong} LIMIT 5"),
            format!("RECALL memories WHERE type = semantic OR {wrong} LIMIT 5"),
        ] {
            assert!(db.query(&q).is_err(), "{q}");
        }
    }
    for left_over in [
        "RECALL tag:deployment LIMIT 5",
        r#"RECALL similar("deploy key") LIMIT 5"#,
        "RECALL memories LIMIT 5 WHERE type = semantic and then some",
        "RECALL memories LIMIT 5 LIMIT 6",
        "RECALL memories LIMIT",
    ] {
        assert!(db.query(left_over).is_err(), "{left_over}");
    }
    // The order of the clauses does not matter, and none is dropped.
    db.store(fact("Ana has a bicycle", now_us())).unwrap();
    let t = now_us() + DAY;
    for q in [
        format!("RECALL memories AS OF {t} ORDER BY created DESC LIMIT 1"),
        format!("RECALL memories LIMIT 1 ORDER BY created DESC AS OF {t}"),
        format!("RECALL memories LIMIT 1 AS OF {t} WHERE content CONTAINS \"bicycle\""),
    ] {
        let found = db.query(&q).unwrap();
        assert_eq!(found.len(), 1, "{q}");
        assert_eq!(found[0].memory.content, "Ana has a bicycle", "{q}");
    }
    // A text that looks like an id is a text, not a filter everything passes.
    let id = "6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11";
    for q in [
        format!(r#"RECALL memories WHERE tag = "{id}" LIMIT 5"#),
        format!(r#"RECALL memories WHERE content CONTAINS "{id}" LIMIT 5"#),
    ] {
        assert!(db.query(&q).unwrap().is_empty(), "{q}");
    }
}
