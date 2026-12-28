//! What happened to a memory is on record: every kind of change leaves one
//! entry with who and which other memory, and none of it is text.

use mentedb::hosting::MemoryPatch;
use mentedb::prelude::*;
use mentedb::{Change, ChangeKind, ChangedBy, EraseOptions};

fn vector(seed: f32) -> Vec<f32> {
    (0..16).map(|i| (seed * (i + 1) as f32).sin()).collect()
}

fn node(text: &str, seed: f32) -> MemoryNode {
    MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        text.to_string(),
        vector(seed),
    )
}

fn store(db: &MenteDb, text: &str, seed: f32) -> MemoryId {
    let n = node(text, seed);
    let id = n.id;
    db.store(n).unwrap();
    id
}

fn seen(db: &MenteDb, id: MemoryId) -> Vec<(ChangeKind, ChangedBy, Option<MemoryId>)> {
    let changes = db.get_memory(id).unwrap().changes;
    assert!(changes.windows(2).all(|w| w[0].at <= w[1].at));
    changes
        .into_iter()
        .map(|c: Change| (c.what, c.by, c.other))
        .collect()
}

#[test]
fn every_change_leaves_one_entry() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let by_request = |what, other| (what, ChangedBy::Request, other);

    let ended = store(&db, "The kiln is rented", 1.0);
    assert!(seen(&db, ended).is_empty());
    db.invalidate_memory(ended, 5).unwrap();
    assert_eq!(seen(&db, ended), [by_request(ChangeKind::Ended, None)]);
    let reopen = MemoryPatch {
        valid_until: Some(None),
        ..MemoryPatch::default()
    };
    db.update_memory_fields(ended, &reopen).unwrap();
    // Nothing to reopen the second time.
    db.update_memory_fields(ended, &reopen).unwrap();
    assert_eq!(
        seen(&db, ended),
        [
            by_request(ChangeKind::Ended, None),
            by_request(ChangeKind::Reopened, None)
        ]
    );

    let old = store(&db, "The workshop opens at nine", 2.0);
    let new = node("Doors are at seven now that summer is here", 3.0);
    let new = db.supersede_memory(old, new, 9).unwrap();
    assert_eq!(
        seen(&db, old),
        [by_request(ChangeKind::Replaced, Some(new))]
    );
    assert!(seen(&db, new).is_empty());

    // Written again with other words, by somebody whose copy knows nothing of
    // what happened before.
    let mut again = db.get_memory(old).unwrap();
    again.changes.clear();
    again.content = "The workshop opens at half past nine".to_string();
    db.store(again).unwrap();
    assert_eq!(
        seen(&db, old),
        [
            by_request(ChangeKind::Replaced, Some(new)),
            by_request(ChangeKind::Edited, None)
        ]
    );

    // Being read is not a change.
    db.recall_similar(&vector(3.0), 3).unwrap();
    assert!(seen(&db, new).is_empty());

    drop(db);
    let db = MenteDb::open(dir.path()).unwrap();
    assert_eq!(seen(&db, old).len(), 2);
}

#[test]
fn the_engine_says_when_it_was_its_own_doing() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let old = store(&db, "The harbor pilot is called Runa", 4.0);
    let mut right = node("The harbor pilot is called Sefa", 4.01);
    right.memory_type = MemoryType::Correction;
    let new = right.id;
    db.store(right).unwrap();
    assert_eq!(
        seen(&db, old),
        [(ChangeKind::Replaced, ChangedBy::Engine, Some(new))]
    );
}

#[test]
fn the_list_does_not_grow_without_end_and_holds_no_text_of_an_erased_memory() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let id = store(&db, "The ferry runs every hour", 5.0);
    for i in 0..60u64 {
        let patch = MemoryPatch {
            valid_until: Some((i % 2 == 0).then_some(i + 1)),
            ..MemoryPatch::default()
        };
        db.update_memory_fields(id, &patch).unwrap();
    }
    assert_eq!(seen(&db, id).len(), mentedb_core::change::MAX_CHANGES);

    let secret = "The spare key is under the third flower pot";
    let old = store(&db, secret, 6.0);
    let new = db
        .supersede_memory(old, node("There is no spare key any more", 7.0), 9)
        .unwrap();
    db.supersede_memory(new, node("A spare key is with the neighbor", 8.0), 10)
        .unwrap();
    let receipt = db.erase(old, EraseOptions::default()).unwrap();
    assert!(!receipt.verification.unwrap().residual_found);
    let kept = serde_json::to_string(&db.get_memory(new).unwrap().changes).unwrap();
    assert!(!kept.contains("flower pot"), "{kept}");
}
