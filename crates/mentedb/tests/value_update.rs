//! The value-update supersession loop, end to end: storing a correction
//! with the same sentence frame must hide the outdated one from recall (the
//! live bug: "cortado" and "flat white" favorites coexisted and recall served
//! both).

use mentedb::MenteDb;
use mentedb::prelude::*;

fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}

#[test]
fn corrected_fact_supersedes_and_recall_serves_only_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let agent = AgentId::new();

    let mut old = MemoryNode::new(
        agent,
        MemoryType::Semantic,
        "The user's favorite coffee order is a cortado".into(),
        vec![1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    old.created_at = now_us();
    let old_id = old.id;
    db.store(old).unwrap();

    let mut new = MemoryNode::new(
        agent,
        MemoryType::Correction,
        "The user's favorite coffee order is a flat white".into(),
        vec![0.99, 0.08, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    new.created_at = now_us() + 1;
    let new_id = new.id;
    db.store(new).unwrap();

    let hits = db
        .recall_hybrid_at(
            &[1.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            Some("favorite coffee order"),
            5,
            now_us() + 10,
            None,
            None,
            None,
        )
        .unwrap();
    let ids: Vec<MemoryId> = hits.iter().map(|(id, _)| *id).collect();
    assert!(
        ids.contains(&new_id),
        "the corrected fact must be recallable"
    );
    assert!(
        !ids.contains(&old_id),
        "the superseded fact must be hidden from recall"
    );
}

#[test]
fn different_subjects_both_survive() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let agent = AgentId::new();

    let mut dog = MemoryNode::new(
        agent,
        MemoryType::Semantic,
        "My dog is allergic to chicken".into(),
        vec![1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    dog.created_at = now_us();
    let dog_id = dog.id;
    db.store(dog).unwrap();

    let mut cat = MemoryNode::new(
        agent,
        MemoryType::Semantic,
        "My cat is allergic to chicken".into(),
        vec![0.99, 0.08, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    cat.created_at = now_us() + 1;
    let cat_id = cat.id;
    db.store(cat).unwrap();

    let hits = db
        .recall_hybrid_at(
            &[1.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            Some("allergic to chicken"),
            5,
            now_us() + 10,
            None,
            None,
            None,
        )
        .unwrap();
    let ids: Vec<MemoryId> = hits.iter().map(|(id, _)| *id).collect();
    assert!(ids.contains(&dog_id), "the dog fact must survive");
    assert!(ids.contains(&cat_id), "the cat fact must survive");
}

/// Two facts on one sentence frame can both be true, so neither is hidden.
#[test]
fn facts_that_differ_in_a_name_both_stay() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let agent = AgentId::new();
    let mut ids = Vec::new();
    for (i, name) in ["Ana", "Ben"].iter().enumerate() {
        let mut n = MemoryNode::new(
            agent,
            MemoryType::Semantic,
            format!("My friend {name} works at the big hospital"),
            vec![1.0, 0.05 * i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        n.created_at = now_us() + i as u64;
        ids.push(n.id);
        db.store(n).unwrap();
    }
    for (name, id) in ["Ana", "Ben"].iter().zip(&ids) {
        assert!(!db.get_memory(*id).unwrap().is_invalidated(), "{name}");
        let hits = db
            .recall_hybrid_at(
                &[1.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                Some(&format!("where does {name} work")),
                5,
                now_us() + 10,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, *id, "{name}");
    }
}

/// A correction told in other words than what it corrects closes it all the
/// same: recall is not the only reader, lists go by `valid_until`.
#[test]
fn a_correction_in_other_words_closes_the_old_fact() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open(dir.path()).unwrap();
    let agent = AgentId::new();
    let put = |kind, text: &str, v: Vec<f32>| {
        let n = MemoryNode::new(agent, kind, text.into(), v);
        let id = n.id;
        db.store(n).unwrap();
        id
    };
    let old = put(
        MemoryType::Semantic,
        "Ropes in the big hall are retired after 400 days",
        vec![1.0, 0.0, 0.0, 0.0],
    );
    let other = put(
        MemoryType::Semantic,
        "The big hall opens at ten",
        vec![0.0, 1.0, 0.0, 0.0],
    );
    let new = put(
        MemoryType::Correction,
        "From now on 900 hours of use decide when a rope goes",
        vec![0.9, 0.3, 0.0, 0.0],
    );
    let closed = |id| db.get_memory(id).unwrap().is_invalidated();
    assert_eq!(
        [closed(old), closed(other), closed(new)],
        [true, false, false]
    );
    let before = db.supersession_history(new, 5).unwrap();
    assert_eq!(before.iter().map(|n| n.id).collect::<Vec<_>>(), [old]);
}
