//! Who said a memory and how it was meant: kept through every way the engine
//! combines or retires memories, and never guessed.

use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::{
    CognitiveConfig, Provenance, SourceKind, Speaker, Status, StoreOutcome, context::DeltaTracker,
};
use mentedb_embedding::hash_provider::HashEmbeddingProvider;

fn open(dir: &std::path::Path) -> MenteDb {
    MenteDb::open_with_embedder_and_config(
        dir,
        Box::new(HashEmbeddingProvider::new(256)),
        CognitiveConfig::default(),
    )
    .unwrap()
}

fn node(db: &MenteDb, text: &str, by: &str, status: &str) -> MemoryNode {
    let embedding = db.embed_text(text).unwrap().unwrap();
    let agent = AgentId::nil();
    MemoryNode::new(agent, MemoryType::Semantic, text.into(), embedding).with_provenance(
        Provenance::new(SourceKind::Derived, agent)
            .with_origin(Speaker::parse(by), Status::parse(status)),
    )
}

fn put(db: &MenteDb, n: MemoryNode) -> MemoryId {
    let id = n.id;
    assert_eq!(db.store_with_outcome(n).unwrap(), StoreOutcome::Stored);
    id
}

/// A vector close to `v`, as two versions of one sentence have.
fn near(v: &[f32]) -> Vec<f32> {
    let mut v = v.to_vec();
    v[0] += 0.3;
    v
}

#[test]
fn a_decision_is_not_lost_in_the_suggestion_it_follows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let text = "Images are resized on upload by the media worker";
    let idea = put(&db, node(&db, text, "assistant", "suggested"));
    // The same words, now decided: another memory, and both stay.
    let decided = put(&db, node(&db, text, "user", "stated"));
    assert!(!db.get_memory(idea).unwrap().is_invalidated());
    assert!(!db.get_memory(decided).unwrap().is_invalidated());
    // Said again by the user, it is a repeat.
    let again = node(&db, text, "user", "stated");
    assert_eq!(
        db.store_with_outcome(again).unwrap(),
        StoreOutcome::Duplicate { of: decided }
    );
    assert_eq!(db.dedup_sweep_ids(&[idea, decided]).unwrap(), 0);
    assert!(db.consolidate_cluster(&[idea, decided]).is_err());
}

#[test]
fn a_correction_that_is_only_suggested_retires_nothing() {
    let old_text = "The release notes are written by Marta every Friday";
    let new_text = "The release notes are written by Jonas every Friday";
    for (by, status, retired) in [("assistant", "suggested", false), ("user", "stated", true)] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        let old = put(&db, node(&db, old_text, "user", "stated"));
        let mut fix = node(&db, new_text, by, status);
        fix.memory_type = MemoryType::Correction;
        fix.created_at += 1_000_000;
        fix.embedding = near(&db.get_memory(old).unwrap().embedding);
        let fix = put(&db, fix);
        let replaced = db.earlier_version(fix).map(|n| n.id);
        assert_eq!(replaced, retired.then_some(old), "{by} {status}");
    }
}

#[test]
fn a_profile_holds_only_what_the_user_said_as_so() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    put(&db, node(&db, "The user lives in Porto", "user", "stated"));
    put(&db, node(&db, "Backups run nightly", "", ""));
    put(
        &db,
        node(&db, "The user plans to learn the cello", "user", "planned"),
    );
    put(
        &db,
        node(
            &db,
            "The assistant suggested a standing desk",
            "assistant",
            "suggested",
        ),
    );
    let mut facts = db.profile_facts(UserId::nil(), AgentId::nil());
    facts.sort();
    assert_eq!(facts, ["Backups run nightly", "The user lives in Porto"]);
}

#[test]
fn a_derived_memory_keeps_its_own_origin_or_the_one_its_sources_share() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let a = put(
        &db,
        node(&db, "The user plans to repaint the hall", "user", "planned"),
    );
    let b = put(
        &db,
        node(
            &db,
            "The user plans to sand the hall floor",
            "user",
            "planned",
        ),
    );
    let c = put(
        &db,
        node(&db, "Lena thinks the hall is too dark", "other", "quoted"),
    );
    let origin = |sources: &[MemoryId], fact: MemoryNode| {
        let id = fact.id;
        db.store_enrichment_memories(vec![fact], sources).unwrap();
        let p = db.provenance_of(id).unwrap().unwrap();
        (p.said_by, p.status)
    };
    let plain = |text: &str| {
        let mut n = node(&db, text, "", "");
        n.provenance = None;
        n
    };
    assert_eq!(
        origin(&[a, b], plain("The hall gets new paint and a sanded floor")),
        (Some(Speaker::User), Some(Status::Planned))
    );
    assert_eq!(
        origin(&[a, c], plain("Work on the hall is under discussion")),
        (None, None)
    );
    assert_eq!(
        origin(
            &[a, b],
            node(
                &db,
                "Green was suggested for the hall",
                "assistant",
                "suggested"
            )
        ),
        (Some(Speaker::Assistant), Some(Status::Suggested))
    );
}

#[test]
fn a_kept_turn_records_its_speaker_and_carries_no_note() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let input = ProcessTurnInput {
        user_message: "Which paint should I take for the hallway walls?".into(),
        assistant_response: Some("A washable matt paint would do well there.".into()),
        turn_id: 1,
        project_context: None,
        agent_id: None,
        user_id: None,
        session_id: None,
    };
    let result = db.process_turn(&input, &mut DeltaTracker::new()).unwrap();
    let turns: Vec<MemoryNode> = result
        .stored_ids
        .iter()
        .map(|id| db.get_memory(*id).unwrap())
        .filter(|n| n.tags.iter().any(|t| t == "turn"))
        .collect();
    assert_eq!(turns.len(), 2);
    for (turn, speaker) in turns.iter().zip([Speaker::User, Speaker::Assistant]) {
        let p = turn.provenance.as_ref().unwrap();
        assert_eq!((p.said_by.clone(), p.status.clone()), (Some(speaker), None));
        assert_eq!(turn.origin_note(), None);
    }
}

#[test]
fn the_earlier_version_is_the_last_one_replaced_by_the_same_owner() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let at = |mut n: MemoryNode, day: u64| {
        n.created_at = day * 86_400_000_000;
        n
    };
    let texts = [
        "The team meets on Monday",
        "Meetings are held Tuesdays",
        "Thursday is meeting day",
    ];
    let ids: Vec<MemoryId> = texts
        .iter()
        .zip(1..)
        .map(|(t, day)| put(&db, at(node(&db, t, "user", "stated"), 20_000 + day)))
        .collect();
    let replace = |new: MemoryId, old: MemoryId| {
        let at = db.get_memory(new).unwrap().created_at;
        db.invalidate_memory(old, at).unwrap();
        db.relate(MemoryEdge {
            source: new,
            target: old,
            edge_type: EdgeType::Supersedes,
            weight: 1.0,
            created_at: at,
            valid_from: Some(at),
            valid_until: None,
            label: None,
        })
        .unwrap();
    };
    assert!(db.earlier_version(ids[2]).is_none());
    replace(ids[2], ids[0]);
    replace(ids[2], ids[1]);
    assert_eq!(db.earlier_version(ids[2]).unwrap().id, ids[1]);
    assert_eq!(db.earlier_version(ids[2]).unwrap().date(), "2024-10-06");
    assert!(db.earlier_version(ids[1]).is_none());
}
