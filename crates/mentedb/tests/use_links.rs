//! Memories that replies draw on together bring each other along, and nothing
//! else does.

use mentedb::injection::InjectionQuery;
use mentedb::prelude::*;
use mentedb::recall::{NoiseLevel, RecallHit, RecallRequest};
use mentedb::{CognitiveConfig, EraseOptions, InjectionOutcome, UseLinkConfig};

const DIMS: usize = 256;
const PLACE: &str = "The Larkspur clinic opened its wing beside the tram line.";
const PERSON: &str = "Doctor Osei checks every sum by hand.";
const ASK: &str = "tomorrow is the visit to the Larkspur clinic";

/// Bag of words.
fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIMS];
    for w in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3)
    {
        let h = w
            .bytes()
            .fold(7usize, |a, b| a.wrapping_mul(131).wrapping_add(b as usize));
        v[h % DIMS] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.into_iter().map(|x| x / n).collect()
}

fn open_with(dir: &std::path::Path, use_links: UseLinkConfig) -> MenteDb {
    let mut c = CognitiveConfig {
        use_links,
        ..Default::default()
    };
    c.abstention.noise = Some(NoiseLevel {
        mean: 0.05,
        std_dev: 0.08,
    });
    MenteDb::open_with_config(dir, c).unwrap()
}

fn open(dir: &std::path::Path) -> MenteDb {
    open_with(dir, UseLinkConfig::default())
}

fn store(db: &MenteDb, text: &str, agent: AgentId) -> MemoryId {
    let n = MemoryNode::new(agent, MemoryType::Semantic, text.into(), embed(text));
    let id = n.id;
    db.store(n).unwrap();
    id
}

fn fill(db: &MenteDb) {
    for i in 0..30 {
        store(
            db,
            &format!("subject{i} is kept by person{i} at place{i}"),
            AgentId::nil(),
        );
    }
}

fn setup(db: &MenteDb) -> (MemoryId, MemoryId) {
    fill(db);
    (
        store(db, PLACE, AgentId::nil()),
        store(db, PERSON, AgentId::nil()),
    )
}

fn search(db: &MenteDb) -> Vec<RecallHit> {
    let embedding = embed(ASK);
    db.recall_detailed(&RecallRequest {
        query_text: Some(ASK),
        ..RecallRequest::new(&embedding, 5)
    })
    .unwrap()
    .hits
}

fn brings(db: &MenteDb, id: MemoryId) -> bool {
    search(db).iter().any(|h| h.id == id && h.linked)
}

fn reply(db: &MenteDb, shown: &[MemoryId], text: &str) {
    db.record_outcome(&InjectionOutcome {
        shown,
        reply: Some(text),
        reply_embedding: Some(&embed(text)),
        ..Default::default()
    })
    .unwrap();
}

#[test]
fn two_replies_that_drew_on_both_link_them_and_being_shown_does_not() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (place, person) = setup(&db);
    // Shown together time and again, one of them never used.
    for _ in 0..5 {
        reply(&db, &[place, person], PLACE);
    }
    assert!(!brings(&db, person));
    let both = format!("{PLACE} And mind that {PERSON}");
    reply(&db, &[place, person], &both);
    assert!(!brings(&db, person), "once is chance");
    for _ in 0..5 {
        reply(&db, &[place, person], &both);
    }
    assert!(brings(&db, person));
    let hits = search(&db);
    let at = |id| hits.iter().position(|h| h.id == id).unwrap();
    assert!(at(place) < at(person), "below the match that brought it");

    let embedding = embed(ASK);
    let context = db
        .recall_for_injection(&InjectionQuery {
            embedding: &embedding,
            query_text: Some(ASK),
            session_id: None,
            exclude_ids: &[],
            max_items: 8,
            max_episodic: 3,
            agent_id: None,
            user_id: None,
            current_project: None,
        })
        .unwrap();
    assert!(context.iter().any(|c| c.node.id == person));
}

#[test]
fn ids_named_as_used_link_too_and_the_link_survives_a_reopen_and_a_rewrite() {
    let dir = tempfile::tempdir().unwrap();
    let (place, person);
    {
        let db = open(dir.path());
        (place, person) = setup(&db);
        for _ in 0..2 {
            db.record_outcome(&InjectionOutcome {
                used: &[place, person],
                ..Default::default()
            })
            .unwrap();
        }
        // The caller writes the same memory again, as it knows it.
        let mut again = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            PLACE.into(),
            embed(PLACE),
        );
        again.id = place;
        db.store(again).unwrap();
        db.close().unwrap();
    }
    assert!(brings(&open(dir.path()), person));
    let off = UseLinkConfig {
        enabled: false,
        ..Default::default()
    };
    assert!(!brings(&open_with(dir.path(), off), person));
}

#[test]
fn a_memory_used_with_everything_is_brought_by_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (place, person) = setup(&db);
    let used = |ids: &[MemoryId]| {
        db.record_outcome(&InjectionOutcome {
            used: ids,
            ..Default::default()
        })
        .unwrap();
    };
    for _ in 0..3 {
        used(&[place, person]);
    }
    assert!(brings(&db, person));
    for i in 0..10 {
        let other = store(&db, &format!("other{i} thing{i} here{i}"), AgentId::nil());
        used(&[other, person]);
    }
    assert!(!brings(&db, person));
}

#[test]
fn a_link_never_crosses_to_another_agent_or_a_closed_or_erased_memory() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let place = store(&db, PLACE, AgentId::nil());
    let private = store(&db, PERSON, AgentId::new());
    let link = |other: MemoryId| {
        for _ in 0..3 {
            db.record_outcome(&InjectionOutcome {
                used: &[place, other],
                ..Default::default()
            })
            .unwrap();
        }
    };
    link(private);
    let embedding = embed(ASK);
    let seen_by = |agent: AgentId| {
        db.recall_detailed(&RecallRequest {
            query_text: Some(ASK),
            agent: Some(agent),
            ..RecallRequest::new(&embedding, 10)
        })
        .unwrap()
        .hits
    };
    assert!(seen_by(AgentId::new()).iter().all(|h| h.id != private));

    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (place, person) = setup(&db);
    for _ in 0..3 {
        db.record_outcome(&InjectionOutcome {
            used: &[place, person],
            ..Default::default()
        })
        .unwrap();
    }
    assert!(brings(&db, person));
    db.invalidate_memory(person, 1).unwrap();
    assert!(!brings(&db, person));
    let receipt = db.erase(person, EraseOptions::default()).unwrap();
    assert_eq!(receipt.requested, person);
    let links = db.get_memory(place).unwrap().use_links.unwrap();
    assert!(links.partners.is_empty(), "{links:?}");
}
