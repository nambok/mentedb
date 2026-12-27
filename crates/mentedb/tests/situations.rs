//! A rule that says when it matters comes up in that situation, and only
//! there, even when it shares no words with it.

use mentedb::context::DeltaTracker;
use mentedb::injection::{InjectionQuery, SelectionReason};
use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::recall::{NoiseLevel, RecallRequest};
use mentedb::{CognitiveConfig, EraseOptions, MemoryPatch, SituationConfig};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 256;
const RULE: &str = "Add new columns as nullable first and fill them afterwards.";
const WHEN: &str = "someone changes a large table that is in use";
/// Two more moments for the same rule: with three, it waits for them.
const ALSO: [&str; 2] = [
    "please put one extra field onto every invoice",
    "marketing wants gift flags for all purchases",
];
/// Shares its words with the situation and none with the rule.
const NEEDED: &str = "tonight someone changes the large orders table while in use";
/// Shares its words with the rule and none with the situation.
const SOUNDS_ALIKE: &str =
    "why did our report count nullable columns twice below that summary chart";
/// Asks what the rule says, far from repeating it.
const QUESTION: &str = "how do we add new columns";

/// Bag of words.
struct Words;

fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIMS];
    for w in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let h = w
            .bytes()
            .fold(7usize, |a, b| a.wrapping_mul(131).wrapping_add(b as usize));
        v[h % DIMS] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.into_iter().map(|x| x / n).collect()
}

impl EmbeddingProvider for Words {
    fn embed(&self, text: &str) -> MenteResult<Vec<f32>> {
        Ok(embed(text))
    }
    fn embed_batch(&self, texts: &[&str]) -> MenteResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| embed(t)).collect())
    }
    fn dimensions(&self) -> usize {
        DIMS
    }
    fn model_name(&self) -> &str {
        "words-test"
    }
}

fn config(max_per_memory: usize) -> CognitiveConfig {
    let mut c = CognitiveConfig {
        situations: SituationConfig {
            max_per_memory,
            ..Default::default()
        },
        ..Default::default()
    };
    c.abstention.noise = Some(NoiseLevel {
        mean: 0.05,
        std_dev: 0.08,
    });
    c
}

fn open_with(dir: &std::path::Path, max_per_memory: usize) -> MenteDb {
    MenteDb::open_with_embedder_and_config(dir, Box::new(Words), config(max_per_memory)).unwrap()
}

fn open(dir: &std::path::Path) -> MenteDb {
    open_with(dir, 8)
}

fn rule(situations: &[&str]) -> MemoryNode {
    MemoryNode::new(
        AgentId::nil(),
        MemoryType::Procedural,
        RULE.into(),
        Vec::new(),
    )
    .with_situations(situations.iter().copied())
}

fn fill(db: &MenteDb) {
    for i in 0..30 {
        db.store(MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            format!("subject{i} is kept by person{i} at place{i}"),
            Vec::new(),
        ))
        .unwrap();
    }
}

/// Why the memory came up as context for this message, if it did.
fn reason(db: &MenteDb, id: MemoryId, message: &str) -> Option<SelectionReason> {
    let embedding = embed(message);
    db.recall_for_injection(&InjectionQuery {
        embedding: &embedding,
        query_text: Some(message),
        session_id: None,
        exclude_ids: &[],
        max_items: 8,
        max_episodic: 3,
        agent_id: None,
        user_id: None,
        current_project: None,
    })
    .unwrap()
    .into_iter()
    .find(|c| c.node.id == id)
    .map(|c| c.reason)
}

fn vector_bytes_on_disk(dir: &std::path::Path) -> Vec<u8> {
    std::fs::read(dir.join("indexes").join("situations.bin")).unwrap_or_default()
}

#[test]
fn a_rule_wakes_in_its_situation_and_not_for_words_it_shares() {
    for (situations, needed, alike) in [
        (vec![], None, Some(SelectionReason::Relevant)),
        (
            vec![WHEN, ALSO[0], ALSO[1]],
            Some(SelectionReason::Situation),
            None,
        ),
        // One example wakes the rule but is too little to hold it back on.
        (
            vec![WHEN],
            Some(SelectionReason::Situation),
            Some(SelectionReason::Relevant),
        ),
        (
            vec![
                "guests arrive early for breakfast",
                "two suitcases went missing at check in",
                "somebody lost their room key again",
            ],
            None,
            None,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        fill(&db);
        let n = rule(&situations);
        let id = n.id;
        db.store(n).unwrap();
        assert_eq!(reason(&db, id, NEEDED), needed, "{situations:?}");
        assert_eq!(reason(&db, id, SOUNDS_ALIKE), alike, "{situations:?}");
        // What says the rule itself brings it up in any case, and so does a
        // question it answers.
        assert!(reason(&db, id, QUESTION).is_some(), "{situations:?}");
        assert!(reason(&db, id, RULE).is_some(), "{situations:?}");
        assert_eq!(reason(&db, id, "what is the capital of peru"), None);
    }
}

#[test]
fn a_turn_and_a_search_find_it_too_and_a_fact_is_never_held_back() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let n = rule(&[WHEN, ALSO[0], ALSO[1]]);
    let id = n.id;
    db.store(n).unwrap();
    let mut fact = rule(&[WHEN, ALSO[0], ALSO[1]]);
    fact.memory_type = MemoryType::Semantic;
    fact.content = "The nullable report counts new columns first.".into();
    let fact_id = fact.id;
    db.store(fact).unwrap();

    let turn = |message: &str| {
        let out = db
            .process_turn(
                &ProcessTurnInput {
                    user_message: message.into(),
                    assistant_response: None,
                    turn_id: 1,
                    project_context: None,
                    agent_id: None,
                    user_id: None,
                    session_id: None,
                },
                &mut DeltaTracker::default(),
            )
            .unwrap();
        out.context.iter().map(|m| m.memory.id).collect::<Vec<_>>()
    };
    assert!(turn(NEEDED).contains(&id));
    let alike = turn(SOUNDS_ALIKE);
    assert!(!alike.contains(&id) && alike.contains(&fact_id));

    let embedding = embed(NEEDED);
    let hits = |k: usize| {
        db.recall_detailed(&RecallRequest {
            query_text: Some(NEEDED),
            ..RecallRequest::new(&embedding, k)
        })
        .unwrap()
        .hits
    };
    let found = hits(5);
    let hit = found.iter().find(|h| h.id == id).expect("in the search");
    assert!(hit.situation.is_some_and(|s| s > 0.5));
    assert!(
        hit.similarity.is_none_or(|s| s < 0.3),
        "its own similarity stays the true one"
    );
}

#[test]
fn few_of_many_rules_wake_for_one_message() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut ids = Vec::new();
    for i in 0..20 {
        let mut n = rule(&[WHEN]);
        n.content = format!("rule{i} asks for paper{i} and stamp{i} from office{i}");
        ids.push(n.id);
        db.store(n).unwrap();
    }
    let woken = ids
        .iter()
        .filter(|id| reason(&db, **id, NEEDED).is_some())
        .count();
    assert_eq!(woken, SituationConfig::default().max_woken);
}

#[test]
fn situations_can_be_changed_turned_off_and_survive_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let n = rule(&[WHEN, "  ", WHEN]);
    let id = n.id;
    {
        let db = open(dir.path());
        fill(&db);
        db.store(n).unwrap();
        assert_eq!(db.get_memory(id).unwrap().situations, [WHEN]);
        db.close().unwrap();
    }
    // A saved index that is lost is made again from the records.
    for lost in [false, true] {
        if lost {
            std::fs::remove_file(dir.path().join("indexes/situations.bin")).unwrap();
            std::fs::write(dir.path().join("indexes/situations.bin"), b"junk").unwrap();
        }
        let db = open(dir.path());
        assert_eq!(
            reason(&db, id, NEEDED),
            Some(SelectionReason::Situation),
            "lost: {lost}"
        );
        db.close().unwrap();
    }
    let db = open(dir.path());
    let set = |to: &[&str]| {
        let patch = MemoryPatch {
            situations: Some(to.iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        db.update_memory_fields(id, &patch).unwrap();
    };
    set(&["guests arrive early for breakfast"]);
    assert_eq!(reason(&db, id, NEEDED), None);
    assert!(reason(&db, id, "all our guests arrive early for breakfast").is_some());
    set(&[]);
    assert_eq!(
        reason(&db, id, SOUNDS_ALIKE),
        Some(SelectionReason::Relevant),
        "without a situation it is found by its words again"
    );
    db.close().unwrap();

    let dir = tempfile::tempdir().unwrap();
    let db = open_with(dir.path(), 0);
    fill(&db);
    let n = rule(&[WHEN]);
    let id = n.id;
    db.store(n).unwrap();
    assert_eq!(reason(&db, id, NEEDED), None, "turned off");
    assert!(reason(&db, id, SOUNDS_ALIKE).is_some());
}

#[test]
fn a_repeated_rule_gives_its_situations_to_the_one_kept() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let first = rule(&[]);
    let id = first.id;
    db.store(first).unwrap();
    db.store(rule(&[WHEN])).unwrap();
    assert_eq!(reason(&db, id, NEEDED), Some(SelectionReason::Situation));
}

#[test]
fn forgetting_and_erasing_leave_no_situation_behind() {
    for erase in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        fill(&db);
        let n = rule(&["the violet harbour ferry leaves without warning"]);
        let id = n.id;
        db.store(n).unwrap();
        db.close().unwrap();
        drop(db);
        let db = open(dir.path());
        assert!(!vector_bytes_on_disk(dir.path()).is_empty());
        if erase {
            let receipt = db.erase(id, EraseOptions::default()).unwrap();
            let check = receipt.verification.expect("verified by default");
            assert!(!check.residual_found, "{check:?}");
            for entry in walk(dir.path()) {
                let bytes = std::fs::read(&entry).unwrap();
                assert!(
                    !bytes.windows(14).any(|w| w == b"violet harbour"),
                    "{}",
                    entry.display()
                );
            }
        } else {
            db.forget(id).unwrap();
        }
        assert!(db.get_memory(id).is_err());
        assert_eq!(
            reason(&db, id, "the violet harbour ferry leaves without warning"),
            None
        );
    }
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

#[test]
fn erasing_one_of_two_rules_for_the_same_situation_verifies_clean() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let first = rule(&[WHEN]);
    let mut second = rule(&[WHEN]);
    second.content = "Tell the support team an hour ahead.".into();
    let (gone, stays) = (first.id, second.id);
    db.store(first).unwrap();
    db.store(second).unwrap();
    let check = db
        .erase(gone, EraseOptions::default())
        .unwrap()
        .verification
        .unwrap();
    assert!(!check.residual_found, "{check:?}");
    assert_eq!(reason(&db, stays, NEEDED), Some(SelectionReason::Situation));
}
