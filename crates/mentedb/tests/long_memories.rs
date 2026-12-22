//! A fact anywhere in a long memory is found by its meaning: the memory has a
//! vector per passage, all pointing back to it, and it comes back once.

use mentedb::context::DeltaTracker;
use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::{CognitiveConfig, EraseOptions, PassageConfig};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 512;
const READS_WORDS: usize = 120;
/// Memories that do not hold the fact stay well below this.
const CLOSE: f32 = 0.14;
const FACT: &str = "The spare key hangs behind the boiler.";

/// Bag of words that reads only the start of a text, as real models do.
struct ShortSighted;

fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIMS];
    for w in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(READS_WORDS)
    {
        let h = w
            .bytes()
            .fold(7usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
        v[h % DIMS] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.into_iter().map(|x| x / n).collect()
}

impl EmbeddingProvider for ShortSighted {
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
        "short-sighted-test"
    }
}

fn open(dir: &std::path::Path) -> MenteDb {
    MenteDb::open_with_embedder(dir, Box::new(ShortSighted)).unwrap()
}

/// A long reply about something else, with `last` as its final sentence.
fn long_reply(topic: &str, last: &str) -> String {
    let body: Vec<String> = (0..60)
        .map(|i| format!("Step {i}: {topic}{i} needs care{i} and time{i}."))
        .collect();
    format!("{}\n{last}", body.join(" "))
}

/// The ten most similar memories to the fact, by vector alone.
fn found(db: &MenteDb) -> Vec<(MemoryId, f32)> {
    db.recall_similar(&embed(FACT), 10).unwrap()
}

fn node(content: String) -> MemoryNode {
    MemoryNode::new(AgentId::nil(), MemoryType::Semantic, content, Vec::new())
}

fn fill(db: &MenteDb) {
    for i in 0..12 {
        db.store(node(long_reply(&format!("topic{i}x"), "Good luck.")))
            .unwrap();
    }
}

#[test]
fn a_fact_at_the_end_of_a_long_assistant_reply_is_found() {
    for (max, expected) in [(0, false), (64, true)] {
        let dir = tempfile::tempdir().unwrap();
        let config = CognitiveConfig {
            passages: PassageConfig {
                max,
                ..Default::default()
            },
            ..Default::default()
        };
        let db = MenteDb::open_with_embedder_and_config(dir.path(), Box::new(ShortSighted), config)
            .unwrap();
        fill(&db);
        let out = db
            .process_turn(
                &ProcessTurnInput {
                    user_message: "How do I look after an old house?".into(),
                    assistant_response: Some(long_reply("house", FACT)),
                    turn_id: 1,
                    project_context: None,
                    agent_id: None,
                    user_id: None,
                    session_id: Some("s1".into()),
                },
                &mut DeltaTracker::default(),
            )
            .unwrap();
        let reply = *out.stored_ids.last().unwrap();
        let hits = found(&db);
        let close = hits[0].0 == reply && hits[0].1 > CLOSE;
        assert_eq!(close, expected, "with max {max}: {hits:?}");
        assert_eq!(hits.iter().filter(|h| h.0 == reply).count(), 1);
        let text = db.get_memory(reply).unwrap().content;
        assert!(text.ends_with(FACT), "the stored text is whole");
    }
}

#[test]
fn passages_survive_reopen_crash_and_a_lost_or_foreign_index_file() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let n = node(long_reply("house", FACT));
    let id = n.id;
    db.store(n).unwrap();
    let check = |db: &MenteDb, when: &str| {
        let hits = found(db);
        assert!(hits[0].0 == id && hits[0].1 > CLOSE, "{when}: {hits:?}");
    };
    check(&db, "stored");
    db.simulate_crash();
    let db = open(dir.path());
    check(&db, "after a crash");
    db.close().unwrap();
    let db = open(dir.path());
    check(&db, "after a clean close");
    db.close().unwrap();

    // An older release rewrites hnsw.bin and leaves passages.bin alone.
    let indexes = dir.path().join("indexes");
    let ours = std::fs::read(indexes.join("passages.bin")).unwrap();
    let db = open(dir.path());
    db.store(node("a short note".into())).unwrap();
    db.close().unwrap();
    std::fs::write(indexes.join("passages.bin"), ours).unwrap();
    let db = open(dir.path());
    check(&db, "after a file from another snapshot");
}

#[test]
fn edits_forget_and_erase_reach_the_passages() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let n = node(long_reply("house", FACT));
    let id = n.id;
    db.store(n).unwrap();
    assert!(found(&db)[0].1 > CLOSE);
    let mut edited = db.get_memory(id).unwrap();
    edited.content = long_reply("house", "Nothing more to add.");
    edited.embedding = Vec::new();
    db.store(edited).unwrap();
    assert!(found(&db).iter().all(|h| h.1 < CLOSE), "{:?}", found(&db));

    let n = node(long_reply("garden", FACT));
    let again = n.id;
    db.store(n).unwrap();
    assert_eq!(found(&db)[0].0, again);
    db.forget(again).unwrap();
    assert!(found(&db).iter().all(|h| h.0 != again));

    let n = node(long_reply("cellar", FACT));
    let last = n.id;
    db.store(n).unwrap();
    let receipt = db.erase(last, EraseOptions::default()).unwrap();
    assert!(
        !receipt.verification.as_ref().unwrap().residual_found,
        "{receipt:?}"
    );
    assert!(found(&db).iter().all(|h| h.0 != last));
}

#[test]
fn a_very_long_text_keeps_its_end_within_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let config = CognitiveConfig {
        passages: PassageConfig {
            max: 4,
            ..Default::default()
        },
        ..Default::default()
    };
    let db =
        MenteDb::open_with_embedder_and_config(dir.path(), Box::new(ShortSighted), config).unwrap();
    let text = long_reply("house", FACT).repeat(5);
    let n = node(text);
    let id = n.id;
    db.store(n).unwrap();
    let kept = db.get_memory(id).unwrap().passages.unwrap();
    assert!((1..=4).contains(&kept.vectors().len()));
}

#[test]
fn memories_stored_without_passages_can_be_given_them() {
    let dir = tempfile::tempdir().unwrap();
    let off = CognitiveConfig {
        passages: PassageConfig {
            max: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let db =
        MenteDb::open_with_embedder_and_config(dir.path(), Box::new(ShortSighted), off).unwrap();
    fill(&db);
    let n = node(long_reply("house", FACT));
    let id = n.id;
    db.store(n).unwrap();
    db.store(node("a short note".into())).unwrap();
    db.close().unwrap();
    let db = open(dir.path());
    assert!(found(&db)[0].1 < CLOSE);
    let ids = db.memory_ids();
    assert_eq!(db.add_missing_passages(&ids).unwrap(), 13);
    assert_eq!(db.add_missing_passages(&ids).unwrap(), 0);
    assert_eq!(found(&db)[0].0, id);
    db.simulate_crash();
    // The main vectors were saved before the passages were added.
    let db = open(dir.path());
    assert_eq!(found(&db)[0].0, id, "after a crash");
}
