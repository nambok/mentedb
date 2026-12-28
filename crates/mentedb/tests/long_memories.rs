//! A fact anywhere in a long memory is found by its meaning: the memory has a
//! vector per passage, all pointing back to it, and it comes back once.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
        // Among all of them: without passages the reply is no closer to the
        // fact than the rest are.
        let all = db.recall_similar(&embed(FACT), 40).unwrap();
        assert_eq!(all.iter().filter(|h| h.0 == reply).count(), 1);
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
    let gone = node(long_reply("boat", "Keel paint dries slowly."));
    let gone_id = gone.id;
    db.store(gone).unwrap();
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
    let late = node(long_reply("garden", "Hedges need water weekly."));
    let late_id = late.id;
    db.store(late).unwrap();
    db.forget(gone_id).unwrap();
    db.close().unwrap();
    std::fs::write(indexes.join("passages.bin"), ours).unwrap();
    let db = open(dir.path());
    check(&db, "after a file from another snapshot");
    // What was stored since is added, what was forgotten since is dropped.
    db.close().unwrap();
    let file = indexes.join("passages.bin");
    let (saved, _) = mentedb_index::passages::PassageIndex::load(&file, [0; 32], 50).unwrap();
    let owners = saved.owners();
    assert!(owners.contains(&late_id) && !owners.contains(&gone_id));
}

/// The passage vectors of a memory, as the index file holds them.
fn passage_bytes(db: &MenteDb, id: MemoryId) -> Vec<Vec<u8>> {
    let vectors = db.get_memory(id).unwrap().passages.unwrap().vectors();
    assert!(vectors.len() > 1);
    vectors
        .iter()
        .map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect()
}

/// How many of `vectors` passages.bin still holds.
fn left_in_file(dir: &std::path::Path, vectors: &[Vec<u8>]) -> usize {
    let file = std::fs::read(dir.join("indexes").join("passages.bin")).unwrap();
    let held = |v: &[u8]| memchr::memmem::find(&file, v).is_some();
    vectors.iter().filter(|v| held(v)).count()
}

#[test]
fn no_earlier_passage_outlives_an_edit_reembed_or_forget_and_an_erase() {
    let long = |i: usize, topic: &str| {
        // Every line differs, so no passage equals one of another memory.
        long_reply(&format!("{topic}{i}y"), &format!("{FACT} {topic}{i}"))
    };
    for way in ["edit", "reembed", "forget"] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        for i in 0..4 {
            db.store(node(long(i, "other"))).unwrap();
        }
        let n = node(long(0, "house"));
        let id = n.id;
        db.store(n).unwrap();
        let bystander = node(long(1, "garden"));
        let other = bystander.id;
        db.store(bystander).unwrap();
        db.flush().unwrap();
        let mut earlier = passage_bytes(&db, id);
        db.close().unwrap();
        let mut db = open(dir.path());
        assert_eq!(left_in_file(dir.path(), &earlier), earlier.len(), "{way}");
        let erased = match way {
            "edit" => {
                let mut edited = db.get_memory(id).unwrap();
                edited.content = long(2, "cellar");
                edited.embedding = Vec::new();
                db.store(edited).unwrap();
                earlier.extend(passage_bytes(&db, id));
                id
            }
            "reembed" => {
                db.close().unwrap();
                db = MenteDb::open_with_embedder(dir.path(), Box::new(Shifted)).unwrap();
                assert!(db.reembed_ids(&[id]).unwrap() == 1);
                id
            }
            _ => {
                db.forget(id).unwrap();
                other
            }
        };
        if way == "forget" {
            earlier.extend(passage_bytes(&db, other));
        }
        let receipt = db.erase(erased, EraseOptions::default()).unwrap();
        db.close().unwrap();
        assert_eq!(left_in_file(dir.path(), &earlier), 0, "after {way}");
        let check = receipt.verification.unwrap();
        assert!(!check.residual_found, "{way}: {:?}", check.hits);
        assert!(found(&open(dir.path())).iter().all(|h| h.0 != erased));
    }
}

/// Another model: other vectors, of another length.
struct Shifted;

impl EmbeddingProvider for Shifted {
    fn embed(&self, text: &str) -> MenteResult<Vec<f32>> {
        let mut v = embed(text);
        v.rotate_left(7);
        v.truncate(DIMS - 8);
        Ok(v)
    }
    fn embed_batch(&self, texts: &[&str]) -> MenteResult<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
    fn dimensions(&self) -> usize {
        DIMS - 8
    }
    fn model_name(&self) -> &str {
        "shifted-test"
    }
}

#[test]
fn an_edited_or_forgotten_memory_is_not_found_by_its_old_passages() {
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
}

/// Fails as told, and remembers the largest call it got.
#[derive(Clone, Default)]
struct Flaky {
    down: Arc<AtomicBool>,
    only_whole: Arc<AtomicBool>,
    largest_call: Arc<AtomicUsize>,
}

impl EmbeddingProvider for Flaky {
    fn embed(&self, text: &str) -> MenteResult<Vec<f32>> {
        self.embed_batch(&[text]).map(|mut v| v.remove(0))
    }
    fn embed_batch(&self, texts: &[&str]) -> MenteResult<Vec<Vec<f32>>> {
        self.largest_call.fetch_max(texts.len(), Ordering::Relaxed);
        let part = |t: &&str| t.len() <= PassageConfig::default().bytes;
        if self.down.load(Ordering::Relaxed)
            || (self.only_whole.load(Ordering::Relaxed) && texts.iter().any(part))
        {
            return Err(MenteError::Storage("the embedder is down".into()));
        }
        Ok(texts.iter().map(|t| embed(t)).collect())
    }
    fn dimensions(&self) -> usize {
        DIMS
    }
    fn model_name(&self) -> &str {
        "flaky-test"
    }
}

#[test]
fn a_memory_is_stored_without_passages_when_only_those_fail() {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Flaky::default();
    let db = MenteDb::open_with_embedder(dir.path(), Box::new(embedder.clone())).unwrap();

    // Sent with its own vector while the embedder is down.
    embedder.down.store(true, Ordering::Relaxed);
    let mut own = node(long_reply("house", FACT));
    own.embedding = embed(&own.content);
    let first = own.id;
    db.store(own).unwrap();
    // Sent as text: a memory without any vector is still refused.
    assert!(db.store(node(long_reply("garden", FACT))).is_err());
    embedder.down.store(false, Ordering::Relaxed);

    // Its vector is made, its passages are not.
    embedder.only_whole.store(true, Ordering::Relaxed);
    let n = node(long_reply("cellar", "Nothing here."));
    let second = n.id;
    db.store_batch(vec![n]).unwrap();
    embedder.only_whole.store(false, Ordering::Relaxed);
    for id in [first, second] {
        let kept = db.get_memory(id).unwrap();
        assert!(kept.passages.is_none() && !kept.embedding.is_empty());
    }
    assert!(found(&db)[0].1 < CLOSE);
    assert_eq!(db.add_missing_passages(&db.memory_ids()).unwrap(), 2);
    assert_eq!(found(&db)[0].0, first);
}

#[test]
fn many_long_texts_are_embedded_in_bounded_calls() {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Flaky::default();
    let db = MenteDb::open_with_embedder(dir.path(), Box::new(embedder.clone())).unwrap();
    let nodes: Vec<MemoryNode> = (0..70)
        .map(|i| node(long_reply(&format!("topic{i}x"), FACT)))
        .collect();
    let ids = db.store_batch(nodes).unwrap();
    assert!(embedder.largest_call.load(Ordering::Relaxed) <= 64);
    for id in ids {
        let kept = db.get_memory(id).unwrap();
        assert!(kept.passages.unwrap().vectors().len() > 1);
    }
}

#[test]
fn a_rebuilt_profile_is_found_by_what_it_says_now() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    fill(&db);
    let (user, agent) = (UserId::new(), AgentId::nil());
    let id = db
        .store_user_profile(&long_reply("house", FACT), user, agent)
        .unwrap();
    assert_eq!(found(&db)[0].0, id);
    db.store_user_profile(&long_reply("house", "Nothing more."), user, agent)
        .unwrap();
    assert!(found(&db).iter().all(|h| h.1 < CLOSE), "{:?}", found(&db));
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
