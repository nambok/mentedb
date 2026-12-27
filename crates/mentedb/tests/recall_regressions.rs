//! Regressions in what recall returns and what the engine keeps. Every test
//! here uses vectors of known cosine, so an assertion about similarity is
//! exact and does not depend on an embedding model.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mentedb::context::DeltaTracker;
use mentedb::llm_consolidation::{ConflictDetectionParams, ConsolidationParams};
use mentedb::process_turn::ProcessTurnInput;
use mentedb::{CognitiveConfig, MenteDb};
use mentedb_cognitive::llm::{LlmJudge, LlmJudgeError};
use mentedb_consolidation::archival::ArchivalDecision;
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};
use mentedb_embedding::EmbeddingProvider;
use mentedb_embedding::hash_provider::HashEmbeddingProvider;
use mentedb_index::FusionConfig;

const DIMS: usize = 256;
const HOUR_US: u64 = 3_600_000_000;
const DAY_US: u64 = 24 * HOUR_US;

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}

/// Deterministic unit vectors.
struct Vectors(u64);

impl Vectors {
    fn random(&mut self) -> Vec<f32> {
        let v = (0..DIMS)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 % 20_001) as f32 / 10_000.0 - 1.0
            })
            .collect();
        unit(v)
    }

    /// A unit vector whose cosine to the unit vector `q` is exactly `c`.
    fn at(&mut self, q: &[f32], c: f32) -> Vec<f32> {
        let r = self.random();
        let d = dot(&r, q);
        let across = unit(r.iter().zip(q).map(|(a, b)| a - d * b).collect());
        q.iter()
            .zip(&across)
            .map(|(a, b)| c * a + (1.0 - c * c).sqrt() * b)
            .collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(v: Vec<f32>) -> Vec<f32> {
    let n = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn open() -> (MenteDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    (MenteDb::open(dir.path()).unwrap(), dir)
}

fn open_embedding() -> (MenteDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Box::new(HashEmbeddingProvider::new(DIMS));
    (
        MenteDb::open_with_embedder(dir.path(), embedder).unwrap(),
        dir,
    )
}

fn fact(text: &str, embedding: Vec<f32>, age_us: u64) -> MemoryNode {
    let mut n = MemoryNode::new(AgentId::nil(), MemoryType::Semantic, text.into(), embedding);
    n.created_at = now() - age_us;
    n.accessed_at = n.created_at;
    n
}

fn put(db: &MenteDb, node: MemoryNode) -> MemoryId {
    let id = node.id;
    db.store(node).unwrap();
    id
}

fn turn(user: &str, assistant: &str, turn_id: u64, session: &str) -> ProcessTurnInput {
    ProcessTurnInput {
        user_message: user.into(),
        assistant_response: Some(assistant.into()),
        turn_id,
        project_context: None,
        agent_id: None,
        user_id: None,
        session_id: Some(session.into()),
    }
}

/// Bag of words, so texts that share words are close.
struct BagOfWords;

impl EmbeddingProvider for BagOfWords {
    fn embed(&self, text: &str) -> MenteResult<Vec<f32>> {
        let mut v = vec![0.0f32; DIMS];
        for w in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
            let h = w
                .bytes()
                .fold(7usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
            v[h % DIMS] += 1.0;
        }
        Ok(unit(v))
    }
    fn embed_batch(&self, texts: &[&str]) -> MenteResult<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
    fn dimensions(&self) -> usize {
        DIMS
    }
    fn model_name(&self) -> &str {
        "bag-of-words-test"
    }
}

/// Counts how often it is asked and never acts.
struct Counting(Arc<AtomicUsize>);

impl LlmJudge for Counting {
    async fn complete(&self, _system: &str, _user: &str) -> Result<String, LlmJudgeError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(r#"{"verdict":"compatible","reason":"x"}"#.into())
    }
}

#[test]
fn an_old_strong_match_beats_fresh_weak_ones() {
    for magnitude_aware in [None, Some(false), Some(true)] {
        for age_h in [6, 12, 24, 72, 168, 336, 24 * 365] {
            let (mut db, _dir) = open();
            if let Some(magnitude_aware) = magnitude_aware {
                db.set_fusion(FusionConfig {
                    magnitude_aware,
                    ..Default::default()
                });
            }
            let mut v = Vectors(42);
            let q = v.random();
            let gold = put(
                &db,
                fact(
                    "production database password rotation happens on the first monday",
                    v.at(&q, 0.90),
                    age_h * HOUR_US,
                ),
            );
            for i in 0..20 {
                let e = v.at(&q, 0.30);
                put(
                    &db,
                    fact(&format!("chatter item {i} alpha{i} beta{i}"), e, 0),
                );
            }
            let hits = db
                .recall_hybrid_at(
                    &q,
                    Some("when does password rotation happen"),
                    10,
                    now(),
                    None,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(hits[0].0, gold, "{magnitude_aware:?}, {age_h}h old");
        }
    }
}

#[test]
fn equal_matches_are_still_ordered_by_freshness() {
    let (db, _dir) = open();
    let q = Vectors(3).random();
    let old = put(&db, fact("alpha one", q.clone(), 60 * DAY_US));
    let fresh = put(&db, fact("beta two", q.clone(), 0));
    let hits = db
        .recall_hybrid_at(&q, None, 2, now(), None, None, None)
        .unwrap();
    assert_eq!([hits[0].0, hits[1].0], [fresh, old]);
}

#[test]
fn similarity_recall_returns_true_cosines() {
    let (db, _dir) = open();
    let mut v = Vectors(99);
    let q = v.random();
    // One near exact match, far ahead of everything else.
    let e = v.at(&q, 0.97);
    let mut nearest = vec![put(&db, fact("the match", e, 0))];
    let notes: Vec<MemoryId> = (0..60u64)
        .map(|i| {
            let e = v.at(&q, 0.50 * (i as f32 / 60.0) - 0.10);
            put(
                &db,
                fact(&format!("note {i} delta{i}"), e, (60 - i) * DAY_US),
            )
        })
        .collect();
    nearest.extend(notes.iter().rev().take(7));
    let hits = db.recall_similar(&q, 8).unwrap();
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), nearest);
    for (id, score) in &hits {
        let real = dot(&q, &db.get_memory(*id).unwrap().embedding);
        assert!((score - real).abs() < 1e-3, "reported {score}, real {real}");
    }
    assert!(hits.windows(2).all(|w| w[0].1 >= w[1].1));
}

#[tokio::test]
async fn similar_pairs_reach_the_conflict_and_consolidation_judges() {
    for c in [0.9f32, 0.85] {
        let (db, _dir) = open();
        let mut v = Vectors(7);
        let q = v.random();
        for i in 0..40 {
            let e = v.random();
            put(&db, fact(&format!("filler {i} gamma{i}"), e, 0));
        }
        let e = v.at(&q, c);
        put(
            &db,
            fact("the invoice service runs on postgres in ohio", e, 0),
        );
        let new = put(
            &db,
            fact(
                "billing moved everything over to sqlite last week",
                q.clone(),
                0,
            ),
        );
        let asked = Arc::new(AtomicUsize::new(0));
        db.detect_conflicts_with_llm(
            &[new],
            Counting(asked.clone()),
            &ConflictDetectionParams::default(),
            8,
        )
        .await
        .unwrap();
        assert_eq!(asked.load(Ordering::SeqCst), 1, "conflict judge at {c}");

        let asked = Arc::new(AtomicUsize::new(0));
        let _ = db
            .consolidate_memories(
                &[new],
                Counting(asked.clone()),
                &ConsolidationParams::default(),
            )
            .await;
        assert!(asked.load(Ordering::SeqCst) >= 1, "consolidation at {c}");
    }
}

// "The password is falcon" and "the password is heron" can be nearly one
// vector and still contradict. Only the same words are a duplicate.
#[tokio::test]
async fn nearly_identical_vectors_with_different_words_are_judged() {
    for (other, expected) in [
        ("office wifi password: heron", 1),
        ("The office wifi password is falcon!", 0),
    ] {
        let (db, _dir) = open();
        let mut v = Vectors(11);
        let q = v.random();
        let e = v.at(&q, 0.999);
        put(&db, fact("the office wifi password is falcon", e, 0));
        let mut new = fact(other, q.clone(), 0);
        // Past the write path, which would merge the duplicate itself.
        new.memory_type = MemoryType::Reasoning;
        let new = db.store_batch(vec![new]).unwrap()[0];
        let asked = Arc::new(AtomicUsize::new(0));
        db.detect_conflicts_with_llm(
            &[new],
            Counting(asked.clone()),
            &ConflictDetectionParams::default(),
            8,
        )
        .await
        .unwrap();
        assert_eq!(asked.load(Ordering::SeqCst), expected, "{other}");
    }
}

#[test]
fn a_correction_replaces_an_old_value_behind_many_fresh_memories() {
    for fresh in [5usize, 19, 30, 60] {
        let (db, _dir) = open();
        let mut v = Vectors(5);
        let q = v.random();
        let e = v.at(&q, 0.95);
        let old = put(
            &db,
            fact("the main office wifi password is falcon", e, 14 * DAY_US),
        );
        for i in 0..fresh {
            let e = v.at(&q, 0.30);
            put(
                &db,
                fact(&format!("chatter item {i} alpha{i} beta{i}"), e, 0),
            );
        }
        let new = put(
            &db,
            MemoryNode {
                memory_type: MemoryType::Correction,
                ..fact("the main office wifi password is heron", q.clone(), 0)
            },
        );
        assert!(
            db.get_memory(old).unwrap().is_invalidated(),
            "{fresh} fresh memories"
        );
        let hits = db.recall_similar(&q, 3).unwrap();
        assert_eq!(hits[0].0, new);
        assert!(hits.iter().all(|(id, _)| *id != old));
    }
}

#[test]
fn another_owners_memories_do_not_crowd_out_or_reorder_the_callers_own() {
    let mut v = Vectors(21);
    let q = v.random();
    let (mine, theirs) = (AgentId::new(), AgentId::new());
    // Enough of their own that the first round is never short of results.
    let own: Vec<MemoryNode> = (0..12)
        .map(|i| {
            let e = v.at(&q, 0.5 - 0.02 * i as f32);
            let mut n = fact(&format!("my note{i} about kestrels"), e, i * DAY_US);
            n.agent_id = mine;
            n
        })
        .collect();
    let others: Vec<MemoryNode> = (0..300)
        .map(|i| {
            let e = v.at(&q, if i < 6 { 0.9 } else { 0.2 });
            let mut n = fact(&format!("their note {i} kestrels"), e, 0);
            n.agent_id = theirs;
            n
        })
        .collect();
    let at = now();
    let run = |shared: bool| {
        let (db, _dir) = open();
        if shared {
            db.store_batch(others.clone()).unwrap();
        }
        db.store_batch(own.clone()).unwrap();
        db.recall_hybrid_scoped_at_mode(
            &q,
            Some("kestrels"),
            5,
            at,
            None,
            false,
            None,
            Some(mine),
            None,
            None,
        )
        .unwrap()
    };
    let alone = run(false);
    assert_eq!(alone, run(true));
    let expected: Vec<MemoryId> = own[..5].iter().map(|n| n.id).collect();
    assert_eq!(alone.iter().map(|h| h.0).collect::<Vec<_>>(), expected);
}

#[test]
fn vector_queries_skip_replaced_memories_and_filter_before_the_limit() {
    let (db, _dir) = open();
    let mut v = Vectors(8);
    let q = v.random();
    let e = v.at(&q, 0.99);
    let old = put(&db, fact("deploy window is friday", e, DAY_US));
    let new = fact("deploys go out tuesdays", v.at(&q, 0.9), 0);
    let new_id = new.id;
    db.supersede_memory(old, new, now()).unwrap();
    let e = v.at(&q, 0.4);
    let mut rule = fact("ask before a deploy", e, 0);
    rule.memory_type = MemoryType::Procedural;
    let rule = put(&db, rule);

    let near = q
        .iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(", ");
    let ids = |mql: String| -> Vec<MemoryId> {
        db.query(&mql)
            .unwrap()
            .into_iter()
            .map(|s| s.memory.id)
            .collect()
    };
    assert_eq!(
        ids(format!("RECALL memories NEAR [{near}] LIMIT 1")),
        [new_id]
    );
    assert_eq!(
        ids(format!(
            "RECALL memories WHERE type = procedural NEAR [{near}] LIMIT 1"
        )),
        [rule]
    );
}

#[test]
fn tag_queries_return_tagged_memories() {
    let (db, _dir) = open();
    let mut v = Vectors(8);
    let mut n = fact("tagged", v.random(), 0);
    n.tags = vec!["topic".into()];
    let id = put(&db, n);
    let e = v.random();
    put(&db, fact("not tagged", e, 0));
    let got = db
        .query("RECALL memories WHERE tag = \"topic\" LIMIT 5")
        .unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].memory.id, id);
}

#[test]
fn recall_as_of_the_past_sees_what_was_known_then() {
    let (db, _dir) = open();
    let mut v = Vectors(13);
    let q = v.random();
    let e = v.at(&q, 0.9);
    let old = put(&db, fact("editor of choice is vim", e, 10 * DAY_US));
    let e = v.at(&q, 0.8);
    let new = put(&db, fact("switched over to helix", e, DAY_US));
    // An edge as earlier releases wrote it: no start of its own.
    db.relate(MemoryEdge {
        source: new,
        target: old,
        edge_type: EdgeType::Supersedes,
        weight: 1.0,
        created_at: now() - DAY_US,
        valid_from: None,
        valid_until: None,
        label: None,
    })
    .unwrap();
    let at = |t: u64| -> Vec<MemoryId> {
        db.recall_similar_at(&q, 5, t)
            .unwrap()
            .into_iter()
            .map(|h| h.0)
            .collect()
    };
    assert_eq!(at(now()), [new]);
    assert_eq!(at(now() - 5 * DAY_US), [old]);
    assert!(at(now() - 20 * DAY_US).is_empty());
}

#[test]
fn a_cache_hit_still_returns_pins_and_drops_replaced_and_private_memories() {
    let (db, _dir) = open_embedding();
    let embed = |t: &str| db.embed_text(t).unwrap().unwrap();
    let topic = "tell me about the release train schedule";
    let (me, other) = (UserId::new(), UserId::new());

    let mut pin = fact("always answer in French", embed("always answer"), 0);
    pin.tags = vec!["scope:always".into()];
    let pin = put(&db, pin);
    let live = put(
        &db,
        fact(
            "release train schedule is weekly",
            embed("release train schedule is weekly"),
            0,
        ),
    );
    let gone = put(
        &db,
        fact(
            "release train schedule was monthly before",
            embed("release train schedule was monthly before"),
            0,
        ),
    );
    db.invalidate_memory(gone, now()).unwrap();
    let mut private = fact(
        "release train schedule, private note",
        embed("release train schedule, private note"),
        0,
    );
    private.user_id = other;
    let private = put(&db, private);
    db.pre_assemble_speculative(vec![topic.to_string()], |t| {
        Some((
            "cached".to_string(),
            vec![live, gone, private],
            Some(embed(t)),
        ))
    });

    let mut input = turn(topic, "", 1, "s");
    input.user_id = Some(me.0);
    let out = db
        .recall_turn_context(&input, &mut DeltaTracker::default())
        .unwrap();
    assert!(out.cache_hit);
    let ids: Vec<MemoryId> = out.context.iter().map(|s| s.memory.id).collect();
    assert!(ids.contains(&live) && ids.contains(&pin), "{ids:?}");
    assert!(!ids.contains(&gone) && !ids.contains(&private), "{ids:?}");
}

#[test]
fn what_the_assistant_said_is_found_on_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open_with_embedder(dir.path(), Box::new(BagOfWords)).unwrap();
    let question = "could you suggest somewhere for a long weekend with small children, we \
                    like beaches, short drives, quiet evenings and good vegetarian food";
    let out = db
        .process_turn(
            &turn(question, "Try the Hotel Miramar in Cadaques", 1, "s1"),
            &mut DeltaTracker::default(),
        )
        .unwrap();
    assert_eq!(out.stored_ids.len(), 2);
    assert_eq!(out.episodic_id, Some(out.stored_ids[0]));
    let q = db.embed_text("Hotel Miramar in Cadaques").unwrap().unwrap();
    let hits = db.recall_similar(&q, 2).unwrap();
    let best = db.get_memory(hits[0].0).unwrap();
    assert_eq!(best.id, out.stored_ids[1]);
    assert!(best.content.contains("Miramar") && !best.content.contains("weekend"));
}

#[test]
fn turns_do_not_replace_each_other() {
    let (db, _dir) = open_embedding();
    let mut delta = DeltaTracker::default();
    for (i, said) in [
        "i went running in the park on monday",
        "i went running in the park on tuesday",
        "ok",
        "ok",
    ]
    .into_iter()
    .enumerate()
    {
        let reply = format!("noted, entry {i}");
        db.process_turn(
            &turn(said, &reply, i as u64 + 1, &format!("s{i}")),
            &mut delta,
        )
        .unwrap();
    }
    let turns: Vec<MemoryNode> = db
        .memory_ids()
        .into_iter()
        .map(|id| db.get_memory(id).unwrap())
        .filter(|m| m.memory_type == MemoryType::Episodic)
        .collect();
    assert_eq!(turns.len(), 8);
    assert!(turns.iter().all(|t| t.valid_until.is_none()));
}

#[test]
fn summaries_and_time_leave_the_original_turns_in_place() {
    let (db, _dir) = open();
    let mut v = Vectors(17);
    let q = v.random();
    let ids: Vec<MemoryId> = (0..3)
        .map(|i| {
            let mut n = fact(
                [
                    "we talked through where the picnic could be held",
                    "somebody offered to bring blankets and lemonade",
                    "rain is likely, so a covered spot by the lake",
                ][i],
                v.at(&q, 0.97),
                400 * DAY_US,
            );
            n.memory_type = MemoryType::Episodic;
            n.tags = vec!["turn".into(), "scope:project:garden".into()];
            n.access_count = 5;
            n.salience = 0.0;
            put(&db, n)
        })
        .collect();
    let clusters = db.find_consolidation_candidates(2, 0.85).unwrap();
    assert_eq!(clusters.len(), 1);
    let summary = db.consolidate_cluster(&clusters[0].memories).unwrap();
    let recalled: Vec<MemoryId> = db
        .recall_similar(&q, 10)
        .unwrap()
        .into_iter()
        .map(|h| h.0)
        .collect();
    for id in &ids {
        assert!(recalled.contains(id), "turn hidden by its summary");
        let decision = db.evaluate_archival(&db.get_memory(*id).unwrap());
        assert_eq!(decision, ArchivalDecision::Keep);
    }
    assert!(
        db.get_memory(summary)
            .unwrap()
            .tags
            .contains(&"scope:project:garden".to_string())
    );
    // Maintenance does not summarize the same turns again.
    assert!(
        db.find_consolidation_candidates(2, 0.85)
            .unwrap()
            .is_empty()
    );
}

// Turns are counted per conversation, so the turn number must not decide.
#[test]
fn similar_memories_are_merged_in_a_short_conversation() {
    let run = |hours: u64| {
        let dir = tempfile::tempdir().unwrap();
        let config = CognitiveConfig {
            consolidate_every_hours: hours,
            ..Default::default()
        };
        let db = MenteDb::open_with_embedder_and_config(dir.path(), Box::new(BagOfWords), config)
            .unwrap();
        let at = db.embed_text("garden party").unwrap().unwrap();
        for text in [
            "somebody offered to bring blankets and lemonade",
            "rain is likely, so a covered spot by the lake",
        ] {
            let mut n = fact(text, at.clone(), 3 * DAY_US);
            n.memory_type = MemoryType::Episodic;
            n.agent_id = AgentId::nil();
            n.access_count = 5;
            put(&db, n);
        }
        let mut seen = DeltaTracker::new();
        let mut turn = |turn_id| {
            let input = ProcessTurnInput {
                user_message: format!("hello number {turn_id}"),
                assistant_response: None,
                turn_id,
                project_context: None,
                agent_id: None,
                user_id: None,
                session_id: None,
            };
            db.process_turn(&input, &mut seen).unwrap();
            db.find_consolidation_candidates(2, 0.85).unwrap().len()
        };
        (turn(1), turn(2))
    };
    assert_eq!(run(24), (0, 0), "merged on the first turn");
    assert_eq!(run(0), (1, 1), "off: left for the host");
}

// The next question is answered from the cache of predicted topics. A value
// replaced since the cache was filled must not come from there.
#[test]
fn a_replaced_fact_does_not_come_back_from_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open_with_embedder(dir.path(), Box::new(BagOfWords)).unwrap();
    let store = |text: &str, age| {
        let mut n = fact(text, db.embed_text(text).unwrap().unwrap(), age);
        n.agent_id = AgentId::nil();
        if age == 0 {
            n.memory_type = MemoryType::Correction;
        }
        put(&db, n)
    };
    let old = store("my favorite coffee is a cortado", DAY_US);
    let question = "what is my favorite coffee";
    db.pre_assemble_speculative(vec![question.to_string()], |t| {
        Some((
            "my favorite coffee is a cortado".to_string(),
            vec![old],
            db.embed_text(t).unwrap(),
        ))
    });
    let new = store("my favorite coffee is a flat white", 0);
    assert!(db.get_memory(old).unwrap().is_invalidated());

    let out = db
        .process_turn(&turn(question, "", 1, "s1"), &mut DeltaTracker::default())
        .unwrap();
    let ids: Vec<MemoryId> = out.context.iter().map(|s| s.memory.id).collect();
    assert!(ids.contains(&new), "{ids:?}");
    assert!(!ids.contains(&old), "{ids:?}");
}

#[test]
fn removing_either_half_of_a_turn_removes_the_turn() {
    for (half, erase) in [(0, false), (1, false), (0, true), (1, true)] {
        let (db, _dir) = open_embedding();
        let mut delta = DeltaTracker::default();
        let out = db
            .process_turn(
                &turn("my locker code is 4821", "saved 4821", 1, "s1"),
                &mut delta,
            )
            .unwrap();
        db.process_turn(&turn("what a day", "indeed it was", 2, "s1"), &mut delta)
            .unwrap();
        let id = *out.stored_ids.get(half).unwrap_or(&out.stored_ids[0]);
        if erase {
            db.erase(id, Default::default()).unwrap();
        } else {
            db.forget(id).unwrap();
        }
        let left: Vec<String> = db
            .memory_ids()
            .into_iter()
            .map(|id| db.get_memory(id).unwrap().content)
            .collect();
        assert!(!left.is_empty());
        assert!(left.iter().all(|c| !c.contains("4821")), "{left:?}");
    }
}

// A change told in other words shares no sentence with the old value and
// often matches the question a little less well. Both are months old, so age
// says nothing; what counts is which was said last. The newer must name what
// the question asks about, or it may be news about something else.
#[test]
fn a_change_told_in_other_words_comes_before_the_old_value() {
    let (db, _dir) = open();
    let mut v = Vectors(23);
    let q = v.random();
    for i in 0..30 {
        let e = v.random();
        put(&db, fact(&format!("filler {i} gamma{i}"), e, 90 * DAY_US));
    }
    let old = v.at(&q, 0.80);
    let new = unit(old.iter().zip(&q).map(|(o, q)| o - 0.08 * q).collect());
    // As close to the question, from the other side, so not close to `old`.
    let other = unit(q.iter().zip(&old).map(|(q, o)| 1.56 * q - o).collect());
    let old = put(
        &db,
        fact("Dr Osei runs the Larkspur clinic", old, 100 * DAY_US),
    );
    let new = put(
        &db,
        fact(
            "Since the spring it is Brandt who runs the Larkspur clinic",
            new,
            60 * DAY_US,
        ),
    );
    // About as relevant and newer still, but on another subject.
    let other = put(&db, fact("parking behind the hall", other, 50 * DAY_US));
    let asked = Some("Who runs the Larkspur clinic?");
    let hits: Vec<MemoryId> = db
        .recall_hybrid_at(&q, asked, 10, now(), None, None, None)
        .unwrap()
        .into_iter()
        .map(|h| h.0)
        .collect();
    let place = |id| hits.iter().position(|h| *h == id).unwrap();
    assert!(place(new) < place(old), "{hits:?}");
    assert!(place(old) < place(other), "{hits:?}");
}

// A small budget goes to the closest pairs, not to whichever memory is first.
#[tokio::test]
async fn the_conflict_budget_goes_to_the_closest_pairs() {
    struct Reading(Arc<std::sync::Mutex<Vec<String>>>);
    impl LlmJudge for Reading {
        async fn complete(&self, _system: &str, user: &str) -> Result<String, LlmJudgeError> {
            self.0.lock().unwrap().push(user.to_string());
            Ok(r#"{"verdict":"compatible","reason":"x"}"#.into())
        }
    }
    let (db, _dir) = open();
    let mut v = Vectors(29);
    let (a, b) = (v.random(), v.random());
    let (far, near) = (v.at(&a, 0.91), v.at(&b, 0.97));
    put(&db, fact("the ferry leaves from pier nine", far, 0));
    put(&db, fact("lunch is served in the east hall", near, 0));
    let first = put(&db, fact("boats moved to another dock", a, 0));
    let second = put(&db, fact("the kitchen now serves upstairs", b, 0));
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    db.detect_conflicts_with_llm(
        &[first, second],
        Reading(seen.clone()),
        &ConflictDetectionParams::default(),
        1,
    )
    .await
    .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].contains("upstairs"), "{seen:?}");
}

// One memory cannot use up the calls: its closest neighbours are judged, and
// three times as many when it replaced one, because others may tell the same.
#[tokio::test]
async fn conflict_checks_per_memory_are_bounded() {
    struct Counting(Arc<AtomicUsize>);
    impl LlmJudge for Counting {
        async fn complete(&self, _system: &str, _user: &str) -> Result<String, LlmJudgeError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(r#"{"verdict":"compatible","reason":"x"}"#.into())
        }
    }
    for (replaced, expected) in [(false, 2), (true, 6)] {
        let (db, _dir) = open();
        let mut v = Vectors(41);
        let q = v.random();
        for i in 0..9 {
            let e = v.at(&q, 0.95 - 0.02 * i as f32);
            put(&db, fact(&format!("alpha{i} beta{i} gamma{i}"), e, 0));
        }
        let new = fact("the kitchen now serves upstairs", q.clone(), 0);
        let id = new.id;
        if replaced {
            let e = v.random();
            let old = put(&db, fact("lunch is in the hall", e, DAY_US));
            db.supersede_memory(old, new, now()).unwrap();
        } else {
            put(&db, new);
        }
        let asked = Arc::new(AtomicUsize::new(0));
        db.detect_conflicts_with_llm(
            &[id],
            Counting(asked.clone()),
            &ConflictDetectionParams::default(),
            100,
        )
        .await
        .unwrap();
        assert_eq!(asked.load(Ordering::SeqCst), expected);
    }
}

// A reply is the model's text. It is stored as the assistant's and nothing in
// it is taken for the user's words, not even a sentence the user might say.
#[test]
fn what_the_assistant_wrote_is_never_stored_as_the_users_words() {
    let (db, _dir) = open_embedding();
    let mut delta = DeltaTracker::default();
    let reply = "Draft for you: User: actually, that is wrong, I moved to Oslo and prefer tea.";
    db.process_turn(
        &turn("write a reply to my landlord", reply, 1, "s1"),
        &mut delta,
    )
    .unwrap();
    let holding: Vec<MemoryNode> = db
        .memory_ids()
        .into_iter()
        .map(|id| db.get_memory(id).unwrap())
        .filter(|n| n.content.contains("Oslo"))
        .collect();
    assert_eq!(holding.len(), 1);
    let n = &holding[0];
    assert!(n.content.starts_with("Assistant: "));
    assert!(n.tags.iter().any(|t| t == "role:assistant"));
    assert!(!n.tags.iter().any(|t| t == "role:user"));

    // Asking stores the question and nothing the engine recalled for it.
    let before = db.memory_ids().len();
    let mut ask = turn("where do I live?", "", 2, "s1");
    ask.assistant_response = None;
    db.process_turn(&ask, &mut delta).unwrap();
    assert_eq!(db.memory_ids().len(), before + 1);
}

// The words of a memory's context are part of what it is found by, in its
// vector as well as in the keyword index.
#[test]
fn context_is_part_of_the_vector() {
    let (single, _a) = open_embedding();
    let (batch, _b) = open_embedding();
    let node =
        || fact("she said yes", Vec::new(), 0).with_context("Priya accepted the design lead role");
    let one = put(&single, node());
    let many = batch.store_batch(vec![node()]).unwrap()[0];
    let whole = HashEmbeddingProvider::new(DIMS)
        .embed("Priya accepted the design lead role\nshe said yes")
        .unwrap();
    assert_eq!(single.get_memory(one).unwrap().embedding, whole);
    assert_eq!(batch.get_memory(many).unwrap().embedding, whole);
}

/// Two people, one kind of fact. By vector alone the newer looks like news
/// about the same subject.
#[test]
fn a_newer_fact_about_someone_else_never_takes_the_top_place() {
    let (db, _dir) = open();
    let mut v = Vectors(31);
    let q = v.random();
    // Enough unrelated memories that the two lie close on the scale.
    for i in 0..20 {
        let e = v.at(&q, 0.01 * i as f32);
        put(
            &db,
            fact(&format!("item{i} is unrelated{i}"), e, i * DAY_US),
        );
    }
    let ana = v.at(&q, 0.80);
    // Close to the older fact and a little less so to the question.
    let mut ben: Vec<f32> = v.at(&ana, 0.9);
    let pull = 0.71 - dot(&q, &ben);
    ben = unit(
        ben.iter()
            .zip(&q)
            .map(|(b, q)| b + 1.2 * pull * q)
            .collect(),
    );
    let ana = put(&db, fact("Ana works at Google", ana, 10 * DAY_US));
    let gap = dot(&q, &ben);
    assert!((0.6..0.79).contains(&gap), "{gap}");
    let ben = put(&db, fact("Ben works at Meta", ben, DAY_US));
    let top = |text: Option<&str>| {
        let req = mentedb::recall::RecallRequest {
            query_text: text,
            ..mentedb::recall::RecallRequest::new(&q, 2)
        };
        let hits = db.recall_detailed(&req).unwrap().hits;
        hits.iter().map(|h| h.id).collect::<Vec<_>>()
    };
    assert_eq!(top(None), [ana, ben]);
    assert_eq!(top(Some("Where does Ana work?")), [ana, ben]);
}

/// The same for two sentences that differ in one word, which may be the
/// person and not the value.
#[test]
fn one_sentence_about_two_people_is_not_two_values() {
    let dir = tempfile::tempdir().unwrap();
    let config = CognitiveConfig {
        write_inference: false,
        ..Default::default()
    };
    let db = MenteDb::open_with_config(dir.path(), config).unwrap();
    let mut v = Vectors(32);
    let q = v.random();
    // Enough unrelated memories that the two lie close on the scale.
    for i in 0..20 {
        let e = v.at(&q, 0.01 * i as f32);
        put(
            &db,
            fact(&format!("item{i} is unrelated{i}"), e, i * DAY_US),
        );
    }
    let ana = v.at(&q, 0.80);
    let ben = v.at(&q, 0.71);
    let ana = put(
        &db,
        fact("My friend Ana works at the big hospital", ana, 10 * DAY_US),
    );
    put(
        &db,
        fact("My friend Ben works at the big hospital", ben, DAY_US),
    );
    let req = mentedb::recall::RecallRequest {
        query_text: Some("Where does Ana work?"),
        ..mentedb::recall::RecallRequest::new(&q, 1)
    };
    assert_eq!(db.recall_detailed(&req).unwrap().hits[0].id, ana);
}

#[test]
fn vectors_that_are_not_finite_are_refused() {
    let (db, _dir) = open();
    let mut v = Vectors(33);
    let q = v.random();
    let kept = put(&db, fact("a plain note", q.clone(), 0));
    let with = |x: f32| {
        let mut e = q.clone();
        e[3] = x;
        e
    };
    // The last is finite, but its length is not.
    for bad in [f32::INFINITY, f32::NAN, 1e39f64 as f32, 1e25] {
        let e = with(bad);
        assert!(db.store(fact("bad", e.clone(), 0)).is_err(), "{bad}");
        assert!(db.store_batch(vec![fact("bad", e.clone(), 0)]).is_err());
        assert!(db.recall_similar(&e, 3).is_err(), "{bad}");
    }
    let hits = db.recall_similar(&q, 3).unwrap();
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), [kept]);
}

// News is worded as news, so a question often resembles the outdated fact more
// than what took its place. The current version answers in its stead.
#[test]
fn a_question_that_fits_the_old_version_finds_the_new_one() {
    let (db, _dir) = open();
    let mut v = Vectors(91);
    let q = v.random();
    for i in 0..12 {
        let near = v.at(&q, 0.55);
        put(&db, fact(&format!("note {i}"), near, DAY_US));
    }
    let old = fact("above 14 degrees", v.at(&q, 0.9), 9 * DAY_US);
    let old = put(&db, old);
    let search = |db: &MenteDb, at: u64| -> Vec<MemoryId> {
        db.recall_hybrid_at(&q, None, 3, at, None, None, None)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    };
    assert_eq!(search(&db, now())[0], old);
    let before = now();
    // Two versions later.
    let next = fact("changed to 15 degrees", v.at(&q, 0.1), 0);
    let next = db.supersede_memory(old, next, now()).unwrap();
    let last = fact("changed to 13.5 degrees", v.at(&q, 0.1), 0);
    let last = db.supersede_memory(next, last, now()).unwrap();
    let hits = search(&db, now());
    assert_eq!(hits[0], last);
    assert!(!hits.contains(&old) && !hits.contains(&next));
    assert_eq!(search(&db, before)[0], old, "as it was back then");
}

// Earlier releases hid a fact when a newer one shared its wording. The judge
// reads those pairs once more: a fact that is still true comes back, for good,
// and one that was really replaced stays hidden.
#[tokio::test]
async fn facts_hidden_for_their_wording_come_back_when_still_true() {
    struct Reader(Arc<AtomicUsize>);
    impl LlmJudge for Reader {
        async fn complete(&self, _system: &str, user: &str) -> Result<String, LlmJudgeError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(if user.contains("friend") {
                r#"{"verdict":"compatible","reason":"two people"}"#
            } else {
                r#"{"verdict":"contradicts","reason":"one code"}"#
            }
            .into())
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut v = Vectors(77);
    let (a, b, c) = (v.random(), v.random(), v.random());
    let (ana, code, tea);
    {
        let db = MenteDb::open(dir.path()).unwrap();
        // What the old rule left behind: the older one closed, and an edge.
        let hide = |old: &str, new: MemoryNode, e: &[f32]| {
            let mut o = fact(old, e.to_vec(), 9 * DAY_US);
            o.confidence = 0.4;
            let id = put(&db, o);
            db.supersede_memory(id, new, now()).unwrap();
            assert!(db.get_memory(id).unwrap().is_invalidated());
            id
        };
        let near = v.at(&a, 0.95);
        ana = hide(
            "My friend Ana works at the big hospital",
            fact("My friend Ben works at the big hospital", near, 0),
            &a,
        );
        let near = v.at(&b, 0.95);
        code = hide(
            "The code for the back door is 4471",
            fact("The code for the back door is 9026", near, 0),
            &b,
        );
        let near = v.at(&c, 0.95);
        let mut said = fact("The user likes to drink black tea", near, 0);
        said.memory_type = MemoryType::Correction;
        tea = hide("The user likes to drink green tea", said, &c);

        let pairs = db.replaced_on_wording();
        let mut older: Vec<MemoryId> = pairs.iter().map(|p| p.1).collect();
        older.sort();
        let mut expected = vec![ana, code];
        expected.sort();
        assert_eq!(older, expected, "a correction was asked for");
        let asked = Arc::new(AtomicUsize::new(0));
        let done = db
            .recheck_replaced_with_llm(&pairs, Reader(asked.clone()))
            .await
            .unwrap();
        assert_eq!(done, (1, 0));
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        // Not saved and not closed: what was restored must already be on disk.
        std::mem::forget(db);
    }
    let copy = tempfile::tempdir().unwrap();
    copy_dir(dir.path(), copy.path());
    let db = MenteDb::open(copy.path()).unwrap();
    let back = db.get_memory(ana).unwrap();
    assert!(db.is_active_at(&back, now()));
    assert!((back.confidence - 0.8).abs() < 1e-6);
    assert!(db.recall_similar(&a, 3).unwrap().iter().any(|h| h.0 == ana));
    for gone in [code, tea] {
        assert!(!db.is_active_at(&db.get_memory(gone).unwrap(), now()));
    }
    assert_eq!(db.replaced_on_wording().len(), 1);
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            std::fs::create_dir_all(&target).unwrap();
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn many_similar_memories_become_several_short_texts() {
    let dir = tempfile::tempdir().unwrap();
    let db = MenteDb::open_with_embedder_and_config(
        dir.path(),
        Box::new(BagOfWords),
        CognitiveConfig::default(),
    )
    .unwrap();
    let at = db.embed_text("garden party").unwrap().unwrap();
    let texts = [
        "lemonade was offered by a neighbour",
        "the lake has covered tables",
        "nobody wants loud music after ten",
        "parking is hard on saturdays",
        "two people asked about gluten",
        "bring candles in case it gets dark early",
        "ice runs out first every year",
        "kids need something to do while we cook",
        "flowers from the market are cheaper on fridays",
        "last time we forgot plates",
        "if it rains we move indoors",
        "an invitation should go out next week",
    ];
    for text in texts {
        let mut n = fact(text, at.clone(), 3 * DAY_US);
        n.memory_type = MemoryType::Episodic;
        n.access_count = 5;
        put(&db, n);
    }
    // Several callers at once: one of them does it.
    let merged: Vec<usize> = std::thread::scope(|s| {
        let calls: Vec<_> = (0..4)
            .map(|_| s.spawn(|| db.consolidate_if_due().unwrap()))
            .collect();
        calls
            .into_iter()
            .filter_map(|c| c.join().unwrap())
            .collect()
    });
    assert_eq!(merged, [2], "eight in one text and four in another");
    assert_eq!(db.consolidate_if_due().unwrap(), None);
    assert_eq!(db.memory_ids().len(), texts.len() + 2, "the originals stay");
}
