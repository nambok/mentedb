//! What a caller gets back depends on what they may see, on nothing else, and
//! similarity recall is the true nearest neighbours.

use mentedb::context::DeltaTracker;
use mentedb::injection::InjectionQuery;
use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::recall::RecallRequest;
use mentedb::{AbstentionConfig, CognitiveConfig, NoiseLevel, PassageConfig};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 48;

struct Rng(u64);

impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn vector(&mut self) -> Vec<f32> {
        unit(
            (0..DIMS)
                .map(|_| self.next(20_001) as f32 / 10_000.0 - 1.0)
                .collect(),
        )
    }
    /// A unit vector whose cosine to `q` is `c`.
    fn at(&mut self, q: &[f32], c: f32) -> Vec<f32> {
        let r = self.vector();
        let d = dot(&r, q);
        let across = unit(r.iter().zip(q).map(|(a, b)| a - d * b).collect());
        q.iter()
            .zip(&across)
            .map(|(a, b)| c * a + (1.0 - c * c).sqrt() * b)
            .collect()
    }
    fn words(&mut self, n: usize) -> String {
        (0..n)
            .map(|_| format!("word{}", self.next(60)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(v: Vec<f32>) -> Vec<f32> {
    let n = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn node(user: UserId, text: String, embedding: Vec<f32>) -> MemoryNode {
    MemoryNode::new(AgentId::nil(), MemoryType::Semantic, text, embedding).with_user_id(user)
}

fn plain() -> CognitiveConfig {
    CognitiveConfig {
        write_inference: false,
        abstention: AbstentionConfig {
            noise: Some(NoiseLevel {
                mean: 0.0,
                std_dev: 0.144,
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn open(dir: &tempfile::TempDir) -> MenteDb {
    MenteDb::open_with_config(dir.path(), plain()).unwrap()
}

#[test]
fn similarity_recall_is_the_true_nearest_even_beside_a_near_exact_match() {
    for (seed, n) in [(1u64, 120usize), (2, 700), (3, 1500)] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(&dir);
        let mut rng = Rng(seed * 7919);
        let q = rng.vector();
        let mut nodes = vec![node(UserId::nil(), "the match".into(), rng.at(&q, 0.95))];
        for i in 1..n {
            // Evenly spread in an order unlike the insertion order, so none tie.
            let c = 0.9 * ((i * 7919) % n) as f32 / n as f32 - 0.45;
            nodes.push(node(UserId::nil(), format!("note {i}"), rng.at(&q, c)));
        }
        let mut truth: Vec<(MemoryId, f32)> = nodes
            .iter()
            .map(|m| (m.id, dot(&m.embedding, &q)))
            .collect();
        truth.sort_by(|a, b| b.1.total_cmp(&a.1));
        db.store_batch(nodes).unwrap();
        for k in [1, 10, 40] {
            let got: Vec<MemoryId> = db
                .recall_similar(&q, k)
                .unwrap()
                .into_iter()
                .map(|h| h.0)
                .collect();
            let want: Vec<MemoryId> = truth[..k].iter().map(|t| t.0).collect();
            assert_eq!(got, want, "{n} memories, k {k}");
        }
        // The hybrid order keeps the vector order all the way down too.
        let req = RecallRequest {
            options: mentedb::HybridOptions {
                salience_weight: Some(0.0),
                ..Default::default()
            },
            ..RecallRequest::new(&q, 40)
        };
        let hits = db.recall_detailed(&req).unwrap().hits;
        let want: Vec<MemoryId> = truth[..40].iter().map(|t| t.0).collect();
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), want);
        assert!(
            hits.windows(2).all(|w| w[0].relevance > w[1].relevance),
            "no ties below the best match"
        );
    }
}

/// The same user's memories, stored alone and beside a much larger user's.
fn alone_and_beside(
    seed: u64,
    own: usize,
    theirs: usize,
) -> (Vec<(MenteDb, tempfile::TempDir)>, UserId, Vec<f32>) {
    let (me, them) = (UserId::new(), UserId::new());
    let mut rng = Rng(seed * 104_729);
    let q = rng.vector();
    let mine: Vec<MemoryNode> = (0..own)
        .map(|i| {
            let c = rng.next(10_000) as f32 / 10_000.0 - 0.4;
            let text = format!("item{i} {}", rng.words(8));
            node(me, text, rng.at(&q, c))
        })
        .collect();
    let other: Vec<MemoryNode> = (0..theirs)
        .map(|_| {
            let c = rng.next(6000) as f32 / 10_000.0 + 0.35;
            let len = 20 + rng.next(30) as usize;
            let text = rng.words(len);
            node(them, text, rng.at(&q, c))
        })
        .collect();
    let stores = [false, true]
        .into_iter()
        .map(|shared| {
            let dir = tempfile::tempdir().unwrap();
            let db = open(&dir);
            if shared {
                db.store_batch(other.clone()).unwrap();
            }
            db.store_batch(mine.clone()).unwrap();
            (db, dir)
        })
        .collect();
    (stores, me, q)
}

#[test]
fn order_scores_and_silence_ignore_another_users_memories() {
    for seed in 1..=2u64 {
        let (stores, me, q) = alone_and_beside(seed, 150, 900);
        let text = "word1 word2 word3 word7";
        let ask = |db: &MenteDb, text: Option<&'static str>, k: usize| {
            let out = db
                .recall_detailed(&RecallRequest {
                    query_text: text,
                    user: Some(me),
                    at: Some(4_000_000_000_000_000),
                    options: mentedb::HybridOptions {
                        may_abstain: true,
                        ..Default::default()
                    },
                    ..RecallRequest::new(&q, k)
                })
                .unwrap();
            (out.hits, out.abstained, out.similarity_bar)
        };
        for text in [None, Some(text)] {
            for k in [3, 10, 60] {
                let a = ask(&stores[0].0, text, k);
                let b = ask(&stores[1].0, text, k);
                assert_eq!(a, b, "seed {seed}, text {text:?}, k {k}");
            }
        }
    }
}

#[test]
fn replaced_memories_do_not_set_the_scale() {
    // The same current memories, with and without replaced ones that match
    // better than all of them.
    let mut rng = Rng(77);
    let q = rng.vector();
    let current: Vec<MemoryNode> = (0..30)
        .map(|i| {
            let c = 0.5 - 0.02 * i as f32;
            node(UserId::nil(), format!("item{i} here"), rng.at(&q, c))
        })
        .collect();
    let old: Vec<MemoryNode> = (0..5)
        .map(|i| node(UserId::nil(), format!("old{i}"), rng.at(&q, 0.99)))
        .collect();
    let run = |with_old: bool| {
        let dir = tempfile::tempdir().unwrap();
        let db = open(&dir);
        db.store_batch(current.clone()).unwrap();
        if with_old {
            db.store_batch(old.clone()).unwrap();
            for o in &old {
                db.invalidate_memory(o.id, 1).unwrap();
            }
        }
        db.recall_detailed(&RecallRequest {
            at: Some(4_000_000_000_000_000),
            ..RecallRequest::new(&q, 10)
        })
        .unwrap()
        .hits
    };
    assert_eq!(run(false), run(true));
}

/// Embeds the first words only, so long texts differ by their passages.
struct FirstWords;

fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIMS];
    for w in text.split_whitespace().take(60) {
        let mut r = Rng(w.bytes().fold(1469598103934665603u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(1099511628211)
        }) | 1);
        for x in &mut v {
            *x += r.next(2001) as f32 / 1000.0 - 1.0;
        }
    }
    v
}

impl EmbeddingProvider for FirstWords {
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
        "first-words"
    }
}

#[test]
fn injection_and_the_bar_ignore_another_users_long_memories() {
    let (me, them) = (UserId::new(), UserId::new());
    let mut rng = Rng(4242);
    let mine: Vec<MemoryNode> = (0..60)
        .map(|_| node(me, rng.words(12), Vec::new()))
        .collect();
    let other: Vec<MemoryNode> = (0..80)
        .map(|_| node(them, rng.words(700), Vec::new()))
        .collect();
    let asks: Vec<String> = (0..25).map(|_| rng.words(5)).collect();
    let run = |shared: bool| {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open_with_embedder_and_config(dir.path(), Box::new(FirstWords), plain())
            .unwrap();
        if shared {
            db.store_batch(other.clone()).unwrap();
            assert!(
                db.get_memory(other[0].id).unwrap().passages.is_some(),
                "the other user's memories have passages"
            );
        }
        db.store_batch(mine.clone()).unwrap();
        asks.iter()
            .map(|text| {
                let v = embed(text);
                let bar = db
                    .recall_detailed(&RecallRequest {
                        query_text: Some(text),
                        user: Some(me),
                        options: mentedb::HybridOptions {
                            may_abstain: true,
                            ..Default::default()
                        },
                        ..RecallRequest::new(&v, 5)
                    })
                    .unwrap()
                    .similarity_bar;
                let injected: Vec<MemoryId> = db
                    .recall_for_injection(&InjectionQuery {
                        embedding: &v,
                        query_text: Some(text),
                        session_id: None,
                        exclude_ids: &[],
                        max_items: 8,
                        max_episodic: 8,
                        agent_id: None,
                        user_id: Some(me),
                        current_project: None,
                    })
                    .unwrap()
                    .into_iter()
                    .map(|c| c.node.id)
                    .collect();
                (bar, injected)
            })
            .collect::<Vec<_>>()
    };
    let (alone, shared) = (run(false), run(true));
    assert_eq!(alone, shared);
    assert!(alone.iter().any(|a| a.1.is_empty()) || alone.iter().any(|a| !a.1.is_empty()));
}

#[test]
fn turn_context_ignores_another_users_memories() {
    let (me, them) = (UserId::new(), UserId::new());
    let mut rng = Rng(99);
    let mine: Vec<MemoryNode> = (0..40)
        .map(|_| node(me, rng.words(10), Vec::new()))
        .collect();
    let other: Vec<MemoryNode> = (0..900)
        .map(|_| node(them, rng.words(20), Vec::new()))
        .collect();
    let run = |shared: bool| {
        let dir = tempfile::tempdir().unwrap();
        let config = CognitiveConfig {
            passages: PassageConfig {
                max: 0,
                ..Default::default()
            },
            ..plain()
        };
        let db = MenteDb::open_with_embedder_and_config(dir.path(), Box::new(FirstWords), config)
            .unwrap();
        if shared {
            db.store_batch(other.clone()).unwrap();
        }
        db.store_batch(mine.clone()).unwrap();
        db.recall_turn_context(
            &ProcessTurnInput {
                user_message: "word1 word5 word9 word20".into(),
                assistant_response: None,
                turn_id: 1,
                project_context: None,
                agent_id: None,
                user_id: Some(me.0),
                session_id: None,
            },
            &mut DeltaTracker::default(),
        )
        .unwrap()
        .context
        .into_iter()
        .map(|m| m.memory.id)
        .collect::<Vec<_>>()
    };
    assert_eq!(run(false), run(true));
}

/// Counts what it is asked to order and changes nothing.
#[derive(Default)]
struct Counting(std::sync::atomic::AtomicUsize);

impl mentedb::reranker::Reranker for Counting {
    fn rerank(
        &self,
        _query: &str,
        candidates: &[mentedb::reranker::RerankCandidate<'_>],
    ) -> Vec<(MemoryId, f32)> {
        self.0
            .fetch_max(candidates.len(), std::sync::atomic::Ordering::Relaxed);
        Vec::new()
    }
}

#[test]
fn one_recall_loads_a_bounded_number_of_memories() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let mut rng = Rng(5);
    let nodes: Vec<MemoryNode> = (0..5000)
        .map(|i| {
            let v = (0..4).map(|_| rng.next(2001) as f32 / 1000.0 - 1.0);
            node(UserId::nil(), format!("note {i}"), v.collect())
        })
        .collect();
    db.store_batch(nodes).unwrap();
    let seen = Counting::default();
    let hits = db
        .recall_detailed(&RecallRequest {
            query_text: Some("note"),
            options: mentedb::HybridOptions {
                reranker: Some(&seen),
                ..Default::default()
            },
            ..RecallRequest::new(&[1.0, 0.2, 0.1, 0.3], 1500)
        })
        .unwrap()
        .hits;
    assert_eq!(hits.len(), 1500);
    let loaded = seen.0.load(std::sync::atomic::Ordering::Relaxed);
    assert!((1500..=4096).contains(&loaded), "{loaded}");
}

#[test]
fn tag_queries_stop_early_and_return_what_loading_everything_would() {
    let mut rng = Rng(6);
    // One clock for all, so that equal salience at an equal age is equal at
    // whatever moment each database is asked.
    let born = node(UserId::nil(), String::new(), Vec::new()).created_at;
    let nodes: Vec<MemoryNode> = (0..200)
        .map(|i| {
            let mut n = node(UserId::nil(), format!("note {i}"), Vec::new());
            n.tags = vec!["team".into()];
            n.salience = rng.next(10) as f32 / 10.0;
            n.created_at = born - rng.next(40) * 86_400_000_000;
            n.accessed_at = n.created_at;
            n
        })
        .collect();
    let run = |early: bool| {
        let dir = tempfile::tempdir().unwrap();
        let config = CognitiveConfig {
            mql_salience_top_k: early,
            ..plain()
        };
        let db = MenteDb::open_with_config(dir.path(), config).unwrap();
        db.store_batch(nodes.clone()).unwrap();
        ["", " ORDER BY salience DESC", " ORDER BY created DESC"].map(|order| {
            let found = db
                .query(&format!(
                    "RECALL memories WHERE tag = \"team\"{order} LIMIT 12"
                ))
                .unwrap();
            found.iter().map(|m| m.memory.id).collect::<Vec<_>>()
        })
    };
    let (early, full) = (run(true), run(false));
    assert_eq!(early[0].len(), 12);
    assert_eq!(early, full);
}
