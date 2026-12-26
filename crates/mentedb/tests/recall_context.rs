//! Event time, session neighbours, silence and pinned memories.

use mentedb::context::DeltaTracker;
use mentedb::injection::{InjectionQuery, PinOmission, SelectionReason};
use mentedb::process_turn::ProcessTurnInput;
use mentedb::{
    AbstentionConfig, CognitiveConfig, ContextBoostConfig, HybridOptions, MenteDb, NoiseLevel,
    RecallRequest,
};
use mentedb_core::MemoryNode;
use mentedb_core::memory::MemoryType;
use mentedb_core::provenance::{Provenance, SourceKind};
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_embedding::hash_provider::HashEmbeddingProvider;

const DAY_US: u64 = 86_400_000_000;

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}

/// A unit vector with the given cosine to axis 0, the rest of it on its own
/// axis so two such vectors share nothing else.
fn v(cos: f32, axis: usize) -> Vec<f32> {
    let mut e = vec![0.0; 64];
    e[0] = cos;
    e[axis] = (1.0 - cos * cos).sqrt();
    e
}

fn query() -> Vec<f32> {
    let mut e = vec![0.0; 64];
    e[0] = 1.0;
    e
}

fn open_with(config: CognitiveConfig) -> (MenteDb, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    (MenteDb::open_with_config(dir.path(), config).unwrap(), dir)
}

fn open() -> (MenteDb, tempfile::TempDir) {
    open_with(CognitiveConfig::default())
}

fn node(kind: MemoryType, text: &str, embedding: Vec<f32>) -> MemoryNode {
    MemoryNode::new(AgentId::nil(), kind, text.into(), embedding)
}

fn put(db: &MenteDb, n: MemoryNode) -> MemoryId {
    let id = n.id;
    db.store(n).unwrap();
    id
}

fn say(db: &MenteDb, session: &str, text: &str, embedding: Vec<f32>) -> MemoryId {
    let n = node(MemoryType::Episodic, text, embedding)
        .with_provenance(Provenance::new(SourceKind::Chat, AgentId::nil()).with_session(session));
    put(db, n)
}

fn recall(db: &MenteDb, boost: ContextBoostConfig, k: usize) -> Vec<(MemoryId, f32)> {
    let q = query();
    db.recall_detailed(&RecallRequest {
        options: HybridOptions {
            context_boost: Some(boost),
            ..Default::default()
        },
        ..RecallRequest::new(&q, k)
    })
    .unwrap()
    .hits
    .iter()
    .map(|h| (h.id, h.context_boost))
    .collect()
}

#[test]
fn an_old_value_imported_late_does_not_replace_the_current_one() {
    let (db, _dir) = open();
    let march = now() - 200 * DAY_US;
    let june = now() - 100 * DAY_US;
    let current = put(
        &db,
        node(
            MemoryType::Semantic,
            "the team standup time is ten",
            v(0.9, 1),
        )
        .with_event_time(june),
    );
    let late = put(
        &db,
        node(
            MemoryType::Semantic,
            "the team standup time is nine",
            v(0.9, 2),
        )
        .with_event_time(march),
    );
    assert!(db.get_memory(current).unwrap().valid_until.is_none());

    let q = query();
    let at = |t: u64| -> Vec<MemoryId> {
        db.recall_detailed(&RecallRequest {
            at: Some(t),
            ..RecallRequest::new(&q, 5)
        })
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
    };
    assert_eq!(at(now()), [current, late]);
    assert_eq!(at(march + DAY_US), [late], "as of then, the old value held");
}

#[test]
fn a_change_dated_in_the_future_leaves_the_present_value_in_force() {
    let (db, _dir) = open();
    let today = put(
        &db,
        node(
            MemoryType::Semantic,
            "the support phone line is blue",
            v(0.9, 1),
        ),
    );
    let next_week = now() + 7 * DAY_US;
    let planned = put(
        &db,
        node(
            MemoryType::Semantic,
            "the support phone line is green",
            v(0.8, 2),
        )
        .with_event_time(next_week),
    );
    let q = query();
    let ids = |t: u64| -> Vec<MemoryId> {
        db.recall_detailed(&RecallRequest {
            at: Some(t),
            ..RecallRequest::new(&q, 5)
        })
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
    };
    assert_eq!(ids(now()), [today, planned]);
    assert_eq!(ids(next_week + DAY_US), [planned, today]);
}

// A pair write inference never compared (stored with it off) is still
// answered newest first, and the older value stays visible below.
#[test]
fn unresolved_versions_come_back_newest_first() {
    let (db, _dir) = open_with(CognitiveConfig {
        write_inference: false,
        ..Default::default()
    });
    let old = put(
        &db,
        node(
            MemoryType::Semantic,
            "the staging api key prefix is alpha",
            v(0.95, 1),
        )
        .with_event_time(now() - 9 * DAY_US),
    );
    let new = put(
        &db,
        node(
            MemoryType::Semantic,
            "the staging api key prefix is omega",
            v(0.80, 2),
        )
        .with_event_time(now() - DAY_US),
    );
    let q = query();
    let hits = db.recall_detailed(&RecallRequest::new(&q, 2)).unwrap().hits;
    assert_eq!([hits[0].id, hits[1].id], [new, old]);
    assert!((hits[0].similarity.unwrap() - 0.80).abs() < 1e-3);
}

#[test]
fn the_turn_beside_a_match_is_lifted_and_never_past_it() {
    let (db, _dir) = open();
    let asked = say(&db, "s1", "which hotel did we pick", v(0.9, 1));
    let answer = say(&db, "s1", "miramar", v(0.60, 2));
    let far = say(&db, "s1", "unrelated later remark", v(0.55, 3));
    let other = put(&db, node(MemoryType::Semantic, "a rival fact", v(0.61, 4)));
    for i in 5..25 {
        put(
            &db,
            node(MemoryType::Semantic, &format!("noise {i}"), v(0.2, i)),
        );
    }
    let order = |b| recall(&db, b, 4).iter().map(|h| h.0).collect::<Vec<_>>();
    assert_eq!(
        order(ContextBoostConfig::OFF),
        [asked, other, answer, far],
        "without the boost"
    );
    assert_eq!(
        order(ContextBoostConfig::default()),
        [asked, answer, other, far]
    );
    // However strong the setting, no turn becomes more relevant than the
    // match that lifted it.
    let strong = ContextBoostConfig {
        neighbor_weight: 5.0,
        max_boost: 1.0,
        ..Default::default()
    };
    let q = query();
    let hits = db
        .recall_detailed(&RecallRequest {
            options: HybridOptions {
                context_boost: Some(strong),
                ..Default::default()
            },
            ..RecallRequest::new(&q, 4)
        })
        .unwrap()
        .hits;
    let best = hits.iter().find(|h| h.id == asked).unwrap();
    assert_eq!(best.context_boost, 0.0);
    for h in &hits {
        assert!(h.relevance + h.context_boost <= best.relevance + 1e-6);
    }
}

#[test]
fn a_neighbour_the_search_missed_is_considered() {
    let (db, _dir) = open();
    say(&db, "s1", "which hotel did we pick", v(0.9, 1));
    let answer = say(&db, "s1", "miramar", v(0.1, 2));
    for i in 3..60 {
        put(
            &db,
            node(MemoryType::Semantic, &format!("noise {i}"), v(0.2, i)),
        );
    }
    let strong = ContextBoostConfig {
        neighbor_weight: 0.9,
        max_boost: 0.9,
        ..Default::default()
    };
    let hits = recall(&db, strong, 2);
    assert_eq!(hits[1].0, answer);
}

#[test]
fn a_session_does_not_arrive_as_a_block() {
    let (db, _dir) = open();
    for i in 1..12 {
        let cos = if i == 6 { 0.9 } else { 0.5 };
        say(&db, "s1", &format!("turn {i}"), v(cos, i));
    }
    let lifted = recall(&db, ContextBoostConfig::default(), 11)
        .iter()
        .filter(|h| h.1 > 0.0)
        .count();
    assert_eq!(lifted, 3);
}

#[test]
fn no_session_means_no_boost() {
    let (db, _dir) = open();
    for i in 1..8 {
        put(
            &db,
            node(
                MemoryType::Episodic,
                &format!("remark {i}"),
                v(0.1 * i as f32, i),
            ),
        );
    }
    let boosted = recall(&db, ContextBoostConfig::default(), 7);
    assert!(boosted.iter().all(|h| h.1 == 0.0));
    assert_eq!(boosted, recall(&db, ContextBoostConfig::OFF, 7));
}

#[test]
fn neighbours_stay_within_their_owner() {
    let (db, _dir) = open();
    let (ann, bob) = (UserId::new(), UserId::new());
    let mut ids = Vec::new();
    for (i, user) in [ann, bob, ann].into_iter().enumerate() {
        let n = node(
            MemoryType::Episodic,
            &format!("shared session remark {i}"),
            v(0.9 - 0.2 * i as f32, i + 1),
        )
        .with_user_id(user)
        .with_provenance(Provenance::new(SourceKind::Chat, AgentId::nil()).with_session("same"));
        ids.push(put(&db, n));
    }
    let position = |id| db.get_memory(id).unwrap().provenance.unwrap().position;
    assert_eq!(position(ids[0]), Some(0));
    assert_eq!(position(ids[1]), Some(0), "each owner has its own line");
    assert_eq!(position(ids[2]), Some(1));
    let q = query();
    let hits = db
        .recall_detailed(&RecallRequest {
            user: Some(ann),
            ..RecallRequest::new(&q, 5)
        })
        .unwrap()
        .hits;
    let got: Vec<MemoryId> = hits.iter().map(|h| h.id).collect();
    assert_eq!(got, [ids[0], ids[2]]);
}

#[test]
fn positions_continue_after_reopen_and_forget() {
    let dir = tempfile::tempdir().unwrap();
    let position = |db: &MenteDb, id| db.get_memory(id).unwrap().provenance.unwrap().position;
    let last;
    {
        let db = MenteDb::open(dir.path()).unwrap();
        for i in 1..4 {
            say(&db, "s1", &format!("turn number {i}"), v(0.5, i));
        }
        last = say(&db, "s1", "the last turn", v(0.5, 9));
        assert_eq!(position(&db, last), Some(3));
        db.close().unwrap();
    }
    let db = MenteDb::open(dir.path()).unwrap();
    let next = say(&db, "s1", "after reopen", v(0.5, 10));
    assert_eq!(position(&db, next), Some(4));
    db.forget(last).unwrap();
    let batch = db
        .store_batch(
            (11..13)
                .map(|i| {
                    node(MemoryType::Episodic, &format!("batched {i}"), v(0.5, i)).with_provenance(
                        Provenance::new(SourceKind::Chat, AgentId::nil()).with_session("s1"),
                    )
                })
                .collect(),
        )
        .unwrap();
    assert_eq!(position(&db, batch[0]), Some(5));
    assert_eq!(position(&db, batch[1]), Some(6));
}

fn quiet_config() -> CognitiveConfig {
    CognitiveConfig {
        abstention: AbstentionConfig {
            noise: Some(NoiseLevel {
                mean: 0.1,
                std_dev: 0.08,
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn injection<'a>(embedding: &'a [f32], text: &'a str) -> InjectionQuery<'a> {
    InjectionQuery {
        embedding,
        query_text: Some(text),
        session_id: None,
        exclude_ids: &[],
        max_items: 5,
        max_episodic: 5,
        agent_id: None,
        user_id: None,
        current_project: None,
    }
}

#[test]
fn a_query_nothing_answers_injects_only_pins() {
    let (db, _dir) = open_with(quiet_config());
    for i in 1..60 {
        put(
            &db,
            node(
                MemoryType::Semantic,
                &format!("subject{i} detail{i}"),
                v(0.15, i),
            ),
        );
    }
    let mut pin = node(MemoryType::Procedural, "answer briefly", v(0.0, 61));
    pin.tags = vec!["scope:always".into()];
    let pin = put(&db, pin);

    let q = query();
    let out = db
        .recall_for_injection_report(&injection(&q, "kestrel migration"))
        .unwrap();
    assert!(out.abstained);
    let ids: Vec<MemoryId> = out.items.iter().map(|c| c.node.id).collect();
    assert_eq!(ids, [pin]);

    // The same weak similarity, but the words match: that is an answer.
    let out = db
        .recall_for_injection_report(&injection(&q, "subject7 detail7"))
        .unwrap();
    assert!(!out.abstained);
    assert!(
        out.items
            .iter()
            .any(|c| c.node.content == "subject7 detail7")
    );

    // A similar memory is an answer too.
    let good = put(&db, node(MemoryType::Semantic, "falcon notes", v(0.6, 62)));
    let out = db
        .recall_for_injection_report(&injection(&q, "kestrel migration"))
        .unwrap();
    assert!(!out.abstained);
    assert!(out.items.iter().any(|c| c.node.id == good));
}

// The similarity that stands out among ten memories is what the best of many
// unrelated ones reaches by chance.
#[test]
fn the_bar_rises_with_the_number_of_memories() {
    let returned = |n: usize, best: f32| {
        let (db, _dir) = open_with(quiet_config());
        let nodes = (0..n)
            .map(|i| {
                let e = v(if i == 0 { best } else { 0.05 }, 1 + i % 60);
                node(MemoryType::Semantic, &format!("subject{i} detail{i}"), e)
            })
            .collect();
        db.store_batch(nodes).unwrap();
        let q = query();
        db.recall_detailed(&RecallRequest {
            options: HybridOptions {
                may_abstain: true,
                ..Default::default()
            },
            ..RecallRequest::new(&q, 4)
        })
        .unwrap()
        .hits
        .len()
    };
    // Clear, then plausible, then faint.
    assert_eq!(returned(10, 0.35), 4);
    assert_eq!(returned(400, 0.35), 2);
    assert_eq!(returned(1_500, 0.35), 1);
    // A weaker one is faint among fewer, then lost among them.
    assert_eq!(returned(400, 0.32), 1);
    assert_eq!(returned(1_500, 0.32), 0);
}

// Between a clear match and none there is one that may be the answer. The best
// half of what was asked for comes back then, best first.
#[test]
fn a_plausible_match_returns_the_best_half() {
    let (db, _dir) = open_with(quiet_config());
    // Among ten memories a clear match needs about 0.31, and unrelated ones
    // reach 0.22 half of the time.
    let nodes = (0..10)
        .map(|i| {
            let e = v(0.28 - 0.01 * i as f32, 1 + i);
            node(MemoryType::Semantic, &format!("subject{i} detail{i}"), e)
        })
        .collect();
    let ids = db.store_batch(nodes).unwrap();
    let q = query();
    let search = |k: usize, may_abstain: bool| {
        db.recall_detailed(&RecallRequest {
            options: HybridOptions {
                may_abstain,
                ..Default::default()
            },
            ..RecallRequest::new(&q, k)
        })
        .unwrap()
    };
    let out = search(6, true);
    assert!(!out.abstained);
    let found: Vec<MemoryId> = out.hits.iter().map(|h| h.id).collect();
    assert_eq!(found, ids[..3]);
    assert_eq!(search(1, true).hits.len(), 1);
    assert_eq!(search(6, false).hits.len(), 6);
}

// A right answer to a short question is often no more similar than the best of
// many unrelated memories. The reader gets the best few then, not nothing.
#[test]
fn a_faint_match_returns_the_best_few() {
    let (db, _dir) = open_with(quiet_config());
    // The best of sixty unrelated memories is above 0.28 half of the time and
    // above 0.23 nearly always.
    let nodes = (0..60)
        .map(|i| {
            let e = v(0.25 - 0.004 * i as f32, 1 + i);
            node(MemoryType::Semantic, &format!("subject{i} detail{i}"), e)
        })
        .collect();
    let ids = db.store_batch(nodes).unwrap();
    let q = query();
    let out = db
        .recall_detailed(&RecallRequest {
            options: HybridOptions {
                may_abstain: true,
                ..Default::default()
            },
            ..RecallRequest::new(&q, 10)
        })
        .unwrap();
    assert!(!out.abstained);
    let found: Vec<MemoryId> = out.hits.iter().map(|h| h.id).collect();
    assert_eq!(found, ids[..3]);

    // Injection chooses from a larger pool and returns as small a share.
    let out = db
        .recall_for_injection_report(&InjectionQuery {
            max_items: 8,
            ..injection(&q, "kestrel migration")
        })
        .unwrap();
    assert!(!out.abstained);
    assert_eq!(out.items.len(), 2);
    assert!(out.items.iter().any(|c| c.node.id == ids[0]));
}

#[test]
fn explicit_search_and_uncalibrated_stores_never_go_silent() {
    let q = query();
    let (db, _dir) = open_with(quiet_config());
    put(&db, node(MemoryType::Semantic, "weak", v(0.01, 1)));
    let out = db.recall_detailed(&RecallRequest::new(&q, 3)).unwrap();
    assert_eq!(out.hits.len(), 1);

    let (db, _dir) = open();
    put(&db, node(MemoryType::Semantic, "weak", v(0.01, 1)));
    let out = db
        .recall_for_injection_report(&injection(&q, "nothing alike"))
        .unwrap();
    assert!(!out.abstained);
    assert_eq!(out.items.len(), 1);
}

#[test]
fn pins_left_out_are_named_and_the_users_own_come_first() {
    let mut config = CognitiveConfig {
        always_max: 3,
        ..Default::default()
    };
    config.injection_config.pinned_max_chars = 100;
    let (db, _dir) = open_with(config);
    let pin = |text: String, axis: usize, extra: &[&str]| {
        let mut n = node(MemoryType::Procedural, &text, v(0.0, axis));
        n.tags = vec!["scope:always".into()];
        n.tags.extend(extra.iter().map(|t| t.to_string()));
        put(&db, n)
    };
    let auto: Vec<MemoryId> = (1..4)
        .map(|i| pin(format!("automatic rule number{i}{i}"), i, &[]))
        .collect();
    let huge = pin("x".repeat(500), 5, &["source:manual"]);
    let own = pin("my own standing rule".into(), 6, &["source:manual"]);
    let expired = pin("rule for last spring".into(), 7, &["source:manual"]);
    db.invalidate_memory(expired, now() - DAY_US).unwrap();

    let q = query();
    let out = db
        .recall_for_injection_report(&injection(&q, "anything"))
        .unwrap();
    let kept: Vec<MemoryId> = out
        .items
        .iter()
        .filter(|c| c.reason == SelectionReason::Pinned)
        .map(|c| c.node.id)
        .collect();
    assert_eq!(kept, [auto[0], auto[1], own]);
    let why = |id| {
        out.omitted_pins
            .iter()
            .find(|o| o.id == id)
            .map(|o| o.reason)
    };
    assert_eq!(why(huge), Some(PinOmission::TooLarge));
    assert_eq!(why(auto[2]), Some(PinOmission::TooMany));
    assert_eq!(why(expired), Some(PinOmission::NotCurrent));
    assert_eq!(out.omitted_pins.len(), 3);

    // The form that cannot report returns every current pin.
    let all = db.recall_for_injection(&injection(&q, "anything")).unwrap();
    let pins = all
        .iter()
        .filter(|c| c.reason == SelectionReason::Pinned)
        .count();
    assert_eq!(pins, 5);
}

#[test]
fn a_retried_turn_is_stored_once_and_a_repeated_word_is_not_lost() {
    let dir = tempfile::tempdir().unwrap();
    let db =
        MenteDb::open_with_embedder(dir.path(), Box::new(HashEmbeddingProvider::new(64))).unwrap();
    let mut delta = DeltaTracker::default();
    let mut run = |user: &str, assistant: &str| {
        let input = ProcessTurnInput {
            user_message: user.into(),
            assistant_response: Some(assistant.into()),
            turn_id: 1,
            project_context: None,
            agent_id: None,
            user_id: None,
            session_id: Some("s1".into()),
        };
        db.process_turn(&input, &mut delta).unwrap().stored_ids
    };
    let first = run("book the train", "booked");
    assert_eq!(run("book the train", "booked"), first, "a retry");
    run("and a hotel", "done, two nights");
    let again = run("book the train", "which one?");
    assert_ne!(again[0], first[0], "said again later in the session");
}

#[test]
fn queries_run_for_an_owner_never_return_another_owners_memories() {
    let dir = tempfile::tempdir().unwrap();
    let db =
        MenteDb::open_with_embedder(dir.path(), Box::new(HashEmbeddingProvider::new(64))).unwrap();
    let (ann, bob) = (UserId::new(), UserId::new());
    let (one, two) = (AgentId::new(), AgentId::new());
    let mut ids = Vec::new();
    for (i, (agent, user)) in [
        (one, ann),
        (two, ann),
        (one, bob),
        (AgentId::nil(), UserId::nil()),
        (two, bob),
    ]
    .into_iter()
    .enumerate()
    {
        let mut n = node(
            MemoryType::Semantic,
            &format!("kestrel note {i}"),
            v(0.9, i + 1),
        )
        .with_user_id(user);
        n.agent_id = agent;
        n.tags = vec!["birds".into()];
        ids.push(put(&db, n));
    }
    let start = ids[2];
    for id in &ids {
        if *id != start {
            db.relate(mentedb_core::MemoryEdge {
                source: start,
                target: *id,
                edge_type: mentedb_core::edge::EdgeType::Related,
                weight: 1.0,
                created_at: now(),
                valid_from: None,
                valid_until: None,
                label: None,
            })
            .unwrap();
        }
    }
    let mut expected = vec![ids[0], ids[3]];
    expected.sort();
    for mql in [
        "RECALL memories WHERE content ~> \"kestrel note\" LIMIT 2".to_string(),
        "RECALL memories WHERE tag = \"birds\" LIMIT 2".into(),
        "RECALL memories LIMIT 2".into(),
        "RECALL memories WHERE type = semantic ORDER BY salience DESC LIMIT 2".into(),
        "RECALL memories WHERE type = semantic OR tag = \"x\" LIMIT 2".into(),
        "RECALL memories WHERE created > 0 LIMIT 2".into(),
        format!("TRAVERSE {start} DEPTH 1"),
    ] {
        let mut got: Vec<MemoryId> = db
            .query_scoped(&mql, Some(one), Some(ann))
            .unwrap()
            .iter()
            .map(|s| s.memory.id)
            .collect();
        got.sort();
        assert_eq!(got, expected, "{mql}");
        let window = db.recall_scoped(&mql, Some(one), Some(ann)).unwrap();
        let shown: usize = window.blocks.iter().map(|b| b.memories.len()).sum();
        assert_eq!(shown, 2, "{mql}");
    }
}

// ---- databases written by the previous release ----

/// Written by the 0.48.1 release and closed: two plain facts of which one
/// replaced the other, a project fact, two turns of one session stored the
/// old way (both speakers in one memory, no position), and a pinned rule.
/// Copied so the fixture itself is never modified.
fn release_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    fn copy(src: &std::path::Path, dst: &std::path::Path) {
        std::fs::create_dir_all(dst).unwrap();
        for e in std::fs::read_dir(src).unwrap().flatten() {
            let to = dst.join(e.file_name());
            if e.path().is_dir() {
                copy(&e.path(), &to);
            } else {
                std::fs::copy(e.path(), to).unwrap();
            }
        }
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/db_v0_48_1");
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("db");
    copy(&src, &db);
    (dir, db)
}

#[test]
fn a_database_from_the_previous_release_works_without_migration() {
    let id = |n: u128| MemoryId(uuid::Uuid::from_u128(n));
    let (agent, user) = (
        AgentId(uuid::Uuid::from_u128(0xA)),
        UserId(uuid::Uuid::from_u128(0xB)),
    );
    const T: u64 = 1_700_000_000_000_000;
    let (_tmp, dir) = release_fixture();
    let records = || std::fs::read(dir.join("records.db")).unwrap();
    let before = records();
    let db = MenteDb::open(&dir).unwrap();
    assert_eq!(records(), before, "opening rewrote the records");
    assert_eq!(db.memory_count(), 6);

    let turn = db.get_memory(id(0x203)).unwrap();
    assert_eq!(turn.event_time, None);
    assert_eq!(turn.effective_time(), turn.created_at);
    assert_eq!(turn.provenance.unwrap().position, None);
    assert!(db.get_memory(id(0x201)).unwrap().valid_until.is_some());

    let ids = |q: &[f32], at| -> Vec<MemoryId> {
        db.recall_similar_at(q, 6, at)
            .unwrap()
            .into_iter()
            .map(|h| h.0)
            .collect()
    };
    let phone = [0.0, 1.0, 0.15, 0.0];
    assert_eq!(ids(&phone, now())[0], id(0x202));
    assert!(!ids(&phone, now()).contains(&id(0x201)));
    assert_eq!(ids(&phone, T + 500_000), [id(0x201), id(0x200)]);

    // New turns join the old session. Old turns have no position, so they
    // get the session lift but are nobody's neighbour.
    let mut next = node(
        MemoryType::Episodic,
        "Assistant: I booked it",
        vec![0.2, 0.0, 0.5, 0.2],
    )
    .with_user_id(user)
    .with_provenance(Provenance::new(SourceKind::Chat, agent).with_session("trip"));
    next.agent_id = agent;
    let next = put(&db, next);
    let position = |db: &MenteDb, id| db.get_memory(id).unwrap().provenance.unwrap().position;
    assert!(position(&db, next).is_some());
    assert_eq!(position(&db, id(0x203)), None);

    // The old values can be updated, and everything survives a reopen.
    let mut newer = node(
        MemoryType::Semantic,
        "The support phone line is red",
        vec![0.0, 1.0, 0.3, 0.0],
    )
    .with_user_id(user)
    .with_event_time(T + 9_000_000);
    newer.agent_id = agent;
    newer.memory_type = MemoryType::Correction;
    let newer = put(&db, newer);
    assert_eq!(
        db.get_memory(id(0x202)).unwrap().valid_until,
        Some(T + 9_000_000)
    );
    db.close().unwrap();
    let db = MenteDb::open(&dir).unwrap();
    assert_eq!(db.memory_count(), 8);
    assert_eq!(
        db.get_memory(newer).unwrap().event_time,
        Some(T + 9_000_000)
    );
    assert_eq!(db.recall_similar(&phone, 1).unwrap()[0].0, newer);
    assert_eq!(
        db.get_memory(id(0x200)).unwrap().content,
        "The deploy pipeline runs on every merge to main"
    );
}

/// Thirty past messages of falling similarity, the first at `best`.
fn past_messages(db: &MenteDb, best: f32) -> Vec<MemoryId> {
    (0..30)
        .map(|i| {
            let e = v(best - 0.002 * i as f32, 1 + i);
            say(db, "earlier", &format!("subject{i} detail{i}"), e)
        })
        .collect()
}

fn context_search(db: &MenteDb, k: usize) -> Vec<MemoryId> {
    let q = query();
    let out = db
        .recall_detailed(&RecallRequest {
            options: HybridOptions {
                may_abstain: true,
                unasked: true,
                ..Default::default()
            },
            ..RecallRequest::new(&q, k)
        })
        .unwrap();
    out.hits.iter().map(|h| h.id).collect()
}

fn injected(db: &MenteDb, max_items: usize) -> Vec<MemoryId> {
    let q = query();
    let out = db
        .recall_for_injection_report(&InjectionQuery {
            max_items,
            max_episodic: max_items,
            ..injection(&q, "kestrel migration")
        })
        .unwrap();
    out.items.iter().map(|c| c.node.id).collect()
}

// Past messages resemble a new one more than a fact does. They may not take
// all the places, whether a weak match cuts the result short or not.
#[test]
fn past_messages_do_not_push_a_fact_out() {
    for best in [0.27, 0.6] {
        let (db, _dir) = open_with(quiet_config());
        past_messages(&db, best);
        let fact = put(
            &db,
            node(MemoryType::Semantic, "falcon notes", v(best - 0.04, 40)),
        );
        let found = context_search(&db, 10);
        assert!(found.len() > 1 && found.len() <= 10, "{found:?}");
        assert!(found.contains(&fact), "best {best}");
        let found = injected(&db, 8);
        assert!(found.len() > 1 && found.len() <= 8, "{found:?}");
        assert!(found.contains(&fact), "injected, best {best}");
    }
}

// A fact changes places with the message it was drawn from. The other messages of the same extraction hold what no fact
// says, so they stay.
#[test]
fn a_fact_stands_for_the_message_it_was_drawn_from() {
    let (db, _dir) = open_with(quiet_config());
    let messages = past_messages(&db, 0.6);
    let mut near = v(0.45, 1);
    near[40] = 0.3;
    let fact = node(MemoryType::Semantic, "falcon notes", near);
    let id = fact.id;
    db.store_enrichment_memories(vec![fact], &messages[..3])
        .unwrap();
    let found = context_search(&db, 10);
    assert_eq!(found[0], id);
    assert!(!found.contains(&messages[0]));
    assert_eq!(found[1..3], messages[1..3]);

    // Nor does a fact take the place of a message it was extracted beside when
    // its own message is too far off to be found.
    let far = say(&db, "earlier", "osprey ledger", v(-0.5, 50));
    let mut near = v(-0.4, 50);
    near[41] = 0.1;
    let fact = node(MemoryType::Semantic, "heron ledger", near);
    db.store_enrichment_memories(vec![fact], &[messages[3], far])
        .unwrap();
    assert!(context_search(&db, 10).contains(&messages[3]));
}

// Without facts there is nothing to keep places for.
#[test]
fn messages_alone_fill_the_result() {
    let (db, _dir) = open_with(quiet_config());
    let messages = past_messages(&db, 0.6);
    assert_eq!(context_search(&db, 10), messages[..10]);
}

// In a conversation nearly every message may name the same person. A later
// message that shares only that name with the question is not news on it.
#[test]
fn sharing_only_a_common_name_does_not_make_a_message_newer_news() {
    let (db, _dir) = open_with(quiet_config());
    let start = now() - DAY_US;
    let told = |i: u64, text: String, cos: f32, axis: usize| {
        let mut n = node(MemoryType::Episodic, &text, v(cos, axis));
        n.created_at = start + i * 60_000_000;
        put(&db, n)
    };
    let answer = told(0, "Maria swims at the lake".into(), 0.9, 1);
    for i in 1..30 {
        told(
            i,
            format!("Maria mentioned errand {i}"),
            0.87,
            1 + i as usize,
        );
    }
    let q = query();
    let hits = db
        .recall_detailed(&RecallRequest {
            query_text: Some("Which exercise does Maria enjoy?"),
            ..RecallRequest::new(&q, 10)
        })
        .unwrap()
        .hits;
    assert_eq!(hits[0].id, answer);
}

// In a store of a few memories the words of the subject are held by most of
// them. The newest version still comes first.
#[test]
fn the_newest_version_comes_first_in_a_store_of_two_and_of_five() {
    let told = [
        "Standup is in the red room",
        "We hold standup upstairs now",
        "They moved standup to the kitchen",
        "Our standup happens by video since May",
        "Standup went back to the garden",
    ];
    for versions in [2, told.len()] {
        let (db, _dir) = open_with(quiet_config());
        let start = now() - DAY_US;
        let mut newest = None;
        for (i, text) in told[..versions].iter().enumerate() {
            // The older ones sit a little closer to the question.
            let mut n = node(MemoryType::Episodic, text, v(0.9 - 0.01 * i as f32, 1));
            n.created_at = start + i as u64 * 60_000_000;
            newest = Some(put(&db, n));
        }
        let q = query();
        let hits = db
            .recall_detailed(&RecallRequest {
                query_text: Some("Where is standup?"),
                ..RecallRequest::new(&q, 10)
            })
            .unwrap()
            .hits;
        assert_eq!(Some(hits[0].id), newest, "with {versions} versions");
    }
}
