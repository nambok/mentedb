//! Something to do later comes up when its time or its moment has come, and
//! until someone says that it is done.

use mentedb::context::DeltaTracker;
use mentedb::injection::{InjectionQuery, SelectionReason};
use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::recall::{NoiseLevel, RecallRequest};
use mentedb::{
    CognitiveConfig, InjectionOutcome, Intention, IntentionChange, IntentionState, StoreOutcome,
};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 256;
const DAY: u64 = 86_400 * 1_000_000;
const TODO: &str = "Rotate the signing key";
const MOMENT: &str = "release three went live tonight";
const OTHER: &str = "please straighten footer links on mobile";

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

fn open(dir: &std::path::Path) -> MenteDb {
    let mut c = CognitiveConfig::default();
    c.abstention.noise = Some(NoiseLevel {
        mean: 0.05,
        std_dev: 0.08,
    });
    MenteDb::open_with_embedder_and_config(dir, Box::new(Words), c).unwrap()
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}

fn node(todo: &str, intention: Intention) -> MemoryNode {
    MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        todo.into(),
        Vec::new(),
    )
    .with_intention(intention)
}

fn at_release(todo: &str) -> MemoryNode {
    node(todo, Intention::when("release three is out")).with_situations([MOMENT])
}

fn put(db: &MenteDb, n: MemoryNode) -> MemoryId {
    let id = n.id;
    assert_eq!(db.store_with_outcome(n).unwrap(), StoreOutcome::Stored);
    id
}

#[derive(Default)]
struct Ask<'a> {
    text: &'a str,
    message: Option<&'a str>,
    session: Option<&'a str>,
    project: Option<&'a str>,
    user: Option<UserId>,
    seen: &'a [MemoryId],
}

fn said(text: &str) -> Ask<'_> {
    Ask {
        text,
        ..Ask::default()
    }
}

fn shown(db: &MenteDb, ask: Ask<'_>) -> Vec<(MemoryId, SelectionReason)> {
    let query = InjectionQuery {
        embedding: &embed(ask.text),
        query_text: Some(ask.text),
        session_id: ask.session,
        exclude_ids: ask.seen,
        max_items: 8,
        max_episodic: 3,
        agent_id: None,
        user_id: ask.user,
        current_project: ask.project,
    };
    match ask.message {
        Some(message) => db.recall_for_message(message, &query),
        None => db.recall_for_injection_report(&query),
    }
    .unwrap()
    .items
    .into_iter()
    .map(|c| (c.node.id, c.reason))
    .collect()
}

fn note_shown(db: &MenteDb, id: MemoryId) {
    db.record_outcome(&InjectionOutcome {
        shown: &[id],
        ..Default::default()
    })
    .unwrap();
}

#[test]
fn it_comes_up_at_its_moment_and_not_for_words_it_shares() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = put(&db, at_release(TODO));
    assert_eq!(shown(&db, said(MOMENT)), [(id, SelectionReason::Moment)]);
    assert_eq!(shown(&db, said(OTHER)), []);
    // Talking about the thing itself is not the moment for it.
    assert_eq!(shown(&db, said("rotate the signing key how does one")), []);
    // Asked for, it is found like any memory.
    let ask = "rotate the signing key when";
    let hits = db
        .recall_detailed(&RecallRequest {
            query_text: Some(ask),
            ..RecallRequest::new(&embed(ask), 5)
        })
        .unwrap()
        .hits;
    assert!(hits.iter().any(|h| h.id == id));
}

#[test]
fn a_moment_told_in_passing_counts() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = put(&db, at_release(TODO));
    let long = |name: &str| (0..80).map(|i| format!("{name}{i} ")).collect::<String>();
    // As a whole the message is about everything else.
    let run_on = format!("{} {MOMENT} {}", long("before"), long("after"));
    assert_eq!(shown(&db, said(&run_on)), []);
    let message = format!("{}. {MOMENT}. {}", long("before"), long("after"));
    assert_eq!(shown(&db, said(&message)), [(id, SelectionReason::Moment)]);
}

#[test]
fn an_earlier_message_does_not_bring_it_up() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    put(&db, at_release(TODO));
    let blend = format!("{OTHER}. {MOMENT}");
    let ask = Ask {
        message: Some(OTHER),
        ..said(&blend)
    };
    assert_eq!(shown(&db, ask), []);
}

#[test]
fn it_comes_up_from_its_time_on_whatever_the_message_and_the_project() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut due = node(TODO, Intention::due(now() - DAY));
    due.tags.push("scope:project:site".into());
    let due = put(&db, due);
    put(&db, node("Renew the lease", Intention::due(now() + DAY)));
    put(
        &db,
        node("Hand in the talk", Intention::due(now() - 31 * DAY)),
    );
    let mut elsewhere = at_release("Tell partners");
    elsewhere.tags.push("scope:project:site".into());
    let elsewhere = put(&db, elsewhere);

    let in_shop = |text| Ask {
        project: Some("shop"),
        ..said(text)
    };
    assert_eq!(shown(&db, in_shop(OTHER)), [(due, SelectionReason::Due)]);
    // "The release is out" is that of the project it was said in.
    assert_eq!(shown(&db, in_shop(MOMENT)), [(due, SelectionReason::Due)]);
    assert!(shown(&db, said(MOMENT)).contains(&(elsewhere, SelectionReason::Moment)));

    let turn = db
        .process_turn(
            &ProcessTurnInput {
                user_message: OTHER.into(),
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
    assert!(turn.context.iter().any(|m| m.memory.id == due));
}

#[test]
fn being_shown_is_not_being_done() {
    let dir = tempfile::tempdir().unwrap();
    let id;
    {
        let db = open(dir.path());
        let mut n = at_release(TODO);
        n.tags.push("session:monday".into());
        id = put(&db, n);
        // The session that asked for it sees it too, but only once.
        let monday = |seen| Ask {
            session: Some("monday"),
            seen,
            ..said(MOMENT)
        };
        assert_eq!(shown(&db, monday(&[])), [(id, SelectionReason::Moment)]);
        assert_eq!(shown(&db, monday(&[id])), []);
        note_shown(&db, id);
        db.close().unwrap();
    }
    let db = open(dir.path());
    let i = db.get_memory(id).unwrap().intention.unwrap();
    assert_eq!((i.state, i.shown_count), (IntentionState::Shown, 1));
    assert_eq!(shown(&db, said(MOMENT)), [(id, SelectionReason::Moment)]);
    for change in [IntentionChange::Done, IntentionChange::Cancelled] {
        db.change_intention(id, &change).unwrap();
        assert_eq!(shown(&db, said(MOMENT)), []);
        assert!(db.intentions(None, None, false).is_empty());
        assert_eq!(db.intentions(None, None, true).len(), 1);
        // A reply that was already under way does not open it again.
        note_shown(&db, id);
        assert!(db.intentions(None, None, false).is_empty());
        db.change_intention(id, &IntentionChange::Waiting).unwrap();
        assert_eq!(shown(&db, said(MOMENT)), [(id, SelectionReason::Moment)]);
    }
}

#[test]
fn a_moved_one_leaves_its_old_moment_for_good() {
    let dir = tempfile::tempdir().unwrap();
    let id;
    let arrival = "the replacement disk arrived this morning";
    {
        let db = open(dir.path());
        id = put(&db, at_release(TODO));
        let moved = IntentionChange::from_words(
            "moved",
            Some("the disk arrives".into()),
            None,
            vec![arrival.into()],
        )
        .unwrap();
        let node = db.change_intention(id, &moved).unwrap();
        assert_eq!(node.intention.unwrap().state, IntentionState::Moved);
        assert_eq!(shown(&db, said(MOMENT)), []);
        db.close().unwrap();
    }
    let db = open(dir.path());
    assert_eq!(shown(&db, said(MOMENT)), []);
    assert_eq!(shown(&db, said(arrival)), [(id, SelectionReason::Moment)]);
    let to_now = IntentionChange::from_words("moved", None, Some(now() - 1), Vec::new()).unwrap();
    db.change_intention(id, &to_now).unwrap();
    assert_eq!(shown(&db, said(OTHER)), [(id, SelectionReason::Due)]);
    assert!(IntentionChange::from_words("moved", None, None, Vec::new()).is_err());
    assert!(IntentionChange::from_words("later", None, None, Vec::new()).is_err());
}

#[test]
fn it_is_never_merged_with_a_fact_or_with_one_that_is_done() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    put(
        &db,
        MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            TODO.into(),
            Vec::new(),
        ),
    );
    let first = put(&db, at_release(TODO));
    // Asked for twice, it is one.
    assert_eq!(
        db.store_with_outcome(at_release(TODO)).unwrap(),
        StoreOutcome::Duplicate { of: first }
    );
    db.change_intention(first, &IntentionChange::Done).unwrap();
    let again = put(&db, at_release(TODO));
    assert_eq!(shown(&db, said(MOMENT)), [(again, SelectionReason::Moment)]);
    assert!(db.is_decay_exempt(&db.get_memory(first).unwrap()));
    assert!(
        db.change_intention(MemoryId::new(), &IntentionChange::Done)
            .is_err()
    );
}

#[test]
fn others_do_not_see_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (me, you) = (UserId::new(), UserId::new());
    let id = put(&db, at_release(TODO).with_user_id(me));
    let by = |user| Ask {
        user: Some(user),
        ..said(MOMENT)
    };
    assert_eq!(db.intentions(None, Some(me), false).len(), 1);
    assert!(db.intentions(None, Some(you), false).is_empty());
    assert_eq!(shown(&db, by(me)), [(id, SelectionReason::Moment)]);
    assert_eq!(shown(&db, by(you)), []);
}
