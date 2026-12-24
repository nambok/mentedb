//! Questions about the memories themselves: what was done last, what is known
//! about the one who asks.

use mentedb::context::DeltaTracker;
use mentedb::injection::{InjectionQuery, SelectionReason};
use mentedb::prelude::*;
use mentedb::process_turn::ProcessTurnInput;
use mentedb::recall::RecallRequest;
use mentedb::{Asked, Provenance, SourceKind, Speaker};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 256;
const LAST: &str = "What was the last thing I worked on?";
const ME: &str = "What do you know about me?";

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
    MenteDb::open_with_embedder(dir, Box::new(Words)).unwrap()
}

fn turn(session: &str, text: &str, at: u64, user: UserId) -> MemoryNode {
    let mut n = MemoryNode::new(
        AgentId::nil(),
        MemoryType::Episodic,
        text.into(),
        Vec::new(),
    )
    .with_user_id(user);
    n.created_at = at;
    n.tags = vec!["turn".into()];
    n.provenance = Some(Provenance {
        session_id: Some(session.into()),
        ..Provenance::new(SourceKind::Chat, AgentId::nil())
    });
    n
}

fn fact(text: &str, salience: f32, user: UserId) -> MemoryNode {
    let mut n = MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        text.into(),
        Vec::new(),
    )
    .with_user_id(user);
    n.salience = salience;
    n.provenance = Some(Provenance {
        said_by: Some(Speaker::User),
        ..Provenance::new(SourceKind::Api, AgentId::nil())
    });
    n
}

fn said(user: UserId, text: &str, turn_id: u64) -> ProcessTurnInput {
    ProcessTurnInput {
        user_message: text.into(),
        assistant_response: Some("noted".into()),
        turn_id,
        project_context: None,
        agent_id: None,
        user_id: Some(user.0),
        session_id: None,
    }
}

fn answers(db: &MenteDb, message: &str, session: &str, user: UserId) -> Vec<String> {
    let embedding = embed(message);
    db.recall_for_injection(&InjectionQuery {
        embedding: &embedding,
        query_text: Some(message),
        session_id: Some(session),
        user_id: Some(user),
        max_items: 5,
        max_episodic: 2,
        agent_id: None,
        current_project: None,
        exclude_ids: &[],
    })
    .unwrap()
    .into_iter()
    .filter(|c| {
        matches!(
            c.reason,
            SelectionReason::LastWork | SelectionReason::AboutUser
        )
    })
    .map(|c| c.node.content)
    .collect()
}

#[test]
fn the_last_work_comes_from_the_latest_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let nobody = UserId::nil();
    for (session, text, at) in [
        ("old", "User: rename the invoices folder please", 1_000),
        ("b", "User: move the footer to the left", 2_000),
        ("a", "User: write the holiday mail for customers", 3_000),
        ("a", "User: ok go on", 3_500),
        ("new", "User: design the seating chart generator", 4_000),
        (
            "new",
            "Assistant: the seating chart generator is finished",
            4_001,
        ),
        ("now", "User: good morning to you, friend", 5_000),
    ] {
        db.store(turn(session, text, at, nobody)).unwrap();
    }
    let got = answers(&db, LAST, "now", nobody);
    assert_eq!(got[0], "Assistant: the seating chart generator is finished");
    assert_eq!(got[1], "User: design the seating chart generator");
    assert!(got.contains(&"User: move the footer to the left".to_string()));
    // Too little to tell anything, too old, or said in this very session.
    assert!(!got.iter().any(|t| t.contains("go on")));
    assert!(!got.iter().any(|t| t.contains("invoices folder")));
    assert!(!got.iter().any(|t| t.contains("good morning")));
}

#[test]
fn what_is_known_of_a_user_is_theirs_and_the_weightiest_first() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (ana, ben) = (UserId::new(), UserId::new());
    db.store(fact("Ana keeps bees on a rooftop", 0.4, ana))
        .unwrap();
    db.store(fact("Ana cannot eat walnuts", 0.9, ana)).unwrap();
    db.store(fact("Ben restores wooden boats", 0.9, ben))
        .unwrap();
    assert_eq!(
        answers(&db, ME, "s", ana),
        vec!["Ana cannot eat walnuts", "Ana keeps bees on a rooftop"]
    );
    assert_eq!(
        answers(&db, ME, "s", ben),
        vec!["Ben restores wooden boats"]
    );

    // The same in a turn, which would otherwise come back empty.
    let input = said(ana, ME, 1);
    let turn = db
        .recall_turn_context(&input, &mut DeltaTracker::new())
        .unwrap();
    assert!(!turn.abstained);
    let texts: Vec<&str> = turn
        .context
        .iter()
        .map(|m| m.memory.content.as_str())
        .collect();
    assert!(texts.contains(&"Ana cannot eat walnuts"));
    assert!(!texts.contains(&"Ben restores wooden boats"));
}

#[test]
fn a_message_about_something_asks_neither() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let asked = |m: &str| db.asked(m, &embed(m));
    assert_eq!(asked(LAST), Some(Asked::LastWork));
    assert_eq!(asked(ME), Some(Asked::AboutMe));
    assert_eq!(asked("Continue."), None);
    assert_eq!(asked("What are you working on?"), None);
    assert_eq!(asked("rename the last column in the orders table"), None);
}

#[test]
fn expected_topics_stay_with_their_owner() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (ana, ben) = (UserId::new(), UserId::new());
    let mut seen = DeltaTracker::new();
    let mut say = |user: UserId, text: &str, turn_id: u64| {
        db.process_turn(&said(user, text, turn_id), &mut seen)
            .unwrap()
            .predicted_topics
    };
    for i in 0..3 {
        say(ana, "my surgery is on monday", i * 2);
        say(ana, "who feeds the cat meanwhile", i * 2 + 1);
    }
    let topics = say(ben, "my surgery is on monday", 9);
    assert!(topics.iter().all(|t| !t.contains("cat")), "{topics:?}");
    assert_eq!(db.get_resume_context(), None);
}

#[test]
fn a_correction_of_one_user_leaves_shared_and_other_memories() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (ana, ben) = (UserId::new(), UserId::new());
    let text = "The office opens at nine every weekday";
    let shared = fact(text, 0.5, UserId::nil());
    let of_ben = fact(text, 0.5, ben);
    let ids = [shared.id, of_ben.id];
    db.store(shared).unwrap();
    db.store(of_ben).unwrap();
    db.store(fact(text, 0.5, ana)).unwrap();
    let mut correction = fact("The office opens at ten every weekday", 0.5, ana);
    correction.memory_type = MemoryType::Correction;
    db.store(correction).unwrap();
    let embedding = embed(text);
    let found: Vec<MemoryId> = db
        .recall_detailed(&RecallRequest {
            query_text: Some(text),
            user: Some(ben),
            ..RecallRequest::new(&embedding, 10)
        })
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    for id in ids {
        assert!(found.contains(&id));
    }
}

#[test]
fn pruning_rules_keeps_the_same_rule_of_two_users() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut ids = Vec::new();
    for user in [UserId::new(), UserId::new()] {
        let mut rule = fact("Answer in French", 0.5, user);
        rule.tags = vec!["scope:always".into(), "source:manual".into()];
        ids.push(rule.id);
        db.store(rule).unwrap();
    }
    assert!(db.prune_standing_rules().unwrap().pruned.is_empty());
    assert!(ids.iter().all(|id| db.get_memory(*id).is_ok()));
}
