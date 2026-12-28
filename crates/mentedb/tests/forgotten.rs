//! What somebody asked to have forgotten does not come back by itself: the
//! turn that told it is no longer recalled, and whoever reads it again for
//! facts is told what to leave out.

use mentedb::hosting::MemoryPatch;
use mentedb::prelude::*;
use mentedb::{ChangeKind, EraseOptions, Forgotten, Provenance, RecallRequest, SourceKind};

const FACT: &str = "The user keeps three bantams";

fn vector(near: f32) -> Vec<f32> {
    vec![1.0, near, 0.2, 0.1]
}

struct Story {
    db: MenteDb,
    dir: tempfile::TempDir,
    user: UserId,
}

impl Story {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MenteDb::open(dir.path()).unwrap();
        let user = UserId::new();
        Self { db, dir, user }
    }

    fn turn(&self, text: &str, near: f32) -> MemoryId {
        let mut n = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Episodic,
            text.to_string(),
            vector(near),
        )
        .with_user_id(self.user);
        n.provenance = Some(Provenance::new(SourceKind::Chat, AgentId::nil()));
        let id = n.id;
        self.db.store(n).unwrap();
        id
    }

    fn fact(&self, text: &str, near: f32, from: &[MemoryId]) -> MemoryId {
        let mut n = MemoryNode::new(
            AgentId::nil(),
            MemoryType::Semantic,
            text.to_string(),
            vector(near),
        )
        .with_user_id(self.user);
        if !from.is_empty() {
            n.provenance = Some(self.db.derived_provenance(AgentId::nil(), from));
        }
        let id = n.id;
        self.db.store(n).unwrap();
        id
    }

    fn recalled(&self, near: f32) -> Vec<MemoryId> {
        let q = vector(near);
        let found = self.db.recall_detailed(&RecallRequest {
            user: Some(self.user),
            ..RecallRequest::new(&q, 10)
        });
        found.unwrap().hits.into_iter().map(|h| h.id).collect()
    }

    fn left_out(&self, turn: MemoryId) -> Vec<String> {
        let turn = self.db.get_memory(turn).unwrap();
        texts(self.db.forgotten_about(&[turn]))
    }
}

fn texts(of: Vec<Forgotten>) -> Vec<String> {
    of.into_iter().map(|f| f.text).collect()
}

#[test]
fn the_turn_that_told_it_is_recalled_no_more_and_the_others_are() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let other = s.turn("User: the beds are edged with bottles", 3.0);
    // Read together, as a nightly run does: both are on record as its source.
    let fact = s.fact(FACT, 0.55, &[other, told]);
    let kept = s.fact("The beds are edged with bottles", 3.1, &[other, told]);

    s.db.forget_as_asked(fact).unwrap();
    assert!(s.db.get_memory(fact).is_err());
    let found = s.recalled(0.5);
    assert!(!found.contains(&told) && found.contains(&other) && found.contains(&kept));
    assert_eq!(s.left_out(told), [FACT]);
    assert_eq!(s.left_out(other), [FACT]);
    // The words are kept only where they were said.
    assert!(s.db.get_memory(other).unwrap().forgotten.is_empty());
    let changes = s.db.get_memory(told).unwrap().changes;
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].what, ChangeKind::Ended);
    // It still waits to be read for what else it tells.
    let waiting = s.db.enrichment_candidates(s.user, AgentId::nil());
    assert!(waiting.iter().any(|n| n.id == told));

    let (dir, user) = (s.dir, s.user);
    drop(s.db);
    let db = MenteDb::open(dir.path()).unwrap();
    let s = Story { db, dir, user };
    assert_eq!(s.left_out(told), [FACT]);
}

#[test]
fn a_plain_forget_notes_nothing() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let fact = s.fact(FACT, 0.55, &[told]);
    s.db.forget(fact).unwrap();
    assert!(s.left_out(told).is_empty());
    assert!(s.recalled(0.5).contains(&told));
}

#[test]
fn a_fact_that_names_no_turn_marks_the_closest_one_but_does_not_hide_it() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let far = s.turn("User: the beds are edged with bottles", 9.0);
    let fact = s.fact(FACT, 0.55, &[]);
    s.db.forget_as_asked(fact).unwrap();
    assert!(s.recalled(0.5).contains(&told));
    let note = |id| s.db.get_memory(id).unwrap().forgotten.len();
    assert_eq!((note(told), note(far)), (1, 0));
}

#[test]
fn a_merged_fact_is_followed_back_to_its_turns() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let first = s.fact("Three bantams live there", 0.54, &[told]);
    let merged = s.fact(FACT, 0.9, &[first]);
    s.db.forget_as_asked(merged).unwrap();
    assert_eq!(s.left_out(told), [FACT]);
}

#[test]
fn a_later_mention_is_set_aside_until_the_user_tells_it_again() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let fact = s.fact(FACT, 0.55, &[told]);
    s.db.forget_as_asked(fact).unwrap();

    let echo = s.turn("Assistant: mint is fine with your three bantams", 0.7);
    let notes = s.db.forgotten_about(&[s.db.get_memory(echo).unwrap()]);
    assert_eq!(notes.len(), 1);
    s.db.set_aside(echo, &notes).unwrap();
    assert!(!s.recalled(0.7).contains(&echo));

    // Somebody else neither sees the note nor can lift it.
    let stranger = UserId::new();
    let mut theirs = s.db.get_memory(echo).unwrap();
    theirs.user_id = stranger;
    theirs.id = MemoryId::new();
    assert!(s.db.forgotten_about(&[theirs]).is_empty());
    let again = [FACT.to_string()];
    s.db.told_again(&again, AgentId::nil(), stranger).unwrap();
    assert_eq!(s.left_out(told), [FACT]);

    s.db.told_again(&again, AgentId::nil(), s.user).unwrap();
    assert!(s.left_out(told).is_empty() && s.left_out(echo).is_empty());
}

#[test]
fn a_copy_read_before_the_request_does_not_undo_it() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let fact = s.fact(FACT, 0.55, &[told]);
    let mut copy = s.db.get_memory(told).unwrap();
    s.db.forget_as_asked(fact).unwrap();
    copy.tags.push("read".to_string());
    s.db.store(copy).unwrap();
    assert_eq!(s.left_out(told), [FACT]);
    assert!(!s.recalled(0.5).contains(&told));
    // Nor does a change of something else.
    let patch = MemoryPatch {
        tags: Some(vec!["done".to_string()]),
        ..MemoryPatch::default()
    };
    s.db.update_memory_fields(told, &patch).unwrap();
    assert_eq!(s.left_out(told), [FACT]);
}

#[test]
fn erasing_the_turn_takes_the_note_along() {
    let s = Story::new();
    let told = s.turn("User: we keep three bantams", 0.5);
    let fact = s.fact(FACT, 0.55, &[told]);
    s.db.forget_as_asked(fact).unwrap();
    let receipt = s.db.erase(told, EraseOptions::default()).unwrap();
    assert!(!receipt.verification.unwrap().residual_found);
    for file in std::fs::read_dir(s.dir.path()).unwrap().flatten() {
        if file.path().is_file() {
            let bytes = std::fs::read(file.path()).unwrap();
            let found = bytes.windows(FACT.len()).any(|w| w == FACT.as_bytes());
            assert!(!found, "{:?}", file.path());
        }
    }
}
