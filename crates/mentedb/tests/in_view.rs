//! A reader is sent nothing it has, and is told when what it has is no longer
//! so.

use mentedb::injection::InjectionQuery;
use mentedb::prelude::*;
use mentedb::recall::NoiseLevel;
use mentedb::{CognitiveConfig, InView, MemoryPatch, ViewChange};
use mentedb_embedding::provider::EmbeddingProvider;

const DIMS: usize = 256;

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

fn fact(text: &str) -> MemoryNode {
    MemoryNode::new(
        AgentId::nil(),
        MemoryType::Semantic,
        text.into(),
        Vec::new(),
    )
}

fn put(db: &MenteDb, n: MemoryNode) -> MemoryId {
    let id = n.id;
    db.store(n).unwrap();
    id
}

#[test]
fn a_change_is_told_once_and_only_when_there_is_one() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let [edited, replaced, ended, gone, same] = [
        "checkout waits thirty seconds",
        "sessions live in redis",
        "deploys are frozen",
        "the user eats no sugar",
        "invoices start with a year",
    ]
    .map(|text| put(&db, fact(text)));
    let mut seen: Vec<InView> = [edited, replaced, ended, gone, same]
        .map(|id| InView {
            id,
            version: db.version_in_view(&db.get_memory(id).unwrap()),
        })
        .to_vec();
    assert!(db.corrections(&seen, None, None).is_empty());

    let mut n = db.get_memory(edited).unwrap();
    n.content = "checkout waits twelve seconds".into();
    n.embedding.clear();
    db.store(n).unwrap();
    let step = db
        .supersede_memory(replaced, fact("sessions moved over to postgres"), now())
        .unwrap();
    let last = db
        .supersede_memory(step, fact("all login state now sits in sqlite"), now())
        .unwrap();
    let end = MemoryPatch {
        valid_until: Some(Some(now())),
        ..Default::default()
    };
    db.update_memory_fields(ended, &end).unwrap();
    db.forget(gone).unwrap();
    // A tag is no news to a reader.
    let tag = MemoryPatch {
        tags: Some(vec!["billing".into()]),
        ..Default::default()
    };
    db.update_memory_fields(same, &tag).unwrap();

    let told = db.corrections(&seen, None, None);
    let what: Vec<_> = told.iter().map(|c| (c.id, c.change.as_str())).collect();
    assert_eq!(
        what,
        [
            (edited, "edited"),
            (replaced, "replaced"),
            (ended, "ended"),
            (gone, "removed"),
        ]
    );
    // The one that holds today, not the step between.
    assert!(matches!(&told[1].change, ViewChange::Replaced(n) if n.id == last));
    for c in told {
        seen.iter_mut().find(|v| v.id == c.id).unwrap().version = c.version;
    }
    assert!(db.corrections(&seen, None, None).is_empty());
}

#[test]
fn a_rule_put_together_with_its_copy_still_holds() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let copies = [
        "never deploy on a friday",
        "no deploys on fridays, the user says",
    ]
    .map(|text| put(&db, fact(text)));
    let mut seen = copies.map(|id| InView {
        id,
        version: db.version_in_view(&db.get_memory(id).unwrap()),
    });
    let kept = db.consolidate_cluster(&copies).unwrap();
    let closed = copies.iter().filter(|id| **id != kept);
    for id in closed {
        assert!(db.get_memory(*id).unwrap().valid_until.is_some());
    }
    let told = db.corrections(&seen, None, None);
    assert!(told.is_empty(), "nothing ended: {told:?}");

    // What becomes of the kept one is news.
    let mut n = db.get_memory(kept).unwrap();
    n.content = "deploys on fridays are fine before noon".into();
    n.embedding.clear();
    db.store(n).unwrap();
    let told = db.corrections(&seen, None, None);
    assert!(!told.is_empty());
    for c in &told {
        assert_eq!(c.change.now().map(|n| n.id), Some(kept), "{c:?}");
        seen.iter_mut().find(|v| v.id == c.id).unwrap().version = c.version.clone();
    }
    db.invalidate_memory(kept, now()).unwrap();
    let fresh = copies.map(|id| InView {
        id,
        version: String::new(),
    });
    let told = db.corrections(&fresh, None, None);
    assert!(told.iter().all(|c| c.change.as_str() == "ended") && !told.is_empty());
}

#[test]
fn another_user_learns_nothing_from_an_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (me, you) = (UserId::new(), UserId::new());
    let id = put(&db, fact("mine alone").with_user_id(me));
    let guess = [InView {
        id,
        version: "0".into(),
    }];
    assert_eq!(db.corrections(&guess, None, Some(me)).len(), 1);
    assert!(db.corrections(&guess, None, Some(you)).is_empty());
}

#[test]
fn no_weaker_match_moves_up_for_one_that_is_in_view() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    for i in 0..12 {
        put(
            &db,
            fact(&format!(
                "orders table note{i} about{i} columns{i} number{i}"
            )),
        );
    }
    let ask = "what do we know of the orders table";
    let recall = |seen: &[MemoryId]| -> Vec<MemoryId> {
        db.recall_for_injection(&InjectionQuery {
            embedding: &embed(ask),
            query_text: Some(ask),
            session_id: None,
            exclude_ids: seen,
            max_items: 4,
            max_episodic: 2,
            agent_id: None,
            user_id: None,
            current_project: None,
        })
        .unwrap()
        .into_iter()
        .map(|c| c.node.id)
        .collect()
    };
    let first = recall(&[]);
    assert!(first.len() > 1, "{}", first.len());
    assert_eq!(recall(&first[..1]), first[1..]);
    assert!(recall(&first).is_empty());
}
