//! What is known already, and how a project went.
//!
//! [`MenteDb::known_about`] gives the stored facts a conversation turn is
//! about, for whoever draws new facts from it. An assistant that remembers
//! says what it remembers; read without the store, that looks like news and is
//! stored again each time somebody asks.
//!
//! [`MenteDb::project_history`] gives the facts of a project from first to
//! last. Search brings what resembles the question; how something went is also
//! in what does not.

use std::collections::HashSet;

use mentedb_core::MemoryNode;
use mentedb_core::error::MenteResult;
use mentedb_core::types::{AgentId, MemoryId, UserId};

use crate::MenteDb;
use crate::llm_consolidation::now_micros;

/// Facts looked up for one turn, and how many are given for all of them.
const KNOWN_EACH: usize = 6;
const KNOWN_AT_MOST: usize = 24;

/// A project with more memories than this is not read as a whole: the ones
/// closest to the question are.
const READ_WHOLE: usize = 400;

/// The facts of a project in the order they came to be true.
#[derive(Debug, Clone, Default)]
pub struct ProjectHistory {
    /// First to last. Replaced ones are among them: they are part of how it
    /// went, and [`MemoryNode::is_invalidated`] tells them apart.
    pub facts: Vec<MemoryNode>,
    /// Facts there was no room for.
    pub left_out: usize,
}

/// A fact, as opposed to what was said, a reminder or a summary of many.
fn is_fact(node: &MemoryNode) -> bool {
    !node.is_raw_turn() && !node.stands_alone() && node.intention.is_none()
}

impl MenteDb {
    /// The current facts these turns are about, closest first for each turn.
    /// Only what the owner of a turn can see is looked up for it.
    pub fn known_about(&self, turns: &[MemoryNode]) -> MenteResult<Vec<MemoryNode>> {
        let mut seen: HashSet<MemoryId> = turns.iter().map(|t| t.id).collect();
        let mut known = Vec::new();
        // Shared out, so that the last turn of many still gets its own.
        let each = (KNOWN_AT_MOST / turns.len().max(1)).clamp(2, KNOWN_EACH);
        for turn in turns.iter().filter(|t| !t.embedding.is_empty()) {
            // What was said resembles a turn more than the facts do.
            let near = self.nearest(
                &turn.embedding,
                each * 5,
                Some(turn.agent_id),
                Some(turn.user_id),
            )?;
            let facts = near
                .into_iter()
                .filter_map(|(id, _)| self.get_memory(id).ok())
                .filter(is_fact)
                .take(each);
            for fact in facts {
                if known.len() < KNOWN_AT_MOST && seen.insert(fact.id) {
                    known.push(fact);
                }
            }
        }
        Ok(known)
    }

    /// The facts of `project` from first to last, in at most `room` characters.
    /// When they do not all fit, those closest to `about` are given. `agent`
    /// and `user` limit it to what they can see, `skip` leaves out memories
    /// with one of these tags.
    pub fn project_history(
        &self,
        project: &str,
        about: &str,
        room: usize,
        agent: Option<AgentId>,
        user: Option<UserId>,
        skip: &[&str],
    ) -> MenteResult<ProjectHistory> {
        let tag = format!("scope:project:{project}");
        let hidden = self.ids_with_any_tag(skip);
        let ids: Vec<MemoryId> = self
            .memory_ids_with_tag(&tag)
            .into_iter()
            .filter(|id| !hidden.contains(id))
            .collect();
        let total = ids.len();
        let question = self.embed_text(about)?.unwrap_or_default();
        let ids = if total > READ_WHOLE && !question.is_empty() {
            self.recall_similar_filtered_at(
                &question,
                READ_WHOLE,
                now_micros(),
                Some(&[tag.as_str()]),
                None,
            )?
            .into_iter()
            .map(|(id, _)| id)
            .filter(|id| !hidden.contains(id))
            .collect()
        } else {
            ids
        };
        let read = ids.len();
        let mut facts: Vec<MemoryNode> = ids
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .filter(is_fact)
            .filter(|n| agent.is_none_or(|a| n.agent_id == a || n.agent_id.is_nil()))
            .filter(|n| user.is_none_or(|u| n.user_id == u || n.user_id.is_nil()))
            .collect();
        let known = facts.len() + (total - read.min(total));
        let size = |n: &MemoryNode| n.content.chars().count();
        if facts.iter().map(size).sum::<usize>() > room {
            let near =
                |n: &MemoryNode| crate::injection::cosine_similarity(&n.embedding, &question);
            facts.sort_by(|a, b| near(b).total_cmp(&near(a)).then(a.id.cmp(&b.id)));
            let mut left = room;
            facts.retain(|n| {
                let fits = size(n) <= left;
                if fits {
                    left -= size(n);
                }
                fits
            });
        }
        facts.sort_by_key(|n| (n.effective_time(), n.created_at, n.id));
        Ok(ProjectHistory {
            left_out: known - facts.len(),
            facts,
        })
    }
}

#[cfg(test)]
mod tests {
    use mentedb_core::memory::MemoryType;
    use mentedb_embedding::hash_provider::HashEmbeddingProvider;

    use super::*;

    struct Store {
        _dir: tempfile::TempDir,
        db: MenteDb,
    }

    impl Store {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let embedder = Box::new(HashEmbeddingProvider::new(256));
            Self {
                db: MenteDb::open_with_embedder(dir.path(), embedder).unwrap(),
                _dir: dir,
            }
        }

        fn node(&self, text: &str, day: u64, kind: MemoryType, tags: &[&str]) -> MemoryNode {
            let embedding = self.db.embed_text(text).unwrap().unwrap();
            let mut node = MemoryNode::new(AgentId::nil(), kind, text.to_string(), embedding);
            node.created_at = day * 86_400_000_000;
            node.tags = tags.iter().map(|t| t.to_string()).collect();
            node
        }

        fn add(&self, text: &str, day: u64, kind: MemoryType, tags: &[&str]) -> MemoryId {
            let node = self.node(text, day, kind, tags);
            let id = node.id;
            self.db.store(node).unwrap();
            id
        }

        fn told(&self, about: &str, room: usize) -> (Vec<String>, usize) {
            let h = self
                .db
                .project_history("kiln", about, room, None, None, &["action"])
                .unwrap();
            (h.facts.into_iter().map(|n| n.content).collect(), h.left_out)
        }
    }

    const KILN: &str = "scope:project:kiln";

    #[test]
    fn a_turn_brings_the_facts_it_is_about_and_no_turns() {
        let s = Store::new();
        let fact = s.add(
            "the kiln fires at 1100 degrees",
            1,
            MemoryType::Semantic,
            &[],
        );
        for day in 2..12 {
            s.add(
                "User: how hot does the kiln fire?",
                day,
                MemoryType::Episodic,
                &["turn"],
            );
        }
        let turn = s.node(
            "User: how hot does the kiln fire? Assistant: at 1100 degrees",
            20,
            MemoryType::Episodic,
            &["turn"],
        );
        let known = s.db.known_about(std::slice::from_ref(&turn)).unwrap();
        assert_eq!(known.iter().map(|n| n.id).collect::<Vec<_>>(), [fact]);

        // Somebody else's turn does not bring it out.
        let mut own = s.node("Mira's glaze is ash blue", 3, MemoryType::Semantic, &[]);
        own.user_id = UserId::new();
        s.db.store(own.clone()).unwrap();
        let mut theirs = turn;
        theirs.user_id = UserId::new();
        let known = s.db.known_about(&[theirs]).unwrap();
        assert!(known.iter().all(|n| n.id != own.id));
        assert!(s.db.known_about(&[]).unwrap().is_empty());
    }

    #[test]
    fn a_project_is_told_from_first_to_last_with_what_was_dropped() {
        let s = Store::new();
        s.add("the kiln moved to gas", 3, MemoryType::Semantic, &[KILN]);
        let old = s.add("the kiln runs on wood", 1, MemoryType::Semantic, &[KILN]);
        s.db.invalidate_memory(old, 3 * 86_400_000_000).unwrap();
        s.add(
            "the shed needs paint",
            2,
            MemoryType::Semantic,
            &["scope:project:shed"],
        );
        s.add("User: hello", 2, MemoryType::Episodic, &[KILN, "turn"]);
        s.add("ran a command", 2, MemoryType::Semantic, &[KILN, "action"]);
        let all = ["the kiln runs on wood", "the kiln moved to gas"];
        assert_eq!(
            s.told("how did it go", 1_000),
            (all.map(String::from).to_vec(), 0)
        );
        // Without room for all, what the question is about stays.
        assert_eq!(
            s.told("the kiln moved to gas", 25),
            (vec![all[1].to_string()], 1)
        );
        let none =
            s.db.project_history("boat", "how did it go", 1_000, None, None, &[])
                .unwrap();
        assert!(none.facts.is_empty() && none.left_out == 0);
    }
}
