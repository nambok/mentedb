//! Recall by both names. When a search mentions something that has gone by
//! another name, the same search is made with the words of the other name, and
//! the two take turns. The vector stays that of the question.

use mentedb_core::error::MenteResult;
use mentedb_core::names::{RENAMED_TAG, Renamed};
use mentedb_core::types::MemoryId;

use crate::recall::{RecallHit, RecallOrder, RecallOutcome, RecallRequest};
use crate::{MenteDb, agent_visible, user_visible};

/// Changes of name looked at in one recall, newest first.
const MOST: usize = 256;

/// Where `name` stands in `text` as words of its own. Both in lower case.
fn find_name(text: &str, name: &str) -> Option<usize> {
    let letter = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    text.match_indices(name).map(|(at, _)| at).find(|&at| {
        !letter(text[..at].chars().next_back()) && !letter(text[at + name.len()..].chars().next())
    })
}

/// `text` with each name in it replaced by the others of the same thing, and
/// which of `known` that rests on. None when it mentions none of them.
fn by_other_names(text: &str, known: &[Renamed]) -> Option<(String, Vec<usize>)> {
    let lower = text.to_lowercase();
    // Names of one thing, followed over several changes.
    let mut groups: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
    for (i, r) in known.iter().enumerate() {
        let mut names = vec![r.old.to_lowercase(), r.new.to_lowercase()];
        let mut from = vec![i];
        groups.retain(|(other, rests)| {
            let same = other.iter().any(|n| names.contains(n));
            if same {
                from.extend(rests);
                for n in other {
                    if !names.contains(n) {
                        names.push(n.clone());
                    }
                }
            }
            !same
        });
        groups.push((names, from));
    }
    let mut other = lower;
    let mut rests_on = Vec::new();
    for (mut names, from) in groups {
        // The longest first: "Harbor Lite" is not "Harbor".
        names.sort_by_key(|n| std::cmp::Reverse(n.len()));
        let Some((at, name)) = names
            .iter()
            .find_map(|n| find_name(&other, n).map(|at| (at, n.clone())))
        else {
            continue;
        };
        let rest: Vec<&str> = names
            .iter()
            .filter(|n| **n != name)
            .map(String::as_str)
            .collect();
        other.replace_range(at..at + name.len(), &rest.join(" "));
        rests_on.extend(from);
    }
    (!rests_on.is_empty()).then_some((other, rests_on))
}

impl MenteDb {
    /// Recall with every part of the result: ranking score, true cosine
    /// similarity, and whether recall chose to return nothing. The other
    /// recall methods are thin wrappers around this one.
    pub fn recall_detailed(&self, req: &RecallRequest<'_>) -> MenteResult<RecallOutcome> {
        let first = self.recall_by_these_words(req)?;
        let (Some(text), RecallOrder::Score) = (req.query_text, req.order) else {
            return Ok(first);
        };
        let mut ids = self.memory_ids_with_tag(RENAMED_TAG);
        if ids.is_empty() {
            return Ok(first);
        }
        ids.sort_by(|a, b| b.cmp(a));
        let (from, known): (Vec<MemoryId>, Vec<Renamed>) = ids
            .into_iter()
            .take(MOST)
            .filter_map(|id| {
                let node = self.get_memory(id).ok()?;
                let seen =
                    agent_visible(node.agent_id, req.agent) && user_visible(node.user_id, req.user);
                Some((id, Renamed::on(&node).filter(|_| seen)?))
            })
            .unzip();
        let Some((other, rests_on)) = by_other_names(text, &known) else {
            return Ok(first);
        };
        let mut second = *req;
        second.query_text = Some(&other);
        let second = self.recall_by_these_words(&second)?;
        let rests_on: Vec<MemoryId> = rests_on.into_iter().map(|i| from[i]).collect();
        let shown = self.memories_in_force(&rests_on, req);
        Ok(joined(first, second, &shown))
    }
}

/// Both results as one, no longer than the longer of them. What came by the
/// other name is preceded by the memory that says the two are one, or a reader
/// could not tell.
fn joined(first: RecallOutcome, second: RecallOutcome, says_so: &[MemoryId]) -> RecallOutcome {
    let most = first.hits.len().max(second.hits.len());
    let mut hits = first.hits.clone();
    let mut by_other: Vec<MemoryId> = Vec::new();
    // Each search is as good a judge as the other, and how its scores compare
    // with the other's says nothing: a place in one is worth that place in
    // the other.
    for (place, mut hit) in second.hits.into_iter().enumerate() {
        if let Some(peer) = first.hits.get(place) {
            hit.score = hit.score.max(peer.score);
        }
        match hits.iter_mut().find(|h| h.id == hit.id) {
            Some(own) => own.score = own.score.max(hit.score),
            None => {
                by_other.push(hit.id);
                hits.push(hit);
            }
        }
    }
    // Stable, so that the words as asked come first of two in one place.
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(most);
    if most > 1
        && let Some(at) = hits.iter().position(|h| by_other.contains(&h.id))
        && !hits[..at].iter().any(|h| says_so.contains(&h.id))
        && let Some(id) = says_so.first()
    {
        hits.retain(|h| h.id != *id);
        let at = at.min(hits.len()).min(most - 2);
        let like = hits.get(at).or(hits.last()).copied();
        if let Some(like) = like {
            hits.insert(
                at,
                RecallHit {
                    id: *id,
                    similarity: None,
                    situation: None,
                    linked: true,
                    ..like
                },
            );
        }
        hits.truncate(most);
    }
    RecallOutcome {
        abstained: hits.is_empty() && (first.abstained || second.abstained),
        faint: first.faint && second.faint,
        hits,
        ..first
    }
}

#[cfg(test)]
mod tests {
    use mentedb_core::MemoryNode;
    use mentedb_core::memory::MemoryType;
    use mentedb_core::types::{AgentId, UserId};
    use mentedb_embedding::hash_provider::HashEmbeddingProvider;

    use super::*;

    fn renamed(old: &str, new: &str) -> Renamed {
        Renamed {
            old: old.into(),
            new: new.into(),
        }
    }

    #[test]
    fn a_name_is_swapped_for_the_others_of_the_same_thing() {
        let known = [
            renamed("Ledgerline", "Copperfin"),
            renamed("Copperfin", "Tin Whistle"),
            renamed("Harbor", "Quay"),
        ];
        let other = |text: &str| by_other_names(text, &known).map(|(t, _)| t);
        assert_eq!(other("who runs Ledgerline?").unwrap(), {
            "who runs tin whistle copperfin?"
        });
        assert_eq!(other("the quay's roof").unwrap(), "the harbor's roof");
        // Part of another word is not the name.
        assert_eq!(other("harborside walks"), None);
        assert_eq!(other("anything else"), None);
        assert_eq!(by_other_names("quay", &known).unwrap().1, [2]);
    }

    #[test]
    fn what_is_no_change_of_name_is_not_noted() {
        for (old, new) in [("a", "Quay"), ("Quay", " quay "), ("", "Quay")] {
            assert_eq!(renamed(old, new).checked(), None);
        }
        assert_eq!(renamed("Quay", &"x".repeat(81)).checked(), None);
    }

    struct Store {
        _dir: tempfile::TempDir,
        db: MenteDb,
    }

    impl Store {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let embedder = Box::new(HashEmbeddingProvider::new(256));
            let db = MenteDb::open_with_embedder(dir.path(), embedder).unwrap();
            Self { db, _dir: dir }
        }

        fn add(&self, text: &str, user: UserId, renamed: Option<Renamed>) -> MemoryId {
            let vector = self.db.embed_text(text).unwrap().unwrap();
            let kind = MemoryType::Semantic;
            let mut node =
                MemoryNode::new(AgentId::nil(), kind, text.to_string(), vector).with_user_id(user);
            if let Some(r) = renamed {
                r.note_on(&mut node);
            }
            let id = node.id;
            self.db.store(node).unwrap();
            id
        }

        fn ask(&self, text: &str, user: UserId) -> Vec<MemoryId> {
            let vector = self.db.embed_text(text).unwrap().unwrap();
            let found = self.db.recall_detailed(&RecallRequest {
                query_text: Some(text),
                user: Some(user),
                ..RecallRequest::new(&vector, 3)
            });
            found.unwrap().hits.into_iter().map(|h| h.id).collect()
        }
    }

    #[test]
    fn what_was_said_under_the_old_name_is_found_by_the_new_one() {
        let s = Store::new();
        let (mira, tom) = (UserId::new(), UserId::new());
        for user in [mira, tom] {
            for n in 0..12 {
                s.add(&format!("Copperfin meeting note {n} on hiring"), user, None);
            }
        }
        let port = s.add("Ledgerline listens on port 7070", mira, None);
        let theirs = s.add("Ledgerline listens on port 9090", tom, None);
        let ask = "Copperfin?";
        assert!(!s.ask(ask, mira).contains(&port));

        let says = s.add(
            "The finance service is called Copperfin now",
            mira,
            Some(renamed("Ledgerline", "Copperfin")),
        );
        let found = s.ask(ask, mira);
        let at = |id| found.iter().position(|h| *h == id);
        assert!(at(port).is_some(), "{found:?}");
        assert!(at(says) < at(port), "{found:?}");
        // One person's names change nothing for another.
        assert!(!s.ask(ask, tom).contains(&theirs));
    }
}
