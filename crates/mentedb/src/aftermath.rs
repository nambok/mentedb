//! What a change touches.
//!
//! When a fact is replaced, other memories may have leaned on how it was: a
//! plan made for the old house, advice that needed the old schedule. They share
//! few words with the change, so no search brings the two together later, and
//! the memory is read as if nothing had happened.
//!
//! [`MenteDb::trace_changes_with_llm`] works this out once, when the change is
//! known: a judge says what may have rested on the old fact, those statements
//! are searched for, and the memories found are read beside the change. One
//! that could now go wrong is linked to it, with the reason. Nothing is closed
//! or rewritten. [`MenteDb::changes_since`] gives the changes to show beside a
//! memory.

use std::collections::{HashMap, HashSet};

use mentedb_cognitive::llm::{CognitiveLlmService, LlmJudge, LlmJudgeError};
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::AttributeValue;
use mentedb_core::types::MemoryId;
use mentedb_core::{MemoryEdge, MemoryNode};
use mentedb_graph::csr::StoredEdge;

use crate::MenteDb;
use crate::hosting::MemoryPatch;
use crate::llm_consolidation::{now_micros, scope_key};

/// Opens the label of a link from a change to a memory it put in doubt. The
/// graph is one file, which an earlier release could not open if it held a
/// kind of link that release does not know, so these are `Related` links.
const IN_DOUBT: &str = "in doubt since: ";

/// On a memory that replaced another: the replaced ones already traced.
const TRACED: &str = "mentedb.traced";

/// Neighbors looked up for each statement, and how many are read at most.
const NEAR_EACH: usize = 8;
const READ_AT_MOST: usize = 30;

/// A change that puts a memory in doubt.
#[derive(Debug, Clone)]
pub struct ChangeSince {
    /// How it is now.
    pub change: MemoryNode,
    /// What the memory needed that is gone.
    pub why: String,
}

/// What [`MenteDb::trace_changes_with_llm`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Traced {
    /// Changes read to the end.
    pub changes: usize,
    /// Memories put in doubt.
    pub in_doubt: usize,
    /// Changes left for the next time because a call failed.
    pub failed: usize,
}

impl MenteDb {
    /// Every `(newer, older)` where the newer memory took the place of the
    /// older one and nobody has looked at what else that touches, latest first.
    pub fn untraced_changes(&self) -> Vec<(MemoryId, MemoryId)> {
        let edges = self.graph().graph().conflict_edges();
        let mut pairs: Vec<(u64, MemoryId, MemoryId)> = edges
            .into_iter()
            .filter(|(_, _, kind, _)| *kind == EdgeType::Supersedes)
            .filter_map(|(newer, older, _, _)| {
                let (n, _) = self.change(newer, older)?;
                Some((n.effective_time(), newer, older))
            })
            .collect();
        pairs.sort_unstable_by(|a, b| b.cmp(a));
        pairs.into_iter().map(|(_, n, o)| (n, o)).collect()
    }

    /// The changes among [`Self::untraced_changes`] that these memories made.
    pub fn untraced_changes_of(&self, newer: &[MemoryId]) -> Vec<(MemoryId, MemoryId)> {
        let mut pairs = Vec::new();
        for id in newer {
            let edges = self.graph().graph().outgoing(*id);
            pairs.extend(
                edges
                    .into_iter()
                    .filter(|(older, e)| {
                        e.edge_type == EdgeType::Supersedes && self.change(*id, *older).is_some()
                    })
                    .map(|(older, _)| (*id, older)),
            );
        }
        pairs
    }

    /// Both sides of a change that is still so and was not traced.
    fn change(&self, newer: MemoryId, older: MemoryId) -> Option<(MemoryNode, MemoryNode)> {
        let (n, o) = (self.get_memory(newer).ok()?, self.get_memory(older).ok()?);
        let open = !n.is_invalidated()
            && n.agent_id == o.agent_id
            && n.user_id == o.user_id
            && !n.stands_alone()
            && !o.stands_alone()
            && n.is_settled()
            && n.content.trim() != o.content.trim()
            && !traced(&n).contains(&older.to_string());
        open.then_some((n, o))
    }

    /// Work out which memories leaned on what each `(newer, older)` replaced
    /// and link them to the change.
    ///
    /// Takes two calls for each change, and one more for each memory that looks
    /// doubtful. No lock is held during a call. A change whose call failed is
    /// left for the next time, one that was traced is not read again.
    pub async fn trace_changes_with_llm<J: LlmJudge>(
        &self,
        changes: &[(MemoryId, MemoryId)],
        judge: J,
    ) -> MenteResult<Traced> {
        let svc = CognitiveLlmService::new(judge);
        let mut done = Traced::default();
        for &(newer, older) in changes {
            let Some((now, before)) = self.change(newer, older) else {
                continue;
            };
            let doubts = match self.doubts(&now, &before, &svc).await {
                Ok(doubts) => doubts,
                Err(e) => {
                    tracing::warn!(error = %e, "tracing what a change touches failed");
                    done.failed += 1;
                    continue;
                }
            };
            // It was replaced itself while the judge was reading.
            if self.change(newer, older).is_none() {
                continue;
            }
            for (id, why) in doubts {
                if self.changes_since(id).iter().any(|c| c.change.id == newer) {
                    continue;
                }
                self.relate(MemoryEdge {
                    source: newer,
                    target: id,
                    edge_type: EdgeType::Related,
                    weight: 0.5,
                    created_at: now_micros(),
                    valid_from: None,
                    valid_until: None,
                    label: Some(format!("{IN_DOUBT}{}", why.trim())),
                })?;
                done.in_doubt += 1;
            }
            self.note_traced(newer, older)?;
            done.changes += 1;
        }
        Ok(done)
    }

    /// The memories a change puts in doubt, each with the reason.
    async fn doubts<J: LlmJudge>(
        &self,
        now: &MemoryNode,
        before: &MemoryNode,
        svc: &CognitiveLlmService<J>,
    ) -> Result<Vec<(MemoryId, String)>, LlmJudgeError> {
        let new = format!("{} ({})", now.content, now.date());
        let statements = svc.rested_on(&before.content, &new).await?;
        let found = self.leaning_on(now, before, &statements);
        let mut doubts = Vec::new();
        if !found.is_empty() {
            let notes: Vec<&str> = found.iter().map(|n| n.content.as_str()).collect();
            for doubt in svc.in_doubt(&before.content, &new, &notes).await? {
                let Some(note) = doubt.note.checked_sub(1).and_then(|i| found.get(i)) else {
                    continue;
                };
                if svc
                    .confirm_doubt(&before.content, &new, &note.content, &doubt.why)
                    .await?
                {
                    doubts.push((note.id, doubt.why));
                }
            }
        }
        // What the replaced fact had put in doubt was written for the fact
        // before that one. It may hold again, or still not.
        let first = self.first_version(before);
        for (id, why) in self.put_in_doubt_by(before.id) {
            let Ok(note) = self.get_memory(id) else {
                continue;
            };
            if doubts.iter().any(|(d, _)| *d == id) || !self.may_doubt(&note, now) {
                continue;
            }
            if svc
                .confirm_doubt(&first.content, &new, &note.content, &why)
                .await?
            {
                doubts.push((id, why));
            }
        }
        Ok(doubts)
    }

    /// Current memories from before the change that the statements, or either
    /// side of the change, lead to. Closest first.
    fn leaning_on(
        &self,
        now: &MemoryNode,
        before: &MemoryNode,
        statements: &[String],
    ) -> Vec<MemoryNode> {
        let mut texts: Vec<Vec<f32>> = statements
            .iter()
            .filter(|s| !s.trim().is_empty())
            .take(5)
            .filter_map(|s| self.embed_text(s).ok().flatten())
            .collect();
        texts.push(now.embedding.clone());
        texts.push(before.embedding.clone());
        let mut best: HashMap<MemoryId, f32> = HashMap::new();
        for embedding in texts.iter().filter(|e| !e.is_empty()) {
            let near = self
                .nearest(
                    embedding,
                    NEAR_EACH + 2,
                    Some(now.agent_id),
                    Some(now.user_id),
                )
                .unwrap_or_default();
            let near = near
                .into_iter()
                .filter(|(id, _)| *id != now.id && *id != before.id);
            for (id, sim) in near.take(NEAR_EACH) {
                let known = best.entry(id).or_insert(sim);
                *known = known.max(sim);
            }
        }
        let mut ranked: Vec<(MemoryId, f32)> = best.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked
            .into_iter()
            .filter_map(|(id, _)| self.get_memory(id).ok())
            .filter(|n| self.may_doubt(n, now))
            .take(READ_AT_MOST)
            .collect()
    }

    /// Whether `note` is a current memory of the same owner and project,
    /// written before `change`.
    fn may_doubt(&self, note: &MemoryNode, change: &MemoryNode) -> bool {
        let at = now_micros();
        note.agent_id == change.agent_id
            && note.user_id == change.user_id
            && scope_key(&note.tags) == scope_key(&change.tags)
            && !note.stands_alone()
            && note.effective_time() < change.effective_time()
            && note.is_valid_at(at)
            && !self.hidden_by_edge(note.id, at, at)
    }

    /// The oldest version of what `node` says now.
    fn first_version(&self, node: &MemoryNode) -> MemoryNode {
        const STEPS: usize = 16;
        self.supersession_history(node.id, STEPS)
            .ok()
            .and_then(|mut older| older.pop())
            .unwrap_or_else(|| node.clone())
    }

    fn put_in_doubt_by(&self, change: MemoryId) -> Vec<(MemoryId, String)> {
        self.graph()
            .graph()
            .outgoing(change)
            .into_iter()
            .filter_map(|(id, e)| Some((id, reason(&e)?.to_string())))
            .collect()
    }

    /// The changes since `id` was written that put it in doubt, latest first.
    /// A change that was itself replaced says nothing any more: what came after
    /// it was looked at on its own.
    pub fn changes_since(&self, id: MemoryId) -> Vec<ChangeSince> {
        let edges = self.graph().graph().incoming(id);
        let marked: Vec<(MemoryId, String)> = edges
            .into_iter()
            .filter_map(|(from, e)| Some((from, reason(&e)?.to_string())))
            .collect();
        if marked.is_empty() {
            return Vec::new();
        }
        let Ok(node) = self.get_memory(id) else {
            return Vec::new();
        };
        let at = now_micros();
        let mut changes: Vec<ChangeSince> = marked
            .into_iter()
            .filter_map(|(from, why)| {
                let change = self.get_memory(from).ok()?;
                let stands = change.agent_id == node.agent_id
                    && change.user_id == node.user_id
                    && change.is_valid_at(at)
                    && !self.hidden_by_edge(from, at, at);
                stands.then_some(ChangeSince { change, why })
            })
            .collect();
        changes.sort_by_key(|c| std::cmp::Reverse((c.change.effective_time(), c.change.id)));
        changes
    }

    fn note_traced(&self, newer: MemoryId, older: MemoryId) -> MenteResult<()> {
        let mut known = traced(&self.get_memory(newer)?);
        known.insert(older.to_string());
        let mut known: Vec<String> = known.into_iter().collect();
        known.sort_unstable();
        self.update_memory_fields(
            newer,
            &MemoryPatch {
                attributes: HashMap::from([(
                    TRACED.to_string(),
                    AttributeValue::String(known.join(" ")),
                )]),
                ..Default::default()
            },
        )?;
        Ok(())
    }
}

fn traced(node: &MemoryNode) -> HashSet<String> {
    match node.attributes.get(TRACED) {
        Some(AttributeValue::String(ids)) => ids.split(' ').map(str::to_string).collect(),
        _ => HashSet::new(),
    }
}

/// Why a link puts its target in doubt, or None when it is another kind.
fn reason(edge: &StoredEdge) -> Option<&str> {
    if edge.valid_until.is_some() {
        return None;
    }
    edge.label.as_deref()?.strip_prefix(IN_DOUBT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mentedb_core::memory::MemoryType;
    use mentedb_core::types::AgentId;
    use mentedb_embedding::hash_provider::HashEmbeddingProvider;

    const OLD: &str = "Ines cycles to the studio";
    const NEW: &str = "Ines takes the ferry to the studio";
    const PLAN: &str = "Ines should fetch the clay on her way to the studio with the bike trailer";
    const OTHER: &str = "Ines glazes her bowls on Fridays at the studio";

    /// Answers each kind of question by what is in it, as a model would.
    #[derive(Clone, Copy)]
    struct Reader {
        confirms: bool,
        fails: bool,
    }

    impl LlmJudge for Reader {
        async fn complete(&self, system: &str, user: &str) -> Result<String, LlmJudgeError> {
            if self.fails {
                return Ok("no answer".to_string());
            }
            if system.contains("\"statements\"") {
                return Ok(r#"{"statements": ["she carries clay on the bike trailer"]}"#.into());
            }
            if system.contains("\"doubtful\"") {
                let found = user
                    .lines()
                    .find(|l| l.contains("trailer"))
                    .and_then(|l| l.split('.').next()?.parse::<usize>().ok());
                return Ok(match found {
                    Some(n) => format!(r#"{{"doubtful": [{{"note": {n}, "why": "the bike"}}]}}"#),
                    None => r#"{"doubtful": []}"#.to_string(),
                });
            }
            Ok(format!(r#"{{"check": "", "affected": {}}}"#, self.confirms))
        }
    }

    const YES: Reader = Reader {
        confirms: true,
        fails: false,
    };

    struct Store {
        db: MenteDb,
        agent: AgentId,
        _dir: tempfile::TempDir,
    }

    impl Store {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let embedder = Box::new(HashEmbeddingProvider::new(256));
            Self {
                db: MenteDb::open_with_embedder(dir.path(), embedder).unwrap(),
                agent: AgentId::new(),
                _dir: dir,
            }
        }

        fn add(&self, text: &str, day: u64, tags: &[&str]) -> MemoryId {
            let embedding = self.db.embed_text(text).unwrap().unwrap();
            let mut node = MemoryNode::new(
                self.agent,
                MemoryType::Semantic,
                text.to_string(),
                embedding,
            );
            node.created_at = day * 86_400_000_000;
            node.tags = tags.iter().map(|t| t.to_string()).collect();
            let id = node.id;
            self.db.store(node).unwrap();
            id
        }

        fn replace(&self, newer: MemoryId, older: MemoryId) {
            let at = self.db.get_memory(newer).unwrap().created_at;
            self.db.invalidate_memory(older, at).unwrap();
            self.db
                .relate(MemoryEdge {
                    source: newer,
                    target: older,
                    edge_type: EdgeType::Supersedes,
                    weight: 1.0,
                    created_at: at,
                    valid_from: Some(at),
                    valid_until: None,
                    label: Some("judged".to_string()),
                })
                .unwrap();
        }

        fn why(&self, id: MemoryId) -> Vec<(MemoryId, String)> {
            let since = self.db.changes_since(id);
            since.into_iter().map(|c| (c.change.id, c.why)).collect()
        }
    }

    #[tokio::test]
    async fn what_leaned_on_the_old_fact_is_put_in_doubt_once() {
        let s = Store::new();
        let old = s.add(OLD, 1, &[]);
        let plan = s.add(PLAN, 2, &[]);
        let other = s.add(OTHER, 2, &[]);
        let elsewhere = s.add(
            "Ines keeps the bike trailer at the depot",
            2,
            &["scope:project:depot"],
        );
        let new = s.add(NEW, 3, &[]);
        let later = s.add("Ines sold the bike trailer", 4, &[]);
        s.replace(new, old);
        assert_eq!(s.db.untraced_changes(), [(new, old)]);
        assert_eq!(s.db.untraced_changes_of(&[new, plan]), [(new, old)]);

        let changes = s.db.untraced_changes();
        let done = s.db.trace_changes_with_llm(&changes, YES).await.unwrap();
        assert_eq!(
            done,
            Traced {
                changes: 1,
                in_doubt: 1,
                failed: 0
            }
        );
        assert_eq!(s.why(plan), [(new, "the bike".to_string())]);
        for id in [old, other, elsewhere, later, new] {
            assert!(s.why(id).is_empty());
        }
        // It is still a current memory, in its own words.
        let kept = s.db.get_memory(plan).unwrap();
        assert!(!kept.is_invalidated() && kept.content == PLAN);
        // Traced once, it is not read again.
        assert!(s.db.untraced_changes().is_empty());
        let again = s.db.trace_changes_with_llm(&changes, YES).await.unwrap();
        assert_eq!(again, Traced::default());
    }

    #[tokio::test]
    async fn a_false_alarm_leaves_no_mark_and_a_failed_call_is_tried_again() {
        let s = Store::new();
        let old = s.add(OLD, 1, &[]);
        let plan = s.add(PLAN, 2, &[]);
        let new = s.add(NEW, 3, &[]);
        s.replace(new, old);
        let changes = s.db.untraced_changes();
        let broken = Reader { fails: true, ..YES };
        let done = s.db.trace_changes_with_llm(&changes, broken).await.unwrap();
        assert_eq!((done.changes, done.failed), (0, 1));
        assert_eq!(s.db.untraced_changes(), changes);

        let no = Reader {
            confirms: false,
            ..YES
        };
        let done = s.db.trace_changes_with_llm(&changes, no).await.unwrap();
        assert_eq!((done.changes, done.in_doubt), (1, 0));
        assert!(s.why(plan).is_empty() && s.db.untraced_changes().is_empty());
    }

    #[tokio::test]
    async fn a_later_change_settles_the_doubt_again() {
        for confirms in [true, false] {
            let s = Store::new();
            let old = s.add(OLD, 1, &[]);
            let plan = s.add(PLAN, 2, &[]);
            let new = s.add(NEW, 3, &[]);
            s.replace(new, old);
            let changes = s.db.untraced_changes();
            s.db.trace_changes_with_llm(&changes, YES).await.unwrap();
            let last = s.add("Ines is driven to the studio", 5, &[]);
            s.replace(last, new);
            // The ferry is no longer how it is, so it says nothing any more.
            assert!(s.why(plan).is_empty());
            let changes = s.db.untraced_changes();
            assert_eq!(changes, [(last, new)]);
            let reader = Reader { confirms, ..YES };
            s.db.trace_changes_with_llm(&changes, reader).await.unwrap();
            let still: Vec<MemoryId> = s.why(plan).into_iter().map(|(id, _)| id).collect();
            assert_eq!(still, if confirms { vec![last] } else { vec![] });
        }
    }

    #[tokio::test]
    async fn forgetting_the_change_takes_the_doubt_with_it() {
        let s = Store::new();
        let old = s.add(OLD, 1, &[]);
        let plan = s.add(PLAN, 2, &[]);
        let new = s.add(NEW, 3, &[]);
        s.replace(new, old);
        let changes = s.db.untraced_changes();
        s.db.trace_changes_with_llm(&changes, YES).await.unwrap();
        s.db.forget(new).unwrap();
        assert!(s.why(plan).is_empty());
    }
}
