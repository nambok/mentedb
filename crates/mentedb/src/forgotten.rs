//! Keeping forgotten what somebody asked to have forgotten.
//!
//! [`MenteDb::forget`] removes a memory, but the conversation it was drawn from
//! is still there: it is recalled, and whoever reads it again for facts stores
//! the same one again. [`MenteDb::forget_as_asked`] is for when a person asks.
//! It also notes on the turn that told it what is no longer to be taken from
//! it, and that turn is recalled no more.
//!
//! The engine never judges by words whether a text says a forgotten thing. It
//! gives whoever draws facts from a conversation what to leave out
//! ([`MenteDb::forgotten_about`]), and is told in return which turns touch it
//! ([`MenteDb::set_aside`]) and what the user told anew
//! ([`MenteDb::told_again`]).

use std::collections::HashSet;

use mentedb_core::change::{Change, ChangeKind, ChangedBy};
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{Forgotten, MemoryNode};
use mentedb_index::manager::FORGOTTEN_KEY;

use crate::MenteDb;
use crate::llm_consolidation::now_micros;

/// Notes kept on one turn, and how many are given for one reading.
const NOTES_EACH: usize = 32;
const NOTES_AT_MOST: usize = 16;

/// How far a fact is followed back to the turns behind it, through the facts
/// it was merged from.
const STEPS_BACK: usize = 4;

impl MenteDb {
    /// Forget a memory because its owner asked for it. Like
    /// [`Self::forget`], and what it said does not come back by itself: the
    /// turn that told it keeps a note, and is no longer recalled. Use
    /// [`Self::erase`] when the bytes have to go too.
    pub fn forget_as_asked(&self, id: MemoryId) -> MenteResult<()> {
        if let Ok(node) = self.get_memory(id)
            && !node.stands_alone()
            && let Some((turn, sure)) = self.turn_that_told(&node)
        {
            let note = Forgotten {
                text: node.content.clone(),
                at: now_micros(),
            };
            self.note_forgotten(turn, &[note], sure)?;
        }
        self.forget(id)
    }

    /// What the owner of these turns asked to have forgotten, for whoever
    /// draws facts from them: what was told in the turns themselves first,
    /// then what was told in the turns most like them.
    pub fn forgotten_about(&self, turns: &[MemoryNode]) -> Vec<Forgotten> {
        let mut found: Vec<(f32, Forgotten)> = Vec::new();
        for holder in self.turns_with_notes() {
            let near = turns
                .iter()
                .filter(|t| visible(&holder, t.agent_id, t.user_id))
                .map(|t| match t.id == holder.id {
                    true => f32::INFINITY,
                    false => Self::cosine(&t.embedding, &holder.embedding),
                })
                .max_by(f32::total_cmp);
            if let Some(near) = near {
                found.extend(holder.forgotten.into_iter().map(|f| (near, f)));
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut seen = HashSet::new();
        found.retain(|(_, f)| seen.insert(f.text.clone()));
        found.truncate(NOTES_AT_MOST);
        found.into_iter().map(|(_, f)| f).collect()
    }

    /// [`Self::forgotten_about`] as text for a model that reads `turns`.
    #[cfg(feature = "enrichment")]
    pub fn forgotten_prompt(&self, turns: &[MemoryNode]) -> String {
        let last = turns.iter().map(|t| t.created_at).max().unwrap_or(0);
        let forgotten = self.forgotten_about(turns);
        let (since, before): (Vec<&Forgotten>, _) = forgotten.iter().partition(|f| f.at > last);
        let texts = |of: Vec<&'_ Forgotten>| -> Vec<String> {
            of.into_iter().map(|f| f.text.clone()).collect()
        };
        let (since, before) = (texts(since), texts(before));
        mentedb_extraction::prompts::forgotten_prompt(
            &since.iter().map(String::as_str).collect::<Vec<_>>(),
            &before.iter().map(String::as_str).collect::<Vec<_>>(),
        )
    }

    /// This turn touches what was to be forgotten: the assistant brought it
    /// up, or it is the request itself. It is recalled no more, and keeps the
    /// same note.
    pub fn set_aside(&self, turn: MemoryId, forgotten: &[Forgotten]) -> MenteResult<()> {
        self.note_forgotten(turn, forgotten, true)
    }

    /// The user told these again: they are no longer to be left out. Only the
    /// notes this owner can see go.
    pub fn told_again(&self, texts: &[String], agent: AgentId, user: UserId) -> MenteResult<()> {
        for mut holder in self.turns_with_notes() {
            let before = holder.forgotten.len();
            holder.forgotten.retain(|f| !texts.contains(&f.text));
            if holder.forgotten.len() == before || !visible(&holder, agent, user) {
                continue;
            }
            if let Some(page) = self.page_of(holder.id) {
                self.update_node(page, &holder)?;
                self.index.reindex_tags(&holder);
            }
        }
        Ok(())
    }

    fn turns_with_notes(&self) -> Vec<MemoryNode> {
        let ids = self.index.bitmap.query_tag(FORGOTTEN_KEY);
        ids.into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .collect()
    }

    /// The turn that told `fact`, and whether it is on record as its source.
    /// Facts are drawn from several turns at once, all of them on record: it
    /// is the one closest to the fact. A fact somebody stored directly names
    /// none: then it is the closest of its owner, which may be another.
    fn turn_that_told(&self, fact: &MemoryNode) -> Option<(MemoryId, bool)> {
        let mut seen = HashSet::from([fact.id]);
        let mut turns: Vec<MemoryNode> = Vec::new();
        let mut step = vec![fact.clone()];
        for _ in 0..STEPS_BACK {
            let mut next = Vec::new();
            for node in &step {
                let on_record = node.provenance.iter().flat_map(|p| p.derived_from.clone());
                let linked = self
                    .graph
                    .graph()
                    .outgoing(node.id)
                    .into_iter()
                    .filter(|(_, e)| e.edge_type == EdgeType::Derived)
                    .map(|(id, _)| id)
                    .collect::<Vec<_>>();
                for id in on_record.chain(linked) {
                    let same_owner =
                        |n: &MemoryNode| n.agent_id == fact.agent_id && n.user_id == fact.user_id;
                    if seen.insert(id)
                        && let Ok(source) = self.get_memory(id)
                        && same_owner(&source)
                    {
                        match source.is_raw_turn() {
                            true => turns.push(source),
                            false => next.push(source),
                        }
                    }
                }
            }
            step = next;
        }
        let sure = !turns.is_empty();
        if !sure && !fact.embedding.is_empty() {
            let near = self.nearest(&fact.embedding, 20, Some(fact.agent_id), Some(fact.user_id));
            turns = near
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(id, _)| self.get_memory(id).ok())
                .find(|n| {
                    n.is_raw_turn() && n.agent_id == fact.agent_id && n.user_id == fact.user_id
                })
                .into_iter()
                .collect();
        }
        let to = |n: &MemoryNode| Self::cosine(&n.embedding, &fact.embedding);
        let told = turns.iter().max_by(|a, b| to(a).total_cmp(&to(b)))?;
        Some((told.id, sure))
    }

    /// Note `forgotten` on both halves of a turn, and close them with `hide`.
    fn note_forgotten(
        &self,
        turn: MemoryId,
        forgotten: &[Forgotten],
        hide: bool,
    ) -> MenteResult<()> {
        for id in std::iter::once(turn).chain(self.other_half(turn)) {
            let Some(page) = self.page_of(id) else {
                continue;
            };
            let mut node = self.storage.load_memory(page)?;
            for f in forgotten {
                node.forgotten.retain(|had| had.text != f.text);
                node.forgotten.push(f.clone());
            }
            let over = node.forgotten.len().saturating_sub(NOTES_EACH);
            node.forgotten.drain(..over);
            if hide && !node.is_invalidated() {
                let now = now_micros();
                node.invalidate(now);
                node.changes.push(Change {
                    at: now,
                    what: ChangeKind::Ended,
                    by: ChangedBy::Request,
                    other: None,
                });
            }
            self.update_node(page, &node)?;
            self.index.reindex_tags(&node);
        }
        Ok(())
    }
}

/// Whether somebody asking as `agent` and `user` may see `node`.
fn visible(node: &MemoryNode, agent: AgentId, user: UserId) -> bool {
    (node.agent_id == agent || node.agent_id == AgentId::nil())
        && (node.user_id == user || node.user_id == UserId::nil())
}
