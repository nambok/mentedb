//! What a conversation opens with.
//!
//! Someone who meets you again remembers what you did last and what matters to
//! you before you say anything. So the first message of a session brings the
//! latest work and the weightiest facts about the one who writes, whatever the
//! message says and in whatever language. "What was I working on?" then finds
//! its answer already there.
//!
//! Only the store decides this: a session no memory has yet is a new one. The
//! message is never read for it.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use mentedb_core::intention::INTENTION_TAG;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryNode, Speaker};
use mentedb_index::owners::Scope;

use crate::recall::{node_active_at, now_micros};
use crate::{MenteDb, agent_visible, user_visible};

/// How much a new session opens with. Both 0 turns it off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpeningConfig {
    /// Most memories of the latest work.
    pub last_work: usize,
    /// Most facts about the user.
    pub about_user: usize,
}

impl Default for OpeningConfig {
    fn default() -> Self {
        Self {
            last_work: 4,
            about_user: 4,
        }
    }
}

/// The memories a session opens with.
#[derive(Default)]
pub(crate) struct Opening {
    pub(crate) last_work: Vec<MemoryNode>,
    pub(crate) about_user: Vec<MemoryNode>,
}

/// Newest memories looked at for an answer.
const LOOKED_AT: usize = 400;

/// Sessions the latest work is taken from.
const SESSIONS: usize = 3;

/// Fewest words of a message that tell what was worked on. "Yes, go on" does
/// not.
const TELLING_WORDS: usize = 4;

/// Whose memories a session opens with, and what is left out.
pub(crate) struct OpeningScope<'a> {
    pub(crate) agent: Option<AgentId>,
    pub(crate) user: Option<UserId>,
    /// The session of the message.
    pub(crate) session: Option<&'a str>,
    pub(crate) excluded: &'a HashSet<MemoryId>,
}

impl MenteDb {
    /// What the session opens with, or nothing when it is not a new one.
    pub(crate) fn opening(&self, scope: &OpeningScope<'_>) -> Opening {
        let cfg = &self.cognitive_config.opening;
        let new = scope.session.is_some_and(|s| {
            // Older turns name their session in a tag only.
            let tagged = || self.index.bitmap.query_tag(&format!("session:{s}"));
            !s.is_empty() && self.memory_ids_in_session(s).is_empty() && tagged().is_empty()
        });
        if !new || (cfg.last_work == 0 && cfg.about_user == 0) {
            return Opening::default();
        }
        let now = now_micros();
        let newest = {
            let view = self.index.owners.view(Scope {
                agent: scope.agent,
                user: scope.user,
            });
            self.index
                .temporal
                .latest_where(LOOKED_AT, |id| view.is_open() || view.sees(id))
        };
        let found: Vec<MemoryNode> = newest
            .into_iter()
            .filter(|id| !scope.excluded.contains(id))
            .filter_map(|id| self.get_memory(id).ok())
            .filter(|n| {
                agent_visible(n.agent_id, scope.agent)
                    && user_visible(n.user_id, scope.user)
                    && node_active_at(n, now, now)
                    && !self.hidden_by_edge(n.id, now, now)
                    && !is_working_material(n)
            })
            .collect();
        let last_work = last_work(&found, cfg.last_work);
        let shown: HashSet<MemoryId> = last_work.iter().map(|n| n.id).collect();
        let mut about_user = found;
        about_user.retain(|n| {
            !n.is_raw_turn() && n.memory_type != MemoryType::Episodic && !shown.contains(&n.id)
        });
        let by_user = |n: &MemoryNode| {
            n.provenance.as_ref().and_then(|p| p.said_by.as_ref()) == Some(&Speaker::User)
        };
        let salience: HashMap<MemoryId, f32> = about_user
            .iter()
            .map(|n| (n.id, self.decayed_salience_at(n, now)))
            .collect();
        about_user.sort_by(|a, b| {
            by_user(b)
                .cmp(&by_user(a))
                .then_with(|| salience[&b.id].total_cmp(&salience[&a.id]))
                .then_with(|| b.effective_time().cmp(&a.effective_time()))
        });
        about_user.truncate(cfg.about_user);
        Opening {
            last_work,
            about_user,
        }
    }
}

/// Memories kept for the engine's own use, or with a place of their own.
fn is_working_material(n: &MemoryNode) -> bool {
    n.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "action" | "ghost-memory" | "scope:always" | "community_summary" | "entity"
        ) || t == INTENTION_TAG
            || t.starts_with("mode-exemplar")
            || t.starts_with("accountability:")
    })
}

/// From the latest sessions, what was asked last and what came of it. With no
/// session on record, simply what is newest.
fn last_work(found: &[MemoryNode], most: usize) -> Vec<MemoryNode> {
    // Not counting who said it: "User: ok go on".
    let telling = |n: &MemoryNode| {
        let words = n.content.split_whitespace();
        words.filter(|w| !w.ends_with(':')).count() >= TELLING_WORDS
    };
    let mut sessions: Vec<(String, Vec<MemoryNode>)> = Vec::new();
    let mut rest = Vec::new();
    for n in found.iter().filter(|n| telling(n)).cloned() {
        let Some(session) = n.session_id().map(str::to_string) else {
            rest.push(n);
            continue;
        };
        if let Some(at) = sessions.iter().position(|(s, _)| *s == session) {
            sessions[at].1.push(n);
        } else if sessions.len() < SESSIONS {
            sessions.push((session, vec![n]));
        }
    }
    if sessions.is_empty() {
        rest.truncate(most);
        return rest;
    }
    // The latest session tells most of it.
    let mut out: Vec<MemoryNode> = Vec::new();
    for (i, (_, mut of)) in sessions.into_iter().enumerate() {
        let room = if i == 0 { most.div_ceil(2) } else { 2 };
        of.sort_by_key(|n| (!n.is_raw_turn(), Reverse(n.effective_time())));
        of.truncate(room.min(most - out.len()));
        out.extend(of);
    }
    out
}
