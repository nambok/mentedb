//! What a reader was told that is no longer so.
//!
//! A client that shows memories to a model keeps a list of them, so none is
//! sent twice (`InjectionQuery::exclude_ids`). But a memory can be edited,
//! replaced or withdrawn while its old text is still in front of the model.
//! With the version of each memory shown ([`MemoryNode::version`]) the engine
//! can say which of them that happened to, and what to tell instead.

use mentedb_core::MemoryNode;
use mentedb_core::edge::EdgeType;
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};

use crate::recall::edge_active_at;
use crate::{MenteDb, agent_visible, user_visible};

/// Most replacements followed from one memory to the present one.
const MAX_STEPS: usize = 16;

/// Added to the version of a memory that no longer holds.
const ENDED: &str = "-ended";
/// The version of a memory that is not stored any more.
const REMOVED: &str = "removed";

/// A memory a reader has in view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InView {
    /// The memory.
    pub id: MemoryId,
    /// Its version when it was shown.
    pub version: String,
}

/// What happened to a memory after it was shown.
#[derive(Debug, Clone)]
pub enum ViewChange {
    /// It says something else now.
    Edited(MemoryNode),
    /// Another memory took its place.
    Replaced(MemoryNode),
    /// It no longer holds, and nothing took its place.
    Ended,
    /// It is not stored any more.
    Removed,
}

impl ViewChange {
    /// Stable name for APIs.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Edited(_) => "edited",
            Self::Replaced(_) => "replaced",
            Self::Ended => "ended",
            Self::Removed => "removed",
        }
    }

    /// The memory that holds now, if there is one.
    pub fn now(&self) -> Option<&MemoryNode> {
        match self {
            Self::Edited(node) | Self::Replaced(node) => Some(node),
            Self::Ended | Self::Removed => None,
        }
    }
}

/// A memory in view that changed.
#[derive(Debug, Clone)]
pub struct Correction {
    /// The memory that was shown.
    pub id: MemoryId,
    /// What to keep as its version, so the same change is not told twice.
    pub version: String,
    /// What happened.
    pub change: ViewChange,
}

fn now_micros() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

impl MenteDb {
    /// The version of `node` to keep beside its id when it is shown.
    pub fn version_in_view(&self, node: &MemoryNode) -> String {
        self.version_at(node, now_micros())
    }

    fn version_at(&self, node: &MemoryNode, now: Timestamp) -> String {
        let mut version = node.version(now);
        if !node.is_valid_at(now) || self.hidden_by_edge(node.id, now, now) {
            version.push_str(ENDED);
        }
        version
    }

    /// Which of the memories in view say something else now than when they
    /// were shown. Memories this caller may not see are passed over, as are
    /// changes this caller was already told of (see [`Correction::version`]).
    pub fn corrections(
        &self,
        in_view: &[InView],
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> Vec<Correction> {
        let now = now_micros();
        let sees =
            |n: &MemoryNode| agent_visible(n.agent_id, agent) && user_visible(n.user_id, user);
        in_view
            .iter()
            .filter_map(|shown| {
                let Ok(node) = self.get_memory(shown.id) else {
                    return (shown.version != REMOVED).then(|| Correction {
                        id: shown.id,
                        version: REMOVED.to_string(),
                        change: ViewChange::Removed,
                    });
                };
                if !sees(&node) {
                    return None;
                }
                let version = self.version_at(&node, now);
                if version == shown.version {
                    return None;
                }
                let change = if version.ends_with(ENDED) {
                    match self.present_version_of(node.id, now).filter(|n| sees(n)) {
                        Some(newer) => ViewChange::Replaced(newer),
                        None => ViewChange::Ended,
                    }
                } else {
                    ViewChange::Edited(node)
                };
                Some(Correction {
                    id: shown.id,
                    version,
                    change,
                })
            })
            .collect()
    }

    /// The memory that stands in the place of `id` today, following each
    /// replacement to the next.
    fn present_version_of(&self, id: MemoryId, now: Timestamp) -> Option<MemoryNode> {
        let mut at = id;
        for _ in 0..MAX_STEPS {
            let next = self
                .graph
                .graph()
                .incoming(at)
                .into_iter()
                .filter(|(_, e)| e.edge_type == EdgeType::Supersedes && edge_active_at(e, now, now))
                .max_by_key(|(id, e)| (e.created_at, *id))
                .map(|(id, _)| id)?;
            let node = self.get_memory(next).ok()?;
            if node.is_valid_at(now) && !self.hidden_by_edge(next, now, now) {
                return Some(node);
            }
            at = next;
        }
        None
    }
}
