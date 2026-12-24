//! Things to do later, and when they come up.
//!
//! An intention is a memory that says what to do and when (see
//! [`Intention`]). It comes up as context for a prompt in two cases: its time
//! has come, or the message says that its moment has. The moment is told by
//! the memory's `situations`, messages someone might send then, as for rules
//! (see [`crate::situations`]).
//!
//! A moment is often mentioned beside something else ("the release is out. Can
//! you fix the footer?"), and one vector for the whole message hides it. So
//! each part of the message is compared on its own as well.
//!
//! An intention never comes up only because a message resembles it: talking
//! about keys is not the time to rotate them. A search someone asks for finds
//! it like any memory, open or not.
//!
//! Being shown changes nothing but its state: it comes up again until it is
//! marked done, cancelled or moved with [`MenteDb::change_intention`], or its
//! end passes. A caller that keeps track of what is in view (`exclude_ids`)
//! gets it once per view.

use std::collections::HashSet;

use mentedb_core::MemoryNode;
use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::intention::{
    INTENTION_TAG, Intention, IntentionChange, IntentionState, OPEN_INTENTION_TAG,
};
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};

use crate::hosting::MemoryPatch;
use crate::recall::noise_ceiling;
use crate::{MenteDb, agent_visible, user_visible};

/// Shortest part of a message worth comparing, in letters and digits.
const LEAST_PART: usize = 8;

/// When intentions come up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntentionConfig {
    /// Most intentions one recall brings up. 0 turns them off.
    pub max_shown: usize,
    /// Probability that a message unrelated to every open intention still
    /// wakes one. Whoever reads a reminder sees what it is for and can pass
    /// over it, so this may be higher than for rules.
    pub chance: f32,
    /// Most parts of a message compared on their own. Each is embedded, and
    /// only when an open intention waits for a moment.
    pub max_parts: usize,
}

impl Default for IntentionConfig {
    fn default() -> Self {
        Self {
            max_shown: 3,
            chance: 0.01,
            max_parts: 6,
        }
    }
}

/// Who asks for intentions, and what they already have.
pub(crate) struct IntentionScope<'a> {
    pub(crate) agent: Option<AgentId>,
    pub(crate) user: Option<UserId>,
    pub(crate) project: Option<&'a str>,
    pub(crate) excluded: &'a HashSet<MemoryId>,
}

/// The parts of a message: its sentences and lines, without those too short to
/// say anything. Empty when it has only one, which is the message itself.
fn parts_of(message: &str, max: usize) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut chars = message.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let next_is_space = chars.peek().is_none_or(|(_, n)| n.is_whitespace());
        // A full stop inside "v2.1" or "example.com" ends nothing.
        let ends = matches!(c, '\n' | '。' | '！' | '？' | '؟' | '।')
            || (matches!(c, '.' | '!' | '?' | ';' | ',') && next_is_space);
        if ends {
            parts.push(&message[start..i + c.len_utf8()]);
            start = i + c.len_utf8();
        }
    }
    parts.push(&message[start..]);
    let mut parts: Vec<&str> = parts
        .into_iter()
        .map(str::trim)
        .filter(|p| p.chars().filter(|c| c.is_alphanumeric()).count() >= LEAST_PART)
        .collect();
    if parts.len() < 2 {
        return Vec::new();
    }
    // The moment is told at the start or the end, not amid what was pasted.
    if parts.len() > max {
        parts.drain(max - max / 2..parts.len() - max / 2);
    }
    parts
}

pub(crate) fn similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    let norms = (dot(a, a) * dot(b, b)).sqrt();
    if norms > 0.0 { dot(a, b) / norms } else { 0.0 }
}

fn now_micros() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// Keep the tags the engine finds intentions by in step with the memory.
pub(crate) fn settle_tags(node: &mut MemoryNode) {
    node.tags
        .retain(|t| t != INTENTION_TAG && t != OPEN_INTENTION_TAG);
    let Some(intention) = &node.intention else {
        return;
    };
    node.tags.push(INTENTION_TAG.to_string());
    if intention.state.is_open() {
        node.tags.push(OPEN_INTENTION_TAG.to_string());
        // A moment told in words is better than none.
        if node.situations.is_empty()
            && let Some(when) = &intention.when
        {
            node.situations.push(when.clone());
        }
    }
}

impl MenteDb {
    /// The things to do later that `agent` and `user` can see: open ones by
    /// their time, then the newest first. With `closed`, the done, cancelled
    /// and expired ones follow, the last changed first.
    pub fn intentions(
        &self,
        agent: Option<AgentId>,
        user: Option<UserId>,
        closed: bool,
    ) -> Vec<MemoryNode> {
        let now = now_micros();
        let tag = if closed {
            INTENTION_TAG
        } else {
            OPEN_INTENTION_TAG
        };
        let mut found = self.intentions_tagged(tag, agent, user, now);
        found.retain(|(_, i)| closed || i.is_open_at(now));
        found.sort_by_key(|(n, i)| {
            let open = i.is_open_at(now);
            let changed = i.changed_at.or(i.ends()).unwrap_or(n.created_at);
            (
                !open,
                if open { i.due.unwrap_or(u64::MAX) } else { 0 },
                std::cmp::Reverse(if open { n.created_at } else { changed }),
                n.id,
            )
        });
        found.into_iter().map(|(n, _)| n).collect()
    }

    fn intentions_tagged(
        &self,
        tag: &str,
        agent: Option<AgentId>,
        user: Option<UserId>,
        now: Timestamp,
    ) -> Vec<(MemoryNode, Intention)> {
        self.index
            .bitmap
            .query_tag(tag)
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .filter(|n| {
                agent_visible(n.agent_id, agent)
                    && user_visible(n.user_id, user)
                    && n.is_valid_at(now)
                    && !self.hidden_by_edge(n.id, now, now)
            })
            .filter_map(|n| n.intention.clone().map(|i| (n, i)))
            .collect()
    }

    /// Say what became of an intention. Marking one twice the same way changes
    /// nothing more. Fails for a memory that is not something to do later.
    pub fn change_intention(
        &self,
        id: MemoryId,
        change: &IntentionChange,
    ) -> MenteResult<MemoryNode> {
        let node = self.get_memory(id)?;
        let Some(intention) = &node.intention else {
            return Err(MenteError::Storage(format!(
                "memory {id} is not something to do later"
            )));
        };
        let same = match change {
            IntentionChange::Done => intention.state == IntentionState::Done,
            IntentionChange::Cancelled => intention.state == IntentionState::Cancelled,
            _ => false,
        };
        if same {
            return Ok(node);
        }
        let mut patch = MemoryPatch {
            intention: Some(intention.after(change, now_micros())),
            ..MemoryPatch::default()
        };
        if let IntentionChange::Moved {
            when, situations, ..
        } = change
        {
            let mut new = situations.clone();
            if new.is_empty() {
                new.extend(when.clone());
            }
            patch.situations = Some(new);
        }
        self.update_memory_fields(id, &patch)
    }

    /// Note that an open intention was shown. Its state says so; it stays open.
    pub(crate) fn note_intention_shown(node: &mut MemoryNode, now: Timestamp) {
        if let Some(i) = node.intention.as_mut().filter(|i| i.is_open_at(now)) {
            i.state = IntentionState::Shown;
            i.shown_count = i.shown_count.saturating_add(1);
            i.last_shown = Some(now);
        }
    }

    /// The open intentions whose time has come or whose moment `message` tells
    /// of, due ones first. One that comes up by its moment has how close the
    /// message is to it. `embedding` is that of the message, embedded here
    /// when it is not given.
    pub(crate) fn intentions_for(
        &self,
        message: Option<&str>,
        embedding: Option<&[f32]>,
        scope: &IntentionScope<'_>,
    ) -> Vec<(MemoryNode, Option<f32>)> {
        let cfg = &self.cognitive_config.intentions;
        if cfg.max_shown == 0 {
            return Vec::new();
        }
        let now = now_micros();
        let mut open = self.intentions_tagged(OPEN_INTENTION_TAG, scope.agent, scope.user, now);
        open.retain(|(n, i)| i.is_open_at(now) && !scope.excluded.contains(&n.id));
        let (mut due, mut waiting): (Vec<_>, Vec<_>) =
            open.into_iter().partition(|(_, i)| i.is_due_at(now));
        // A time comes whatever one is working on; a moment such as "the
        // release is out" is that of its own project.
        waiting.retain(|(n, _)| in_project(n, scope.project));
        due.sort_by_key(|(n, i)| (i.due, n.id));
        let mut out: Vec<(MemoryNode, Option<f32>)> =
            due.into_iter().map(|(n, _)| (n, None)).collect();
        if out.len() < cfg.max_shown {
            let nodes = waiting.into_iter().map(|(n, _)| n).collect();
            let told = self.told_of(nodes, message, embedding);
            out.extend(told.into_iter().map(|(n, s)| (n, Some(s))));
        }
        out.truncate(cfg.max_shown);
        out
    }

    /// Those of `waiting` whose moment the message tells of, closest first.
    fn told_of(
        &self,
        waiting: Vec<MemoryNode>,
        message: Option<&str>,
        embedding: Option<&[f32]>,
    ) -> Vec<(MemoryNode, f32)> {
        let Some(noise) = self.situation_noise() else {
            return Vec::new();
        };
        let moments: Vec<(MemoryNode, Vec<Vec<f32>>)> = waiting
            .into_iter()
            .filter_map(|n| {
                let vectors = n.situation_vectors.as_ref()?.vectors();
                Some((n, vectors))
            })
            .collect();
        let compared: usize = moments.iter().map(|(_, v)| v.len()).sum();
        if compared == 0 {
            return Vec::new();
        }
        let cfg = &self.cognitive_config.intentions;
        let mut parts = message.map_or(Vec::new(), |m| parts_of(m, cfg.max_parts));
        if embedding.is_none() {
            parts.extend(message);
        }
        let mut said: Vec<Vec<f32>> = match self.embed_batch(&parts) {
            Ok(vectors) if !parts.is_empty() => vectors.unwrap_or_default(),
            Ok(_) => Vec::new(),
            Err(e) => {
                tracing::warn!(error = %e, "parts of a message were not compared with reminders");
                Vec::new()
            }
        };
        said.extend(embedding.map(<[f32]>::to_vec));
        if said.is_empty() {
            return Vec::new();
        }
        let bar = noise_ceiling(noise, compared * said.len(), cfg.chance);
        let mut told: Vec<(MemoryNode, f32)> = moments
            .into_iter()
            .filter_map(|(n, vectors)| {
                let best = vectors
                    .iter()
                    .flat_map(|v| said.iter().map(move |s| similarity(v, s)))
                    .fold(f32::MIN, f32::max);
                (best >= bar).then_some((n, best))
            })
            .collect();
        told.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.id.cmp(&b.0.id)));
        told
    }
}

/// Whether a memory belongs to `project` or to none.
fn in_project(node: &MemoryNode, project: Option<&str>) -> bool {
    let Some(project) = project.filter(|p| !p.is_empty()) else {
        return true;
    };
    let mut own = node
        .tags
        .iter()
        .filter_map(|t| t.strip_prefix("scope:project:"))
        .peekable();
    own.peek().is_none() || own.any(|p| p == project)
}

#[cfg(test)]
mod tests {
    use super::parts_of;

    #[test]
    fn a_message_falls_into_its_sentences_and_lines() {
        assert_eq!(
            parts_of(
                "v2.1 is out on example.com! Can you fix the footer?\nThanks",
                6
            ),
            ["v2.1 is out on example.com!", "Can you fix the footer?"]
        );
        assert!(parts_of("Can you fix the footer on the site?", 6).is_empty());
        assert!(
            parts_of("Hi! Can you fix the footer?", 6).is_empty(),
            "one part says something"
        );
        assert_eq!(
            parts_of(
                "リリースが無事に終わりました。フッターを直してください。",
                6
            )
            .len(),
            2
        );
        assert_eq!(parts_of(&"one more sentence here. ".repeat(30), 6).len(), 6);
    }
}
