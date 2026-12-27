//! Memories that come up in the situations they are for.
//!
//! A rule often shares no words, and no meaning a sentence vector can see,
//! with the moment it is needed: "add new columns as nullable first" and
//! "every purchase should carry a gift flag from tonight". Whoever stores the
//! rule can say when it matters ([`MemoryNode::situations`]). Those texts get
//! vectors of their own, and they are used in three ways:
//!
//! - **Unasked recall** (context for a prompt) wakes a memory when the message
//!   is closer to one of its situations than unrelated texts would be. The bar
//!   rises with the number of situations stored, and only the closest few
//!   wake, so a store full of rules does not flood a turn.
//! - A rule with at least three situations is held back from unasked recall
//!   otherwise: being on a related subject is no reason to show it. The
//!   exception is a message about the very thing the rule is about, because
//!   that may be a question it answers ("what sets off the alarm now?").
//! - **An explicit search** treats a woken memory as at least as close as its
//!   situation, and holds nothing back.
//!
//! What works is several messages someone might send at such a moment ("we need
//! a currency field on invoices this sprint"), not one description of it.
//!
//! Both bars come from the installed embedder's calibration. Without one
//! nothing wakes and nothing is held back.

use std::collections::HashSet;

use mentedb_core::MemoryNode;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::MemoryId;

use crate::MenteDb;
use crate::recall::{NoiseLevel, RecallRequest, noise_ceiling};

/// Fewest situations the bar is set for. `SituationConfig::chance` is shared
/// by all of them; with very few, each would take so much of it that the same
/// rule came up again and again.
const LEAST_COMPARED: usize = 50;

/// Fewest situations a rule needs before it waits for them. One or two rarely
/// cover the moments a rule is for, and a rule held back on their account would
/// be harder to find than one with none.
const LEAST_TO_WAIT: usize = 3;

/// How memories with situations are kept and woken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SituationConfig {
    /// Most situations kept per memory; further ones are dropped. 0 turns the
    /// feature off.
    pub max_per_memory: usize,
    /// Probability that a message unrelated to every stored situation still
    /// wakes one. Higher wakes more, rightly and wrongly.
    pub chance: f32,
    /// Most memories one recall wakes.
    pub max_woken: usize,
    /// How close a message must be to a held back rule's own text to bring it
    /// up anyway: 0 is as close as unrelated texts are, 1 as close as two
    /// wordings of one text. A question about a rule is far from repeating it:
    /// at 0.75 one in four found the rule that answers it, at 0.4 nine in ten,
    /// and a message brought up less than one other rule.
    pub restated: f32,
}

impl Default for SituationConfig {
    fn default() -> Self {
        Self {
            max_per_memory: 8,
            chance: 0.01,
            max_woken: 3,
            restated: 0.4,
        }
    }
}

/// Trim, drop empty and repeated situations, and keep at most `max`.
pub(crate) fn tidy(situations: &mut Vec<String>, max: usize) {
    let mut seen = HashSet::new();
    let kept = std::mem::take(situations)
        .into_iter()
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| !s.is_empty() && seen.insert(s.clone()))
        .take(max)
        .collect();
    *situations = kept;
}

impl MenteDb {
    /// What unrelated texts score with the installed embedder, when situations
    /// are on and that is known.
    pub(crate) fn situation_noise(&self) -> Option<NoiseLevel> {
        if self.cognitive_config.situations.max_per_memory == 0 {
            return None;
        }
        self.cognitive_config
            .abstention
            .noise
            .or_else(|| self.calibration.as_ref()?.noise())
    }

    /// The memories in scope whose situation the message matches, with the
    /// similarity of the closest one, closest first. Not yet checked for
    /// validity or filters.
    pub(crate) fn woken_by(&self, req: &RecallRequest<'_>) -> Vec<(MemoryId, f32)> {
        if self.index.situations.is_empty() {
            return Vec::new();
        }
        let Some(noise) = self.situation_noise() else {
            return Vec::new();
        };
        let cfg = &self.cognitive_config.situations;
        // Some of the closest may be out of date or already shown.
        let look = cfg.max_woken.saturating_mul(4).max(32);
        let (mut near, compared) = self.index.situations_near(req.embedding, look, req.scope());
        let bar = noise_ceiling(noise, compared.max(LEAST_COMPARED), cfg.chance);
        near.retain(|(_, s)| *s >= bar);
        near
    }

    /// From when on a message says what a memory says, by true cosine. None
    /// when nothing is to be held back.
    pub(crate) fn restated_floor(&self) -> Option<f32> {
        if self.index.situations.is_empty() {
            return None;
        }
        let noise = self.situation_noise()?;
        let reworded = self
            .calibration
            .as_ref()
            .map_or(self.cognitive_config.memory_dedup_threshold, |c| {
                c.paraphrase_p25
            });
        let share = self.cognitive_config.situations.restated;
        Some(noise.mean + share * (reworded - noise.mean))
    }

    /// Whether a memory still needs vectors for its situations.
    pub(crate) fn lacks_situation_vectors(&self, node: &MemoryNode) -> bool {
        self.cognitive_config.situations.max_per_memory > 0
            && !node.situations.is_empty()
            && node.situation_vectors.is_none()
    }
}

/// Whether a memory tells how to act and says when. Only those wait for their
/// situation; a fact is still found by what it says.
pub(crate) fn waits_for_its_situation(node: &MemoryNode) -> bool {
    node.situations.len() >= LEAST_TO_WAIT
        && node.situation_vectors.is_some()
        && matches!(
            node.memory_type,
            MemoryType::Procedural | MemoryType::AntiPattern
        )
}
