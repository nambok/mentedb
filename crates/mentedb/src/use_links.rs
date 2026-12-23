//! Links that learn from use.
//!
//! When a reply draws on two memories, the two belong together a little more.
//! After that has happened more than once, a recall that finds one of them
//! brings the other, even when it says nothing the question resembles.
//!
//! What counts as use is narrow on purpose. Being shown, being found by the
//! same search, or being about the same subject as the reply is not use. A
//! memory was used when the caller says so, or when the reply holds most of
//! its telling words.
//!
//! Three things keep a link from spreading: it needs repeated use, its
//! strength is a share (a memory used with everything is close to nothing,
//! see [`UseLinks::share`]), and one recall follows few links, only from its
//! best matches, and ranks what they bring below the match that brought it.

use std::collections::{HashMap, HashSet};

use mentedb_core::error::MenteResult;
use mentedb_core::memory::MemoryNode;
use mentedb_core::types::{MemoryId, Timestamp};
use mentedb_core::use_links::{MAX_PARTNERS, UseLinks};
use mentedb_index::owners::Scope;

use crate::MenteDb;

/// Fewest telling words a reply must share with a memory to count as using it.
const MIN_WORDS_USED: usize = 3;

/// How links learned from use take part in recall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UseLinkConfig {
    /// Whether recall follows them and replies teach them.
    pub enabled: bool,
    /// Replies that must have drawn on both memories.
    pub min_together: u32,
    /// Smallest share of their uses that were together.
    pub min_share: f32,
    /// Probability that a question unrelated to every memory still has a match
    /// taken for relevant enough to bring its partners.
    pub chance: f32,
    /// How many of the best matches bring their partners.
    pub from_top: usize,
    /// Most memories one recall takes in this way.
    pub max_added: usize,
    /// Score of a partner as a part of the score of its match, for a share
    /// of 1.
    pub weight: f32,
    /// Part of a memory's word weight a reply must hold to have used it.
    pub words_used: f32,
}

impl Default for UseLinkConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_together: 2,
            min_share: 0.5,
            chance: 0.25,
            from_top: 3,
            max_added: 2,
            weight: 0.8,
            words_used: 0.6,
        }
    }
}

/// What became of the memories shown for one turn.
#[derive(Debug, Clone, Copy, Default)]
pub struct InjectionOutcome<'a> {
    /// The memories the model was given.
    pub shown: &'a [MemoryId],
    /// Those the caller knows the reply drew on, when it does. They need not
    /// be repeated in `shown`.
    pub used: &'a [MemoryId],
    /// The reply. A shown memory whose telling words it holds was used.
    pub reply: Option<&'a str>,
    /// Embedding of the reply. A shown memory that resembles it counts as used
    /// for its own statistics, but teaches no link: two memories on the
    /// subject of a reply both resemble it, used or not.
    pub reply_embedding: Option<&'a [f32]>,
}

impl MenteDb {
    /// The shown memories a reply certainly drew on: named by the caller, or
    /// present in the reply by their words.
    pub(crate) fn drawn_on(&self, outcome: &InjectionOutcome<'_>) -> HashSet<MemoryId> {
        let mut used: HashSet<MemoryId> = outcome.used.iter().copied().collect();
        let Some(reply) = outcome.reply.filter(|r| !r.is_empty()) else {
            return used;
        };
        let least = self.cognitive_config.use_links.words_used;
        for id in outcome.shown {
            let Ok(node) = self.get_memory(*id) else {
                continue;
            };
            let view = self.index.owners.view(Scope {
                agent: Some(node.agent_id),
                user: Some(node.user_id),
            });
            let (share, words) = self.index.bm25.weigh(&node.content, &view).held_by(reply);
            if share >= least && words >= MIN_WORDS_USED {
                used.insert(*id);
            }
        }
        used
    }

    /// Add one reply that drew on `node` and on the other `used` memories to
    /// what `node` remembers.
    pub(crate) fn note_use(&self, node: &mut MemoryNode, used: &HashSet<MemoryId>, at: Timestamp) {
        if !self.cognitive_config.use_links.enabled {
            return;
        }
        // A reply that draws on a crowd says little about any two of them.
        let others: Vec<MemoryId> = if used.len() <= MAX_PARTNERS {
            let mut others: Vec<_> = used.iter().copied().filter(|id| *id != node.id).collect();
            others.sort();
            others
        } else {
            Vec::new()
        };
        let links = node.use_links.get_or_insert_with(UseLinks::default);
        links.partners.retain(|p| self.page_of(p.id).is_some());
        links.note(&others, at);
    }

    /// The memories the best matches are used with, each with the largest
    /// share of a match's score it can claim, strongest first. `matches` are
    /// memories with their scores.
    pub(crate) fn partners_of<'n>(
        &self,
        matches: impl Iterator<Item = (&'n MemoryNode, f32)>,
    ) -> Vec<(MemoryId, f32)> {
        let cfg = &self.cognitive_config.use_links;
        let mut best: HashMap<MemoryId, f32> = HashMap::new();
        for (node, score) in matches.take(cfg.from_top) {
            let Some(links) = &node.use_links else {
                continue;
            };
            for p in &links.partners {
                if p.together < cfg.min_together {
                    continue;
                }
                let Ok(other) = self.get_memory(p.id) else {
                    continue;
                };
                let uses = other.use_links.as_ref().map_or(0, |l| l.uses);
                let share = links.share(p.together, uses);
                if share >= cfg.min_share {
                    let claim = score * share * cfg.weight.clamp(0.0, 1.0);
                    let b = best.entry(p.id).or_insert(claim);
                    *b = b.max(claim);
                }
            }
        }
        let mut out: Vec<(MemoryId, f32)> = best.into_iter().collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Take an erased memory out of what its partners remember.
    pub(crate) fn unlink_from_partners(
        &self,
        node: &MemoryNode,
        erasing: &HashSet<MemoryId>,
    ) -> MenteResult<()> {
        for p in node.use_links.iter().flat_map(|l| &l.partners) {
            let Some(page) = self.page_of(p.id).filter(|_| !erasing.contains(&p.id)) else {
                continue;
            };
            let mut other = self.storage.load_memory(page)?;
            if let Some(links) = &mut other.use_links {
                links.partners.retain(|q| q.id != node.id);
                self.update_node(page, &other)?;
            }
        }
        Ok(())
    }
}
