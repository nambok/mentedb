//! Questions about the memories themselves.
//!
//! "What was the last thing I worked on?" and "what do you know about me?" have
//! an answer in every store, and no memory resembles them: one asks for what is
//! newest, the other for what matters most. Recall by meaning finds nothing or
//! the wrong thing. So a short message is compared with examples of both
//! questions and with examples of messages that only sound like them, and when
//! it clearly asks one, the memories that answer it come beside the matches.
//!
//! The bars are relative to what the installed embedder gives two wordings of
//! one text. Without a calibrated embedder nothing is recognised.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use mentedb_core::intention::INTENTION_TAG;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryNode, Speaker};
use mentedb_embedding::provider::EmbeddingProvider;
use mentedb_index::owners::Scope;

use crate::intentions::similarity;
use crate::recall::{node_active_at, now_micros};
use crate::{MenteDb, agent_visible, embed_exactly, user_visible};

const LAST_WORK: &[&str] = &[
    "What was the last thing I worked on?",
    "Where did we leave off?",
    "What did we do yesterday?",
    "Catch me up on what I was doing.",
    "What have I been working on lately?",
    "Continue where we stopped last time.",
    "What did we do in the last session?",
    "Where was I?",
    "Recap yesterday's work.",
    "Resume my last session.",
    "What did I get done this week?",
    "What did I do in my last conversation?",
    "Which project was I on?",
    "Show me my recent work.",
    "What was I busy with before?",
    "What have we been up to?",
    "What were we working on?",
];

const ABOUT_ME: &[&str] = &[
    "What do you know about me?",
    "Summarize everything you remember about me.",
    "Tell me about myself.",
    "What have you learned about me so far?",
    "Based on what you know about me, what would you suggest?",
    "Who am I?",
    "What are my preferences?",
    "Describe me.",
];

/// Messages that sound like one of the two and ask for something else.
const NEITHER: &[&str] = &[
    "What do you know about Postgres?",
    "Summarize this document.",
    "What was the last commit on main?",
    "Who is the president of France?",
    "Who are you?",
    "Continue.",
    "Fix the bug we talked about.",
    "What did the customer say about the invoice?",
    "Tell me about the auth module.",
    "What did the last deploy change?",
    "Work on the login page next.",
    "What time is the meeting yesterday's email mentioned?",
    "Look at yesterday's logs.",
    "How do I leave a session open?",
    "Yes, do that.",
    "What is the last item in the list?",
    "What are you working on?",
    "What are you doing now and how long will it take?",
    "Did you finish the last thing I asked for?",
    "Did it work?",
    "What else is left to do?",
    "What should I work on next?",
    "Where is it?",
    "What did I say about the budget?",
    "What is my email address?",
    "Is it done yet?",
    "Book a table for tonight.",
    "Where do I live?",
];

/// When questions about the memories themselves are answered, and with how much.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AskedConfig {
    /// Most memories one such question brings up. 0 turns this off.
    pub max_shown: usize,
    /// How close a message must be to an example: 0 is as close as unrelated
    /// texts are, 1 as close as two wordings of one text.
    pub likeness: f32,
    /// How much closer it must be than to the examples that ask for something
    /// else, on the same scale.
    pub lead: f32,
}

impl Default for AskedConfig {
    fn default() -> Self {
        Self {
            max_shown: 8,
            likeness: 0.6,
            lead: 0.04,
        }
    }
}

/// Which of the two a message asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    /// What was done last.
    LastWork,
    /// What is known about the one who asks.
    AboutMe,
}

/// Longest message compared, in words. These questions are short; a long
/// message is about something.
const MOST_WORDS: usize = 24;

/// Newest memories looked at for an answer.
const LOOKED_AT: usize = 400;

/// Sessions the answer to "what did I do last" covers.
const SESSIONS: usize = 3;

/// Fewest words of a message that tell what was worked on. "Yes, go on" does
/// not.
const TELLING_WORDS: usize = 4;

struct Examples {
    last_work: Vec<Vec<f32>>,
    about_me: Vec<Vec<f32>>,
    neither: Vec<Vec<f32>>,
}

/// The examples' vectors by model and dimension, shared by every database of
/// the process.
static EXAMPLES: LazyLock<parking_lot::Mutex<HashMap<(String, usize), Arc<Examples>>>> =
    LazyLock::new(Default::default);

fn examples(embedder: &dyn EmbeddingProvider) -> Option<Arc<Examples>> {
    let key = (embedder.model_name().to_string(), embedder.dimensions());
    if let Some(known) = EXAMPLES.lock().get(&key) {
        return Some(Arc::clone(known));
    }
    let made = Arc::new(Examples {
        last_work: embed_exactly(embedder, LAST_WORK).ok()?,
        about_me: embed_exactly(embedder, ABOUT_ME).ok()?,
        neither: embed_exactly(embedder, NEITHER).ok()?,
    });
    EXAMPLES.lock().insert(key, Arc::clone(&made));
    Some(made)
}

fn closest(to: &[f32], among: &[Vec<f32>]) -> f32 {
    among.iter().map(|e| similarity(to, e)).fold(0.0, f32::max)
}

/// Whose memories may answer, and what is left out.
pub(crate) struct AskedScope<'a> {
    pub(crate) agent: Option<AgentId>,
    pub(crate) user: Option<UserId>,
    /// The session that asks. What was said in it is in view already.
    pub(crate) session: Option<&'a str>,
    pub(crate) excluded: &'a HashSet<MemoryId>,
}

impl MenteDb {
    /// Which question about the memories themselves a message asks, if any.
    /// `embedding` is that of the message.
    pub fn asked(&self, message: &str, embedding: &[f32]) -> Option<Asked> {
        let cfg = &self.cognitive_config.asked;
        let words = message.split_whitespace().count();
        if cfg.max_shown == 0 || !(2..=MOST_WORDS).contains(&words) {
            return None;
        }
        let calibration = self.calibration.as_ref()?;
        let noise = calibration.noise()?.mean;
        let scale = calibration.paraphrase_p25 - noise;
        let examples = examples(self.embedder.as_deref()?)?;
        let last_work = closest(embedding, &examples.last_work);
        let about_me = closest(embedding, &examples.about_me);
        let neither = closest(embedding, &examples.neither);
        let best = last_work.max(about_me);
        if best < noise + cfg.likeness * scale || best < neither + cfg.lead * scale {
            return None;
        }
        Some(if last_work >= about_me {
            Asked::LastWork
        } else {
            Asked::AboutMe
        })
    }

    /// The memories that answer a question about the memories themselves, the
    /// ones to read first in front.
    pub(crate) fn answers_to(&self, asked: Asked, scope: &AskedScope<'_>) -> Vec<MemoryNode> {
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
        let mut found: Vec<MemoryNode> = newest
            .into_iter()
            .filter_map(|id| self.get_memory(id).ok())
            .filter(|n| {
                agent_visible(n.agent_id, scope.agent)
                    && user_visible(n.user_id, scope.user)
                    && node_active_at(n, now, now)
                    && !self.hidden_by_edge(n.id, now, now)
                    && !is_working_material(n)
                    && (scope.session.is_none() || n.session_id() != scope.session)
            })
            .collect();
        let most = self.cognitive_config.asked.max_shown;
        match asked {
            Asked::LastWork => last_work(found, most),
            Asked::AboutMe => {
                found.retain(|n| !n.is_raw_turn() && n.memory_type != MemoryType::Episodic);
                let by_user = |n: &MemoryNode| {
                    n.provenance.as_ref().and_then(|p| p.said_by.as_ref()) == Some(&Speaker::User)
                };
                let salience: HashMap<MemoryId, f32> = found
                    .iter()
                    .map(|n| (n.id, self.decayed_salience_at(n, now)))
                    .collect();
                found.sort_by(|a, b| {
                    by_user(b)
                        .cmp(&by_user(a))
                        .then_with(|| salience[&b.id].total_cmp(&salience[&a.id]))
                        .then_with(|| b.effective_time().cmp(&a.effective_time()))
                });
                found.truncate(most);
                found
            }
        }
        .into_iter()
        .filter(|n| !scope.excluded.contains(&n.id))
        .collect()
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
fn last_work(found: Vec<MemoryNode>, most: usize) -> Vec<MemoryNode> {
    // Not counting who said it: "User: ok go on".
    let telling = |n: &MemoryNode| {
        let words = n.content.split_whitespace();
        words.filter(|w| !w.ends_with(':')).count() >= TELLING_WORDS
    };
    let mut sessions: Vec<(String, Vec<MemoryNode>)> = Vec::new();
    let mut rest = Vec::new();
    for n in found.into_iter().filter(telling) {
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
