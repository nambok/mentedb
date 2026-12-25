//! Facts and the messages they come from share the places of one result.
//!
//! What was said is stored word for word beside the facts drawn from it, and
//! past messages resemble a new one more than a fact does: a question asked
//! before is nearly the same text. Ranked together, messages would fill a
//! short result and leave the facts out. So in context recall:
//!
//! - a fact and the message it was drawn from change places when the message
//!   ranks higher, so the fact comes back wherever the message would have;
//! - part of the places are for facts, as long as there are any.
//!
//! Only what the memories are and where they come from counts, never their
//! wording. A message keeps a rank of its own, and one no fact was drawn from
//! keeps its place, read or not: what the facts leave out is only there.

use std::collections::HashMap;

use mentedb_core::MemoryNode;
use mentedb_core::types::MemoryId;

use crate::injection::cosine_similarity;
use crate::recall::paired_turn_id;

/// How many of `limit` places are for facts: half when a weak match cut the
/// result short, a quarter otherwise.
pub(crate) fn for_facts(limit: usize, cut_short: bool) -> usize {
    limit.div_ceil(if cut_short { 2 } else { 4 })
}

/// A fact and the message it was drawn from, by their place in a list.
pub(crate) struct Restated {
    pub(crate) fact: usize,
    pub(crate) message: usize,
    /// The other half of that turn, when it is in the list too.
    pub(crate) other_half: Option<usize>,
}

/// Which message in `nodes` each fact restates. A fact drawn from many
/// messages at once restates the one it is closest to, so the others stay.
/// `load` reads a message that is not among `nodes`.
pub(crate) fn restated(
    nodes: &[&MemoryNode],
    load: impl Fn(MemoryId) -> Option<MemoryNode>,
) -> Vec<Restated> {
    let messages: HashMap<MemoryId, usize> = nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.is_raw_turn())
        .map(|(i, n)| (n.id, i))
        .collect();
    if messages.is_empty() {
        return Vec::new();
    }
    let mut others: HashMap<MemoryId, Option<MemoryNode>> = HashMap::new();
    let mut out = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let Some(origin) = node.provenance.as_ref().filter(|_| !node.is_raw_turn()) else {
            continue;
        };
        let ids: Vec<MemoryId> = origin
            .derived_from
            .iter()
            .flat_map(|id| [*id, paired_turn_id(*id)])
            .collect();
        if !ids.iter().any(|id| messages.contains_key(id)) {
            continue;
        }
        let mut closest: Option<(f32, MemoryId)> = None;
        for id in ids {
            let source = match messages.get(&id) {
                Some(m) => Some(nodes[*m]),
                None => others.entry(id).or_insert_with(|| load(id)).as_ref(),
            };
            if let Some(source) = source {
                let sim = cosine_similarity(&node.embedding, &source.embedding);
                if closest.is_none_or(|(best, _)| sim > best) {
                    closest = Some((sim, id));
                }
            }
        }
        let Some((_, id)) = closest else {
            continue;
        };
        // The half it restates, or the half of that turn which was found.
        let mut halves = [id, paired_turn_id(id)]
            .into_iter()
            .filter_map(|id| messages.get(&id).copied());
        if let Some(message) = halves.next() {
            out.push(Restated {
                fact: i,
                message,
                other_half: halves.next(),
            });
        }
    }
    out
}

/// Cut `ranked` to `limit` with the places of facts kept. In a result cut short
/// by a weak match facts missing from it come on top, up to `most` in all.
/// Otherwise they replace the messages that rank lowest.
pub(crate) fn cut<T>(
    ranked: &mut Vec<T>,
    limit: usize,
    most: usize,
    is_message: impl Fn(&T) -> bool,
) {
    if ranked.len() <= limit {
        return;
    }
    let rest = ranked.split_off(limit);
    let held = ranked.iter().filter(|c| !is_message(c)).count();
    let missing = for_facts(limit, limit < most).saturating_sub(held);
    for fact in rest.into_iter().filter(|c| !is_message(c)).take(missing) {
        if ranked.len() >= most {
            let Some(last) = ranked.iter().rposition(&is_message) else {
                return;
            };
            ranked.remove(last);
        }
        ranked.push(fact);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(ranked: &str, limit: usize, most: usize) -> String {
        let mut all: Vec<char> = ranked.chars().collect();
        cut(&mut all, limit, most, |c| c.is_lowercase());
        all.into_iter().collect()
    }

    /// Capital letters are facts.
    #[test]
    fn facts_keep_their_places() {
        assert_eq!(kept("abcdeABC", 3, 10), "abcAB");
        assert_eq!(kept("aBCdeA", 3, 10), "aBC");
        assert_eq!(kept("abcdefghABC", 8, 8), "abcdefAB");
        assert_eq!(kept("abcdefgh", 3, 10), "abc");
        assert_eq!(kept("abAB", 10, 10), "abAB");
        assert_eq!(kept("abAB", 1, 1), "A");
    }
}
