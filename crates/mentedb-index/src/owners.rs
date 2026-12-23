//! Who owns each memory, with running totals per owner.
//!
//! A search made for one agent or user must not be shaped by what others
//! stored: how rare a word is, how long an average text is, how many memories
//! were searched. This index answers those questions for exactly the memories
//! a [`Scope`] may see, without walking them. It is derived from the owner
//! keys of the bitmap index and never saved.

use std::collections::{HashMap, HashSet};

use mentedb_core::types::{AgentId, MemoryId, UserId};
use parking_lot::{RwLock, RwLockReadGuard};

/// Who a search is for. An axis left open sees every owner; one that is set
/// sees that owner's memories and those owned by nobody.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Scope {
    /// Only this agent's memories and those of no agent.
    pub agent: Option<AgentId>,
    /// Only this user's memories and those of no user.
    pub user: Option<UserId>,
}

impl Scope {
    fn sees(&self, agent: AgentId, user: UserId) -> bool {
        self.agent.is_none_or(|a| a == agent || agent.0.is_nil())
            && self.user.is_none_or(|u| u == user || user.0.is_nil())
    }

    fn is_open(&self) -> bool {
        self.agent.is_none() && self.user.is_none()
    }
}

/// Totals over the memories a scope sees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Totals {
    /// Memories.
    pub memories: usize,
    /// Memories in the keyword index.
    pub texts: usize,
    /// Words in the keyword index.
    pub words: u64,
    /// Passage vectors.
    pub passages: usize,
}

impl Totals {
    fn add(&mut self, o: &Totals) {
        self.memories += o.memories;
        self.texts += o.texts;
        self.words += o.words;
        self.passages += o.passages;
    }

    fn sub(&mut self, o: &Totals) {
        self.memories -= o.memories;
        self.texts -= o.texts;
        self.words -= o.words;
        self.passages -= o.passages;
    }
}

struct Part {
    agent: AgentId,
    user: UserId,
    ids: HashSet<MemoryId>,
    totals: Totals,
}

#[derive(Default)]
struct Inner {
    of: HashMap<MemoryId, (u32, Totals)>,
    parts: Vec<Part>,
    by_owner: HashMap<(AgentId, UserId), u32>,
}

/// Memories grouped by owner.
#[derive(Default)]
pub struct OwnerIndex {
    inner: RwLock<Inner>,
}

impl OwnerIndex {
    /// Record `id` as owned by `agent` and `user`. `words` is its length in
    /// the keyword index, None when it is not in it.
    pub fn set(
        &self,
        id: MemoryId,
        agent: AgentId,
        user: UserId,
        words: Option<u32>,
        passages: usize,
    ) {
        let own = Totals {
            memories: 1,
            texts: usize::from(words.is_some()),
            words: words.unwrap_or(0).into(),
            passages,
        };
        let mut inner = self.inner.write();
        inner.drop_id(id);
        let next = inner.parts.len() as u32;
        let part = *inner.by_owner.entry((agent, user)).or_insert(next);
        if part == next {
            inner.parts.push(Part {
                agent,
                user,
                ids: HashSet::new(),
                totals: Totals::default(),
            });
        }
        let p = &mut inner.parts[part as usize];
        p.ids.insert(id);
        p.totals.add(&own);
        inner.of.insert(id, (part, own));
    }

    /// Change how many passage vectors `id` has.
    pub fn set_passages(&self, id: MemoryId, passages: usize) {
        let mut inner = self.inner.write();
        let Some((part, own)) = inner.of.get_mut(&id) else {
            return;
        };
        let (part, before) = (*part as usize, own.passages);
        own.passages = passages;
        let totals = &mut inner.parts[part].totals;
        totals.passages = totals.passages - before + passages;
    }

    /// Forget `id`.
    pub fn remove(&self, id: MemoryId) {
        self.inner.write().drop_id(id);
    }

    /// Whether the owner of `id` is known.
    pub fn contains(&self, id: MemoryId) -> bool {
        self.inner.read().of.contains_key(&id)
    }

    /// Totals over what `scope` sees.
    pub fn totals(&self, scope: Scope) -> Totals {
        self.view(scope).totals()
    }

    /// What `scope` sees. Holds a read lock while it lives, so do not take a
    /// second one, or wait on a writer, before it is dropped.
    pub fn view(&self, scope: Scope) -> OwnerView<'_> {
        let inner = self.inner.read();
        let seen = (!scope.is_open()).then(|| {
            inner
                .parts
                .iter()
                .map(|p| scope.sees(p.agent, p.user))
                .collect()
        });
        OwnerView { inner, seen }
    }
}

impl Inner {
    fn drop_id(&mut self, id: MemoryId) {
        if let Some((part, own)) = self.of.remove(&id) {
            let p = &mut self.parts[part as usize];
            p.ids.remove(&id);
            p.totals.sub(&own);
        }
    }
}

/// The memories one [`Scope`] sees.
pub struct OwnerView<'a> {
    inner: RwLockReadGuard<'a, Inner>,
    /// Per part, whether it is seen. None sees everything, also memories whose
    /// owner was never recorded.
    seen: Option<Vec<bool>>,
}

impl OwnerView<'_> {
    /// Whether this scope sees `id`.
    pub fn sees(&self, id: MemoryId) -> bool {
        self.seen.as_ref().is_none_or(|seen| {
            self.inner
                .of
                .get(&id)
                .is_some_and(|(part, _)| seen[*part as usize])
        })
    }

    /// Whether this scope sees everything.
    pub fn is_open(&self) -> bool {
        self.seen.is_none()
    }

    fn parts(&self) -> impl Iterator<Item = &Part> {
        self.inner
            .parts
            .iter()
            .enumerate()
            .filter(|(i, _)| self.seen.as_ref().is_none_or(|s| s[*i]))
            .map(|(_, p)| p)
    }

    /// Totals over the memories seen.
    pub fn totals(&self) -> Totals {
        let mut sum = Totals::default();
        self.parts().for_each(|p| sum.add(&p.totals));
        sum
    }

    /// The memories seen, in no particular order.
    pub fn ids(&self) -> impl Iterator<Item = &MemoryId> {
        self.parts().flat_map(|p| &p.ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_follow_what_a_scope_sees() {
        let o = OwnerIndex::default();
        let (a, b) = (AgentId::new(), AgentId::new());
        let u = UserId::new();
        let ids: Vec<MemoryId> = (0..4).map(|_| MemoryId::new()).collect();
        o.set(ids[0], a, u, Some(5), 0);
        o.set(ids[1], b, u, Some(7), 3);
        o.set(ids[2], AgentId::nil(), UserId::nil(), None, 0);
        o.set(ids[3], a, UserId::new(), Some(11), 2);
        let mine = Scope {
            agent: Some(a),
            user: Some(u),
        };
        let seen = |scope| {
            let v = o.view(scope);
            ids.iter().map(|i| v.sees(*i)).collect::<Vec<_>>()
        };
        assert_eq!(seen(mine), [true, false, true, false]);
        assert_eq!(seen(Scope::default()), [true; 4]);
        assert_eq!(
            o.totals(mine),
            Totals {
                memories: 2,
                texts: 1,
                words: 5,
                passages: 0
            }
        );
        // A change of owner, of passages, and a removal.
        o.set(ids[1], a, u, Some(9), 3);
        o.set_passages(ids[1], 4);
        o.remove(ids[0]);
        assert_eq!(
            o.totals(mine),
            Totals {
                memories: 2,
                texts: 1,
                words: 9,
                passages: 4
            }
        );
        assert_eq!(o.view(mine).ids().count(), 2);
    }
}
