//! Extra vectors for long memories.
//!
//! An embedding model reads only the start of a long text, and averages what
//! it does read, so a fact late in a long reply is missing from the memory's
//! one vector. A long memory therefore also has a vector per passage. Every
//! passage vector points back to its memory: a search compares the query with
//! all of them, and the memory comes back once, as close as its closest part.
//!
//! The vectors live in a graph of their own, saved in a file of their own, so
//! `hnsw.bin` holds one vector per memory as before and a release that knows
//! nothing of passages opens the same database and ignores them.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::MemoryId;
use parking_lot::RwLock;

use crate::hnsw::{HnswConfig, HnswIndex};

/// How much further a search looks when a few memories with many passages
/// filled its first answer.
const WIDEN: usize = 4;

#[derive(Default)]
struct Owners {
    of: HashMap<MemoryId, MemoryId>,
    held: Held,
}

/// The passages of each memory, with a fingerprint of their vectors.
type Held = HashMap<MemoryId, (u64, Vec<MemoryId>)>;

/// Passage vectors of long memories, searched by the memory they belong to.
pub struct PassageIndex {
    vectors: HnswIndex,
    owners: RwLock<Owners>,
}

impl Default for PassageIndex {
    fn default() -> Self {
        Self {
            vectors: HnswIndex::new(HnswConfig::default()),
            owners: RwLock::new(Owners::default()),
        }
    }
}

impl PassageIndex {
    /// Replace the passage vectors of `owner`. Setting the same ones again
    /// changes nothing, so storing a memory again does not grow the graph.
    pub fn set(&self, owner: MemoryId, vectors: &[Vec<f32>]) {
        let print = fingerprint(vectors);
        if self
            .owners
            .read()
            .held
            .get(&owner)
            .is_some_and(|h| h.0 == print)
        {
            return;
        }
        self.remove(owner);
        if vectors.is_empty() {
            return;
        }
        let ids: Vec<MemoryId> = vectors.iter().map(|_| MemoryId::new()).collect();
        for (id, v) in ids.iter().zip(vectors) {
            self.vectors.upsert(*id, v);
        }
        let mut owners = self.owners.write();
        for id in &ids {
            owners.of.insert(*id, owner);
        }
        owners.held.insert(owner, (print, ids));
    }

    fn take(&self, owner: MemoryId) -> Vec<MemoryId> {
        let mut owners = self.owners.write();
        let (_, ids) = owners.held.remove(&owner).unwrap_or_default();
        for id in &ids {
            owners.of.remove(id);
        }
        ids
    }

    /// Drop the passages of `owner` from search.
    pub fn remove(&self, owner: MemoryId) {
        for id in self.take(owner) {
            let _ = self.vectors.remove(id);
        }
    }

    /// Drop the passages of `owner` and overwrite their vectors (see
    /// [`HnswIndex::erase`]). Returns how many were overwritten. `erasing` is
    /// everything the same erase removes.
    pub fn erase(&self, owner: MemoryId, erasing: &HashSet<MemoryId>) -> usize {
        let ids = self.take(owner);
        let mut among: HashSet<MemoryId> = ids.iter().copied().collect();
        {
            let owners = self.owners.read();
            among.extend(
                erasing
                    .iter()
                    .filter_map(|m| owners.held.get(m))
                    .flat_map(|h| &h.1),
            );
        }
        ids.iter()
            .map(|id| self.vectors.erase_among(*id, &among))
            .sum()
    }

    /// Memories with passages.
    pub fn owners(&self) -> Vec<MemoryId> {
        self.owners.read().held.keys().copied().collect()
    }

    /// Passage vectors held.
    pub fn len(&self) -> usize {
        self.owners.read().of.len()
    }

    /// Whether no memory has passages.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The memories whose closest passage is nearest to `query`, with its
    /// distance, nearest first. `among` limits them. Without it there may be
    /// fewer than `k`, but at least a quarter of `k` where that many exist.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        among: Option<&HashSet<MemoryId>>,
    ) -> Vec<(MemoryId, f32)> {
        let owners = self.owners.read();
        if k == 0 || owners.of.is_empty() {
            return Vec::new();
        }
        let once_each = |found: Vec<(MemoryId, f32)>| -> Vec<(MemoryId, f32)> {
            let mut seen = HashSet::new();
            found
                .into_iter()
                .filter_map(|(id, d)| Some((*owners.of.get(&id)?, d)))
                .filter(|(owner, _)| seen.insert(*owner))
                .take(k)
                .collect()
        };
        if let Some(memories) = among {
            let ids = memories
                .iter()
                .filter_map(|m| owners.held.get(m))
                .flat_map(|h| &h.1);
            return once_each(self.vectors.scan(query, ids, usize::MAX));
        }
        let found = self.vectors.search(query, k);
        let full = found.len() >= k;
        let hits = once_each(found);
        // Callers ask for more than they need, so a quarter is plenty.
        if full && hits.len() * WIDEN < k {
            return once_each(self.vectors.search(query, k.saturating_mul(WIDEN)));
        }
        hits
    }

    /// Raise each similarity in `best` to that of the memory's closest passage.
    pub fn raise(&self, query: &[f32], ids: &[MemoryId], best: &mut HashMap<MemoryId, f32>) {
        let owners = self.owners.read();
        for owner in ids {
            let Some((_, held)) = owners.held.get(owner) else {
                continue;
            };
            for s in self.vectors.similarities(query, held).into_values() {
                let b = best.entry(*owner).or_insert(s);
                *b = b.max(s);
            }
        }
    }

    /// How many passages a memory has.
    pub fn count(&self, owner: MemoryId) -> usize {
        self.owners.read().held.get(&owner).map_or(0, |h| h.1.len())
    }

    /// Save next to the main vectors. `stamp` identifies the `hnsw.bin` this
    /// belongs to.
    pub fn save(&self, path: &Path, stamp: [u8; 32]) -> MenteResult<()> {
        let held = self.owners.read().held.clone();
        let data = bincode::serialize(&(stamp, held, self.vectors.serialize()?))
            .map_err(|e| MenteError::Serialization(e.to_string()))?;
        crate::write_atomic(path, &data)?;
        Ok(())
    }

    /// Load what [`Self::save`] wrote, or None when there is nothing usable:
    /// no file, or one that does not belong to the current `hnsw.bin` because
    /// a release that knows nothing of passages has written since.
    pub fn load(path: &Path, stamp: [u8; 32], ef_search: usize) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        let (saved, held, vectors): ([u8; 32], Held, Vec<u8>) = bincode::deserialize(&data).ok()?;
        if saved != stamp {
            return None;
        }
        let of = held
            .iter()
            .flat_map(|(owner, (_, ids))| ids.iter().map(|id| (*id, *owner)))
            .collect();
        Some(Self {
            vectors: HnswIndex::deserialize(&vectors, ef_search).ok()?,
            owners: RwLock::new(Owners { of, held }),
        })
    }
}

fn fingerprint(vectors: &[Vec<f32>]) -> u64 {
    vectors
        .iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325, |h, x| {
            (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memory_comes_back_once_at_its_closest_passage() {
        let p = PassageIndex::default();
        let (a, b) = (MemoryId::new(), MemoryId::new());
        p.set(
            a,
            &[
                vec![1.0, 0.0, 0.0],
                vec![0.9, 0.1, 0.0],
                vec![0.0, 1.0, 0.0],
            ],
        );
        p.set(b, &[vec![0.0, 0.8, 0.6]]);
        let q = [0.0, 1.0, 0.0];
        let ids = |r: Vec<(MemoryId, f32)>| r.into_iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(ids(p.search(&q, 5, None)), vec![a, b]);
        assert_eq!(ids(p.search(&q, 5, Some(&HashSet::from([b])))), vec![b]);
        let mut best = HashMap::from([(a, 0.3)]);
        p.raise(&q, &[a, b], &mut best);
        assert!((best[&a] - 1.0).abs() < 1e-5 && (best[&b] - 0.8).abs() < 1e-5);

        // One memory with many close passages does not crowd out the others.
        let crowd = MemoryId::new();
        p.set(
            crowd,
            &(0..12)
                .map(|i| vec![0.01 * i as f32, 1.0, 0.0])
                .collect::<Vec<_>>(),
        );
        assert_eq!(p.search(&q, 12, None).len(), 3);
        p.remove(crowd);

        // The same vectors again change nothing; new ones replace the old.
        let before = p.vectors.len();
        p.set(b, &[vec![0.0, 0.8, 0.6]]);
        assert_eq!((p.vectors.len(), p.len()), (before, 4));
        p.set(a, &[vec![0.0, 0.0, 1.0]]);
        assert_eq!(p.len(), 2);
        assert_eq!(ids(p.search(&q, 1, None)), vec![b]);
        assert_eq!(p.erase(b, &HashSet::new()), 1);
        assert_eq!(p.owners(), vec![a]);
    }

    #[test]
    fn a_file_from_another_snapshot_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("passages.bin");
        let p = PassageIndex::default();
        let a = MemoryId::new();
        p.set(a, &[vec![1.0, 0.0]]);
        p.save(&path, [1; 32]).unwrap();
        let back = PassageIndex::load(&path, [1; 32], 50).unwrap();
        assert_eq!(back.search(&[1.0, 0.0], 1, None)[0].0, a);
        assert!(PassageIndex::load(&path, [2; 32], 50).is_none());
    }
}
