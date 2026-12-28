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
use std::sync::atomic::{AtomicBool, Ordering};

use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::MemoryId;
use parking_lot::RwLock;

use crate::hnsw::{HnswConfig, HnswIndex};

/// How much further a search looks when a few memories with many passages
/// filled its first answer.
const WIDEN: usize = 4;

/// Removed vectors the graph carries on top of the live ones before it is
/// built anew from the records at the next open.
const SPARE_NODES: usize = 1000;

/// Length of the stamp that starts the saved file.
const STAMP: usize = 32;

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
    /// Whether anything changed since the last save.
    changed: AtomicBool,
}

impl Default for PassageIndex {
    fn default() -> Self {
        Self {
            vectors: HnswIndex::new(HnswConfig::default()),
            owners: RwLock::new(Owners::default()),
            changed: AtomicBool::new(true),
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
        drop(owners);
        self.changed.store(true, Ordering::Release);
    }

    /// Drop the passages of `owner` from search and overwrite their vectors.
    /// A passage's id is known only here, so once it is dropped no later erase
    /// could find what it left behind. Returns how many were overwritten.
    pub fn remove(&self, owner: MemoryId) -> usize {
        self.erase(owner, &HashSet::new())
    }

    /// [`Self::remove`] as one step of erasing all of `erasing`, none of whose
    /// passages are used in the replacements (see [`HnswIndex::erase`]).
    pub fn erase(&self, owner: MemoryId, erasing: &HashSet<MemoryId>) -> usize {
        let (own, among) = {
            let mut owners = self.owners.write();
            let Some((_, ids)) = owners.held.remove(&owner) else {
                return 0;
            };
            for id in &ids {
                owners.of.remove(id);
            }
            let own: HashSet<MemoryId> = ids.into_iter().collect();
            let mut among = own.clone();
            among.extend(
                erasing
                    .iter()
                    .filter_map(|m| owners.held.get(m))
                    .flat_map(|h| &h.1),
            );
            (own, among)
        };
        let scrubbed = self.vectors.erase_single(&own, &among);
        self.changed.store(true, Ordering::Release);
        scrubbed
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
    /// distance, nearest first. `among` limits them; every passage of those is
    /// compared.
    pub fn search_among<'a>(
        &self,
        query: &[f32],
        k: usize,
        among: impl Iterator<Item = &'a MemoryId>,
    ) -> Vec<(MemoryId, f32)> {
        let owners = self.owners.read();
        if k == 0 || owners.of.is_empty() {
            return Vec::new();
        }
        let ids = among.filter_map(|m| owners.held.get(m)).flat_map(|h| &h.1);
        once_each(&owners, self.vectors.scan(query, ids, usize::MAX), k)
    }

    /// [`Self::search_among`] all memories `accept` admits, through the graph.
    /// There may be fewer than `k`, but at least a quarter of `k` where that
    /// many exist. None when it would look at more than `budget` vectors.
    pub fn search_where(
        &self,
        query: &[f32],
        k: usize,
        budget: usize,
        accept: impl Fn(MemoryId) -> bool,
    ) -> Option<Vec<(MemoryId, f32)>> {
        let owners = self.owners.read();
        if k == 0 || owners.of.is_empty() {
            return Some(Vec::new());
        }
        let nearest = |n: usize| {
            self.vectors.search_where(query, n, budget, |id| {
                owners.of.get(&id).is_some_and(|m| accept(*m))
            })
        };
        let found = nearest(k)?;
        let full = found.len() >= k;
        let hits = once_each(&owners, found, k);
        // Callers ask for more than they need, so a quarter is plenty.
        if full && hits.len() * WIDEN < k {
            return Some(once_each(&owners, nearest(k.saturating_mul(WIDEN))?, k));
        }
        Some(hits)
    }

    /// The memories `accept` admits whose closest passage is nearest to
    /// `query`, with its similarity, nearest first, and how many passages were
    /// up for comparison.
    pub fn closest(
        &self,
        query: &[f32],
        k: usize,
        exact_max: usize,
        accept: impl Fn(MemoryId) -> bool,
    ) -> (Vec<(MemoryId, f32)>, usize) {
        let owners = self.owners.read();
        let admitted: Vec<&MemoryId> = owners
            .held
            .iter()
            .filter(|(owner, _)| accept(**owner))
            .flat_map(|(_, (_, ids))| ids)
            .collect();
        let count = admitted.len();
        let through_graph = (count > exact_max)
            .then(|| {
                self.vectors
                    .search_where(query, k.saturating_mul(WIDEN), count, |id| {
                        owners.of.get(&id).is_some_and(|m| accept(*m))
                    })
            })
            .flatten();
        let found = through_graph
            .unwrap_or_else(|| self.vectors.scan(query, admitted.into_iter(), usize::MAX));
        let near = once_each(&owners, found, k);
        (
            near.into_iter().map(|(id, d)| (id, 1.0 - d)).collect(),
            count,
        )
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
    /// belongs to. When only the stamp is new, only the stamp is written.
    pub fn save(&self, path: &Path, stamp: [u8; STAMP]) -> MenteResult<()> {
        if !self.changed.swap(false, Ordering::AcqRel) && restamp(path, stamp) {
            return Ok(());
        }
        let write = || -> MenteResult<()> {
            let held = self.owners.read().held.clone();
            let vectors = self.vectors.copy();
            // What serializing `(stamp, held, vectors as bytes)` gives, never
            // all of it in memory.
            let head = bincode::serialize(&(stamp, held, vectors.size()?))
                .map_err(|e| MenteError::Serialization(e.to_string()))?;
            let written = crate::Written::beside(path, |file| {
                file.write_all(&head)?;
                vectors.write(file)
            })?;
            written.put()
        };
        write().inspect_err(|_| self.changed.store(true, Ordering::Release))
    }

    /// Make the file at `path` one that belongs to no `hnsw.bin`, until the
    /// next [`Self::save`]. What it holds stays, as a start for the next open.
    pub fn outdate(&self, path: &Path) -> MenteResult<()> {
        self.changed.store(true, Ordering::Release);
        if path.exists() && restamp(path, [0; STAMP]) {
            return Ok(());
        }
        Self::default().save(path, [0; STAMP])
    }

    /// Load what [`Self::save`] wrote, and whether it belongs to the current
    /// `hnsw.bin`. When it does not, because the last write was cut short or a
    /// release that knows nothing of passages has written since, most of it is
    /// still right: [`Self::set`] every memory again, which costs nothing for
    /// those that did not change, and [`Self::remove`] the others. None when
    /// there is nothing usable: no file, or one mostly made of removed vectors.
    pub fn load(path: &Path, stamp: [u8; STAMP], ef_search: usize) -> Option<(Self, bool)> {
        let (saved, held, vectors) = read(path, ef_search)?;
        if vectors.nodes() > 2 * vectors.len() + SPARE_NODES {
            return None;
        }
        let current = saved == stamp;
        let of = held
            .iter()
            .flat_map(|(owner, (_, ids))| ids.iter().map(|id| (*id, *owner)))
            .collect();
        // Files from before removed passages were overwritten still hold them.
        let left = vectors.unscrubbed();
        vectors.erase_single(&left, &left);
        let index = Self {
            vectors,
            owners: RwLock::new(Owners { of, held }),
            changed: AtomicBool::new(!left.is_empty()),
        };
        Some((index, current))
    }

    /// Removed passages whose vectors the file at `path` still holds, zero
    /// when there is no such file. For erase to verify itself with.
    pub fn leftovers(path: &Path) -> usize {
        read(path, 1).map_or(0, |(_, held, vectors)| {
            let known: HashSet<&MemoryId> = held.values().flat_map(|h| &h.1).collect();
            vectors.unscrubbed().len()
                + vectors
                    .ids()
                    .iter()
                    .filter(|id| !known.contains(id))
                    .count()
        })
    }
}

fn read(path: &Path, ef_search: usize) -> Option<([u8; STAMP], Held, HnswIndex)> {
    let file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut file = std::io::BufReader::with_capacity(1 << 20, file);
    let (stamp, held, left): ([u8; STAMP], Held, u64) =
        crate::read_bincode(&mut file, size).ok()?;
    if left > size {
        return None;
    }
    let vectors = HnswIndex::read_from(&mut file, left, ef_search).ok()?;
    Some((stamp, held, vectors))
}

/// Overwrite the stamp of an existing file. A crash half way leaves a stamp
/// that matches nothing, and the passages are read back from the records.
fn restamp(path: &Path, stamp: [u8; STAMP]) -> bool {
    use std::io::Write;
    // A file with a second name is someone's copy too.
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if std::fs::metadata(path).map_or(true, |m| m.nlink() != 1) {
            return false;
        }
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|mut f| {
            f.write_all(&stamp)?;
            f.sync_all()
        })
        .is_ok()
}

/// Turn passages into the memories they belong to, each once, at its closest.
fn once_each(owners: &Owners, found: Vec<(MemoryId, f32)>, k: usize) -> Vec<(MemoryId, f32)> {
    let mut seen = HashSet::new();
    found
        .into_iter()
        .filter_map(|(id, d)| Some((*owners.of.get(&id)?, d)))
        .filter(|(owner, _)| seen.insert(*owner))
        .take(k)
        .collect()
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
    fn the_file_is_what_earlier_releases_wrote_and_read() {
        let p = PassageIndex::default();
        p.set(MemoryId::new(), &[vec![1.0, 0.0], vec![0.0, 1.0]]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("passages.bin");
        p.save(&path, [3; STAMP]).unwrap();
        let held = p.owners.read().held.clone();
        let whole = ([3u8; STAMP], held, p.vectors.serialize().unwrap());
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bincode::serialize(&whole).unwrap()
        );
    }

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
        let near = |p: &PassageIndex, k| p.search_where(&q, k, usize::MAX, |_| true).unwrap();
        let ids = |r: Vec<(MemoryId, f32)>| r.into_iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(ids(near(&p, 5)), vec![a, b]);
        assert_eq!(ids(p.search_among(&q, 5, [b].iter())), vec![b]);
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
        assert_eq!(near(&p, 12).len(), 3);
        p.remove(crowd);

        // The same vectors again change nothing; new ones replace the old.
        let before = p.vectors.len();
        p.set(b, &[vec![0.0, 0.8, 0.6]]);
        assert_eq!((p.vectors.len(), p.len()), (before, 4));
        p.set(a, &[vec![0.0, 0.0, 1.0]]);
        assert_eq!(p.len(), 2);
        assert_eq!(ids(near(&p, 1)), vec![b]);
        assert_eq!(p.erase(b, &HashSet::new()), 1);
        assert_eq!(p.owners(), vec![a]);
    }

    #[test]
    fn a_file_from_another_snapshot_is_told_apart_and_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("passages.bin");
        let p = PassageIndex::default();
        let a = MemoryId::new();
        p.set(a, &[vec![1.0, 0.0]]);
        p.save(&path, [1; 32]).unwrap();
        let (back, current) = PassageIndex::load(&path, [1; 32], 50).unwrap();
        assert!(current);
        assert_eq!(back.search_among(&[1.0, 0.0], 1, [a].iter())[0].0, a);
        assert!(!PassageIndex::load(&path, [2; 32], 50).unwrap().1);

        // Nothing changed, so only the stamp is written, and the file is
        // whole. Once outdated it is written in full again.
        back.save(&path, [3; 32]).unwrap();
        let (again, current) = PassageIndex::load(&path, [3; 32], 50).unwrap();
        assert!(current);
        assert_eq!(again.owners(), vec![a]);
        again.outdate(&path).unwrap();
        let (stale, current) = PassageIndex::load(&path, [3; 32], 50).unwrap();
        assert!(!current);
        assert_eq!(stale.owners(), [a]);
        again.save(&path, [4; 32]).unwrap();
        let (saved, current) = PassageIndex::load(&path, [4; 32], 50).unwrap();
        assert!(current);
        assert_eq!(saved.owners(), [a]);
    }

    /// Whether `bytes` hold `v` as consecutive little endian f32.
    fn holds(bytes: &[u8], v: &[f32]) -> bool {
        let v: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        bytes.windows(v.len()).any(|w| w == v)
    }

    #[test]
    fn replaced_passages_leave_no_bytes_and_old_files_are_cleaned() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("passages.bin");
        let vector =
            |i: usize| -> Vec<f32> { (0..8).map(|d| ((i * 8 + d) as f32 * 1.7).sin()).collect() };
        let p = PassageIndex::default();
        for i in 0..10 {
            p.set(MemoryId::new(), &[vector(100 + 2 * i), vector(101 + 2 * i)]);
        }
        let a = MemoryId::new();
        p.set(a, &[vector(1), vector(2)]);
        p.set(a, &[vector(3), vector(4)]);
        p.save(&path, [1; 32]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(!holds(&bytes, &vector(1)) && !holds(&bytes, &vector(2)));
        assert!(holds(&bytes, &vector(3)));
        assert_eq!(PassageIndex::leftovers(&path), 0);

        // The way removal worked before: mark, and keep the bytes.
        let ids = p.owners.read().held[&a].1.clone();
        let mut owners = p.owners.write();
        owners.held.remove(&a);
        for id in &ids {
            owners.of.remove(id);
            p.vectors.remove(*id).unwrap();
        }
        drop(owners);
        p.changed.store(true, Ordering::Release);
        p.save(&path, [1; 32]).unwrap();
        assert!(holds(&std::fs::read(&path).unwrap(), &vector(3)));
        assert_eq!(PassageIndex::leftovers(&path), 2);
        let opened = PassageIndex::load(&path, [1; 32], 50).unwrap().0;
        opened.save(&path, [1; 32]).unwrap();
        assert!(!holds(&std::fs::read(&path).unwrap(), &vector(3)));
        assert_eq!(PassageIndex::leftovers(&path), 0);
        assert_eq!(opened.owners().len(), 10);
    }
}
