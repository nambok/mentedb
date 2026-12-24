//! BTreeMap-based temporal index for timestamp range queries.

use std::collections::BTreeMap;

use ahash::HashMap;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::{MemoryId, Timestamp};

/// Temporal index using a BTreeMap for efficient range queries on timestamps.
pub struct TemporalIndex {
    inner: RwLock<TemporalInner>,
}

struct TemporalInner {
    /// Timestamp → set of MemoryIds at that timestamp.
    tree: BTreeMap<Timestamp, Vec<MemoryId>>,
    /// Reverse lookup for fast removal.
    id_to_ts: HashMap<MemoryId, Timestamp>,
}

impl TemporalIndex {
    /// Creates a new empty temporal index.
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(TemporalInner {
                tree: BTreeMap::new(),
                id_to_ts: HashMap::default(),
            }),
        }
    }

    /// Insert a memory with its timestamp.
    pub fn insert(&self, id: MemoryId, timestamp: Timestamp) {
        let mut inner = self.inner.write();
        inner.tree.entry(timestamp).or_default().push(id);
        inner.id_to_ts.insert(id, timestamp);
    }

    /// Query memories within [start, end] inclusive.
    pub fn range(&self, start: Timestamp, end: Timestamp) -> Vec<MemoryId> {
        let inner = self.inner.read();
        inner
            .tree
            .range(start..=end)
            .flat_map(|(_, ids)| ids.iter().copied())
            .collect()
    }

    /// The newest `limit` ids (descending by timestamp) that are not in `skip`,
    /// beginning after `after` when it is given. Walks only the in-memory index
    /// and loads nothing; stops as soon as `limit` ids are collected, so the
    /// cost is bounded by the page returned rather than the whole index. When
    /// `after` is set, ids are passed over in the descending walk until `after`
    /// itself is seen, which makes this serve cursor pagination too.
    pub fn latest_filtered(
        &self,
        limit: usize,
        skip: &std::collections::HashSet<MemoryId>,
        after: Option<MemoryId>,
    ) -> Vec<MemoryId> {
        let inner = self.inner.read();
        let mut results = Vec::with_capacity(limit.min(1024));
        let mut seen_after = after.is_none();
        for (_, ids) in inner.tree.iter().rev() {
            for &id in ids.iter().rev() {
                if !seen_after {
                    if Some(id) == after {
                        seen_after = true;
                    }
                    continue;
                }
                if skip.contains(&id) {
                    continue;
                }
                results.push(id);
                if results.len() >= limit {
                    return results;
                }
            }
        }
        results
    }

    /// The newest `limit` ids `keep` holds for, newest first. Loads nothing.
    pub fn latest_where(&self, limit: usize, keep: impl Fn(MemoryId) -> bool) -> Vec<MemoryId> {
        let inner = self.inner.read();
        inner
            .tree
            .values()
            .rev()
            .flat_map(|ids| ids.iter().rev().copied())
            .filter(|id| keep(*id))
            .take(limit)
            .collect()
    }

    /// The oldest `limit` ids (ascending by timestamp) not in `skip`, beginning
    /// after `after` when given. The ascending mirror of [`Self::latest_filtered`]:
    /// walks only the in-memory index, loads nothing, and stops at `limit`, so
    /// oldest-first browse is bounded by the page, never a full scan.
    pub fn oldest_filtered(
        &self,
        limit: usize,
        skip: &std::collections::HashSet<MemoryId>,
        after: Option<MemoryId>,
    ) -> Vec<MemoryId> {
        let inner = self.inner.read();
        let mut results = Vec::with_capacity(limit.min(1024));
        let mut seen_after = after.is_none();
        for ids in inner.tree.values() {
            for &id in ids.iter() {
                if !seen_after {
                    if Some(id) == after {
                        seen_after = true;
                    }
                    continue;
                }
                if skip.contains(&id) {
                    continue;
                }
                results.push(id);
                if results.len() >= limit {
                    return results;
                }
            }
        }
        results
    }

    /// Get the `n` most recent memories (by timestamp, descending).
    pub fn latest(&self, n: usize) -> Vec<MemoryId> {
        let inner = self.inner.read();
        let mut results = Vec::with_capacity(n);
        for (_, ids) in inner.tree.iter().rev() {
            for &id in ids.iter().rev() {
                results.push(id);
                if results.len() >= n {
                    return results;
                }
            }
        }
        results
    }

    /// Remove a memory by id and its known timestamp.
    pub fn remove(&self, id: MemoryId, timestamp: Timestamp) {
        let mut inner = self.inner.write();
        if let Some(ids) = inner.tree.get_mut(&timestamp) {
            ids.retain(|&i| i != id);
            if ids.is_empty() {
                inner.tree.remove(&timestamp);
            }
        }
        inner.id_to_ts.remove(&id);
    }

    /// Remove a memory by id (looks up the timestamp internally).
    pub fn remove_by_id(&self, id: MemoryId) {
        let mut inner = self.inner.write();
        if let Some(ts) = inner.id_to_ts.remove(&id)
            && let Some(ids) = inner.tree.get_mut(&ts)
        {
            ids.retain(|&i| i != id);
            if ids.is_empty() {
                inner.tree.remove(&ts);
            }
        }
    }

    /// Get the timestamp for a given memory id (if indexed).
    pub fn get_timestamp(&self, id: MemoryId) -> Option<Timestamp> {
        let inner = self.inner.read();
        inner.id_to_ts.get(&id).copied()
    }
}

/// Serializable snapshot of the temporal index data.
#[derive(Serialize, Deserialize)]
struct TemporalSnapshot {
    tree: Vec<(Timestamp, Vec<MemoryId>)>,
    id_to_ts: Vec<(MemoryId, Timestamp)>,
}

impl TemporalIndex {
    /// Save the temporal index to a JSON file.
    pub fn save(&self, path: &std::path::Path) -> MenteResult<()> {
        let inner = self.inner.read();
        let snapshot = TemporalSnapshot {
            tree: inner.tree.iter().map(|(&k, v)| (k, v.clone())).collect(),
            id_to_ts: inner.id_to_ts.iter().map(|(&k, &v)| (k, v)).collect(),
        };
        let data =
            bincode::serialize(&snapshot).map_err(|e| MenteError::Serialization(e.to_string()))?;
        crate::write_atomic(path, &data)?;
        Ok(())
    }

    /// Load the temporal index from a file (bincode, with JSON fallback for migration).
    pub fn load(path: &std::path::Path) -> MenteResult<Self> {
        let data = std::fs::read(path)?;
        let snapshot: TemporalSnapshot = bincode::deserialize(&data)
            .or_else(|_| serde_json::from_slice(&data))
            .map_err(|e| MenteError::Serialization(e.to_string()))?;

        let mut tree = BTreeMap::new();
        for (ts, ids) in snapshot.tree {
            tree.insert(ts, ids);
        }

        let mut id_to_ts = HashMap::default();
        for (id, ts) in snapshot.id_to_ts {
            id_to_ts.insert(id, ts);
        }

        Ok(Self {
            inner: RwLock::new(TemporalInner { tree, id_to_ts }),
        })
    }
}

impl Default for TemporalIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_range() {
        let idx = TemporalIndex::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        let c = MemoryId::new();

        idx.insert(a, 100);
        idx.insert(b, 200);
        idx.insert(c, 300);

        let result = idx.range(100, 200);
        assert_eq!(result.len(), 2);
        assert!(result.contains(&a));
        assert!(result.contains(&b));
    }

    #[test]
    fn test_latest() {
        let idx = TemporalIndex::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        let c = MemoryId::new();

        idx.insert(a, 100);
        idx.insert(b, 200);
        idx.insert(c, 300);

        let latest = idx.latest(2);
        assert_eq!(latest.len(), 2);
        assert_eq!(latest[0], c);
        assert_eq!(latest[1], b);
    }

    #[test]
    fn test_remove() {
        let idx = TemporalIndex::new();
        let a = MemoryId::new();
        idx.insert(a, 100);
        idx.remove(a, 100);

        assert!(idx.range(0, 1000).is_empty());
    }

    #[test]
    fn test_remove_by_id() {
        let idx = TemporalIndex::new();
        let a = MemoryId::new();
        idx.insert(a, 500);
        idx.remove_by_id(a);

        assert!(idx.range(0, 1000).is_empty());
    }

    #[test]
    fn test_empty_range() {
        let idx = TemporalIndex::new();
        assert!(idx.range(0, 100).is_empty());
    }
}
