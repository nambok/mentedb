//! High-level knowledge graph manager.

use std::io::Write;
use std::path::{Path, PathBuf};

use mentedb_core::edge::MemoryEdge;
use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::MemoryId;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::belief::{PropagationConfig, propagate_delta, propagate_update};
use crate::contradiction::find_contradictions;
use crate::csr::CsrGraph;
use crate::traversal::extract_subgraph;

/// A single durable graph mutation, appended to the edge log as one JSON line.
#[derive(Debug, Serialize, Deserialize)]
enum LogRecord {
    AddNode(MemoryId),
    RemoveNode(MemoryId),
    AddEdge(MemoryEdge),
}

/// Append-only log of graph mutations since the last snapshot.
///
/// The snapshot (`graph.json`) is only written on `save()`; without this log
/// every edge created since the last flush would be lost on crash while the
/// memories themselves survive via the storage WAL.
struct EdgeLog {
    file: std::fs::File,
}

const EDGE_LOG_FILE: &str = "edges.jsonl";

impl EdgeLog {
    /// Append records with one write and one flush for all of them.
    fn append(&mut self, records: &[LogRecord]) -> MenteResult<()> {
        let mut lines = Vec::new();
        for record in records {
            serde_json::to_writer(&mut lines, record)
                .map_err(|e| MenteError::Serialization(e.to_string()))?;
            lines.push(b'\n');
        }
        self.file.write_all(&lines)?;
        self.file.sync_data()?;
        Ok(())
    }
}

/// Owns a `CsrGraph` and provides high-level graph operations.
///
/// All methods take `&self` — internal `RwLock` handles concurrency.
pub struct GraphManager {
    graph: RwLock<CsrGraph>,
    /// Directory-backed managers log mutations for crash durability.
    /// `None` for purely in-memory managers created with `new()`.
    log: Mutex<Option<EdgeLog>>,
    dir: Option<PathBuf>,
}

impl GraphManager {
    /// Creates a new in-memory graph manager (no durability log).
    pub fn new() -> Self {
        Self {
            graph: RwLock::new(CsrGraph::new()),
            log: Mutex::new(None),
            dir: None,
        }
    }

    /// Open a directory-backed graph manager.
    ///
    /// Loads the last snapshot (`graph.json`) if present, replays the edge log
    /// (`edges.jsonl`) on top of it, and keeps the log open for appending, so
    /// graph mutations are crash-durable between snapshots.
    pub fn open(dir: &Path) -> MenteResult<Self> {
        std::fs::create_dir_all(dir)?;

        let snapshot_path = dir.join("graph.json");
        let mut graph = if snapshot_path.exists() {
            CsrGraph::load(&snapshot_path)?
        } else {
            CsrGraph::new()
        };

        let log_path = dir.join(EDGE_LOG_FILE);
        if log_path.exists() {
            let contents = std::fs::read_to_string(&log_path)?;
            let lines: Vec<&str> = contents.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<LogRecord>(line) {
                    Ok(LogRecord::AddNode(id)) => {
                        graph.add_node(id);
                    }
                    Ok(LogRecord::RemoveNode(id)) => {
                        graph.remove_node(id);
                    }
                    Ok(LogRecord::AddEdge(edge)) => {
                        graph.add_node(edge.source);
                        graph.add_node(edge.target);
                        graph.add_edge(&edge);
                    }
                    Err(e) => {
                        // A torn final line is expected after a crash mid-append;
                        // anything else is corruption worth surfacing.
                        if i + 1 == lines.len() {
                            warn!("dropping torn final edge log line: {e}");
                        } else {
                            return Err(MenteError::Serialization(format!(
                                "corrupt edge log line {}: {e}",
                                i + 1
                            )));
                        }
                    }
                }
            }
        }

        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;

        Ok(Self {
            graph: RwLock::new(graph),
            log: Mutex::new(Some(EdgeLog { file })),
            dir: Some(dir.to_path_buf()),
        })
    }

    /// Save a graph snapshot to the given directory and truncate the edge log.
    pub fn save(&self, dir: &Path) -> MenteResult<()> {
        self.save_inner(dir, false)
    }

    /// [`Self::save`], overwriting the edge log with zeros in place before it
    /// is truncated, so the records of removed nodes and edges do not stay in
    /// the file's freed blocks. The snapshot is durable before the zeroing
    /// starts; a crash after it leaves a log of zeros, which open reads as one
    /// torn line and drops.
    pub fn save_scrubbed(&self, dir: &Path) -> MenteResult<()> {
        self.save_inner(dir, true)
    }

    fn save_inner(&self, dir: &Path, scrub_log: bool) -> MenteResult<()> {
        std::fs::create_dir_all(dir)?;
        self.graph.read().save(&dir.join("graph.json"))?;

        // The snapshot now contains everything the log recorded.
        let mut log = self.log.lock();
        if log.is_some() && self.dir.as_deref() == Some(dir) {
            let log_path = dir.join(EDGE_LOG_FILE);
            if scrub_log {
                let mut file = std::fs::OpenOptions::new().write(true).open(&log_path)?;
                let len = file.metadata()?.len() as usize;
                file.write_all(&vec![0u8; len])?;
                file.sync_data()?;
            }
            let file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)?;
            file.sync_data()?;
            drop(file);
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)?;
            *log = Some(EdgeLog { file });
        }
        Ok(())
    }

    /// Load the graph snapshot from the given directory (no durability log).
    ///
    /// Prefer `open()`, which also replays and maintains the edge log.
    pub fn load(dir: &Path) -> MenteResult<Self> {
        let graph = CsrGraph::load(&dir.join("graph.json"))?;
        Ok(Self {
            graph: RwLock::new(graph),
            log: Mutex::new(None),
            dir: None,
        })
    }

    fn log_record(&self, record: LogRecord) {
        self.log_records(&[record]);
    }

    fn log_records(&self, records: &[LogRecord]) {
        if let Some(log) = self.log.lock().as_mut()
            && let Err(e) = log.append(records)
        {
            warn!("failed to append to graph edge log: {e}");
        }
    }

    /// Register a memory node in the graph.
    pub fn add_memory(&self, id: MemoryId) {
        self.add_memories(&[id]);
    }

    /// Register several memory nodes, logged together.
    pub fn add_memories(&self, ids: &[MemoryId]) {
        let mut new = Vec::new();
        {
            let mut g = self.graph.write();
            for &id in ids {
                if !g.contains_node(id) {
                    g.add_node(id);
                    new.push(LogRecord::AddNode(id));
                }
            }
        }
        if !new.is_empty() {
            self.log_records(&new);
        }
    }

    /// Remove a memory node and all its edges.
    pub fn remove_memory(&self, id: MemoryId) {
        self.graph.write().remove_node(id);
        self.log_record(LogRecord::RemoveNode(id));
    }

    /// Add a relationship (edge) between two memory nodes.
    pub fn add_relationship(&self, edge: &MemoryEdge) -> MenteResult<()> {
        self.add_relationships(std::slice::from_ref(edge))
    }

    /// Add several edges, logged together. An edge naming a memory that is not
    /// in the graph fails the call before any is added.
    pub fn add_relationships(&self, edges: &[MemoryEdge]) -> MenteResult<()> {
        if edges.is_empty() {
            return Ok(());
        }
        {
            let mut g = self.graph.write();
            for id in edges.iter().flat_map(|e| [e.source, e.target]) {
                if !g.contains_node(id) {
                    return Err(MenteError::MemoryNotFound(id));
                }
            }
            for edge in edges {
                g.add_edge(edge);
            }
        }
        let records: Vec<LogRecord> = edges.iter().cloned().map(LogRecord::AddEdge).collect();
        self.log_records(&records);
        Ok(())
    }

    /// Extract a context subgraph around a center node.
    pub fn get_context_subgraph(
        &self,
        center: MemoryId,
        depth: usize,
    ) -> (Vec<MemoryId>, Vec<MemoryEdge>) {
        extract_subgraph(&self.graph.read(), center, depth)
    }

    /// Propagate a confidence change through the graph.
    pub fn propagate_belief_change(
        &self,
        id: MemoryId,
        new_confidence: f32,
    ) -> Vec<(MemoryId, f32)> {
        propagate_update(&self.graph.read(), id, new_confidence)
    }

    /// The damped confidence changes a change of `delta` at `root` implies for
    /// the memories that depend on it ([`propagate_delta`]), root excluded.
    /// Holds the graph read lock only for the in memory walk.
    pub fn propagate_belief_delta(
        &self,
        root: MemoryId,
        delta: f32,
        config: &PropagationConfig,
    ) -> Vec<(MemoryId, f32)> {
        propagate_delta(&self.graph.read(), root, delta, config)
    }

    /// Find all nodes that contradict the given node.
    pub fn find_all_contradictions(&self, id: MemoryId) -> Vec<MemoryId> {
        find_contradictions(&self.graph.read(), id)
    }

    /// Merge the delta log into CSR/CSC compressed storage.
    pub fn compact(&self) {
        self.graph.write().compact();
    }

    /// Remove every edge whose type is in `types`, preserving other types.
    /// Returns the number removed.
    ///
    /// There is no per-removal log record, so this is not crash-durable on its
    /// own: the caller must `save()` afterward to persist a fresh snapshot and
    /// truncate the edge log (otherwise replaying the log would re-add the
    /// removed edges). Intended for one-time bulk cleanup.
    pub fn remove_edges_of_types(&self, types: &[mentedb_core::edge::EdgeType]) -> usize {
        self.graph.write().remove_edges_of_types(types)
    }

    /// Remove the edges of one type between two memories, durably.
    ///
    /// The log has no record for a removed edge, and adding one would keep
    /// earlier releases from opening it. So `target` is logged as removed and
    /// then as added again with the edges it still has.
    pub fn remove_edge_of_type(
        &self,
        source: MemoryId,
        target: MemoryId,
        edge_type: mentedb_core::edge::EdgeType,
    ) {
        let records = {
            let mut g = self.graph.write();
            if !g
                .outgoing(source)
                .iter()
                .any(|(t, e)| *t == target && e.edge_type == edge_type)
            {
                return;
            }
            g.remove_edge_of_type(source, target, edge_type);
            let edge = |source, target, e: crate::csr::StoredEdge| {
                LogRecord::AddEdge(MemoryEdge {
                    source,
                    target,
                    edge_type: e.edge_type,
                    weight: e.weight,
                    created_at: e.created_at,
                    valid_from: e.valid_from,
                    valid_until: e.valid_until,
                    label: e.label,
                })
            };
            let mut records = vec![LogRecord::RemoveNode(target), LogRecord::AddNode(target)];
            let (from, to) = (g.outgoing(target), g.incoming(target));
            records.extend(from.into_iter().map(|(t, e)| edge(target, t, e)));
            // An edge to itself is in both lists.
            let to = to.into_iter().filter(|(s, _)| *s != target);
            records.extend(to.map(|(s, e)| edge(s, target, e)));
            records
        };
        self.log_records(&records);
    }

    /// Strengthen an edge weight (Hebbian learning: neurons that fire together wire together).
    pub fn strengthen_edge(&self, source: MemoryId, target: MemoryId, delta: f32) {
        self.graph.write().strengthen_edge(source, target, delta);
    }

    /// Access the underlying graph for read-only traversals.
    ///
    /// Returns a read guard — hold it only briefly to avoid blocking writers.
    pub fn read_graph(&self) -> parking_lot::RwLockReadGuard<'_, CsrGraph> {
        self.graph.read()
    }

    /// Alias for `read_graph()` — backward compatible access to the CsrGraph.
    pub fn graph(&self) -> parking_lot::RwLockReadGuard<'_, CsrGraph> {
        self.graph.read()
    }

    /// Conflict-edge counts `(contradicts, supersedes)` in a single O(edges)
    /// pass, deduping undirected contradictions. See
    /// [`CsrGraph::conflict_edge_counts`].
    pub fn conflict_edge_counts(&self) -> (usize, usize) {
        self.graph.read().conflict_edge_counts()
    }

    /// Every live conflict-class edge as `(source, target, type, weight)`, read
    /// in O(conflicts) from the maintained pair list. Lets the dashboard conflict
    /// view enumerate the pairs without walking the whole graph.
    pub fn conflict_edges(
        &self,
    ) -> Vec<(
        mentedb_core::types::MemoryId,
        mentedb_core::types::MemoryId,
        mentedb_core::edge::EdgeType,
        f32,
    )> {
        self.graph.read().conflict_edges()
    }
}

impl Default for GraphManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mentedb_core::edge::EdgeType;

    fn make_edge(src: MemoryId, tgt: MemoryId, etype: EdgeType) -> MemoryEdge {
        MemoryEdge {
            source: src,
            target: tgt,
            edge_type: etype,
            weight: 0.8,
            created_at: 1000,
            valid_from: None,
            valid_until: None,
            label: None,
        }
    }

    #[test]
    fn test_add_memory_and_relationship() {
        let mgr = GraphManager::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        mgr.add_memory(a);
        mgr.add_memory(b);
        assert!(
            mgr.add_relationship(&make_edge(a, b, EdgeType::Caused))
                .is_ok()
        );
    }

    #[test]
    fn test_relationship_missing_node() {
        let mgr = GraphManager::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        mgr.add_memory(a);
        // b not added
        assert!(
            mgr.add_relationship(&make_edge(a, b, EdgeType::Caused))
                .is_err()
        );
    }

    #[test]
    fn test_context_subgraph() {
        let mgr = GraphManager::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        let c = MemoryId::new();
        mgr.add_memory(a);
        mgr.add_memory(b);
        mgr.add_memory(c);
        mgr.add_relationship(&make_edge(a, b, EdgeType::Caused))
            .unwrap();
        mgr.add_relationship(&make_edge(b, c, EdgeType::Related))
            .unwrap();

        let (nodes, edges) = mgr.get_context_subgraph(a, 2);
        assert_eq!(nodes.len(), 3);
        assert_eq!(edges.len(), 2);
    }

    #[test]
    fn test_compact() {
        let mgr = GraphManager::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        mgr.add_memory(a);
        mgr.add_memory(b);
        mgr.add_relationship(&make_edge(a, b, EdgeType::Caused))
            .unwrap();
        mgr.compact();

        let out = mgr.graph().outgoing(a);
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn a_removed_edge_stays_removed_without_a_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, c) = (MemoryId::new(), MemoryId::new(), MemoryId::new());
        let mgr = GraphManager::open(dir.path()).unwrap();
        mgr.add_memories(&[a, b, c]);
        for (from, to, kind) in [
            (a, b, EdgeType::Supersedes),
            (a, b, EdgeType::Related),
            (c, b, EdgeType::Derived),
            (b, c, EdgeType::Caused),
            (a, c, EdgeType::Related),
        ] {
            mgr.add_relationship(&make_edge(from, to, kind)).unwrap();
        }
        mgr.remove_edge_of_type(a, b, EdgeType::Supersedes);
        // Not there any more, so nothing to do and nothing to log.
        let logged = || std::fs::read_to_string(dir.path().join(EDGE_LOG_FILE)).unwrap();
        let before = logged();
        mgr.remove_edge_of_type(a, b, EdgeType::Supersedes);
        assert_eq!(logged(), before);

        let edges = |mgr: &GraphManager| {
            let g = mgr.graph();
            let mut found: Vec<_> = [a, b, c]
                .into_iter()
                .flat_map(|id| {
                    g.outgoing(id)
                        .into_iter()
                        .map(move |(to, e)| (id, to, format!("{:?}", e.edge_type)))
                })
                .collect();
            found.sort();
            found
        };
        let left = edges(&mgr);
        assert_eq!(left.len(), 4);
        assert!(left.iter().all(|(_, _, kind)| kind != "Supersedes"));
        std::mem::forget(mgr);
        let mgr = GraphManager::open(dir.path()).unwrap();
        assert_eq!(edges(&mgr), left);
        assert_eq!(mgr.conflict_edge_counts(), (0, 0));
        // It can be made again.
        mgr.add_relationship(&make_edge(a, b, EdgeType::Supersedes))
            .unwrap();
        assert_eq!(edges(&mgr).len(), 5);
    }

    #[test]
    fn test_edge_log_replay_without_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let a = MemoryId::new();
        let b = MemoryId::new();
        {
            let mgr = GraphManager::open(dir.path()).unwrap();
            mgr.add_memory(a);
            mgr.add_memory(b);
            mgr.add_relationship(&make_edge(a, b, EdgeType::Caused))
                .unwrap();
            // No save(): the mutations exist only in the edge log.
        }
        {
            let mgr = GraphManager::open(dir.path()).unwrap();
            assert!(mgr.read_graph().contains_node(a));
            let out = mgr.read_graph().outgoing(a);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].0, b);
        }
    }

    #[test]
    fn test_save_truncates_edge_log() {
        let dir = tempfile::tempdir().unwrap();
        let a = MemoryId::new();
        let b = MemoryId::new();
        {
            let mgr = GraphManager::open(dir.path()).unwrap();
            mgr.add_memory(a);
            mgr.add_memory(b);
            mgr.add_relationship(&make_edge(a, b, EdgeType::Related))
                .unwrap();
            mgr.save(dir.path()).unwrap();
            let log_len = std::fs::metadata(dir.path().join(super::EDGE_LOG_FILE))
                .unwrap()
                .len();
            assert_eq!(log_len, 0, "save must truncate the edge log");
        }
        {
            // Snapshot alone restores everything; further mutations keep logging.
            let mgr = GraphManager::open(dir.path()).unwrap();
            assert_eq!(mgr.read_graph().outgoing(a).len(), 1);
            let c = MemoryId::new();
            mgr.add_memory(c);
            mgr.add_relationship(&make_edge(a, c, EdgeType::Supports))
                .unwrap();
        }
        {
            let mgr = GraphManager::open(dir.path()).unwrap();
            assert_eq!(
                mgr.read_graph().outgoing(a).len(),
                2,
                "post-save mutations must replay from the fresh log"
            );
        }
    }

    #[test]
    fn test_belief_propagation() {
        let mgr = GraphManager::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        mgr.add_memory(a);
        mgr.add_memory(b);
        mgr.add_relationship(&MemoryEdge {
            source: a,
            target: b,
            edge_type: EdgeType::Caused,
            weight: 1.0,
            created_at: 1000,
            valid_from: None,
            valid_until: None,
            label: None,
        })
        .unwrap();

        let results = mgr.propagate_belief_change(a, 0.5);
        assert!(results.len() >= 2);
    }
}
