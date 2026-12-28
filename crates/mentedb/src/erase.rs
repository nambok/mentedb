//! Verified erase: remove a memory, everything derived from it, and every
//! copy of its bytes the database holds, then prove it with a receipt.
//!
//! [`MenteDb::forget`] removes a memory from the indexes, the graph and the
//! record table. That is enough for recall, but the bytes stay behind: in the
//! freed record extent until it is reused, in the WAL until a checkpoint, as
//! an HNSW tombstone that keeps the vector for routing, in index snapshots,
//! in caches assembled from it, and in the `.v1` copy a migration keeps. And
//! the facts, consolidations, entity and community nodes derived from the
//! memory keep its content in their own words. [`MenteDb::erase`] covers all
//! of that; see `docs/FORGETTING.md` for the full list and the limits.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mentedb_cognitive::trajectory::TrajectoryTracker;
use mentedb_core::MemoryNode;
use mentedb_core::edge::EdgeType;
use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_storage::legacy::{
    LEGACY_KEPT_SUFFIX, LEGACY_MAP_FILE, LEGACY_PAGE_FILE, LEGACY_WAL_FILE,
};
use mentedb_storage::record::{DATA_FILE, WAL_FILE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use crate::MenteDb;

/// How far an erase reaches and what it checks. The defaults erase the
/// memory and its descendants, run every scrub step and verify.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EraseOptions {
    /// Also erase the memories this one was derived from (the targets of its
    /// `Derived` edges, followed upward), and everything derived from those.
    /// Off: they are kept and listed in [`ErasureReceipt::ancestors_kept`].
    pub include_sources: bool,
    /// Scan every file in the database directory for the erased content and
    /// embedding bytes after the scrub, and report what it finds.
    pub verify: bool,
    /// Zero every free extent of the record file, not only the erased
    /// records' own. Free space holds forgotten records and the old copies
    /// of records that moved when they grew. Writers wait while it runs.
    pub scrub_free_space: bool,
    /// Overwrite and delete the `.v1` files a format migration keeps (a full
    /// copy of the database as it was before the migration).
    pub remove_legacy_copies: bool,
    /// Overwrite with zeros the old inode of every file the erase replaces
    /// (index and graph snapshots, caches), once nothing names it, so the
    /// bytes do not stay in the freed blocks. Files with another hard link
    /// are left alone. Unix only.
    pub zero_replaced_files: bool,
    /// Refuse an erase that would remove more memories than this, before
    /// anything is changed. Guards against a cascade through a hub node.
    pub max_cascade: usize,
    /// Cached text not linked to a memory id (trajectory topics, phantom
    /// gaps, speculative contexts) is dropped when it contains, or is
    /// contained in, an erased memory's content. Text shorter than this many
    /// bytes is not matched, so short words do not wipe unrelated entries.
    pub text_match_min_bytes: usize,
    /// Content shorter than this many bytes is not searched for by the
    /// verification scan (it would match unrelated data); its embedding
    /// still is. Listed in [`Verification::content_not_checked`].
    pub verify_min_content_bytes: usize,
    /// Read size of the verification scan.
    pub verify_chunk_bytes: usize,
    /// Called once the memories are gone from the records, the indexes and
    /// the snapshots. What follows (overwriting the replaced files and the
    /// verification scan) only touches files and takes most of the time on a
    /// large database: whoever kept writers out until here can let them in.
    #[serde(skip)]
    pub on_removed: Option<OnRemoved>,
    /// Test support: stop with an error right after the records are erased,
    /// as a crash there would, leaving the rest to the next open.
    #[doc(hidden)]
    #[serde(skip)]
    pub fault_after_records: bool,
}

impl Default for EraseOptions {
    fn default() -> Self {
        Self {
            include_sources: false,
            verify: true,
            scrub_free_space: true,
            remove_legacy_copies: true,
            zero_replaced_files: true,
            max_cascade: 10_000,
            text_match_min_bytes: 16,
            verify_min_content_bytes: 16,
            verify_chunk_bytes: 1 << 20,
            on_removed: None,
            fault_after_records: false,
        }
    }
}

/// What [`EraseOptions::on_removed`] calls.
#[derive(Clone)]
pub struct OnRemoved(Arc<dyn Fn() + Send + Sync>);

impl OnRemoved {
    pub fn new(call: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(call))
    }
}

impl std::fmt::Debug for OnRemoved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OnRemoved")
    }
}

/// Why a memory was erased.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EraseReason {
    /// The memory the caller named.
    Requested,
    /// Derived from an erased memory (a fact from a turn, a consolidation,
    /// a dedup keeper, an entity or community node).
    Derived,
    /// A source of the requested memory, erased by `include_sources`.
    Source,
    /// A linked memory with byte identical content (an exact duplicate).
    Identical,
}

/// One erased memory in a receipt. Hashes, never the content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErasedMemory {
    pub id: MemoryId,
    pub reason: EraseReason,
    /// SHA-256 of the content's UTF-8 bytes, lowercase hex.
    pub content_sha256: String,
    /// SHA-256 of the embedding as little endian f32 bytes, lowercase hex;
    /// None when the memory had no embedding.
    pub embedding_sha256: Option<String>,
}

/// Which scrub steps ran and what each one did.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScrubSteps {
    /// Records removed from the record file with their extents zeroed.
    pub records_zeroed: usize,
    /// HNSW nodes whose stored vector was overwritten (current and old
    /// versions of each erased id).
    pub index_vectors_scrubbed: usize,
    /// Bytes of record file free space zeroed; None when skipped.
    pub free_space_bytes_zeroed: Option<u64>,
    /// The WAL was checkpointed and its replaced file zeroed.
    pub wal_scrubbed: bool,
    /// Index, graph and cache snapshots were rewritten without the erased
    /// memories, and the graph edge log zeroed before truncation.
    pub snapshots_rewritten: bool,
    /// Old file versions zeroed after a snapshot replaced them.
    pub replaced_files_zeroed: usize,
    /// `.v1` legacy files overwritten and deleted.
    pub legacy_files_removed: Vec<String>,
    /// Cached entries dropped from the speculative cache, pain registry,
    /// trajectory, transition map and phantom tracker.
    pub cache_entries_dropped: usize,
}

/// A file in which the verification scan found erased bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidualHit {
    /// Path relative to the database directory.
    pub file: String,
    pub memory: MemoryId,
    /// `content` or `embedding`.
    pub kind: String,
}

/// Result of scanning the database directory after an erase.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Verification {
    pub files_scanned: usize,
    pub bytes_scanned: u64,
    /// True when any erased content or embedding was found anywhere.
    pub residual_found: bool,
    pub hits: Vec<ResidualHit>,
    /// Files that could not be read (so were not checked).
    pub unreadable: Vec<String>,
    /// Memories whose content was too short to search for; their embedding
    /// was still searched.
    pub content_not_checked: Vec<MemoryId>,
}

/// What an erase removed and how, safe to store or show: it carries hashes
/// and ids, never content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErasureReceipt {
    pub requested: MemoryId,
    pub erased: Vec<ErasedMemory>,
    /// Memories the requested one was derived from that were kept (erase
    /// with `include_sources` to remove them). They may still hold the
    /// content the erased memory was made from.
    pub ancestors_kept: Vec<MemoryId>,
    /// User profile memories of the erased memories' owners. A profile is a
    /// summary written across many memories with no link to each, so it may
    /// still paraphrase what was erased; review or rebuild it.
    pub profiles_to_review: Vec<MemoryId>,
    /// When the erase finished, microseconds since the Unix epoch.
    pub erased_at_us: u64,
    pub steps: ScrubSteps,
    /// Present when the erase ran with `verify`.
    pub verification: Option<Verification>,
}

/// What [`MenteDb::erase_session`] removed: one erase over every memory
/// written in the session, with one scrub and one verification. Hashes and
/// ids, never content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionErasureReceipt {
    /// The session erased.
    pub session_id: String,
    /// The memories written in the session (each erased with reason
    /// `requested`).
    pub requested: Vec<MemoryId>,
    /// Every erased memory: the session's own and everything derived from
    /// them, whatever session the derived ones carry.
    pub erased: Vec<ErasedMemory>,
    /// Sources of the session's memories that were kept (outside the
    /// session; erase with `include_sources` to remove them).
    pub ancestors_kept: Vec<MemoryId>,
    /// User profiles of the erased memories' owners to review or rebuild.
    pub profiles_to_review: Vec<MemoryId>,
    /// When the erase finished, microseconds since the Unix epoch.
    pub erased_at_us: u64,
    pub steps: ScrubSteps,
    /// Present when the erase ran with `verify` and found something to
    /// erase.
    pub verification: Option<Verification>,
}

/// What [`MenteDb::erase_owner`] removed: one erase over every memory of an
/// owner, with one scrub and one verification. Hashes and ids, never content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OwnerErasureReceipt {
    /// The agent whose memories were erased; None for any agent.
    pub agent_id: Option<AgentId>,
    /// The user whose memories were erased; None for any user.
    pub user_id: Option<UserId>,
    /// The owner's memories (each erased with reason `requested`).
    pub requested: Vec<MemoryId>,
    /// Every erased memory: the owner's own and everything derived from them.
    pub erased: Vec<ErasedMemory>,
    /// Sources of the owner's memories that belong to somebody else and were
    /// kept (erase with `include_sources` to remove them).
    pub ancestors_kept: Vec<MemoryId>,
    /// User profiles of the erased memories' owners to review or rebuild.
    pub profiles_to_review: Vec<MemoryId>,
    /// When the erase finished, microseconds since the Unix epoch.
    pub erased_at_us: u64,
    pub steps: ScrubSteps,
    /// Present when the erase ran with `verify` and found something to
    /// erase.
    pub verification: Option<Verification>,
}

/// What one erase run did, before it is shaped into a receipt.
struct ErasedSet {
    erased: Vec<ErasedMemory>,
    ancestors_kept: Vec<MemoryId>,
    profiles_to_review: Vec<MemoryId>,
    steps: ScrubSteps,
    verification: Option<Verification>,
}

fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// Lowercase hex SHA-256.
fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The bytes a file may hold of a vector: as it is in the record and in the
/// index files of earlier releases, and as the index keeps it.
fn embedding_forms(v: &[f32]) -> Vec<Vec<u8>> {
    let mut forms = vec![
        embedding_bytes(v),
        embedding_bytes(&mentedb_index::as_kept(v)),
    ];
    forms.dedup();
    forms.retain(|f| !f.is_empty());
    forms
}

fn embedding_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// True when `text` and `content` overlap enough to say the text came from
/// the content: one contains the other and the shorter is at least `min`
/// bytes.
fn text_matches(text: &str, content: &str, min: usize) -> bool {
    let (short, long) = if text.len() <= content.len() {
        (text, content)
    } else {
        (content, text)
    };
    short.len() >= min && long.contains(short)
}

impl MenteDb {
    /// Erase a memory and everything derived from it, overwrite every copy
    /// of their bytes the database holds, and return a receipt.
    ///
    /// The cascade follows `Derived` edges toward what was derived (a fact
    /// from a turn, a consolidation from its sources, a dedup keeper from
    /// the duplicate it absorbed, an entity or community node from its
    /// members), transitively. Shared entity and community nodes are erased
    /// too, even though they also summarize other memories: enrichment
    /// rebuilds them from the members that remain. Ancestors are kept unless
    /// [`EraseOptions::include_sources`] is set; either way an ancestor with
    /// byte identical content (an exact duplicate) is erased.
    ///
    /// Then the scrub: each record is freed and zeroed in one logged
    /// operation (replayed after a crash, so a memory never comes back),
    /// every HNSW vector of the ids is overwritten, BM25 postings and tags
    /// only they carried go, the caches built from them are cleared, the
    /// record file's free space is zeroed, the WAL is checkpointed and its
    /// old file zeroed, every snapshot is rewritten (old versions zeroed),
    /// and the `.v1` legacy copies are removed. With
    /// [`EraseOptions::verify`], every file in the directory is scanned for
    /// the erased content and embedding bytes.
    ///
    /// Erases run one at a time; other reads and writes proceed (each
    /// subsystem takes its own lock, in the same order as forget), except
    /// during the free space scrub, which holds the storage lock. A memory
    /// derived from an erased one while the erase runs is not part of its
    /// cascade, so run it when no enrichment is in flight for the account,
    /// or erase again.
    pub fn erase(&self, id: MemoryId, opts: EraseOptions) -> MenteResult<ErasureReceipt> {
        let _one_at_a_time = self.erase_serial.lock();
        info!(%id, include_sources = opts.include_sources, "erasing memory");
        if self.page_of(id).is_none() {
            return Err(MenteError::MemoryNotFound(id));
        }
        let done = self.erase_roots(&[id], &id.to_string(), &opts)?;
        let receipt = ErasureReceipt {
            requested: id,
            erased: done.erased,
            ancestors_kept: done.ancestors_kept,
            profiles_to_review: done.profiles_to_review,
            erased_at_us: now_us(),
            steps: done.steps,
            verification: done.verification,
        };
        info!(
            %id,
            erased = receipt.erased.len(),
            residual = receipt.verification.as_ref().map(|v| v.residual_found),
            "erase complete"
        );
        Ok(receipt)
    }

    /// Erase every memory written in `session_id` (by its provenance), and
    /// everything derived from them, in one erase: one cascade over all of
    /// them, one scrub, one verification scan, one receipt. Derived memories
    /// are erased even when they carry no session or another one (a
    /// consolidation that merged this session's memory with another's).
    ///
    /// A session with no stored memories returns an empty receipt and
    /// changes nothing. Memories written before provenance existed carry no
    /// session, so they are never matched; erase those by id.
    pub fn erase_session(
        &self,
        session_id: &str,
        opts: EraseOptions,
    ) -> MenteResult<SessionErasureReceipt> {
        let _one_at_a_time = self.erase_serial.lock();
        info!(
            session_id,
            include_sources = opts.include_sources,
            "erasing session"
        );
        let mut requested: Vec<MemoryId> = self
            .memory_ids_in_session(session_id)
            .into_iter()
            .filter(|id| self.page_of(*id).is_some())
            .collect();
        requested.sort_unstable();
        if requested.is_empty() {
            return Ok(SessionErasureReceipt {
                session_id: session_id.to_string(),
                requested,
                erased: Vec::new(),
                ancestors_kept: Vec::new(),
                profiles_to_review: Vec::new(),
                erased_at_us: now_us(),
                steps: ScrubSteps::default(),
                verification: None,
            });
        }
        let label = format!("session {session_id}");
        let done = self.erase_roots(&requested, &label, &opts)?;
        let receipt = SessionErasureReceipt {
            session_id: session_id.to_string(),
            requested,
            erased: done.erased,
            ancestors_kept: done.ancestors_kept,
            profiles_to_review: done.profiles_to_review,
            erased_at_us: now_us(),
            steps: done.steps,
            verification: done.verification,
        };
        info!(
            session_id,
            erased = receipt.erased.len(),
            residual = receipt.verification.as_ref().map(|v| v.residual_found),
            "session erase complete"
        );
        Ok(receipt)
    }

    /// Erase every memory of an owner, replaced and expired ones too, and
    /// everything derived from them, in one erase with one receipt. Name a
    /// user, an agent, or both: with both, only what that user has with that
    /// agent. Memories shared by everybody stay, unless they were derived
    /// from the owner's.
    ///
    /// An owner with no memories returns an empty receipt and changes
    /// nothing. Naming neither is an error: that would be the whole database.
    /// `max_cascade` counts the owner's own memories too.
    pub fn erase_owner(
        &self,
        agent_id: Option<AgentId>,
        user_id: Option<UserId>,
        opts: EraseOptions,
    ) -> MenteResult<OwnerErasureReceipt> {
        let _one_at_a_time = self.erase_serial.lock();
        let mut requested = match (user_id, agent_id) {
            (Some(user), agent) => {
                let mut ids = self.memory_ids_for_user(user);
                if let Some(agent) = agent {
                    let theirs: HashSet<MemoryId> =
                        self.memory_ids_for_agent(agent).into_iter().collect();
                    ids.retain(|id| theirs.contains(id));
                }
                ids
            }
            (None, Some(agent)) => self.memory_ids_for_agent(agent),
            (None, None) => {
                return Err(MenteError::Query(
                    "name the user or the agent whose memories to erase".into(),
                ));
            }
        };
        requested.retain(|id| self.page_of(*id).is_some());
        requested.sort_unstable();
        info!(memories = requested.len(), "erasing an owner");
        let done = if requested.is_empty() {
            ErasedSet {
                erased: Vec::new(),
                ancestors_kept: Vec::new(),
                profiles_to_review: Vec::new(),
                steps: ScrubSteps::default(),
                verification: None,
            }
        } else {
            self.erase_roots(&requested, "an owner", &opts)?
        };
        Ok(OwnerErasureReceipt {
            agent_id,
            user_id,
            requested,
            erased: done.erased,
            ancestors_kept: done.ancestors_kept,
            profiles_to_review: done.profiles_to_review,
            erased_at_us: now_us(),
            steps: done.steps,
            verification: done.verification,
        })
    }

    /// The erase itself, for one or more requested memories that all exist.
    /// The caller holds `erase_serial`. `label` names the request in errors.
    fn erase_roots(
        &self,
        roots: &[MemoryId],
        label: &str,
        opts: &EraseOptions,
    ) -> MenteResult<ErasedSet> {
        let opts = opts.clone();
        let plan = self.erase_plan(roots, label, &opts)?;

        // Old inodes of files about to be replaced, captured before any of
        // them is rewritten.
        let replaced = if opts.zero_replaced_files {
            ReplacedFiles::capture(&self.path)
        } else {
            ReplacedFiles::default()
        };

        let mut steps = ScrubSteps::default();
        let nodes: Vec<&MemoryNode> = plan.nodes.values().collect();

        // Caches first, and their snapshots written now: they are derived,
        // so a crash from here on loses nothing, and the text they hold
        // (which recovery could not match without the content) is gone
        // before the records are.
        steps.cache_entries_dropped = self.drop_cached_text(&nodes, &opts);
        self.save_cognitive_snapshots();

        // From here a crash leaves records half erased. The marker makes the
        // next open finish the scrub (see `finish_pending_erase`).
        let finish = PendingErase {
            scrub_free_space: opts.scrub_free_space,
            remove_legacy_copies: opts.remove_legacy_copies,
        };
        finish.write(&self.path)?;

        let erasing: HashSet<MemoryId> = plan.order.iter().map(|(m, _)| *m).collect();
        let mut erased = Vec::with_capacity(plan.order.len());
        let mut owners = HashSet::new();
        // Derived memories first, the requested one last: a crash part way
        // leaves the requested memory in place, so erasing it again finds and
        // finishes the rest of the cascade.
        for (mid, reason) in plan.order.iter().rev() {
            let Some(node) = plan.nodes.get(mid) else {
                // A graph node with no stored memory: only the graph holds it.
                self.graph.remove_memory(*mid);
                continue;
            };
            steps.index_vectors_scrubbed += self.erase_one(node, &erasing)?;
            steps.records_zeroed += 1;
            owners.insert((node.user_id, node.agent_id));
            erased.push(ErasedMemory {
                id: *mid,
                reason: *reason,
                content_sha256: sha256_hex(node.content.as_bytes()),
                embedding_sha256: (!node.embedding.is_empty())
                    .then(|| sha256_hex(&embedding_bytes(&node.embedding))),
            });
        }
        erased.reverse();
        if opts.fault_after_records {
            return Err(MenteError::Storage(
                "erase stopped after the records (fault injected)".into(),
            ));
        }

        let finished = self.finish_erase(&finish)?;
        steps.free_space_bytes_zeroed = finished.free_space_bytes_zeroed;
        steps.wal_scrubbed = true;
        steps.snapshots_rewritten = true;
        steps.legacy_files_removed = finished.legacy_files_removed;
        if let Some(OnRemoved(call)) = &opts.on_removed {
            call();
        }
        steps.replaced_files_zeroed = replaced.zero_replaced();

        // From the tag index, not a scan of every memory.
        let profiles_to_review = self
            .memory_ids_with_tag("user_profile")
            .into_iter()
            .filter_map(|pid| self.get_memory(pid).ok())
            .filter(|p| owners.contains(&(p.user_id, p.agent_id)))
            .map(|p| p.id)
            .collect();

        let verification = opts
            .verify
            .then(|| scan_directory(&self.path, &nodes, &self.situations_kept(&nodes), &opts));
        if let Some(v) = &verification
            && v.residual_found
        {
            warn!(
                label,
                hits = v.hits.len(),
                "erase verification found residual bytes"
            );
        }
        Ok(ErasedSet {
            erased,
            ancestors_kept: plan.ancestors_kept,
            profiles_to_review,
            steps,
            verification,
        })
    }

    /// Decide what to erase, before anything changes. Reads the graph under
    /// its read lock only (never with the page map held), then loads each
    /// memory.
    fn erase_plan(
        &self,
        roots: &[MemoryId],
        label: &str,
        opts: &EraseOptions,
    ) -> MenteResult<ErasePlan> {
        let mut order: Vec<(MemoryId, EraseReason)> = Vec::with_capacity(roots.len());
        let mut chosen: HashSet<MemoryId> = HashSet::with_capacity(roots.len());
        for r in roots {
            if chosen.insert(*r) {
                order.push((*r, EraseReason::Requested));
            }
        }
        let mut ancestors: Vec<MemoryId> = Vec::new();
        {
            let graph = self.graph.graph();
            let derived_from = |m: MemoryId| -> Vec<MemoryId> {
                graph
                    .outgoing(m)
                    .into_iter()
                    .filter(|(_, e)| e.edge_type == EdgeType::Derived)
                    .map(|(t, _)| t)
                    .collect()
            };
            let derived_into = |m: MemoryId| -> Vec<MemoryId> {
                graph
                    .incoming(m)
                    .into_iter()
                    .filter(|(_, e)| e.edge_type == EdgeType::Derived)
                    .map(|(s, _)| s)
                    .collect()
            };

            // Ancestors: only up from the requested memories, never up from
            // the descendants the cascade pulls in (an entity node's other
            // members are not this memory's sources). A requested memory is
            // never its sibling's ancestor here.
            let mut seen: HashSet<MemoryId> = chosen.clone();
            for r in roots {
                for a in bfs(*r, &derived_from) {
                    if seen.insert(a) {
                        ancestors.push(a);
                    }
                }
            }
            if opts.include_sources {
                for a in &ancestors {
                    if chosen.insert(*a) {
                        order.push((*a, EraseReason::Source));
                    }
                }
            }
            // A turn is stored as two memories and removed as one.
            for (m, reason) in order.clone() {
                if let Some(other) = self.other_half(m)
                    && chosen.insert(other)
                {
                    order.push((other, reason));
                }
            }
            let roots: Vec<MemoryId> = order.iter().map(|(m, _)| *m).collect();
            for r in roots {
                for d in bfs(r, &derived_into) {
                    if chosen.insert(d) {
                        order.push((d, EraseReason::Derived));
                    }
                }
            }
            if order.len() > opts.max_cascade {
                return Err(MenteError::CapacityExceeded(format!(
                    "erase of {label} would remove {} memories (max_cascade {})",
                    order.len(),
                    opts.max_cascade
                )));
            }
        }

        let mut nodes: HashMap<MemoryId, MemoryNode> = HashMap::new();
        for (m, _) in &order {
            if let Ok(n) = self.get_memory(*m) {
                nodes.insert(*m, n);
            }
        }

        // An ancestor with byte identical content is the same content, not
        // a source of it (exact dedup links the keeper to the duplicate it
        // absorbed): erase it and its descendants too.
        let mut ancestors_kept = Vec::new();
        let hashes: HashSet<String> = nodes
            .values()
            .map(|n| sha256_hex(n.content.as_bytes()))
            .collect();
        for a in ancestors {
            if chosen.contains(&a) {
                continue;
            }
            match self.get_memory(a) {
                Ok(n) if hashes.contains(&sha256_hex(n.content.as_bytes())) => {
                    chosen.insert(a);
                    order.push((a, EraseReason::Identical));
                    let more = {
                        let graph = self.graph.graph();
                        bfs(a, &|m| {
                            graph
                                .incoming(m)
                                .into_iter()
                                .filter(|(_, e)| e.edge_type == EdgeType::Derived)
                                .map(|(s, _)| s)
                                .collect()
                        })
                    };
                    nodes.insert(a, n);
                    for d in more {
                        if chosen.insert(d) {
                            order.push((d, EraseReason::Derived));
                            if let Ok(dn) = self.get_memory(d) {
                                nodes.insert(d, dn);
                            }
                        }
                    }
                }
                Ok(_) => ancestors_kept.push(a),
                Err(_) => {}
            }
        }
        if order.len() > opts.max_cascade {
            return Err(MenteError::CapacityExceeded(format!(
                "erase of {label} would remove {} memories (max_cascade {})",
                order.len(),
                opts.max_cascade
            )));
        }
        Ok(ErasePlan {
            order,
            nodes,
            ancestors_kept,
        })
    }

    /// The situations of erased memories that a memory still stored has too.
    /// They are found on disk, rightly.
    fn situations_kept(&self, nodes: &[&MemoryNode]) -> HashSet<String> {
        let mut kept = HashSet::new();
        for n in nodes {
            let vectors = n.situation_vectors.iter().flat_map(|v| v.vectors());
            for (text, vector) in n.situations.iter().zip(vectors) {
                let (near, _) = self.index.situations_near(&vector, 8, Default::default());
                let holds = |id: MemoryId| {
                    self.get_memory(id)
                        .is_ok_and(|other| other.situations.contains(text))
                };
                if near.into_iter().any(|(id, _)| holds(id)) {
                    kept.insert(text.clone());
                }
            }
        }
        kept
    }

    /// Remove one memory everywhere [`Self::forget`] does, zeroing its
    /// record and its index vectors. Returns the HNSW nodes scrubbed. Same
    /// lock order as forget: each subsystem's lock is taken alone.
    fn erase_one(&self, node: &MemoryNode, erasing: &HashSet<MemoryId>) -> MenteResult<usize> {
        let id = node.id;
        self.unlink_from_partners(node, erasing)?;
        let scrubbed = self.index.erase_memory(id, node, erasing);
        self.drop_session_line(node);
        if self
            .scope_counts_ready
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.scope_counts
                .write()
                .apply(node, -1, &self.cognitive_config.hidden_count_tags);
        }
        if let Some(page_id) = self.page_of(id) {
            self.storage.erase_memory(page_id)?;
        }
        self.note_write(id);
        self.pending_access.lock().remove(&id);
        self.graph.remove_memory(id);
        self.page_map.write().remove(&id);
        Ok(scrubbed)
    }

    /// Drop cached entries built from the erased memories: by id where the
    /// cache records one, by text overlap where it does not.
    fn drop_cached_text(&self, nodes: &[&MemoryNode], opts: &EraseOptions) -> usize {
        let ids: HashSet<MemoryId> = nodes.iter().map(|n| n.id).collect();
        let min = opts.text_match_min_bytes;
        let from_erased = |text: &str| nodes.iter().any(|n| text_matches(text, &n.content, min));
        let mut dropped = self.speculative.write().remove_where(|e| {
            e.memory_ids.iter().any(|m| ids.contains(m)) || from_erased(&e.context_text)
        });
        dropped += self
            .pain
            .write()
            .remove_where(|s| ids.contains(&s.memory_id) || from_erased(&s.description));
        {
            let mut forget = |trajectory: &mut TrajectoryTracker| {
                dropped += trajectory.remove_turns_where(|t| {
                    from_erased(&t.topic_summary) || t.open_questions.iter().any(|q| from_erased(q))
                });
                dropped += trajectory.transitions.remove_topics(from_erased);
            };
            forget(&mut self.trajectory.write());
            self.owned_trajectories
                .write()
                .values_mut()
                .for_each(forget);
        }
        dropped += self
            .phantom
            .write()
            .remove_where(|p| from_erased(&p.gap_description) || from_erased(&p.source_reference));
        dropped
    }

    /// The scrub steps that follow the records: free space, WAL, snapshots,
    /// legacy copies, then the pending marker goes. Run by [`Self::erase`]
    /// and by open after a crash interrupted one.
    fn finish_erase(&self, finish: &PendingErase) -> MenteResult<FinishedErase> {
        let mut done = FinishedErase::default();
        if finish.scrub_free_space {
            done.free_space_bytes_zeroed = Some(self.storage.scrub_free_space()?);
        } else {
            self.storage.checkpoint_scrubbed()?;
        }
        // The graph edge log is zeroed before it is truncated.
        self.graph.save_scrubbed(&self.path.join("graph"))?;
        self.write_snapshots()?;
        if finish.remove_legacy_copies {
            done.legacy_files_removed = remove_legacy_copies(&self.path)?;
        }
        PendingErase::clear(&self.path)?;
        Ok(done)
    }

    /// Finish an erase a crash interrupted after its first record went.
    /// Open already scrubbed the orphaned index entries; this drops cache
    /// entries built from memories that no longer exist and runs the rest
    /// of the scrub.
    pub(crate) fn finish_pending_erase(&self) -> MenteResult<()> {
        let Some(finish) = PendingErase::read(&self.path) else {
            return Ok(());
        };
        warn!("finishing an erase that a crash interrupted");
        let dropped = {
            let pm = self.page_map.read();
            self.speculative
                .write()
                .remove_where(|e| e.memory_ids.iter().any(|m| !pm.contains_key(m)))
        };
        let orphans: Vec<MemoryId> = {
            let graph = self.graph.graph();
            let pm = self.page_map.read();
            graph
                .node_ids()
                .iter()
                .copied()
                .filter(|id| !pm.contains_key(id))
                .collect()
        };
        for id in &orphans {
            self.graph.remove_memory(*id);
        }
        self.save_cognitive_snapshots();
        self.finish_erase(&finish)?;
        info!(
            dropped,
            orphans = orphans.len(),
            "interrupted erase finished"
        );
        Ok(())
    }
}

/// What the rest of an erase must do, persisted while records are being
/// erased. Holds options only, never ids or content.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PendingErase {
    scrub_free_space: bool,
    remove_legacy_copies: bool,
}

const PENDING_FILE: &str = "erase.pending";

/// Whether `dir` holds an erase a crash interrupted.
pub(crate) fn pending(dir: &Path) -> bool {
    dir.join(PENDING_FILE).exists()
}

impl PendingErase {
    /// Write the marker atomically and durably (temp file, fsync, rename,
    /// directory fsync), before the first record is erased.
    fn write(&self, dir: &Path) -> MenteResult<()> {
        use std::io::Write;
        let bytes =
            serde_json::to_vec(self).map_err(|e| MenteError::Serialization(e.to_string()))?;
        let tmp = dir.join(format!("{PENDING_FILE}.tmp"));
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, dir.join(PENDING_FILE))?;
        sync_dir(dir);
        Ok(())
    }

    /// The marker, or None when there is none. An unreadable marker still
    /// means an erase was interrupted: finish it with every step.
    fn read(dir: &Path) -> Option<Self> {
        let bytes = std::fs::read(dir.join(PENDING_FILE)).ok()?;
        Some(serde_json::from_slice(&bytes).unwrap_or(Self {
            scrub_free_space: true,
            remove_legacy_copies: true,
        }))
    }

    fn clear(dir: &Path) -> MenteResult<()> {
        match std::fs::remove_file(dir.join(PENDING_FILE)) {
            Ok(()) => {
                sync_dir(dir);
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}

/// What [`MenteDb::finish_erase`] did, for the receipt.
#[derive(Default)]
struct FinishedErase {
    free_space_bytes_zeroed: Option<u64>,
    legacy_files_removed: Vec<String>,
}

/// Fsync a directory so a rename or removal in it is durable (best effort).
fn sync_dir(dir: &Path) {
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
}

/// The memories an erase removes, in the order it removes them.
struct ErasePlan {
    order: Vec<(MemoryId, EraseReason)>,
    nodes: HashMap<MemoryId, MemoryNode>,
    ancestors_kept: Vec<MemoryId>,
}

/// Every node reachable from `start` through `next`, excluding `start`.
fn bfs(start: MemoryId, next: &dyn Fn(MemoryId) -> Vec<MemoryId>) -> Vec<MemoryId> {
    let mut seen = HashSet::from([start]);
    let mut out = Vec::new();
    let mut queue = VecDeque::from([start]);
    while let Some(m) = queue.pop_front() {
        for n in next(m) {
            if seen.insert(n) {
                out.push(n);
                queue.push_back(n);
            }
        }
    }
    out
}

/// Every regular file under `dir`, recursively, as (relative name, path).
fn walk(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(p),
                Ok(t) if t.is_file() => {
                    let rel = p
                        .strip_prefix(dir)
                        .unwrap_or(&p)
                        .to_string_lossy()
                        .into_owned();
                    out.push((rel, p));
                }
                _ => {}
            }
        }
    }
    out.sort();
    out
}

/// Open handles on the files an erase may replace, so their old inodes can
/// be zeroed once replaced. The record file and WAL are scrubbed by storage
/// itself and the lock file holds nothing.
#[derive(Default)]
struct ReplacedFiles {
    #[cfg(unix)]
    open: Vec<(PathBuf, std::fs::File, u64)>,
}

impl ReplacedFiles {
    #[cfg(unix)]
    fn capture(dir: &Path) -> Self {
        use std::os::unix::fs::MetadataExt;
        let skip = [DATA_FILE, WAL_FILE, "LOCK"];
        let open = walk(dir)
            .into_iter()
            // Legacy copies are zeroed where they are deleted.
            .filter(|(rel, _)| !skip.contains(&rel.as_str()) && !rel.ends_with(LEGACY_KEPT_SUFFIX))
            .filter_map(|(_, p)| {
                let f = std::fs::OpenOptions::new().write(true).open(&p).ok()?;
                let ino = f.metadata().ok()?.ino();
                Some((p, f, ino))
            })
            .collect();
        Self { open }
    }

    #[cfg(not(unix))]
    fn capture(_dir: &Path) -> Self {
        Self::default()
    }

    /// Zero every captured file that a rename replaced and nothing else
    /// links to; returns how many.
    #[cfg(unix)]
    fn zero_replaced(self) -> usize {
        use std::os::unix::fs::MetadataExt;
        let (mut zeroed, mut bytes) = (0, 0);
        for (path, file, ino) in self.open {
            let still_named = std::fs::metadata(&path).is_ok_and(|m| m.ino() == ino);
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if still_named || meta.nlink() > 0 {
                continue;
            }
            if zero_file(&file, meta.len()).is_ok() {
                zeroed += 1;
                bytes += meta.len();
            }
        }
        info!(files = zeroed, bytes, "overwrote the replaced files");
        zeroed
    }

    #[cfg(not(unix))]
    fn zero_replaced(self) -> usize {
        0
    }
}

/// Pieces of a file read or written at the same time. On a network file
/// system each one waits for an answer, so one after the other is slow.
const SIDE_BY_SIDE: u64 = 8;

/// Run `piece` for every `size` bytes of a file `len` long, several at a time,
/// with the offset of each. The first error ends it.
fn in_pieces(
    len: u64,
    size: u64,
    piece: impl Fn(u64) -> std::io::Result<()> + Sync,
) -> std::io::Result<()> {
    let next = AtomicU64::new(0);
    let work = || {
        loop {
            let at = next.fetch_add(size, Ordering::Relaxed);
            if at >= len {
                return Ok(());
            }
            if let Err(e) = piece(at) {
                next.store(len, Ordering::Relaxed);
                return Err(e);
            }
        }
    };
    let workers = len.div_ceil(size).min(SIDE_BY_SIDE);
    if workers <= 1 {
        return work();
    }
    std::thread::scope(|s| {
        let running: Vec<_> = (0..workers).map(|_| s.spawn(work)).collect();
        running
            .into_iter()
            .try_for_each(|w| w.join().expect("a piece does not panic"))
    })
}

#[cfg(unix)]
fn write_at(file: &std::fs::File, bytes: &[u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, at)
}

#[cfg(windows)]
fn write_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, bytes, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        at += n as u64;
    }
    Ok(())
}

/// Overwrite `len` bytes of `file` from the start with zeros and fsync.
fn zero_file(file: &std::fs::File, len: u64) -> std::io::Result<()> {
    const PIECE: u64 = 1 << 20;
    let zeros = vec![0u8; len.min(PIECE) as usize];
    in_pieces(len, PIECE, |at| {
        write_at(file, &zeros[..(len - at).min(PIECE) as usize], at)
    })?;
    file.sync_data()
}

/// Overwrite and delete the `.v1` files a format migration kept; returns
/// their names. A file with another hard link is only unlinked.
fn remove_legacy_copies(dir: &Path) -> MenteResult<Vec<String>> {
    let mut removed = Vec::new();
    for base in [LEGACY_PAGE_FILE, LEGACY_WAL_FILE, LEGACY_MAP_FILE] {
        let name = format!("{base}{LEGACY_KEPT_SUFFIX}");
        let p = dir.join(&name);
        let Ok(meta) = std::fs::metadata(&p) else {
            continue;
        };
        #[cfg(unix)]
        let shared = {
            use std::os::unix::fs::MetadataExt;
            meta.nlink() > 1
        };
        #[cfg(not(unix))]
        let shared = false;
        if !shared {
            let f = std::fs::OpenOptions::new().write(true).open(&p)?;
            zero_file(&f, meta.len())?;
        }
        std::fs::remove_file(&p)?;
        removed.push(name);
    }
    if !removed.is_empty() {
        sync_dir(dir);
        info!(?removed, "removed legacy copies");
    }
    Ok(removed)
}

/// One byte pattern the scan looks for.
struct Needle {
    memory: MemoryId,
    kind: &'static str,
    finder: memchr::memmem::Finder<'static>,
}

/// The texts a memory has besides its content, with the vectors it has besides
/// its own, as the record and as the index hold them. Situations in `kept`
/// are left out.
fn parts(n: &MemoryNode, kept: &HashSet<String>) -> (Vec<String>, Vec<(String, Vec<f32>)>) {
    let pairs = |p: &mentedb_core::Passages| -> Vec<(String, Vec<f32>)> {
        p.packed().iter().cloned().zip(p.vectors()).collect()
    };
    let mut vectors: Vec<_> = n.passages.iter().flat_map(pairs).collect();
    let own = n.situation_vectors.iter().flat_map(pairs);
    let gone = |text: &&String| !kept.contains(*text);
    vectors.extend(
        n.situations
            .iter()
            .zip(own)
            .filter(|(text, _)| gone(text))
            .map(|(_, v)| v),
    );
    (n.situations.iter().filter(gone).cloned().collect(), vectors)
}

/// Scan every file under `dir` for the erased memories' content (as stored
/// raw and as JSON escapes it) and embedding bytes. WAL files are also read
/// entry by entry, since their payloads are compressed.
fn scan_directory(
    dir: &Path,
    nodes: &[&MemoryNode],
    kept: &HashSet<String>,
    opts: &EraseOptions,
) -> Verification {
    let mut v = Verification::default();
    let mut needles = Vec::new();
    for n in nodes {
        if n.content.len() >= opts.verify_min_content_bytes {
            let raw = n.content.as_bytes().to_vec();
            let escaped = serde_json::to_string(&n.content)
                .map(|s| s.as_bytes()[1..s.len() - 1].to_vec())
                .unwrap_or_default();
            if !escaped.is_empty() && escaped != raw {
                needles.push(Needle {
                    memory: n.id,
                    kind: "content",
                    finder: memchr::memmem::Finder::new(&escaped).into_owned(),
                });
            }
            needles.push(Needle {
                memory: n.id,
                kind: "content",
                finder: memchr::memmem::Finder::new(&raw).into_owned(),
            });
        } else {
            v.content_not_checked.push(n.id);
        }
        for bytes in embedding_forms(&n.embedding) {
            needles.push(Needle {
                memory: n.id,
                kind: "embedding",
                finder: memchr::memmem::Finder::new(&bytes).into_owned(),
            });
        }
    }
    for n in nodes {
        let (texts, vectors) = parts(n, kept);
        for text in &texts {
            if text.len() < opts.verify_min_content_bytes {
                continue;
            }
            let escaped = serde_json::to_string(text).unwrap_or_default();
            for form in [text.as_bytes(), escaped.trim_matches('"').as_bytes()] {
                needles.push(Needle {
                    memory: n.id,
                    kind: "content",
                    finder: memchr::memmem::Finder::new(form).into_owned(),
                });
            }
        }
        for (packed, _) in &vectors {
            needles.push(Needle {
                memory: n.id,
                kind: "embedding",
                finder: memchr::memmem::Finder::new(packed.as_bytes()).into_owned(),
            });
        }
        // The same vectors as the index holds them.
        for bytes in vectors.iter().flat_map(|(_, v)| embedding_forms(v)) {
            needles.push(Needle {
                memory: n.id,
                kind: "embedding",
                finder: memchr::memmem::Finder::new(&bytes).into_owned(),
            });
        }
    }
    let overlap = needles
        .iter()
        .map(|n| n.finder.needle().len())
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    let mut hits: HashSet<(String, MemoryId, &'static str)> = HashSet::new();
    // Passages an earlier edit replaced are no longer in the memory, so no
    // pattern exists for them. Their file is checked by its structure: it may
    // hold no vector that belongs to no memory.
    for name in ["passages.bin", mentedb_index::manager::SITUATIONS_FILE] {
        let file = dir.join("indexes").join(name);
        if mentedb_index::passages::PassageIndex::leftovers(&file) > 0 {
            for n in nodes {
                hits.insert((format!("indexes/{name}"), n.id, "unowned passage vectors"));
            }
        }
    }
    for (rel, path) in walk(dir) {
        if rel == "LOCK" {
            continue;
        }
        match scan_file(&path, &needles, overlap, opts.verify_chunk_bytes) {
            Ok((bytes, found)) => {
                v.files_scanned += 1;
                v.bytes_scanned += bytes;
                for i in found {
                    hits.insert((rel.clone(), needles[i].memory, needles[i].kind));
                }
            }
            Err(_) => v.unreadable.push(rel.clone()),
        }
        let is_wal = rel.ends_with(".wal") || rel.starts_with(LEGACY_WAL_FILE);
        if is_wal && let Ok(entries) = mentedb_storage::Wal::read_entries(&path) {
            for e in entries {
                for (i, n) in needles.iter().enumerate() {
                    if n.finder.find(&e.data).is_some() {
                        hits.insert((rel.clone(), needles[i].memory, needles[i].kind));
                    }
                }
            }
        }
    }
    let mut hits: Vec<ResidualHit> = hits
        .into_iter()
        .map(|(file, memory, kind)| ResidualHit {
            file,
            memory,
            kind: kind.to_string(),
        })
        .collect();
    hits.sort_by(|a, b| (&a.file, a.memory, &a.kind).cmp(&(&b.file, b.memory, &b.kind)));
    v.residual_found = !hits.is_empty();
    v.hits = hits;
    v
}

/// Indexes of the needles found in the file, and the bytes read. Each piece
/// is read `overlap` bytes further than it is long, so a match across two of
/// them is still seen.
fn scan_file(
    path: &Path,
    needles: &[Needle],
    overlap: usize,
    chunk: usize,
) -> std::io::Result<(u64, HashSet<usize>)> {
    use std::io::{Read, Seek, SeekFrom};
    let len = std::fs::metadata(path)?.len();
    let size = chunk.max(1) as u64;
    let total = AtomicU64::new(0);
    let found = parking_lot::Mutex::new(HashSet::new());
    in_pieces(len, size, |at| {
        let mut f = std::fs::File::open(path)?;
        f.seek(SeekFrom::Start(at))?;
        let mut buf = Vec::new();
        f.take(size + overlap as u64).read_to_end(&mut buf)?;
        total.fetch_add((buf.len() as u64).min(size), Ordering::Relaxed);
        for (i, needle) in needles.iter().enumerate() {
            if !found.lock().contains(&i) && needle.finder.find(&buf).is_some() {
                found.lock().insert(i);
            }
        }
        Ok(())
    })?;
    Ok((total.into_inner(), found.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_of_a_file_is_overwritten_and_a_match_across_pieces_is_seen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old");
        // Longer than all the pieces worked on at once, and not a multiple.
        let len = 11 * (1 << 20) + 17;
        let mut bytes = vec![7u8; len];
        let word = b"across the edge";
        let edge = 3 * (1 << 20);
        bytes[edge - 5..edge - 5 + word.len()].copy_from_slice(word);
        bytes[len - 4..].copy_from_slice(b"last");
        std::fs::write(&path, &bytes).unwrap();
        let needle = |text: &[u8]| Needle {
            memory: MemoryId::new(),
            kind: "content",
            finder: memchr::memmem::Finder::new(text).into_owned(),
        };
        let needles = [needle(word), needle(b"last"), needle(b"not there")];
        let (read, found) = scan_file(&path, &needles, word.len() - 1, 1 << 20).unwrap();
        assert_eq!(read, len as u64);
        assert_eq!(found, HashSet::from([0, 1]));

        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        zero_file(&file, len as u64).unwrap();
        let after = std::fs::read(&path).unwrap();
        assert_eq!(after.len(), len);
        assert!(after.iter().all(|b| *b == 0));
    }

    #[test]
    fn an_error_in_one_piece_is_not_lost() {
        let failed = in_pieces(100, 10, |at| match at {
            40 => Err(std::io::ErrorKind::Other.into()),
            _ => Ok(()),
        });
        assert!(failed.is_err());
        assert!(in_pieces(0, 10, |_| Err(std::io::ErrorKind::Other.into())).is_ok());
    }
}
