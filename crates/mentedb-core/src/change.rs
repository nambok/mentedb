//! What happened to a memory after it was stored.
//!
//! [`Provenance`](crate::provenance::Provenance) says where a memory came
//! from. A [`Change`] says what became of it: that it was replaced, merged,
//! ended or edited, when, by whom, and which other memory took part. It holds
//! ids and names, never text, so erasing a memory leaves nothing of it in the
//! changes of another.

use serde::{Deserialize, Serialize};

use crate::provenance::by_name;
use crate::types::{MemoryId, Timestamp};

/// Changes kept for one memory. Past it the oldest are dropped.
pub const MAX_CHANGES: usize = 32;

/// What happened.
///
/// Stored as a lowercase string; a name from a later release is kept.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum ChangeKind {
    /// Another memory took its place.
    Replaced,
    /// It says the same as another memory, or was summed up in one, and that
    /// one is recalled instead.
    Merged,
    /// It took in another memory that said the same, which is gone.
    Absorbed,
    /// It stopped being true, with nothing in its place.
    Ended,
    /// It is true again.
    Reopened,
    /// Its text was changed.
    Edited,
    /// A name from a later release.
    Unknown(String),
}

/// Who made a change.
///
/// Stored as a lowercase string; a name from a later release is kept.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum ChangedBy {
    /// Somebody asked for it through the API, a tool or the library.
    Request,
    /// The engine, by its own rules: an exact copy, a correction.
    Engine,
    /// A language model that read both memories.
    Model,
    /// A name from a later release.
    Unknown(String),
}

by_name!(ChangeKind: Replaced = "replaced", Merged = "merged", Absorbed = "absorbed",
    Ended = "ended", Reopened = "reopened", Edited = "edited");
by_name!(ChangedBy: Request = "request", Engine = "engine", Model = "model");

/// One thing that happened to a memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    /// When, microseconds since the Unix epoch.
    pub at: Timestamp,
    pub what: ChangeKind,
    pub by: ChangedBy,
    /// The other memory: the one that replaced this one, or the one it was
    /// merged with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other: Option<MemoryId>,
}
