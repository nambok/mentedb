//! MenteDB Core: fundamental types for the mind database.
//!
//! This crate defines the shared data model used by all MenteDB subsystems:
//!
//! - [`MemoryNode`]: The atomic unit of knowledge with embeddings, metadata, and tags
//! - [`Provenance`]: Where a memory came from, recorded once at write time
//! - [`Intention`]: Something to do later, and what has become of it
//! - [`MemoryEdge`]: Typed, weighted relationships between memories
//! - [`MemoryTier`]: Cognitive inspired storage hierarchy
//! - [`MenteError`]: Unified error type for the workspace
//! - [`MenteConfig`]: Top level configuration
//! - [`Agent`] and [`MemorySpace`]: Multi tenant isolation primitives
//! - [`EventBus`]: Publish/subscribe event system
//! - [`Version`] and [`VersionStore`]: MVCC versioning for conflict detection

pub mod agent;
/// What happened to a memory after it was stored.
pub mod change;
pub mod config;
pub mod conflict;
pub mod edge;
pub mod error;
pub mod event;
/// What must not come back.
pub mod forgotten;
pub mod intention;
pub mod limits;
pub mod memory;
pub mod metrics;
pub mod mvcc;
/// Names that changed.
pub mod names;
pub mod passages;
pub mod provenance;
pub mod space;
pub mod text;
pub mod tier;
pub mod types;
pub mod use_links;

pub use agent::{Agent, AgentRegistry};
pub use change::{Change, ChangeKind, ChangedBy};
pub use config::MenteConfig;
pub use conflict::{Conflict, ConflictResolver, ConflictVersion, Resolution};
pub use edge::MemoryEdge;
pub use error::MenteError;
pub use event::{EventBus, MenteEvent};
pub use forgotten::Forgotten;
pub use intention::{Intention, IntentionChange, IntentionState};
pub use limits::{ResourceLimits, ResourceTracker};
pub use memory::MemoryNode;
pub use metrics::Metrics;
pub use mvcc::{Version, VersionStore};
pub use passages::Passages;
pub use provenance::{Provenance, SourceKind, Speaker, Status};
pub use space::{MemorySpace, Permission, SpaceManager};
pub use tier::MemoryTier;
pub use use_links::{UseLinks, UsePartner};
