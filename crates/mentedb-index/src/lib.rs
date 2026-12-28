//! MenteDB Index: high performance index structures for memory retrieval.
//!
//! This crate provides:
//! - HNSW vector index for approximate nearest neighbor search
//! - BM25 full-text index for keyword-based retrieval
//! - Roaring bitmap indexes for tag and attribute filtering
//! - Temporal index for timestamp range queries
//! - Salience index for top-k retrieval by importance
//! - Composite index manager for hybrid search

/// Roaring bitmap indexes for tag and attribute filtering.
pub mod bitmap;
/// BM25 full-text index for keyword-based memory retrieval.
pub mod bm25;
/// HNSW vector index for approximate nearest neighbor search.
pub mod hnsw;
/// Composite index manager for hybrid search across all index types.
pub mod manager;
/// Owners of memories and totals per owner.
pub mod owners;
/// Extra vectors for the parts of long memories.
pub mod passages;
/// Salience index for top k retrieval by importance score.
pub mod salience;
/// Small statistical helpers for ranking.
pub mod stats;
/// Temporal index for timestamp range queries.
pub mod temporal;

mod atomic;
mod packed;
pub(crate) use atomic::{Hashing, Written, read_bincode, write_atomic};
pub use packed::as_kept;

pub use bitmap::BitmapIndex;
pub use bm25::{Bm25Index, KeywordEvidence};
pub use hnsw::{DistanceMetric, HnswIndex};
pub use manager::{
    FusionConfig, IndexManager, IndexManagerConfig, RankScale, RankedHit, RankedSearch,
    SimilaritySpread,
};
pub use passages::PassageIndex;
pub use salience::SalienceIndex;
pub use temporal::TemporalIndex;
