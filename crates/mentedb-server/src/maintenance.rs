//! Built-in maintenance sweep for self-hosted deployments.
//!
//! Runs the rule-based "overnight" jobs that keep memory healthy: consolidate
//! near-duplicates, decay salience, forget cold memories, and evict the stale
//! speculative cache. A self-hoster gets the same upkeep the cloud worker
//! provides, either automatically on a timer (`--maintenance-interval-hours`)
//! or one-shot via the `maintenance` subcommand for external cron, without
//! writing any code. Per-turn fact extraction is handled separately by
//! `--auto-extract`.

use std::sync::Arc;
use std::time::Duration;

use mentedb::MenteDb;
use mentedb::consolidation::archival::ArchivalDecision;
use mentedb_extraction::{ExtractionConfig, ExtractionLlmJudge, HttpExtractionProvider};
use tracing::{info, warn};

/// Minimum cluster size for consolidation.
pub(crate) const MIN_CLUSTER_SIZE: usize = 2;
/// Recent trajectory topics to canonicalize per sweep. The learned topic cache
/// makes already-labeled topics free, so this only spends LLM calls on new ones.
const CANONICALIZE_LIMIT: usize = 32;
/// Cap on LLM conflict checks per sweep. Pairs that already carry a conflict edge
/// are skipped, so this only spends calls on unjudged high-similarity pairs.
const CONFLICT_CHECK_LIMIT: usize = 32;
/// Cosine similarity threshold for grouping memories to consolidate.
pub(crate) const SIMILARITY_THRESHOLD: f32 = 0.85;
/// Speculative cache entries older than this (24h) are evicted.
const CACHE_MAX_AGE_US: u64 = 24 * 3600 * 1_000_000;
/// Cap on deletions per sweep, so a single run can never mass-delete.
pub(crate) const MAX_FORGETS_PER_SWEEP: usize = 500;

/// What one maintenance sweep did.
#[derive(Debug, Default)]
pub struct MaintenanceReport {
    pub consolidated: usize,
    pub decayed: usize,
    pub forgotten: usize,
}

/// Run one maintenance sweep synchronously. Each job is best-effort: a failure
/// in one is logged and the remaining jobs still run.
pub fn run_sweep(db: &MenteDb) -> MaintenanceReport {
    let mut report = MaintenanceReport::default();

    // 1. Consolidation: merge near-duplicate memories into one richer memory
    //    (sources invalidated and linked, not deleted).
    match db.find_consolidation_candidates(MIN_CLUSTER_SIZE, SIMILARITY_THRESHOLD) {
        Ok(candidates) => {
            for c in candidates {
                if db.consolidate_cluster(&c.memories).is_ok() {
                    report.consolidated += 1;
                }
            }
        }
        Err(e) => warn!("maintenance: consolidation failed: {e}"),
    }

    // 2. Decay: age salience so old, unused memories rank lower over time.
    match db.apply_decay_global() {
        Ok(n) => report.decayed = n,
        Err(e) => warn!("maintenance: decay failed: {e}"),
    }

    // 3. Archival: forget cold memories flagged for deletion (capped per sweep).
    match db.evaluate_archival_global() {
        Ok(decisions) => {
            for (id, decision) in decisions {
                if report.forgotten >= MAX_FORGETS_PER_SWEEP {
                    break;
                }
                if decision == ArchivalDecision::Delete && db.forget(id).is_ok() {
                    report.forgotten += 1;
                }
            }
        }
        Err(e) => warn!("maintenance: archival failed: {e}"),
    }

    // 4. Evict stale speculative pre-assembly cache entries.
    db.evict_stale_speculative(CACHE_MAX_AGE_US);

    // 5. Persist everything to disk.
    if let Err(e) = db.flush() {
        warn!("maintenance: flush failed: {e}");
    }

    report
}

/// Give recent trajectory topics a stable semantic label via the configured
/// LLM, so topic prediction and the speculative cache stop keying on raw
/// message text. No-op when no LLM is configured. Async because the LLM call
/// is; call it outside the sweep's blocking pool.
pub async fn canonicalize_topics(db: &MenteDb, config: &Option<ExtractionConfig>) -> usize {
    let Some(cfg) = config.clone() else {
        return 0;
    };
    // Judging reads stored memories, so it runs on the reader model.
    let provider = match HttpExtractionProvider::new(cfg.reader_config()) {
        Ok(p) => p,
        Err(e) => {
            warn!("maintenance: topic canonicalization skipped, provider build failed: {e}");
            return 0;
        }
    };
    let judge = ExtractionLlmJudge::new(provider);
    let n = db
        .canonicalize_trajectory_topics(judge, CANONICALIZE_LIMIT)
        .await;
    if n > 0 {
        info!(count = n, "maintenance: trajectory topics canonicalized");
    }
    n
}

/// Settle the contradictions earlier releases left open, so that nobody has to
/// choose between two memories by hand.
async fn settle_conflicts<J: mentedb::cognitive::llm::LlmJudge>(db: &MenteDb, judge: J) {
    match db
        .settle_conflicts_with_llm(judge, CONFLICT_CHECK_LIMIT)
        .await
    {
        Ok((0, _)) => {}
        Ok((settled, failed)) => match db.save_rechecked() {
            Ok(()) => info!(settled, failed, "maintenance: contradictions settled"),
            Err(e) => warn!("maintenance: saving settled contradictions failed: {e}"),
        },
        Err(e) => warn!("maintenance: settling contradictions failed: {e}"),
    }
}

/// Changes looked at in one sweep. Each takes two calls and one more for every
/// memory that looks doubtful.
const TRACED_PER_SWEEP: usize = 20;

/// Link what each change touches to it: a plan that needed the old address, for
/// example. Each change is read once.
async fn trace_changes<J: mentedb::cognitive::llm::LlmJudge>(db: &MenteDb, judge: J) {
    let mut changes = db.untraced_changes();
    changes.truncate(TRACED_PER_SWEEP);
    match db.trace_changes_with_llm(&changes, judge).await {
        Ok(done) if done == Default::default() => {}
        Ok(done) => info!(
            changes = done.changes,
            in_doubt = done.in_doubt,
            failed = done.failed,
            "maintenance: changes traced"
        ),
        Err(e) => warn!("maintenance: tracing changes failed: {e}"),
    }
}

/// Find memories that contradict or replace each other via the configured LLM
/// and close the ones that no longer stand.
/// Unlike the old cosine-similarity heuristic (removed for ~0% precision), the
/// judge reads both texts. No-op when no LLM is configured. Async because the
/// LLM calls are; call it outside the sweep's blocking pool.
pub async fn detect_conflicts(db: &MenteDb, config: &Option<ExtractionConfig>) -> usize {
    let Some(cfg) = config.clone() else {
        return 0;
    };
    // Judging reads stored memories, so it runs on the reader model.
    let provider = match HttpExtractionProvider::new(cfg.reader_config()) {
        Ok(p) => p,
        Err(e) => {
            warn!("maintenance: conflict detection skipped, provider build failed: {e}");
            return 0;
        }
    };
    let judge = Arc::new(ExtractionLlmJudge::new(provider));
    settle_conflicts(db, Arc::clone(&judge)).await;
    let candidates = db.memory_ids();
    let params = mentedb::llm_consolidation::ConflictDetectionParams::default();
    let found = db
        .detect_conflicts_with_llm(
            &candidates,
            Arc::clone(&judge),
            &params,
            CONFLICT_CHECK_LIMIT,
        )
        .await;
    trace_changes(db, judge).await;
    match found {
        Ok(n) => {
            if n > 0 {
                info!(count = n, "maintenance: conflicts detected");
            }
            n
        }
        Err(e) => {
            warn!("maintenance: conflict detection failed: {e}");
            0
        }
    }
}

/// Spawn a background task that runs a sweep every `interval_hours`. A value of
/// 0 disables the scheduler (run the `maintenance` subcommand from cron instead).
/// When an LLM is configured, each cycle also canonicalizes recent topics.
pub fn spawn_scheduler(
    databases: Arc<crate::databases::Databases>,
    interval_hours: u64,
    extraction_config: Option<ExtractionConfig>,
) {
    if interval_hours == 0 {
        info!("maintenance scheduler disabled (--maintenance-interval-hours 0)");
        return;
    }
    info!("maintenance scheduler enabled: sweep every {interval_hours}h");
    tokio::spawn(async move {
        let interval = Duration::from_secs(interval_hours * 3600);
        loop {
            tokio::time::sleep(interval).await;
            // Every open database; idle ones closed by the registry are swept
            // the next time they are open at sweep time.
            for (name, db) in databases.open_handles() {
                let db_sweep = Arc::clone(&db);
                match tokio::task::spawn_blocking(move || run_sweep(&db_sweep)).await {
                    Ok(r) => info!(
                        db = %name,
                        consolidated = r.consolidated,
                        decayed = r.decayed,
                        forgotten = r.forgotten,
                        "maintenance sweep complete"
                    ),
                    Err(e) => warn!(db = %name, "maintenance sweep task panicked: {e}"),
                }
                canonicalize_topics(&db, &extraction_config).await;
                detect_conflicts(&db, &extraction_config).await;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use mentedb::prelude::*;
    use mentedb_embedding::hash_provider::HashEmbeddingProvider;

    #[test]
    fn sweep_runs_on_a_populated_db_without_error() {
        let path = std::env::temp_dir().join(format!("mentedb_maint_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let db = MenteDb::open_with_embedder(&path, Box::new(HashEmbeddingProvider::new(256)))
            .expect("open db");

        let agent = AgentId::new();
        for i in 0..5 {
            let content = format!("fact number {i} about the project");
            let emb = db.embed_text(&content).unwrap().unwrap();
            db.store(MemoryNode::new(agent, MemoryType::Semantic, content, emb))
                .unwrap();
        }

        // Must complete without panicking; counts are well-formed. On a small
        // fresh DB nothing is necessarily removed, this is a smoke test that the
        // full sweep (consolidate -> decay -> archival -> evict -> flush) runs.
        let report = run_sweep(&db);
        assert!(report.forgotten <= MAX_FORGETS_PER_SWEEP);

        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }
}
