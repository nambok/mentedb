//! Unified `process_turn` orchestration.
//!
//! This module provides a single `MenteDb::process_turn()` method that
//! implements the full conversation-turn pipeline used by MCP servers,
//! cloud APIs, and any other client. The steps are:
//!
//! 1. Embed query + retrieve context (hybrid search, with memories the
//!    speculative cache expected as extra candidates, plus pinned memories)
//! 2. Check pain signals
//! 3. Store what the user said and what the assistant answered as two
//!    memories (with write inference)
//! 4. Note known names the context says nothing about
//! 5. Update trajectory
//! 6. Update speculative cache
//! 7. Auto-maintenance (decay / archival / consolidation on intervals)
//!
//! Nothing here guesses what a text means from the words in it. Facts,
//! corrections and contradictions are read by an LLM.
//!
//! LLM-powered features (entity resolution, topic canonicalization,
//! contradiction verification, memory extraction) are **not** included
//! here — they are client-specific and should be layered on top of the
//! `ProcessTurnResult` by the caller.

use mentedb_cognitive::trajectory::{DecisionState, TrajectoryNode};
use mentedb_context::{DeltaTracker, ScoredMemory};
use mentedb_core::edge::EdgeType;
use mentedb_core::memory::MemoryType;
use mentedb_core::provenance::{Provenance, SourceKind, Speaker};
use mentedb_core::types::{AgentId, MemoryId, Timestamp, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::MenteDb;
use crate::hosting::HybridOptions;
use crate::injection::OmittedPin;
use crate::intentions::IntentionScope;
use crate::opening::OpeningScope;
use crate::recall::RecallRequest;

/// Matches recalled for one turn, beside pinned memories.
const TURN_CONTEXT_MATCHES: usize = 10;
/// Score a pinned memory carries in turn context. It is not a match score.
const PINNED_CONTEXT_SCORE: f32 = 0.85;

/// What one turn's retrieval found.
struct TurnContext {
    context: Vec<ScoredMemory>,
    pinned_ids: Vec<MemoryId>,
    omitted_pins: Vec<OmittedPin>,
    abstained: bool,
    cache_hit: bool,
}

/// What write inference did for one stored memory.
#[derive(Default)]
struct TurnInference {
    applied: u32,
    contradictions: usize,
    links: Vec<MemoryEdge>,
}

/// Input for a single conversation turn.
#[derive(Debug, Clone)]
pub struct ProcessTurnInput {
    /// The user's message text.
    pub user_message: String,
    /// The assistant's response (if available).
    pub assistant_response: Option<String>,
    /// Monotonically increasing turn number.
    pub turn_id: u64,
    /// Optional project/workspace scope for memory tagging.
    pub project_context: Option<String>,
    /// Agent UUID (defaults to nil if not provided).
    pub agent_id: Option<Uuid>,
    /// End-user UUID, orthogonal to `agent_id` (defaults to nil if not
    /// provided). The stored turn is tagged with both owners, and internal
    /// recalls are scoped to this user AND the agent so another user's private
    /// memories can never surface or be linked.
    pub user_id: Option<Uuid>,
    /// Originating session, tagged onto stored turns so injection recall
    /// can exclude memories already present in that session's context.
    pub session_id: Option<String>,
}

/// A pain warning matched against the current context.
#[derive(Debug, Clone)]
pub struct PainWarning {
    pub signal_id: MemoryId,
    pub intensity: f32,
    pub description: String,
}

/// Result of processing a conversation turn.
#[derive(Debug, Clone)]
pub struct ProcessTurnResult {
    /// Retrieved context memories (scored and ranked).
    pub context: Vec<ScoredMemory>,
    /// IDs of newly stored memories this turn: what the user said, then what
    /// the assistant answered.
    pub stored_ids: Vec<MemoryId>,
    /// The memory of what the user said this turn (of the assistant's answer
    /// when the user message is empty).
    pub episodic_id: Option<MemoryId>,
    /// Pain warnings triggered by the user message.
    pub pain_warnings: Vec<PainWarning>,
    /// Whether context came from the speculative cache.
    pub cache_hit: bool,
    /// Number of write-inference actions applied.
    pub inference_actions: u32,
    /// Number of phantom (knowledge gap) entities detected.
    pub phantom_count: usize,
    /// Number of contradictions found while storing the turn.
    pub contradiction_count: usize,
    /// Predicted next topics from trajectory analysis.
    pub predicted_topics: Vec<String>,
    /// Number of links made to related memories.
    pub edges_created: u32,
    /// Whether enrichment is pending (caller should invoke enrichment pipeline).
    pub enrichment_pending: bool,
    /// Delta: memory IDs added since last turn.
    pub delta_added: Vec<MemoryId>,
    /// Delta: memory IDs removed since last turn.
    pub delta_removed: Vec<MemoryId>,
}

/// The read half of a turn: what the caller needs to build its next prompt.
/// Produced by [`MenteDb::recall_turn_context`]; feed `context` to
/// [`MenteDb::ingest_turn`] so analysis sees what the caller saw.
#[derive(Debug, Clone)]
pub struct RecallContextResult {
    /// Retrieved context memories (scored and ranked).
    pub context: Vec<ScoredMemory>,
    /// Pain warnings triggered by the user message.
    pub pain_warnings: Vec<PainWarning>,
    /// Whether context came from the speculative cache.
    pub cache_hit: bool,
    /// Delta: memory IDs added since last turn.
    pub delta_added: Vec<MemoryId>,
    /// Delta: memory IDs removed since last turn.
    pub delta_removed: Vec<MemoryId>,
    /// Which of `context` are pinned memories rather than matches.
    pub pinned_ids: Vec<MemoryId>,
    /// Pinned memories left out for size, count or validity.
    pub omitted_pins: Vec<OmittedPin>,
    /// True when matches existed but none stood out from what unrelated
    /// memories would score, so `context` holds pinned memories at most.
    pub abstained: bool,
}

/// The write half of a turn: everything [`MenteDb::ingest_turn`] produced
/// after the caller's response no longer depends on it.
#[derive(Debug, Clone)]
pub struct IngestTurnResult {
    /// IDs of newly stored memories this turn.
    pub stored_ids: Vec<MemoryId>,
    /// The episodic memory ID for this turn.
    pub episodic_id: Option<MemoryId>,
    /// Number of write-inference actions applied.
    pub inference_actions: u32,
    /// Number of phantom (knowledge gap) entities detected.
    pub phantom_count: usize,
    /// Number of contradictions found while storing the turn.
    pub contradiction_count: usize,
    /// Predicted next topics from trajectory analysis.
    pub predicted_topics: Vec<String>,
    /// Number of links made to related memories.
    pub edges_created: u32,
    /// Whether enrichment is pending (caller should invoke enrichment pipeline).
    pub enrichment_pending: bool,
}

/// Recompose the split halves into the classic single-call result, so
/// `process_turn` keeps its exact shape for existing callers.
fn compose_turn_result(recall: RecallContextResult, ingest: IngestTurnResult) -> ProcessTurnResult {
    ProcessTurnResult {
        context: recall.context,
        stored_ids: ingest.stored_ids,
        episodic_id: ingest.episodic_id,
        pain_warnings: recall.pain_warnings,
        cache_hit: recall.cache_hit,
        inference_actions: ingest.inference_actions,
        phantom_count: ingest.phantom_count,
        contradiction_count: ingest.contradiction_count,
        predicted_topics: ingest.predicted_topics,
        edges_created: ingest.edges_created,
        enrichment_pending: ingest.enrichment_pending,
        delta_added: recall.delta_added,
        delta_removed: recall.delta_removed,
    }
}

impl MenteDb {
    /// Process a single conversation turn through the full cognitive pipeline.
    ///
    /// This is the unified entry point that replaces the duplicated orchestration
    /// in MCP and platform. It handles:
    /// - Context retrieval (hybrid search plus pinned memories)
    /// - Pain signal checking
    /// - Episodic memory storage (with automatic write inference)
    /// - Known names the context says nothing about
    /// - Trajectory tracking
    /// - Speculative cache pre-assembly
    /// - Auto-maintenance (decay / archival / consolidation)
    ///
    /// LLM-powered features (entity resolution, topic canonicalization,
    /// Bedrock extraction, etc.) should be layered on top by the caller.
    pub fn process_turn(
        &self,
        input: &ProcessTurnInput,
        delta_tracker: &mut DeltaTracker,
    ) -> crate::MenteResult<ProcessTurnResult> {
        // The composed result cannot name pins that were left out, so none is
        // left out for size here.
        let recall = self.recall_turn(input, delta_tracker, false)?;
        let ingest = self.ingest_turn(input, &recall.context)?;
        Ok(compose_turn_result(recall, ingest))
    }

    /// The read half of a turn: everything the caller needs to build its next
    /// prompt (recalled context, pain warnings, delta), and nothing else. The
    /// write half is [`MenteDb::ingest_turn`]; callers on a latency budget
    /// respond after this returns and run ingestion behind the response.
    /// `process_turn` composes the two halves.
    ///
    /// Pinned memories are bounded in number and size here; the ones left out
    /// are listed in the result. `process_turn` returns them all.
    pub fn recall_turn_context(
        &self,
        input: &ProcessTurnInput,
        delta_tracker: &mut DeltaTracker,
    ) -> crate::MenteResult<RecallContextResult> {
        self.recall_turn(input, delta_tracker, true)
    }

    fn recall_turn(
        &self,
        input: &ProcessTurnInput,
        delta_tracker: &mut DeltaTracker,
        bounded_pins: bool,
    ) -> crate::MenteResult<RecallContextResult> {
        // §1: Embed query
        let query_embedding = self.embed_or_empty(&input.user_message)?;

        // §1b: Retrieve
        let found = self.retrieve_context(
            &input.user_message,
            &query_embedding,
            input.agent_id.map(AgentId),
            input.user_id.map(UserId),
            input.session_id.as_deref(),
            bounded_pins,
        )?;
        let current_ids: Vec<MemoryId> = found.context.iter().map(|sm| sm.memory.id).collect();

        // §2: Pain signals
        let pain_warnings = self.check_pain_signals(
            &input.user_message,
            input.agent_id.map(AgentId),
            input.user_id.map(UserId),
        );

        // §2b: Delta tracking
        let delta = delta_tracker.compute_delta(&current_ids, &delta_tracker.last_served.clone());
        delta_tracker.update(&current_ids);

        Ok(RecallContextResult {
            context: found.context,
            pain_warnings,
            cache_hit: found.cache_hit,
            delta_added: delta.added,
            delta_removed: delta.removed,
            pinned_ids: found.pinned_ids,
            omitted_pins: found.omitted_pins,
            abstained: found.abstained,
        })
    }

    /// The write half of a turn: store, reconcile, analyze, maintain. Takes
    /// the context recalled by [`MenteDb::recall_turn_context`] so phantom and
    /// stream analysis see exactly what the caller saw, without re-running
    /// recall. Safe to run after the caller's response has already been sent;
    /// the single-writer discipline is the caller's (hold the account write
    /// lock while this runs, as with any write).
    pub fn ingest_turn(
        &self,
        input: &ProcessTurnInput,
        context: &[ScoredMemory],
    ) -> crate::MenteResult<IngestTurnResult> {
        let agent_id = AgentId(input.agent_id.unwrap_or(Uuid::nil()));
        let user_id = UserId(input.user_id.unwrap_or(Uuid::nil()));
        let assistant_resp = input.assistant_response.as_deref().unwrap_or("");
        let conversation = format!(
            "User: {}\nAssistant: {}",
            input.user_message, assistant_resp
        );

        // §3: Store episodic turn (write inference runs automatically inside store)
        let stored_ids = self.store_turn(input, agent_id, user_id)?;
        let episodic_id = stored_ids.first().copied();

        // Scope internal recalls to the turn's owner on BOTH axes so cross-owner
        // inference and linking cannot surface or link
        // another user's or agent's private memories. None on an axis preserves
        // global behavior for that axis.
        let scope_agent = input.agent_id.map(AgentId);
        let scope_user = input.user_id.map(UserId);

        // §4: Write inference on each stored memory, with its links
        let mut inference_actions = 0;
        let mut contradiction_count = 0;
        let mut links = Vec::new();
        for id in &stored_ids {
            let inferred = self.run_explicit_write_inference(*id, scope_agent, scope_user)?;
            inference_actions += inferred.applied;
            contradiction_count += inferred.contradictions;
            links.extend(inferred.links);
        }
        let edges_created = links.len() as u32;
        self.add_inferred_links(&links);

        // §5: Known names the context says nothing about
        let known: Vec<String> = context
            .iter()
            .flat_map(|sm| sm.memory.content.split_whitespace())
            .map(str::to_lowercase)
            .collect();
        let phantom_count = self
            .detect_phantoms(&conversation, &known, input.turn_id)
            .len();

        // §6: Trajectory
        let predicted_topics =
            self.update_trajectory(input, agent_id, user_id, stored_ids.is_empty())?;

        // §7: Speculative cache pre-assembly
        self.update_speculative_cache_from_predictions(&predicted_topics, scope_agent, scope_user);

        // §8: Auto-maintenance
        self.maybe_run_maintenance(input.turn_id);

        Ok(IngestTurnResult {
            stored_ids,
            episodic_id,
            inference_actions,
            phantom_count,
            contradiction_count,
            predicted_topics,
            edges_created,
            enrichment_pending: self.needs_enrichment(),
        })
    }

    // ── Private helpers ──

    fn retrieve_context(
        &self,
        user_message: &str,
        query_embedding: &[f32],
        agent: Option<AgentId>,
        user: Option<UserId>,
        session: Option<&str>,
        bounded_pins: bool,
    ) -> crate::MenteResult<TurnContext> {
        // What the cache expected for this topic joins the search as extra
        // candidates. It was assembled on an earlier turn, so every id goes
        // through the same scoring, validity and owner checks as any match.
        let expected = self.try_speculative_hit(user_message, Some(query_embedding));

        let selection =
            self.select_pins(agent, user, &std::collections::HashSet::new(), bounded_pins);
        let pinned: std::collections::HashSet<MemoryId> = selection
            .pins
            .iter()
            .map(|n| n.id)
            .chain(selection.omitted.iter().map(|o| o.id))
            .collect();

        // Pins have their own place, so ask for enough matches beside them.
        let recalled = self.recall_detailed(&RecallRequest {
            query_text: Some(user_message),
            agent,
            user,
            options: HybridOptions {
                candidates: expected.as_ref().map(|e| e.memory_ids.as_slice()),
                may_abstain: self.cognitive_config.abstention.enabled,
                unasked: true,
                ..HybridOptions::default()
            },
            ..RecallRequest::new(query_embedding, TURN_CONTEXT_MATCHES + pinned.len())
        })?;
        let mut context: Vec<ScoredMemory> = recalled
            .hits
            .iter()
            .filter(|h| !pinned.contains(&h.id))
            .take(TURN_CONTEXT_MATCHES)
            .filter_map(|h| {
                Some(ScoredMemory {
                    memory: self.get_memory(h.id).ok()?,
                    score: h.score,
                })
            })
            .collect();
        // Memories woken by the situation come beside the matches.
        let mut woken = 0usize;
        for hit in &recalled.woken {
            if woken >= self.cognitive_config.situations.max_woken {
                break;
            }
            if pinned.contains(&hit.id) {
                continue;
            }
            let Ok(memory) = self.get_memory(hit.id) else {
                continue;
            };
            woken += 1;
            context.retain(|m| m.memory.id != hit.id);
            context.push(ScoredMemory {
                memory,
                score: PINNED_CONTEXT_SCORE,
            });
        }
        // So does what is to be done now.
        let scope = IntentionScope {
            agent,
            user,
            project: None,
            excluded: &pinned,
        };
        for (memory, _) in self.intentions_for(Some(user_message), Some(query_embedding), &scope) {
            woken += 1;
            context.push(ScoredMemory {
                memory,
                score: PINNED_CONTEXT_SCORE,
            });
        }
        // And what a new session opens with.
        let opening = self.opening(&OpeningScope {
            agent,
            user,
            session,
            excluded: &pinned,
        });
        for memory in opening.last_work.into_iter().chain(opening.about_user) {
            woken += 1;
            context.retain(|m| m.memory.id != memory.id);
            context.push(ScoredMemory {
                memory,
                score: PINNED_CONTEXT_SCORE,
            });
        }
        // Examples a standing rule is found by were never said by anybody.
        context.retain(|m| !m.memory.tags.iter().any(|t| t.starts_with("mode-exemplar")));
        let pinned_ids = selection.pins.iter().map(|n| n.id).collect();
        context.extend(selection.pins.into_iter().map(|memory| ScoredMemory {
            memory,
            score: PINNED_CONTEXT_SCORE,
        }));
        Ok(TurnContext {
            context,
            pinned_ids,
            omitted_pins: selection.omitted,
            abstained: recalled.abstained && woken == 0,
            cache_hit: expected.is_some(),
        })
    }

    fn check_pain_signals(
        &self,
        user_message: &str,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> Vec<PainWarning> {
        let context_words: Vec<String> = user_message
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .collect();
        let all_signals = self.all_pain_signals();
        let mut scored: Vec<_> = all_signals
            .iter()
            .filter_map(|s| {
                let matched = s
                    .trigger_keywords
                    .iter()
                    .filter(|trigger| {
                        context_words
                            .iter()
                            .any(|ctx| ctx.contains(&trigger.to_lowercase()))
                    })
                    .count();
                // One that came of a memory is for those who may see it.
                let theirs = self.get_memory(s.memory_id).map_or(true, |n| {
                    crate::agent_visible(n.agent_id, agent) && crate::user_visible(n.user_id, user)
                });
                if matched > 0 && theirs {
                    let relevance = matched as f32 / s.trigger_keywords.len().max(1) as f32;
                    let score = s.intensity * relevance;
                    Some((s, score))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .iter()
            .map(|(s, _)| PainWarning {
                signal_id: s.id,
                intensity: s.intensity,
                description: s.description.clone(),
            })
            .collect()
    }

    /// Embed text, or return an empty embedding when no provider is configured.
    ///
    /// An empty embedding degrades honestly: store() skips the vector index,
    /// write inference skips similarity checks, and retrieval falls back to
    /// keyword (BM25) matching. A zero vector would instead pollute the HNSW
    /// index and silently make every cosine similarity zero.
    fn embed_or_empty(&self, text: &str) -> crate::MenteResult<Vec<f32>> {
        match self.embed_text(text)? {
            Some(embedding) => Ok(embedding),
            None => {
                static NO_EMBEDDER_WARN: std::sync::Once = std::sync::Once::new();
                NO_EMBEDDER_WARN.call_once(|| {
                    warn!(
                        "no embedding provider configured: semantic search, auto-linking, and \
                         contradiction detection are DISABLED; retrieval falls back to keyword \
                         (BM25) matching only. Configure a provider via open_with_embedder()."
                    );
                });
                Ok(Vec::new())
            }
        }
    }

    /// Store what each side said as its own memory, in order. Kept apart, an
    /// answer is found by what it says instead of being averaged into one
    /// vector with the question. A side that said nothing stores nothing.
    /// Returns the ids that exist afterwards: a repeated turn (a retried
    /// write) names the one already stored.
    fn store_turn(
        &self,
        input: &ProcessTurnInput,
        agent_id: AgentId,
        user_id: UserId,
    ) -> crate::MenteResult<Vec<MemoryId>> {
        let assistant = input.assistant_response.as_deref().unwrap_or("");
        let mut halves: Vec<MemoryNode> = Vec::with_capacity(2);
        for (speaker, role, said_by, text) in [
            (
                "User",
                "role:user",
                Speaker::User,
                input.user_message.as_str(),
            ),
            ("Assistant", "role:assistant", Speaker::Assistant, assistant),
        ] {
            if text.trim().is_empty() {
                continue;
            }
            let content = format!("{speaker}: {text}");
            let mut node = MemoryNode::new(agent_id, MemoryType::Episodic, content, Vec::new())
                .with_user_id(user_id);
            node.tags.push("turn".to_string());
            node.tags.push(role.to_string());
            if let Some(ctx) = &input.project_context {
                node.tags.push(format!("scope:project:{ctx}"));
            }
            // Who spoke is known. How it was meant is for whoever reads it.
            let mut provenance =
                Provenance::new(SourceKind::Chat, agent_id).with_origin(Some(said_by), None);
            if let Some(session) = &input.session_id {
                node.tags.push(format!("session:{session}"));
                provenance = provenance.with_session(session.clone());
            }
            node.provenance = Some(provenance);
            halves.push(node);
        }
        self.store_turn_halves(halves)
    }

    /// Leaves the plain links for the caller to add in one write.
    fn run_explicit_write_inference(
        &self,
        id: MemoryId,
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) -> crate::MenteResult<TurnInference> {
        // The turn's memory can legitimately be gone by now: paraphrase dedup
        // can skip the store, and write inference inside store can supersede
        // or forget it (a correction resolving against an earlier fact). A
        // missing target ends this step, never the whole turn.
        let Ok(target) = self.get_memory(id) else {
            return Ok(TurnInference::default());
        };
        // Scope to the turn's owner on BOTH axes: contradiction and dedup edges
        // must not form across users or agents. Nil owned (shared/global)
        // memories remain in scope.
        let similar_ids = self
            .nearest(&target.embedding, 50, agent, user)
            .unwrap_or_default();
        let existing: Vec<MemoryNode> = similar_ids
            .iter()
            .filter_map(|(mid, _)| {
                if *mid != id {
                    self.get_memory(*mid).ok()
                } else {
                    None
                }
            })
            .collect();

        // The configured engine, so the turn path honors the same inference
        // settings (contradiction policy, belief propagation) as `store`.
        let actions = self.write_inference.infer_on_write(&target, &existing, &[]);
        let now = now_us();
        let mut applied = 0u32;
        let mut contradictions = 0usize;
        let mut links = Vec::new();

        for action in &actions {
            match action {
                crate::InferredAction::FlagContradiction {
                    existing: ex, new, ..
                } => {
                    contradictions += 1;
                    let edge = MemoryEdge {
                        source: *new,
                        target: *ex,
                        edge_type: EdgeType::Contradicts,
                        weight: 1.0,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: None,
                    };
                    if let Err(e) = self.relate(edge) {
                        tracing::warn!("failed to create inferred edge: {e}");
                    }
                    applied += 1;
                }
                crate::InferredAction::MarkObsolete {
                    memory,
                    superseded_by,
                } => {
                    let edge = MemoryEdge {
                        source: *superseded_by,
                        target: *memory,
                        edge_type: EdgeType::Supersedes,
                        weight: 1.0,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: None,
                    };
                    if let Err(e) = self.relate(edge) {
                        tracing::warn!("failed to create inferred edge: {e}");
                    }
                    applied += 1;
                }
                crate::InferredAction::CreateEdge {
                    source,
                    target,
                    edge_type,
                    weight,
                } => {
                    links.push(MemoryEdge {
                        source: *source,
                        target: *target,
                        edge_type: *edge_type,
                        weight: *weight,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: None,
                    });
                    applied += 1;
                }
                crate::InferredAction::UpdateConfidence {
                    memory,
                    new_confidence,
                } => {
                    // Through the durable update path, not a re-store: a
                    // re-store can be skipped as a paraphrase duplicate and
                    // re-runs write inference on the loser.
                    match self.set_memory_confidence(*memory, *new_confidence) {
                        Ok(true) => applied += 1,
                        Ok(false) => {}
                        Err(e) => tracing::warn!("failed to update confidence: {e}"),
                    }
                }
                crate::InferredAction::InvalidateMemory {
                    memory,
                    valid_until,
                    ..
                } => {
                    if let Ok(mut mem) = self.get_memory(*memory) {
                        mem.valid_until = Some(*valid_until);
                        let _ = self.store(mem);
                        applied += 1;
                    }
                }
                crate::InferredAction::UpdateContent {
                    memory,
                    new_content,
                    ..
                } => {
                    if let Ok(mem) = self.get_memory(*memory)
                        && let Some(page) = self.page_of(*memory)
                    {
                        match self.rewrite_text(page, mem, new_content.clone()) {
                            Ok(()) => applied += 1,
                            Err(e) => tracing::warn!("failed to update a memory: {e}"),
                        }
                    }
                }
                crate::InferredAction::PropagateBeliefChange { root, delta } => {
                    match self.apply_belief_propagation(*root, *delta) {
                        Ok(_) => applied += 1,
                        Err(e) => tracing::warn!("failed to propagate belief change: {e}"),
                    }
                }
                crate::InferredAction::DeduplicateExact { duplicate, keeper } => {
                    // Byte-identical re-save: invalidate the duplicate and link it
                    // to the survivor with a Derived edge (dedup lineage), not a
                    // Supersedes edge that would read as a conflict.
                    if let Ok(mut mem) = self.get_memory(*duplicate) {
                        mem.valid_until = Some(now);
                        let _ = self.store(mem);
                    }
                    let edge = MemoryEdge {
                        source: *keeper,
                        target: *duplicate,
                        edge_type: EdgeType::Derived,
                        weight: 1.0,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: None,
                    };
                    if let Err(e) = self.relate(edge) {
                        tracing::warn!("failed to create dedup edge: {e}");
                    }
                    applied += 1;
                }
            }
        }
        Ok(TurnInference {
            applied,
            contradictions,
            links,
        })
    }

    fn update_trajectory(
        &self,
        input: &ProcessTurnInput,
        agent_id: AgentId,
        user_id: UserId,
        nothing_stored: bool,
    ) -> crate::MenteResult<Vec<String>> {
        let decision_state = if nothing_stored {
            DecisionState::Investigating
        } else {
            DecisionState::Completed
        };

        let raw_topic = if input.user_message.chars().count() > 100 {
            format!(
                "{}...",
                input.user_message.chars().take(100).collect::<String>()
            )
        } else {
            input.user_message.clone()
        };

        let topic_embedding = self.embed_or_empty(&raw_topic)?;

        let node = TrajectoryNode {
            turn_id: input.turn_id,
            topic_summary: raw_topic,
            topic_embedding,
            decision_state,
            open_questions: Vec::new(),
            timestamp: now_us(),
        };
        Ok(self.follow_turn(agent_id, user_id, node))
    }

    fn update_speculative_cache_from_predictions(
        &self,
        predictions: &[String],
        agent: Option<AgentId>,
        user: Option<UserId>,
    ) {
        if predictions.is_empty() {
            debug!("speculative cache: no predictions this turn");
            return;
        }
        // Each predicted topic either becomes an entry or is dropped at one
        // step; count which, so an empty cache in production says why instead
        // of failing silently.
        #[derive(Default)]
        struct Outcome {
            built: usize,
            no_embedder: usize,
            embed_failed: usize,
            recall_failed: usize,
            nothing_similar: usize,
            unloadable: usize,
        }
        let outcome = std::cell::RefCell::new(Outcome::default());
        let predictions_owned = predictions.to_vec();
        self.pre_assemble_speculative(predictions_owned, |topic| {
            let topic_emb = match self.embed_text(topic) {
                Ok(Some(e)) => e,
                Ok(None) => {
                    outcome.borrow_mut().no_embedder += 1;
                    return None;
                }
                Err(e) => {
                    warn!(error = %e, "speculative cache: topic embed failed");
                    outcome.borrow_mut().embed_failed += 1;
                    return None;
                }
            };
            let similar_ids = match self.nearest(&topic_emb, 5, agent, user) {
                Ok(ids) => ids,
                Err(e) => {
                    warn!(error = %e, "speculative cache: recall failed");
                    outcome.borrow_mut().recall_failed += 1;
                    return None;
                }
            };
            if similar_ids.is_empty() {
                outcome.borrow_mut().nothing_similar += 1;
                return None;
            }
            let mut context_parts = Vec::new();
            let mut memory_ids = Vec::new();
            for (mid, _) in &similar_ids {
                if let Ok(mem) = self.get_memory(*mid) {
                    context_parts.push(mem.content.clone());
                    memory_ids.push(*mid);
                }
            }
            if memory_ids.is_empty() {
                outcome.borrow_mut().unloadable += 1;
                return None;
            }
            outcome.borrow_mut().built += 1;
            // Keep the topic embedding so a later query matches the entry by
            // meaning; without it the cache falls back to keyword overlap.
            Some((context_parts.join("\n---\n"), memory_ids, Some(topic_emb)))
        });
        let o = outcome.into_inner();
        info!(
            predictions = predictions.len(),
            built = o.built,
            no_embedder = o.no_embedder,
            embed_failed = o.embed_failed,
            recall_failed = o.recall_failed,
            nothing_similar = o.nothing_similar,
            unloadable = o.unloadable,
            enabled = self.cognitive_config.speculative_cache,
            cache_size = self.speculative_cache_stats().cache_size,
            "speculative cache pre-assembly"
        );
    }

    fn maybe_run_maintenance(&self, turn_id: u64) {
        if turn_id == 0 {
            return;
        }

        // Every 50 turns: salience decay
        if turn_id.is_multiple_of(50) {
            match self.apply_decay_global() {
                Ok(updated) => {
                    debug!(turn_id, updated, "auto-maintenance: decay applied");
                }
                Err(e) => {
                    warn!(turn_id, error = %e, "auto-maintenance: decay failed");
                }
            }
        }

        // Every 100 turns: archival evaluation
        if turn_id.is_multiple_of(100) {
            match self.evaluate_archival_global() {
                Ok(decisions) => {
                    let mut archived = 0u64;
                    for (id, decision) in &decisions {
                        if matches!(
                            decision,
                            crate::ArchivalDecision::Delete | crate::ArchivalDecision::Archive
                        ) {
                            let _ = self.forget(*id);
                            archived += 1;
                        }
                    }
                    debug!(turn_id, archived, "auto-maintenance: archival evaluated");
                }
                Err(e) => {
                    warn!(turn_id, error = %e, "auto-maintenance: archival failed");
                }
            }
        }

        // By the clock, not the turn number: turns are counted per conversation,
        // and most conversations are short.
        match self.consolidate_if_due() {
            Ok(Some(merged)) => debug!(turn_id, merged, "auto-maintenance: consolidation"),
            Ok(None) => {}
            Err(e) => warn!(turn_id, error = %e, "auto-maintenance: consolidation failed"),
        }

        // Enrichment trigger: mark pending when interval is reached
        let enrichment = &self.cognitive_config.enrichment_config;
        if enrichment.enabled && enrichment.trigger_interval > 0 {
            let last = self.last_enrichment_turn();
            let turns_since = turn_id.saturating_sub(last);
            if turns_since >= enrichment.trigger_interval && !self.needs_enrichment() {
                *self.enrichment_pending.write() = true;
                debug!(
                    turn_id,
                    last_enrichment = last,
                    turns_since,
                    "enrichment trigger: marked pending"
                );
            }
        }
    }
}

// ── Free functions ──

fn now_us() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}
