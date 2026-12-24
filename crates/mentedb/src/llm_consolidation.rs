//! LLM-driven memory consolidation.
//!
//! Folds newly stored memories into existing near-duplicates the extractor
//! could not catch (semantic dedup, e.g. "uses Rust" and "prefers Rust for
//! systems work" become one memory). The LLM judgment is provided through the
//! [`LlmJudge`] trait, so the engine stays LLM-optional: callers with no judge
//! simply do not invoke this, and the rule-based [`MenteDb::consolidate_cluster`]
//! remains available.
//!
//! All applies are non-destructive: sources are invalidated (recall-hidden via
//! `valid_until`, retained on disk) and linked to the surviving memory by a
//! `Derived` edge, mirroring [`MenteDb::consolidate_cluster`].

use crate::MenteDb;
use mentedb_cognitive::llm::{
    ClusterMember, CognitiveLlmService, ConsolidationDecision, ContradictionVerdict, LlmJudge,
    MemorySummary,
};
use mentedb_cognitive::write_inference::ContradictionPolicy;
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::MemoryType;
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};

/// Tunables for LLM consolidation. Defaults mirror the contradiction sweep's
/// dedup band and a conservative information-loss guard.
#[derive(Debug, Clone)]
pub struct ConsolidationParams {
    /// Only existing memories at least this cosine-similar are candidates.
    pub similarity_floor: f32,
    /// Nearest existing memories fetched per new memory.
    pub top_k: usize,
    /// Reject a merge covering less than this fraction of any source's
    /// significant words (guards against dropped information).
    pub coverage_min: f32,
}

impl Default for ConsolidationParams {
    fn default() -> Self {
        Self {
            similarity_floor: 0.80,
            top_k: 6,
            coverage_min: 0.6,
        }
    }
}

/// Tunables for LLM conflict detection (contradictions and supersessions).
#[derive(Debug, Clone)]
pub struct ConflictDetectionParams {
    /// Minimum true cosine similarity for two memories to be worth an LLM check.
    /// Below this they are unlikely to concern the same subject, so judging
    /// them would only burn tokens. When the embedder is calibrated and puts
    /// texts on one subject lower than this, its measured value is used: a
    /// change told in other words is less similar than one in the same words.
    pub check_floor: f32,
    /// At or above this similarity a pair that also says the same thing, word
    /// for word apart from case and punctuation, is a duplicate and is left to
    /// `consolidate_memories`. A pair this close with any differing word is
    /// still judged: "the password is falcon" and "the password is heron" can
    /// be nearly identical as vectors and contradict each other.
    pub near_identical: f32,
    /// Nearest neighbors fetched per candidate memory.
    pub top_k: usize,
    /// Most of them judged per candidate memory, closest first. A true
    /// conflict is nearly always among the closest few, and every one more
    /// costs a call. A memory that already replaced another when it was
    /// written gets one: most likely its change was found then.
    pub max_pairs: usize,
}

impl Default for ConflictDetectionParams {
    fn default() -> Self {
        Self {
            check_floor: 0.72,
            near_identical: 0.995,
            top_k: 6,
            max_pairs: 2,
        }
    }
}

fn mtype_name(mt: MemoryType) -> &'static str {
    match mt {
        MemoryType::Episodic => "Episodic",
        MemoryType::Semantic => "Semantic",
        MemoryType::Procedural => "Procedural",
        MemoryType::AntiPattern => "AntiPattern",
        MemoryType::Reasoning => "Reasoning",
        MemoryType::Correction => "Correction",
    }
}

fn mtype_from(s: &str) -> MemoryType {
    match s.trim().to_ascii_lowercase().as_str() {
        "episodic" => MemoryType::Episodic,
        "procedural" => MemoryType::Procedural,
        "antipattern" | "anti_pattern" => MemoryType::AntiPattern,
        "reasoning" => MemoryType::Reasoning,
        "correction" => MemoryType::Correction,
        _ => MemoryType::Semantic,
    }
}

/// The scope tag that gates whether two memories may merge: a global fact and a
/// project fact are different assertions and must never fold together. Returns
/// the distinguishing scope tag, or None when the memory carries no scope tag.
fn scope_key(tags: &[String]) -> Option<&str> {
    tags.iter()
        .map(|t| t.as_str())
        .find(|t| *t == "scope:global" || t.starts_with("scope:project:"))
}

fn significant_words(s: &str) -> std::collections::HashSet<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3)
        .map(|w| w.to_string())
        .collect()
}

/// Guard against information loss: every source's significant words must be
/// mostly present in the surviving text. Cheap defense in depth on top of the
/// consolidation prompt's "preserve all important information" constraint.
fn entailment_ok(surviving: &str, sources: &[&str], coverage_min: f32) -> bool {
    let sw_merged = significant_words(surviving);
    sources.iter().all(|src| {
        let sw = significant_words(src);
        if sw.is_empty() {
            return true;
        }
        let covered = sw.iter().filter(|w| sw_merged.contains(*w)).count();
        (covered as f32) >= (sw.len() as f32) * coverage_min
    })
}

/// Union of every source's tags, so a merged memory stays visible in every
/// scope its inputs were visible in.
fn merged_tags(sources: &[&MemoryNode]) -> Vec<String> {
    let mut set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for s in sources {
        set.extend(s.tags.iter().cloned());
    }
    set.into_iter().collect()
}

fn now_micros() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn parse_id(s: &str) -> Option<MemoryId> {
    s.parse::<uuid::Uuid>().ok().map(MemoryId)
}

impl MenteDb {
    /// Consolidate newly stored memories against existing near-duplicates using
    /// an LLM judge.
    ///
    /// For each new memory, gathers same-agent same-scope neighbors above the
    /// similarity floor, asks the judge how to combine the cluster, and applies
    /// the MERGE/DEDUPLICATE decision non-destructively: sources are invalidated
    /// (recall-hidden via `valid_until`, retained on disk) and linked to the
    /// surviving memory by a `Derived` edge. Returns the number of clusters
    /// consolidated.
    ///
    /// Fails soft: a judge or parse error on one cluster skips that cluster, not
    /// the rest. The engine stays LLM-optional, pass any [`LlmJudge`]; with none,
    /// do not call this and consolidation simply does not run.
    pub async fn consolidate_memories<J: LlmJudge>(
        &self,
        new_ids: &[MemoryId],
        judge: J,
        params: &ConsolidationParams,
    ) -> MenteResult<usize> {
        let svc = CognitiveLlmService::new(judge);
        let new_set: std::collections::HashSet<MemoryId> = new_ids.iter().copied().collect();
        let mut consolidated = 0usize;

        for &new_id in new_ids {
            let Ok(new_node) = self.get_memory(new_id) else {
                continue;
            };
            // Turns are sources: they are never merged into something else.
            if new_node.is_invalidated() || new_node.embedding.is_empty() || new_node.stands_alone()
            {
                continue;
            }
            let new_scope = scope_key(&new_node.tags).map(|s| s.to_string());

            // Gather same-agent, same-scope neighbors above the floor, plus the
            // new memory itself, into one cluster for the judge.
            let hits = self
                .nearest(
                    &new_node.embedding,
                    params.top_k + 1,
                    Some(new_node.agent_id),
                    Some(new_node.user_id),
                )
                .unwrap_or_default();
            let mut cluster: Vec<MemoryNode> = vec![new_node.clone()];
            let mut seen: std::collections::HashSet<MemoryId> = std::iter::once(new_id).collect();
            for (cid, sim) in hits {
                if sim < params.similarity_floor || new_set.contains(&cid) || !seen.insert(cid) {
                    continue;
                }
                let Ok(cand) = self.get_memory(cid) else {
                    continue;
                };
                if cand.agent_id != new_node.agent_id
                    || cand.user_id != new_node.user_id
                    || cand.is_invalidated()
                    || cand.stands_alone()
                    || scope_key(&cand.tags).map(|s| s.to_string()) != new_scope
                    // A merged text would lose that one of them was only
                    // suggested, planned or someone else's view.
                    || !cand.same_origin(&new_node)
                {
                    continue;
                }
                cluster.push(cand);
            }
            if cluster.len() < 2 {
                continue;
            }

            let members: Vec<ClusterMember> = cluster
                .iter()
                .map(|n| ClusterMember {
                    id: n.id.to_string(),
                    content: n.content.clone(),
                    memory_type: mtype_name(n.memory_type).to_string(),
                    confidence: 1.0,
                    created_at: n.created_at,
                })
                .collect();

            let Ok(decision) = svc.consolidate(&members).await else {
                continue; // fail soft on judge/parse error
            };
            if self.apply_consolidation(
                &decision,
                &cluster,
                new_node.agent_id,
                new_node.user_id,
                params,
            ) {
                consolidated += 1;
            }
        }
        Ok(consolidated)
    }

    /// Apply one consolidation decision non-destructively against the cluster it
    /// was made for. Only ids the judge actually saw (present in `cluster`) can
    /// be touched. Returns true if anything changed.
    fn apply_consolidation(
        &self,
        decision: &ConsolidationDecision,
        cluster: &[MemoryNode],
        agent: AgentId,
        user: UserId,
        params: &ConsolidationParams,
    ) -> bool {
        let in_cluster = |id: &str| -> Option<&MemoryNode> {
            let mid = parse_id(id)?;
            cluster.iter().find(|n| n.id == mid)
        };
        let now = now_micros();

        match decision {
            ConsolidationDecision::KeepAll { .. } => false,

            ConsolidationDecision::Merge {
                merged_content,
                merged_type,
                remove_ids,
                ..
            } => {
                let merged_content = merged_content.trim();
                if merged_content.is_empty() {
                    return false;
                }
                // Resolve + revalidate sources: in the cluster, same agent AND
                // same user, still valid. Closes the window if a concurrent
                // write invalidated one.
                let sources: Vec<&MemoryNode> = remove_ids
                    .iter()
                    .filter_map(|id| in_cluster(id))
                    .filter(|n| n.agent_id == agent && n.user_id == user && !n.is_invalidated())
                    .collect();
                if sources.len() < 2 {
                    return false;
                }
                let src_texts: Vec<&str> = sources.iter().map(|n| n.content.as_str()).collect();
                if !entailment_ok(merged_content, &src_texts, params.coverage_min) {
                    return false;
                }

                let Ok(Some(embedding)) = self.embed_text(merged_content) else {
                    return false;
                };
                if embedding.is_empty() {
                    return false;
                }
                let mut merged = MemoryNode::new(
                    agent,
                    mtype_from(merged_type),
                    merged_content.to_string(),
                    embedding,
                )
                .with_user_id(user);
                merged.tags = merged_tags(&sources);
                let origins: Vec<MemoryId> = sources.iter().map(|n| n.id).collect();
                self.stamp_derived(&mut merged, &origins);
                let merged_id = merged.id;
                if self.store(merged).is_err() {
                    return false;
                }
                for s in &sources {
                    self.hide_into(merged_id, s.id, now);
                }
                true
            }

            ConsolidationDecision::Deduplicate {
                keep_id,
                remove_ids,
                ..
            } => {
                let Some(keep) = in_cluster(keep_id) else {
                    return false;
                };
                if keep.agent_id != agent || keep.user_id != user || keep.is_invalidated() {
                    return false;
                }
                let removes: Vec<&MemoryNode> = remove_ids
                    .iter()
                    .filter_map(|id| in_cluster(id))
                    .filter(|n| {
                        n.agent_id == agent
                            && n.user_id == user
                            && !n.is_invalidated()
                            && n.id != keep.id
                    })
                    .collect();
                if removes.is_empty() {
                    return false;
                }
                // Dedup must not drop information the kept memory lacks.
                let removed_texts: Vec<&str> = removes.iter().map(|n| n.content.as_str()).collect();
                if !entailment_ok(&keep.content, &removed_texts, params.coverage_min) {
                    return false;
                }
                for r in &removes {
                    self.hide_into(keep.id, r.id, now);
                }
                true
            }
        }
    }

    /// Invalidate `source` (recall-hidden, retained on disk) and record that
    /// `survivor` was derived from it. A conversation turn stays recallable. Best effort: edge/invalidation failures
    /// do not abort the consolidation.
    fn hide_into(&self, survivor: MemoryId, source: MemoryId, now: u64) {
        if self.get_memory(source).is_ok_and(|n| !n.stands_alone()) {
            let _ = self.invalidate_memory(source, now);
        }
        let _ = self.relate(MemoryEdge {
            source: survivor,
            target: source,
            edge_type: EdgeType::Derived,
            weight: 1.0,
            created_at: now,
            valid_from: None,
            valid_until: None,
            label: None,
        });
    }

    /// Detect genuine contradictions and supersessions between semantically
    /// similar memories using an LLM judge, recording them as typed edges.
    ///
    /// This is the correct path for conflict detection. Cosine similarity cannot
    /// tell a reworded duplicate from a real contradiction (both land in the
    /// high-similarity band), so the write-time heuristic no longer guesses; it
    /// produced ~0% precision. Here, for each candidate the engine gathers
    /// same-agent, same-scope neighbors above the similarity floor
    /// and asks the judge to read both texts:
    ///   - `Contradicts` closes the one the judge does not believe, as a
    ///     `Supersedes` does. Under [`ContradictionPolicy::Flag`] both are kept
    ///     and linked by a `Contradicts` edge instead.
    ///   - `Supersedes` invalidates the loser and records a `Supersedes` edge.
    ///   - `Compatible` (or any judge/parse error) does nothing.
    ///
    /// Pairs that say the same thing in the same words are skipped and left to
    /// `consolidate_memories`. Conversation turns are not judged.
    ///
    /// Bounds work to `max_checks` LLM calls, most similar pairs first, fails
    /// soft per pair, and never re-judges a pair that already carries a
    /// conflict edge. Returns the number of conflict edges recorded.
    pub async fn detect_conflicts_with_llm<J: LlmJudge>(
        &self,
        candidate_ids: &[MemoryId],
        judge: J,
        params: &ConflictDetectionParams,
        max_checks: usize,
    ) -> MenteResult<usize> {
        if max_checks == 0 {
            return Ok(0);
        }

        // Phase 1: gather unordered candidate pairs. Read-only; no lock is held
        // across the later awaits because get_memory/nearest/graph each
        // take and release their own lock.
        let floor = if self.calibration.is_some() {
            params.check_floor.min(self.same_subject_floor())
        } else {
            params.check_floor
        };
        let mut found: Vec<(f32, MemoryNode, MemoryNode)> = Vec::new();
        let mut seen: std::collections::HashSet<(MemoryId, MemoryId)> =
            std::collections::HashSet::new();
        for &cid in candidate_ids {
            let Ok(node) = self.get_memory(cid) else {
                continue;
            };
            if node.is_invalidated() || node.embedding.is_empty() || node.stands_alone() {
                continue;
            }
            let scope = scope_key(&node.tags).map(|s| s.to_string());
            let hits = self
                .nearest(
                    &node.embedding,
                    params.top_k + 1,
                    Some(node.agent_id),
                    Some(node.user_id),
                )
                .unwrap_or_default();
            let mut left = if self.replaced_another(cid) {
                params.max_pairs.min(1)
            } else {
                params.max_pairs
            };
            for (nid, sim) in hits {
                if left == 0 {
                    break;
                }
                if nid == cid || sim < floor {
                    continue;
                }
                let key = if cid < nid { (cid, nid) } else { (nid, cid) };
                if !seen.insert(key) {
                    continue;
                }
                let Ok(other) = self.get_memory(nid) else {
                    continue;
                };
                // Same agent + same user + same scope + not already a duplicate
                // string, and not already judged (a conflict edge exists).
                if other.is_invalidated()
                    || other.agent_id != node.agent_id
                    || other.user_id != node.user_id
                    || other.stands_alone()
                    || other.content == node.content
                    || (sim >= params.near_identical && same_words(&other.content, &node.content))
                    || scope_key(&other.tags).map(|s| s.to_string()) != scope
                    || self.has_conflict_edge(cid, nid)
                {
                    continue;
                }
                found.push((sim, node.clone(), other));
                left -= 1;
            }
        }
        // The budget goes to the closest pairs, whichever memory they came from.
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.truncate(max_checks);
        let pairs: Vec<(MemoryNode, MemoryNode)> =
            found.into_iter().map(|(_, a, b)| (a, b)).collect();
        Ok(self.judge_pairs(&pairs, judge).await)
    }

    /// Judge pairs somebody already suspects, `(newer, older)`: an extractor
    /// that names the memory a new fact corrects, for example. A suspicion
    /// closes nothing by itself: the judge reads both texts, and what follows
    /// is what [`Self::detect_conflicts_with_llm`] does with its verdicts.
    /// Pairs of different agents or users, conversation turns, memories that
    /// are no longer current and pairs judged before are skipped. Returns the
    /// number of conflict edges recorded.
    pub async fn judge_suspected_conflicts<J: LlmJudge>(
        &self,
        suspected: &[(MemoryId, MemoryId)],
        judge: J,
    ) -> MenteResult<usize> {
        let pairs: Vec<(MemoryNode, MemoryNode)> = suspected
            .iter()
            .filter(|(a, b)| a != b && !self.has_conflict_edge(*a, *b))
            .filter_map(|(a, b)| self.current_pair(*a, *b))
            .collect();
        Ok(self.judge_pairs(&pairs, judge).await)
    }

    /// Both memories, if they are current, belong to the same agent and user,
    /// and can be replaced at all.
    fn current_pair(&self, a: MemoryId, b: MemoryId) -> Option<(MemoryNode, MemoryNode)> {
        let (a, b) = (self.get_memory(a).ok()?, self.get_memory(b).ok()?);
        let open = |n: &MemoryNode| !n.is_invalidated() && !n.stands_alone();
        (open(&a) && open(&b) && a.agent_id == b.agent_id && a.user_id == b.user_id)
            .then_some((a, b))
    }

    /// Let the judge read each pair and apply its verdicts. No lock is held
    /// while it reads. A pair whose call failed is left as it is.
    async fn judge_pairs<J: LlmJudge>(
        &self,
        pairs: &[(MemoryNode, MemoryNode)],
        judge: J,
    ) -> usize {
        let svc = CognitiveLlmService::new(judge);
        let flag = self.flags_contradictions();
        enum Act {
            Contradict {
                a: MemoryId,
                b: MemoryId,
                reason: String,
            },
            Supersede {
                winner: MemoryId,
                loser: MemoryId,
            },
        }
        let mut acts: Vec<Act> = Vec::new();
        for (a, b) in pairs {
            let Ok(verdict) = svc
                .detect_contradiction(&conflict_summary(a), &conflict_summary(b))
                .await
            else {
                continue;
            };
            match verdict {
                ContradictionVerdict::Contradicts { reason, .. } if flag => {
                    acts.push(Act::Contradict {
                        a: a.id,
                        b: b.id,
                        reason,
                    })
                }
                verdict => {
                    if let Some((winner, loser)) = which_stands(&verdict, a, b) {
                        acts.push(Act::Supersede { winner, loser });
                    }
                }
            }
        }

        let now = now_micros();
        let mut recorded = 0usize;
        for act in acts {
            let ok = match act {
                Act::Contradict { a, b, reason } => self
                    .relate(MemoryEdge {
                        source: a,
                        target: b,
                        edge_type: EdgeType::Contradicts,
                        weight: 1.0,
                        created_at: now,
                        valid_from: None,
                        valid_until: None,
                        label: Some(reason),
                    })
                    .is_ok(),
                Act::Supersede { winner, loser } => self.replace_with(winner, loser, now),
            };
            if ok {
                recorded += 1;
            }
        }
        recorded
    }

    /// Close `loser`, because `winner` stands in its place, and link the two.
    fn replace_with(&self, winner: MemoryId, loser: MemoryId, now: u64) -> bool {
        let at = match (self.get_memory(loser), self.get_memory(winner)) {
            (Ok(l), Ok(w)) => l.replaced_at(&w, now),
            _ => now,
        };
        let _ = self.invalidate_memory(loser, at);
        self.relate(MemoryEdge {
            source: winner,
            target: loser,
            edge_type: EdgeType::Supersedes,
            weight: 1.0,
            created_at: now,
            valid_from: Some(at),
            valid_until: None,
            label: None,
        })
        .is_ok()
    }

    /// Whether the caller asked to decide contradictions on their own.
    fn flags_contradictions(&self) -> bool {
        self.cognitive_config.inference_config.contradiction_policy == ContradictionPolicy::Flag
    }

    /// Settle memories that were left standing against each other: up to
    /// `max_checks` pairs linked by a `Contradicts` edge, oldest first.
    ///
    /// The judge reads each pair again and says which one to believe. The other
    /// one is closed and kept as history. When both can be true after all, or
    /// one of them is no longer current, only the link goes. A pair whose call
    /// failed stays for the next time. Under [`ContradictionPolicy::Flag`] this
    /// does nothing. Returns `(settled, failed)`.
    ///
    /// Link removals are not logged: call [`Self::save_rechecked`] when
    /// `settled` is not zero. After a crash before that the links are back, and
    /// the next call removes them again without asking the judge.
    pub async fn settle_conflicts_with_llm<J: LlmJudge>(
        &self,
        judge: J,
        max_checks: usize,
    ) -> MenteResult<(usize, usize)> {
        if self.flags_contradictions() {
            return Ok((0, 0));
        }
        let mut open: Vec<(u64, MemoryId, MemoryId)> = self
            .graph()
            .conflict_edges()
            .into_iter()
            .filter(|(_, _, kind, _)| *kind == EdgeType::Contradicts)
            .map(|(a, b, _, _)| {
                let said = |id| self.get_memory(id).map_or(0, |n| n.created_at);
                (said(a).max(said(b)), a, b)
            })
            .collect();
        open.sort();

        let svc = CognitiveLlmService::new(judge);
        let (mut asked, mut settled, mut failed) = (0usize, 0usize, 0usize);
        for (_, a, b) in open {
            let mut stands = None;
            if let Some((x, y)) = self.current_pair(a, b) {
                if asked == max_checks {
                    continue;
                }
                asked += 1;
                match svc
                    .detect_contradiction(&conflict_summary(&x), &conflict_summary(&y))
                    .await
                {
                    Ok(verdict) => stands = which_stands(&verdict, &x, &y),
                    Err(e) => {
                        tracing::warn!(error = %e, "settling a contradiction failed");
                        failed += 1;
                        continue;
                    }
                }
            }
            for (from, to) in [(a, b), (b, a)] {
                self.graph()
                    .remove_edge_of_type(from, to, EdgeType::Contradicts);
            }
            if let Some((winner, loser)) = stands {
                self.replace_with(winner, loser, now_micros());
            }
            settled += 1;
        }
        Ok((settled, failed))
    }

    /// One-time cleanup: remove the conflict edges the old write-time heuristic
    /// created from bare cosine similarity (which flagged reworded duplicates as
    /// contradictions at ~0% precision). Removes every `Contradicts` and
    /// `Supersedes` edge, compacts, and persists a fresh graph snapshot so the
    /// edge log cannot re-add them on reopen.
    ///
    /// Does NOT alter memory validity: near-duplicate copies the heuristic hid
    /// stay hidden, and `detect_conflicts_with_llm` re-adds only genuine
    /// conflicts going forward. Returns `(contradicts_removed, supersedes_removed)`.
    pub fn purge_inferred_conflicts(&self) -> MenteResult<(usize, usize)> {
        let contradicts = self.graph().remove_edges_of_types(&[EdgeType::Contradicts]);
        let supersedes = self.graph().remove_edges_of_types(&[EdgeType::Supersedes]);
        self.graph().compact();
        self.flush_full()?;
        Ok((contradicts, supersedes))
    }

    /// Whether this memory took the place of an older one.
    fn replaced_another(&self, id: MemoryId) -> bool {
        self.graph()
            .graph()
            .outgoing(id)
            .iter()
            .any(|(_, e)| e.edge_type == EdgeType::Supersedes)
    }

    /// Pairs `(newer, older)` where the older memory counts as replaced and the
    /// two differ in only a few words of one sentence.
    ///
    /// Earlier releases retired a fact as soon as a newer one shared its
    /// wording, which also hid facts that are both true ("my friend Ana works
    /// at the hospital", then the same about Ben). These are the pairs that may
    /// have been hidden that way, for [`Self::recheck_replaced_with_llm`].
    /// Replacements stored as a `Correction` were asked for and are left out.
    pub fn replaced_on_wording(&self) -> Vec<(MemoryId, MemoryId)> {
        let edges: Vec<(MemoryId, MemoryId)> = self
            .graph()
            .graph()
            .conflict_edges()
            .into_iter()
            .filter(|(_, _, kind, _)| *kind == EdgeType::Supersedes)
            .map(|(newer, older, _, _)| (newer, older))
            .collect();
        edges
            .into_iter()
            .filter(|(newer, older)| {
                let (Ok(n), Ok(o)) = (self.get_memory(*newer), self.get_memory(*older)) else {
                    return false;
                };
                n.memory_type != MemoryType::Correction
                    && n.agent_id == o.agent_id
                    && n.user_id == o.user_id
                    && self
                        .write_inference
                        .looks_like_value_update(&n.content, &o.content)
            })
            .collect()
    }

    /// Have the judge read `pairs` from [`Self::replaced_on_wording`] and bring
    /// back every older memory that is still true beside the newer one.
    /// Conversation turns record what was said and come back without a call.
    /// Returns `(restored, failed)`; a pair whose call failed stays as it was.
    /// Saves nothing by itself: see [`Self::save_rechecked`].
    pub async fn recheck_replaced_with_llm<J: LlmJudge>(
        &self,
        pairs: &[(MemoryId, MemoryId)],
        judge: J,
    ) -> MenteResult<(usize, usize)> {
        let svc = CognitiveLlmService::new(judge);
        let (mut restored, mut failed) = (0usize, 0usize);
        for &(newer, older) in pairs {
            let (Ok(n), Ok(o)) = (self.get_memory(newer), self.get_memory(older)) else {
                continue;
            };
            if !n.stands_alone() && !o.stands_alone() {
                match svc
                    .detect_contradiction(&conflict_summary(&o), &conflict_summary(&n))
                    .await
                {
                    Ok(ContradictionVerdict::Compatible { .. }) => {}
                    Ok(_) => continue,
                    Err(e) => {
                        tracing::warn!(error = %e, "rechecking a replaced memory failed");
                        failed += 1;
                        continue;
                    }
                }
            }
            self.undo_replacement(newer, older)?;
            restored += 1;
        }
        Ok((restored, failed))
    }

    /// Make what [`Self::recheck_replaced_with_llm`] brought back last. Call it
    /// after the last batch, not after each one: it rewrites the whole graph and
    /// index, which takes many seconds on a large database.
    ///
    /// Link removals are not logged. Without this call, or after a crash before
    /// it, the links are there again at the next open, their older memories are
    /// hidden again, and [`Self::replaced_on_wording`] lists the pairs again.
    pub fn save_rechecked(&self) -> MenteResult<()> {
        self.graph().compact();
        self.flush_full()
    }

    /// Make `older` current again after `newer` wrongly replaced it.
    fn undo_replacement(&self, newer: MemoryId, older: MemoryId) -> MenteResult<()> {
        let closed_at: Vec<Option<u64>> = self
            .graph()
            .graph()
            .incoming(older)
            .into_iter()
            .filter(|(from, e)| *from == newer && e.edge_type == EdgeType::Supersedes)
            .map(|(_, e)| e.valid_from)
            .collect();
        // Read again: the judge took seconds, and the memory may have changed.
        let node = self.get_memory(older)?;
        // An end date the replacement did not set is someone else's.
        let ended_by_this = node.valid_until.is_some()
            && closed_at
                .iter()
                .any(|at| at.is_none() || *at == node.valid_until);
        if ended_by_this {
            self.update_memory_fields(
                older,
                &crate::hosting::MemoryPatch {
                    valid_until: Some(None),
                    ..Default::default()
                },
            )?;
        }
        // The rule also cut its confidence by this factor.
        let factor = self
            .cognitive_config
            .inference_config
            .confidence_decay_factor;
        if factor > 0.0 && node.confidence <= factor {
            self.set_memory_confidence(older, (node.confidence / factor).min(1.0))?;
        }
        self.graph()
            .remove_edge_of_type(newer, older, EdgeType::Supersedes);
        Ok(())
    }

    /// True if a Contradicts or Supersedes edge already links `a` and `b` in
    /// either direction, so the conflict sweep never re-judges the same pair.
    fn has_conflict_edge(&self, a: MemoryId, b: MemoryId) -> bool {
        let gm = self.graph();
        let csr = gm.graph();
        let is_conflict = |et: EdgeType| matches!(et, EdgeType::Contradicts | EdgeType::Supersedes);
        if csr.contains_node(a) {
            for (t, e) in csr.outgoing(a) {
                if t == b && is_conflict(e.edge_type) {
                    return true;
                }
            }
        }
        if csr.contains_node(b) {
            for (t, e) in csr.outgoing(b) {
                if t == a && is_conflict(e.edge_type) {
                    return true;
                }
            }
        }
        false
    }
}

/// `(winner, loser)` of two memories after a verdict, or None when both stay:
/// they fit together, or the one to believe is only a suggestion, a plan or
/// someone else's view.
fn which_stands(
    verdict: &ContradictionVerdict,
    a: &MemoryNode,
    b: &MemoryNode,
) -> Option<(MemoryId, MemoryId)> {
    let named = match verdict {
        ContradictionVerdict::Compatible { .. } => return None,
        ContradictionVerdict::Supersedes { winner, .. } => parse_id(winner),
        ContradictionVerdict::Contradicts { stands, .. } => stands.as_deref().and_then(parse_id),
    };
    let version = |n: &MemoryNode| (n.effective_time(), n.created_at);
    let (winner, loser) = match named {
        Some(id) if id == a.id => (a, b),
        Some(id) if id == b.id => (b, a),
        // The judge named neither: the later one is what was said last.
        _ if version(a) > version(b) => (a, b),
        _ => (b, a),
    };
    winner.may_replace(loser).then_some((winner.id, loser.id))
}

/// Whether two texts are the same words in the same order, ignoring case and
/// punctuation.
fn same_words(a: &str, b: &str) -> bool {
    let words = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    words(a) == words(b)
}

fn conflict_summary(n: &MemoryNode) -> MemorySummary {
    MemorySummary {
        id: n.id,
        content: n.content.clone(),
        memory_type: n.memory_type,
        confidence: n.confidence,
        created_at: n.effective_time(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mentedb_cognitive::llm::MockLlmJudge;
    use mentedb_embedding::hash_provider::HashEmbeddingProvider;

    fn open_db(tag: &str) -> (MenteDb, std::path::PathBuf) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "mentedb_llmcons_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&path);
        let db = MenteDb::open_with_embedder(&path, Box::new(HashEmbeddingProvider::new(256)))
            .expect("open db");
        (db, path)
    }

    fn store(db: &MenteDb, agent: AgentId, content: &str, tags: &[&str]) -> MemoryId {
        let emb = db.embed_text(content).unwrap().unwrap();
        let mut node = MemoryNode::new(agent, MemoryType::Semantic, content.to_string(), emb);
        node.tags = tags.iter().map(|t| t.to_string()).collect();
        let id = node.id;
        db.store(node).unwrap();
        id
    }

    fn cluster_of(db: &MenteDb, ids: &[MemoryId]) -> Vec<MemoryNode> {
        ids.iter().map(|id| db.get_memory(*id).unwrap()).collect()
    }

    // Hash embeddings are not semantic, so real near-duplicates fall below any
    // meaningful production floor. A zero floor lets the end-to-end tests
    // exercise the full collect -> judge -> apply path deterministically; the
    // floor itself is a tunable, covered separately by the scope filter test.
    fn loose_floor() -> ConsolidationParams {
        ConsolidationParams {
            similarity_floor: 0.0,
            top_k: 6,
            coverage_min: 0.6,
        }
    }

    #[test]
    fn apply_merge_is_non_destructive() {
        let (db, path) = open_db("merge");
        let agent = AgentId(uuid::Uuid::new_v4());
        let e = store(&db, agent, "uses Rust", &["scope:global"]);
        let n = store(
            &db,
            agent,
            "prefers Rust for systems work",
            &["scope:global"],
        );
        let merged_text = "Uses Rust and prefers Rust for systems work";
        let decision = ConsolidationDecision::Merge {
            merged_content: merged_text.to_string(),
            merged_type: "Semantic".to_string(),
            keep_ids: vec![],
            remove_ids: vec![e.to_string(), n.to_string()],
            reason: "same preference".to_string(),
        };
        let cluster = cluster_of(&db, &[e, n]);
        assert!(db.apply_consolidation(
            &decision,
            &cluster,
            agent,
            UserId::nil(),
            &ConsolidationParams::default()
        ));

        // Sources retained with original content, invalidated.
        assert_eq!(db.get_memory(e).unwrap().content, "uses Rust");
        assert!(db.get_memory(e).unwrap().is_invalidated());
        assert!(db.get_memory(n).unwrap().is_invalidated());

        // Merged memory recallable (identical text is cosine 1.0), sources not.
        let q = db.embed_text(merged_text).unwrap().unwrap();
        let hits = db.recall_similar(&q, 10).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(db.get_memory(hits[0].0).unwrap().content, merged_text);
        assert!(hits.iter().all(|(id, _)| *id != e && *id != n));

        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn apply_dedup_keeps_one_hides_rest() {
        let (db, path) = open_db("dedup");
        let agent = AgentId(uuid::Uuid::new_v4());
        let keep = store(
            &db,
            agent,
            "the user deploys with Terraform to AWS",
            &["scope:global"],
        );
        let dupe = store(&db, agent, "deploys Terraform AWS", &["scope:global"]);
        let decision = ConsolidationDecision::Deduplicate {
            keep_id: keep.to_string(),
            remove_ids: vec![dupe.to_string()],
            reason: "redundant".to_string(),
        };
        let cluster = cluster_of(&db, &[keep, dupe]);
        assert!(db.apply_consolidation(
            &decision,
            &cluster,
            agent,
            UserId::nil(),
            &ConsolidationParams::default()
        ));
        assert!(!db.get_memory(keep).unwrap().is_invalidated());
        assert!(db.get_memory(dupe).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn apply_keep_all_is_noop() {
        let (db, path) = open_db("keepall");
        let agent = AgentId(uuid::Uuid::new_v4());
        let a = store(&db, agent, "likes tea", &["scope:global"]);
        let b = store(&db, agent, "uses Rust", &["scope:global"]);
        let decision = ConsolidationDecision::KeepAll {
            reason: "distinct".to_string(),
        };
        let cluster = cluster_of(&db, &[a, b]);
        assert!(!db.apply_consolidation(
            &decision,
            &cluster,
            agent,
            UserId::nil(),
            &ConsolidationParams::default()
        ));
        assert!(!db.get_memory(a).unwrap().is_invalidated());
        assert!(!db.get_memory(b).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn apply_merge_rejects_information_loss() {
        let (db, path) = open_db("entail");
        let agent = AgentId(uuid::Uuid::new_v4());
        let e = store(
            &db,
            agent,
            "deploys with Terraform to AWS",
            &["scope:global"],
        );
        let n = store(
            &db,
            agent,
            "uses Terraform for infrastructure",
            &["scope:global"],
        );
        let decision = ConsolidationDecision::Merge {
            merged_content: "does some deployment things".to_string(),
            merged_type: "Semantic".to_string(),
            keep_ids: vec![],
            remove_ids: vec![e.to_string(), n.to_string()],
            reason: "x".to_string(),
        };
        let cluster = cluster_of(&db, &[e, n]);
        assert!(!db.apply_consolidation(
            &decision,
            &cluster,
            agent,
            UserId::nil(),
            &ConsolidationParams::default()
        ));
        assert!(!db.get_memory(e).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn consolidate_memories_end_to_end_with_mock_judge() {
        let (db, path) = open_db("e2e");
        let agent = AgentId(uuid::Uuid::new_v4());
        // Near-identical text so the hash embedder clusters them above the floor.
        let e = store(
            &db,
            agent,
            "deploys services to AWS using Terraform",
            &["scope:global"],
        );
        let n = store(
            &db,
            agent,
            "deploys services to AWS using Terraform daily",
            &["scope:global"],
        );
        let merged = "Deploys services to AWS using Terraform daily";
        let response = format!(
            r#"{{"action":"merge","merged_content":"{merged}","merged_type":"Semantic","keep_ids":[],"remove_ids":["{e}","{n}"],"reason":"same"}}"#
        );
        let judge = MockLlmJudge::new(response);
        let count = db
            .consolidate_memories(&[n], judge, &loose_floor())
            .await
            .unwrap();
        assert_eq!(count, 1, "the cluster should consolidate");
        assert!(db.get_memory(e).unwrap().is_invalidated());
        assert!(db.get_memory(n).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn consolidate_memories_refuses_cross_scope() {
        let (db, path) = open_db("scope");
        let agent = AgentId(uuid::Uuid::new_v4());
        // Same text but different scope: a global fact and a project fact must
        // never cluster, so there is nothing for the judge to merge.
        store(
            &db,
            agent,
            "deploys services to AWS using Terraform",
            &["scope:global"],
        );
        let n = store(
            &db,
            agent,
            "deploys services to AWS using Terraform",
            &["scope:project:apex"],
        );
        let judge = MockLlmJudge::new(r#"{"action":"keep_all","reason":"n/a"}"#);
        let count = db
            .consolidate_memories(&[n], judge, &loose_floor())
            .await
            .unwrap();
        assert_eq!(count, 0);
        assert!(!db.get_memory(n).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn a_suggestion_never_retires_or_merges_with_what_the_user_said() {
        use mentedb_core::provenance::{Provenance, SourceKind, Speaker, Status};
        let user = (Speaker::User, Status::Stated);
        let idea = (Speaker::Assistant, Status::Suggested);
        for (by, expected) in [(idea, false), (user, true)] {
            let (db, path) = open_db("origin");
            let agent = AgentId(uuid::Uuid::new_v4());
            let put = |content: &str, (said_by, status): (Speaker, Status)| {
                let emb = db.embed_text(content).unwrap().unwrap();
                let node = MemoryNode::new(agent, MemoryType::Semantic, content.into(), emb)
                    .with_provenance(
                        Provenance::new(SourceKind::Derived, agent)
                            .with_origin(Some(said_by), Some(status)),
                    );
                let id = node.id;
                db.store(node).unwrap();
                id
            };
            let old = put(
                "User prefers tabs for indentation",
                (Speaker::User, Status::Stated),
            );
            let new = put("User prefers spaces for indentation", by);
            let merge = format!(
                r#"{{"action":"merge","merged_content":"User prefers tabs and spaces for indentation","merged_type":"Semantic","keep_ids":[],"remove_ids":["{old}","{new}"],"reason":"same"}}"#
            );
            // The conflict judge runs first: it says the newer one replaced the
            // older. Then the pair is offered for merging.
            let verdict = format!(
                r#"{{"verdict":"supersedes","superseding_id":"{new}","reason":"changed"}}"#
            );
            let params = ConflictDetectionParams {
                check_floor: -1.0,
                near_identical: 1.0,
                ..Default::default()
            };
            db.detect_conflicts_with_llm(&[new], MockLlmJudge::new(verdict), &params, 8)
                .await
                .unwrap();
            assert_eq!(db.get_memory(old).unwrap().is_invalidated(), expected);
            if !expected {
                let merged = db
                    .consolidate_memories(&[new], MockLlmJudge::new(merge), &loose_floor())
                    .await
                    .unwrap();
                assert_eq!(merged, 0, "kept apart");
            }
            drop(db);
            let _ = std::fs::remove_dir_all(&path);
        }
    }

    fn pair(db: &MenteDb, one: &str, other: &str) -> (MemoryId, MemoryId) {
        let agent = AgentId(uuid::Uuid::new_v4());
        let a = store(db, agent, one, &["scope:global"]);
        let b = store(db, agent, other, &["scope:global"]);
        (a, b)
    }

    fn disagree(db: &MenteDb, a: MemoryId, b: MemoryId) {
        db.relate(MemoryEdge {
            source: a,
            target: b,
            edge_type: EdgeType::Contradicts,
            weight: 1.0,
            created_at: now_micros(),
            valid_from: None,
            valid_until: None,
            label: None,
        })
        .unwrap();
    }

    fn linked(db: &MenteDb, from: MemoryId, to: MemoryId, kind: EdgeType) -> bool {
        db.graph()
            .read_graph()
            .outgoing(from)
            .iter()
            .any(|(t, e)| *t == to && e.edge_type == kind)
    }

    /// Loose bands, so that the neighbor found by a hash is judged at all.
    fn any_pair() -> ConflictDetectionParams {
        ConflictDetectionParams {
            check_floor: -1.0,
            near_identical: 1.0,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn a_contradiction_is_settled_and_never_left_open() {
        // The judge believes the older one, then names none, so the later stands.
        for named in [true, false] {
            let (db, path) = open_db("conflict");
            let (a, b) = pair(
                &db,
                "User prefers tabs for indentation",
                "User prefers spaces for indentation",
            );
            let verdict = if named {
                format!(r#"{{"verdict":"contradicts","standing_id":"{a}","reason":"exact"}}"#)
            } else {
                r#"{"verdict":"contradicts","reason":"tabs vs spaces"}"#.to_string()
            };
            let (winner, loser) = if named { (a, b) } else { (b, a) };
            let recorded = db
                .detect_conflicts_with_llm(&[b], MockLlmJudge::new(verdict), &any_pair(), 8)
                .await
                .unwrap();
            assert_eq!(recorded, 1);
            assert!(db.get_memory(loser).unwrap().is_invalidated());
            assert!(!db.get_memory(winner).unwrap().is_invalidated());
            assert!(linked(&db, winner, loser, EdgeType::Supersedes));
            assert_eq!(db.conflict_edge_counts().0, 0, "nothing left to decide");
            drop(db);
            let _ = std::fs::remove_dir_all(&path);
        }
    }

    #[tokio::test]
    async fn a_caller_who_decides_alone_still_gets_both() {
        let (mut db, path) = open_db("flag");
        db.cognitive_config.inference_config.contradiction_policy = ContradictionPolicy::Flag;
        let (a, b) = pair(
            &db,
            "User prefers tabs for indentation",
            "User prefers spaces for indentation",
        );
        let verdict = r#"{"verdict":"contradicts","reason":"tabs vs spaces"}"#;
        for expected in [1, 0] {
            let recorded = db
                .detect_conflicts_with_llm(&[b], MockLlmJudge::new(verdict), &any_pair(), 8)
                .await
                .unwrap();
            assert_eq!(recorded, expected, "judged once");
        }
        assert!(linked(&db, b, a, EdgeType::Contradicts));
        let settled = db
            .settle_conflicts_with_llm(MockLlmJudge::new(verdict), 8)
            .await
            .unwrap();
        assert_eq!(settled, (0, 0));
        assert!(linked(&db, b, a, EdgeType::Contradicts));
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn old_contradictions_are_settled_and_stay_settled() {
        let (db, path) = open_db("settle");
        let (a, b) = pair(&db, "The office is on floor 3", "The office is on floor 5");
        disagree(&db, a, b);
        let failed = db
            .settle_conflicts_with_llm(MockLlmJudge::new("no answer"), 8)
            .await
            .unwrap();
        assert_eq!(failed, (0, 1));
        assert!(
            linked(&db, a, b, EdgeType::Contradicts),
            "tried again later"
        );

        let verdict = format!(r#"{{"verdict":"contradicts","standing_id":"{a}","reason":"x"}}"#);
        let settled = db
            .settle_conflicts_with_llm(MockLlmJudge::new(verdict), 8)
            .await
            .unwrap();
        assert_eq!(settled, (1, 0));
        db.save_rechecked().unwrap();
        drop(db);

        let db =
            MenteDb::open_with_embedder(&path, Box::new(HashEmbeddingProvider::new(256))).unwrap();
        assert!(db.get_memory(b).unwrap().is_invalidated());
        assert!(!db.get_memory(a).unwrap().is_invalidated());
        assert!(linked(&db, a, b, EdgeType::Supersedes));
        assert!(!linked(&db, a, b, EdgeType::Contradicts));
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn a_suspicion_alone_closes_nothing() {
        let (db, path) = open_db("suspect");
        let (moved, database) = pair(
            &db,
            "TaskPilot runs on AWS in Dublin",
            "TaskPilot uses Postgres",
        );
        let fits = MockLlmJudge::new(r#"{"verdict":"compatible","reason":"place and database"}"#);
        let pairs = [(database, moved)];
        assert_eq!(db.judge_suspected_conflicts(&pairs, fits).await.unwrap(), 0);
        assert!(!db.get_memory(moved).unwrap().is_invalidated());

        let yes = || {
            MockLlmJudge::new(format!(
                r#"{{"verdict":"supersedes","superseding_id":"{database}","reason":"x"}}"#
            ))
        };
        assert_eq!(
            db.judge_suspected_conflicts(&pairs, yes()).await.unwrap(),
            1
        );
        assert!(db.get_memory(moved).unwrap().is_invalidated());
        assert_eq!(
            db.judge_suspected_conflicts(&pairs, yes()).await.unwrap(),
            0
        );

        let (_, stranger) = pair(&db, "one", "another");
        let foreign = [(database, stranger)];
        assert_eq!(
            db.judge_suspected_conflicts(&foreign, yes()).await.unwrap(),
            0
        );
        assert!(!db.get_memory(stranger).unwrap().is_invalidated());
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[tokio::test]
    async fn what_fits_together_or_is_over_needs_no_verdict() {
        let (db, path) = open_db("fits");
        let (a, b) = pair(
            &db,
            "Ana works at the hospital",
            "Ben works at the hospital",
        );
        disagree(&db, a, b);
        let (c, d) = pair(&db, "The office is on floor 3", "The office is on floor 5");
        disagree(&db, c, d);
        db.invalidate_memory(c, now_micros()).unwrap();
        // One call allowed: the pair that is over costs none.
        let judge = MockLlmJudge::new(r#"{"verdict":"compatible","reason":"two people"}"#);
        let settled = db.settle_conflicts_with_llm(judge, 1).await.unwrap();
        assert_eq!(settled, (2, 0));
        assert_eq!(db.conflict_edge_counts(), (0, 0));
        for id in [a, b, d] {
            assert!(!db.get_memory(id).unwrap().is_invalidated());
        }
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn purge_removes_conflict_edges_keeps_related() {
        let (db, path) = open_db("purge");
        let agent = AgentId(uuid::Uuid::new_v4());
        let a = store(&db, agent, "fact A", &["scope:global"]);
        let b = store(&db, agent, "fact B", &["scope:global"]);

        let now = now_micros();
        let edge = |et: EdgeType| MemoryEdge {
            source: a,
            target: b,
            edge_type: et,
            weight: 1.0,
            created_at: now,
            valid_from: None,
            valid_until: None,
            label: None,
        };
        db.relate(edge(EdgeType::Contradicts)).unwrap();
        db.relate(edge(EdgeType::Related)).unwrap();
        db.relate(edge(EdgeType::Supersedes)).unwrap();

        let (c, s) = db.purge_inferred_conflicts().unwrap();
        assert_eq!((c, s), (1, 1), "one contradicts + one supersedes removed");

        let g = db.graph().read_graph();
        let out = g.outgoing(a);
        assert!(
            out.iter().all(|(_, e)| e.edge_type != EdgeType::Contradicts
                && e.edge_type != EdgeType::Supersedes),
            "conflict edges must be gone"
        );
        assert!(
            out.iter()
                .any(|(t, e)| *t == b && e.edge_type == EdgeType::Related),
            "the Related sibling must survive the purge"
        );
        drop(g);
        drop(db);
        let _ = std::fs::remove_dir_all(&path);
    }
}
