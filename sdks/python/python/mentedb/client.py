"""High-level Python client for MenteDB."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Optional

from mentedb._mentedb_python import MenteDB as _MenteDB
from mentedb.types import EdgeType, MemoryType


def _ns(obj):
    """Recursively turn dicts into attribute-accessible namespaces so that,
    for example, ``result.context[0].content`` works. Mirrors the hosted
    client, keeping the embedded and hosted process_turn results identical.
    """
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_ns(v) for v in obj]
    return obj


class MenteDB:
    """The mind database for AI agents.

    Use as a context manager or call ``close()`` explicitly when done::

        with MenteDB("./data") as db:
            mid = db.store("the sky is blue")

    For real semantic search, pass an embedding provider::

        with MenteDB("./data", embedding_provider="openai", embedding_api_key="sk-...") as db:
            mid = db.store("the sky is blue")
            results = db.search_text("sky color", k=5)
    """

    def __init__(
        self,
        data_dir: str = "./mentedb-data",
        embedding_provider: str | None = None,
        embedding_api_key: str | None = None,
        embedding_model: str | None = None,
        dimension: int | None = None,
        injection_overrides: dict[str, float] | None = None,
    ):
        self._db = _MenteDB(
            data_dir,
            embedding_provider=embedding_provider,
            embedding_api_key=embedding_api_key,
            embedding_model=embedding_model,
            dimension=dimension,
            injection_overrides=injection_overrides,
        )

    def process_turn(
        self,
        user_message: str,
        assistant_response: str | None = None,
        turn_id: int = 0,
        project_context: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        """Process a conversation turn through the full cognitive pipeline.

        The primary API. One call embeds the message, runs hybrid recall, stores
        the turn and links it to what is related, and returns attention-ordered
        context. A new ``session_id`` opens with the latest work and what matters
        most about the user. Returns an object with
        ``context`` (memories for your prompt), ``contradiction_count``, and more.

        ``agent_id`` and ``user_id`` are orthogonal owner scopes: the turn's
        memories are owned by that (user_id, agent_id), and recall for one owner
        never returns another's. Leave both unset for a single-owner (global) app.
        """
        result = self._db.process_turn(
            user_message,
            assistant_response,
            turn_id,
            project_context,
            agent_id,
            session_id,
            user_id,
        )
        return _ns(result) if isinstance(result, dict) else result

    def store(
        self,
        content: str,
        memory_type: str | MemoryType = MemoryType.EPISODIC,
        embedding: list[float] | None = None,
        agent_id: str | None = None,
        tags: list[str] | None = None,
        created_at: int | None = None,
        session_id: str | None = None,
        source: str | None = None,
        source_ref: str | None = None,
        event_time: int | None = None,
        situations: list[str] | None = None,
        said_by: str | None = None,
        status: str | None = None,
        when: str | None = None,
        due: int | None = None,
        expires: int | None = None,
        user_id: str | None = None,
    ) -> str:
        """Store a memory and return its UUID.

        Without ``agent_id`` the memory belongs to no agent and every agent
        sees it, and without ``user_id`` every user does. Pass one to keep it
        private to that agent or user.

        Optionally set created_at (microsecond timestamp) to place the memory
        at a specific point in time for temporal filtering.

        ``session_id``, ``source`` (``chat``, ``file``, ``api``, ``mcp``,
        ``import``, or another name; default ``api``) and ``source_ref`` (a
        file path, URL or message id) are recorded as the memory's provenance
        when it is first written, and never change afterwards. See
        docs/PROVENANCE.md.

        ``event_time`` (microsecond timestamp) is when what the memory says
        happened or became true, when that differs from when it is stored. Of
        two values of the same fact, the one with the later event time is the
        current one.

        ``situations`` says when the memory would matter, best as
        three to five messages someone might send at such a moment, like "we
        need a currency field on invoices this sprint". A rule then comes up in ``recall_for_injection`` in the
        situations it is for, even when they share no words with it, and stays
        out of the way otherwise.

        ``said_by`` (``user``, ``assistant`` or ``other``) is whose word it is
        and ``status`` (``stated``, ``planned``, ``suggested``, ``quoted`` or
        ``rejected``) how it was meant. Leave out what is not known.

        ``when`` or ``due`` make it something to do later, see
        :meth:`intentions`. ``when`` is the moment it is for in words, like
        "the release is out"; ``situations`` then are messages someone might
        send once it has come. ``due`` is a time in microseconds. It comes up
        in ``recall_for_injection`` at that moment or from that time on, until
        it is marked done or cancelled, or until ``expires`` (30 days after
        ``due`` when left out).
        """
        if isinstance(memory_type, MemoryType):
            memory_type = memory_type.value
        return self._db.store(
            content, memory_type, embedding, agent_id, tags, created_at,
            session_id, source, source_ref, event_time, situations,
            said_by, status, when, due, expires, user_id,
        )

    def intentions(self, closed: bool = False, agent_id: str | None = None) -> list[dict]:
        """The things to do later: open ones by their time, then the newest
        first. With ``closed``, those done, cancelled and expired follow."""
        return self._db.intentions(closed, agent_id)

    def change_intention(
        self,
        memory_id: str,
        state: str,
        when: str | None = None,
        due: int | None = None,
        situations: list[str] | None = None,
    ) -> dict:
        """Say what became of something to do later.

        ``state`` is ``done``, ``cancelled``, ``waiting`` (open again) or
        ``moved``, which needs the new ``when`` or ``due``. Being shown is not
        being done: until one of these is said it comes up again.
        """
        return self._db.change_intention(memory_id, state, when, due, situations)

    def corrections(self, in_view: dict[str, str], agent_id: str | None = None) -> list[dict]:
        """Which memories in front of a model say something else now.

        ``in_view`` maps the id of each memory shown to the ``version`` that
        ``recall_for_injection`` returned with it. Each result has ``id``,
        ``change`` (``edited``, ``replaced``, ``ended`` or ``removed``),
        ``version`` (keep it instead, and the change is told once) and ``now``,
        the memory that holds, or None.
        """
        return self._db.corrections(in_view, agent_id)

    def record_outcome(
        self,
        shown: list[str],
        reply: str | None = None,
        used: list[str] | None = None,
    ) -> tuple[int, int]:
        """Report what became of the memories shown for a prompt.

        ``shown`` are the ids the model was given, ``reply`` is what it
        answered and ``used`` the ids known to have been used, if any.
        Memories that one reply drew on, more than once, bring each other
        along in later searches. Returns how many were counted as shown and
        as used.
        """
        return self._db.record_outcome(shown, reply, used)

    def recall(self, query: str, agent_id: str | None = None,
               user_id: str | None = None):
        """Recall memories using an MQL query string.

        ``agent_id`` and ``user_id`` limit it to their own memories and shared
        ones; left out, it reads everybody's.
        """
        return self._db.recall(query, agent_id, user_id)

    def ingest_agent_file(self, content: str, agent_id: str | None = None,
                          source_tag: str | None = None,
                          sync: bool | None = None) -> dict:
        """Ingest an agent instruction file (CLAUDE.md, AGENTS.md,
        .cursorrules) as individual memories.

        Atomic statements with section provenance, action trigger tags where
        rules govern an action (``trigger:git-commit``), nothing pinned to
        every turn. Re ingesting keeps memory in sync with the file: new
        rules are stored, unchanged rules deduplicate, edited rules replace
        their old version, and rules deleted from the file are forgotten
        (``sync=False`` turns removal off; give each file its own
        ``source_tag`` when several files share one agent). Returns the
        ingest report as a dict, including ``removed``.
        """
        return self._db.ingest_agent_file(content, agent_id, source_tag, sync)

    def recall_similar(self, embedding: list[float], k: int = 10) -> list[tuple[str, float]]:
        """Nearest neighbours for an explicit embedding, any embedding space."""
        return self._db.recall_similar(embedding, k)

    def recall_for_injection(self, query: str, k: int = 8,
                             agent_id: str | None = None,
                             query_embedding: list[float] | None = None,
                             report: bool = False,
                             exclude_ids: list[str] | None = None,
                             user_id: str | None = None) -> list[dict] | dict:
        """Injection ready context for a turn: relevance, pins, mode rules.

        The same selection get_injection_context serves in production, with
        content, reason (relevant, pinned, mode_rule, situation, or due and
        moment for something to do later), score, tags, and the version to
        keep for :meth:`corrections`. ``exclude_ids`` are left out: what the
        model has in front of it already. Give ``user_id`` when an agent has
        several users: without it the memories of all of them count.

        With ``report=True`` returns a dict: ``items`` (that list),
        ``omitted_pins`` (pinned memories left out because they expired or
        went over the limits, with the reason) and ``abstained`` (True when no
        memory stood out from unrelated ones).
        """
        return self._db.recall_for_injection(
            query, k, agent_id, query_embedding, report, exclude_ids, user_id,
        )

    def recall_for_action(self, trigger: str, agent_id: str | None = None,
                          k: int = 6, user_id: str | None = None) -> list[dict]:
        """Standing rules that bear on what the agent is about to do.

        ``trigger`` says it in plain words. Rules are found by meaning and by
        shared words, the strongest first, and replaced ones are left out.
        ``user_id`` limits them to that user's rules and the shared ones.
        """
        return self._db.recall_for_action(trigger, agent_id, k, user_id)

    def embed(self, text: str) -> list[float]:
        """Embed a single text with the configured provider (hash fallback).

        Useful to time embedding separately from the engine search, or to
        precompute a vector to pass to ``store(embedding=...)``.
        """
        return self._db.embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts in one provider call, returned in input order.

        Remote providers accept many inputs per request, so batching amortizes
        the network round trip that otherwise dominates per item insert latency:
        embed a batch, then ``store(content, embedding=vec)`` for each.
        """
        return self._db.embed_batch(texts)

    def search(self, embedding: list[float], k: int = 10):
        """Vector similarity search over a precomputed embedding.

        Identical engine path to ``search_text`` without the embedding step,
        so timing this isolates engine latency from provider round trips.
        """
        return self._db.search(embedding, k)

    def search_text(self, query: str, k: int = 10, tags: list[str] | None = None,
                    after: int | None = None, before: int | None = None,
                    session_id: str | None = None, source: str | None = None):
        """Text-based similarity search using the configured embedding provider.

        Optionally filter by tags (AND) and by time (microsecond timestamps, one
        of ``after`` and ``before`` or both),
        and by provenance: only memories written in ``session_id`` and/or from
        ``source``.
        """
        return self._db.search_text(query, k, tags, after, before, session_id, source)

    def search_hybrid(self, query: str, k: int = 10,
                      query_embedding: list[float] | None = None,
                      agent_id: str | None = None, user_id: str | None = None,
                      tags: list[str] | None = None, project: str | None = None,
                      as_of: int | None = None, context_boost: bool | None = None,
                      salience_weight: float | None = None, may_abstain: bool = False):
        """Vector and keyword search ranked by relevance.

        Each result has ``score`` (orders this result list) and ``similarity``
        (the cosine, the value to compare with a threshold). ``as_of`` recalls
        what was known at that microsecond timestamp. ``context_boost=False``
        turns off the weak lift for turns beside a match, ``salience_weight``
        (0 to 1) sets how much freshness and use count, and ``may_abstain``
        allows an empty result when nothing stands out.
        """
        return self._db.search_hybrid(
            query, k, query_embedding, agent_id, user_id, tags, project, as_of,
            context_boost, salience_weight, may_abstain,
        )

    def search_multi(self, queries: list[str], k: int = 10, tags: list[str] | None = None,
                     before: int | None = None):
        """Multi-query search with Reciprocal Rank Fusion.

        Searches for each query separately and merges results via RRF
        for broader recall across different semantic aspects.
        Optionally filters by tags and/or time (before timestamp in microseconds).
        """
        return self._db.search_multi(queries, k, tags, before)

    def search_expanded(self, query: str, k: int = 10, provider: str | None = None,
                        tags: list[str] | None = None, tags_or: bool = False,
                        before: int | None = None):
        """Search for everything a question needs, and answer it.

        One LLM call reads the question: what to search for, the time it is
        about, and whether every matching memory is needed. The memories
        found are ranked together, and an answer written from them comes
        first in the results, stored as a memory tagged ``synthesis:true``.
        When the LLM fails, the result is a plain recall.

        ``before`` (microseconds) is when the question was asked, so that
        "last week" can be resolved; now by default. It filters nothing.
        When tags_or=True, matches memories with ANY of the given tags (OR mode).
        """
        return self._db.search_expanded(query, k, provider, tags, tags_or, before)

    def get_memory(self, memory_id: str):
        """Retrieve a single memory by its UUID.

        The dict includes its owners, ``agent_id`` and ``user_id`` (all zeros
        when it belongs to none), and ``provenance``: ``session_id``, ``source``,
        ``source_ref``, ``written_by``, ``written_at``, ``derived_from``,
        ``said_by`` and ``status``, or None for a memory written before provenance existed.
        """
        return self._db.get_memory(memory_id)

    def memory_ids_in_session(self, session_id: str) -> list[str]:
        """Ids of every memory written in ``session_id``."""
        return self._db.memory_ids_in_session(session_id)

    def relate(
        self,
        source: str,
        target: str,
        edge_type: str | EdgeType = EdgeType.RELATED,
        weight: float = 1.0,
        valid_from: int | None = None,
        valid_until: int | None = None,
    ):
        """Add a relationship between two memories.

        valid_from / valid_until are optional bi-temporal bounds (microsecond
        timestamps) for the wall-clock window in which the relationship holds.
        Leave them as None for an edge that is valid for all time.
        """
        if isinstance(edge_type, EdgeType):
            edge_type = edge_type.value
        self._db.relate(source, target, edge_type, weight, valid_from, valid_until)

    def forget(self, memory_id: str):
        """Remove a memory by its UUID."""
        self._db.forget(memory_id)

    def erase(
        self, memory_id: str, include_sources: bool = False, verify: bool = True
    ) -> dict:
        """Verified erase: remove the memory, everything derived from it, and
        every copy of their bytes in the database directory.

        ``include_sources`` also erases what the memory was derived from.
        ``verify`` scans every file afterwards. Returns the erasure receipt
        (ids, SHA-256 hashes, the scrub steps, and the scan result with
        ``residual_found``), never the content. See docs/FORGETTING.md.
        """
        return json.loads(self._db.erase(memory_id, include_sources, verify))

    def erase_session(
        self, session_id: str, include_sources: bool = False, verify: bool = True
    ) -> dict:
        """Verified erase of every memory written in ``session_id`` and
        everything derived from them, in one erase.

        Returns one combined receipt: ``requested`` (the session's memories),
        ``erased`` (with derived ones), the scrub steps, and the scan result
        with ``residual_found``. A session with no memories returns an empty
        receipt. See docs/PROVENANCE.md.
        """
        return json.loads(self._db.erase_session(session_id, include_sources, verify))

    def ingest(
        self,
        conversation: str,
        provider: str | None = None,
        agent_id: str | None = None,
        user_id: str | None = None,
    ) -> dict:
        """Extract memories from a conversation using the LLM pipeline and store them.

        Requires MENTEDB_LLM_PROVIDER and MENTEDB_LLM_API_KEY env vars,
        or pass provider ("openai", "anthropic", "ollama") explicitly.

        Returns a dict with memories_stored, rejected_low_quality, stored_ids, etc.
        """
        return self._db.ingest(conversation, provider, agent_id, user_id)

    def extract(
        self,
        conversation: str,
        provider: str | None = None,
    ) -> list[dict]:
        """Extract memories from a conversation without storing them.

        Returns a list of dicts with content, memory_type, tags, confidence,
        embedding_key. Use with store_extracted() for parallel workflows.
        The GIL is released during the HTTP call.
        """
        return self._db.extract(conversation, provider)

    def store_extracted(
        self,
        memories: list[dict],
        agent_id: str | None = None,
    ) -> dict:
        """Store pre-extracted memories (from extract()) into the database.

        Returns a dict with stored_ids.
        """
        return self._db.store_extracted(memories, agent_id)

    def build_communities(self) -> list[str]:
        """Build community summaries for entity clusters.

        Groups entities by shared categories and generates LLM summaries
        for each cluster (e.g., "User's health devices: Fitbit, hearing aids...").
        Returns a list of stored community summary memory IDs.
        """
        return self._db.build_communities()

    def run_enrichment(self, provider: str | None = None, current_turn: int = 0, skip_extraction: bool = False) -> dict:
        """Run the full 4-phase sleeptime enrichment pipeline.

        Phases:
          1. Batch LLM extraction — episodic memories → semantic + entities
          2. Entity linking — rule-based + LLM resolution
          3. Community detection — category clustering + LLM summaries
          4. User model — always-scoped profile from all knowledge

        When skip_extraction=True, Phase 1 is skipped (useful when
        memories have already been extracted during ingest).

        Requires MENTEDB_LLM_PROVIDER and MENTEDB_LLM_API_KEY env vars.
        Returns a dict with enrichment statistics.
        """
        return self._db.run_enrichment(provider=provider, current_turn=current_turn, skip_extraction=skip_extraction)

    def needs_enrichment(self) -> bool:
        """Check if enrichment is pending."""
        return self._db.needs_enrichment()

    def link_entities(self) -> dict:
        """Link entities across sessions by name + embedding similarity."""
        return self._db.link_entities()

    def entity_memories(self) -> list:
        """Get all entity memory nodes."""
        return self._db.entity_memories()

    def close(self):
        """Flush and close the database."""
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
