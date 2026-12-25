# Engine guide

How the engine keeps, ranks and tidies memories, and the Rust calls behind each part. You need none of it to use MenteDB: [`process_turn`](https://mentedb.com/docs/process-turn) does all of this by itself. It is here for when you want to change a setting or use one part alone.

## How recall ranks

1. Vector similarity and keyword match are fused into a relevance from 0 to 1, by how strong each match is rather than by its rank.
2. A turn beside a strong match, or in the same session, gets a small lift (`context_boost`, at most 0.15, three turns per session). Memories without a session are unaffected.
3. Decayed salience settles near ties.
4. When two memories state different values of one fact, the newer comes first. Newer means the later `event_time`: when it was true or happened, if you give one, else when it was stored.

`recall_detailed` returns each hit's ranking `score` and its true cosine `similarity`. Use the similarity, never the score, for a threshold.

Long memories are found by any part of them. A text over 768 bytes gets a vector for each passage of about 512 bytes as well as one for the whole, and comes back once, as similar as its closest passage. Set `CognitiveConfig::passages` to change the sizes, or `max` to 0 to turn it off. `add_missing_passages` does the same for memories stored by earlier versions.

A rule can say when it matters. Give it three to five messages someone might send at such a moment: `MemoryNode::with_situations(["we need a currency field on invoices this sprint", "marketing wants a gift flag on every purchase", "can you put the tax number on customer records?"])` lets "add new columns as nullable first" come up for prompts that share no words with it. With three or more it also stays out of most prompts that only sound similar. The writer supplies the texts; the engine makes no model call. Set `CognitiveConfig::situations` to change how easily a rule wakes, or `max_per_memory` to 0 to turn it off.

A memory can be something to do later: `MemoryNode::with_intention(Intention::when("the 2.4 release is out"))` or `Intention::due(time)`, with situations that show the moment has come. It comes up in context at its time or moment, is then marked shown, and comes up again next time until `change_intention` says it is done, cancelled or moved. `MenteDb::intentions` lists what is open.

A model that keeps its context need not be sent a memory twice. Pass the ids it has seen as `InjectionQuery::exclude_ids`, keep `version_in_view` of each, and `MenteDb::corrections` names those that were edited, replaced or removed since, with what holds now.

Memories used together bring each other along. Pass the reply, or the ids it used, to `record_outcome`: after two replies that drew on the same two memories, finding one brings the other. Being found by the same search teaches nothing, and a memory used with everything is linked to nothing. Set `CognitiveConfig::use_links` to change it, or `enabled` to false to turn it off.

Context recall (`recall_for_injection`, `process_turn`) may find nothing relevant. The bar follows the size of the store: with n memories, a match must be more similar than the best of n unrelated ones would be by chance, or share the query's words. A weaker match brings only the best half or quarter of what was asked for, and one that hardly any answer would be as weak as brings nothing. Past messages never push facts out: a fact takes the place of the message it was drawn from, and part of the places are for facts. Direct searches always return their best matches unless `may_abstain` is set.

## What happens when a memory is stored (automatic)

Each new memory is compared with the most similar ones already stored. Similarity alone cannot tell a reworded copy from a contradiction, so only what the text itself shows is acted on:

| The older memory | What happens |
|---|---|
| Has exactly the same text, from the same source | It is replaced by the new one |
| Is the same sentence with another value, and one of the two is a `Correction` | The correction wins. The other is closed with the time it stopped being true, and a `Supersedes` edge says why |
| Is the same sentence with another value, and neither is a correction | Both stay, linked by a `Related` edge. Recall shows the newer one first |
| Is similar, from 0.6 to 0.85 | A `Related` edge, weighted by the similarity |

Whether two facts in different words contradict each other takes a model that reads both: `consolidate_memories` and `detect_conflicts_with_llm`. Conversation turns are never replaced, they are the record of what was said.

When a memory is superseded (by an LLM verdict or a `Correction`), the engine also halves its confidence and propagates that drop to the memories that depend on it over `Caused` and `Supports` edges, damped at each step (0.9 and 0.5 of the change). `Contradicts` and `Supersedes` edges are not followed by default, so the winning memory is never lowered.

## How memories fade (automatic)

Memory relevance decays over time using an exponential formula:

```
decayed = salience × 2^(-Δt / half_life) + boost × ln(1 + access_count)
```

- **Half-life:** 7 days (configurable)
- **Access boost:** Frequently accessed memories resist decay
- **Reinforcement:** Recalling a memory refreshes its decay clock (it counts as an access), so memories you keep using stay healthy
- **Derive-on-read:** The decayed score is computed from the last-access time on every read, never re-persisted, so a memory decays with real elapsed time regardless of how often the sweep runs
- **A tie breaker at recall:** Relevance ranks results and decayed salience only settles near ties: score = 95% relevance + 5% decayed salience (`recall_salience_weight`). A clearly better match stays above a clearly weaker one, however old it is
- **Queries see the decayed value:** MQL `salience` filters and `ORDER BY salience` compare the current decayed salience, the same number shown as health, never the stored base
- **Floor:** Memories never decay below 0.01
- **Never destructive by decay:** Decay only reorders results. Nothing is deleted by default. Set `archival_config.remove_episodic` (server: `MENTEDB_FORGET_OLD_TURNS=1`) to let the sweep forget old, faded conversation memories

## Merging similar memories (automatic)

Conversation memories that say nearly the same thing are merged into one, once a day, during `process_turn`. There is nothing to call. The originals stay recallable, linked to the merged memory by `Derived` edges. A memory takes part once it is a day old and has been recalled more than twice.

`CognitiveConfig::consolidate_every_hours` changes how often, and 0 turns it off. Each run looks at the newest 1,000 that qualify. In a program that keeps running, call `db.consolidate_if_due()` from a background task so that no turn has to wait for it, or `db.consolidate_similar()` on your own schedule. The server and MenteDB Cloud do it in their scheduled upkeep.

## Configuration

All cognitive features are enabled by default. Toggle individually:

```rust
use mentedb::{MenteDb, CognitiveConfig};

let config = CognitiveConfig {
    write_inference: true,        // auto-edges, contradiction detection
    decay_on_recall: true,        // time-based salience decay
    pain_tracking: true,          // recurring failure warnings
    interference_detection: true, // confusable memory detection
    phantom_tracking: true,       // missing knowledge gap detection
    speculative_cache: true,      // predictive context pre-assembly
    archival_evaluation: true,    // memory lifecycle management
    ..Default::default()
};
let db = MenteDb::open_with_config(std::path::Path::new("./memory"), config)?;
```

## Entities

Most memory systems store flat text strings. When a user says *"I bought a collar for my Golden Retriever like Max"*, a flat system remembers the collar purchase but loses the breed. MenteDB extracts **structured entities** with typed attributes:

```
Entity: MAX (pet)
  breed: Golden Retriever
  linked to: "User bought a collar for their dog Max"
  linked to: "User takes Max to the park on weekends"
```

**How it works** (via the background enrichment pipeline, requires an LLM provider):
1. **Extraction**, The LLM identifies entities (people, pets, places, events, items) and their attributes, even from incidental mentions
2. **Resolution**, Multiple mentions of the same entity are merged: "Max", "my dog", "the Golden Retriever" all resolve to one entity node
3. **Graph linking**, `Derived` edges connect each entity node back to the episodic memories it was extracted from, and same-entity memories are linked with labeled `Related` edges
4. **Retrieval**, Entity nodes are indexed like any memory, so "What breed is my dog?" surfaces the MAX entity (with its breed attribute) through hybrid search; the surrounding subgraph can be walked with an MQL `TRAVERSE` query

So asking *"What breed is my dog?"* retrieves the entity MAX with its breed attribute, even if no single conversation turn explicitly says "my dog is a Golden Retriever".

## Pain Registry

Track recurring failures and surface warnings when similar contexts arise:

```rust
db.record_pain(PainSignal { trigger_keywords: vec!["deploy".into()], .. });
let warnings = db.get_pain_warnings(&["deploy".into(), "production".into()]);
```

## Interference Detection

Find confusable memories and generate disambiguation hints:

```rust
let pairs = db.detect_interference(&retrieved_memories);
for pair in &pairs {
    println!("Confusable: {} ({})", pair.disambiguation, pair.similarity);
}
```

## Phantom Tracking

Find registered names that a text mentions and the known ones lack:

```rust
db.register_entities(&["PostgreSQL", "Kubernetes"]);
let phantoms = db.detect_phantoms("Deploy to Kubernetes", &known, turn_id);
```

## Speculative Cache

Pre-fetch context for predicted topics:

```rust
let predictions = db.predict_next_topics();
db.pre_assemble_speculative(predictions, |topic| { /* build context */ });
let hit = db.try_speculative_hit("database design", Some(&query_embedding));
```

## Entity Resolution

Resolve aliases to canonical names:

```rust
db.add_entity_alias("JS", "JavaScript", 0.95);
let resolved = db.resolve_entity("JS").canonical; // "javascript"
```

## Memory Compression

Keep the sentences closest in meaning to the whole memory:

```rust
let compressed = db.compress_memory(&memory);
println!("Ratio: {:.0}%", compressed.compression_ratio * 100.0);
```

## Archival Evaluation

Evaluate memory lifecycle decisions (keep, archive, delete):

```rust
let decisions = db.evaluate_archival_global()?;
for (id, decision) in decisions {
    match decision {
        ArchivalDecision::Archive => { /* move to cold storage */ },
        ArchivalDecision::Delete => { db.forget(id)?; },
        _ => {}
    }
}
```

## Enrichment

MenteDB includes a 4-phase enrichment pipeline that converts raw conversations into structured knowledge. It is meant to run between conversations, not in the hot path. The engine tracks when enough new memories have accumulated (`needs_enrichment()`, opt in through `CognitiveConfig::enrichment_config`), and the caller runs the pipeline. Cloud runs it for you; on `mentedb-server`, call `POST /v1/enrich`; embedded, call `run_enrichment` yourself (Python: `db.run_enrichment()`).

| Phase | What it does |
|-------|-------------|
| **Batch LLM Extraction** | Converts episodic memories into semantic facts and entity nodes |
| **Entity Linking** | Resolves duplicates and aliases (e.g., "JS" and "JavaScript") via rules + LLM |
| **Community Detection** | Groups related entities by category and generates LLM summaries |
| **User Model** | Builds an always-available user profile from accumulated knowledge |

Enrichment results feed back into `process_turn` context retrieval: richer semantic memories, entity graphs, community summaries, and the user profile all improve recall quality. The pipeline is idempotent and tracks provenance via `source:enrichment` tags, `Derived` edges, and two attributes on every derived memory: `origin: "derived"` and `derived_kind` (`fact`, `entity`, `community` or `profile`). `EnrichmentConfig::copy_source_attributes` names caller attributes (a document id, a channel) copied from the source memories onto what is derived from them, and `EnrichmentConfig::candidate_types` widens the candidates beyond episodic memories. The watermark of the last run is saved in the database directory, so a reopened database continues where it left off.

**Requires an LLM provider** (OpenAI, Anthropic, Ollama, or AWS Bedrock). Without one, the rest of the engine works as usual and enrichment does not run. See [the server variables](SELF_HOSTING.md) for setup.

```rust
// Enable enrichment in Cargo.toml:
// mentedb = { version = "0.49", features = ["enrichment"] }

use mentedb::enrichment::{run_enrichment, EnrichmentResult};

let skip_extraction = false;
let result = run_enrichment(&db, config, &embedder, Some(&cognitive_llm), turn_id, skip_extraction).await;
println!("Stored {} memories, linked {} entities", result.memories_stored, result.sync_linked + result.llm_linked);
```
