# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.57.4](https://github.com/nambok/mentedb/compare/mentedb-v0.57.3...mentedb-v0.57.4) - 2026-12-28

### Fixed

- a memory with an end to come can be replaced before it ([#646](https://github.com/nambok/mentedb/pull/646))

## [0.57.3](https://github.com/nambok/mentedb/compare/mentedb-v0.57.2...mentedb-v0.57.3) - 2026-12-28

### Fixed

- a change closes every copy of the old fact ([#644](https://github.com/nambok/mentedb/pull/644))

## [0.57.2](https://github.com/nambok/mentedb/compare/mentedb-v0.57.1...mentedb-v0.57.2) - 2026-12-28

### Fixed

- a memory merged with its copy is not reported as ended ([#642](https://github.com/nambok/mentedb/pull/642))

## [0.57.1](https://github.com/nambok/mentedb/compare/mentedb-v0.57.0...mentedb-v0.57.1) - 2026-12-28

### Other

- the vector indexes take about a third of the memory ([#640](https://github.com/nambok/mentedb/pull/640))

## [0.57.0](https://github.com/nambok/mentedb/compare/mentedb-v0.56.0...mentedb-v0.57.0) - 2026-12-28

### Other

- an erase overwrites and checks its files several pieces at a time ([#633](https://github.com/nambok/mentedb/pull/633))

## [0.56.0](https://github.com/nambok/mentedb/compare/mentedb-v0.55.3...mentedb-v0.56.0) - 2026-12-28

### Added

- what was forgotten does not come back by itself ([#631](https://github.com/nambok/mentedb/pull/631))
- keep on record what happened to a memory, and never mix users in a search ([#630](https://github.com/nambok/mentedb/pull/630))

## [0.55.3](https://github.com/nambok/mentedb/compare/mentedb-v0.55.2...mentedb-v0.55.3) - 2026-12-28

### Added

- a list shows what is true now, and a query that is not understood is an error ([#627](https://github.com/nambok/mentedb/pull/627))

## [0.55.2](https://github.com/nambok/mentedb/compare/mentedb-v0.55.1...mentedb-v0.55.2) - 2026-12-28

### Fixed

- a fact that was replaced is closed, not only linked ([#625](https://github.com/nambok/mentedb/pull/625))

## [0.55.1](https://github.com/nambok/mentedb/compare/mentedb-v0.55.0...mentedb-v0.55.1) - 2026-12-27

### Added

- a memory that was missed learns the moment it was needed at ([#622](https://github.com/nambok/mentedb/pull/622))

## [0.55.0](https://github.com/nambok/mentedb/compare/mentedb-v0.54.4...mentedb-v0.55.0) - 2026-12-27

### Added

- a thing with a new name is found by both names ([#620](https://github.com/nambok/mentedb/pull/620))

## [0.54.4](https://github.com/nambok/mentedb/compare/mentedb-v0.54.3...mentedb-v0.54.4) - 2026-12-27

### Added

- the extractor sees what is known, and a project can be told from first to last ([#618](https://github.com/nambok/mentedb/pull/618))

## [0.54.3](https://github.com/nambok/mentedb/compare/mentedb-v0.54.2...mentedb-v0.54.3) - 2026-12-27

### Added

- a change marks the memories that leaned on the old fact ([#616](https://github.com/nambok/mentedb/pull/616))

## [0.54.2](https://github.com/nambok/mentedb/compare/mentedb-v0.54.1...mentedb-v0.54.2) - 2026-12-27

### Fixed

- a rule answers a question about it ([#614](https://github.com/nambok/mentedb/pull/614))

## [0.54.1](https://github.com/nambok/mentedb/compare/mentedb-v0.54.0...mentedb-v0.54.1) - 2026-12-27

### Fixed

- a change reaches every memory that tells the old fact, and is found through it ([#612](https://github.com/nambok/mentedb/pull/612))

## [0.54.0](https://github.com/nambok/mentedb/compare/mentedb-v0.53.4...mentedb-v0.54.0) - 2026-12-26

### Fixed

- replacing a memory keeps what still holds of it ([#610](https://github.com/nambok/mentedb/pull/610))

## [0.53.4](https://github.com/nambok/mentedb/compare/mentedb-v0.53.3...mentedb-v0.53.4) - 2026-12-26

### Fixed

- a shared common name does not make a message newer news ([#608](https://github.com/nambok/mentedb/pull/608))

## [0.53.2](https://github.com/nambok/mentedb/compare/mentedb-v0.53.1...mentedb-v0.53.2) - 2026-12-25

### Fixed

- past messages no longer push facts out of recall ([#603](https://github.com/nambok/mentedb/pull/603))

## [0.53.1](https://github.com/nambok/mentedb/compare/mentedb-v0.53.0...mentedb-v0.53.1) - 2026-12-25

### Fixed

- return the best few memories when the best match is weak ([#600](https://github.com/nambok/mentedb/pull/600))

## [0.53.0](https://github.com/nambok/mentedb/compare/mentedb-v0.52.0...mentedb-v0.53.0) - 2026-12-24

### Added

- settle contradictions instead of leaving them open ([#597](https://github.com/nambok/mentedb/pull/597))

## [0.52.0](https://github.com/nambok/mentedb/compare/mentedb-v0.51.1...mentedb-v0.52.0) - 2026-12-24

### Added

- return a plausible match instead of nothing, and the closest rules of a mode ([#594](https://github.com/nambok/mentedb/pull/594))

## [0.51.0](https://github.com/nambok/mentedb/compare/mentedb-v0.50.2...mentedb-v0.51.0) - 2026-12-24

### Added

- [**breaking**] a new conversation picks up where the last one ended ([#588](https://github.com/nambok/mentedb/pull/588))

## [0.50.2](https://github.com/nambok/mentedb/compare/mentedb-v0.50.1...mentedb-v0.50.2) - 2026-12-23

### Fixed

- recheck of replaced memories saves once, not after every batch ([#585](https://github.com/nambok/mentedb/pull/585))

## [0.50.1](https://github.com/nambok/mentedb/compare/mentedb-v0.50.0...mentedb-v0.50.1) - 2026-12-23

### Fixed

- update libraries, and refuse an empty token secret ([#583](https://github.com/nambok/mentedb/pull/583))

## [0.50.0](https://github.com/nambok/mentedb/compare/mentedb-v0.49.0...mentedb-v0.50.0) - 2026-12-23

### Fixed

- links stay fast before they are folded in, similar memories merge once a day, and a shorter README ([#581](https://github.com/nambok/mentedb/pull/581))

## [0.49.0](https://github.com/nambok/mentedb/compare/mentedb-v0.48.1...mentedb-v0.49.0) - 2026-12-23

### Added

- [**breaking**] rank by relevance, recall by situation, reminders and corrections ([#578](https://github.com/nambok/mentedb/pull/578))

## [0.48.1](https://github.com/nambok/mentedb/compare/mentedb-v0.48.0...mentedb-v0.48.1) - 2026-11-15

### Fixed

- bump zip to 9.4.1 in the python sdk lockfile and drop the beta banner ([#542](https://github.com/nambok/mentedb/pull/542))

## [0.48.0](https://github.com/nambok/mentedb/compare/mentedb-v0.47.1...mentedb-v0.48.0) - 2026-11-09

### Added

- write-time provenance with session erase ([#541](https://github.com/nambok/mentedb/pull/541))
- memory tool endpoint in mentedb-server and SDKs ([#540](https://github.com/nambok/mentedb/pull/540))

## [0.47.1](https://github.com/nambok/mentedb/compare/mentedb-v0.47.0...mentedb-v0.47.1) - 2026-11-06

### Fixed

- storing a memory again frees its old record, so a delete stays deleted ([#534](https://github.com/nambok/mentedb/pull/534))

### Other

- update Cargo.toml dependencies

## [0.47.0](https://github.com/nambok/mentedb/compare/mentedb-v0.46.0...mentedb-v0.47.0) - 2026-11-05

### Fixed

- erase never leaves a copy of a vector in the index ([#530](https://github.com/nambok/mentedb/pull/530))

## [0.46.0](https://github.com/nambok/mentedb/compare/mentedb-v0.45.0...mentedb-v0.46.0) - 2026-11-05

### Added

- verified erase with cascade, on-disk scrub and receipt ([#527](https://github.com/nambok/mentedb/pull/527))

### Other

- *(deps)* upgrade tonic 0.14, prometheus 0.14, sha2 0.11, rcgen 0.14 ([#518](https://github.com/nambok/mentedb/pull/518))

## [0.45.0](https://github.com/nambok/mentedb/compare/mentedb-v0.44.1...mentedb-v0.45.0) - 2026-10-30

### Other

- *(storage)* store memories as compact records in 512 byte blocks instead of one 64 KB page each ([#514](https://github.com/nambok/mentedb/pull/514))

## [0.43.2](https://github.com/nambok/mentedb/compare/mentedb-v0.43.1...mentedb-v0.43.2) - 2026-10-23

### Other

- *(deps)* bump cargo minor and patch versions and adapt to openraft 0.10.0-alpha.37 ([#503](https://github.com/nambok/mentedb/pull/503))

## [0.43.0](https://github.com/nambok/mentedb/compare/mentedb-v0.42.1...mentedb-v0.43.0) - 2026-10-19

### Added

- propagate write inference confidence drops along dependency edges on both write paths ([#491](https://github.com/nambok/mentedb/pull/491))

## [0.42.1](https://github.com/nambok/mentedb/compare/mentedb-v0.42.0...mentedb-v0.42.1) - 2026-10-19

### Other

- warm the salience decay input cache off the request path and keep it across quick close ([#489](https://github.com/nambok/mentedb/pull/489))

## [0.42.0](https://github.com/nambok/mentedb/compare/mentedb-v0.41.1...mentedb-v0.42.0) - 2026-10-19

### Other

- ORDER BY salience DESC LIMIT loads only the top candidates ([#487](https://github.com/nambok/mentedb/pull/487))

## [0.41.1](https://github.com/nambok/mentedb/compare/mentedb-v0.41.0...mentedb-v0.41.1) - 2026-10-19

### Fixed

- MQL salience filters and sorts on the current decayed value ([#484](https://github.com/nambok/mentedb/pull/484))

## [0.41.0](https://github.com/nambok/mentedb/compare/mentedb-v0.40.0...mentedb-v0.41.0) - 2026-10-19

### Added

- server hosting gaps: memory updates, scoped ops, shutdown, auth scopes, batch read and MQL filter fixes ([#481](https://github.com/nambok/mentedb/pull/481))

### Fixed

- find a memory again after it is stored under a removed or live id ([#479](https://github.com/nambok/mentedb/pull/479))

## [0.40.0](https://github.com/nambok/mentedb/compare/mentedb-v0.39.2...mentedb-v0.40.0) - 2026-10-19

### Other

- open from a persisted page map and scan MQL filters through the index ([#478](https://github.com/nambok/mentedb/pull/478))
- correct README, VISION and CONTRIBUTING claims against main ([#462](https://github.com/nambok/mentedb/pull/462))

## [0.39.2](https://github.com/nambok/mentedb/compare/mentedb-v0.39.1...mentedb-v0.39.2) - 2026-10-19

### Fixed

- find pinned rules through the tag index instead of loading every memory ([#475](https://github.com/nambok/mentedb/pull/475))

## [0.39.0](https://github.com/nambok/mentedb/compare/mentedb-v0.38.0...mentedb-v0.39.0) - 2026-10-18

### Added

- per tenant databases, scoped tokens, HTTPS, Bedrock on the task role and the full engine API in the server ([#469](https://github.com/nambok/mentedb/pull/469))

### Fixed

- never reopen a database while its old handle is closing, and report skipped duplicates instead of a missing id ([#470](https://github.com/nambok/mentedb/pull/470))

## [0.38.0](https://github.com/nambok/mentedb/compare/mentedb-v0.37.3...mentedb-v0.38.0) - 2026-10-18

### Added

- magnitude-aware hybrid fusion behind a flag ([#425](https://github.com/nambok/mentedb/pull/425))

### Fixed

- take the page map and graph locks in one order and build speculative entries outside the cache lock ([#454](https://github.com/nambok/mentedb/pull/454))
- write index snapshots atomically and rebuild unreadable ones from storage on open ([#449](https://github.com/nambok/mentedb/pull/449))
- keep the topic embedding on speculative cache entries and log why topics are dropped ([#448](https://github.com/nambok/mentedb/pull/448))
- route sharded requests to the lease holder, and never recount dashboard counts on the request path ([#447](https://github.com/nambok/mentedb/pull/447))
- size the LLM output budget for thinking models and fail loudly when it runs out ([#465](https://github.com/nambok/mentedb/pull/465))

### Other

- rank active mode rules from cached probes and load only the ones kept ([#460](https://github.com/nambok/mentedb/pull/460))
- guard mode probe loads per memory so a busy account still caches them ([#459](https://github.com/nambok/mentedb/pull/459))
- cache mode activation probes so injection recall stops loading every trigger memory ([#458](https://github.com/nambok/mentedb/pull/458))
- log phase timings and memory loads for slow injection recalls ([#457](https://github.com/nambok/mentedb/pull/457))
- default to Claude Haiku 5.5 and Sonnet 5.5, drop temperature on the Anthropic path ([#461](https://github.com/nambok/mentedb/pull/461))

## [0.37.3](https://github.com/nambok/mentedb/compare/mentedb-v0.37.2...mentedb-v0.37.3) - 2026-08-04

### Added

- recall_recent for a recency channel separate from semantic recall ([#422](https://github.com/nambok/mentedb/pull/422))

## [0.37.2](https://github.com/nambok/mentedb/compare/mentedb-v0.37.1...mentedb-v0.37.2) - 2026-07-31

### Added

- oldest-first temporal browse so oldest and contextual sorts never scan ([#419](https://github.com/nambok/mentedb/pull/419))

## [0.37.1](https://github.com/nambok/mentedb/compare/mentedb-v0.37.0...mentedb-v0.37.1) - 2026-07-31

### Added

- index memory type and owner for O(matches) browse filters ([#417](https://github.com/nambok/mentedb/pull/417))

## [0.37.0](https://github.com/nambok/mentedb/compare/mentedb-v0.36.2...mentedb-v0.37.0) - 2026-07-31

### Added

- O(1) dashboard stats snapshot and maintained conflict-edge list ([#415](https://github.com/nambok/mentedb/pull/415))

## [0.36.2](https://github.com/nambok/mentedb/compare/mentedb-v0.36.1...mentedb-v0.36.2) - 2026-07-30

### Added

- persist scope counts + a per-tenant blob store (cold O(1)) ([#413](https://github.com/nambok/mentedb/pull/413))

## [0.36.1](https://github.com/nambok/mentedb/compare/mentedb-v0.35.3...mentedb-v0.36.1) - 2026-07-30

### Added

- O(1) scope counts for the dashboard (type/owner/scope/project) ([#408](https://github.com/nambok/mentedb/pull/408))

### Other

- release v0.35.4 ([#407](https://github.com/nambok/mentedb/pull/407))

## [0.36.0](https://github.com/nambok/mentedb/compare/mentedb-v0.35.3...mentedb-v0.36.0) - 2026-07-30

### Added

- O(1) scope counts for the dashboard (type/owner/scope/project) ([#408](https://github.com/nambok/mentedb/pull/408))

## [0.35.3](https://github.com/nambok/mentedb/compare/mentedb-v0.35.2...mentedb-v0.35.3) - 2026-07-30

### Other

- O(1) conflict counts via a maintained per-type edge count ([#406](https://github.com/nambok/mentedb/pull/406))

## [0.35.2](https://github.com/nambok/mentedb/compare/mentedb-v0.35.0...mentedb-v0.35.2) - 2026-07-30

### Added

- index-backed reads for the dashboard (newest, tag, conflict counts) ([#402](https://github.com/nambok/mentedb/pull/402))

### Other

- release v0.35.1 ([#400](https://github.com/nambok/mentedb/pull/400))

## [0.35.1](https://github.com/nambok/mentedb/compare/mentedb-v0.35.0...mentedb-v0.35.1) - 2026-07-30

### Added

- index-backed reads for the dashboard (newest, tag, conflict counts) ([#402](https://github.com/nambok/mentedb/pull/402))

## [0.35.0](https://github.com/nambok/mentedb/compare/mentedb-v0.34.0...mentedb-v0.35.0) - 2026-07-29

### Fixed

- violated-rule escalation actually re-ranks injection ([#399](https://github.com/nambok/mentedb/pull/399))

## [0.34.0](https://github.com/nambok/mentedb/compare/mentedb-v0.33.0...mentedb-v0.34.0) - 2026-07-28

### Added

- action recall is hybrid, keyword path survives a weak embedder ([#396](https://github.com/nambok/mentedb/pull/396))

## [0.33.0](https://github.com/nambok/mentedb/compare/mentedb-v0.32.2...mentedb-v0.33.0) - 2026-07-28

### Added

- action recall is semantic and type-weighted, not tag lookup ([#393](https://github.com/nambok/mentedb/pull/393))

## [0.32.2](https://github.com/nambok/mentedb/compare/mentedb-v0.32.1...mentedb-v0.32.2) - 2026-07-27

### Fixed

- value update cosine floor sits below real embedder bands, floor rejections logged ([#391](https://github.com/nambok/mentedb/pull/391))

## [0.32.1](https://github.com/nambok/mentedb/compare/mentedb-v0.32.0...mentedb-v0.32.1) - 2026-07-27

### Fixed

- value updates fire mid sentence and invalidate the stale fact ([#388](https://github.com/nambok/mentedb/pull/388))

## [0.32.0](https://github.com/nambok/mentedb/compare/mentedb-v0.31.0...mentedb-v0.32.0) - 2026-07-27

### Other

- Agent file sync: edit the file, memory mirrors it ([#385](https://github.com/nambok/mentedb/pull/385))
- agent file compliance benchmark moved from the platform repo ([#383](https://github.com/nambok/mentedb/pull/383))

## [0.31.0](https://github.com/nambok/mentedb/compare/mentedb-v0.30.0...mentedb-v0.31.0) - 2026-07-26

### Added

- section affinity completion, sweep bindings, standing directive parse guidance ([#380](https://github.com/nambok/mentedb/pull/380))

### Other

- agent file ingestion and rule delivery channels ([#381](https://github.com/nambok/mentedb/pull/381))

## [0.30.0](https://github.com/nambok/mentedb/compare/mentedb-v0.29.0...mentedb-v0.30.0) - 2026-07-25

### Added

- own agent boost in injection so an agent's rules survive busy accounts ([#377](https://github.com/nambok/mentedb/pull/377))

## [0.29.0](https://github.com/nambok/mentedb/compare/mentedb-v0.28.0...mentedb-v0.29.0) - 2026-07-25

### Added

- truncation tolerant LLM parse, section tags, cluster completion, injection SDK binding ([#374](https://github.com/nambok/mentedb/pull/374))

## [0.28.0](https://github.com/nambok/mentedb/compare/mentedb-v0.27.3...mentedb-v0.28.0) - 2026-07-25

### Fixed

- engine shares the real embedding provider in the Python SDK ([#372](https://github.com/nambok/mentedb/pull/372))

## [0.27.3](https://github.com/nambok/mentedb/compare/mentedb-v0.27.2...mentedb-v0.27.3) - 2026-07-24

### Other

- action rules in the core features list

## [0.27.2](https://github.com/nambok/mentedb/compare/mentedb-v0.27.1...mentedb-v0.27.2) - 2026-07-24

### Added

- action-cued recall via recall_for_action ([#368](https://github.com/nambok/mentedb/pull/368))

## [0.27.1](https://github.com/nambok/mentedb/compare/mentedb-v0.27.0...mentedb-v0.27.1) - 2026-07-24

### Added

- *(embed)* expose embed and embed_batch, honest benchmark timing ([#365](https://github.com/nambok/mentedb/pull/365))

## [0.27.0](https://github.com/nambok/mentedb/compare/mentedb-v0.26.0...mentedb-v0.27.0) - 2026-07-24

### Added

- offline dedup sweep profile and multi-arch docker image ([#362](https://github.com/nambok/mentedb/pull/362))
- *(server)* expose process_turn on the REST API and tolerate mid-turn memory loss ([#360](https://github.com/nambok/mentedb/pull/360))

## [0.26.0](https://github.com/nambok/mentedb/compare/mentedb-v0.25.0...mentedb-v0.26.0) - 2026-07-23

### Added

- embedder calibration, dedup sweep, and recall/ingest turn split ([#358](https://github.com/nambok/mentedb/pull/358))

## [0.25.0](https://github.com/nambok/mentedb/compare/mentedb-v0.24.6...mentedb-v0.25.0) - 2026-07-23

### Added

- *(injection)* precision gates so silence beats plausible noise ([#356](https://github.com/nambok/mentedb/pull/356))

## [0.24.6](https://github.com/nambok/mentedb/compare/mentedb-v0.24.5...mentedb-v0.24.6) - 2026-07-23

### Added

- *(migration)* add reembed_ids for lock-released batched re-embedding ([#354](https://github.com/nambok/mentedb/pull/354))

## [0.24.4](https://github.com/nambok/mentedb/compare/mentedb-v0.24.3...mentedb-v0.24.4) - 2026-07-22

### Fixed

- make value-update supersession order-independent ([#349](https://github.com/nambok/mentedb/pull/349))

## [0.24.3](https://github.com/nambok/mentedb/compare/mentedb-v0.24.1...mentedb-v0.24.3) - 2026-07-22

### Fixed

- make value-update supersession structure-primary, not cosine-gated ([#345](https://github.com/nambok/mentedb/pull/345))

### Other

- release v0.24.2 ([#346](https://github.com/nambok/mentedb/pull/346))

## [0.24.2](https://github.com/nambok/mentedb/compare/mentedb-v0.24.1...mentedb-v0.24.2) - 2026-07-22

### Fixed

- make value-update supersession structure-primary, not cosine-gated ([#345](https://github.com/nambok/mentedb/pull/345))

## [0.24.1](https://github.com/nambok/mentedb/compare/mentedb-v0.23.0...mentedb-v0.24.1) - 2026-07-22

### Added

- supersession_history API for previous-value questions ([#343](https://github.com/nambok/mentedb/pull/343))
- *(store)* paraphrase dedup for regular memories ([#342](https://github.com/nambok/mentedb/pull/342))

### Fixed

- *(inference)* value-update corrections supersede the outdated fact ([#341](https://github.com/nambok/mentedb/pull/341))

### Other

- release v0.24.0 ([#337](https://github.com/nambok/mentedb/pull/337))

## [0.24.0](https://github.com/nambok/mentedb/compare/mentedb-v0.23.0...mentedb-v0.24.0) - 2026-07-22

### Added

- *(store)* paraphrase dedup for regular memories ([#342](https://github.com/nambok/mentedb/pull/342))

### Fixed

- *(inference)* value-update corrections supersede the outdated fact ([#341](https://github.com/nambok/mentedb/pull/341))

## [0.23.0](https://github.com/nambok/mentedb/compare/mentedb-v0.22.1...mentedb-v0.23.0) - 2026-07-22

### Added

- *(recall)* contextual-retrieval hook via an optional context field ([#334](https://github.com/nambok/mentedb/pull/334))
- *(recall)* optional MMR diversity pass on hybrid recall ([#333](https://github.com/nambok/mentedb/pull/333))

## [0.22.1](https://github.com/nambok/mentedb/compare/mentedb-v0.21.1...mentedb-v0.22.1) - 2026-07-21

### Added

- *(recall)* wire the pluggable reranker onto the hybrid recall path ([#331](https://github.com/nambok/mentedb/pull/331))
- *(recall)* project scope weighting and configurable speculative cache ([#329](https://github.com/nambok/mentedb/pull/329))

### Other

- release v0.22.0 ([#326](https://github.com/nambok/mentedb/pull/326))

## [0.22.0](https://github.com/nambok/mentedb/compare/mentedb-v0.21.1...mentedb-v0.22.0) - 2026-07-21

### Added

- *(recall)* wire the pluggable reranker onto the hybrid recall path ([#331](https://github.com/nambok/mentedb/pull/331))
- *(recall)* project scope weighting and configurable speculative cache ([#329](https://github.com/nambok/mentedb/pull/329))

## [0.21.0](https://github.com/nambok/mentedb/compare/mentedb-v0.20.4...mentedb-v0.21.0) - 2026-07-21

### Added

- *(metrics)* expose store and search op latency in DbMetrics ([#323](https://github.com/nambok/mentedb/pull/323))

## [0.20.4](https://github.com/nambok/mentedb/compare/mentedb-v0.20.3...mentedb-v0.20.4) - 2026-07-20

### Added

- *(sharding)* add Coordinator::owns for lease-free ownership checks ([#315](https://github.com/nambok/mentedb/pull/315))

## [0.20.3](https://github.com/nambok/mentedb/compare/mentedb-v0.20.1...mentedb-v0.20.3) - 2026-07-19

### Added

- *(query)* implement MQL ORDER BY (ASC/DESC) ([#310](https://github.com/nambok/mentedb/pull/310))

### Other

- *(readme)* fix inaccuracies found in the docs audit ([#309](https://github.com/nambok/mentedb/pull/309))

## [0.20.1](https://github.com/nambok/mentedb/compare/mentedb-v0.19.0...mentedb-v0.20.1) - 2026-07-19

### Fixed

- scope standing-rule dedup to the same owner ([#303](https://github.com/nambok/mentedb/pull/303))
- *(engine)* dedup standing rules on write and cap the always-list ([#302](https://github.com/nambok/mentedb/pull/302))

### Other

- release v0.20.0 ([#301](https://github.com/nambok/mentedb/pull/301))

## [0.20.0](https://github.com/nambok/mentedb/compare/mentedb-v0.19.0...mentedb-v0.20.0) - 2026-07-19

### Fixed

- scope standing-rule dedup to the same owner ([#303](https://github.com/nambok/mentedb/pull/303))
- *(engine)* dedup standing rules on write and cap the always-list ([#302](https://github.com/nambok/mentedb/pull/302))

## [0.19.0](https://github.com/nambok/mentedb/compare/mentedb-v0.18.0...mentedb-v0.19.0) - 2026-07-19

### Added

- *(recall)* optional entity-boost leg in hybrid retrieval ([#300](https://github.com/nambok/mentedb/pull/300))

## [0.18.0](https://github.com/nambok/mentedb/compare/mentedb-v0.17.11...mentedb-v0.18.0) - 2026-07-19

### Added

- *(query)* MQL boolean WHERE with OR, NOT, and grouping ([#297](https://github.com/nambok/mentedb/pull/297))

## [0.17.10](https://github.com/nambok/mentedb/compare/mentedb-v0.17.9...mentedb-v0.17.10) - 2026-07-19

### Added

- one-command Prometheus + Grafana observability stack ([#291](https://github.com/nambok/mentedb/pull/291))

### Other

- update architecture diagram (hybrid retrieval + reranker, sharding fleet) ([#292](https://github.com/nambok/mentedb/pull/292))

## [0.17.9](https://github.com/nambok/mentedb/compare/mentedb-v0.17.8...mentedb-v0.17.9) - 2026-07-19

### Added

- *(server)* browse and manage memories from the bundled console ([#289](https://github.com/nambok/mentedb/pull/289))

## [0.17.7](https://github.com/nambok/mentedb/compare/mentedb-v0.17.5...mentedb-v0.17.7) - 2026-07-19

### Added

- structured export (fill a JSON schema from memories via a pluggable LLM) ([#284](https://github.com/nambok/mentedb/pull/284))
- pluggable reranker stage (opt-in second-pass recall reorder) ([#282](https://github.com/nambok/mentedb/pull/282))

### Other

- release v0.17.6 ([#283](https://github.com/nambok/mentedb/pull/283))

## [0.17.6](https://github.com/nambok/mentedb/compare/mentedb-v0.17.5...mentedb-v0.17.6) - 2026-07-19

### Added

- structured export (fill a JSON schema from memories via a pluggable LLM) ([#284](https://github.com/nambok/mentedb/pull/284))
- pluggable reranker stage (opt-in second-pass recall reorder) ([#282](https://github.com/nambok/mentedb/pull/282))

## [0.17.5](https://github.com/nambok/mentedb/compare/mentedb-v0.17.4...mentedb-v0.17.5) - 2026-07-19

### Added

- mentedb-server self-shards a fleet (gossip membership + placement + routing) ([#279](https://github.com/nambok/mentedb/pull/279))

## [0.17.4](https://github.com/nambok/mentedb/compare/mentedb-v0.17.2...mentedb-v0.17.4) - 2026-07-19

### Other

- README scaling now points at the engine mentedb::sharding primitives ([#277](https://github.com/nambok/mentedb/pull/277))
- release v0.17.3 ([#272](https://github.com/nambok/mentedb/pull/272))
- relocate elastic sharding to the published mentedb facade ([#276](https://github.com/nambok/mentedb/pull/276))
- frame README sharding as DIY-today with elastic auto-scaling as the direction ([#274](https://github.com/nambok/mentedb/pull/274))
- reframe README Scaling as self-host guidance with a sharding example ([#273](https://github.com/nambok/mentedb/pull/273))
- add Scaling section to README ([#271](https://github.com/nambok/mentedb/pull/271))

## [0.17.3](https://github.com/nambok/mentedb/compare/mentedb-v0.17.2...mentedb-v0.17.3) - 2026-07-19

### Other

- relocate elastic sharding to the published mentedb facade ([#276](https://github.com/nambok/mentedb/pull/276))
- frame README sharding as DIY-today with elastic auto-scaling as the direction ([#274](https://github.com/nambok/mentedb/pull/274))
- reframe README Scaling as self-host guidance with a sharding example ([#273](https://github.com/nambok/mentedb/pull/273))
- add Scaling section to README ([#271](https://github.com/nambok/mentedb/pull/271))

## [0.17.2](https://github.com/nambok/mentedb/compare/mentedb-v0.17.1...mentedb-v0.17.2) - 2026-07-17

### Other

- document MQL AS OF and decay reinforcement/never-delete behavior ([#270](https://github.com/nambok/mentedb/pull/270))

## [0.17.1](https://github.com/nambok/mentedb/compare/mentedb-v0.17.0...mentedb-v0.17.1) - 2026-07-17

### Fixed

- truncate text on char boundaries to avoid UTF-8 panics ([#268](https://github.com/nambok/mentedb/pull/268))

## [0.17.0](https://github.com/nambok/mentedb/compare/mentedb-v0.16.1...mentedb-v0.17.0) - 2026-07-17

### Added

- MQL AS OF <t> for bitemporal point-in-time recall ([#264](https://github.com/nambok/mentedb/pull/264))

## [0.16.1](https://github.com/nambok/mentedb/compare/mentedb-v0.15.1...mentedb-v0.16.1) - 2026-07-17

### Added

- reembed_all for embedding-dimension migration ([#262](https://github.com/nambok/mentedb/pull/262))

### Fixed

- decay demotes but never deletes curated memories ([#260](https://github.com/nambok/mentedb/pull/260))

### Other

- release v0.16.0 ([#261](https://github.com/nambok/mentedb/pull/261))

## [0.16.0](https://github.com/nambok/mentedb/compare/mentedb-v0.15.1...mentedb-v0.16.0) - 2026-07-17

### Fixed

- decay demotes but never deletes curated memories ([#260](https://github.com/nambok/mentedb/pull/260))

## [0.15.1](https://github.com/nambok/mentedb/compare/mentedb-v0.14.7...mentedb-v0.15.1) - 2026-07-17

### Added

- associative recall via graph expansion (gated, default off) ([#258](https://github.com/nambok/mentedb/pull/258))

### Other

- release v0.14.8 ([#256](https://github.com/nambok/mentedb/pull/256))
- end-to-end retention probe for the memory lifecycle ([#257](https://github.com/nambok/mentedb/pull/257))

## [0.15.0](https://github.com/nambok/mentedb/compare/mentedb-v0.14.7...mentedb-v0.15.0) - 2026-07-17

### Added

- associative recall via graph expansion (gated, default off) ([#258](https://github.com/nambok/mentedb/pull/258))

### Other

- end-to-end retention probe for the memory lifecycle ([#257](https://github.com/nambok/mentedb/pull/257))

## [0.14.7](https://github.com/nambok/mentedb/compare/mentedb-v0.14.5...mentedb-v0.14.7) - 2026-07-17

### Added

- add reset_decay_state to repair salience corrupted by compounding decay ([#252](https://github.com/nambok/mentedb/pull/252))

### Other

- release v0.14.6 ([#251](https://github.com/nambok/mentedb/pull/251))

## [0.14.6](https://github.com/nambok/mentedb/compare/mentedb-v0.14.5...mentedb-v0.14.6) - 2026-07-17

### Added

- add reset_decay_state to repair salience corrupted by compounding decay ([#252](https://github.com/nambok/mentedb/pull/252))

## [0.14.5](https://github.com/nambok/mentedb/compare/mentedb-v0.14.4...mentedb-v0.14.5) - 2026-07-17

### Fixed

- derive salience decay on read instead of persisting it ([#249](https://github.com/nambok/mentedb/pull/249))

## [0.14.4](https://github.com/nambok/mentedb/compare/mentedb-v0.14.2...mentedb-v0.14.4) - 2026-07-16

### Added

- engine-native standing-rules cleanup (prune_standing_rules) ([#243](https://github.com/nambok/mentedb/pull/243))

### Other

- release v0.14.3 ([#241](https://github.com/nambok/mentedb/pull/241))

## [0.14.3](https://github.com/nambok/mentedb/compare/mentedb-v0.14.2...mentedb-v0.14.3) - 2026-07-16

### Added

- engine-native standing-rules cleanup (prune_standing_rules) ([#243](https://github.com/nambok/mentedb/pull/243))

## [0.14.2](https://github.com/nambok/mentedb/compare/mentedb-v0.14.0...mentedb-v0.14.2) - 2026-07-15

### Added

- owner-scoped user profile accessors (user_profile_for, profile_owners) ([#237](https://github.com/nambok/mentedb/pull/237))

### Other

- release v0.14.1 ([#238](https://github.com/nambok/mentedb/pull/238))

## [0.14.1](https://github.com/nambok/mentedb/compare/mentedb-v0.14.0...mentedb-v0.14.1) - 2026-07-15

### Added

- owner-scoped user profile accessors (user_profile_for, profile_owners) ([#237](https://github.com/nambok/mentedb/pull/237))

## [0.14.0](https://github.com/nambok/mentedb/compare/mentedb-v0.13.1...mentedb-v0.14.0) - 2026-07-15

### Added

- add AWS Bedrock as a self-host LLM provider (feature-gated, SigV4) ([#234](https://github.com/nambok/mentedb/pull/234))

### Other

- release v0.14.0 ([#233](https://github.com/nambok/mentedb/pull/233))

## [0.13.1](https://github.com/nambok/mentedb/compare/mentedb-v0.12.6...mentedb-v0.13.1) - 2026-07-15

### Fixed

- scope enrichment, profile, entity-linking and community detection by agent (full memory isolation) ([#229](https://github.com/nambok/mentedb/pull/229))

### Other

- release v0.13.0 ([#230](https://github.com/nambok/mentedb/pull/230))

## [0.13.0](https://github.com/nambok/mentedb/compare/mentedb-v0.12.6...mentedb-v0.13.0) - 2026-07-15

### Fixed

- scope enrichment, profile, entity-linking and community detection by agent (full memory isolation) ([#229](https://github.com/nambok/mentedb/pull/229))

## [0.12.6](https://github.com/nambok/mentedb/compare/mentedb-v0.12.4...mentedb-v0.12.6) - 2026-07-15

### Fixed

- prevent cross-user memory merge in consolidation (scope clustering by agent) ([#227](https://github.com/nambok/mentedb/pull/227))

### Other

- release v0.12.5 ([#226](https://github.com/nambok/mentedb/pull/226))

## [0.12.5](https://github.com/nambok/mentedb/compare/mentedb-v0.12.4...mentedb-v0.12.5) - 2026-07-15

### Fixed

- prevent cross-user memory merge in consolidation (scope clustering by agent) ([#227](https://github.com/nambok/mentedb/pull/227))

## [0.12.4](https://github.com/nambok/mentedb/compare/mentedb-v0.12.3...mentedb-v0.12.4) - 2026-07-15

### Fixed

- prevent cross-user memory leak in process_turn proactive recall and write inference ([#224](https://github.com/nambok/mentedb/pull/224))

## [0.12.3](https://github.com/nambok/mentedb/compare/mentedb-v0.12.2...mentedb-v0.12.3) - 2026-07-15

### Other

- update architecture diagram (embedding providers incl. Bedrock, consolidation, injection/attention, trajectory + speculative) ([#220](https://github.com/nambok/mentedb/pull/220))
- add AWS Bedrock embeddings to the feature list ([#216](https://github.com/nambok/mentedb/pull/216))

## [0.12.1](https://github.com/nambok/mentedb/compare/mentedb-v0.11.14...mentedb-v0.12.1) - 2026-07-13

### Fixed

- *(cognitive)* dedup exact copies with a Derived edge not Supersedes; tighten phantom extraction to reject fragments and data values ([#206](https://github.com/nambok/mentedb/pull/206))

### Other

- release v0.12.0 ([#207](https://github.com/nambok/mentedb/pull/207))

## [0.12.0](https://github.com/nambok/mentedb/compare/mentedb-v0.11.14...mentedb-v0.12.0) - 2026-07-13

### Fixed

- *(cognitive)* dedup exact copies with a Derived edge not Supersedes; tighten phantom extraction to reject fragments and data values ([#206](https://github.com/nambok/mentedb/pull/206))

## [0.11.14](https://github.com/nambok/mentedb/compare/mentedb-v0.11.13...mentedb-v0.11.14) - 2026-07-13

### Added

- *(cognitive)* LLM-judged contradiction/supersession detection, replacing the ~0%-precision cosine heuristic ([#203](https://github.com/nambok/mentedb/pull/203))

## [0.11.13](https://github.com/nambok/mentedb/compare/mentedb-v0.11.12...mentedb-v0.11.13) - 2026-07-12

### Added

- canonicalize trajectory topics off the hot path so the speculative cache stops keying on raw message text ([#201](https://github.com/nambok/mentedb/pull/201))

### Other

- use the clean /v1/process_turn cloud endpoint in all examples ([#200](https://github.com/nambok/mentedb/pull/200))
- fix MenteDBChatHistory example, session_id is a required argument ([#196](https://github.com/nambok/mentedb/pull/196))

## [0.11.12](https://github.com/nambok/mentedb/compare/mentedb-v0.11.11...mentedb-v0.11.12) - 2026-07-11

### Added

- *(sdk)* expose processTurn/ingest in Node SDK; rewrite onboarding docs around building an agent ([#195](https://github.com/nambok/mentedb/pull/195))

## [0.11.11](https://github.com/nambok/mentedb/compare/mentedb-v0.11.10...mentedb-v0.11.11) - 2026-07-11

### Added

- server maintenance runner + speculative cache entries accessor ([#190](https://github.com/nambok/mentedb/pull/190))

## [0.11.9](https://github.com/nambok/mentedb/compare/mentedb-v0.11.8...mentedb-v0.11.9) - 2026-07-11

### Other

- maintain EntityResolver canonical set + disambiguate rule matches (closes #45, #46) ([#182](https://github.com/nambok/mentedb/pull/182))

## [0.11.8](https://github.com/nambok/mentedb/compare/mentedb-v0.11.7...mentedb-v0.11.8) - 2026-07-11

### Other

- live deps.rs dependency-status badge; group Dependabot updates into 1-2 PRs ([#169](https://github.com/nambok/mentedb/pull/169))
- add Dependabot badge to README ([#149](https://github.com/nambok/mentedb/pull/149))

## [0.11.7](https://github.com/nambok/mentedb/compare/mentedb-v0.11.5...mentedb-v0.11.7) - 2026-07-11

### Added

- engine-native LLM memory consolidation (MenteDb::consolidate_memories) ([#128](https://github.com/nambok/mentedb/pull/128))

### Other

- release v0.11.6 ([#129](https://github.com/nambok/mentedb/pull/129))

## [0.11.6](https://github.com/nambok/mentedb/compare/mentedb-v0.11.5...mentedb-v0.11.6) - 2026-07-11

### Added

- engine-native LLM memory consolidation (MenteDb::consolidate_memories) ([#128](https://github.com/nambok/mentedb/pull/128))

## [0.11.5](https://github.com/nambok/mentedb/compare/mentedb-v0.11.4...mentedb-v0.11.5) - 2026-07-11

### Fixed

- remove redundant format arg borrows (clippy 1.97 useless_borrows_in_formatting) ([#125](https://github.com/nambok/mentedb/pull/125))

### Other

- correct LongMemEval to the real 92.0% (460/500), replace cherry-picked composite with the honest baseline run + committed judge labels ([#124](https://github.com/nambok/mentedb/pull/124))

## [0.11.4](https://github.com/nambok/mentedb/compare/mentedb-v0.11.3...mentedb-v0.11.4) - 2026-07-10

### Fixed

- decay actually affects recall ranking (recompute decayed salience in hybrid recall hot path) ([#121](https://github.com/nambok/mentedb/pull/121))

## [0.11.3](https://github.com/nambok/mentedb/compare/mentedb-v0.11.1...mentedb-v0.11.3) - 2026-07-06

### Added

- close_quick for fast lock release on shutdown ([#119](https://github.com/nambok/mentedb/pull/119))

### Other

- release v0.11.2 ([#118](https://github.com/nambok/mentedb/pull/118))

## [0.11.2](https://github.com/nambok/mentedb/compare/mentedb-v0.11.1...mentedb-v0.11.2) - 2026-07-06

### Added

- close_quick for fast lock release on shutdown ([#119](https://github.com/nambok/mentedb/pull/119))

## [0.11.1](https://github.com/nambok/mentedb/compare/mentedb-v0.11.0...mentedb-v0.11.1) - 2026-07-06

### Fixed

- ghost memories never inject as knowledge ([#116](https://github.com/nambok/mentedb/pull/116))

## [0.11.0](https://github.com/nambok/mentedb/compare/mentedb-v0.10.8...mentedb-v0.11.0) - 2026-07-06

### Other

- amortize snapshot writes across flushes, reconcile stale snapshots at open ([#113](https://github.com/nambok/mentedb/pull/113))

## [0.10.8](https://github.com/nambok/mentedb/compare/mentedb-v0.10.6...mentedb-v0.10.8) - 2026-07-06

### Fixed

- integration tests carry the new InjectionQuery agent_id field ([#110](https://github.com/nambok/mentedb/pull/110))

### Other

- release v0.10.6 ([#109](https://github.com/nambok/mentedb/pull/109))

## [0.10.7](https://github.com/nambok/mentedb/compare/mentedb-v0.10.6...mentedb-v0.10.7) - 2026-07-06

### Fixed

- integration tests carry the new InjectionQuery agent_id field ([#110](https://github.com/nambok/mentedb/pull/110))

## [0.10.5](https://github.com/nambok/mentedb/compare/mentedb-v0.10.4...mentedb-v0.10.5) - 2026-07-06

### Fixed

- installable on debian and arm linux, publish mentedb-server ([#102](https://github.com/nambok/mentedb/pull/102))

## [0.10.3](https://github.com/nambok/mentedb/compare/mentedb-v0.10.2...mentedb-v0.10.3) - 2026-07-05

### Fixed

- enforce single process ownership with an exclusive lock held from open to close ([#97](https://github.com/nambok/mentedb/pull/97))

## [0.10.2](https://github.com/nambok/mentedb/compare/mentedb-v0.10.1...mentedb-v0.10.2) - 2026-07-04

### Fixed

- correction detection scans only the user message and tags the episodic turn instead of storing a verbatim semantic node ([#96](https://github.com/nambok/mentedb/pull/96))

## [0.10.1](https://github.com/nambok/mentedb/compare/mentedb-v0.10.0...mentedb-v0.10.1) - 2026-07-03

### Other

- lead with Claude Code hooks and connector integration paths, bump benchmark version to 0.10.0 ([#92](https://github.com/nambok/mentedb/pull/92))

## [0.10.0](https://github.com/nambok/mentedb/compare/mentedb-v0.9.2...mentedb-v0.10.0) - 2026-07-03

### Fixed

- dedup write-inference edges, make similarity bands exclusive, run inference in store_batch
- wire embedding provider into server and stop silent zero-vector fallback in process_turn
- crash-durable graph edges via edge log and rebuild graph nodes from storage on open
- make forget durable via WAL-logged page free and update memories in place

### Other

- remove unimplemented vscode setup target from README
- align README and architecture docs with actual engine behavior

## [0.9.2](https://github.com/nambok/mentedb/compare/mentedb-v0.9.1...mentedb-v0.9.2) - 2026-05-13

### Added

- benchmark improvements + engine fixes

### Fixed

- resolve clippy and fmt warnings in engine/SDK

### Other

- update LongMemEval benchmark results to 95.2% (476/500)

## [0.9.0](https://github.com/nambok/mentedb/compare/mentedb-v0.8.2...mentedb-v0.9.0) - 2026-04-27

### Fixed

- WAL durability, page checksums, graph cleanup, salience O(1)

## [0.8.2](https://github.com/nambok/mentedb/compare/mentedb-v0.8.1...mentedb-v0.8.2) - 2026-04-26

### Added

- add enrichment orchestrator module to engine

### Other

- Merge pull request #76 from nambok/feat/enrichment-phase3-4
- fix cargo fmt in enrichment.rs
- add sleeptime enrichment to READMEs

## [0.8.1](https://github.com/nambok/mentedb/compare/mentedb-v0.8.0...mentedb-v0.8.1) - 2026-04-26

### Added

- add community detection and user model generation (Phase 3 & 4)

### Fixed

- address code review findings for Phase 3 & 4

## [0.8.0](https://github.com/nambok/mentedb/compare/mentedb-v0.7.2...mentedb-v0.8.0) - 2026-04-26

### Fixed

- entity resolver hyphen matching, context truncation overflow, doc comments
- drop page_map read lock before loading memories to prevent potential deadlock
- fix duplicate entity link edges on repeated runs, add idempotency test

### Other

- fmt
- LLM-powered entity linking: replace threshold heuristics with EntityResolver + LLM pipeline
- add entity linking: name+embedding disambiguation, entity tags, SDK methods, tests
- add sleeptime enrichment foundation: config, API, always-scope, trigger
- fix READMEs — process_turn as primary API, remove deprecated ingest, fix class names
- rewrite quick start around process_turn
- remove unused MIN_WORD_LEN constant

## [0.7.2](https://github.com/nambok/mentedb/compare/mentedb-v0.7.1...mentedb-v0.7.2) - 2026-04-26

### Other

- add installation section, update Docker and SDK examples

## [0.7.1](https://github.com/nambok/mentedb/compare/mentedb-v0.7.0...mentedb-v0.7.1) - 2026-04-26

### Added

- unified process_turn() engine API ([#67](https://github.com/nambok/mentedb/pull/67))

### Fixed

- sync SDK versions to 0.7.0 and add process_turn ([#69](https://github.com/nambok/mentedb/pull/69))

## [0.6.2](https://github.com/nambok/mentedb/compare/mentedb-v0.6.1...mentedb-v0.6.2) - 2026-04-26

### Added

- wire all 9 remaining cognitive subsystems into MenteDb ([#66](https://github.com/nambok/mentedb/pull/66))
- wire cognitive engine subsystems into MenteDb ([#65](https://github.com/nambok/mentedb/pull/65))
- token efficiency benchmark ([#63](https://github.com/nambok/mentedb/pull/63))

## [0.6.1](https://github.com/nambok/mentedb/compare/mentedb-v0.6.0...mentedb-v0.6.1) - 2026-04-23

### Added

- export VERSION const from mentedb crate

## [0.6.0](https://github.com/nambok/mentedb/compare/mentedb-v0.5.2...mentedb-v0.6.0) - 2026-04-20

### Added

- bincode index persistence, async LLM extraction, SDK concurrency

### Fixed

- remove global RwLock — each component uses interior mutability

### Other

- update README test count, ARCHITECTURE server section, lib.rs module list
- eliminate global write lock for read operations

## [0.5.1](https://github.com/nambok/mentedb/compare/mentedb-v0.5.0...mentedb-v0.5.1) - 2026-04-19

### Fixed

- resolve all clippy warnings across workspace
- use rustls-tls instead of native-tls in extraction crate

### Other

- update MCP install to npx as primary method

## [0.5.0](https://github.com/nambok/mentedb/compare/mentedb-v0.4.2...mentedb-v0.5.0) - 2026-04-13

### Added

- add LongMemEval benchmark harness ([#48](https://github.com/nambok/mentedb/pull/48))

## [0.4.2](https://github.com/nambok/mentedb/compare/mentedb-v0.4.1...mentedb-v0.4.2) - 2026-04-07

### Other

- Add entity resolution with three tier strategy ([#43](https://github.com/nambok/mentedb/pull/43))

## [0.4.1](https://github.com/nambok/mentedb/compare/mentedb-v0.3.2...mentedb-v0.4.1) - 2026-04-07

### Other

- Wire LLM topic canonicalization into TransitionMap ([#42](https://github.com/nambok/mentedb/pull/42))
- release v0.4.0 ([#41](https://github.com/nambok/mentedb/pull/41))
- Add bi-temporal validity to memories and edges ([#35](https://github.com/nambok/mentedb/pull/35))

## [0.4.0](https://github.com/nambok/mentedb/compare/mentedb-v0.3.2...mentedb-v0.4.0) - 2026-04-07

### Other

- Add bi-temporal validity to memories and edges ([#35](https://github.com/nambok/mentedb/pull/35))

## [0.3.2](https://github.com/nambok/mentedb/compare/mentedb-v0.3.1...mentedb-v0.3.2) - 2026-04-07

### Other

- release v0.3.2 ([#39](https://github.com/nambok/mentedb/pull/39))
- Add LLM accuracy benchmark results to README ([#38](https://github.com/nambok/mentedb/pull/38))
