# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.57.4](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.57.3...mentedb-extraction-v0.57.4) - 2026-12-28

### Fixed

- a memory with an end to come can be replaced before it ([#646](https://github.com/nambok/mentedb/pull/646))

## [0.56.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.55.3...mentedb-extraction-v0.56.0) - 2026-12-28

### Added

- what was forgotten does not come back by itself ([#631](https://github.com/nambok/mentedb/pull/631))
- keep on record what happened to a memory, and never mix users in a search ([#630](https://github.com/nambok/mentedb/pull/630))

## [0.55.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.55.2...mentedb-extraction-v0.55.3) - 2026-12-28

### Added

- a list shows what is true now, and a query that is not understood is an error ([#627](https://github.com/nambok/mentedb/pull/627))

## [0.55.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.55.1...mentedb-extraction-v0.55.2) - 2026-12-28

### Fixed

- a fact that was replaced is closed, not only linked ([#625](https://github.com/nambok/mentedb/pull/625))

## [0.55.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.55.0...mentedb-extraction-v0.55.1) - 2026-12-27

### Added

- a memory that was missed learns the moment it was needed at ([#622](https://github.com/nambok/mentedb/pull/622))

## [0.55.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.54.4...mentedb-extraction-v0.55.0) - 2026-12-27

### Added

- a thing with a new name is found by both names ([#620](https://github.com/nambok/mentedb/pull/620))

## [0.54.4](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.54.3...mentedb-extraction-v0.54.4) - 2026-12-27

### Added

- the extractor sees what is known, and a project can be told from first to last ([#618](https://github.com/nambok/mentedb/pull/618))

## [0.54.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.54.2...mentedb-extraction-v0.54.3) - 2026-12-27

### Added

- a change marks the memories that leaned on the old fact ([#616](https://github.com/nambok/mentedb/pull/616))

## [0.54.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.53.4...mentedb-extraction-v0.54.0) - 2026-12-26

### Fixed

- replacing a memory keeps what still holds of it ([#610](https://github.com/nambok/mentedb/pull/610))

## [0.53.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.52.0...mentedb-extraction-v0.53.0) - 2026-12-24

### Added

- settle contradictions instead of leaving them open ([#597](https://github.com/nambok/mentedb/pull/597))

## [0.51.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.50.2...mentedb-extraction-v0.51.0) - 2026-12-24

### Added

- [**breaking**] a new conversation picks up where the last one ended ([#588](https://github.com/nambok/mentedb/pull/588))

## [0.50.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.50.0...mentedb-extraction-v0.50.1) - 2026-12-23

### Fixed

- update libraries, and refuse an empty token secret ([#583](https://github.com/nambok/mentedb/pull/583))

## [0.50.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.49.0...mentedb-extraction-v0.50.0) - 2026-12-23

### Fixed

- links stay fast before they are folded in, similar memories merge once a day, and a shorter README ([#581](https://github.com/nambok/mentedb/pull/581))

## [0.49.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.48.1...mentedb-extraction-v0.49.0) - 2026-12-23

### Added

- [**breaking**] rank by relevance, recall by situation, reminders and corrections ([#578](https://github.com/nambok/mentedb/pull/578))

## [0.48.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.48.0...mentedb-extraction-v0.48.1) - 2026-11-15

### Fixed

- bump zip to 9.4.1 in the python sdk lockfile and drop the beta banner ([#542](https://github.com/nambok/mentedb/pull/542))

## [0.48.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.47.1...mentedb-extraction-v0.48.0) - 2026-11-09

### Added

- write-time provenance with session erase ([#541](https://github.com/nambok/mentedb/pull/541))
- memory tool endpoint in mentedb-server and SDKs ([#540](https://github.com/nambok/mentedb/pull/540))

## [0.47.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.47.0...mentedb-extraction-v0.47.1) - 2026-11-06

### Other

- update Cargo.toml dependencies

## [0.46.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.45.0...mentedb-extraction-v0.46.0) - 2026-11-05

### Added

- verified erase with cascade, on-disk scrub and receipt ([#527](https://github.com/nambok/mentedb/pull/527))

### Other

- *(deps)* upgrade tonic 0.14, prometheus 0.14, sha2 0.11, rcgen 0.14 ([#518](https://github.com/nambok/mentedb/pull/518))

## [0.45.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.44.1...mentedb-extraction-v0.45.0) - 2026-10-30

### Other

- *(storage)* store memories as compact records in 512 byte blocks instead of one 64 KB page each ([#514](https://github.com/nambok/mentedb/pull/514))

## [0.43.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.43.1...mentedb-extraction-v0.43.2) - 2026-10-23

### Other

- *(deps)* bump cargo minor and patch versions and adapt to openraft 0.10.0-alpha.37 ([#503](https://github.com/nambok/mentedb/pull/503))

## [0.43.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.42.1...mentedb-extraction-v0.43.0) - 2026-10-19

### Added

- propagate write inference confidence drops along dependency edges on both write paths ([#491](https://github.com/nambok/mentedb/pull/491))

## [0.42.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.42.0...mentedb-extraction-v0.42.1) - 2026-10-19

### Other

- warm the salience decay input cache off the request path and keep it across quick close ([#489](https://github.com/nambok/mentedb/pull/489))

## [0.42.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.41.1...mentedb-extraction-v0.42.0) - 2026-10-19

### Other

- ORDER BY salience DESC LIMIT loads only the top candidates ([#487](https://github.com/nambok/mentedb/pull/487))

## [0.41.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.41.0...mentedb-extraction-v0.41.1) - 2026-10-19

### Fixed

- MQL salience filters and sorts on the current decayed value ([#484](https://github.com/nambok/mentedb/pull/484))

## [0.41.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.40.0...mentedb-extraction-v0.41.0) - 2026-10-19

### Added

- server hosting gaps: memory updates, scoped ops, shutdown, auth scopes, batch read and MQL filter fixes ([#481](https://github.com/nambok/mentedb/pull/481))

## [0.40.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.39.2...mentedb-extraction-v0.40.0) - 2026-10-19

### Other

- open from a persisted page map and scan MQL filters through the index ([#478](https://github.com/nambok/mentedb/pull/478))
- correct README, VISION and CONTRIBUTING claims against main ([#462](https://github.com/nambok/mentedb/pull/462))

## [0.39.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.38.0...mentedb-extraction-v0.39.0) - 2026-10-18

### Added

- per tenant databases, scoped tokens, HTTPS, Bedrock on the task role and the full engine API in the server ([#469](https://github.com/nambok/mentedb/pull/469))

## [0.38.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.37.3...mentedb-extraction-v0.38.0) - 2026-10-18

### Fixed

- size the LLM output budget for thinking models and fail loudly when it runs out ([#465](https://github.com/nambok/mentedb/pull/465))
- take the page map and graph locks in one order and build speculative entries outside the cache lock ([#454](https://github.com/nambok/mentedb/pull/454))

### Other

- default to Claude Haiku 5.5 and Sonnet 5.5, drop temperature on the Anthropic path ([#461](https://github.com/nambok/mentedb/pull/461))

## [0.32.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.32.1...mentedb-extraction-v0.32.2) - 2026-07-27

### Fixed

- value update cosine floor sits below real embedder bands, floor rejections logged ([#391](https://github.com/nambok/mentedb/pull/391))

## [0.32.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.32.0...mentedb-extraction-v0.32.1) - 2026-07-27

### Fixed

- value updates fire mid sentence and invalidate the stale fact ([#388](https://github.com/nambok/mentedb/pull/388))

## [0.32.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.31.0...mentedb-extraction-v0.32.0) - 2026-07-27

### Other

- Agent file sync: edit the file, memory mirrors it ([#385](https://github.com/nambok/mentedb/pull/385))
- agent file compliance benchmark moved from the platform repo ([#383](https://github.com/nambok/mentedb/pull/383))

## [0.31.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.30.0...mentedb-extraction-v0.31.0) - 2026-07-26

### Other

- agent file ingestion and rule delivery channels ([#381](https://github.com/nambok/mentedb/pull/381))

## [0.27.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.27.2...mentedb-extraction-v0.27.3) - 2026-07-24

### Other

- action rules in the core features list

## [0.27.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.27.0...mentedb-extraction-v0.27.1) - 2026-07-24

### Added

- *(embed)* expose embed and embed_batch, honest benchmark timing ([#365](https://github.com/nambok/mentedb/pull/365))

## [0.27.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.26.0...mentedb-extraction-v0.27.0) - 2026-07-24

### Added

- offline dedup sweep profile and multi-arch docker image ([#362](https://github.com/nambok/mentedb/pull/362))

## [0.24.4](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.24.3...mentedb-extraction-v0.24.4) - 2026-07-22

### Fixed

- make value-update supersession order-independent ([#349](https://github.com/nambok/mentedb/pull/349))

## [0.24.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.24.1...mentedb-extraction-v0.24.3) - 2026-07-22

### Fixed

- make value-update supersession structure-primary, not cosine-gated ([#345](https://github.com/nambok/mentedb/pull/345))

### Other

- release v0.24.2 ([#346](https://github.com/nambok/mentedb/pull/346))

## [0.24.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.24.1...mentedb-extraction-v0.24.2) - 2026-07-22

### Fixed

- make value-update supersession structure-primary, not cosine-gated ([#345](https://github.com/nambok/mentedb/pull/345))

## [0.24.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.23.0...mentedb-extraction-v0.24.1) - 2026-07-22

### Other

- release v0.24.0 ([#337](https://github.com/nambok/mentedb/pull/337))

## [0.24.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.23.0...mentedb-extraction-v0.24.0) - 2026-07-22

### Fixed

- *(inference)* value-update corrections supersede the outdated fact ([#341](https://github.com/nambok/mentedb/pull/341))

## [0.23.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.22.1...mentedb-extraction-v0.23.0) - 2026-07-22

### Added

- *(recall)* contextual-retrieval hook via an optional context field ([#334](https://github.com/nambok/mentedb/pull/334))

## [0.20.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.20.1...mentedb-extraction-v0.20.3) - 2026-07-19

### Other

- *(readme)* fix inaccuracies found in the docs audit ([#309](https://github.com/nambok/mentedb/pull/309))

## [0.17.10](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.9...mentedb-extraction-v0.17.10) - 2026-07-19

### Added

- one-command Prometheus + Grafana observability stack ([#291](https://github.com/nambok/mentedb/pull/291))

### Other

- update architecture diagram (hybrid retrieval + reranker, sharding fleet) ([#292](https://github.com/nambok/mentedb/pull/292))

## [0.17.5](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.4...mentedb-extraction-v0.17.5) - 2026-07-19

### Added

- mentedb-server self-shards a fleet (gossip membership + placement + routing) ([#279](https://github.com/nambok/mentedb/pull/279))

## [0.17.4](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.3...mentedb-extraction-v0.17.4) - 2026-07-19

### Other

- README scaling now points at the engine mentedb::sharding primitives ([#277](https://github.com/nambok/mentedb/pull/277))

## [0.17.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.2...mentedb-extraction-v0.17.3) - 2026-07-19

### Other

- frame README sharding as DIY-today with elastic auto-scaling as the direction ([#274](https://github.com/nambok/mentedb/pull/274))
- reframe README Scaling as self-host guidance with a sharding example ([#273](https://github.com/nambok/mentedb/pull/273))
- add Scaling section to README ([#271](https://github.com/nambok/mentedb/pull/271))

## [0.17.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.1...mentedb-extraction-v0.17.2) - 2026-07-17

### Other

- document MQL AS OF and decay reinforcement/never-delete behavior ([#270](https://github.com/nambok/mentedb/pull/270))

## [0.17.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.17.0...mentedb-extraction-v0.17.1) - 2026-07-17

### Fixed

- truncate text on char boundaries to avoid UTF-8 panics ([#268](https://github.com/nambok/mentedb/pull/268))

## [0.14.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.13.1...mentedb-extraction-v0.14.0) - 2026-07-15

### Added

- add AWS Bedrock as a self-host LLM provider (feature-gated, SigV4) ([#234](https://github.com/nambok/mentedb/pull/234))

## [0.12.3](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.12.2...mentedb-extraction-v0.12.3) - 2026-07-15

### Other

- update architecture diagram (embedding providers incl. Bedrock, consolidation, injection/attention, trajectory + speculative) ([#220](https://github.com/nambok/mentedb/pull/220))
- add AWS Bedrock embeddings to the feature list ([#216](https://github.com/nambok/mentedb/pull/216))

## [0.12.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.14...mentedb-extraction-v0.12.1) - 2026-07-13

### Fixed

- *(cognitive)* dedup exact copies with a Derived edge not Supersedes; tighten phantom extraction to reject fragments and data values ([#206](https://github.com/nambok/mentedb/pull/206))

### Other

- release v0.12.0 ([#207](https://github.com/nambok/mentedb/pull/207))

## [0.12.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.14...mentedb-extraction-v0.12.0) - 2026-07-13

### Fixed

- *(cognitive)* dedup exact copies with a Derived edge not Supersedes; tighten phantom extraction to reject fragments and data values ([#206](https://github.com/nambok/mentedb/pull/206))

## [0.11.14](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.13...mentedb-extraction-v0.11.14) - 2026-07-13

### Added

- *(cognitive)* LLM-judged contradiction/supersession detection, replacing the ~0%-precision cosine heuristic ([#203](https://github.com/nambok/mentedb/pull/203))

## [0.11.13](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.12...mentedb-extraction-v0.11.13) - 2026-07-12

### Added

- canonicalize trajectory topics off the hot path so the speculative cache stops keying on raw message text ([#201](https://github.com/nambok/mentedb/pull/201))

### Other

- use the clean /v1/process_turn cloud endpoint in all examples ([#200](https://github.com/nambok/mentedb/pull/200))
- fix MenteDBChatHistory example, session_id is a required argument ([#196](https://github.com/nambok/mentedb/pull/196))

## [0.11.12](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.11...mentedb-extraction-v0.11.12) - 2026-07-11

### Added

- *(sdk)* expose processTurn/ingest in Node SDK; rewrite onboarding docs around building an agent ([#195](https://github.com/nambok/mentedb/pull/195))

## [0.11.11](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.10...mentedb-extraction-v0.11.11) - 2026-07-11

### Added

- server maintenance runner + speculative cache entries accessor ([#190](https://github.com/nambok/mentedb/pull/190))

## [0.11.9](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.8...mentedb-extraction-v0.11.9) - 2026-07-11

### Other

- maintain EntityResolver canonical set + disambiguate rule matches (closes #45, #46) ([#182](https://github.com/nambok/mentedb/pull/182))

## [0.11.8](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.7...mentedb-extraction-v0.11.8) - 2026-07-11

### Other

- live deps.rs dependency-status badge; group Dependabot updates into 1-2 PRs ([#169](https://github.com/nambok/mentedb/pull/169))
- add Dependabot badge to README ([#149](https://github.com/nambok/mentedb/pull/149))

## [0.11.5](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.11.4...mentedb-extraction-v0.11.5) - 2026-07-11

### Fixed

- remove redundant format arg borrows (clippy 1.97 useless_borrows_in_formatting) ([#125](https://github.com/nambok/mentedb/pull/125))

### Other

- correct LongMemEval to the real 92.0% (460/500), replace cherry-picked composite with the honest baseline run + committed judge labels ([#124](https://github.com/nambok/mentedb/pull/124))

## [0.10.5](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.10.4...mentedb-extraction-v0.10.5) - 2026-07-06

### Fixed

- installable on debian and arm linux, publish mentedb-server ([#102](https://github.com/nambok/mentedb/pull/102))

## [0.10.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.10.0...mentedb-extraction-v0.10.1) - 2026-07-03

### Other

- lead with Claude Code hooks and connector integration paths, bump benchmark version to 0.10.0 ([#92](https://github.com/nambok/mentedb/pull/92))

## [0.10.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.9.2...mentedb-extraction-v0.10.0) - 2026-07-03

### Fixed

- dedup write-inference edges, make similarity bands exclusive, run inference in store_batch

### Other

- remove unimplemented vscode setup target from README
- align README and architecture docs with actual engine behavior

## [0.9.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.9.1...mentedb-extraction-v0.9.2) - 2026-05-13

### Fixed

- resolve clippy and fmt warnings in engine/SDK

### Other

- update LongMemEval benchmark results to 95.2% (476/500)

## [0.8.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.8.1...mentedb-extraction-v0.8.2) - 2026-04-26

### Other

- Merge pull request #76 from nambok/feat/enrichment-phase3-4
- add sleeptime enrichment to READMEs

## [0.8.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.8.0...mentedb-extraction-v0.8.1) - 2026-04-26

### Added

- add community detection and user model generation (Phase 3 & 4)

### Fixed

- address code review findings for Phase 3 & 4

## [0.8.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.7.2...mentedb-extraction-v0.8.0) - 2026-04-26

### Fixed

- entity resolver hyphen matching, context truncation overflow, doc comments

### Other

- add entity linking: name+embedding disambiguation, entity tags, SDK methods, tests
- fix READMEs — process_turn as primary API, remove deprecated ingest, fix class names
- rewrite quick start around process_turn
- remove unused MIN_WORD_LEN constant
- LLM-powered entity linking: replace threshold heuristics with EntityResolver + LLM pipeline

## [0.7.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.7.1...mentedb-extraction-v0.7.2) - 2026-04-26

### Other

- add installation section, update Docker and SDK examples

## [0.6.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.6.1...mentedb-extraction-v0.6.2) - 2026-04-26

### Added

- wire all 9 remaining cognitive subsystems into MenteDb ([#66](https://github.com/nambok/mentedb/pull/66))
- wire cognitive engine subsystems into MenteDb ([#65](https://github.com/nambok/mentedb/pull/65))
- token efficiency benchmark ([#63](https://github.com/nambok/mentedb/pull/63))

## [0.6.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.5.2...mentedb-extraction-v0.6.0) - 2026-04-20

### Added

- bincode index persistence, async LLM extraction, SDK concurrency

### Other

- update README test count, ARCHITECTURE server section, lib.rs module list

## [0.5.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.5.0...mentedb-extraction-v0.5.1) - 2026-04-19

### Fixed

- use rustls-tls instead of native-tls in extraction crate
- resolve all clippy warnings across workspace

### Other

- update MCP install to npx as primary method

## [0.5.0](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.4.2...mentedb-extraction-v0.5.0) - 2026-04-13

### Added

- add LongMemEval benchmark harness ([#48](https://github.com/nambok/mentedb/pull/48))

## [0.4.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.4.1...mentedb-extraction-v0.4.2) - 2026-04-07

### Other

- Add entity resolution with three tier strategy ([#43](https://github.com/nambok/mentedb/pull/43))

## [0.4.1](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.3.2...mentedb-extraction-v0.4.1) - 2026-04-07

### Other

- Wire LLM topic canonicalization into TransitionMap ([#42](https://github.com/nambok/mentedb/pull/42))

## [0.3.2](https://github.com/nambok/mentedb/compare/mentedb-extraction-v0.3.1...mentedb-extraction-v0.3.2) - 2026-04-07

### Added

- add CognitiveLlmService for LLM powered memory judgment ([#37](https://github.com/nambok/mentedb/pull/37))
