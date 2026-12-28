# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.55.3](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.55.2...mentedb-embedding-v0.55.3) - 2026-12-28

### Added

- a list shows what is true now, and a query that is not understood is an error ([#627](https://github.com/nambok/mentedb/pull/627))

## [0.50.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.49.0...mentedb-embedding-v0.50.0) - 2026-12-23

### Fixed

- links stay fast before they are folded in, similar memories merge once a day, and a shorter README ([#581](https://github.com/nambok/mentedb/pull/581))

## [0.49.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.48.1...mentedb-embedding-v0.49.0) - 2026-12-23

### Added

- [**breaking**] rank by relevance, recall by situation, reminders and corrections ([#578](https://github.com/nambok/mentedb/pull/578))

## [0.48.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.48.0...mentedb-embedding-v0.48.1) - 2026-11-15

### Fixed

- bump zip to 9.4.1 in the python sdk lockfile and drop the beta banner ([#542](https://github.com/nambok/mentedb/pull/542))

## [0.48.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.47.1...mentedb-embedding-v0.48.0) - 2026-11-09

### Added

- write-time provenance with session erase ([#541](https://github.com/nambok/mentedb/pull/541))
- memory tool endpoint in mentedb-server and SDKs ([#540](https://github.com/nambok/mentedb/pull/540))

### Other

- *(deps)* bump tokenizers from 0.21.4 to 0.23.2 ([#538](https://github.com/nambok/mentedb/pull/538))

## [0.46.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.45.0...mentedb-embedding-v0.46.0) - 2026-11-05

### Added

- verified erase with cascade, on-disk scrub and receipt ([#527](https://github.com/nambok/mentedb/pull/527))

### Other

- *(deps)* upgrade tonic 0.14, prometheus 0.14, sha2 0.11, rcgen 0.14 ([#518](https://github.com/nambok/mentedb/pull/518))

## [0.45.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.44.1...mentedb-embedding-v0.45.0) - 2026-10-30

### Other

- *(storage)* store memories as compact records in 512 byte blocks instead of one 64 KB page each ([#514](https://github.com/nambok/mentedb/pull/514))

## [0.43.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.42.1...mentedb-embedding-v0.43.0) - 2026-10-19

### Added

- propagate write inference confidence drops along dependency edges on both write paths ([#491](https://github.com/nambok/mentedb/pull/491))

## [0.42.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.42.0...mentedb-embedding-v0.42.1) - 2026-10-19

### Other

- warm the salience decay input cache off the request path and keep it across quick close ([#489](https://github.com/nambok/mentedb/pull/489))

## [0.42.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.41.1...mentedb-embedding-v0.42.0) - 2026-10-19

### Other

- ORDER BY salience DESC LIMIT loads only the top candidates ([#487](https://github.com/nambok/mentedb/pull/487))

## [0.41.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.41.0...mentedb-embedding-v0.41.1) - 2026-10-19

### Fixed

- MQL salience filters and sorts on the current decayed value ([#484](https://github.com/nambok/mentedb/pull/484))

## [0.41.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.40.0...mentedb-embedding-v0.41.0) - 2026-10-19

### Added

- server hosting gaps: memory updates, scoped ops, shutdown, auth scopes, batch read and MQL filter fixes ([#481](https://github.com/nambok/mentedb/pull/481))

## [0.40.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.39.2...mentedb-embedding-v0.40.0) - 2026-10-19

### Other

- open from a persisted page map and scan MQL filters through the index ([#478](https://github.com/nambok/mentedb/pull/478))
- correct README, VISION and CONTRIBUTING claims against main ([#462](https://github.com/nambok/mentedb/pull/462))

## [0.39.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.38.0...mentedb-embedding-v0.39.0) - 2026-10-18

### Added

- per tenant databases, scoped tokens, HTTPS, Bedrock on the task role and the full engine API in the server ([#469](https://github.com/nambok/mentedb/pull/469))

## [0.32.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.31.0...mentedb-embedding-v0.32.0) - 2026-07-27

### Other

- Agent file sync: edit the file, memory mirrors it ([#385](https://github.com/nambok/mentedb/pull/385))
- agent file compliance benchmark moved from the platform repo ([#383](https://github.com/nambok/mentedb/pull/383))

## [0.31.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.30.0...mentedb-embedding-v0.31.0) - 2026-07-26

### Other

- agent file ingestion and rule delivery channels ([#381](https://github.com/nambok/mentedb/pull/381))

## [0.27.3](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.27.2...mentedb-embedding-v0.27.3) - 2026-07-24

### Other

- action rules in the core features list

## [0.27.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.27.0...mentedb-embedding-v0.27.1) - 2026-07-24

### Added

- *(embed)* expose embed and embed_batch, honest benchmark timing ([#365](https://github.com/nambok/mentedb/pull/365))

## [0.20.3](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.20.1...mentedb-embedding-v0.20.3) - 2026-07-19

### Other

- *(readme)* fix inaccuracies found in the docs audit ([#309](https://github.com/nambok/mentedb/pull/309))

## [0.17.10](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.17.9...mentedb-embedding-v0.17.10) - 2026-07-19

### Added

- one-command Prometheus + Grafana observability stack ([#291](https://github.com/nambok/mentedb/pull/291))

### Other

- update architecture diagram (hybrid retrieval + reranker, sharding fleet) ([#292](https://github.com/nambok/mentedb/pull/292))

## [0.17.5](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.17.4...mentedb-embedding-v0.17.5) - 2026-07-19

### Added

- mentedb-server self-shards a fleet (gossip membership + placement + routing) ([#279](https://github.com/nambok/mentedb/pull/279))

## [0.17.4](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.17.3...mentedb-embedding-v0.17.4) - 2026-07-19

### Other

- README scaling now points at the engine mentedb::sharding primitives ([#277](https://github.com/nambok/mentedb/pull/277))

## [0.17.3](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.17.2...mentedb-embedding-v0.17.3) - 2026-07-19

### Other

- frame README sharding as DIY-today with elastic auto-scaling as the direction ([#274](https://github.com/nambok/mentedb/pull/274))
- reframe README Scaling as self-host guidance with a sharding example ([#273](https://github.com/nambok/mentedb/pull/273))
- add Scaling section to README ([#271](https://github.com/nambok/mentedb/pull/271))

## [0.17.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.17.1...mentedb-embedding-v0.17.2) - 2026-07-17

### Other

- document MQL AS OF and decay reinforcement/never-delete behavior ([#270](https://github.com/nambok/mentedb/pull/270))

## [0.12.3](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.12.2...mentedb-embedding-v0.12.3) - 2026-07-15

### Other

- update architecture diagram (embedding providers incl. Bedrock, consolidation, injection/attention, trajectory + speculative) ([#220](https://github.com/nambok/mentedb/pull/220))
- add AWS Bedrock embeddings to the feature list ([#216](https://github.com/nambok/mentedb/pull/216))

## [0.12.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.12.1...mentedb-embedding-v0.12.2) - 2026-07-14

### Added

- *(embedding)* native AWS Bedrock (Titan) embedding provider (feature-gated) ([#213](https://github.com/nambok/mentedb/pull/213))

## [0.11.13](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.12...mentedb-embedding-v0.11.13) - 2026-07-12

### Other

- use the clean /v1/process_turn cloud endpoint in all examples ([#200](https://github.com/nambok/mentedb/pull/200))
- fix MenteDBChatHistory example, session_id is a required argument ([#196](https://github.com/nambok/mentedb/pull/196))

## [0.11.12](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.11...mentedb-embedding-v0.11.12) - 2026-07-11

### Added

- *(sdk)* expose processTurn/ingest in Node SDK; rewrite onboarding docs around building an agent ([#195](https://github.com/nambok/mentedb/pull/195))

## [0.11.10](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.9...mentedb-embedding-v0.11.10) - 2026-07-11

### Fixed

- revert hf-hub to 0.4 (1.0 rewrite breaks local-embeddings) + CI check for the feature ([#186](https://github.com/nambok/mentedb/pull/186))

## [0.11.9](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.8...mentedb-embedding-v0.11.9) - 2026-07-11

### Other

- *(deps)* bump candle-transformers from 0.10.2 to 0.11.0 ([#178](https://github.com/nambok/mentedb/pull/178))

## [0.11.8](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.7...mentedb-embedding-v0.11.8) - 2026-07-11

### Other

- live deps.rs dependency-status badge; group Dependabot updates into 1-2 PRs ([#169](https://github.com/nambok/mentedb/pull/169))
- *(deps)* bump candle-core from 0.10.2 to 0.11.0 ([#164](https://github.com/nambok/mentedb/pull/164))
- add Dependabot badge to README ([#149](https://github.com/nambok/mentedb/pull/149))

## [0.11.5](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.11.4...mentedb-embedding-v0.11.5) - 2026-07-11

### Other

- correct LongMemEval to the real 92.0% (460/500), replace cherry-picked composite with the honest baseline run + committed judge labels ([#124](https://github.com/nambok/mentedb/pull/124))

## [0.10.5](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.10.4...mentedb-embedding-v0.10.5) - 2026-07-06

### Fixed

- installable on debian and arm linux, publish mentedb-server ([#102](https://github.com/nambok/mentedb/pull/102))

## [0.10.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.10.0...mentedb-embedding-v0.10.1) - 2026-07-03

### Other

- lead with Claude Code hooks and connector integration paths, bump benchmark version to 0.10.0 ([#92](https://github.com/nambok/mentedb/pull/92))

## [0.10.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.9.2...mentedb-embedding-v0.10.0) - 2026-07-03

### Other

- remove unimplemented vscode setup target from README
- align README and architecture docs with actual engine behavior

## [0.9.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.9.1...mentedb-embedding-v0.9.2) - 2026-05-13

### Fixed

- resolve clippy and fmt warnings in engine/SDK

### Other

- update LongMemEval benchmark results to 95.2% (476/500)

## [0.8.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.8.1...mentedb-embedding-v0.8.2) - 2026-04-26

### Other

- add sleeptime enrichment to READMEs

## [0.8.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.7.2...mentedb-embedding-v0.8.0) - 2026-04-26

### Other

- fix READMEs — process_turn as primary API, remove deprecated ingest, fix class names
- rewrite quick start around process_turn

## [0.7.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.7.1...mentedb-embedding-v0.7.2) - 2026-04-26

### Other

- add installation section, update Docker and SDK examples

## [0.6.2](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.6.1...mentedb-embedding-v0.6.2) - 2026-04-26

### Added

- wire all 9 remaining cognitive subsystems into MenteDb ([#66](https://github.com/nambok/mentedb/pull/66))
- wire cognitive engine subsystems into MenteDb ([#65](https://github.com/nambok/mentedb/pull/65))
- token efficiency benchmark ([#63](https://github.com/nambok/mentedb/pull/63))

## [0.6.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.5.2...mentedb-embedding-v0.6.0) - 2026-04-20

### Added

- bincode index persistence, async LLM extraction, SDK concurrency

### Other

- update README test count, ARCHITECTURE server section, lib.rs module list

## [0.5.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.5.0...mentedb-embedding-v0.5.1) - 2026-04-19

### Other

- update MCP install to npx as primary method

## [0.5.0](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.4.2...mentedb-embedding-v0.5.0) - 2026-04-13

### Added

- add LongMemEval benchmark harness ([#48](https://github.com/nambok/mentedb/pull/48))

## [0.4.1](https://github.com/nambok/mentedb/compare/mentedb-embedding-v0.4.0...mentedb-embedding-v0.4.1) - 2026-04-07

### Other

- Wire LLM topic canonicalization into TransitionMap ([#42](https://github.com/nambok/mentedb/pull/42))
