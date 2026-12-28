# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.57.4](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.57.3...mentedb-consolidation-v0.57.4) - 2026-12-28

### Fixed

- a memory with an end to come can be replaced before it ([#646](https://github.com/nambok/mentedb/pull/646))

## [0.56.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.55.3...mentedb-consolidation-v0.56.0) - 2026-12-28

### Added

- what was forgotten does not come back by itself ([#631](https://github.com/nambok/mentedb/pull/631))
- keep on record what happened to a memory, and never mix users in a search ([#630](https://github.com/nambok/mentedb/pull/630))

## [0.55.3](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.55.2...mentedb-consolidation-v0.55.3) - 2026-12-28

### Added

- a list shows what is true now, and a query that is not understood is an error ([#627](https://github.com/nambok/mentedb/pull/627))

## [0.55.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.54.4...mentedb-consolidation-v0.55.0) - 2026-12-27

### Added

- a thing with a new name is found by both names ([#620](https://github.com/nambok/mentedb/pull/620))

## [0.51.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.50.2...mentedb-consolidation-v0.51.0) - 2026-12-24

### Added

- [**breaking**] a new conversation picks up where the last one ended ([#588](https://github.com/nambok/mentedb/pull/588))

## [0.50.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.50.0...mentedb-consolidation-v0.50.1) - 2026-12-23

### Fixed

- update libraries, and refuse an empty token secret ([#583](https://github.com/nambok/mentedb/pull/583))

## [0.50.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.49.0...mentedb-consolidation-v0.50.0) - 2026-12-23

### Fixed

- links stay fast before they are folded in, similar memories merge once a day, and a shorter README ([#581](https://github.com/nambok/mentedb/pull/581))

## [0.49.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.48.1...mentedb-consolidation-v0.49.0) - 2026-12-23

### Added

- [**breaking**] rank by relevance, recall by situation, reminders and corrections ([#578](https://github.com/nambok/mentedb/pull/578))

## [0.48.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.48.0...mentedb-consolidation-v0.48.1) - 2026-11-15

### Fixed

- bump zip to 9.4.1 in the python sdk lockfile and drop the beta banner ([#542](https://github.com/nambok/mentedb/pull/542))

## [0.48.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.47.1...mentedb-consolidation-v0.48.0) - 2026-11-09

### Added

- write-time provenance with session erase ([#541](https://github.com/nambok/mentedb/pull/541))
- memory tool endpoint in mentedb-server and SDKs ([#540](https://github.com/nambok/mentedb/pull/540))

## [0.47.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.47.0...mentedb-consolidation-v0.47.1) - 2026-11-06

### Other

- update Cargo.toml dependencies

## [0.46.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.45.0...mentedb-consolidation-v0.46.0) - 2026-11-05

### Added

- verified erase with cascade, on-disk scrub and receipt ([#527](https://github.com/nambok/mentedb/pull/527))

## [0.45.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.44.1...mentedb-consolidation-v0.45.0) - 2026-10-30

### Other

- *(storage)* store memories as compact records in 512 byte blocks instead of one 64 KB page each ([#514](https://github.com/nambok/mentedb/pull/514))

## [0.43.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.42.1...mentedb-consolidation-v0.43.0) - 2026-10-19

### Added

- propagate write inference confidence drops along dependency edges on both write paths ([#491](https://github.com/nambok/mentedb/pull/491))

## [0.42.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.42.0...mentedb-consolidation-v0.42.1) - 2026-10-19

### Other

- warm the salience decay input cache off the request path and keep it across quick close ([#489](https://github.com/nambok/mentedb/pull/489))

## [0.42.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.41.1...mentedb-consolidation-v0.42.0) - 2026-10-19

### Other

- ORDER BY salience DESC LIMIT loads only the top candidates ([#487](https://github.com/nambok/mentedb/pull/487))

## [0.41.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.41.0...mentedb-consolidation-v0.41.1) - 2026-10-19

### Fixed

- MQL salience filters and sorts on the current decayed value ([#484](https://github.com/nambok/mentedb/pull/484))

## [0.41.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.40.0...mentedb-consolidation-v0.41.0) - 2026-10-19

### Added

- server hosting gaps: memory updates, scoped ops, shutdown, auth scopes, batch read and MQL filter fixes ([#481](https://github.com/nambok/mentedb/pull/481))

## [0.40.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.39.2...mentedb-consolidation-v0.40.0) - 2026-10-19

### Other

- open from a persisted page map and scan MQL filters through the index ([#478](https://github.com/nambok/mentedb/pull/478))
- correct README, VISION and CONTRIBUTING claims against main ([#462](https://github.com/nambok/mentedb/pull/462))

## [0.39.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.38.0...mentedb-consolidation-v0.39.0) - 2026-10-18

### Added

- per tenant databases, scoped tokens, HTTPS, Bedrock on the task role and the full engine API in the server ([#469](https://github.com/nambok/mentedb/pull/469))

## [0.32.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.31.0...mentedb-consolidation-v0.32.0) - 2026-07-27

### Other

- Agent file sync: edit the file, memory mirrors it ([#385](https://github.com/nambok/mentedb/pull/385))
- agent file compliance benchmark moved from the platform repo ([#383](https://github.com/nambok/mentedb/pull/383))

## [0.31.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.30.0...mentedb-consolidation-v0.31.0) - 2026-07-26

### Other

- agent file ingestion and rule delivery channels ([#381](https://github.com/nambok/mentedb/pull/381))

## [0.27.3](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.27.2...mentedb-consolidation-v0.27.3) - 2026-07-24

### Other

- action rules in the core features list

## [0.27.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.27.0...mentedb-consolidation-v0.27.1) - 2026-07-24

### Added

- *(embed)* expose embed and embed_batch, honest benchmark timing ([#365](https://github.com/nambok/mentedb/pull/365))

## [0.23.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.22.1...mentedb-consolidation-v0.23.0) - 2026-07-22

### Added

- *(recall)* contextual-retrieval hook via an optional context field ([#334](https://github.com/nambok/mentedb/pull/334))

## [0.20.3](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.20.1...mentedb-consolidation-v0.20.3) - 2026-07-19

### Other

- *(readme)* fix inaccuracies found in the docs audit ([#309](https://github.com/nambok/mentedb/pull/309))

## [0.17.10](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.9...mentedb-consolidation-v0.17.10) - 2026-07-19

### Added

- one-command Prometheus + Grafana observability stack ([#291](https://github.com/nambok/mentedb/pull/291))

### Other

- update architecture diagram (hybrid retrieval + reranker, sharding fleet) ([#292](https://github.com/nambok/mentedb/pull/292))

## [0.17.5](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.4...mentedb-consolidation-v0.17.5) - 2026-07-19

### Added

- mentedb-server self-shards a fleet (gossip membership + placement + routing) ([#279](https://github.com/nambok/mentedb/pull/279))

## [0.17.4](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.3...mentedb-consolidation-v0.17.4) - 2026-07-19

### Other

- README scaling now points at the engine mentedb::sharding primitives ([#277](https://github.com/nambok/mentedb/pull/277))

## [0.17.3](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.2...mentedb-consolidation-v0.17.3) - 2026-07-19

### Other

- frame README sharding as DIY-today with elastic auto-scaling as the direction ([#274](https://github.com/nambok/mentedb/pull/274))
- reframe README Scaling as self-host guidance with a sharding example ([#273](https://github.com/nambok/mentedb/pull/273))
- add Scaling section to README ([#271](https://github.com/nambok/mentedb/pull/271))

## [0.17.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.1...mentedb-consolidation-v0.17.2) - 2026-07-17

### Other

- document MQL AS OF and decay reinforcement/never-delete behavior ([#270](https://github.com/nambok/mentedb/pull/270))

## [0.17.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.17.0...mentedb-consolidation-v0.17.1) - 2026-07-17

### Fixed

- truncate text on char boundaries to avoid UTF-8 panics ([#268](https://github.com/nambok/mentedb/pull/268))

## [0.16.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.15.1...mentedb-consolidation-v0.16.1) - 2026-07-17

### Fixed

- decay demotes but never deletes curated memories ([#260](https://github.com/nambok/mentedb/pull/260))

### Other

- release v0.16.0 ([#261](https://github.com/nambok/mentedb/pull/261))

## [0.16.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.15.1...mentedb-consolidation-v0.16.0) - 2026-07-17

### Fixed

- decay demotes but never deletes curated memories ([#260](https://github.com/nambok/mentedb/pull/260))

## [0.14.5](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.14.4...mentedb-consolidation-v0.14.5) - 2026-07-17

### Fixed

- derive salience decay on read instead of persisting it ([#249](https://github.com/nambok/mentedb/pull/249))

## [0.14.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.13.1...mentedb-consolidation-v0.14.0) - 2026-07-15

### Other

- release v0.14.0 ([#233](https://github.com/nambok/mentedb/pull/233))

## [0.13.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.13.0...mentedb-consolidation-v0.13.1) - 2026-07-15

### Added

- add orthogonal user_id isolation dimension (per-user scoping alongside agent_id) ([#232](https://github.com/nambok/mentedb/pull/232))

## [0.12.6](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.12.4...mentedb-consolidation-v0.12.6) - 2026-07-15

### Fixed

- prevent cross-user memory merge in consolidation (scope clustering by agent) ([#227](https://github.com/nambok/mentedb/pull/227))

### Other

- release v0.12.5 ([#226](https://github.com/nambok/mentedb/pull/226))

## [0.12.5](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.12.4...mentedb-consolidation-v0.12.5) - 2026-07-15

### Fixed

- prevent cross-user memory merge in consolidation (scope clustering by agent) ([#227](https://github.com/nambok/mentedb/pull/227))

## [0.12.3](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.12.2...mentedb-consolidation-v0.12.3) - 2026-07-15

### Other

- update architecture diagram (embedding providers incl. Bedrock, consolidation, injection/attention, trajectory + speculative) ([#220](https://github.com/nambok/mentedb/pull/220))
- add AWS Bedrock embeddings to the feature list ([#216](https://github.com/nambok/mentedb/pull/216))

## [0.11.13](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.11.12...mentedb-consolidation-v0.11.13) - 2026-07-12

### Other

- use the clean /v1/process_turn cloud endpoint in all examples ([#200](https://github.com/nambok/mentedb/pull/200))
- fix MenteDBChatHistory example, session_id is a required argument ([#196](https://github.com/nambok/mentedb/pull/196))

## [0.11.12](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.11.11...mentedb-consolidation-v0.11.12) - 2026-07-11

### Added

- *(sdk)* expose processTurn/ingest in Node SDK; rewrite onboarding docs around building an agent ([#195](https://github.com/nambok/mentedb/pull/195))

## [0.11.8](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.11.7...mentedb-consolidation-v0.11.8) - 2026-07-11

### Other

- live deps.rs dependency-status badge; group Dependabot updates into 1-2 PRs ([#169](https://github.com/nambok/mentedb/pull/169))
- add Dependabot badge to README ([#149](https://github.com/nambok/mentedb/pull/149))

## [0.11.5](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.11.4...mentedb-consolidation-v0.11.5) - 2026-07-11

### Other

- correct LongMemEval to the real 92.0% (460/500), replace cherry-picked composite with the honest baseline run + committed judge labels ([#124](https://github.com/nambok/mentedb/pull/124))

## [0.10.5](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.10.4...mentedb-consolidation-v0.10.5) - 2026-07-06

### Fixed

- installable on debian and arm linux, publish mentedb-server ([#102](https://github.com/nambok/mentedb/pull/102))

## [0.10.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.10.0...mentedb-consolidation-v0.10.1) - 2026-07-03

### Other

- lead with Claude Code hooks and connector integration paths, bump benchmark version to 0.10.0 ([#92](https://github.com/nambok/mentedb/pull/92))

## [0.10.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.9.2...mentedb-consolidation-v0.10.0) - 2026-07-03

### Other

- remove unimplemented vscode setup target from README
- align README and architecture docs with actual engine behavior

## [0.9.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.9.1...mentedb-consolidation-v0.9.2) - 2026-05-13

### Other

- update LongMemEval benchmark results to 95.2% (476/500)

## [0.8.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.8.1...mentedb-consolidation-v0.8.2) - 2026-04-26

### Other

- add sleeptime enrichment to READMEs

## [0.8.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.7.2...mentedb-consolidation-v0.8.0) - 2026-04-26

### Other

- fix READMEs — process_turn as primary API, remove deprecated ingest, fix class names
- rewrite quick start around process_turn

## [0.7.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.7.1...mentedb-consolidation-v0.7.2) - 2026-04-26

### Other

- add installation section, update Docker and SDK examples

## [0.6.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.6.1...mentedb-consolidation-v0.6.2) - 2026-04-26

### Added

- wire all 9 remaining cognitive subsystems into MenteDb ([#66](https://github.com/nambok/mentedb/pull/66))
- wire cognitive engine subsystems into MenteDb ([#65](https://github.com/nambok/mentedb/pull/65))
- token efficiency benchmark ([#63](https://github.com/nambok/mentedb/pull/63))

## [0.6.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.5.2...mentedb-consolidation-v0.6.0) - 2026-04-20

### Added

- bincode index persistence, async LLM extraction, SDK concurrency

### Other

- update README test count, ARCHITECTURE server section, lib.rs module list

## [0.5.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.5.0...mentedb-consolidation-v0.5.1) - 2026-04-19

### Other

- update MCP install to npx as primary method

## [0.5.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.4.2...mentedb-consolidation-v0.5.0) - 2026-04-13

### Added

- add LongMemEval benchmark harness ([#48](https://github.com/nambok/mentedb/pull/48))

## [0.4.1](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.3.2...mentedb-consolidation-v0.4.1) - 2026-04-07

### Other

- Wire LLM topic canonicalization into TransitionMap ([#42](https://github.com/nambok/mentedb/pull/42))
- release v0.4.0 ([#41](https://github.com/nambok/mentedb/pull/41))
- Add bi-temporal validity to memories and edges ([#35](https://github.com/nambok/mentedb/pull/35))

## [0.4.0](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.3.2...mentedb-consolidation-v0.4.0) - 2026-04-07

### Other

- Add bi-temporal validity to memories and edges ([#35](https://github.com/nambok/mentedb/pull/35))

## [0.3.2](https://github.com/nambok/mentedb/compare/mentedb-consolidation-v0.3.1...mentedb-consolidation-v0.3.2) - 2026-04-07

### Other

- release v0.3.2 ([#39](https://github.com/nambok/mentedb/pull/39))
- Add LLM accuracy benchmark results to README ([#38](https://github.com/nambok/mentedb/pull/38))
