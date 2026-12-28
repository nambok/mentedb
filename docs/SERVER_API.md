# Server REST API reference

Every HTTP endpoint `mentedb-server` serves, with the request fields it reads,
the response it returns, who may call it, and the errors it gives. For
installing and configuring the server, see [Self-hosting](./SELF_HOSTING.md).

The server listens on port `6677` (`--port`). Examples use
`http://localhost:6677`; with TLS on (see [HTTPS](./SELF_HOSTING.md#https)) use
`https://`. Request bodies are JSON, so send `Content-Type: application/json`
on every `POST`.

- [Conventions](#conventions)
- [Databases and URL layout](#databases-and-url-layout)
- [Authentication and access](#authentication-and-access)
- [Errors](#errors)
- [Global endpoints](#global-endpoints)
- [Memories](#memories)
- [Search and recall](#search-and-recall)
- [Turns and extraction](#turns-and-extraction)
- [Graph, history and conflicts](#graph-history-and-conflicts)
- [Pins, profile, entities and recent](#pins-profile-entities-and-recent)
- [Memory tool](#memory-tool)
- [Documents](#documents)
- [Maintenance and enrichment](#maintenance-and-enrichment)
- [Backups](#backups)
- [Console endpoints](#console-endpoints)
- [Spaces](#spaces)
- [WebSocket stream](#websocket-stream)

## Conventions

- **Times** are Unix timestamps in **microseconds** (`created_at`, `as_of`,
  `valid_from`, `valid_until`, `event_time`, `time_range`).
- **IDs** (memory, agent, user, space, document) are UUID strings.
- **Memory types**: `episodic`, `semantic`, `procedural`, `antipattern` (also
  accepted as `anti_pattern`), `reasoning`, `correction`. Case does not matter.
- **Edge types**: `caused`, `before`, `related`, `contradicts`, `supports`,
  `supersedes`, `derived`, `partof` (also accepted as `part_of`). Responses
  spell them in lower case, for example `partof`.
- **Deadlines.** Any request may carry `x-mentedb-deadline-ms: <n>`. Past
  `n` milliseconds the server answers `504` and long running handlers (paged
  lists, batch search, consolidation candidates) stop between steps. The
  server's own bound, `MENTEDB_REQUEST_TIMEOUT_MS`, applies when the header is
  absent, and the header can only shorten it. A header that is not a whole
  number is a `400`.

### The memory object

Endpoints that return a memory use this shape. Some add fields such as
`score`, `reason`, `hops` or `pinned`, noted per endpoint.

```json
{
  "id": "6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11",
  "agent_id": "00000000-0000-0000-0000-000000000000",
  "user_id": "00000000-0000-0000-0000-000000000000",
  "memory_type": "semantic",
  "content": "User prefers dark mode",
  "created_at": 1760745600000000,
  "accessed_at": 1760745600000000,
  "access_count": 0,
  "salience": 0.5,
  "confidence": 1.0,
  "space_id": "00000000-0000-0000-0000-000000000000",
  "valid_from": null,
  "valid_until": null,
  "event_time": null,
  "attributes": {},
  "tags": ["preferences"],
  "situations": [],
  "intention": null,
  "date": "2025-10-18",
  "note": null
}
```

The embedding vector is left out: it is large and rarely useful to a caller.
`GET /memories/{id}` and `GET /memories` include it as `embedding` when asked
with `?fields=embedding`. `valid_until` is set once a memory has been closed
(superseded, consolidated, or patched), and such a memory is left out of
current results. `event_time` is when what the memory says happened or became
true, when the writer gave one. Of two values of the same fact, the one with
the later event time (else `valid_from`, else `created_at`) is the current one.

`situations` says when the memory would matter, in up to eight short texts
written by whoever stores it. Write three to five messages someone might send
at such a moment: `"we need a currency field on invoices this sprint"` for a
rule about adding columns. Several examples work much better than one
description of the moment. They do two things. A memory comes up in context for
a prompt that is close to one of them, even if it shares no words with the
memory. And a `procedural` or `antipattern` memory with at least three stays out
of that context otherwise, unless the prompt says nearly what the memory says.
Direct searches always look at both the memory and its situations. Do not
reword the memory itself: that makes it harder to find in context.

`intention` is set for something to do later, such as "Rotate the signing key"
once the release is out:

```json
{
  "state": "waiting",
  "when": "the 2.4 release is out",
  "due": null,
  "expires": null,
  "shown_count": 0,
  "last_shown": null,
  "changed_at": null
}
```

`when` is the moment it is for, in words, and `due` a time. With a `when`,
`situations` hold messages someone might send once that moment has come; the
words of `when` are used if there are none. It comes up in
[context](#post-context) at that moment, or with the first prompt after `due`,
and then its `state` is `shown`. It stays open until somebody
[says](#post-memoriesidintention) that it is `done` or `cancelled`, or until
`expires`, 30 days after `due` unless given. Direct searches still find a closed
one, and `state` says so.

## Databases and URL layout

One server holds many databases. Each has its own directory, file lock and
indexes, so nothing is shared between them but the process.

- **The default database** lives at the data directory root and backs the
  routes directly under `/v1`, for example `POST /v1/memories`.
- **Named databases** live under `<data-dir>/dbs/<name>` and back the same
  routes under `/v1/db/{db}`, for example `POST /v1/db/alice/memories`. Every
  per database route below works under both prefixes. `/v1/db/default/...` is
  the default database.

A named database opens on first use. When it does not exist yet it is created,
unless `MENTEDB_AUTO_CREATE_DATABASES` is off, in which case the request gets
`404` until an admin creates it with [`POST /v1/databases`](#post-v1databases).
At most `MENTEDB_MAX_OPEN_DATABASES` (default `256`) named databases stay open;
past that, the least recently used idle ones are flushed and closed, and reopen
on their next request.

Database names are letters, digits, `-`, `_` and `.`, at most 128 characters,
not starting with `.`. Any other name is a `400`. This set is a stable
contract: dotted names such as `tenant.alice.notes` are valid and stay valid,
so callers may build hierarchical names, and each one is a single directory
(`<data-dir>/dbs/tenant.alice.notes`), never nested ones. Path separators (`/`,
`\`), `..` as a name, a leading `.`, spaces and non ASCII characters are always
refused, so a name can never reach outside the data directory.

The WebSocket stream, gRPC and `/metrics` serve the default database only.
gRPC checks tokens like the REST API: with auth on, a call needs a valid token
whose `dbs` admits `default`, and `Store`, `Forget` and `Relate` need the
write scope. `--grpc-port 0` or `MENTEDB_GRPC=off` turns the gRPC listener
off.

## Authentication and access

Auth is off until the server has a way to check tokens: an HS256 secret
(`--jwt-secret` / `MENTEDB_JWT_SECRET`) or a public key
(`MENTEDB_JWT_PUBLIC_KEY` inline, or `MENTEDB_JWT_PUBLIC_KEY_FILE`). With
neither, every endpoint except the admin ones is open. `--require-auth` makes
the server refuse to start without one. See
[Tokens and scopes](./SELF_HOSTING.md#tokens-and-scopes) for setup.

With auth on, send `Authorization: Bearer <token>`. These paths need no token:
`/v1/health`, `/v1/live`, `/v1/ready`, `/v1/auth/token`, `/metrics` and
`/console`. `/v1/cluster/gossip` takes only tokens the nodes sign themselves.

### Token claims

| Claim | Type | Meaning |
|-------|------|---------|
| `exp` | number | Expiry, Unix seconds. Required. |
| `agent_id` | string | Agent the token is bound to. Empty or absent for a token scoped to databases only. |
| `dbs` | array of strings | Databases the token may use: exact names, or globs where `*` matches any run of characters (`tenant.alice.*`). `"*"` means all. Absent means all, unless the server requires the claim (below). The default database is named `default`. |
| `scope` | string | `read`, `write` or `maintenance`. Absent means `write`, or `read` when `read_only` is set. Any other value makes the token invalid (`401`). |
| `read_only` | bool | Older spelling of `scope: "read"`. Default `false`. |
| `sub` | string | Subject the token was issued to. Keys the rate limit, and binds `dbs` when the server sets a subject pattern. |
| `jti` | string | Token id. Keys the rate limit when there is no `sub`. |
| `admin` | bool | Admin token. Default `false`. |
| `iss`, `aud` | string | Checked only when `MENTEDB_JWT_ISSUER` / `MENTEDB_JWT_AUDIENCE` are set. |

How the claims are applied:

- **Database scope.** A request to a database outside `dbs` is `403`
  (`token is not scoped to database '<name>'`). Admin tokens are not limited
  by `dbs`.
- **Required `dbs`.** When the server verifies tokens with a public key
  (tokens minted elsewhere, often one per tenant), a non admin token without
  `dbs` is refused (`401`), so a token can never reach every database by
  leaving the claim out. `MENTEDB_ALLOW_UNSCOPED_TOKENS=1` restores the old
  "absent means all" rule. With a shared secret the claim stays optional.
- **Subject binding.** With `MENTEDB_JWT_DBS_SUB_PATTERN` set, for example to
  `tenant.{sub}.*`, every `dbs` entry must match that pattern with `{sub}`
  replaced by the token's `sub`, or the token is refused (`401`). A token for
  `sub: "alice"` may then name `tenant.alice.notes` or `tenant.alice.*`, but
  not `tenant.bob.notes` or `*`. Tokens without a `sub`, or whose `sub` holds
  anything but letters, digits, `-` and `_`, are refused.
- **Scopes.** Levels are ordered and each includes the ones before it. A
  `read` token may use `GET` routes and these `POST` routes, which only read:
  `/recall`, `/search`, `/search/hybrid`, `/context`, `/query`,
  `/recall_for_action`. Every other `POST`, every `PATCH` and every `DELETE` is
  `403` (`token is read-only`), even for an admin token. `write` adds every
  memory write. `maintenance` adds dropping and backing up the databases the
  token names ([`DELETE /v1/db/{db}`](#delete-v1dbdb),
  [`POST /backup`](#post-backup)).
- **Agent binding.** When the token carries an `agent_id`, an `agent_id` in a
  request body that differs from it is `403`. Reading, changing, pinning or
  deleting a memory owned by another agent is `403`, unless the token is an
  admin token. List and search endpoints show such a caller its own memories
  plus shared ones (owned by the nil agent `00000000-0000-0000-0000-000000000000`).

### Admin access

Admin routes are database management (`/v1/databases`), backups (`/backup`,
`/backups`), dropping a database (`DELETE /v1/db/{db}`) and the console
endpoints (`/admin/...`). They need the admin key (`--admin-key` /
`MENTEDB_ADMIN_KEY`), sent as `x-api-key: <key>` or
`Authorization: Bearer <key>`. Database management, backups and drops also
accept a valid token with `"admin": true`; `POST /backup` and
`DELETE /v1/db/{db}` also accept a `maintenance` scope token whose `dbs` names
the database. The console endpoints accept only the admin key. With no admin
key configured, these routes answer `401`
(`admin endpoints disabled: no admin key`) to anyone without a qualifying
token. A missing key is `401`, a wrong one `403`.

## Errors

Errors are JSON with one field:

```json
{ "error": "missing or invalid 'content'" }
```

| Status | When |
|--------|------|
| `400` | Missing or invalid field, unknown type name, invalid database or backup name, no embedder for a text query, a malformed `x-mentedb-deadline-ms`, or auth disabled at `/v1/auth/token`. |
| `401` | Missing or invalid bearer token, expired token, unknown `scope`, a token without `dbs` where the server requires it, `dbs` outside the subject pattern, missing admin key, or admin endpoints disabled. |
| `403` | Token not scoped to the database, read scope on a write, a drop or backup without the maintenance scope or by a maintenance token without `dbs`, `agent_id` mismatch, memory owned by another agent, wrong admin key. |
| `404` | Memory, document or database not found (a database only when auto create is off). |
| `409` | Database already exists or in use, backup file name collision, a supersede whose replacement duplicates an existing memory, or a pin change refused because the memory duplicates another. |
| `429` | Rate limited: `{"error": "too many requests"}`. Each caller gets a token bucket: the token's `sub` (else `jti`, else agent) when authenticated, otherwise the client IP. Default 100 requests refilled at 10 per second; see `MENTEDB_RATE_LIMIT_BURST` and `MENTEDB_RATE_LIMIT_PER_SEC`. |
| `500` | Engine or storage failure. |
| `503` | Readiness check failed, embedding call failed, or an endpoint that needs an LLM or an embedder has none configured. |
| `504` | The request's deadline (`x-mentedb-deadline-ms` or `MENTEDB_REQUEST_TIMEOUT_MS`) passed before it finished. |

A request without `Content-Type: application/json`, or with a body that is not
valid JSON, is rejected before it reaches the handler (`415`, `400` or `422`)
with a plain text body instead of the JSON error object.

---

## Global endpoints

### `GET /v1/health`

Liveness. Answers as soon as the HTTP server runs, without touching the
database. No auth.

```json
{ "status": "ok", "version": "0.40.0", "uptime_seconds": 3600 }
```

`version` is the server's release version.

### `GET /v1/live`

Liveness only. No auth. Answers `{"status": "alive"}` without touching any
database, the disk or the embedder, so a slow dependency (an embedding service
outage, a slow volume) never gets a healthy process restarted. Point liveness
probes here.

### `GET /v1/ready`

Readiness. No auth. Checks, each with a 5 second timeout:

- `database`: the default database answers.
- `data_dir`: the data directory takes a write (a probe file is created and
  removed), so a read only or full mount shows up here.
- `database_lock`: a named probe database (`MENTEDB_READY_PROBE_DB`, default
  `readiness-probe`; empty turns the check off) opens, which takes its
  directory lock.
- `embedder`: when one is configured, it can embed a short probe text. The
  result is reused for 30 seconds so frequent probes stay cheap.
  `?embedder=skip` leaves this check out (`"skipped"`), for a readiness probe
  that must not call the embedding service.

The Docker image's `HEALTHCHECK` calls this route.

`200`:

```json
{
  "status": "ready",
  "checks": { "database": "ok", "data_dir": "ok", "database_lock": "ok", "embedder": "ok" }
}
```

`embedder` is `"not_configured"` when the server runs without one; that still
counts as ready.

`503`:

```json
{
  "status": "not_ready",
  "failed": ["embedder"],
  "checks": { "database": "ok", "data_dir": "ok", "database_lock": "ok", "embedder": "error: embed failed: ..." }
}
```

Use `/v1/live` (or `/v1/health`) for liveness (restart the process when it
stops answering) and `/v1/ready` for readiness (send traffic only when it
answers `200`). A Bedrock embedder that cannot reach Bedrock, or lacks
permission, makes the server not ready without making it unhealthy.

### `POST /v1/auth/token`

Issue an HS256 token signed with the server's secret. Needs the admin key and
a configured `--jwt-secret`. No bearer token.

Request:

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `agent_id` | string | `""` | Agent to bind the token to. Leave empty for a token scoped to databases only. |
| `expiry_hours` | number | `24` | Hours until the token expires. |
| `dbs` | array of strings | absent (all) | Databases the token may use: names or globs (`tenant.alice.*`); `"*"` for all. Names are validated. |
| `read_only` | bool | `false` | Issue a read only token. |
| `scope` | string | absent (`write`) | `read`, `write` or `maintenance`. |
| `sub` | string | absent | Subject for the `sub` claim. |

Every issued token also carries a fresh `jti`.

```bash
curl -X POST http://localhost:6677/v1/auth/token \
  -H "x-api-key: $MENTEDB_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"dbs": ["tenant.alice.*"], "scope": "maintenance", "sub": "alice", "expiry_hours": 1}'
```

```json
{
  "token": "eyJ0eXAi...",
  "agent_id": "",
  "dbs": ["tenant.alice.*"],
  "read_only": false,
  "scope": "maintenance",
  "sub": "alice"
}
```

This endpoint never issues admin tokens. Errors: `400` when no secret is
configured (`auth is disabled (no jwt-secret configured)`) or the body is
invalid, `403` when no admin key is configured or the key is wrong, `401` when
the key is missing.

When `MENTEDB_JWT_PUBLIC_KEY_FILE` is set the server verifies tokens with that
key only, so tokens from this endpoint are refused. Sign tokens with your own
private key instead.

### `GET /v1/databases`

Admin. Lists databases.

```json
{ "default": "default", "databases": ["alice", "bob"], "open": ["default", "alice"] }
```

`databases` is every named database on disk, sorted. `open` is what is open
right now, the default first.

### `POST /v1/databases`

Admin. Creates a named database.

```json
{ "name": "alice" }
```

`201`:

```json
{ "name": "alice", "status": "created" }
```

`409` when it already exists (including `default`), `400` for an invalid name.

### `DELETE /v1/databases/{name}`

Admin. Closes the database and permanently deletes its directory. Backups are
kept.

```json
{ "name": "alice", "status": "deleted" }
```

`400` for `default` or an invalid name, `404` when it does not exist, `409`
when a request is using it right now (retry).

### `DELETE /v1/db/{db}`

Drop one database without the admin claim: the same close and delete as
[`DELETE /v1/databases/{name}`](#delete-v1databasesname), allowed for the
admin key, an admin token, or a `maintenance` scope token whose `dbs` names
`{db}`.

```bash
curl -X DELETE http://localhost:6677/v1/db/tenant.alice.notes \
  -H "Authorization: Bearer $MAINTENANCE_TOKEN"
```

```json
{ "name": "tenant.alice.notes", "status": "deleted" }
```

`400` for `default` or an invalid name, `401` with nothing that qualifies,
`403` for a token without the maintenance scope or for another database, `404`
when it does not exist, `409` when a request is using it right now (retry).

### `POST /v1/batch/search`

Hybrid search across several databases in one call. The query text is
embedded once and reused for every database. Read.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `databases` | array of strings | | Databases to search, at least one and at most `MENTEDB_BATCH_MAX_DATABASES` (default `32`). |
| `query` | string | | Text, embedded once and used for keyword matching. |
| `embedding` | array of numbers | | Query vector instead of embedding `query`. |
| `k` | number | `10` | Results per database, at most `200`. |
| `context` | bool | `false` | Also return each database's heads up context (pins plus relevant memories, as [`POST /context`](#post-context) selects them). |
| `max_items` | number | `10` | Context size per database, at most `100`. |
| `agent_id`, `user_id` | UUID | the token's agent | Owner scope, as for `/search/hybrid`. |

Every database must be readable by the token, or the whole request is `403`
and nothing is searched. A database that does not exist is reported under
`errors` and never created; the others are still searched. The request's
deadline is checked between databases.

```json
{
  "results": [
    { "database": "tenant.alice.notes", "results": [ { "id": "...", "score": 0.031, ... } ], "context": [ ... ] },
    { "database": "tenant.alice.docs", "results": [ ... ], "context": [ ... ] }
  ],
  "errors": { "tenant.alice.archive": "database 'tenant.alice.archive' not found" }
}
```

### `GET /metrics`

Prometheus metrics for the default database and the process. No auth.

### `GET /console`

The bundled management console (HTML). No auth to load the page; its memory
browser calls the [console endpoints](#console-endpoints) with the admin key.

### `POST /v1/cluster/gossip`

Peer to peer membership exchange used when `MENTEDB_SHARDING` is on. `404`
when sharding is off. Not for clients: with auth on it needs a short lived
admin token signed with the token secret all nodes share, and answers `401`
without one.

---

## Memories

### `POST /memories`

Store one memory. Write.

| Field | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `agent_id` | UUID | yes | | Owning agent. Must match a token bound to an agent. |
| `memory_type` | string | yes | | One of the memory types. |
| `content` | string | yes | | The memory text. |
| `embedding` | array of numbers | no | server embeds `content` | A vector of the database's dimension. |
| `tags` | array of strings | no | `[]` | |
| `attributes` | object | no | `{}` | String, number and boolean values are kept; others are dropped. |
| `space_id` | UUID | no | nil | |
| `user_id` | UUID | no | nil | |
| `salience` | number | no | `0.5` | |
| `confidence` | number | no | `1.0` | |
| `valid_from`, `valid_until` | number | no | none | Microseconds. |
| `situations` | array of strings | no | `[]` | When the memory would matter. See [the memory object](#the-memory-object). At most eight are kept. |
| `intention` | object | no | none | Makes it something to do later: `when`, `due`, `expires`. Times are microseconds or text such as `2026-01-31T09:30:00Z`. Needs a `when`, a `due` or `situations`. |

`201`:

```json
{ "id": "6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11", "status": "stored" }
```

Write time inference runs on store: a memory that contradicts an older one
supersedes it or is flagged, per `MENTEDB_CONTRADICTION_POLICY`. When the
server runs with `--auto-extract` and an LLM, content that looks like a
conversation (at least two of `user:`, `assistant:`, `human:`, `ai:`, `q:`,
`a:` line markers) is also queued for fact extraction in the background.

### `POST /memories/batch`

Store up to 1000 memories in one call. Write. Every item takes the same fields
as `POST /memories`, and every item is validated before any is stored. Items
without an `embedding` are embedded together in one batch call.

```json
{
  "memories": [
    { "agent_id": "...", "memory_type": "semantic", "content": "Prefers tea" },
    { "agent_id": "...", "memory_type": "semantic", "content": "Lives in Lisbon", "tags": ["home"] }
  ]
}
```

`201`:

```json
{ "ids": ["...", "..."], "stored": 2 }
```

Validation errors name the item, for example `memories[1]: missing 'content'`.
A vector of the wrong dimension is `400`.

### `GET /memories`

A page of memories in a stable order (creation time, then insertion order).
Read.

| Query | Default | Meaning |
|-------|---------|---------|
| `limit` | `50` | Page size, at most `MENTEDB_LIST_MAX_LIMIT` (default `1000`). |
| `offset` | `0` | Matching memories to skip. |
| `tag` | none | Only memories with this tag, narrowed through the tag index before anything is loaded. |
| `include_inactive` | `0` | `1` also returns memories outside their validity window or superseded. |
| `fields` | none | `embedding` adds each memory's vector. |

A token bound to an agent sees its own memories plus shared ones (owned by the
nil agent); the owner filter also goes through the index.

```bash
curl "http://localhost:6677/v1/db/tenant.alice.notes/memories?tag=preferences&limit=2"
```

```json
{
  "database": "tenant.alice.notes",
  "limit": 2,
  "offset": 0,
  "next_offset": 2,
  "memories": [ { "id": "...", ... }, { "id": "...", ... } ]
}
```

`next_offset` is `null` on the last page. Without `include_inactive`, each
memory skipped by `offset` is loaded to check it is current, so very deep
offsets cost more than shallow ones.

### `GET /memories/{id}`

Read one memory. Returns the [memory object](#the-memory-object);
`?fields=embedding` adds its vector. `404` when it does not exist, `403` when
it belongs to another agent.

### `PATCH /memories/{id}`

Update a memory in place, keeping its id. Write. Every field is optional, but
at least one must be present.

| Field | Type | Meaning |
|-------|------|---------|
| `attributes` | object | Merged into the memory's attributes: listed keys are set, others kept. |
| `tags` | array of strings | Replaces the tags. The tag index follows. |
| `situations` | array of strings | Replaces when the memory would matter. `[]` removes it. |
| `valid_until` | number or `null` | Closes the validity window at this time (microseconds), or reopens it with `null`. |

```bash
curl -X PATCH http://localhost:6677/v1/memories/6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11 \
  -H "Content-Type: application/json" \
  -d '{"attributes": {"reviewed": true}, "tags": ["preferences", "ui"]}'
```

Returns the updated [memory object](#the-memory-object). The change is written
through the WAL like any store. `400` for an empty patch or a malformed field,
`404` when the memory does not exist, `403` when it belongs to another agent.

### `POST /memories/{id}/supersede`

Replace a memory with a new one. Write. The new memory is stored, the old one
is closed now (`valid_until`) and kept for history and point in time recall,
and a `supersedes` edge links the new memory to the old one, so
[`GET /memories/{id}/history`](#get-memoriesidhistory) of the new memory lists
the old one.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `content` | string | | Required. |
| `memory_type` | string | the old memory's | |
| `attributes` | object | `{}` | |
| `tags` | array of strings | `[]` | |
| `embedding` | array of numbers | embedded by the server | |
| `situations` | array of strings | the old memory's | When it would matter. |

The new memory keeps the old one's agent, user and space.

```json
{
  "id": "9a0e5c4b-1d2f-4e3a-8b7c-6d5e4f3a2b1c",
  "supersedes": "6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11",
  "superseded_at": 1760745600000000
}
```

`201` on success, `404` when the old memory does not exist, `403` when it
belongs to another agent, `409` when the replacement duplicates an existing
memory (nothing is stored or closed).

### `POST /memories/{id}/intention`

Say what became of something to do later. Write. Returns the memory.

| Field | Type | Meaning |
|-------|------|---------|
| `state` | string | `done`, `cancelled`, `moved`, or `waiting` to open it again. |
| `when`, `due` | string, time | For `moved`: the new moment or time. They replace both old ones. |
| `situations` | array of strings | For `moved`: messages someone might send at the new moment. |

`400` when the memory is not something to do later.

### `GET /intentions`

The things to do later that are open: by their time, then the newest first.
Read. `?closed=true` adds those done, cancelled and expired. Optional `agent_id`
and `user_id`.

```json
{ "database": "default", "intentions": [ { "id": "...", "content": "Rotate the signing key", "intention": { "state": "waiting", ... }, ... } ] }
```

### `DELETE /memories/{id}`

Forget one memory. Write. Either half of a conversation turn removes the turn.

A forgotten fact does not come back by itself: the conversation turn that told it
is no longer recalled, and what it said is left out when conversations are read
for facts. See [Forgetting](FORGETTING.md).

```json
{ "status": "deleted" }
```

### `POST /memories/{id}/erase`

Verified erase. Write. Removes the memory, every memory derived from it, and
every copy of their bytes in the database directory, then returns the
erasure receipt. The body is optional:

```json
{ "include_sources": false, "verify": true, "scrub_free_space": true }
```

Any field of the engine's `EraseOptions` may be set (`include_sources`,
`verify`, `scrub_free_space`, `remove_legacy_copies`, `zero_replaced_files`,
`max_cascade`, `text_match_min_bytes`, `verify_min_content_bytes`,
`verify_chunk_bytes`). The response:

```json
{
  "requested": "6f1c...",
  "erased": [{ "id": "6f1c...", "reason": "requested", "content_sha256": "9b2e...", "embedding_sha256": "40aa..." }],
  "ancestors_kept": [],
  "profiles_to_review": [],
  "erased_at_us": 1793845123000000,
  "steps": { "records_zeroed": 1, "index_vectors_scrubbed": 1, "free_space_bytes_zeroed": 0, "wal_scrubbed": true, "snapshots_rewritten": true, "replaced_files_zeroed": 9, "legacy_files_removed": [], "cache_entries_dropped": 0 },
  "verification": { "files_scanned": 14, "bytes_scanned": 1203456, "residual_found": false, "hits": [], "unreadable": [], "content_not_checked": [] }
}
```

`404` when the memory does not exist, `403` when it belongs to another agent
or the token is read only, `409` when the cascade would pass `max_cascade`
(nothing is changed). See [FORGETTING.md](FORGETTING.md).

### `POST /sessions/{session_id}/erase`

Verified erase of every memory written in a session (by provenance) and
everything derived from them, as one erase with one receipt. Write. The body
is optional and takes the same `EraseOptions` fields as the memory erase.
The response is the memory erase receipt with `session_id` added and
`requested` listing the session's memories:

```json
{
  "session_id": "conv-7",
  "requested": ["6f1c...", "a3d0..."],
  "erased": [{ "id": "6f1c...", "reason": "requested", "content_sha256": "9b2e...", "embedding_sha256": "40aa..." }],
  "ancestors_kept": [],
  "profiles_to_review": [],
  "erased_at_us": 1793845123000000,
  "steps": { "records_zeroed": 2, "wal_scrubbed": true, "snapshots_rewritten": true },
  "verification": { "files_scanned": 14, "residual_found": false, "hits": [] }
}
```

A session with no memories returns an empty receipt. `403` when a token bound
to an agent names a session holding another agent's memories (nothing is
erased), `409` when the cascade would pass `max_cascade`. See
[PROVENANCE.md](PROVENANCE.md).

### Provenance on memories

`POST /memories` and each item of `POST /memories/batch` accept a
`provenance` object, `{"session_id": "...", "source": "chat", "source_ref":
"msg-42", "said_by": "assistant", "status": "suggested"}`, all optional; a top
level `session_id` is a shorthand. `source` defaults to `api`. `said_by` is
`user`, `assistant` or `other`, `status` is `stated`, `planned`, `suggested`,
`quoted` or `rejected`; any other value is a `400`. It is recorded on the first write and never changed. Every
memory read returns `"provenance": {"session_id", "source", "source_ref",
"written_by", "written_at", "derived_from", "said_by", "status"}`, or null for a memory written
before provenance existed. Next to it, `date` is the day the memory speaks of
(`2026-01-31`) and `note` says who said it when that was not the user
("said by the assistant", "said by someone else"), else null. In the context of a
turn, `earlier` is the version of the fact the memory replaced: its `id`,
`content`, `date` and `until`, the day the newer one took over, else null. `since` lists what changed after
the memory was written and may have ended it, latest first: the `id`, `content`
and `date` of what is so now, and `why`, what the memory needed that is gone.
The maintenance sweep works this out once for each change, when an LLM is
configured. `GET /memories` takes `session_id` and `source`
query parameters, and `POST /search/hybrid` takes `session_id` and `source`
body fields, both resolved through the index. See [PROVENANCE.md](PROVENANCE.md).

### `POST /edges`

Create a typed, weighted edge between two memories. Write. `404` when either
does not exist, `403` when either belongs to another agent than the one the
token is bound to.

| Field | Type | Required | Default |
|-------|------|----------|---------|
| `source` | UUID | yes | |
| `target` | UUID | yes | |
| `edge_type` | string | yes | |
| `weight` | number | no | `1.0` |
| `label` | string | no | none |
| `valid_from`, `valid_until` | number | no | none |

`201`:

```json
{ "status": "created" }
```

### `GET /stats`

```json
{ "database": "alice", "memory_count": 1284, "uptime_seconds": 3600 }
```

---

## Search and recall

### `POST /search`

Nearest neighbors by vector. Read (allowed for read only tokens).

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `embedding` | array of numbers | | Query vector. |
| `query` | string | | Text the server embeds, used when `embedding` is absent. |
| `k` | number | `10` | Results. |
| `agent_id` | UUID | the token's agent | Limit to this agent's memories plus shared ones. Must match a token bound to an agent. |
| `user_id` | UUID or `"*"` | see [below](#whose-memories-a-search-reads) | Limit to this user's memories plus shared ones. |

One of `embedding` or `query` is required. A text query on a server without an
embedder is `400`.

#### Whose memories a search reads

This holds for every search: `/search`, `/search/hybrid`, `/search/batch`,
`/context`, `/recall`, `/action` and `/intentions`, and `Recall` and `Search`
over gRPC.

| `user_id` | What is searched |
|-----------|------------------|
| A user | That user's memories plus shared ones. |
| `"*"` | The memories of every user. |
| Left out | The shared memories, when several users have memories in the database. With one user or none, everything. |

So a forgotten `user_id` never puts one user's memories in front of another.
The agent of the token limits a search as well, whatever `user_id` says.

```json
{ "results": [ { "id": "...", "score": 0.83, "similarity": 0.83 } ] }
```

`score` is the cosine similarity.

### `POST /search/hybrid`

Vector similarity fused with BM25 keyword matching, at a point in time,
optionally scoped. Read.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `query` | string | | Text. Embedded by the server when `embedding` is absent, and used for keyword matching. |
| `embedding` | array of numbers | | Query vector. Wins over `query` for the vector half. |
| `k` | number | `10` | Results, at most `200`. |
| `as_of` | number | now | Only memories valid at this time (microseconds). |
| `time_range` | `[from, until]` | none | Time window, microseconds. |
| `tags` | array of strings | none | Tag filter. |
| `tags_mode` | `"and"` or `"or"` | `"and"` | Whether every tag or any tag must match. |
| `agent_id` | UUID | the token's agent | Limit to this agent's memories plus shared ones. Must match a token bound to an agent. |
| `user_id` | UUID or `"*"` | see [below](#whose-memories-a-search-reads) | Limit to this user's memories plus shared ones. |
| `project` | string | none | Current project. Memories tagged `scope:project:<other>` rank lower; they are not hidden. |
| `mmr_lambda` | number | server setting | Diversity weight for this request, `0` to `1`. `1` turns the pass off; lower values trade relevance for variety so near duplicates do not fill the results. |
| `rerank` | bool | `false` | Reorder the candidates with the built in lexical reranker (query term overlap blended with the first pass score). Needs `query` text. |
| `relevance_first` | bool | `false` | Choose the top `k` on relevance alone, then let decayed salience order just those. By default decayed salience is blended in before the cut, with a weight small enough to settle only near ties. |
| `salience_weight` | number | server setting (`0.05`) | Share of the score taken by decayed salience, `0` to `1`. |
| `context_boost` | bool or object | server setting | `false` turns off the small lift for turns beside a match. An object sets it: `neighbor_weight` (`0.10`), `session_weight` (`0.05`), `max_boost` (`0.15`), `expand_top` (`3`), `max_per_session` (`3`). |
| `may_abstain` | bool | `false` | Return only the best half or quarter of `k` when the best match is weak, and nothing when hardly any answer would match so weakly. |

One of `query` or `embedding` is required. When the server runs with
`MENTEDB_REFRESH_ACCESS_ON_SEARCH` on, the returned memories count as accessed
(`accessed_at`, `access_count`), written at the next flush.

```json
{
  "database": "alice",
  "as_of": 1760745600000000,
  "results": [ { "id": "...", "content": "...", "score": 0.93, "similarity": 0.71, "relevance": 0.96, "context_boost": 0.0, ... } ],
  "abstained": false
}
```

Each result is a [memory object](#the-memory-object) plus `score`, which orders
this result list, `similarity`, the cosine to the query and the only value to
compare with a threshold, `relevance` and `context_boost`. `abstained` is true
when `may_abstain` left the list empty.

### `POST /context`

Heads-up context for a prompt: pinned memories plus the most relevant ones,
each with its score and the reason it was picked. Read.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `query` | string | | Prompt text. |
| `embedding` | array of numbers | | Query vector instead of text. |
| `max_items` | number | `10` | Ranked items beyond pins, at most `100`. |
| `max_episodic` | number | `3` | Verbatim episodic items, at most `max_items`. |
| `session_id` | string | none | |
| `project` | string | none | Current project. |
| `exclude_ids` | array of UUIDs | `[]` | Memories to leave out, for example ones already in the prompt. |
| `in_view` | array of objects | `[]` | Memories the model has in front of it, each with its `id` and the `version` it was returned with. They are left out too, and those that changed since are named under `corrections`. |
| `message` | string | none | What the user just said, when the query holds more than that, such as the turn before. Things to do later come up by it alone. |
| `agent_id` | UUID | the token's agent | |
| `user_id` | UUID | none | |

```json
{
  "database": "alice",
  "memories": [
    { "id": "...", "content": "Always answer in Portuguese", "score": 1.0, "reason": "pinned", "version": "8d1c0e6fa2b94377", ... },
    { "id": "...", "content": "...", "score": 0.42, "reason": "relevant", ... }
  ],
  "omitted_pins": [ { "id": "...", "reason": "too_many" } ],
  "abstained": false,
  "corrections": [
    { "id": "...", "change": "replaced", "version": "...", "now": { "id": "...", "content": "...", "version": "...", ... } }
  ]
}
```

`reason` is `pinned`, `relevant`, `mode_rule`, or `situation` for a memory
whose [`situations`](#the-memory-object) the prompt matches. Something to do
later has `due` when its time has come and `moment` when the prompt is close to
the moment it is for. A prompt about the same thing at another moment can be
that close too, so tell the model to leave it out if the moment has not come. Pins are limited to 30 and
8000 characters, the ones a person pinned first. `omitted_pins` names every pin
left out and why: `too_many`, `too_large`, or `not_current` (expired or
replaced). `abstained` is true when nothing relevant was found and only pins
and rules, if any, are returned.

`corrections` tell what a model was shown that no longer holds. `change` is
`edited`, `replaced`, `ended` (nothing took its place) or `removed`, and `now` is
the memory that holds, or null. Keep the `version` given there for the old id,
and add the id and version of `now`, so that each change is told once. When the
model loses its context, start with an empty list again.

### `POST /context/outcome`

Tell the engine what became of the memories it gave for a prompt. Write.
Memories that one reply drew on belong together a little more; after two such
replies, a search that finds one of them can bring the other.

| Field | Type | Meaning |
|-------|------|---------|
| `shown` | array of UUIDs | The memories the model was given. |
| `reply` | string | What it answered. A shown memory counts as used when the reply holds most of its telling words. |
| `used` | array of UUIDs | The memories known to have been used, when the caller knows. |

Send `shown` or `used`, or both. Being shown together teaches nothing by
itself.

```json
{ "database": "default", "shown": 4, "used": 2 }
```

`404` when a memory does not exist, `403` when it belongs to another agent.

### `POST /recall`

Run an MQL query and get an assembled context window. Read.

```json
{ "query": "RECALL memories WHERE tag = \"preferences\" LIMIT 10" }
```

```json
{ "context": "...", "total_tokens": 212, "memory_count": 4 }
```

Optional `agent_id` and `user_id` limit the query to that owner's memories plus
shared ones ([without a user](#whose-memories-a-search-reads)). With a token bound to an agent it always runs for that agent.

`context` is the formatted context text. An MQL error is `400`, also
for a word the query language does not know and a filter that means nothing. A
list shows what is true now, or what was known and true `AS OF` a time. Queries
only read: `FORGET`, `RELATE` and `CONSOLIDATE` are refused with the endpoint to
use instead. `TRAVERSE` takes one condition, `WHERE edge_type = <type>`, which
limits the edges it follows.

In MQL, `salience` (in `WHERE` and `ORDER BY salience`) is the memory's
current decayed salience, the same value shown as health, not the stored base
salience a memory was written with. `WHERE salience > 0.5` returns memories
that are strong now; a memory stored high but unused for weeks has decayed
and does not match. Pinned memories keep their stored value. `confidence` does
not decay and compares as stored. This applies to `/recall`, `/query` and
`/admin/mql` alike.

### `POST /recall_for_action`

Memories that bear on an action about to happen: procedures, corrections and
rules ranked by how strongly they govern the action. Candidates come from
hybrid recall; a memory is admitted on semantic similarity or on a shared
keyword with the action text. Read.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `action` | string | | Text describing the action. Embedded when `embedding` is absent, and used for keyword matching. |
| `embedding` | array of numbers | | Action vector. |
| `k` | number | `10` | Results, at most `100`. |
| `agent_id`, `user_id` | UUID | the token's agent | Owner scope, as for `/search/hybrid`. |

One of `action` or `embedding` is required.

```bash
curl -X POST http://localhost:6677/v1/recall_for_action \
  -H "Content-Type: application/json" \
  -d '{"action": "git commit after editing the release notes", "k": 5}'
```

```json
{ "database": "default", "memories": [ { "id": "...", "memory_type": "procedural", "content": "Always run the formatter before committing", ... } ] }
```

---

## Turns and extraction

### `POST /process_turn`

The full per turn pipeline in one call: embed the message, recall context,
store both sides of the turn and link them. Finding facts in turns is
[enrichment](#post-enrich), which needs a model. Write. Delta serving (only what
changed since the owner's last turn) is tracked per database, agent and user
across requests. The user's message and the assistant's reply are stored as two
memories, tagged `role:user` and `role:assistant`: `stored_ids` holds both, and
`episodic_id` is the user's.

| Field | Type | Required | Meaning |
|-------|------|----------|---------|
| `user_message` | string | yes | |
| `assistant_response` | string | no | |
| `turn_id` | number | no (`0`) | |
| `project_context` | string | no | |
| `session_id` | string | no | One per conversation. The first message of a new session also brings the latest work and what matters most about the user. |
| `agent_id` | UUID | no | Must match a token bound to an agent, which is used when it is left out. Without either the turn is stored for every agent and recalls only memories that belong to no agent. |
| `user_id` | UUID | no | Without it the turn is stored for every user and recalls only memories that belong to no user. |
| `store` | bool | no (`true`) | `false` runs only the read half: recall, pain warnings and the delta. Nothing is written to the database. The response then has `"stored": false`, empty `stored_ids`, `null` `episodic_id`, and no extraction counts, and it adds `pinned_ids`, `omitted_pins` and `abstained` as in [`POST /context`](#post-context). |

```bash
curl -X POST http://localhost:6677/v1/process_turn \
  -H "Content-Type: application/json" \
  -d '{"user_message":"I switched from Postgres to SQLite","assistant_response":"Noted.","turn_id":0}'
```

```json
{
  "ok": true,
  "stored": true,
  "context": [
    { "id": "...", "content": "...", "memory_type": "semantic", "relevance_score": 0.71, "created_at": 1760745600000000, "date": "2025-10-18", "note": null, "earlier": null, "since": [] }
  ],
  "cache_hit": false,
  "stored_ids": ["..."],
  "episodic_id": "...",
  "contradictions": 1,
  "edges_created": 3,
  "inference_actions": 1,
  "pain_warnings": 0,
  "predicted_topics": ["sqlite"],
  "delta_added": ["..."],
  "delta_removed": []
}
```

`contradictions` and `pain_warnings` are counts.

### `POST /ingest`

Extract memories from a conversation with the configured LLM and store the
ones that pass the quality threshold. Write. `503` when no LLM provider is
configured.

| Field | Type | Required |
|-------|------|----------|
| `agent_id` | UUID | yes |
| `user_id` | UUID | no |
| `conversation` | string | yes |
| `space_id` | UUID | no |

```json
{
  "memories_stored": 3,
  "rejected_low_quality": 1,
  "rejected_duplicate": 0,
  "contradictions": 0,
  "stored_ids": ["...", "...", "..."]
}
```

`rejected_duplicate` and `contradictions` are always `0` here; duplicates and
contradictions are resolved by the engine when each memory is stored.

---

## Graph, history and conflicts

### `GET /memories/{id}/history`

The chain of older facts this memory replaced, newest predecessor first.
Versions the token may not see are left out.

Query: `depth` (default and maximum `64`).

```json
{
  "memory": { ... },
  "changes": [
    { "at": 1766930000000000, "what": "replaced", "by": "model", "other": "0198..." }
  ],
  "history": [ { ... }, { ... } ]
}
```

`changes` is what happened to this memory since it was stored, oldest first, at
most the last 32. They hold no text.

| Field | Meaning |
|-------|---------|
| `at` | When, in microseconds. |
| `what` | `replaced` (another memory took its place), `merged` (another one says the same and is recalled instead), `absorbed` (it took in another one that said the same), `ended`, `reopened` or `edited` (its text). |
| `by` | `request` (somebody asked for it), `engine` (its own rules) or `model` (a language model read both). |
| `other` | The other memory, if there is one. |

Changes made before this was recorded are not listed.

### `GET /memories/{id}/neighbors`

Memories within `depth` hops in the graph, with the edges between them.

| Query | Default | Meaning |
|-------|---------|---------|
| `depth` | `1` | Hops, at most `4`. |
| `edge_types` | all | Comma separated edge types to walk, for example `caused,supersedes`. |
| `direction` | `both` | `out`, `in` or `both`. |

At most 500 neighbors are returned.

```json
{
  "memory": { ... },
  "depth": 1,
  "neighbors": [ { "id": "...", "hops": 1, ... } ],
  "edges": [
    {
      "source": "...", "target": "...", "edge_type": "supersedes", "weight": 1.0,
      "created_at": 1760745600000000, "valid_from": null, "valid_until": null, "label": null
    }
  ]
}
```

### `GET /conflicts`

Contradiction and supersession edges with both memories of each pair. A
contradiction pair appears once.

Query: `limit` (default `50`, at most `1000`).

```json
{
  "contradicts": 2,
  "supersedes": 7,
  "conflicts": [
    { "edge_type": "contradicts", "weight": 0.9, "source": { ... }, "target": { ... } }
  ]
}
```

`contradicts` and `supersedes` count every such edge in the database;
`conflicts` lists the pairs the caller may see, up to `limit`.

---

## Pins, profile, entities and recent

The list endpoints here take `limit` (default `50`, at most `1000`) and return
newest first.

### `GET /pins`

Pinned memories, which every [`/context`](#post-context) response includes.

```json
{ "pins": [ { ... } ] }
```

### `POST /memories/{id}/pin` and `DELETE /memories/{id}/pin`

Pin or unpin a memory. Write. A pin is the tag `scope:always`; pinning also
adds `source:manual`. Pinned memories do not decay and are never archived.
Unpinning keeps the memory.

```json
{ "id": "...", "tags": ["scope:always", "source:manual"], "pinned": true, ... }
```

`409` when the engine refuses the change because the memory duplicates another
memory of the same owner.

### `GET /profile`

The user profile and the facts it is built from.

Query: `user_id` (default nil), `agent_id` (default the token's agent, else nil).

```json
{
  "user_id": "...",
  "agent_id": "...",
  "profile": { ... },
  "facts": ["Lives in Lisbon", "Prefers tea"]
}
```

`profile` is `null` when none has been built yet.

### `GET /entities`

Entities named by entity memories, with how many memories carry each, most
first, plus the names the entity resolver knows.

```json
{
  "entities": [ { "name": "max", "memory_count": 4 } ],
  "resolver": ["Max"]
}
```

`resolver` is empty for a caller bound to one agent, since the resolver is
shared by the whole database.

### `GET /entities/{name}/memories`

Memories tagged with an entity, after resolving the name to its canonical
form.

```json
{
  "name": "my dog",
  "canonical": "Max",
  "confidence": 0.9,
  "source": "rulebased",
  "memories": [ { ... } ]
}
```

`source` is `cache`, `rulebased`, `llm` or `identity`.

### `GET /recent`

The newest memories.

```json
{ "memories": [ { ... } ] }
```

## Memory tool

### `POST /memory_tool`

The backend for the client side memory tool (`memory_20250818`): one
`view`, `create`, `str_replace`, `insert`, `delete` or `rename` command over a
`/memories` file tree, with the same contract as MenteDB Cloud. The body is
the model's `tool_use` input, plus optional `agent_id` and `user_id`
choosing whose files to use (a token bound to an agent always uses its own).

```json
{ "command": "view", "path": "/memories" }
```

```json
{ "content": "Here're the files and directories up to 2 levels deep in /memories, excluding hidden items and node_modules:\n0B\t/memories", "is_error": false }
```

Command failures the model can fix (missing file, bad range, invalid path)
are `200` with `is_error: true`. `400` when the body is not a memory tool
call. Read only tokens may `view`; every other command needs write access,
else `403`. Commands, path rules and scoping are in
[Memory tool backend](./MEMORY_TOOL.md).

---

## Documents

### `POST /documents`

Load a long text as overlapping chunks, each stored as a memory and embedded
in one batch. Write. Paragraphs are kept whole when they fit, longer ones are
split on sentence boundaries, and each chunk after the first starts with the
end of the previous one.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `content` | string | required | The document text. |
| `title` | string | none | Stored as the `title` attribute. |
| `source` | string | none | Stored as the `source` attribute. |
| `agent_id` | UUID | the token's agent, else nil | |
| `user_id` | UUID | nil | |
| `memory_type` | string | `semantic` | |
| `tags` | array of strings | `[]` | Added to every chunk. |
| `chunk_chars` | number | `1500` | Between `100` and `8000`. |
| `overlap_chars` | number | `200` | At most half of `chunk_chars`. |

A document may produce at most 10000 chunks. Every chunk carries the tag
`doc:<document_id>` and the attributes `document_id`, `chunk_index` and
`chunk_count`.

`201`:

```json
{
  "database": "alice",
  "document_id": "0b7e...",
  "chunk_count": 12,
  "chunk_ids": ["...", "..."]
}
```

### `DELETE /documents/{document_id}`

Forget every chunk of a document. Write. Ownership of every chunk is checked
before any is forgotten.

```json
{ "database": "alice", "document_id": "0b7e...", "deleted": 12 }
```

`404` when no chunk carries that document id.

---

## Maintenance and enrichment

These run the server's upkeep jobs on one database on demand. They are writes,
so a read only token gets `403`; they do not need the admin key. The scheduled
sweep (`--maintenance-interval-hours`) runs the same work on every open
database.

### `POST /maintenance/decay`

```json
{ "database": "alice", "decayed": 1284 }
```

Decay is derived when memories are read, so this persists nothing; it reports
what the engine reports.

### `POST /maintenance/archive`

Evaluates every memory and forgets the ones flagged for deletion, capped per
run. Nothing is flagged unless the server runs with
`MENTEDB_FORGET_OLD_TURNS=1`. Memories flagged for archiving or consolidation are only counted.

```json
{
  "database": "alice",
  "evaluated": 1284,
  "keep": 1270,
  "flagged_archive": 6,
  "flagged_consolidate": 3,
  "flagged_delete": 5,
  "forgotten": 5,
  "capped": false
}
```

### `POST /maintenance/consolidate`

Folds paraphrased restatements into the older memory, then merges clusters of
near duplicates into one memory linked to its sources. Conversation memories
stay recallable; other sources are invalidated.

```json
{
  "database": "alice",
  "duplicates_merged": 4,
  "clusters_found": 2,
  "clusters_consolidated": 2
}
```

### `POST /maintenance/passages`

Gives long memories that lack them the vectors of their passages, so a fact
late in a long text is found by its meaning. Memories stored by an earlier
version lack them, and so do those stored while the embedder failed halfway.
Costs embedding calls. Safe to repeat.

```json
{ "database": "alice", "changed": 17 }
```

### `POST /maintenance/sweep`

The full sweep the scheduler runs.

```json
{ "database": "alice", "consolidated": 2, "decayed": 1284, "forgotten": 5 }
```

### `GET /consolidation_candidates`

Clusters of near duplicate memories that could be merged. Read only: nothing
is merged or changed.

| Query | Default | Meaning |
|-------|---------|---------|
| `min_cluster` | server setting (at least `2`) | Smallest cluster to report. |
| `similarity` | server setting | Cosine similarity, `0` to `1`, at which memories group. |

The engine only considers episodic memories older than a day that were
accessed more than twice. A token bound to an agent sees only clusters made
entirely of memories it may see.

```json
{
  "database": "alice",
  "min_cluster": 2,
  "similarity": 0.85,
  "clusters": [
    { "topic": "...", "avg_similarity": 0.91, "memories": [ { "id": "...", ... }, { "id": "...", ... } ] }
  ]
}
```

### `POST /consolidate`

Merge exactly the given memories. Write. The sources are closed, not deleted,
and a new semantic memory links back to them with `derived` edges.

```json
{ "ids": ["6f1c0d0e-2a51-4a8e-9a57-3f0a3c2b9e11", "9a0e5c4b-1d2f-4e3a-8b7c-6d5e4f3a2b1c"] }
```

`201`:

```json
{ "database": "alice", "id": "...", "consolidated": ["6f1c0d0e-...", "9a0e5c4b-..."] }
```

`400` for fewer than two different ids, `404` when one does not exist, `403`
when one belongs to another agent.

### `POST /enrich`

Runs the LLM enrichment pipeline over memories stored since the last run:
extraction, entity linking, communities and the user model. Write. `503` when
no LLM provider or no embedder is configured.

Enrichment runs on its own bounded pool of threads (`MENTEDB_ENRICH_WORKERS`,
default `1`), separate from the threads that serve requests, so a long LLM
pipeline never holds up reads; requests beyond the pool size wait for a slot.
Extraction uses the LLM model (`--llm-model`); the judge steps (entity
linking, community summaries, the user model) use the reader model
(`--llm-reader-model`) when one is set. The watermark of the last run is kept
on disk, so a restart or a reopened database does not enrich everything again.

Every memory enrichment derives carries `origin: "derived"` and
`derived_kind` (`fact`, `entity`, `community` or `profile`) in its attributes,
plus any attributes named in `MENTEDB_ENRICH_COPY_ATTRIBUTES`, copied from its
source memories (the first source holding a key wins; a profile has no single
source and copies nothing).

```json
{
  "database": "alice",
  "memories_stored": 9,
  "edges_created": 14,
  "entities_extracted": 3,
  "duplicates_skipped": 1,
  "contradictions_found": 0,
  "sync_linked": 5,
  "llm_linked": 2,
  "communities_created": 1,
  "user_model_updated": true
}
```

---

## Backups

Admin, and for `POST /backup` also a `maintenance` scope token whose `dbs`
names the database. Backups are written under `MENTEDB_BACKUP_DIR` (default
`<data-dir>/backups`), one subdirectory per database. There is no restore
endpoint; see [Backups and restore](./SELF_HOSTING.md#backups-and-restore).

### `POST /backup`

Flushes the database and writes one backup file. Without a body the file is
named `<database>-<UTC time>.mentebackup`, for example
`alice-20261018T021500.123Z.mentebackup`. An optional body chooses the name:

```json
{ "name": "nightly/2026-10-19" }
```

The name is a relative path of segments made of letters, digits, `-`, `_` and
`.`, separated by `/`; absolute paths, empty segments, `.` and `..` are a
`400`, and the file always lands under `<backup dir>/<database>/`
(`.mentebackup` is appended when missing, so the example writes
`<backup dir>/alice/nightly/2026-10-19.mentebackup`). Writes that land while the files are
read may or may not be included; pause writers for an exact point in time. A
backup of the default database leaves out the named databases and the backup
directory.

`201`:

```json
{
  "database": "alice",
  "file": "alice-20261018T021500.123Z.mentebackup",
  "manifest": {
    "created_at": 1760753700123000,
    "size_bytes": 696320,
    "memory_count": 9,
    "version": "mentedb-backup-v1"
  }
}
```

In the manifest, `memory_count` is the number of files in the backup and
`size_bytes` their total size. `500` when the backup directory contains the
database's directory.

### `GET /backups`

Backups of this database, newest first.

```json
{
  "database": "alice",
  "backups": [ { "file": "alice-20261018T021500.123Z.mentebackup", "manifest": { ... } } ]
}
```

---

## Console endpoints

Used by `/console` and the `mentedb` command line client's remote mode. They
need the admin key in `x-api-key` or `Authorization: Bearer`; admin tokens are
not accepted here.

### `GET /admin/memories`

A page of memories.

| Query | Default | Meaning |
|-------|---------|---------|
| `limit` | `50` | `1` to `200`. |
| `offset` | `0` | |
| `agent` | none | Owning agent UUID. |
| `type` | none | Memory type. |
| `q` | none | Case insensitive content substring. |

```json
{ "total": 1284, "limit": 50, "offset": 0, "memories": [ { ... } ] }
```

### `DELETE /admin/memories/{id}`

```json
{ "status": "deleted", "id": "..." }
```

### `POST /admin/mql`

```json
{ "mql": "RECALL memories WHERE type = semantic LIMIT 5" }
```

```json
{ "count": 5, "memories": [ { "score": 0.8, ... } ] }
```

An MQL error is `400`.

---

## Spaces

Memory spaces group memories for sharing between agents. The space registry
is kept in memory and is not saved across restarts. These routes are global,
not per database.

### `POST /v1/spaces`

```json
{ "name": "team-notes" }
```

The owner is the token's agent; without auth, send `agent_id` in the body.
`201`:

```json
{ "id": "...", "name": "team-notes", "owner": "..." }
```

### `GET /v1/spaces`

Spaces the token's agent can access. Needs a token bound to an agent; without
one it is `401`.

```json
{ "spaces": [ { "id": "...", "name": "team-notes", "owner": "..." } ] }
```

### `POST /v1/spaces/{id}/grant`

Grant another agent access. Needs a token bound to an agent (without auth it
is `401`), and the caller must hold admin permission on the space or use an
admin token.

```json
{ "agent_id": "...", "permission": "read" }
```

`permission` is `read`, `write`, `readwrite` (or `read_write`) or `admin`.

```json
{ "status": "granted" }
```

---

## WebSocket stream

### `GET /v1/ws/stream`

Upgrades to a WebSocket on the default database. Needs a bearer token when
auth is on. Send text frames as JSON:

```json
{ "type": "query", "data": "RECALL memories WHERE tag = \"preferences\" LIMIT 5" }
```

A token bound to an agent queries that agent's memories plus shared ones.

The reply is `{"type": "result", "data": {"context": "...", "total_tokens": 120, "memory_count": 3}}`,
or `{"type": "error", "data": "..."}`. A `{"type": "token", "data": ...}`
message is echoed back as `{"type": "ack", "data": ...}`.
