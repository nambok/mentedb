# MenteDB

[![Crates.io](https://img.shields.io/crates/v/mentedb-core)](https://crates.io/crates/mentedb-core) [![npm](https://img.shields.io/npm/v/mentedb)](https://www.npmjs.com/package/mentedb) [![PyPI](https://img.shields.io/pypi/v/mentedb)](https://pypi.org/project/mentedb/) [![docs.rs](https://img.shields.io/docsrs/mentedb-core)](https://docs.rs/mentedb-core) [![CI](https://github.com/nambok/mentedb/actions/workflows/ci.yml/badge.svg)](https://github.com/nambok/mentedb/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/nambok/mentedb/blob/main/LICENSE)

**Memory for AI agents.** MenteDB remembers what was said, finds what matters for the next message, and replaces facts that changed. It is a database engine written in Rust, not a wrapper around another database.

> *mente* (Spanish): mind, intellect

## Which one is for me?

| I want to | Use | Runs on | Account |
|---|---|---|---|
| Give Claude Code, Codex, Cursor or another AI tool a memory | [The plugin or setup command](#claude-code-and-other-ai-tools) | Your computer or MenteDB Cloud | Only for the cloud |
| Add memory to my own Python, TypeScript or Rust app | [The library](#your-own-app) | Inside your app | None |
| Call an API and run nothing | [The hosted API](#hosted-api) | MenteDB Cloud | Yes |
| Run one server for several apps | [The server](#your-own-server) | Your machines | None |

## One call per turn

Whichever you pick, memory is one call: `process_turn`.

```text
each turn:
  1. build your prompt with the memories from last turn's `context`
  2. call your LLM, get a reply
  3. process_turn(user_message, reply), which returns `context` for the next turn
```

That is all you call. It finds what matters, saves the turn and links it to related memories. Merging memories that say the same thing and letting unused ones fade happen by themselves too: there is nothing to schedule. In Claude Code you do not even make the call, the plugin does it.

One thing depends on how you run it. Turning conversations into short facts and a user profile needs a language model:

| Where | Who does it |
|---|---|
| Claude Code plugin on your computer | Automatic, with the Claude account you are signed in to |
| MenteDB Cloud | Automatic |
| Library or your own server | Set `MENTEDB_LLM_PROVIDER` and `MENTEDB_LLM_API_KEY`, then [run enrichment](https://mentedb.com/docs/enrichment) between conversations. Without a model, saving and recalling still work |

## Claude Code and other AI tools

In Claude Code, add the marketplace:

```
/plugin marketplace add nambok/mentedb-mcp
```

Then install **one** of these, not both:

| | On your own computer | In the cloud |
|---|---|---|
| **Install** | `/plugin install mentedb-local@mentedb` | `/plugin install mentedb@mentedb` |
| **Account** | None | A MenteDB account |
| **Sign in** | Not needed | Once, with `/mentedb:login` |
| **Memories are kept** | In `~/.mentedb` on your computer | In MenteDB Cloud, the same on all your devices |
| **Model that writes the facts** | The Claude account already signed in to Claude Code. It counts toward your normal usage | Included |

For the cloud plugin, sign in once. This opens your browser, where you approve:

```
/mentedb:login
```

On a machine without a person, set `MENTEDB_API_KEY` to a key from [app.mentedb.com/sessions](https://app.mentedb.com/sessions) instead. The [Claude Code guide](https://mentedb.com/docs/claude-code) says how the two differ and how to move from one to the other.

For any other tool, one command sets it up on your own computer:

```bash
npx mentedb-mcp@latest setup codex --local
```

The names are `codex`, `gemini`, `copilot`, `cursor`, `opencode`, `devin`, `zed`, `cline` and `claude` (Claude Desktop). Details are in [mentedb-mcp](https://github.com/nambok/mentedb-mcp) and the [local guide](https://mentedb.com/docs/local).

## Your own app

The engine runs inside your process and keeps its data in a folder.

**Python**

```bash
pip install mentedb
```

```python
from mentedb import MenteDB

# "candle" is a small local model that searches by meaning. No API key.
db = MenteDB("./agent-memory", embedding_provider="candle")

# Turn 0: tell it something.
db.process_turn(
    user_message="I switched from Postgres to SQLite for side projects",
    assistant_response="Noted.",
    turn_id=0,
)

# Turn 1: it remembers.
result = db.process_turn(
    user_message="what database am I using for side projects?",
    turn_id=1,
)
for memory in result.context:   # put these in your next prompt
    print(memory.content)

db.close()
```

**TypeScript and Node**

```bash
npm install mentedb
```

```javascript
const { MenteDB } = require("mentedb");

const db = new MenteDB("./agent-memory");
db.processTurn("I switched from Postgres to SQLite for side projects", "Noted.", 0);

const result = db.processTurn("what database am I using for side projects?", undefined, 1);
for (const memory of result.context) console.log(memory.content);

db.close();
```

The Node package finds memories by keyword. To search by meaning from Node, call the hosted API or your own server.

**Rust:** `cargo add mentedb`, then follow the [Rust example](https://github.com/nambok/mentedb/blob/main/docs/BUILD_AN_AGENT.md#self-hosted--rust).

Raise `turn_id` by one on every turn.

[Build an agent](https://github.com/nambok/mentedb/blob/main/docs/BUILD_AN_AGENT.md) has the full loop for each language. There are also packages for [LangChain and CrewAI](https://mentedb.com/docs/integrations).

## Hosted API

Nothing to install. Get a key at [app.mentedb.com](https://app.mentedb.com), then:

```bash
export MENTEDB_API_KEY=mdb_your_key
curl -X POST https://api.mentedb.com/v1/process_turn \
  -H "Authorization: Bearer $MENTEDB_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_message":"I switched from Postgres to SQLite","assistant_response":"Noted.","turn_id":0}'
```

More in the [cloud guide](https://github.com/nambok/mentedb/blob/main/docs/CLOUD.md).

## Your own server

The Docker image includes a local model that searches by meaning:

```bash
docker run -p 6677:6677 -v mentedb-data:/var/mentedb/data ghcr.io/nambok/mentedb:latest
```

Or with Cargo:

```bash
cargo install mentedb-server --features local-embeddings
mentedb-server --data-dir ./data
```

Then call it:

```bash
curl -X POST http://localhost:6677/v1/process_turn \
  -H "Content-Type: application/json" \
  -d '{"user_message":"I switched from Postgres to SQLite","assistant_response":"Noted.","turn_id":0}'
```

Started like this, the server is open to anyone who can reach it. Before you expose it, set up [tokens and HTTPS](https://github.com/nambok/mentedb/blob/main/docs/SELF_HOSTING.md#tokens-and-scopes).

## What you get

- **Search by meaning and by keyword**, together, with a [query language](https://mentedb.com/docs/mql) when you need one
- **Facts that change.** A correction closes the old fact and keeps the history
- **Reminders** that come back when their time or moment has come
- **[Rules](https://mentedb.com/docs/action-rules)** that show up when the agent is about to do the thing they are about
- **[Separate memory](https://mentedb.com/docs/isolation)** per user and per agent
- **[Where it came from](https://github.com/nambok/mentedb/blob/main/docs/PROVENANCE.md)** recorded for every memory
- **[Real deletion](https://github.com/nambok/mentedb/blob/main/docs/FORGETTING.md)** of a memory and everything made from it, with a receipt

## Documentation

| | |
|---|---|
| Start | [Quickstart](https://mentedb.com/docs/quickstart), [Build an agent](https://github.com/nambok/mentedb/blob/main/docs/BUILD_AN_AGENT.md), [Inside process_turn](https://mentedb.com/docs/process-turn) |
| Libraries | [Python](https://github.com/nambok/mentedb/blob/main/sdks/python/README.md), [TypeScript](https://github.com/nambok/mentedb/blob/main/sdks/typescript/README.md), [Rust](https://mentedb.com/docs/sdk-rust), [Engine guide](https://github.com/nambok/mentedb/blob/main/docs/ENGINE_GUIDE.md) |
| Server | [Self hosting](https://github.com/nambok/mentedb/blob/main/docs/SELF_HOSTING.md), [REST API](https://github.com/nambok/mentedb/blob/main/docs/SERVER_API.md), [command line](https://mentedb.com/docs/cli), [metrics](https://mentedb.com/docs/observability), [several servers](https://mentedb.com/docs/scaling) |
| Inside | [Architecture and crates](https://github.com/nambok/mentedb/blob/main/docs/ARCHITECTURE.md), [benchmarks](https://github.com/nambok/mentedb/tree/main/benchmarks) |

## Contributing

See [CONTRIBUTING.md](https://github.com/nambok/mentedb/blob/main/CONTRIBUTING.md) for how to build and test. Found a bug or missing something? [Open an issue](https://github.com/nambok/mentedb/issues).

## License

Apache 2.0, see [LICENSE](https://github.com/nambok/mentedb/blob/main/LICENSE).
