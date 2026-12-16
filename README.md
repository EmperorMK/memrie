# memrie

[![Version](https://img.shields.io/badge/version-0.2.0-blue)](https://github.com/EmperorMK/memrie)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange)](https://www.rust-lang.org)

Memory for agent harnesses in one static Rust binary. Working, episodic and
semantic tiers in local SQLite, with CLI, HTTP and MCP interfaces. No server
to run, no account, no runtime dependencies beyond libc.

## Quickstart

Install the prebuilt binary (Linux amd64 and arm64):

    curl -fsSL https://memrie.auxlo.xyz/install.sh | sh

The installer reads `releases/latest`, downloads the build for your
platform, verifies its sha256 against the release manifest, and installs to
`~/.local/bin/memrie`. Pin a version with
`curl -fsSL https://memrie.auxlo.xyz/install.sh | sh -s -- 0.2.0`, or pass
`--no-modify-path` to leave your shell profile alone. There is no macOS
build yet.

Or build from source (bundled SQLite needs a C compiler for the build):

    cargo build --release

A real session. The search query shares no substring with the stored fact;
recall is SQLite FTS5 with porter stemming and BM25 ranking, so
"preference" matches "prefers":

    $ memrie --version
    0.2.0
    $ memrie memory semantic --add "User prefers direct answers"
    {
      "id": "1ddc313c3588ccf9"
    }
    $ memrie memory semantic --search "What is the user communication style preference?"
    [
      {
        "id": "1ddc313c3588ccf9",
        "text": "User prefers direct answers",
        "source": "cli",
        "createdAt": "2026-12-16T10:56:57.608Z",
        "recallCount": 2,
        "pinned": 0
      }
    ]

## What is in it

- **Memory tiers**: working (RAM, token-bounded), episodic (SQLite,
  importance eviction, oldest episodes compressed into a summary episode
  when over capacity), semantic (SQLite, deduped facts, pins)
- **Recall**: FTS5 full-text index over facts and episodes, porter stemming,
  BM25 ranking with small pin, recall-count, importance and recency boosts.
  Queries are sanitized into ORed terms, so natural questions work and FTS5
  operator characters in user input cannot break the query. Databases from
  earlier versions open as-is and are backfilled into the index on open.
- **Embedding cache**: similarity-gated query and answer cache (threshold
  0.92, 7-day TTL evicted on lookup and store, per-day hit and miss stats)
- **Embedders**: local hashed bag-of-words (384d), Google
  `gemini-embedding-001`, OpenAI `text-embedding-3-small`, or any
  OpenAI-compatible endpoint
- **Context builder**: budgeted packing of memory, docs, tools and history
  (4-char token estimate, 3000-token AGENTS.md cap)
- **CLI**: `extract` / `build` / `cache` / `memory` / `serve` / `mcp`
- **MCP server**: stdio JSON-RPC 2.0, 7 tools
- **HTTP sidecar**: local JSON endpoints on 127.0.0.1

Storage sits behind one trait (`src/store.rs`), so SQLite is the default
today and an alternative store can slot in without touching the tiers.

## Usage

    memrie extract -m ./AGENTS.md -c ./chat.txt     # LLM-powered memory extraction
    memrie build --query "..." --memory ./AGENTS.md # packed context packet (JSON)
    memrie cache store --query "..." --answer "..."
    memrie cache lookup --query "..."
    memrie memory semantic --add "User prefers direct answers"
    memrie memory semantic --search "communication style preference"
    memrie memory episodic --search "deploy failure"
    memrie serve --port 3000                        # HTTP sidecar
    memrie mcp                                      # MCP over stdio

## MCP config

    {
      "command": "/path/to/memrie",
      "args": ["mcp"]
    }

Tools: `memrie_build_context`, `memrie_cache_lookup`, `memrie_cache_store`,
`memrie_memory_add`, `memrie_memory_recall`, `memrie_episodic_add`,
`memrie_working_add`.

## Environment

- `MEMRIE_DB`: SQLite path (default `./memrie.db`)
- `MEMRIE_EMBEDDER`: `local` | `google` | `openai`
- `GOOGLE_API_KEY`, `GOOGLE_EMBED_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL_EMBED`
- extract: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`

## Notes

- Ids are FNV-1a 64-bit hex. Dedup is by normalized text, so the same fact
  added twice bumps its recall count instead of duplicating.
- `serve` health reports the binary version (`0.2.0`).
- Rust rewrite of `memrie-cli` 0.2.x, same SQLite schema, existing
  `memrie.db` files open as-is.
