# memrie

Memory for any agent harness. Rust rewrite (v0.3.0) of `memrie-cli` 0.2.x:
one static binary, no bun, no node_modules. Full surface parity with 0.2.4.

- **Memory tiers** - working (RAM, token-bounded), episodic (sqlite, importance
  eviction + compression), semantic (sqlite, deduped facts, recall ranking, pins)
- **Embedding cache** - similarity-gated query/answer cache (threshold 0.92,
  7-day TTL, per-day hit/miss stats)
- **Embedders** - local hashed bag-of-words (384d, same algorithm as 0.2.4 so
  old cache entries stay comparable), Google `gemini-embedding-001`, OpenAI
  `text-embedding-3-small` (or any OpenAI-compatible endpoint)
- **Context builder** - budgeted packing of memory / docs / tools / history
  (4-char token estimate, 3000-token AGENTS.md cap)
- **CLI** - `extract` / `build` / `cache` / `memory` / `serve` / `mcp`
- **MCP server** - stdio JSON-RPC 2.0, the same 7 tools
- **HTTP sidecar** - same endpoints as the old Hono server
- **DB format** - same sqlite schema as memrie-cli 0.2.x; existing `memrie.db`
  files open as-is

Storage sits behind one trait (`src/store.rs`), so sqlite is the default today
and an alternative store can slot in without touching the tiers.

## Build

    cargo build --release

Bundled sqlite needs a C compiler for the build. No runtime dependencies
beyond libc.

## Usage

    memrie extract -m ./AGENTS.md -c ./chat.txt     # LLM-powered memory extraction
    memrie build --query "..." --memory ./AGENTS.md # packed context packet (JSON)
    memrie cache store --query "..." --answer "..."
    memrie cache lookup --query "..."
    memrie memory semantic --add "User prefers direct answers"
    memrie memory episodic --search "deploy"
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

- `MEMRIE_DB` - sqlite path (default `./memrie.db`)
- `MEMRIE_EMBEDDER` - `local` | `google` | `openai`
- `GOOGLE_API_KEY`, `GOOGLE_EMBED_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL_EMBED`
- extract: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`

## Parity notes

- Ids are FNV-1a 64-bit hex (were Bun.hash). New ids differ from ids the TS
  version generated; dedup is by normalized text, so facts still dedupe.
- `serve` health reports the same `0.2.0` version string as the TS build.
