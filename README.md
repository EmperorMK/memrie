# memrie

[![Version](https://img.shields.io/badge/version-0.8.0-blue)](https://github.com/EmperorMK/memrie)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange)](https://www.rust-lang.org)

Memory for agent harnesses in one static Rust binary. Certain answers over
conflicting keyed facts, with working, episodic and semantic tiers in local
SQLite. CLI, HTTP and MCP interfaces. No server to run, no account, no
runtime dependencies beyond libc.

## Quickstart

Install the prebuilt binary (Linux amd64 and arm64):

    curl -fsSL https://memrie.auxlo.xyz/install.sh | sh

The installer reads `releases/latest`, downloads the build for your
platform, verifies its sha256 against the release manifest, and installs to
`~/.local/bin/memrie`. Pin a version with
`curl -fsSL https://memrie.auxlo.xyz/install.sh | sh -s -- 0.8.0`, or pass
`--no-modify-path` to leave your shell profile alone. There is no macOS
build yet.

Or build from source (bundled SQLite needs a C compiler for the build):

    cargo build --release

A real session. The search query shares no substring with the stored fact;
recall fuses SQLite FTS5 BM25 with local semantic vectors, so
"preference" matches "prefers" and paraphrases with no shared words
still land:

    $ memrie --version
    memrie 0.8.0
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
        "createdAt": "2026-12-17T06:33:45.321Z",
        "recallCount": 2,
        "pinned": 0
      }
    ]

Keyed facts answer with certainty or say so. A dated value and an undated
conflicting value at equal trust do not determine an answer, so Memrie
returns both instead of picking a winner by arrival order:

    $ memrie fact set --key user.city --value Berlin --source user --trust 10 --valid-from 2026-01-01
    $ memrie fact set --key user.city --value Munich --source user --trust 10
    $ memrie fact get --key user.city
    {
      "scope": "",
      "key": "user.city",
      "status": "undetermined",
      "value": null,
      "reason": "maximal versions conflict and none dominates the others under trust and valid time, so the stored evidence does not determine a single value",
      "evidence": [
        { "value": "Berlin", "tombstone": false, "source": "user", "trust": 10, "valid_from": 1767225600 },
        { "value": "Munich", "tombstone": false, "source": "user", "trust": 10, "valid_from": null }
      ]
    }

Evidence entries also carry id, scope, key and recorded_at, trimmed here
for width. A higher-trust dated write settles it:

    $ memrie fact set --key user.city --value Toronto --source user --trust 20 --valid-from 2026-06-01
    $ memrie fact get --key user.city
    {
      "scope": "",
      "key": "user.city",
      "status": "determined",
      "value": "Toronto",
      "reason": "one maximal version",
      "evidence": [
        { "value": "Toronto", "tombstone": false, "source": "user", "trust": 20, "valid_from": 1780272000 }
      ]
    }

City examples rotate through Lagos, Berlin, Toronto, Tokyo and Sydney;
any value works the same way.

## Certain answers

Keyed facts are stored as versions of a (scope, key) pair, each with a
value or a deletion tombstone, a source, a trust level, and an optional
valid-from date. Versions are ordered by a partial priority: higher trust
dominates, at equal trust a later valid-from date dominates, and at equal
trust an undated version is incomparable with a dated one. Arrival order
never decides anything.

`fact get` takes the maximal versions, the ones no other version
dominates. If they all agree on one value, the answer is `determined`. If
they are all tombstones, the answer is `not_stored`. Otherwise the answer
is `undetermined`, returned with the maximal conflicting versions as
evidence and a plain reason. The context builder follows the same rule:
determined keyed facts enter the packet as facts, undetermined keys are
marked undetermined with their conflicting values, never presented as
settled.

This design is inspired by CertMem (arXiv 2612.24625), which confines the
LLM to extraction and query translation and leaves conflict decisions to
database semantics. Limits, plainly: answers are sound relative to the
stored versions, not relative to the truth, so extraction quality is the
caller's job. There are no dependency rules yet, so a fact derived from
another fact does not update when its source changes. Plain semantic
facts and FTS recall are unchanged and carry no conflict semantics.

## What is in it

- **Keyed facts**: versioned (scope, key) facts with certain answers,
  tombstone deletions, scope isolation, and full version history
- **Memory tiers**: working (RAM, token-bounded), episodic (SQLite,
  importance eviction, oldest episodes compressed into a summary episode
  when over capacity), semantic (SQLite, deduped facts, pins)
- **Recall**: hybrid over facts and episodes. FTS5 full-text index with
  porter stemming and BM25 magnitude fused with semantic cosine, small
  pin, recall-count and importance boosts. Exact names stay precise,
  zero-overlap paraphrase surfaces through the vector leg. Queries are
  sanitized into ORed terms, so FTS5 operator characters in user input
  cannot break the query. Databases from earlier versions open as-is,
  FTS backfills on open, vectors backfill lazily on first recall.
- **Embedding cache**: similarity-gated query and answer cache (threshold
  0.85, 7-day TTL evicted on lookup and store, per-day hit and miss
  stats). Rows are stamped with the embedding model, so vectors from
  another space, including pre-0.4.0 hashed rows, never compare.
- **Embedders**: local Ternlight mini by default (384d, vendored in
  `vendor/ternlight`, MIT, offline, English-focused, 128-token input
  with chunk pooling for longer text), Google `gemini-embedding-001`,
  OpenAI `text-embedding-3-small`, or any OpenAI-compatible endpoint.
  On the 20-query paraphrase bench in `examples/embed_bench.rs`,
  hybrid recall@1 is 18/20 against 7/20 for the retired hashed
  bag-of-words embedder. Peak RSS on the bench is about 10 MB
  (22.5 MB before the memory pass: compact native WordPiece tokenizer
  instead of the HuggingFace runtime, packed ternary weights with a
  reusable unpack arena, active-token scratch buffers, int8 stored
  vectors streamed during recall, bounded SQLite page cache).
- **Context builder**: budgeted packing of memory, docs, tools and history
  (4-char token estimate, 3000-token AGENTS.md cap)
- **CLI**: `extract` / `build` / `cache` / `memory` / `fact` / `serve` / `mcp` / `engine`
- **MCP server**: stdio JSON-RPC 2.0, 11 tools
- **HTTP sidecar**: local JSON endpoints on 127.0.0.1

Storage sits behind one trait (`src/store.rs`), so SQLite is the default
today and an alternative store can slot in without touching the tiers.

## Memory engine sidecar

`memrie engine --db ./memrie.db` runs a stdio JSON-lines protocol
(one request and one response per line, id-correlated, no HTTP port)
for harnesses that want Memrie as their memory engine:

    {"id":1,"method":"hello"}
    {"id":2,"method":"harvest","params":{"session":"s1","scope":"owner","summary":"## Memory Harvest\n- rule: never push without approval\n"}}
    {"id":3,"method":"bond","params":{"scope":"owner","tier":"small"}}
    {"id":4,"method":"match","params":{"query":"push approval","scope":"group:42","tier":"standard","shown":[]}}

Methods: `hello`, `harvest`, `claim`, `media_put`, `bond`,
`bond_manual`, `match`, `hot_delta`, `forget`, `recall`,
`timeline`, `feedback`, `alias`, `consolidate`, `note`,
`note_page`, `notes`, `episode`, `import`,
`export`, `stats`, `doctor`. Protocol version is in the `hello`
result; `media_put` is additive in protocol 1, so older clients are
unaffected.

Media is remembered as a descriptor claim. `media_put` takes a
searchable descriptor (caption, filename, transcript, or a
description the session model wrote), the media kind, a content
hash, scope, author, and a reference (local path and/or provider
file id, plus album id, mime type, dimensions, duration, and size
when known). The descriptor is FTS-indexed and embedded like any
claim, so paraphrase retrieval finds the file by meaning, and
`match`/`recall` hits on media claims carry a `media` reference the
harness can reattach. The file itself never enters context or the
bond. Dedupe is by scope and content hash: the same file re-sent in
one scope reinforces the one claim and merges new descriptor text,
while the same hash in another scope is a separate claim under the
same isolation rules. `forget` by claim id, content hash, or text
deletes the reference, and the local file when no remaining
reference in any scope points at it.

Consolidation is a deterministic curator, hash-gated so unchanged
content is a no-op, with no cue words and no extra model. It
collapses exact duplicates, merges near-identical unkeyed soft
claims by embedding cosine with a token-overlap guard (constraints,
rules, corrections, media, and keyed claims never merge silently;
the keeper inherits reinforcement count, last-seen time, and
sessions), flags same-key contradictions as undetermined instead of
picking a winner, flags claims and episodes recurring across three
or more sessions as promotion candidates for the next session model
to judge, demotes cold soft claims unseen for 90 days in bond order
and match ranking (constraints and profile claims never decay, and
explicit recall is never demoted), and compresses over-cap episode
raw text to a verbatim extractive selection of its own sentences,
capped and deterministic. The `consolidate` result reports every
merge, contradiction, promotion flag, demotion, and compression;
`doctor` reports the thresholds and flag counts.

Memory intelligence legs (0.8.0), each deterministic and
scope-filtered in SQL before ranking. Temporal: claims carry
`valid_from`/`valid_to` validity windows beside `recorded_at`
(bitemporal), supersession and forget close the window, `recall`
with `as_of` answers what was valid then labelled historical
(forgotten claims only under explicit `history`, labelled
forgotten), and `timeline` returns one key's versions in validity
order. Context linker: consolidation builds graph edges
(supersedes, same_key, co_session, co_entity, co_retrieved) and
match/recall expand one hop from the top direct seeds, scored
below the weakest direct hit. Entity aliases: explicit
"also known as" claims confirm, near-identical keys become
candidates promoted only after three sessions with no conflict,
and confirmed aliases expand query entity keys. Ranking feedback:
retrieval outcomes (injected, opened, cited, corrected) are logged
by id and score only, never query text, and tune ranking through a
multiplier clamped to 0.85 to 1.15 with constraints exempt from
demotion. The edge, alias, and feedback legs ship in shadow mode:
they log what they would add or change (`shadow_edge_hits` in
match/recall results, shadow events in `stats`/`doctor`) with zero
injection change until activated per leg with
`MEMRIE_EDGE_MODE=active`, `MEMRIE_ALIAS_MODE=active`, or
`MEMRIE_FEEDBACK_MODE=active` after their soak gates pass.

Typed claims (rule, correction, decision, preference, fact,
constraint) carry provenance, trust, confidence, and supersession;
conflicting maximal keyed claims read as undetermined, never as a
settled winner. Privacy scopes are strict: `owner` sees owner and
shared, `group:<id>` sees that group and shared, `shared` sees shared
only, and the scope filter runs in SQL before ranking or limits, so
owner facts cannot leak into a group context or the reverse. The bond
is a deterministic generated core sliced by tier budget
(small/standard/large) with manual text preserved outside the
generated markers. Hot delta returns hard claims recorded after a
watermark. Consolidation is hash-gated and idempotent. Import and
export round-trip claims JSONL, bond markdown, and notes
(topics/people/groups) trees.

Matching is hybrid over claims, notes, and episodes. The lexical leg
scores FTS5 candidates with the Ceraa matcher weights (field-weighted
BM25, synonym clusters at 0.6, entity identifiers, bigram boost,
evidence gate, recency decay, usage demotion for memories shown but
never opened) plus claim trust and confidence. The semantic leg
streams int8 Ternlight chunk vectors (one vector per chunk, so a
needle deep in a long note is not diluted). Its cosine floors are
calibrated in `examples/cosine_calibration.rs` (20 paraphrase
positives, 100 unrelated negatives, 380 in-corpus negatives, all
through the quantized production path): no single floor separates
the classes, so `recall` admits paraphrases at cosine 0.12 or above
(the weakest true paraphrase measured 0.130), `match` auto-injection
requires 0.20, queries under four content tokens require 0.35 on
either surface, semantic-only hits in `match` and on the small tier
must sit within 0.10 of the best in-scope cosine (explicit `recall`
keeps its tail), the small tier caps semantic-only hits at two
unless cosine is 0.55 or above, and query/doc pairs the local
WordPiece vocab cannot represent (UNK ratio over 0.25) or that cross
scripts get no semantic admission. Scope and status filter in SQL on
every leg before ranking or limits, and every guard input comes from
scope-filtered candidates only. `match` is the gated related-memory
block under tier limit and token budget; `recall` is the ungated
archive search, superseded claims included and marked, forgotten
ones gone. Legacy rows without vectors backfill lazily on search and
in consolidation.

## Usage

    memrie extract -m ./AGENTS.md -c ./chat.txt     # LLM-powered memory extraction
    memrie build --query "..." --memory ./AGENTS.md # packed context packet (JSON)
    memrie cache store --query "..." --answer "..."
    memrie cache lookup --query "..."
    memrie memory semantic --add "User prefers direct answers"
    memrie memory semantic --search "communication style preference"
    memrie memory episodic --search "deploy failure"
    memrie fact set --key user.city --value Tokyo --source user --trust 10 --valid-from 2026-01-01
    memrie fact get --key user.city
    memrie fact delete --key user.city --source user --trust 10 --valid-from 2026-06-01
    memrie fact history --key user.city
    memrie serve --port 3000                        # HTTP sidecar
    memrie mcp                                      # MCP over stdio
    memrie engine --db ./memrie.db                  # memory engine sidecar (stdio JSON-lines)

## MCP config

    {
      "command": "/path/to/memrie",
      "args": ["mcp"]
    }

Tools: `memrie_build_context`, `memrie_cache_lookup`, `memrie_cache_store`,
`memrie_memory_add`, `memrie_memory_recall`, `memrie_episodic_add`,
`memrie_working_add`, `memrie_fact_set`, `memrie_fact_get`,
`memrie_fact_delete`, `memrie_fact_history`.

## Environment

- `MEMRIE_DB`: SQLite path (default `./memrie.db`)
- `MEMRIE_EMBEDDER`: `local` (Ternlight mini) | `google` | `openai`
- `GOOGLE_API_KEY`, `GOOGLE_EMBED_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL_EMBED`
- extract: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`

## Notes

- Ids are FNV-1a 64-bit hex. Dedup is by normalized text, so the same fact
  added twice bumps its recall count instead of duplicating.
- `serve` health reports the binary version (`0.8.0`).
- Rust rewrite of `memrie-cli` 0.2.x. Existing `memrie.db` files open
  as-is: the embeddings table and cache model stamp are additive, and
  stored vectors are stamped by model so swapping embedders rebuilds
  the index instead of mixing spaces.
