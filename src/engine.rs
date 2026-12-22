// Memory engine core: typed claims with provenance and supersession,
// privacy scopes enforced before ranking, compaction harvest, bond
// generation with manual preservation, hot delta, hash-gated
// consolidation, generated notes pages, tier budgets, and hybrid
// matching (Phase B): FTS5 lexical candidates scored with the Ceraa
// matcher weights and evidence gate (src/matcher.rs), fused with
// Ternlight semantic cosine over int8 chunk vectors for claims, notes,
// and episodes. Scope and status filter in SQL on every candidate leg
// (lexical, semantic scan, entity lookup, backfill) before any top-k,
// so out-of-scope rows can neither leak nor displace in-scope hits.
//
// Scope model (strict isolation, both directions):
//   "owner"       sees owner + shared
//   "group:<id>"  sees group:<id> + shared
//   "shared"      sees shared only
// Owner facts never enter a group context and group facts never enter
// the owner context. Every read path filters scope in SQL before any
// ranking, top-k, or budget truncation, so a high-scoring out-of-scope
// row can never displace or leak into an in-scope result.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection};
use serde::Serialize;
use serde_json::{json, Value};

use crate::embedder::{text_chunks, Embedder, TernlightEmbedder};
use crate::matcher;
use crate::memory_format;
use crate::mem::hybrid::{
    self, MATCH_SEMANTIC_THRESHOLD, SEMANTIC_ONLY_CAP_SMALL, SEMANTIC_THRESHOLD, STRONG_COSINE,
};
use crate::store::quantize_i8;
use crate::tokens::estimate_tokens;
use crate::util::fnv64;

pub const PROTOCOL_VERSION: i64 = 1;
pub const CLAIM_KINDS: &[&str] = &["rule", "correction", "decision", "preference", "fact", "constraint"];
/// Kinds that ride the hot delta: hard claims a pinned bond snapshot
/// must not hide until the next fold.
const HARD_KINDS: &[&str] = &["rule", "correction", "decision", "constraint"];
pub const GENERATED_START: &str = "<!-- memrie:generated:start -->";
pub const GENERATED_END: &str = "<!-- memrie:generated:end -->";
/// Curator constants (deterministic, no extra model, no cue words).
/// Semantic dedupe only merges near-identical unkeyed soft claims:
/// a high cosine floor plus a token-overlap guard, constraints and
/// other hard kinds excluded, keyed claims left to supersession and
/// undetermined handling.
pub const SEMANTIC_DEDUPE_COSINE: f64 = 0.55;
pub const SEMANTIC_DEDUPE_JACCARD: f64 = 0.35;
pub const PROMOTION_SESSIONS: i64 = 3;
pub const DECAY_COLD_DAYS: i64 = 90;
pub const EPISODE_RAW_CAP_CHARS: usize = 4_000;
pub const EPISODE_COMPRESSED_CAP_CHARS: usize = 1_600;
pub const MEDIA_KINDS: &[&str] = &["photo", "voice", "document", "video", "audio", "sticker", "animation", "other"];

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TierBudget {
    pub tier: &'static str,
    pub bond_tokens: usize,
    pub match_tokens: usize,
    pub hot_delta_tokens: usize,
    pub match_limit: usize,
    pub recall_limit: usize,
    /// Chunk vectors streamed per kind in one semantic scan.
    pub semantic_scan_limit: usize,
    /// Lexical candidates taken per kind before scoring.
    pub candidate_limit: usize,
    /// Legacy rows embedded (backfilled) per search, newest first.
    pub backfill_limit: usize,
}

pub fn tier_budget(tier: &str) -> TierBudget {
    match tier {
        "small" => TierBudget { tier: "small", bond_tokens: 600, match_tokens: 400, hot_delta_tokens: 200, match_limit: 5, recall_limit: 10, semantic_scan_limit: 2_000, candidate_limit: 40, backfill_limit: 16 },
        "large" => TierBudget { tier: "large", bond_tokens: 4000, match_tokens: 2500, hot_delta_tokens: 1000, match_limit: 20, recall_limit: 50, semantic_scan_limit: 20_000, candidate_limit: 160, backfill_limit: 64 },
        _ => TierBudget { tier: "standard", bond_tokens: 1500, match_tokens: 1000, hot_delta_tokens: 500, match_limit: 10, recall_limit: 25, semantic_scan_limit: 10_000, candidate_limit: 80, backfill_limit: 32 },
    }
}

/// Normalize a scope string. Unknown shapes collapse to owner only when
/// empty; anything else is kept verbatim as its own isolated scope.
pub fn normalize_scope(scope: &str) -> String {
    let s = scope.trim();
    if s.is_empty() {
        "owner".to_string()
    } else {
        s.to_string()
    }
}

/// Scopes visible from a context scope. The single source of truth for
/// isolation; SQL filters use exactly this list.
pub fn visible_scopes(scope: &str) -> Vec<String> {
    let s = normalize_scope(scope);
    if s == "shared" {
        vec!["shared".to_string()]
    } else {
        vec![s, "shared".to_string()]
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

pub fn normalize_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

#[derive(Debug, Clone, Serialize)]
pub struct Claim {
    pub id: String,
    pub kind: String,
    pub key: Option<String>,
    pub text: String,
    pub scope: String,
    pub source: String,
    pub session: Option<String>,
    pub confidence: f64,
    pub trust: i64,
    /// active | superseded | forgotten | undetermined (computed for
    /// conflicting maximal keyed claims, never stored as settled)
    pub status: String,
    pub supersedes: Option<String>,
    pub superseded_by: Option<String>,
    pub valid_from: Option<i64>,
    /// End of validity window (supersession or forget time); null
    /// while the claim is still valid. Bitemporal: valid_from/to say
    /// when the fact was true, recorded_at when Memrie learned it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_to: Option<i64>,
    pub recorded_at: i64,
    pub usage: i64,
    /// Who stated the claim, when the writer knows (a speaker id, or
    /// "owner" for owner-scope sessions). Attribution only: it never
    /// widens scope visibility, and a group claim keeps its group
    /// scope whoever authored it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    /// Times this claim was restated or merged from a duplicate.
    pub reinforcement_count: i64,
    /// Last time the claim was stated, reinforced, or re-sent.
    pub last_seen_at: i64,
    /// Deterministic curator flags: contradiction,
    /// promotion_candidate, decay_demoted.
    pub curator_flags: Vec<String>,
    #[serde(skip)]
    pub norm_hash: String,
}

/// A media reference attached to a descriptor claim (kind "media").
/// The descriptor text is the claim text: it is what FTS and the
/// embedding index search. The file itself never enters context;
/// match/recall return this ref so the harness can reattach it.
#[derive(Debug, Clone, Serialize, Default)]
pub struct MediaRef {
    pub claim_id: String,
    pub media_kind: String,
    pub content_hash: String,
    pub descriptor: String,
    pub caption: Option<String>,
    pub filename: Option<String>,
    pub mime_type: Option<String>,
    /// Local storage path, when the harness keeps the file.
    pub path: Option<String>,
    /// Provider file id (for example a Telegram file_id), when known.
    pub file_id: Option<String>,
    pub album_id: Option<String>,
    pub scope: String,
    pub author_id: Option<String>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub duration_ms: Option<i64>,
    pub size_bytes: Option<i64>,
    pub seen_count: i64,
    pub created_at: i64,
    pub last_seen_at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct MediaInput {
    pub descriptor: String,
    pub media_kind: String,
    pub content_hash: String,
    pub caption: Option<String>,
    pub filename: Option<String>,
    pub mime_type: Option<String>,
    pub path: Option<String>,
    pub file_id: Option<String>,
    pub album_id: Option<String>,
    pub scope: String,
    pub author_id: Option<String>,
    pub session: Option<String>,
    pub source: String,
    pub trust: i64,
    pub confidence: f64,
    pub recorded_at: Option<i64>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub duration_ms: Option<i64>,
    pub size_bytes: Option<i64>,
    pub id: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ClaimInput {
    pub kind: String,
    pub key: Option<String>,
    pub text: String,
    pub scope: String,
    pub source: String,
    pub session: Option<String>,
    pub confidence: f64,
    pub trust: i64,
    pub valid_from: Option<i64>,
    pub valid_to: Option<i64>,
    pub recorded_at: Option<i64>,
    pub id: Option<String>,
    /// Import status: "superseded" or "forgotten" inserts the claim
    /// already retired, never active-then-retired, so a migrated
    /// retired claim cannot retire live claims on its way in or
    /// resurrect on re-import. Anything else inserts active.
    /// "undetermined" is computed at read time and never stored.
    pub status: Option<String>,
    /// Explicit supersession link: this claim replaces the named
    /// claim in the same scope, whatever the key/trust rules say.
    pub supersedes: Option<String>,
    pub author_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct HarvestReport {
    pub parsed: usize,
    pub inserted: Vec<String>,
    pub deduped: usize,
    pub superseded: Vec<String>,
    pub blocked_resurrections: usize,
    pub undetermined_keys: Vec<String>,
}

pub struct Engine {
    conn: Mutex<Connection>,
    path: String,
    embedder: TernlightEmbedder,
    /// Shadow gates for the next-four legs: "shadow" logs what the
    /// leg would add or change with zero injection change, "active"
    /// lets it affect ranking. Env MEMRIE_EDGE_MODE,
    /// MEMRIE_ALIAS_MODE, MEMRIE_FEEDBACK_MODE,
    /// MEMRIE_ENTITY_PRIOR_MODE; default shadow.
    modes: Mutex<(String, String, String, String)>,
    shadow_edge_hits: Mutex<Vec<Value>>,
}

fn leg_mode(env_key: &str) -> String {
    match std::env::var(env_key).unwrap_or_default().trim().to_lowercase().as_str() {
        "active" | "on" => "active".to_string(),
        _ => "shadow".to_string(),
    }
}

/// Additive column migration for databases written before a column
/// existed. Defaults are chosen privacy-safe: legacy episodes belong to
/// the owner scope, never shared.
fn ensure_column(conn: &Connection, table: &str, column: &str, ddl: &str) {
    let has: bool = conn
        .prepare(&format!(
            "SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = '{column}'"
        ))
        .and_then(|mut st| st.query_row([], |r| r.get::<_, i64>(0)))
        .map(|n| n > 0)
        .unwrap_or(false);
    if !has {
        let _ = conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {ddl};"));
    }
}

const CLAIM_COLS: &str = "id, kind, key, text, scope, source, session, confidence, trust, status, supersedes, superseded_by, valid_from, valid_to, recorded_at, usage, author_id, reinforcement_count, last_seen_at, curator_flags, norm_hash";

pub fn parse_flags(raw: &str) -> Vec<String> {
    let mut flags: Vec<String> = raw.split(',').filter(|f| !f.is_empty()).map(str::to_string).collect();
    flags.sort();
    flags.dedup();
    flags
}

fn row_claim(r: &rusqlite::Row) -> rusqlite::Result<Claim> {
    Ok(Claim {
        id: r.get(0)?,
        kind: r.get(1)?,
        key: r.get(2)?,
        text: r.get(3)?,
        scope: r.get(4)?,
        source: r.get(5)?,
        session: r.get(6)?,
        confidence: r.get(7)?,
        trust: r.get(8)?,
        status: r.get(9)?,
        supersedes: r.get(10)?,
        superseded_by: r.get(11)?,
        valid_from: r.get(12)?,
        valid_to: r.get(13)?,
        recorded_at: r.get(14)?,
        usage: r.get(15)?,
        author_id: r.get(16)?,
        reinforcement_count: r.get(17)?,
        last_seen_at: r.get(18)?,
        curator_flags: parse_flags(&r.get::<_, String>(19)?),
        norm_hash: r.get(20)?,
    })
}

fn row_media_ref(r: &rusqlite::Row) -> rusqlite::Result<MediaRef> {
    Ok(MediaRef {
        claim_id: r.get(0)?,
        media_kind: r.get(1)?,
        content_hash: r.get(2)?,
        descriptor: r.get(3)?,
        caption: r.get(4)?,
        filename: r.get(5)?,
        mime_type: r.get(6)?,
        path: r.get(7)?,
        file_id: r.get(8)?,
        album_id: r.get(9)?,
        scope: r.get(10)?,
        author_id: r.get(11)?,
        width: r.get(12)?,
        height: r.get(13)?,
        duration_ms: r.get(14)?,
        size_bytes: r.get(15)?,
        seen_count: r.get(16)?,
        created_at: r.get(17)?,
        last_seen_at: r.get(18)?,
    })
}

impl Engine {
    pub fn open(path: &str) -> Result<Engine, String> {
        let conn = Connection::open(path).map_err(|e| format!("open engine db: {e}"))?;
        // Small-memory pragmas: bounded page cache, no mmap (mmap pages
        // count toward RSS), WAL for concurrent readers with one writer.
        let _ = conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA cache_size=-256;
             PRAGMA mmap_size=0;
             PRAGMA temp_store=MEMORY;
             PRAGMA busy_timeout=2000;",
        );
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                key TEXT,
                text TEXT NOT NULL,
                norm_hash TEXT NOT NULL,
                scope TEXT NOT NULL,
                source TEXT NOT NULL,
                session TEXT,
                confidence REAL NOT NULL DEFAULT 0.8,
                trust INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                supersedes TEXT,
                superseded_by TEXT,
                valid_from INTEGER,
                recorded_at INTEGER NOT NULL,
                usage INTEGER NOT NULL DEFAULT 0,
                author_id TEXT
            );
            CREATE INDEX IF NOT EXISTS claims_scope_status ON claims(scope, status, recorded_at);
            CREATE INDEX IF NOT EXISTS claims_scope_key ON claims(scope, key, status);
            CREATE INDEX IF NOT EXISTS claims_norm_hash ON claims(scope, norm_hash);
            CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
                id UNINDEXED, text, tokenize='porter unicode61'
            );
            CREATE TABLE IF NOT EXISTS bond_docs (
                scope TEXT PRIMARY KEY,
                manual_text TEXT NOT NULL DEFAULT '',
                generated_text TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                scope TEXT NOT NULL,
                body TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL DEFAULT 0,
                UNIQUE(kind, name, scope)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                id UNINDEXED, name, body, tokenize='porter unicode61'
            );
            CREATE TABLE IF NOT EXISTS engine_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS engine_vectors (
                kind TEXT NOT NULL,
                id TEXT NOT NULL,
                chunk INTEGER NOT NULL,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (kind, id, chunk, model)
            );
            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                at TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                raw TEXT NOT NULL DEFAULT '',
                importance REAL DEFAULT 0.5,
                scope TEXT NOT NULL DEFAULT 'owner',
                session TEXT,
                recorded_at INTEGER NOT NULL DEFAULT 0,
                usage INTEGER NOT NULL DEFAULT 0,
                opened INTEGER NOT NULL DEFAULT 0
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                id UNINDEXED, summary, raw, tokenize='porter unicode61'
            );
            CREATE TABLE IF NOT EXISTS media_refs (
                claim_id TEXT PRIMARY KEY,
                media_kind TEXT NOT NULL DEFAULT 'other',
                content_hash TEXT NOT NULL,
                descriptor TEXT NOT NULL DEFAULT '',
                caption TEXT,
                filename TEXT,
                mime_type TEXT,
                path TEXT,
                file_id TEXT,
                album_id TEXT,
                scope TEXT NOT NULL,
                author_id TEXT,
                width INTEGER,
                height INTEGER,
                duration_ms INTEGER,
                size_bytes INTEGER,
                seen_count INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL DEFAULT 0,
                last_seen_at INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS media_scope_hash ON media_refs(scope, content_hash);
            CREATE INDEX IF NOT EXISTS media_path ON media_refs(path);
            CREATE TABLE IF NOT EXISTS claim_sessions (
                claim_id TEXT NOT NULL,
                session TEXT NOT NULL,
                first_seen_at INTEGER NOT NULL DEFAULT 0,
                last_seen_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (claim_id, session)
            );
            CREATE TABLE IF NOT EXISTS memory_edges (
                scope TEXT NOT NULL,
                from_kind TEXT NOT NULL,
                from_id TEXT NOT NULL,
                to_kind TEXT NOT NULL,
                to_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                hits INTEGER NOT NULL DEFAULT 1,
                first_seen_at INTEGER NOT NULL DEFAULT 0,
                last_seen_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (scope, from_kind, from_id, to_kind, to_id, edge_type)
            );
            CREATE INDEX IF NOT EXISTS memory_edges_from ON memory_edges(scope, from_kind, from_id, weight DESC);
            CREATE TABLE IF NOT EXISTS entities (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                canonical TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'unknown',
                created_at INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL DEFAULT 0,
                UNIQUE(scope, canonical)
            );
            CREATE TABLE IF NOT EXISTS entity_aliases (
                scope TEXT NOT NULL,
                alias_key TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'candidate',
                evidence INTEGER NOT NULL DEFAULT 1,
                first_seen_at INTEGER NOT NULL DEFAULT 0,
                last_seen_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (scope, alias_key)
            );
            CREATE TABLE IF NOT EXISTS alias_evidence (
                scope TEXT NOT NULL,
                alias_key TEXT NOT NULL,
                session TEXT NOT NULL,
                PRIMARY KEY (scope, alias_key, session)
            );
            CREATE TABLE IF NOT EXISTS retrieval_events (
                id INTEGER PRIMARY KEY,
                scope TEXT NOT NULL,
                session TEXT,
                memory_kind TEXT NOT NULL,
                memory_id TEXT NOT NULL,
                leg TEXT NOT NULL,
                rank INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL DEFAULT 0,
                outcome TEXT NOT NULL DEFAULT 'injected',
                at INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS retrieval_events_mem ON retrieval_events(scope, memory_kind, memory_id, at);
            CREATE TABLE IF NOT EXISTS shadow_events (
                id INTEGER PRIMARY KEY,
                leg TEXT NOT NULL,
                scope TEXT NOT NULL,
                payload TEXT NOT NULL,
                at INTEGER NOT NULL DEFAULT 0
            );",
        )
        .map_err(|e| format!("init engine db: {e}"))?;
        // Additive migrations: Phase A databases gain opened counters;
        // store-written episode tables gain scope/session/usage columns
        // (legacy episodes default to owner scope, never shared).
        ensure_column(&conn, "claims", "opened", "opened INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "claims", "author_id", "author_id TEXT");
        ensure_column(&conn, "notes", "usage", "usage INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "notes", "opened", "opened INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "episodes", "scope", "scope TEXT NOT NULL DEFAULT 'owner'");
        ensure_column(&conn, "episodes", "session", "session TEXT");
        ensure_column(&conn, "episodes", "recorded_at", "recorded_at INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "episodes", "usage", "usage INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "episodes", "opened", "opened INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "claims", "reinforcement_count", "reinforcement_count INTEGER NOT NULL DEFAULT 1");
        ensure_column(&conn, "claims", "last_seen_at", "last_seen_at INTEGER NOT NULL DEFAULT 0");
        ensure_column(&conn, "claims", "curator_flags", "curator_flags TEXT NOT NULL DEFAULT ''");
        ensure_column(&conn, "episodes", "curator_flags", "curator_flags TEXT NOT NULL DEFAULT ''");
        ensure_column(&conn, "claims", "valid_to", "valid_to INTEGER");
        // Backfill validity windows for rows retired before valid_to
        // existed: superseded claims end when their successor began
        // (or was recorded), forgotten claims at last sighting.
        let _ = conn.execute_batch(
            "UPDATE claims SET valid_to = COALESCE(
                 (SELECT COALESCE(w.valid_from, w.recorded_at) FROM claims w WHERE w.id = claims.superseded_by),
                 last_seen_at, recorded_at)
             WHERE status='superseded' AND valid_to IS NULL;
             UPDATE claims SET valid_to = COALESCE(NULLIF(last_seen_at,0), recorded_at)
             WHERE status='forgotten' AND valid_to IS NULL;",
        );
        let _ = conn.execute_batch(
            "UPDATE claims SET last_seen_at = recorded_at WHERE last_seen_at = 0;
             INSERT OR IGNORE INTO claim_sessions(claim_id, session, first_seen_at, last_seen_at)
                 SELECT id, session, recorded_at, recorded_at FROM claims
                 WHERE session IS NOT NULL AND session <> '';",
        );
        let _ = conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS episodes_scope ON episodes(scope, recorded_at);
             INSERT INTO episodes_fts(id, summary, raw)
                 SELECT id, summary, raw FROM episodes
                 WHERE id NOT IN (SELECT id FROM episodes_fts);
             DELETE FROM episodes_fts WHERE id NOT IN (SELECT id FROM episodes);",
        );
        Ok(Engine {
            conn: Mutex::new(conn),
            path: path.to_string(),
            embedder: TernlightEmbedder::new(),
            modes: Mutex::new((
                leg_mode("MEMRIE_EDGE_MODE"),
                leg_mode("MEMRIE_ALIAS_MODE"),
                leg_mode("MEMRIE_FEEDBACK_MODE"),
                leg_mode("MEMRIE_ENTITY_PRIOR_MODE"),
            )),
            shadow_edge_hits: Mutex::new(Vec::new()),
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Set shadow-gate modes (edge, alias, feedback). Anything but
    /// "active" is shadow.
    pub fn set_leg_modes(&self, edge: &str, alias: &str, feedback: &str) {
        let norm = |m: &str| if m == "active" { "active".to_string() } else { "shadow".to_string() };
        let mut modes = self.modes.lock().unwrap();
        modes.0 = norm(edge);
        modes.1 = norm(alias);
        modes.2 = norm(feedback);
    }

    pub fn leg_modes(&self) -> (String, String, String) {
        let modes = self.modes.lock().unwrap();
        (modes.0.clone(), modes.1.clone(), modes.2.clone())
    }

    /// Entity prior gate, same shadow pattern as alias expansion:
    /// shadow logs the vote shares and would-be ranking change with
    /// zero score change, active adds the prior. Anything but
    /// "active" is shadow. Env MEMRIE_ENTITY_PRIOR_MODE.
    pub fn set_entity_prior_mode(&self, mode: &str) {
        self.modes.lock().unwrap().3 =
            if mode == "active" { "active".to_string() } else { "shadow".to_string() };
    }

    pub fn entity_prior_mode(&self) -> String {
        self.modes.lock().unwrap().3.clone()
    }

    fn shadow_log(&self, leg: &str, scope: &str, payload: &Value) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO shadow_events(leg, scope, payload, at) VALUES(?1,?2,?3,?4)",
            params![leg, scope, payload.to_string(), now_ms()],
        );
        // Retention cap: shadow logs are review material, not archive.
        let _ = c.execute(
            "DELETE FROM shadow_events WHERE id NOT IN (SELECT id FROM shadow_events ORDER BY id DESC LIMIT 5000)",
            [],
        );
    }

    // ── claims ──────────────────────────────────────────────────────

    fn claims_where(&self, sql_tail: &str, args: &[&dyn rusqlite::ToSql]) -> Vec<Claim> {
        let c = self.conn.lock().unwrap();
        let sql = format!("SELECT {CLAIM_COLS} FROM claims {sql_tail}");
        let Ok(mut stmt) = c.prepare(&sql) else { return Vec::new() };
        stmt.query_map(args, row_claim)
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
            .unwrap_or_default()
    }

    /// Mark maximal conflicting keyed claims undetermined in-place.
    /// Dominance mirrors keyed certain answers: higher trust wins, at
    /// equal trust a later valid_from wins, undated is incomparable.
    fn annotate_undetermined(&self, claims: &mut [Claim]) {
        let mut keys: Vec<(String, String)> = Vec::new();
        for cl in claims.iter() {
            if cl.status == "active" {
                if let Some(k) = &cl.key {
                    let pair = (cl.scope.clone(), k.clone());
                    if !keys.contains(&pair) {
                        keys.push(pair);
                    }
                }
            }
        }
        for (scope, key) in keys {
            let group = self.claims_where(
                "WHERE scope=?1 AND key=?2 AND status='active'",
                params![scope, key],
            );
            let maximal: Vec<&Claim> = group
                .iter()
                .filter(|v| !group.iter().any(|o| dominates(o, v)))
                .collect();
            let conflict = maximal.len() > 1
                && maximal.iter().any(|v| normalize_text(&v.text) != normalize_text(&maximal[0].text));
            if conflict {
                let ids: HashSet<&str> = maximal.iter().map(|v| v.id.as_str()).collect();
                for cl in claims.iter_mut() {
                    if ids.contains(cl.id.as_str()) {
                        cl.status = "undetermined".to_string();
                    }
                }
            }
        }
    }

    pub fn insert_claim(&self, input: &ClaimInput) -> Result<(Claim, InsertOutcome), String> {
        let kind = if CLAIM_KINDS.contains(&input.kind.as_str()) {
            input.kind.clone()
        } else {
            "fact".to_string()
        };
        let scope = normalize_scope(&input.scope);
        let text = input.text.trim().to_string();
        if text.is_empty() {
            return Err("claim text is empty".to_string());
        }
        // Retired imports land retired. The status is part of the
        // insert, not a follow-up update: an active-then-retired
        // import could supersede live claims before its own
        // retirement landed, and the outcome depended on import
        // order. Undetermined is computed, never stored.
        let want_status = match input.status.as_deref() {
            Some("superseded") => "superseded",
            Some("forgotten") => "forgotten",
            _ => "active",
        };
        let author_id = input
            .author_id
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(str::to_string);
        let norm_hash = fnv64(&format!("{}|{}|{}", kind, input.key.clone().unwrap_or_default(), normalize_text(&text)));
        let recorded_at = input.recorded_at.unwrap_or_else(now_ms);
        let explicit_id = input.id.clone().filter(|i| !i.trim().is_empty());
        let id = explicit_id.clone().unwrap_or_else(|| {
            fnv64(&format!("claim|{scope}|{norm_hash}|{recorded_at}|{}", input.source))
        });

        // Idempotent re-import by explicit id (migration re-runs,
        // export/import roundtrips). The existing row is converged,
        // never replaced: INSERT OR REPLACE would reset a retired
        // claim to active and wipe its supersession links. A claim
        // id already living in another scope is a collision, not a
        // move: refuse rather than promote it across scopes.
        if explicit_id.is_some() {
            if let Some(existing) = self.claims_where("WHERE id=?1", params![id]).into_iter().next() {
                if existing.scope != scope {
                    return Err(format!("claim {id} already exists in another scope"));
                }
                return Ok(self.converge_existing(existing, want_status, author_id, input));
            }
        }

        // Resurrection guard + dedupe, same scope only. A forgotten or
        // superseded claim reappearing in a later compaction summary
        // must not come back; an explicit correction may revert.
        // Retired imports skip the guard: recording an already-retired
        // copy beside a live same-text claim retires nothing.
        if want_status == "active" {
            let prior = self.claims_where(
                "WHERE scope=?1 AND id IN (SELECT id FROM claims WHERE scope=?1 AND norm_hash=?2)",
                params![scope, norm_hash],
            );
            for p in &prior {
                if p.id == id {
                    continue;
                }
                if p.status == "active" {
                    // A restatement is reinforcement: count it and
                    // remember the session it recurred in. The
                    // curator reads both (promotion at 3+ sessions,
                    // decay exemption for reinforced claims).
                    let reinforced = self.reinforce_claim(&p.id, input.session.as_deref(), recorded_at);
                    return Ok((reinforced.unwrap_or_else(|| p.clone()), InsertOutcome::Deduped));
                }
                if (p.status == "forgotten" || p.status == "superseded") && kind != "correction" {
                    return Ok((p.clone(), InsertOutcome::BlockedResurrection));
                }
            }
        }

        // An explicit supersession link that arrived before this
        // claim still retires it: import order must not resurrect a
        // claim a live claim already replaced. The link is matched
        // as a whole id inside the comma-joined supersedes list.
        let mut status = want_status.to_string();
        let mut superseded_by: Option<String> = None;
        if status == "active" {
            let linkers = self.claims_where(
                "WHERE scope=?1 AND status='active' AND supersedes IS NOT NULL AND (',' || supersedes || ',') LIKE ('%,' || ?2 || ',%')",
                params![scope, id],
            );
            if let Some(linker) = linkers.into_iter().next() {
                status = "superseded".to_string();
                superseded_by = Some(linker.id);
            }
        }

        let claim = Claim {
            id: id.clone(),
            kind: kind.clone(),
            key: input.key.clone(),
            text: text.clone(),
            scope: scope.clone(),
            source: if input.source.is_empty() { "harvest".to_string() } else { input.source.clone() },
            session: input.session.clone(),
            confidence: input.confidence.clamp(0.0, 1.0),
            trust: input.trust,
            status: status.clone(),
            supersedes: input.supersedes.clone().filter(|x| !x.trim().is_empty() && x != &id),
            superseded_by,
            valid_from: input.valid_from,
            valid_to: input.valid_to.or(if status=="active" {None} else {Some(recorded_at)}),
            recorded_at,
            usage: 0,
            author_id,
            reinforcement_count: 1,
            last_seen_at: recorded_at,
            curator_flags: Vec::new(),
            norm_hash: norm_hash.clone(),
        };
        {
            let c = self.conn.lock().unwrap();
            c.execute(
                "INSERT INTO claims(id,kind,key,text,norm_hash,scope,source,session,confidence,trust,status,supersedes,superseded_by,valid_from,valid_to,recorded_at,usage,author_id,reinforcement_count,last_seen_at,curator_flags)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,1,?,'')",
                params![claim.id, claim.kind, claim.key, claim.text, norm_hash, claim.scope, claim.source, claim.session, claim.confidence, claim.trust, claim.status, claim.supersedes, claim.superseded_by, claim.valid_from, claim.valid_to, claim.recorded_at, claim.author_id, claim.recorded_at],
            )
            .map_err(|e| format!("insert claim: {e}"))?;
            // Forgotten claims stay out of every index; superseded
            // claims stay in FTS for archive recall (match filters
            // status='active' in SQL).
            let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![claim.id]);
            if claim.status != "forgotten" {
                let _ = c.execute("INSERT INTO claims_fts(id,text) VALUES(?1,?2)", params![claim.id, claim.text]);
            }
        }
        if claim.status != "forgotten" {
            self.index_doc(
                "claim",
                &claim.id,
                &memory_format::claim_embedding_texts(
                    &claim.kind,
                    claim.key.as_deref(),
                    &claim.text,
                    &claim.status,
                ),
            );
        }
        self.record_claim_session(&claim.id, claim.session.as_deref(), claim.recorded_at);

        let mut superseded = Vec::new();
        if claim.status == "active" {
            // Explicit link first: the named claim retires whatever
            // the key rules say, same scope only.
            if let Some(old_id) = &claim.supersedes {
                if let Some(old) = self
                    .claims_where("WHERE id=?1 AND scope=?2 AND status='active'", params![old_id, scope])
                    .into_iter()
                    .next()
                {
                    self.mark_superseded(&old.id, &claim.id);
                    superseded.push(old.id);
                }
            }
            // Key supersession reconciles the whole (scope, key)
            // group, not just "new claim retires others": an older
            // version imported after a newer correction retires
            // itself, so the settled set is the same in any import
            // order. Incomparable conflicts stay active and read as
            // undetermined.
            if let Some(key) = &claim.key {
                superseded.extend(self.reconcile_key_group(&scope, key));
            }
        }
        // Re-read: reconciliation may have retired this claim itself.
        let out = self
            .claims_where("WHERE id=?1", params![claim.id])
            .into_iter()
            .next()
            .unwrap_or(claim);
        Ok((out, InsertOutcome::Inserted(superseded)))
    }

    /// Converge an explicit-id re-import onto the existing row.
    /// Retired status is sticky and forgotten beats superseded: a
    /// re-migration carrying "forgotten" re-retires a row the engine
    /// had only superseded, and an active re-import never resurrects
    /// a retired row, correction kind or not (the correction-revert
    /// path is the id-less harvest guard, not migration). Missing
    /// attribution and valid_from backfill; nothing else rewrites.
    fn converge_existing(
        &self,
        existing: Claim,
        want_status: &str,
        author_id: Option<String>,
        input: &ClaimInput,
    ) -> (Claim, InsertOutcome) {
        let mut out = existing;
        if author_id.is_some() && out.author_id.is_none() {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE claims SET author_id=?1 WHERE id=?2",
                params![author_id, out.id],
            );
            out.author_id = author_id;
        }
        // Backfill ordering metadata an earlier migration did not
        // send (trust 0, no supersedes link), so re-migrating an
        // old database converges it instead of freezing the gap.
        if input.trust != 0 && out.trust == 0 {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE claims SET trust=?1 WHERE id=?2",
                params![input.trust, out.id],
            );
            out.trust = input.trust;
        }
        if out.supersedes.is_none() {
            if let Some(link) = input.supersedes.clone().filter(|x| !x.trim().is_empty() && x != &out.id) {
                let c = self.conn.lock().unwrap();
                let _ = c.execute(
                    "UPDATE claims SET supersedes=?1 WHERE id=?2",
                    params![link, out.id],
                );
                out.supersedes = Some(link);
            }
        }
        if input.valid_from.is_some() && out.valid_from.is_none() {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE claims SET valid_from=?1 WHERE id=?2",
                params![input.valid_from, out.id],
            );
            out.valid_from = input.valid_from;
        }
        if input.valid_to.is_some() && out.valid_to.is_none() {
            let c = self.conn.lock().unwrap();
            let _ = c.execute("UPDATE claims SET valid_to=?1 WHERE id=?2", params![input.valid_to, out.id]);
            out.valid_to = input.valid_to;
        }
        if want_status != "active" && out.status != want_status {
            // Forgotten is terminal; superseded never downgrades it.
            if !(out.status == "forgotten" && want_status == "superseded") {
                self.retire_claim(&out.id, want_status, out.superseded_by.as_deref());
                out.status = want_status.to_string();
                return (out, InsertOutcome::Retired);
            }
            return (out, InsertOutcome::Deduped);
        }
        if want_status == "active" && out.status != "active" {
            return (out, InsertOutcome::BlockedResurrection);
        }
        // Active re-import of an active keyed claim still reconciles
        // its group: a re-migration that backfilled trust or
        // valid_from converges the settled set instead of leaving
        // the first import's order baked in.
        if out.status == "active" {
            if let Some(old_id) = out.supersedes.clone() {
                if let Some(old) = self
                    .claims_where(
                        "WHERE id=?1 AND scope=?2 AND status='active'",
                        params![old_id, out.scope],
                    )
                    .into_iter()
                    .next()
                {
                    self.mark_superseded(&old.id, &out.id);
                }
            }
            if let Some(key) = out.key.clone() {
                let scope = out.scope.clone();
                self.reconcile_key_group(&scope, &key);
                if let Some(fresh) = self.claims_where("WHERE id=?1", params![out.id]).into_iter().next() {
                    out = fresh;
                }
            }
        }
        (out, InsertOutcome::Deduped)
    }

    /// Retire every active claim in one (scope, key) group that
    /// another active claim in the group wins over. Returns the ids
    /// retired by this pass. Pairwise over the whole group is what
    /// makes the outcome import-order independent: the winner set
    /// is a function of the claims, not of arrival.
    fn reconcile_key_group(&self, scope: &str, key: &str) -> Vec<String> {
        let group = self.claims_where(
            "WHERE scope=?1 AND key=?2 AND status='active' ORDER BY recorded_at ASC, id ASC",
            params![scope, key],
        );
        let mut retired: Vec<String> = Vec::new();
        for loser in &group {
            if retired.contains(&loser.id) {
                continue;
            }
            // Deterministic winner pick when several claims win over
            // the loser: highest trust, then latest effective date,
            // then id, so superseded_by is stable across orders too.
            let winner = group
                .iter()
                .filter(|w| w.id != loser.id && !retired.contains(&w.id) && claim_wins(w, loser))
                .max_by(|a, b| {
                    a.trust
                        .cmp(&b.trust)
                        .then(effective_date(a).cmp(&effective_date(b)))
                        .then(a.id.cmp(&b.id))
                });
            if let Some(winner) = winner {
                let winner_id = winner.id.clone();
                self.mark_superseded(&loser.id, &winner_id);
                // Record the link on the winner, merging with any
                // explicit supersedes it already carries.
                let mut links: Vec<String> = winner
                    .supersedes
                    .as_deref()
                    .unwrap_or("")
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(str::to_string)
                    .collect();
                if !links.contains(&loser.id) {
                    links.push(loser.id.clone());
                    links.sort();
                    let c = self.conn.lock().unwrap();
                    let _ = c.execute(
                        "UPDATE claims SET supersedes=?1 WHERE id=?2",
                        params![links.join(","), winner_id],
                    );
                }
                retired.push(loser.id.clone());
            }
        }
        retired
    }

    fn mark_superseded(&self, id: &str, by: &str) {
        self.retire_claim(id, "superseded", Some(by));
    }

    fn retire_claim(&self, id: &str, status: &str, by: Option<&str>) {
        // Validity window closes: at the successor's valid_from (or
        // recorded_at) for supersession, at forget time for
        // forgotten. An existing valid_to (imported history) stands.
        let valid_to: i64 = by
            .and_then(|b| self.claims_where("WHERE id=?1", params![b]).into_iter().next())
            .map(|w| w.valid_from.unwrap_or(w.recorded_at))
            .unwrap_or_else(now_ms);
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE claims SET status=?1, superseded_by=COALESCE(?2, superseded_by),
                 valid_to=COALESCE(valid_to, ?3) WHERE id=?4",
                params![status, by, valid_to, id],
            );
            if status == "forgotten" {
                let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![id]);
                let _ = c.execute(
                    "DELETE FROM engine_vectors WHERE kind='claim' AND id=?1",
                    params![id],
                );
            }
        }
        if status == "forgotten" {
            // Forgotten media loses its reference, and its file when
            // no other claim (in any scope) still points at it.
            self.cleanup_media_refs(&[id.to_string()]);
        }
        // Superseded rows stay in FTS for archive recall; match
        // filters status='active' in SQL.
    }

    pub fn record_claim_session(&self, claim_id: &str, session: Option<&str>, at: i64) {
        let Some(session) = session.map(str::trim).filter(|s| !s.is_empty()) else { return };
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO claim_sessions(claim_id, session, first_seen_at, last_seen_at) VALUES(?1,?2,?3,?3)
             ON CONFLICT(claim_id, session) DO UPDATE SET last_seen_at=MAX(last_seen_at, ?3)",
            params![claim_id, session, at],
        );
    }

    /// Restatement bookkeeping: reinforcement count, last_seen, and
    /// the session the claim recurred in.
    pub fn reinforce_claim(&self, claim_id: &str, session: Option<&str>, at: i64) -> Option<Claim> {
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE claims SET reinforcement_count = reinforcement_count + 1,
                 last_seen_at = MAX(last_seen_at, ?1) WHERE id=?2",
                params![at, claim_id],
            );
        }
        self.record_claim_session(claim_id, session, at);
        self.claims_where("WHERE id=?1", params![claim_id]).into_iter().next()
    }

    pub fn active_claims(&self, scope: &str) -> Vec<Claim> {
        let vis = visible_scopes(scope);
        let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let mut claims = {
            let c = self.conn.lock().unwrap();
            let sql = format!(
                "SELECT {CLAIM_COLS} FROM claims WHERE status='active' AND scope IN ({placeholders}) ORDER BY recorded_at ASC, id ASC"
            );
            let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let Ok(mut stmt) = c.prepare(&sql) else { return Vec::new() };
            stmt.query_map(args.as_slice(), row_claim)
                .map(|rows| rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        self.annotate_undetermined(&mut claims);
        claims
    }

    /// Delete media references for forgotten claims. A local file is
    /// removed only when no remaining reference in any scope points
    /// at the same path, so forgetting in one scope never destroys a
    /// file another scope still remembers. Returns (refs deleted,
    /// files deleted, files retained because still referenced).
    pub fn cleanup_media_refs(&self, claim_ids: &[String]) -> (usize, Vec<String>, usize) {
        let mut paths: Vec<String> = Vec::new();
        let mut deleted_refs = 0usize;
        {
            let c = self.conn.lock().unwrap();
            for id in claim_ids {
                if let Ok(path) = c.query_row(
                    "SELECT path FROM media_refs WHERE claim_id=?1",
                    params![id],
                    |r| r.get::<_, Option<String>>(0),
                ) {
                    if let Some(path) = path.filter(|p| !p.trim().is_empty()) {
                        if !paths.contains(&path) {
                            paths.push(path);
                        }
                    }
                }
                deleted_refs += c
                    .execute("DELETE FROM media_refs WHERE claim_id=?1", params![id])
                    .unwrap_or(0);
            }
        }
        let mut files_deleted: Vec<String> = Vec::new();
        let mut files_retained = 0usize;
        for path in paths {
            let remaining: i64 = {
                let c = self.conn.lock().unwrap();
                c.query_row(
                    "SELECT COUNT(*) FROM media_refs WHERE path=?1",
                    params![path],
                    |r| r.get(0),
                )
                .unwrap_or(0)
            };
            if remaining > 0 {
                files_retained += 1;
            } else if Path::new(&path).is_file() && std::fs::remove_file(&path).is_ok() {
                files_deleted.push(path);
            }
        }
        (deleted_refs, files_deleted, files_retained)
    }

    pub fn media_ref_for(&self, claim_id: &str) -> Option<MediaRef> {
        let c = self.conn.lock().unwrap();
        c.query_row(
            "SELECT claim_id, media_kind, content_hash, descriptor, caption, filename, mime_type,
                    path, file_id, album_id, scope, author_id, width, height, duration_ms,
                    size_bytes, seen_count, created_at, last_seen_at
             FROM media_refs WHERE claim_id=?1",
            params![claim_id],
            row_media_ref,
        )
        .ok()
    }

    /// Forget by claim id, media content hash, exact text, or a
    /// substring of at least 8 chars. Scope-bounded: only claims
    /// visible from `scope` can be forgotten from it. Exact id, hash,
    /// or text wins over substring matches, and an exact id or hash
    /// also reaches a superseded (archive) claim so its media file
    /// can be deleted. Forgotten media loses its reference, and its
    /// file when unreferenced.
    pub fn forget(&self, scope: &str, id_or_text: &str) -> Value {
        let vis = visible_scopes(scope);
        let needle = normalize_text(id_or_text);
        let active = self.active_claims(scope);
        let mut exact: Vec<String> = active
            .iter()
            .filter(|cl| cl.id == id_or_text || normalize_text(&cl.text) == needle)
            .map(|cl| cl.id.clone())
            .collect();
        // Exact id / content-hash reach beyond active claims.
        {
            let c = self.conn.lock().unwrap();
            let ph = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!(
                "SELECT c.id FROM claims c LEFT JOIN media_refs m ON m.claim_id = c.id
                 WHERE c.scope IN ({ph}) AND c.status <> 'forgotten'
                   AND (c.id = ? OR m.content_hash = ?)"
            );
            let mut args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
            args.push(&id_or_text);
            args.push(&id_or_text);
            if let Ok(mut stmt) = c.prepare(&sql) {
                if let Ok(rows) = stmt.query_map(args.as_slice(), |r| r.get::<_, String>(0)) {
                    for id in rows.filter_map(|r| r.ok()) {
                        if !exact.contains(&id) {
                            exact.push(id);
                        }
                    }
                };
            };
        }
        let forgotten: Vec<String> = if !exact.is_empty() {
            exact
        } else {
            active
                .iter()
                .filter(|cl| needle.len() >= 8 && normalize_text(&cl.text).contains(&needle))
                .map(|cl| cl.id.clone())
                .collect()
        };
        {
            let c = self.conn.lock().unwrap();
            for id in &forgotten {
                let _ = c.execute(
                    "UPDATE claims SET status='forgotten', valid_to=COALESCE(valid_to, ?2) WHERE id=?1",
                    params![id, now_ms()],
                );
                let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![id]);
                let _ = c.execute(
                    "DELETE FROM engine_vectors WHERE kind='claim' AND id=?1",
                    params![id],
                );
            }
        }
        // Forgetting a recently injected memory is the strongest
        // negative ranking signal.
        for id in &forgotten {
            let _ = self.feedback(scope, id, "corrected", None);
        }
        let (refs_deleted, files_deleted, files_retained) = self.cleanup_media_refs(&forgotten);
        json!({
            "forgotten": forgotten,
            "count": forgotten.len(),
            "scope": normalize_scope(scope),
            "media_refs_deleted": refs_deleted,
            "files_deleted": files_deleted,
            "files_retained": files_retained,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InsertOutcome {
    Inserted(Vec<String>),
    Deduped,
    BlockedResurrection,
    /// An explicit-id re-import retired the existing row.
    Retired,
}

/// The date a claim speaks from for correction recency: its
/// valid_from when dated, else when it was recorded. Dominance
/// (below) stays stricter: undated claims are incomparable there,
/// which is what keeps equal-trust conflicts undetermined.
fn effective_date(c: &Claim) -> i64 {
    c.valid_from.unwrap_or(c.recorded_at)
}

/// Whether active claim `a` retires active same-key same-scope
/// claim `b`. A dominating claim wins (higher trust, or equal trust
/// with a later valid_from). An explicit correction also wins over
/// a non-correction it is not older than, whatever the trust gap:
/// the session author marked it as replacing the earlier fact, the
/// same rule the Ceraa harvest applies through its supersedes
/// link. An older correction wins over nothing, so importing a
/// stale correction after the fact that replaced it cannot retire
/// the live claim. Equal-trust undated non-corrections win over
/// nothing and stay undetermined.
pub fn claim_wins(a: &Claim, b: &Claim) -> bool {
    if normalize_text(&a.text) == normalize_text(&b.text) {
        return false;
    }
    // Correction recency is decided before dominance, so a newer
    // correction and the higher-trust claim it replaces cannot win
    // over each other and leave the outcome to processing order.
    match (a.kind == "correction", b.kind == "correction") {
        (true, true) => {
            if effective_date(a) != effective_date(b) {
                return effective_date(a) > effective_date(b);
            }
            a.trust > b.trust
        }
        (true, false) => effective_date(a) >= effective_date(b),
        (false, true) => effective_date(a) > effective_date(b) && dominates(a, b),
        (false, false) => dominates(a, b),
    }
}

pub fn dominates(a: &Claim, b: &Claim) -> bool {
    if a.trust != b.trust {
        return a.trust > b.trust;
    }
    match (a.valid_from, b.valid_from) {
        (Some(av), Some(bv)) => av > bv,
        _ => false,
    }
}

// ── harvest parser ──────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub struct HarvestLine {
    pub kind: String,
    pub key: Option<String>,
    pub text: String,
}

/// Parse a compaction summary's Memory Harvest section. When the
/// heading exists, only its section is read (prose elsewhere is not
/// memory). Without a heading, labeled lines anywhere are read.
/// Labels: rule/correction/decision/preference/fact/constraint, as
/// "- rule: text", "**rule:** text", "[rule] text", "rule - text".
/// Key forms: "preference: editor = vim", "rule: (key: deploy) text",
/// "decision: key=storage use faze", and the Ceraa harvest shape
/// "correction [key: ui.accent]: text" (key before or after the
/// colon), which is what DualHarvest actually sends.
pub fn parse_harvest(summary: &str) -> Vec<HarvestLine> {
    let mut in_section = false;
    let mut saw_heading = false;
    let mut section_lines: Vec<&str> = Vec::new();
    let mut all_lines: Vec<&str> = Vec::new();
    for line in summary.lines() {
        let trimmed = line.trim();
        let lower = trimmed.trim_start_matches('#').trim().to_lowercase();
        if lower.starts_with("memory harvest") || lower == "harvest" {
            in_section = true;
            saw_heading = true;
            continue;
        }
        if in_section && trimmed.starts_with('#') {
            in_section = false;
        }
        all_lines.push(line);
        if in_section {
            section_lines.push(line);
        }
    }
    let lines = if saw_heading { section_lines } else { all_lines };
    lines.iter().filter_map(|l| parse_harvest_line(l)).collect()
}

fn parse_harvest_line(line: &str) -> Option<HarvestLine> {
    let mut s = line.trim();
    for prefix in ["- ", "* ", "+ "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    // numbered list "1. rule: ..."
    if let Some(dot) = s.find(". ") {
        if s[..dot].chars().all(|c| c.is_ascii_digit()) && dot <= 3 {
            s = s[dot + 2..].trim();
        }
    }
    let s_clean = s.replace("**", "");
    // Ceraa key bracket, either side of the label colon:
    // "correction [key: ui.accent]: text" or
    // "correction: [key: ui.accent] text". Lift it out before label
    // matching or the keyed correction never parses as one.
    let (bracket_key, s_clean) = extract_bracket_key(&s_clean);
    let lower = s_clean.to_lowercase();
    for kind in CLAIM_KINDS {
        for sep in [":", "]", " -", " —"] {
            let label = if sep == "]" {
                format!("[{kind}]")
            } else {
                format!("{kind}{sep}")
            };
            if lower.starts_with(&label) {
                let text = s_clean[label.len()..].trim().trim_start_matches(':').trim();
                if text.is_empty() {
                    return None;
                }
                let (key, text) = extract_key(text);
                return Some(HarvestLine {
                    kind: kind.to_string(),
                    key: bracket_key.or(key),
                    text,
                });
            }
        }
    }
    None
}

fn extract_bracket_key(s: &str) -> (Option<String>, String) {
    let lower = s.to_lowercase();
    if let Some(start) = lower.find("[key:") {
        if let Some(close) = s[start..].find(']') {
            // Match Ceraa NormalizeClaimKey (whitespace to dots)
            // so a harvested key and its migrated twin are one key.
            let key = s[start + 5..start + close]
                .trim()
                .to_lowercase()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(".");
            let cleaned = format!("{} {}", &s[..start], &s[start + close + 1..]);
            let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
            // The colon that followed the bracket ("[key: x]: text"
            // after the label) is now a second colon; collapse
            // "label : text" and "label: : text" shapes.
            let cleaned = cleaned.replace(" : ", ": ").replace(": : ", ": ");
            if !key.is_empty() {
                return (Some(key), cleaned);
            }
            return (None, cleaned);
        }
    }
    (None, s.to_string())
}

fn extract_key(text: &str) -> (Option<String>, String) {
    let t = text.trim();
    // (key: deploy) rest
    if let Some(rest) = t.strip_prefix("(key:") {
        if let Some(close) = rest.find(')') {
            let key = rest[..close].trim().to_lowercase().replace(' ', "-");
            return (Some(key), rest[close + 1..].trim().to_string());
        }
    }
    // key=storage rest
    if let Some(rest) = t.strip_prefix("key=") {
        if let Some(sp) = rest.find(char::is_whitespace) {
            return (Some(rest[..sp].trim().to_lowercase()), rest[sp..].trim().to_string());
        }
    }
    // editor = vim  (short key before =)
    if let Some(eq) = t.find(" = ") {
        let candidate = &t[..eq];
        if candidate.len() <= 40 && candidate.split_whitespace().count() <= 3 && !candidate.contains('.') {
            let key = candidate.trim().to_lowercase().replace(' ', "-");
            return (Some(key), t.to_string());
        }
    }
    (None, t.to_string())
}

impl Engine {
    pub fn harvest(
        &self,
        session: Option<&str>,
        scope: &str,
        summary: &str,
        author_id: Option<&str>,
    ) -> HarvestReport {
        let lines = parse_harvest(summary);
        let mut report = HarvestReport { parsed: lines.len(), ..Default::default() };
        for line in lines {
            let input = ClaimInput {
                kind: line.kind,
                key: line.key,
                text: line.text,
                scope: scope.to_string(),
                source: "compaction-harvest".to_string(),
                session: session.map(|s| s.to_string()),
                confidence: 0.8,
                // Trust rank 4 is Ceraa's compaction-high claim
                // (see claimParams in the Ceraa migration): harvest
                // and migrated claims must compare on one scale or
                // a correction could never retire a migrated fact.
                trust: 4,
                author_id: author_id.map(str::to_string),
                ..Default::default()
            };
            match self.insert_claim(&input) {
                Ok((claim, InsertOutcome::Inserted(superseded))) => {
                    report.inserted.push(claim.id);
                    report.superseded.extend(superseded);
                }
                Ok((_, InsertOutcome::Deduped)) => report.deduped += 1,
                Ok((_, InsertOutcome::BlockedResurrection)) => report.blocked_resurrections += 1,
                Ok((_, InsertOutcome::Retired)) => report.deduped += 1,
                Err(_) => {}
            }
        }
        let mut undetermined: Vec<String> = self
            .active_claims(scope)
            .into_iter()
            .filter(|c| c.status == "undetermined")
            .filter_map(|c| c.key)
            .collect();
        undetermined.sort();
        undetermined.dedup();
        report.undetermined_keys = undetermined;
        report
    }

    // ── bond ────────────────────────────────────────────────────────

    pub fn set_bond_manual(&self, scope: &str, manual: &str) {
        let scope = normalize_scope(scope);
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO bond_docs(scope, manual_text, updated_at) VALUES(?1,?2,?3)
             ON CONFLICT(scope) DO UPDATE SET manual_text=?2, updated_at=?3",
            params![scope, manual, now_ms()],
        );
    }

    pub fn bond_manual(&self, scope: &str) -> String {
        let c = self.conn.lock().unwrap();
        c.query_row(
            "SELECT manual_text FROM bond_docs WHERE scope=?1",
            params![normalize_scope(scope)],
            |r| r.get::<_, String>(0),
        )
        .unwrap_or_default()
    }

    /// Deterministic generated core: stable order, no timestamps, so
    /// the rendered slice is cache-prefix stable across turns.
    pub fn generate_bond(&self, scope: &str) -> String {
        let claims = self.active_claims(scope);
        let mut sections: Vec<String> = Vec::new();
        for (kind, title) in [
            ("rule", "Rules"),
            ("constraint", "Constraints"),
            ("correction", "Corrections"),
            ("decision", "Decisions"),
            ("preference", "Preferences"),
            ("fact", "Facts"),
        ] {
            let mut items: Vec<&Claim> = claims
                .iter()
                .filter(|c| c.kind == kind && c.status == "active")
                .collect();
            items.sort_by(|a, b| {
                // Decay-demoted cold claims sink to the end of their
                // section, so a small tier budget slices them first.
                let demoted = |c: &Claim| c.curator_flags.iter().any(|f| f == "decay_demoted");
                demoted(a)
                    .cmp(&demoted(b))
                    .then(b.trust.cmp(&a.trust))
                    .then(a.recorded_at.cmp(&b.recorded_at))
                    .then(a.id.cmp(&b.id))
            });
            if !items.is_empty() {
                let lines: Vec<String> = items.iter().map(|c| format!("- {}", c.text)).collect();
                sections.push(format!("## {title}\n{}", lines.join("\n")));
            }
        }
        let undetermined: Vec<&Claim> = claims.iter().filter(|c| c.status == "undetermined").collect();
        if !undetermined.is_empty() {
            let lines: Vec<String> = undetermined
                .iter()
                .map(|c| format!("- {}: undetermined, conflicting stored values include: {}. Do not assume one.", c.key.clone().unwrap_or_default(), c.text))
                .collect();
            sections.push(format!("## Undetermined\n{}", lines.join("\n")));
        }
        sections.join("\n\n")
    }

    /// Render bond for a tier: manual text preserved verbatim and
    /// reserved up to a third of a small budget (never squeezed out
    /// entirely), generated core sliced to the remaining budget.
    pub fn bond(&self, scope: &str, tier: &str) -> Value {
        let budget = tier_budget(tier);
        let manual = self.bond_manual(scope);
        let generated = self.generate_bond(scope);
        let manual_budget = if budget.tier == "small" {
            (budget.bond_tokens / 3).max(estimate_tokens(&manual).min(budget.bond_tokens / 2))
        } else {
            budget.bond_tokens / 2
        };
        let manual_rendered = slice_tokens(&manual, manual_budget);
        let remaining = budget.bond_tokens.saturating_sub(estimate_tokens(&manual_rendered));
        let generated_rendered = slice_tokens(&generated, remaining);
        let mut parts: Vec<String> = Vec::new();
        if !manual_rendered.trim().is_empty() {
            parts.push(manual_rendered.trim().to_string());
        }
        if !generated_rendered.trim().is_empty() {
            parts.push(format!("{GENERATED_START}\n{}\n{GENERATED_END}", generated_rendered.trim()));
        }
        let text = parts.join("\n\n");
        json!({
            "scope": normalize_scope(scope),
            "tier": budget.tier,
            "text": text,
            "tokens": estimate_tokens(&text),
            "budget_tokens": budget.bond_tokens,
            "manual_tokens": estimate_tokens(&manual),
            "generated_tokens": estimate_tokens(&generated),
            "hash": fnv64(&text),
            "watermark": self.watermark(scope),
        })
    }

    pub fn watermark(&self, scope: &str) -> i64 {
        let vis = visible_scopes(scope);
        let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let c = self.conn.lock().unwrap();
        let sql = format!("SELECT COALESCE(MAX(recorded_at),0) FROM claims WHERE status='active' AND scope IN ({placeholders})");
        let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        c.query_row(&sql, args.as_slice(), |r| r.get::<_, i64>(0)).unwrap_or(0)
    }

    /// Hard claims recorded after the bond watermark, minus ids the
    /// caller already showed. Scope-filtered in SQL.
    pub fn hot_delta(&self, scope: &str, since: i64, shown: &[String], tier: &str) -> Value {
        let budget = tier_budget(tier);
        let shown_set: HashSet<&str> = shown.iter().map(|s| s.as_str()).collect();
        let mut claims: Vec<Claim> = self
            .active_claims(scope)
            .into_iter()
            .filter(|c| c.recorded_at > since && HARD_KINDS.contains(&c.kind.as_str()) && !shown_set.contains(c.id.as_str()))
            .collect();
        claims.sort_by(|a, b| a.recorded_at.cmp(&b.recorded_at).then(a.id.cmp(&b.id)));
        let mut lines: Vec<String> = Vec::new();
        let mut used = 0usize;
        let mut included: Vec<Claim> = Vec::new();
        for cl in claims {
            let line = format!("- [{}] {}", cl.kind, cl.text);
            let t = estimate_tokens(&line);
            if used + t > budget.hot_delta_tokens && !included.is_empty() {
                break;
            }
            used += t;
            lines.push(line);
            included.push(cl);
        }
        json!({
            "scope": normalize_scope(scope),
            "since": since,
            "watermark": self.watermark(scope),
            "claims": included,
            "text": if lines.is_empty() { String::new() } else { format!("## Recent hard claims\n{}", lines.join("\n")) },
            "tokens": used,
        })
    }
}

pub fn slice_tokens(text: &str, budget_tokens: usize) -> String {
    if estimate_tokens(text) <= budget_tokens {
        return text.to_string();
    }
    // Slice at line boundaries so a claim is never cut mid-sentence.
    let mut out: Vec<&str> = Vec::new();
    let mut used = 0usize;
    for line in text.lines() {
        let t = estimate_tokens(line) + 1;
        if used + t > budget_tokens {
            break;
        }
        used += t;
        out.push(line);
    }
    out.join("\n")
}

// ── match candidates ────────────────────────────────────────────────
// One scored document from any leg: a claim, a note, or an episode,
// with field-weighted texts for lexical scoring and a chunk seed for
// semantic vectors. Every constructor query filters scope (and claim
// status) in SQL, before ranking or limits.

const MAX_CHUNKS_PER_DOC: usize = 32;
const CHUNK_SEED_MAX_CHARS: usize = 32_768;
const FIELD_TEXT_MAX_CHARS: usize = 8_192;

struct Candidate {
    /// claim | note | episode (vector kind)
    kind: String,
    /// claim kind, note:<kind>, or episode (display / hit kind)
    display_kind: String,
    id: String,
    text: String,
    scope: String,
    status: String,
    source: String,
    session: Option<String>,
    author_id: Option<String>,
    trust: i64,
    confidence: f64,
    usage: i64,
    opened: i64,
    recorded_at: i64,
    fields: Vec<(f64, String)>,
    chunk_seed: String,
    chunk_prefix: Option<String>,
    /// Preformatted embedding units (structured atomic format for
    /// claims); None means chunk the seed raw (notes, episodes).
    embed_texts: Option<Vec<String>>,
    media: Option<MediaRef>,
    /// Normalized entity this doc is about (claims only, parsed
    /// from the structured ENTITY line, generic "user" excluded),
    /// for the entity prior vote and session hint. Notes and
    /// episodes carry None: long documents, not atomic facts.
    entity: Option<String>,
    decay_demoted: bool,
    valid_from: Option<i64>,
    valid_to: Option<i64>,
}

impl Candidate {
    /// Chunk texts for vector indexing: overlapping windows that fit
    /// the embedder input, one vector each, so a needle deep in a long
    /// note or episode is scored by its own chunk, not diluted by
    /// mean-pooling the whole document.
    fn chunk_texts(&self) -> Vec<String> {
        if let Some(units) = &self.embed_texts {
            return units.clone();
        }
        let seed = if self.chunk_seed.trim().is_empty() {
            self.text.as_str()
        } else {
            self.chunk_seed.as_str()
        };
        text_chunks(seed, MAX_CHUNKS_PER_DOC)
            .into_iter()
            .map(|chunk| match &self.chunk_prefix {
                Some(prefix) => format!("{prefix}: {chunk}"),
                None => chunk.to_string(),
            })
            .collect()
    }
}

fn cap_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    text.chars().take(max).collect()
}

#[allow(clippy::too_many_arguments)]
fn claim_candidate(
    id: String,
    kind: String,
    key: Option<String>,
    text: String,
    scope: String,
    status: String,
    source: String,
    trust: i64,
    confidence: f64,
    usage: i64,
    opened: i64,
    recorded_at: i64,
    session: Option<String>,
    author_id: Option<String>,
    media: Option<MediaRef>,
    decay_demoted: bool,
    valid_from: Option<i64>,
    valid_to: Option<i64>,
) -> Candidate {
    let embed_texts = memory_format::claim_embedding_texts(&kind, key.as_deref(), &text, &status);
    let entity = embed_texts.first().and_then(|unit| {
        unit.lines()
            .find_map(|line| line.strip_prefix("ENTITY:"))
            .map(|e| e.trim().to_lowercase())
            .filter(|e| !e.is_empty() && e != "user")
    });
    Candidate {
        kind: "claim".to_string(),
        display_kind: kind,
        id,
        fields: vec![(matcher::FIELD_WEIGHT_CLAIM, cap_chars(&text, FIELD_TEXT_MAX_CHARS))],
        chunk_seed: cap_chars(&text, CHUNK_SEED_MAX_CHARS),
        chunk_prefix: None,
        embed_texts: Some(embed_texts),
        text,
        scope,
        status,
        source,
        session,
        author_id,
        trust,
        confidence,
        usage,
        opened,
        recorded_at,
        media,
        entity,
        decay_demoted,
        valid_from,
        valid_to,
    }
}

#[allow(clippy::too_many_arguments)]
fn note_candidate(
    id: String,
    kind: String,
    name: String,
    body: String,
    scope: String,
    source: String,
    usage: i64,
    opened: i64,
    updated_at: i64,
) -> Candidate {
    let text = if body.trim().is_empty() {
        name.clone()
    } else {
        format!("{name}: {}", body.chars().take(280).collect::<String>())
    };
    Candidate {
        kind: "note".to_string(),
        display_kind: format!("note:{kind}"),
        id,
        fields: vec![
            (matcher::FIELD_WEIGHT_NOTE_META, name.clone()),
            (matcher::FIELD_WEIGHT_NOTE_BODY, cap_chars(&body, FIELD_TEXT_MAX_CHARS)),
        ],
        chunk_seed: cap_chars(&body, CHUNK_SEED_MAX_CHARS),
        chunk_prefix: Some(name),
        embed_texts: None,
        text,
        scope,
        status: "active".to_string(),
        source,
        session: None,
        author_id: None,
        trust: 0,
        confidence: 0.8,
        usage,
        opened,
        recorded_at: updated_at,
        media: None,
        entity: None,
        decay_demoted: false,
        valid_from: None,
        valid_to: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn episode_candidate(
    id: String,
    summary: String,
    raw: String,
    scope: String,
    importance: f64,
    usage: i64,
    opened: i64,
    recorded_at: i64,
    at: String,
    session: Option<String>,
) -> Candidate {
    let text = if summary.trim().is_empty() {
        raw.chars().take(280).collect::<String>()
    } else {
        summary.clone()
    };
    let recorded_at = if recorded_at > 0 {
        recorded_at
    } else {
        parse_iso_ms(&at).unwrap_or(0)
    };
    Candidate {
        kind: "episode".to_string(),
        display_kind: "episode".to_string(),
        id,
        fields: vec![
            (matcher::FIELD_WEIGHT_EPISODE_SUMMARY, cap_chars(&summary, FIELD_TEXT_MAX_CHARS)),
            (matcher::FIELD_WEIGHT_EPISODE_RAW, cap_chars(&raw, FIELD_TEXT_MAX_CHARS)),
        ],
        chunk_seed: cap_chars(&format!("{summary}\n{raw}"), CHUNK_SEED_MAX_CHARS),
        chunk_prefix: None,
        embed_texts: None,
        text,
        scope,
        status: "active".to_string(),
        source: "episode".to_string(),
        session,
        author_id: None,
        trust: 0,
        confidence: importance.clamp(0.0, 1.0),
        usage,
        opened,
        recorded_at,
        media: None,
        entity: None,
        decay_demoted: false,
        valid_from: None,
        valid_to: None,
    }
}

/// Milliseconds for an ISO date/datetime prefix (store-written episodes
/// carry `at` text, no recorded_at). Date part only; decay works in
/// days, so the time of day does not matter.
fn parse_iso_ms(at: &str) -> Option<i64> {
    let date = at.get(..10)?;
    let mut parts = date.split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: i64 = parts.next()?.parse().ok()?;
    let day: i64 = parts.next()?.parse().ok()?;
    // Days from civil (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400_000)
}

const CLAIM_CAND_COLS: &str = "c.id, c.kind, c.text, c.scope, c.status, c.source, c.trust, c.confidence, c.usage, c.opened, c.recorded_at, c.session, c.author_id, c.curator_flags, c.valid_from, c.valid_to, m.claim_id, m.media_kind, m.content_hash, m.descriptor, m.caption, m.filename, m.mime_type, m.path, m.file_id, m.album_id, m.scope, m.author_id, m.width, m.height, m.duration_ms, m.size_bytes, m.seen_count, m.created_at, m.last_seen_at, c.key";
const CLAIM_MEDIA_JOIN: &str = "LEFT JOIN media_refs m ON m.claim_id = c.id";
const NOTE_CAND_COLS: &str =
    "n.id, n.kind, n.name, n.body, n.scope, n.source, n.usage, n.opened, n.updated_at";
const EPISODE_CAND_COLS: &str =
    "e.id, e.summary, e.raw, e.scope, e.importance, e.usage, e.opened, e.recorded_at, e.at, e.session";

fn row_claim_candidate(r: &rusqlite::Row) -> rusqlite::Result<Candidate> {
    let flags: String = r.get(13)?;
    let media = match r.get::<_, Option<String>>(16)? {
        Some(claim_id) => Some(MediaRef {
            claim_id,
            media_kind: r.get(17)?,
            content_hash: r.get(18)?,
            descriptor: r.get(19)?,
            caption: r.get(20)?,
            filename: r.get(21)?,
            mime_type: r.get(22)?,
            path: r.get(23)?,
            file_id: r.get(24)?,
            album_id: r.get(25)?,
            scope: r.get(26)?,
            author_id: r.get(27)?,
            width: r.get(28)?,
            height: r.get(29)?,
            duration_ms: r.get(30)?,
            size_bytes: r.get(31)?,
            seen_count: r.get(32)?,
            created_at: r.get(33)?,
            last_seen_at: r.get(34)?,
        }),
        None => None,
    };
    Ok(claim_candidate(
        r.get(0)?, r.get(1)?, r.get(35)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?,
        r.get(7)?, r.get(8)?, r.get(9)?, r.get(10)?, r.get(11)?, r.get(12)?,
        media,
        parse_flags(&flags).iter().any(|f| f == "decay_demoted"),
        r.get(14)?,
        r.get(15)?,
    ))
}

fn row_note_candidate(r: &rusqlite::Row) -> rusqlite::Result<Candidate> {
    Ok(note_candidate(
        r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?,
        r.get(7)?, r.get(8)?,
    ))
}

fn row_episode_candidate(r: &rusqlite::Row) -> rusqlite::Result<Candidate> {
    Ok(episode_candidate(
        r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?,
        r.get(7)?, r.get(8)?, r.get(9)?,
    ))
}

fn placeholders(vis: &[String]) -> String {
    vis.iter().map(|_| "?").collect::<Vec<_>>().join(",")
}

#[derive(Clone, Default)]
struct SearchOpts {
    include_superseded: bool,
    as_of: Option<i64>,
    include_forgotten: bool,
    /// Session entity hint: (entity, turns since mention). Soft
    /// prior alpha 0.2 decayed by half per turn, ranking only.
    entity_hint: Option<(String, u32)>,
}

fn claim_status_filter(opts: &SearchOpts) -> String {
    if let Some(as_of) = opts.as_of {
        let statuses = if opts.include_forgotten {
            "'active','superseded','forgotten'"
        } else {
            "'active','superseded'"
        };
        // Validity window filter in SQL, before ranking: valid at
        // as_of means begun (valid_from, else recorded) and not yet
        // ended. Forgotten rows only enter explicit history recall.
        format!(
            "c.status IN ({statuses}) AND COALESCE(c.valid_from, c.recorded_at) <= {as_of} \
             AND (c.valid_to IS NULL OR c.valid_to > {as_of})"
        )
    } else if opts.include_superseded {
        "c.status IN ('active','superseded')".to_string()
    } else {
        "c.status = 'active'".to_string()
    }
}

fn query_candidates(
    conn: &Connection,
    sql: &str,
    args: &[&dyn rusqlite::ToSql],
    mapper: fn(&rusqlite::Row) -> rusqlite::Result<Candidate>,
) -> Vec<Candidate> {
    let Ok(mut stmt) = conn.prepare(sql) else { return Vec::new() };
    stmt.query_map(args, mapper)
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
}

fn query_candidates_claims(conn: &Connection, sql: &str, args: &[&dyn rusqlite::ToSql]) -> Vec<Claim> {
    let Ok(mut stmt) = conn.prepare(sql) else { return Vec::new() };
    stmt.query_map(args, row_claim)
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
}

/// FTS5 lexical candidates per kind, scope and status filtered in the
/// join, BM25-ordered so the candidate cap keeps the strongest.
fn lexical_candidates(
    conn: &Connection,
    vis: &[String],
    opts: &SearchOpts,
    fts_q: &str,
    limit_each: usize,
) -> Vec<Candidate> {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let lim = limit_each as i64;
    let mut out = Vec::new();
    let sql = format!(
        "SELECT {CLAIM_CAND_COLS} FROM claims_fts f JOIN claims c ON c.id = f.id {CLAIM_MEDIA_JOIN}
         WHERE claims_fts MATCH ? AND c.scope IN ({ph}) AND {status}
         ORDER BY bm25(claims_fts) ASC LIMIT ?"
    );
    let mut args: Vec<&dyn rusqlite::ToSql> = vec![&fts_q];
    for s in vis { args.push(s); }
    args.push(&lim);
    out.extend(query_candidates(conn, &sql, &args, row_claim_candidate));

    let sql = format!(
        "SELECT {NOTE_CAND_COLS} FROM notes_fts f JOIN notes n ON n.id = f.id
         WHERE notes_fts MATCH ? AND n.scope IN ({ph})
         ORDER BY bm25(notes_fts, 0.0, 2.0, 1.0) ASC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_note_candidate));

    let sql = format!(
        "SELECT {EPISODE_CAND_COLS} FROM episodes_fts f JOIN episodes e ON e.id = f.id
         WHERE episodes_fts MATCH ? AND e.scope IN ({ph})
         ORDER BY bm25(episodes_fts, 0.0, 2.0, 1.0) ASC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_episode_candidate));
    out
}

/// Documents containing an identifier key verbatim (og3.6, auxlo.xyz),
/// which FTS tokenization would split. Scope-filtered LIKE, bounded.
fn entity_candidates(
    conn: &Connection,
    vis: &[String],
    opts: &SearchOpts,
    key: &str,
) -> Vec<Candidate> {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let pattern = format!(
        "%{}%",
        key.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")
    );
    let lim: i64 = 20;
    let mut out = Vec::new();
    let sql = format!(
        "SELECT {CLAIM_CAND_COLS} FROM claims c {CLAIM_MEDIA_JOIN}
         WHERE lower(c.text) LIKE ? ESCAPE '\\' AND c.scope IN ({ph}) AND {status}
         ORDER BY c.recorded_at DESC LIMIT ?"
    );
    let mut args: Vec<&dyn rusqlite::ToSql> = vec![&pattern];
    for s in vis { args.push(s); }
    args.push(&lim);
    out.extend(query_candidates(conn, &sql, &args, row_claim_candidate));

    let sql = format!(
        "SELECT {NOTE_CAND_COLS} FROM notes n
         WHERE lower(n.name || ' ' || n.body) LIKE ? ESCAPE '\\' AND n.scope IN ({ph})
         ORDER BY n.updated_at DESC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_note_candidate));

    let sql = format!(
        "SELECT {EPISODE_CAND_COLS} FROM episodes e
         WHERE lower(e.summary || ' ' || e.raw) LIKE ? ESCAPE '\\' AND e.scope IN ({ph})
         ORDER BY e.recorded_at DESC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_episode_candidate));
    out
}

/// One document by kind and id, scope and status rechecked.
fn fetch_candidate(
    conn: &Connection,
    vis: &[String],
    opts: &SearchOpts,
    kind: &str,
    id: &str,
) -> Option<Candidate> {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let mut args: Vec<&dyn rusqlite::ToSql> = vec![&id];
    for s in vis { args.push(s); }
    match kind {
        "claim" => {
            let sql = format!(
                "SELECT {CLAIM_CAND_COLS} FROM claims c {CLAIM_MEDIA_JOIN} WHERE c.id = ? AND c.scope IN ({ph}) AND {status}"
            );
            query_candidates(conn, &sql, &args, row_claim_candidate).into_iter().next()
        }
        "note" => {
            let sql = format!(
                "SELECT {NOTE_CAND_COLS} FROM notes n WHERE n.id = ? AND n.scope IN ({ph})"
            );
            query_candidates(conn, &sql, &args, row_note_candidate).into_iter().next()
        }
        _ => {
            let sql = format!(
                "SELECT {EPISODE_CAND_COLS} FROM episodes e WHERE e.id = ? AND e.scope IN ({ph})"
            );
            query_candidates(conn, &sql, &args, row_episode_candidate).into_iter().next()
        }
    }
}

/// In-scope documents with no vector for this model yet, newest first,
/// bounded across kinds.
fn missing_vector_candidates(
    conn: &Connection,
    vis: &[String],
    opts: &SearchOpts,
    model: &str,
    cap: usize,
) -> Vec<Candidate> {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let lim = cap as i64;
    let mut out = Vec::new();
    let sql = format!(
        "SELECT {CLAIM_CAND_COLS} FROM claims c {CLAIM_MEDIA_JOIN}
         WHERE c.scope IN ({ph}) AND {status}
           AND NOT EXISTS (SELECT 1 FROM engine_vectors v
                           WHERE v.kind = 'claim' AND v.id = c.id AND v.model = ?)
         ORDER BY c.recorded_at DESC LIMIT ?"
    );
    let mut args: Vec<&dyn rusqlite::ToSql> = Vec::new();
    for s in vis { args.push(s); }
    args.push(&model);
    args.push(&lim);
    out.extend(query_candidates(conn, &sql, &args, row_claim_candidate));

    let sql = format!(
        "SELECT {NOTE_CAND_COLS} FROM notes n
         WHERE n.scope IN ({ph})
           AND NOT EXISTS (SELECT 1 FROM engine_vectors v
                           WHERE v.kind = 'note' AND v.id = n.id AND v.model = ?)
         ORDER BY n.updated_at DESC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_note_candidate));

    let sql = format!(
        "SELECT {EPISODE_CAND_COLS} FROM episodes e
         WHERE e.scope IN ({ph})
           AND NOT EXISTS (SELECT 1 FROM engine_vectors v
                           WHERE v.kind = 'episode' AND v.id = e.id AND v.model = ?)
         ORDER BY e.recorded_at DESC LIMIT ?"
    );
    out.extend(query_candidates(conn, &sql, &args, row_episode_candidate));

    out.sort_by(|a, b| b.recorded_at.cmp(&a.recorded_at).then(a.id.cmp(&b.id)));
    out.truncate(cap);
    out
}

/// Document count and average field token length inside visible scopes.
fn corpus_stats(conn: &Connection, vis: &[String], opts: &SearchOpts) -> (usize, f64) {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    // Token approximation: words are space-separated in stored prose.
    let queries = [
        format!(
            "SELECT COUNT(*), COALESCE(SUM(length(c.text) - length(replace(c.text, ' ', '')) + 1), 0)
             FROM claims c WHERE c.scope IN ({ph}) AND {status}"
        ),
        format!(
            "SELECT COUNT(*), COALESCE(SUM(length(n.name) + length(n.body)
                - length(replace(n.name || n.body, ' ', '')) + 1), 0)
             FROM notes n WHERE n.scope IN ({ph})"
        ),
        format!(
            "SELECT COUNT(*), COALESCE(SUM(length(e.summary) + length(e.raw)
                - length(replace(e.summary || e.raw, ' ', '')) + 1), 0)
             FROM episodes e WHERE e.scope IN ({ph})"
        ),
    ];
    let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
    let mut docs: i64 = 0;
    let mut tokens: i64 = 0;
    for sql in &queries {
        if let Ok((count, sum)) = conn.query_row(sql, args.as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        }) {
            docs += count;
            tokens += sum;
        }
    }
    if docs == 0 {
        return (0, 1.0);
    }
    (docs as usize, (tokens as f64 / docs as f64).max(1.0))
}

/// Documents containing a term, inside visible scopes only.
fn term_df(conn: &Connection, vis: &[String], opts: &SearchOpts, term: &str) -> usize {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let fts_q = format!("\"{}\"", term.replace('"', ""));
    let queries = [
        format!(
            "SELECT COUNT(*) FROM claims_fts f JOIN claims c ON c.id = f.id
             WHERE claims_fts MATCH ? AND c.scope IN ({ph}) AND {status}"
        ),
        format!(
            "SELECT COUNT(*) FROM notes_fts f JOIN notes n ON n.id = f.id
             WHERE notes_fts MATCH ? AND n.scope IN ({ph})"
        ),
        format!(
            "SELECT COUNT(*) FROM episodes_fts f JOIN episodes e ON e.id = f.id
             WHERE episodes_fts MATCH ? AND e.scope IN ({ph})"
        ),
    ];
    let mut args: Vec<&dyn rusqlite::ToSql> = vec![&fts_q];
    for s in vis { args.push(s); }
    let mut df: i64 = 0;
    for sql in &queries {
        df += conn
            .query_row(sql, args.as_slice(), |r| r.get::<_, i64>(0))
            .unwrap_or(0);
    }
    df.max(0) as usize
}

/// Documents containing an entity key verbatim, inside visible scopes.
fn entity_df(conn: &Connection, vis: &[String], opts: &SearchOpts, key: &str) -> usize {
    let ph = placeholders(vis);
    let status = claim_status_filter(opts);
    let pattern = format!(
        "%{}%",
        key.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")
    );
    let queries = [
        format!(
            "SELECT COUNT(*) FROM claims c
             WHERE lower(c.text) LIKE ? ESCAPE '\\' AND c.scope IN ({ph}) AND {status}"
        ),
        format!(
            "SELECT COUNT(*) FROM notes n
             WHERE lower(n.name || ' ' || n.body) LIKE ? ESCAPE '\\' AND n.scope IN ({ph})"
        ),
        format!(
            "SELECT COUNT(*) FROM episodes e
             WHERE lower(e.summary || ' ' || e.raw) LIKE ? ESCAPE '\\' AND e.scope IN ({ph})"
        ),
    ];
    let mut args: Vec<&dyn rusqlite::ToSql> = vec![&pattern];
    for s in vis { args.push(s); }
    let mut df: i64 = 0;
    for sql in &queries {
        df += conn
            .query_row(sql, args.as_slice(), |r| r.get::<_, i64>(0))
            .unwrap_or(0);
    }
    df.max(0) as usize
}

// ── match / recall / notes / consolidate / import / export ─────────

#[derive(Debug, Clone, Serialize)]
pub struct MatchHit {
    pub id: String,
    /// Claim kind, note:<kind>, or episode.
    pub kind: String,
    pub text: String,
    pub scope: String,
    pub status: String,
    pub score: f64,
    pub source: String,
    pub session: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    /// Best chunk cosine when the semantic leg scored this hit.
    pub cosine: Option<f64>,
    /// Lexical score before semantic bonus and multipliers.
    pub lexical_score: f64,
    pub recorded_at: i64,
    /// Media reference when this hit is a media descriptor claim, so
    /// the harness can reattach the file. Absent for text hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media: Option<MediaRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_to: Option<i64>,
    pub historical: bool,
    pub leg: String,
    /// Normalized entity this hit is about (claims only, generic
    /// "user" excluded); null for notes and episodes. Lets the
    /// harness carry a session entity hint for pronoun follow-ups
    /// without guessing names from user text.
    pub entity: Option<String>,
}

impl Engine {
    /// Related-memory match: hybrid lexical + semantic ranking under
    /// the Ceraa evidence gate, tier limit and token budget, shown-set
    /// suppression, and the Ceraa per-source caps (notes at most 2,
    /// one session's episodes at most 2). Usage (injected) counters
    /// bump for what was actually shown.
    pub fn match_query(&self, query: &str, scope: &str, tier: &str, shown: &[String]) -> Value {
        self.match_query_ctx(query, scope, tier, shown, None)
    }

    pub fn match_query_ctx(
        &self,
        query: &str,
        scope: &str,
        tier: &str,
        shown: &[String],
        session: Option<&str>,
    ) -> Value {
        self.match_query_ctx_hint(query, scope, tier, shown, session, None)
    }

    /// Match with a session entity hint: the conversation's current
    /// entity and turns since it was mentioned. Soft prior alpha
    /// 0.2 decayed by half per turn, ranking only, gated by the
    /// entity prior shadow mode like the lexical vote.
    pub fn match_query_ctx_hint(
        &self,
        query: &str,
        scope: &str,
        tier: &str,
        shown: &[String],
        session: Option<&str>,
        entity_hint: Option<(&str, u32)>,
    ) -> Value {
        let budget = tier_budget(tier);
        let opts = SearchOpts {
            entity_hint: entity_hint.map(|(e, t)| (e.trim().to_lowercase(), t)),
            ..SearchOpts::default()
        };
        let hits = self.search(query, scope, tier, budget.match_limit * 4, opts, session);
        let shown_set: HashSet<&str> = shown.iter().map(|s| s.as_str()).collect();
        let mut picked: Vec<MatchHit> = Vec::new();
        let mut used = 0usize;
        let mut note_count = 0usize;
        let mut episode_sessions: HashMap<String, usize> = HashMap::new();
        for hit in hits {
            if shown_set.contains(hit.id.as_str()) {
                continue;
            }
            if hit.kind.starts_with("note:") && note_count >= matcher::MAX_NOTE_MATCHES {
                continue;
            }
            if hit.kind == "episode" {
                if let Some(session) = &hit.session {
                    let count = episode_sessions.entry(session.clone()).or_insert(0);
                    if *count >= matcher::MAX_EPISODE_MATCHES_PER_SESSION {
                        continue;
                    }
                    *count += 1;
                }
            }
            let t = estimate_tokens(&hit.text) + 4;
            if used + t > budget.match_tokens && !picked.is_empty() {
                continue;
            }
            used += t;
            if hit.kind.starts_with("note:") {
                note_count += 1;
            }
            picked.push(hit);
            if picked.len() >= budget.match_limit {
                break;
            }
        }
        self.bump_counters(&picked, "usage");
        self.log_retrieval(&picked, scope, session, "injected");
        let lines: Vec<String> = picked
            .iter()
            .map(|h| {
                if h.status == "undetermined" {
                    format!("- [{} undetermined] {} (conflicting stored values; do not assume)", h.kind, h.text)
                } else if let Some(media) = &h.media {
                    format!("- [media] {} (media_id: {}, kind: {})", h.text, h.id, media.media_kind)
                } else {
                    format!("- [{}] {}", h.kind, h.text)
                }
            })
            .collect();
        json!({
            "scope": normalize_scope(scope),
            "tier": budget.tier,
            "hits": picked,
            "text": if lines.is_empty() { String::new() } else { format!("## Related memory\n{}", lines.join("\n")) },
            "tokens": used,
            "shadow_edge_hits": self.take_shadow_edge_hits(),
        })
    }

    /// Broader archive recall: includes superseded claims (marked),
    /// never forgotten ones, no evidence gate (an explicit search is
    /// not an injection), same scope filter before ranking. Returned
    /// hits count as opened, lifting usage demotion.
    pub fn recall(&self, query: &str, scope: &str, tier: &str) -> Value {
        self.recall_ctx(query, scope, tier, None, false, None)
    }

    /// As-of recall: what was valid at `as_of` (ms epoch), labelled
    /// historical with validity windows. Forgotten claims stay out
    /// unless `history` is explicit, then they return labelled
    /// forgotten, never as current. Before anything existed: empty.
    pub fn recall_as_of(&self, query: &str, scope: &str, tier: &str, as_of: i64, history: bool) -> Value {
        self.recall_ctx(query, scope, tier, Some(as_of), history, None)
    }

    pub fn recall_ctx(
        &self,
        query: &str,
        scope: &str,
        tier: &str,
        as_of: Option<i64>,
        history: bool,
        session: Option<&str>,
    ) -> Value {
        self.recall_ctx_hint(query, scope, tier, as_of, history, session, None)
    }

    /// Recall with a session entity hint, same soft prior and
    /// shadow gate as match_query_ctx_hint.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_ctx_hint(
        &self,
        query: &str,
        scope: &str,
        tier: &str,
        as_of: Option<i64>,
        history: bool,
        session: Option<&str>,
        entity_hint: Option<(&str, u32)>,
    ) -> Value {
        let budget = tier_budget(tier);
        let opts = SearchOpts {
            include_superseded: true,
            as_of,
            include_forgotten: history,
            entity_hint: entity_hint.map(|(e, t)| (e.trim().to_lowercase(), t)),
        };
        let hits = self.search(query, scope, tier, budget.recall_limit, opts, session);
        self.bump_counters(&hits, "opened");
        self.log_retrieval(&hits, scope, session, "opened");
        json!({
            "scope": normalize_scope(scope),
            "as_of": as_of,
            "historical": as_of.is_some(),
            "hits": hits,
            "shadow_edge_hits": self.take_shadow_edge_hits(),
        })
    }

    /// Preference drift timeline for one key: every version in the
    /// visible scopes ordered by validity, gaps visible in windows.
    pub fn timeline(&self, scope: &str, key: &str) -> Value {
        let vis = visible_scopes(scope);
        let ph = placeholders(&vis);
        let sql = format!(
            "SELECT {CLAIM_COLS} FROM claims WHERE scope IN ({ph}) AND key = ?
             ORDER BY COALESCE(valid_from, recorded_at) ASC, recorded_at ASC, id ASC"
        );
        let mut args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
        args.push(&key);
        let claims = {
            let c = self.conn.lock().unwrap();
            query_candidates_claims(&c, &sql, &args)
        };
        json!({ "scope": normalize_scope(scope), "key": key, "versions": claims })
    }

    /// Hybrid search over claims, notes, and episodes.
    ///
    /// Candidate legs, each scope-filtered in SQL before any ranking or
    /// limit: (1) FTS5 lexical with synonym-expanded terms, (2) Ternlight
    /// semantic scan streaming int8 chunk vectors, best chunk cosine per
    /// document, (3) entity identifier lookup for names FTS splits.
    /// Legacy rows without vectors are backfilled (bounded, newest
    /// first) and scored in the same pass. Scoring is the Ceraa matcher
    /// (field-weighted BM25, bigram boost, trigram tiebreaker, entity
    /// score, recency decay, usage demotion) plus a semantic bonus for
    /// cosines at or above the surface floor, trust and confidence
    /// weights for claims, and a superseded demotion in archive recall.
    ///
    /// Admission: in match mode a hit needs the lexical evidence gate
    /// plus confidence floor, or semantic admission (cosine at or above
    /// MATCH_SEMANTIC_THRESHOLD on a multi-token query; a lone token's
    /// cosine to a document containing it is lexical evidence, already
    /// gated). In recall mode any lexical hit, or a semantic hit at or
    /// above SEMANTIC_THRESHOLD, is admitted. Both surfaces raise the
    /// floor for short queries, drop semantic-only hits below the
    /// relative drop-off from the best in-scope cosine in match mode
    /// and on the small tier (explicit recall keeps its tail), cap
    /// semantic-only hits on the small tier, and disable the semantic
    /// leg for query/doc pairs the local WordPiece vocab cannot
    /// represent or that cross scripts (calibration and rationale in
    /// mem::hybrid). Guard inputs come only from scope-filtered
    /// candidates, so out-of-scope rows cannot move them.
    fn search(
        &self,
        query: &str,
        scope: &str,
        tier: &str,
        limit: usize,
        opts: SearchOpts,
        session: Option<&str>,
    ) -> Vec<MatchHit> {
        let include_superseded = opts.include_superseded || opts.as_of.is_some();
        let budget = tier_budget(tier);
        let mut query_tokens = matcher::tokenize(query);
        query_tokens.truncate(64);
        if query_tokens.is_empty() || limit == 0 {
            return Vec::new();
        }
        let term_weights = matcher::query_weights(&query_tokens);
        let vis = visible_scopes(scope);
        let model = self.embedder.model_id();
        // Cosine guards: recall keeps the weak-paraphrase floor, match
        // (auto-injection) faces the stricter one, short queries the
        // raised one on either surface. A query the local vocab cannot
        // represent (UNK ratio over the max) runs lexical only.
        let base_floor = if include_superseded {
            SEMANTIC_THRESHOLD
        } else {
            MATCH_SEMANTIC_THRESHOLD
        };
        let floor = hybrid::effective_floor(base_floor, query_tokens.len());
        let query_script = hybrid::dominant_script(query);
        let semantic_query_ok = hybrid::semantic_query_ok(&self.embedder, query);
        // Query vector outside the lock; embedder failure degrades to
        // lexical only, never to an error.
        let qvec: Option<Vec<f32>> = if semantic_query_ok {
            self.embedder
                .embed(query)
                .ok()
                .map(|v| v.iter().map(|x| *x as f32).collect())
        } else {
            None
        };
        let q_quant = qvec.as_ref().map(|q| quantize_i8(q));

        let mut candidates: HashMap<(String, String), Candidate> = HashMap::new();
        let mut cosines: HashMap<(String, String), f64> = HashMap::new();

        // Corpus statistics inside the visible scopes: document count,
        // average field length, per-term document frequency. Out-of-scope
        // rows move none of these, so they cannot displace or gate an
        // in-scope hit through the idf either.
        let (doc_count, avg_len, idfs) = {
            let c = self.conn.lock().unwrap();
            let stats = corpus_stats(&c, &vis, &opts);
            let mut idfs = HashMap::new();
            for (term, _) in &term_weights {
                let df = term_df(&c, &vis, &opts, term);
                idfs.insert(term.clone(), matcher::idf(stats.0, df));
            }
            (stats.0, stats.1, idfs)
        };

        // Alias expansion before the lock: it reads the alias table.
        let mut identifier_keys = matcher::query_identifier_keys(query);
        identifier_keys.extend(self.alias_expansions(scope, &identifier_keys));
        // Leg 1: lexical FTS candidates, synonym-expanded.
        {
            let c = self.conn.lock().unwrap();
            let fts_q = term_weights
                .iter()
                .map(|(term, _)| format!("\"{}\"", term.replace('"', "")))
                .collect::<Vec<_>>()
                .join(" OR ");
            for cand in lexical_candidates(&c, &vis, &opts, &fts_q, budget.candidate_limit) {
                candidates.insert((cand.kind.clone(), cand.id.clone()), cand);
            }
            // Leg 3: entity identifiers FTS tokenization splits apart.
            for key in &identifier_keys {
                for cand in entity_candidates(&c, &vis, &opts, key) {
                    candidates
                        .entry((cand.kind.clone(), cand.id.clone()))
                        .or_insert(cand);
                }
            }
        }

        // Leg 2: semantic scan, streaming int8 chunk vectors row by row.
        // Only the best cosine per document is kept, and only for
        // admitted documents or lexical candidates (whose ranking the
        // cosine still informs).
        if let Some((qq, qscale)) = &q_quant {
            let c = self.conn.lock().unwrap();
            for kind in ["claim", "note", "episode"] {
                let (join, scope_col, status_filter) = match kind {
                    "claim" => (
                        "JOIN claims p ON p.id = v.id",
                        "p.scope",
                        if opts.as_of.is_some() {
                            // Window filter applied on fetch; vectors
                            // of forgotten rows are deleted at forget.
                            " AND p.status IN ('active','superseded')"
                        } else if include_superseded {
                            " AND p.status IN ('active','superseded')"
                        } else {
                            " AND p.status = 'active'"
                        },
                    ),
                    "note" => ("JOIN notes p ON p.id = v.id", "p.scope", ""),
                    _ => ("JOIN episodes p ON p.id = v.id", "p.scope", ""),
                };
                let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
                let sql = format!(
                    "SELECT v.id, v.vector FROM engine_vectors v {join}
                     WHERE v.kind = ? AND v.model = ? AND {scope_col} IN ({placeholders}){status_filter}
                     ORDER BY p.recorded_at DESC, v.chunk ASC LIMIT ?"
                );
                // Notes carry updated_at, not recorded_at.
                let sql = if kind == "note" {
                    sql.replace("p.recorded_at", "p.updated_at")
                } else {
                    sql
                };
                let Ok(mut stmt) = c.prepare(&sql) else { continue };
                let mut args: Vec<&dyn rusqlite::ToSql> = vec![&kind, &model];
                for s in &vis {
                    args.push(s);
                }
                let scan_limit = budget.semantic_scan_limit as i64;
                args.push(&scan_limit);
                let Ok(mut rows) = stmt.query(args.as_slice()) else { continue };
                while let Ok(Some(row)) = rows.next() {
                    let Ok(id) = row.get::<_, String>(0) else { continue };
                    let Ok(value) = row.get_ref(1) else { continue };
                    let Ok(blob) = value.as_blob() else { continue };
                    if blob.len() < 5 || blob.len() - 4 != qq.len() {
                        continue;
                    }
                    let scale = f32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
                    let dot: i32 = qq
                        .iter()
                        .zip(blob[4..].iter())
                        .map(|(a, b)| *a as i32 * (*b as i8) as i32)
                        .sum();
                    let cosine = dot as f64 * *qscale as f64 * scale as f64;
                    let key = (kind.to_string(), id);
                    if cosine >= floor || candidates.contains_key(&key) {
                        let entry = cosines.entry(key).or_insert(f64::MIN);
                        if cosine > *entry {
                            *entry = cosine;
                        }
                    }
                }
            }
        }

        // Backfill: in-scope rows with no vector for this model (legacy
        // databases, store-written episodes) are embedded now, bounded
        // and newest first, then scored in this same pass.
        let missing = {
            let c = self.conn.lock().unwrap();
            missing_vector_candidates(&c, &vis, &opts, &model, budget.backfill_limit)
        };
        for cand in missing {
            let key = (cand.kind.clone(), cand.id.clone());
            let chunk_texts = cand.chunk_texts();
            let mut best: Option<f64> = None;
            let mut vectors: Vec<Vec<f32>> = Vec::new();
            for text in &chunk_texts {
                if let Ok(v) = self.embedder.embed(text) {
                    let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
                    if let Some(q) = &qvec {
                        if q.len() == v32.len() {
                            let cosine: f64 = q
                                .iter()
                                .zip(v32.iter())
                                .map(|(a, b)| *a as f64 * *b as f64)
                                .sum();
                            best = Some(best.map(|b: f64| b.max(cosine)).unwrap_or(cosine));
                        }
                    }
                    vectors.push(v32);
                }
            }
            if !vectors.is_empty() {
                self.store_vectors(&cand.kind, &cand.id, &vectors);
            }
            if let Some(cosine) = best {
                if cosine >= floor || candidates.contains_key(&key) {
                    cosines.insert(key.clone(), cosine);
                }
            }
            candidates.entry(key).or_insert(cand);
        }

        // Semantic-only hits need their metadata; fetch scope-checked.
        let semantic_only: Vec<(String, String)> = cosines
            .keys()
            .filter(|key| !candidates.contains_key(*key))
            .cloned()
            .collect();
        if !semantic_only.is_empty() {
            let c = self.conn.lock().unwrap();
            for (kind, id) in semantic_only {
                if let Some(cand) = fetch_candidate(&c, &vis, &opts, &kind, &id) {
                    candidates.insert((kind, id), cand);
                }
            }
        }

        // Explicit history: forgotten rows have no FTS or vectors
        // (deleted at forget), so fetch window-valid forgotten claims
        // directly, scope-filtered, bounded. Scoring gates them like
        // any lexical candidate; status label rides the hit.
        if opts.as_of.is_some() && opts.include_forgotten {
            let c = self.conn.lock().unwrap();
            let ph = placeholders(&vis);
            let status = claim_status_filter(&opts);
            let sql = format!(
                "SELECT {CLAIM_CAND_COLS} FROM claims c {CLAIM_MEDIA_JOIN}
                 WHERE c.scope IN ({ph}) AND {status} AND c.status='forgotten'
                 ORDER BY c.recorded_at DESC LIMIT 200"
            );
            let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
            for cand in query_candidates(&c, &sql, &args, row_claim_candidate) {
                candidates.entry((cand.kind.clone(), cand.id.clone())).or_insert(cand);
            }
        }
        // Temporal window for notes/episodes (claims filtered in SQL):
        // nothing recorded after as_of may surface in as-of recall.
        if let Some(as_of) = opts.as_of {
            candidates.retain(|_, cand| cand.kind == "claim" || cand.recorded_at <= as_of);
            cosines.retain(|key, _| candidates.contains_key(key));
        }

        // Score and gate. First pass computes lexical evidence and the
        // guard-passing cosine per candidate; admission needs the best
        // in-scope cosine (relative drop-off), so it runs second.
        let mut query_entity_keys = matcher::query_entity_keys(query);
        query_entity_keys.extend(self.alias_expansions(scope, &query_entity_keys));
        let mut entity_df_cache: HashMap<String, usize> = HashMap::new();
        let now = now_ms();
        let mut pending: Vec<(Candidate, f64, bool, Option<f64>, bool)> = Vec::new();
        let mut top_cosine = f64::MIN;
        for cand in candidates.into_values() {
            let key = (cand.kind.clone(), cand.id.clone());
            // Doc-side UNK/script guard: a document the local vocab
            // cannot represent, or in a different script than the
            // query, contributes no cosine (admission, bonus, or the
            // drop-off top). Lexical evidence is unaffected. Chunk
            // texts are the embedded surface; one good chunk is enough.
            // Guard only at or above the floor, where admission or
            // bonus depends on it; below it the cosine is inert.
            let cosine = cosines.get(&key).copied().filter(|c| {
                if *c < floor {
                    return true;
                }
                let chunk_texts = cand.chunk_texts();
                let refs: Vec<&str> = chunk_texts.iter().map(|t| t.as_str()).collect();
                hybrid::doc_semantic_ok(&self.embedder, query_script, &refs)
            });
            if let Some(c) = cosine {
                if c >= floor && c > top_cosine {
                    top_cosine = c;
                }
            }

            let field_tokens: Vec<Vec<String>> = cand
                .fields
                .iter()
                .map(|(_, text)| {
                    let mut tokens = matcher::tokenize(text);
                    tokens.truncate(4_000);
                    tokens
                })
                .collect();
            let mut lexical = 0.0;
            let mut evidence: HashSet<&str> = HashSet::new();
            for ((weight, _), tokens) in cand.fields.iter().zip(field_tokens.iter()) {
                let mut tf: HashMap<&str, usize> = HashMap::new();
                for tok in tokens {
                    *tf.entry(tok.as_str()).or_insert(0) += 1;
                }
                lexical += weight
                    * matcher::bm25_field(&term_weights, &idfs, &tf, tokens.len(), avg_len);
                for (term, _) in &term_weights {
                    if tf.contains_key(term.as_str()) {
                        evidence.insert(term.as_str());
                    }
                }
            }
            let bigram = query_tokens.windows(2).any(|pair| {
                field_tokens.iter().any(|tokens| {
                    tokens
                        .windows(2)
                        .any(|w| w[0] == pair[0] && w[1] == pair[1])
                })
            });
            if bigram {
                lexical *= matcher::BIGRAM_BOOST;
            }
            // Entity: a rare identifier the query and document share.
            let doc_entity_texts: Vec<&str> =
                cand.fields.iter().map(|(_, text)| text.as_str()).collect();
            let doc_entities = matcher::doc_entities(&doc_entity_texts);
            let mut entity = false;
            for entity_key in &query_entity_keys {
                if !doc_entities.contains(entity_key) {
                    continue;
                }
                let df = *entity_df_cache.entry(entity_key.clone()).or_insert_with(|| {
                    let c = self.conn.lock().unwrap();
                    entity_df(&c, &vis, &opts, entity_key)
                });
                if matcher::entity_is_rare(df, doc_count) {
                    entity = true;
                    break;
                }
            }
            if entity {
                lexical += matcher::ENTITY_HIT_SCORE;
            }
            let trigram = matcher::TRIGRAM_WEIGHT
                * matcher::trigram_overlap(
                    &query_tokens,
                    &field_tokens.iter().map(|t| t.as_slice()).collect::<Vec<_>>(),
                );
            let raw = lexical + trigram;
            let single = if evidence.len() == 1 {
                let term = *evidence.iter().next().unwrap();
                let weight = term_weights
                    .iter()
                    .find(|(t, _)| t == term)
                    .map(|(_, w)| *w)
                    .unwrap_or(0.0);
                Some((weight, idfs.get(term).copied().unwrap_or(0.0)))
            } else {
                None
            };
            let lexical_admitted = if include_superseded {
                !evidence.is_empty() || entity
            } else {
                raw >= matcher::MIN_MATCH_SCORE
                    && matcher::lexical_gate(evidence.len(), entity, bigram, single, lexical)
            };
            pending.push((cand, raw, lexical_admitted, cosine, entity));
        }

        // Entity prior: strongest lexical docs vote for their
        // entity, vote share transfers sibling evidence to every
        // admitted doc of that entity (descriptor queries name no
        // entity, the sibling doc carrying the rare descriptor
        // words votes for the gold doc that answers). Session hint
        // adds its decayed alpha for the hinted entity. Ranking
        // only, admission untouched. Shadow mode logs, score stands.
        let canon = |e: &str, map: &HashMap<String, String>| {
            map.get(e).cloned().unwrap_or_else(|| e.to_string())
        };
        let alias_map = if self.leg_modes().1 == "active" {
            self.confirmed_alias_map(scope)
        } else {
            HashMap::new()
        };
        let mut voters: Vec<(&Candidate, f64)> = pending
            .iter()
            .filter(|(cand, raw, _, _, _)| cand.entity.is_some() && *raw > 0.0)
            .map(|(cand, raw, _, _, _)| (cand, *raw))
            .collect();
        voters.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        voters.truncate(hybrid::ENTITY_PRIOR_VOTERS);
        let votes: Vec<(String, f64)> = voters
            .iter()
            .map(|(cand, raw)| {
                (
                    canon(cand.entity.as_deref().unwrap_or_default(), &alias_map),
                    matcher::lexical_rank_score(*raw),
                )
            })
            .collect();
        let entity_shares = hybrid::entity_vote_shares(&votes);
        let hint = opts.entity_hint.as_ref().map(|(entity, turns)| {
            (canon(entity, &alias_map), hybrid::session_hint_alpha(*turns))
        });
        let prior_active = self.entity_prior_mode() == "active";
        let mut shadow_prior_hits: Vec<Value> = Vec::new();

        let mut hits: Vec<(MatchHit, bool)> = Vec::new();
        for (cand, raw, lexical_admitted, cosine, entity_hit) in pending {
            // Semantic admission: at or above the surface floor, within
            // the relative drop-off of the best in-scope cosine when it
            // has no lexical admission of its own, and (match mode) on
            // a multi-token query.
            // Drop-off bounds injection (match, any tier) and the
            // small tier; explicit standard/large recall keeps the
            // full above-floor tail the user asked to search.
            let dropoff_applies = !include_superseded || budget.tier == "small";
            let semantic_admitted = cosine
                .map(|c| {
                    c >= floor
                        && (lexical_admitted
                            || !dropoff_applies
                            || hybrid::within_dropoff(c, top_cosine))
                })
                .unwrap_or(false)
                && (include_superseded || query_tokens.len() >= 2);
            if !lexical_admitted && !semantic_admitted {
                continue;
            }
            let semantic = cosine
                .map(|c| matcher::semantic_bonus(c, floor))
                .unwrap_or(0.0);
            let age_days = ((now - cand.recorded_at).max(0) as f64) / 86_400_000.0;
            let mut score = (matcher::lexical_rank_score(raw) + semantic)
                * matcher::recency_weight(age_days)
                * matcher::usage_weight(cand.usage, cand.opened)
                * matcher::trust_weight(cand.trust)
                * matcher::confidence_weight(cand.confidence);
            if cand.status == "superseded" {
                score *= 0.85;
            }
            if cand.decay_demoted && !include_superseded {
                score *= 0.7;
            }
            if let (Some(current), Some(doc_session)) = (session, cand.session.as_deref()) {
                if current == doc_session {
                    score *= matcher::SAME_SESSION_BOOST;
                }
            }
            // Ranking feedback: bounded multiplier from retrieval
            // outcomes. Shadow mode computes and logs, score stands.
            let feedback = self.feedback_multiplier(&cand.scope, &cand.kind, &cand.id, &cand.display_kind);
            if self.leg_modes().2 == "active" {
                score *= feedback;
            } else if (feedback - 1.0).abs() > 0.001 {
                self.shadow_log("feedback", &cand.scope, &json!({
                    "memory_kind": cand.kind, "memory_id": cand.id,
                    "multiplier": feedback, "score": score,
                }));
            }
            let prior = cand.entity.as_deref().map_or(0.0, |entity| {
                let entity = canon(entity, &alias_map);
                let vote = hybrid::ENTITY_PRIOR_ALPHA
                    * entity_shares.get(&entity).copied().unwrap_or(0.0);
                let session = hint
                    .as_ref()
                    .filter(|(hinted, _)| *hinted == entity)
                    .map(|(_, alpha)| *alpha)
                    .unwrap_or(0.0);
                vote + session
            });
            if prior > 0.001 {
                if prior_active {
                    score += prior;
                } else {
                    shadow_prior_hits.push(json!({
                        "memory_kind": cand.kind, "memory_id": cand.id,
                        "entity": cand.entity, "prior": prior,
                        "score": score, "would_score": score + prior,
                    }));
                }
            }
            let leg = if entity_hit {
                "entity"
            } else if !lexical_admitted {
                "semantic"
            } else {
                "lexical"
            }
            .to_string();
            hits.push((
                MatchHit {
                    id: cand.id,
                    kind: cand.display_kind,
                    text: cand.text,
                    scope: cand.scope,
                    status: cand.status,
                    score,
                    source: cand.source,
                    session: cand.session,
                    author_id: cand.author_id,
                    cosine,
                    lexical_score: raw,
                    recorded_at: cand.recorded_at,
                    media: cand.media,
                    valid_from: cand.valid_from,
                    valid_to: cand.valid_to,
                    historical: opts.as_of.is_some(),
                    leg,
                    entity: cand.entity.clone(),
                },
                !lexical_admitted,
            ));
        }

        if !shadow_prior_hits.is_empty() {
            self.shadow_log("entity_prior", scope, &json!({
                "shares": entity_shares,
                "hint": hint.as_ref().map(|(e, a)| json!({ "entity": e, "alpha": a })),
                "would_boost": shadow_prior_hits,
            }));
        }
        // Annotate undetermined among claim hits.
        let mut claims: Vec<Claim> = hits
            .iter()
            .map(|(h, _)| h)
            .filter(|h| !h.kind.starts_with("note:") && h.kind != "episode")
            .filter_map(|h| {
                self.claims_where("WHERE id=?1", params![h.id])
                    .into_iter()
                    .next()
            })
            .collect();
        self.annotate_undetermined(&mut claims);
        let undetermined: HashSet<String> = claims
            .into_iter()
            .filter(|c| c.status == "undetermined")
            .map(|c| c.id)
            .collect();
        for (hit, _) in hits.iter_mut() {
            if undetermined.contains(&hit.id) {
                hit.status = "undetermined".to_string();
            }
        }
        hits.sort_by(|a, b| {
            b.0.score
                .partial_cmp(&a.0.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.0.recorded_at.cmp(&a.0.recorded_at))
                .then(a.0.id.cmp(&b.0.id))
        });
        // Small-tier semantic-only cap, before truncation so lexical
        // hits refill the slots. Strong cosines are exempt. Every hit
        // here is already scope-filtered, so the cap cannot be filled
        // or displaced by out-of-scope rows.
        if budget.tier == "small" {
            let mut kept_semantic_only = 0usize;
            hits.retain(|(hit, semantic_only)| {
                if !semantic_only {
                    return true;
                }
                let cosine = hit.cosine.unwrap_or(0.0);
                if hybrid::semantic_only_cap_allows(kept_semantic_only, cosine) {
                    if cosine < STRONG_COSINE {
                        kept_semantic_only += 1;
                    }
                    true
                } else {
                    false
                }
            });
        }
        // Context linker: one hop from top-3 direct seeds. Edge hits
        // score below the weakest direct hit, so they fill budget and
        // never displace direct evidence. Shadow mode logs and
        // reports them without touching injection.
        {
            let direct_ids: HashSet<String> = hits.iter().map(|(h, _)| h.id.clone()).collect();
            let weakest_direct = hits.last().map(|(h, _)| h.score).unwrap_or(0.0);
            let seeds: Vec<(String, String, String, f64)> = hits
                .iter()
                .take(3)
                .map(|(h, _)| {
                    let kind = if h.kind.starts_with("note:") {
                        "note"
                    } else if h.kind == "episode" {
                        "episode"
                    } else {
                        "claim"
                    };
                    (kind.to_string(), h.id.clone(), h.scope.clone(), h.score)
                })
                .collect();
            let mut edge_hits: Vec<MatchHit> = Vec::new();
            if !seeds.is_empty() {
                let neighbours: Vec<(String, String, String, f64, String)> = {
                    let c = self.conn.lock().unwrap();
                    let ph = placeholders(&vis);
                    let mut out = Vec::new();
                    for (kind, id, _scope, seed_score) in &seeds {
                        let sql = format!(
                            "SELECT to_kind, to_id, scope, weight, edge_type FROM memory_edges
                             WHERE scope IN ({ph}) AND from_kind=? AND from_id=?
                             ORDER BY weight DESC LIMIT 8"
                        );
                        let mut args: Vec<&dyn rusqlite::ToSql> =
                            vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
                        args.push(kind);
                        args.push(id);
                        if let Ok(mut stmt) = c.prepare(&sql) {
                            if let Ok(rows) = stmt.query_map(args.as_slice(), |r| {
                                Ok((
                                    r.get::<_, String>(0)?,
                                    r.get::<_, String>(1)?,
                                    r.get::<_, String>(2)?,
                                    r.get::<_, f64>(3)?,
                                    r.get::<_, String>(4)?,
                                ))
                            }) {
                                for (tk, tid, sc, w, et) in rows.filter_map(|r| r.ok()) {
                                    if !direct_ids.contains(&tid) {
                                        out.push((tk, tid, sc, (*seed_score * 0.5 * w.min(1.5)).min(weakest_direct * 0.99), et));
                                    }
                                }
                            }
                        }
                    }
                    out
                };
                let mut seen_edge: HashSet<String> = HashSet::new();
                let c = self.conn.lock().unwrap();
                for (tk, tid, _sc, score, _et) in neighbours {
                    if !seen_edge.insert(tid.clone()) {
                        continue;
                    }
                    // Neighbour rechecked for scope and status/window
                    // in SQL; superseded neighbours only in archive
                    // or as-of recall, forgotten never.
                    if let Some(cand) = fetch_candidate(&c, &vis, &opts, &tk, &tid) {
                        if cand.status == "forgotten" {
                            continue;
                        }
                        edge_hits.push(MatchHit {
                            id: cand.id,
                            kind: cand.display_kind,
                            text: cand.text,
                            scope: cand.scope,
                            status: cand.status,
                            score,
                            source: cand.source,
                            session: cand.session,
                            author_id: cand.author_id,
                            cosine: None,
                            lexical_score: 0.0,
                            recorded_at: cand.recorded_at,
                            media: cand.media,
                            valid_from: cand.valid_from,
                            valid_to: cand.valid_to,
                            historical: opts.as_of.is_some(),
                            leg: "edge".to_string(),
                            entity: cand.entity.clone(),
                        });
                    }
                }
            }
            if !edge_hits.is_empty() {
                if self.leg_modes().0 == "active" {
                    for hit in edge_hits {
                        hits.push((hit, false));
                    }
                    hits.sort_by(|a, b| {
                        b.0.score
                            .partial_cmp(&a.0.score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(b.0.recorded_at.cmp(&a.0.recorded_at))
                            .then(a.0.id.cmp(&b.0.id))
                    });
                } else {
                    let payload: Vec<Value> = edge_hits
                        .iter()
                        .map(|h| json!({ "id": h.id, "kind": h.kind, "scope": h.scope, "score": h.score }))
                        .collect();
                    self.shadow_log("edge", scope, &json!({ "would_add": payload }));
                    *self.shadow_edge_hits.lock().unwrap() = edge_hits
                        .iter()
                        .map(|h| serde_json::to_value(h).unwrap_or(json!(null)))
                        .collect();
                }
            }
        }
        hits.truncate(limit);
        hits.into_iter().map(|(hit, _)| hit).collect()
    }

    fn bump_counters(&self, hits: &[MatchHit], column: &str) {
        let c = self.conn.lock().unwrap();
        for hit in hits {
            let table = if hit.kind.starts_with("note:") {
                "notes"
            } else if hit.kind == "episode" {
                "episodes"
            } else {
                "claims"
            };
            let _ = c.execute(
                &format!("UPDATE {table} SET {column} = {column} + 1 WHERE id = ?1"),
                params![hit.id],
            );
        }
    }

    /// Retrieval outcome log: IDs and scores only, never query text.
    fn log_retrieval(&self, hits: &[MatchHit], scope: &str, session: Option<&str>, outcome: &str) {
        let c = self.conn.lock().unwrap();
        for (rank, hit) in hits.iter().enumerate() {
            let kind = if hit.kind.starts_with("note:") {
                "note"
            } else if hit.kind == "episode" {
                "episode"
            } else {
                "claim"
            };
            let _ = c.execute(
                "INSERT INTO retrieval_events(scope, session, memory_kind, memory_id, leg, rank, score, outcome, at)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                params![hit.scope, session, kind, hit.id, hit.leg, rank as i64, hit.score, outcome, now_ms()],
            );
        }
        let _ = scope;
        drop(c);
        // Co-retrieved edges: memories injected/opened together in
        // one scope strengthen their link. Bounded pairs.
        if hits.len() >= 2 {
            let boost = if outcome == "opened" { 0.15 } else { 0.05 };
            for i in 0..hits.len().min(6) {
                for j in (i + 1)..hits.len().min(6) {
                    if hits[i].scope != hits[j].scope {
                        continue;
                    }
                    let kind_of = |h: &MatchHit| {
                        if h.kind.starts_with("note:") { "note" } else if h.kind == "episode" { "episode" } else { "claim" }
                    };
                    self.upsert_edge(
                        &hits[i].scope,
                        kind_of(&hits[i]), &hits[i].id,
                        kind_of(&hits[j]), &hits[j].id,
                        "co_retrieved", boost,
                    );
                }
            }
        }
    }

    fn take_shadow_edge_hits(&self) -> Vec<Value> {
        std::mem::take(&mut *self.shadow_edge_hits.lock().unwrap())
    }

    fn upsert_edge(&self, scope: &str, fk: &str, fid: &str, tk: &str, tid: &str, edge_type: &str, weight: f64) {
        if fid == tid && fk == tk {
            return;
        }
        let now = now_ms();
        let c = self.conn.lock().unwrap();
        for (a_k, a_id, b_k, b_id) in [(fk, fid, tk, tid), (tk, tid, fk, fid)] {
            let _ = c.execute(
                "INSERT INTO memory_edges(scope, from_kind, from_id, to_kind, to_id, edge_type, weight, hits, first_seen_at, last_seen_at)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,1,?8,?8)
                 ON CONFLICT(scope, from_kind, from_id, to_kind, to_id, edge_type) DO UPDATE SET
                   weight = MIN(2.0, weight + ?7), hits = hits + 1, last_seen_at = ?8",
                params![scope, a_k, a_id, b_k, b_id, edge_type, weight, now],
            );
        }
    }

    fn set_edge(&self, scope: &str, fk: &str, fid: &str, tk: &str, tid: &str, edge_type: &str, weight: f64) {
        if fid == tid && fk == tk {
            return;
        }
        let now = now_ms();
        let c = self.conn.lock().unwrap();
        for (a_k, a_id, b_k, b_id) in [(fk, fid, tk, tid), (tk, tid, fk, fid)] {
            let _ = c.execute(
                "INSERT INTO memory_edges(scope, from_kind, from_id, to_kind, to_id, edge_type, weight, hits, first_seen_at, last_seen_at)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,1,?8,?8)
                 ON CONFLICT(scope, from_kind, from_id, to_kind, to_id, edge_type) DO UPDATE SET
                   weight = MAX(weight, ?7), last_seen_at = ?8",
                params![scope, a_k, a_id, b_k, b_id, edge_type, weight, now],
            );
        }
    }

    /// Bounded feedback multiplier in [0.85, 1.15]. Corrected is a
    /// strong negative, opened/cited positive, repeated injection
    /// without opening a weak negative. Constraints, rules, and
    /// corrections are exempt from demotion.
    fn feedback_multiplier(&self, scope: &str, kind: &str, id: &str, display_kind: &str) -> f64 {
        let (injected, opened, cited, corrected): (i64, i64, i64, i64) = {
            let c = self.conn.lock().unwrap();
            c.query_row(
                "SELECT
                   SUM(outcome='injected'), SUM(outcome='opened'),
                   SUM(outcome='cited'), SUM(outcome='corrected')
                 FROM retrieval_events WHERE scope=?1 AND memory_kind=?2 AND memory_id=?3",
                params![scope, kind, id],
                |r| {
                    Ok((
                        r.get::<_, Option<i64>>(0)?.unwrap_or(0),
                        r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                        r.get::<_, Option<i64>>(2)?.unwrap_or(0),
                        r.get::<_, Option<i64>>(3)?.unwrap_or(0),
                    ))
                },
            )
            .unwrap_or((0, 0, 0, 0))
        };
        let mut mult = 1.0
            + 0.03 * (opened + cited).min(5) as f64
            - 0.10 * corrected.min(2) as f64;
        let ignored = (injected - opened - cited).max(0);
        if ignored >= 5 {
            mult -= 0.02 * ((ignored / 5).min(3)) as f64;
        }
        let mult = mult.clamp(0.85, 1.15);
        if matches!(display_kind, "constraint" | "rule" | "correction") && mult < 1.0 {
            1.0
        } else {
            mult
        }
    }

    /// Record a retrieval outcome from the harness: cited, opened,
    /// or corrected. Scope-checked against the stored memory.
    pub fn feedback(&self, scope: &str, memory_id: &str, outcome: &str, session: Option<&str>) -> Value {
        let outcome = match outcome {
            "cited" | "opened" | "corrected" => outcome,
            _ => return json!({ "ok": false, "error": "outcome must be cited, opened, or corrected" }),
        };
        let vis = visible_scopes(scope);
        let found: Option<(String, String)> = {
            let c = self.conn.lock().unwrap();
            let ph = placeholders(&vis);
            let mut out = None;
            for (kind, table) in [("claim", "claims"), ("note", "notes"), ("episode", "episodes")] {
                let sql = format!("SELECT scope FROM {table} WHERE id=? AND scope IN ({ph})");
                let mut args: Vec<&dyn rusqlite::ToSql> = vec![&memory_id];
                for v in &vis { args.push(v); }
                if let Ok(sc) = c.query_row(&sql, args.as_slice(), |r| r.get::<_, String>(0)) {
                    out = Some((kind.to_string(), sc));
                    break;
                }
            }
            out
        };
        let Some((kind, mem_scope)) = found else {
            return json!({ "ok": false, "error": "memory not found in visible scopes" });
        };
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "INSERT INTO retrieval_events(scope, session, memory_kind, memory_id, leg, rank, score, outcome, at)
                 VALUES(?1,?2,?3,?4,'feedback',0,0,?5,?6)",
                params![mem_scope, session, kind, memory_id, outcome, now_ms()],
            );
        }
        if outcome == "corrected" && kind == "claim" {
            self.set_claim_flag(memory_id, "contradiction", true);
        }
        json!({ "ok": true, "memory_kind": kind, "memory_id": memory_id, "outcome": outcome })
    }

    // ── vectors ─────────────────────────────────────────────────────

    /// Embed and store int8 chunk vectors for one document, replacing
    /// any previous vectors for it. Embedding happens outside the lock;
    /// embedder failure leaves the row lexical-only until backfill.
    fn index_doc(&self, kind: &str, id: &str, chunk_texts: &[String]) {
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for text in chunk_texts {
            if let Ok(v) = self.embedder.embed(text) {
                vectors.push(v.iter().map(|x| *x as f32).collect());
            }
        }
        if !vectors.is_empty() {
            self.store_vectors(kind, id, &vectors);
        }
    }

    fn store_vectors(&self, kind: &str, id: &str, vectors: &[Vec<f32>]) {
        let model = self.embedder.model_id();
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "DELETE FROM engine_vectors WHERE kind=?1 AND id=?2 AND model=?3",
            params![kind, id, model],
        );
        for (chunk, vector) in vectors.iter().enumerate() {
            let (q, scale) = quantize_i8(vector);
            let mut blob = Vec::with_capacity(4 + q.len());
            blob.extend_from_slice(&scale.to_le_bytes());
            blob.extend(q.iter().map(|v| *v as u8));
            let _ = c.execute(
                "INSERT OR REPLACE INTO engine_vectors(kind,id,chunk,model,dims,vector)
                 VALUES(?1,?2,?3,?4,?5,?6)",
                params![kind, id, chunk as i64, model, vector.len() as i64, blob],
            );
        }
    }

    /// Backfill missing vectors across all scopes (maintenance, no
    /// ranking): bounded, newest first. Returns rows embedded.
    fn backfill_vectors(&self, cap: usize) -> usize {
        let model = self.embedder.model_id();
        let missing = {
            let c = self.conn.lock().unwrap();
            // All scopes: pass every scope present by querying without a
            // scope filter through a sentinel visible list built from
            // the tables themselves.
            let mut scopes: Vec<String> = Vec::new();
            if let Ok(mut stmt) = c.prepare(
                "SELECT DISTINCT scope FROM claims
                 UNION SELECT DISTINCT scope FROM notes
                 UNION SELECT DISTINCT scope FROM episodes",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    scopes = rows.filter_map(|r| r.ok()).collect();
                }
            }
            if scopes.is_empty() {
                return 0;
            }
            missing_vector_candidates(&c, &scopes, &SearchOpts { include_superseded: true, ..Default::default() }, &model, cap)
        };
        let mut done = 0;
        for cand in missing {
            let before = cand.chunk_texts();
            self.index_doc(&cand.kind, &cand.id, &before);
            done += 1;
        }
        done
    }

    // ── episodes ────────────────────────────────────────────────────

    /// Store an episode (session summary plus raw tail) in a scope and
    /// index it for hybrid match/recall. Episodes written through the
    /// store API land in the same table with owner scope.
    pub fn insert_episode(
        &self,
        summary: &str,
        raw: &str,
        scope: &str,
        session: Option<&str>,
        importance: f64,
        recorded_at: Option<i64>,
    ) -> String {
        let scope = normalize_scope(scope);
        let recorded_at = recorded_at.unwrap_or_else(now_ms);
        let id = fnv64(&format!(
            "episode|{scope}|{}|{recorded_at}|{}",
            session.unwrap_or_default(),
            normalize_text(summary)
        ));
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "INSERT OR REPLACE INTO episodes(id, at, summary, raw, importance, scope, session, recorded_at)
                 VALUES(?1, '', ?2, ?3, ?4, ?5, ?6, ?7)",
                params![id, summary, raw, importance.clamp(0.0, 1.0), scope, session, recorded_at],
            );
            let _ = c.execute("DELETE FROM episodes_fts WHERE id=?1", params![id]);
            let _ = c.execute(
                "INSERT INTO episodes_fts(id, summary, raw) VALUES(?1,?2,?3)",
                params![id, summary, raw],
            );
        }
        let cand = episode_candidate(
            id.clone(),
            summary.to_string(),
            raw.to_string(),
            scope,
            importance,
            0,
            0,
            recorded_at,
            String::new(),
            session.map(|s| s.to_string()),
        );
        self.index_doc("episode", &id, &cand.chunk_texts());
        id
    }

    // ── notes ───────────────────────────────────────────────────────

    pub fn upsert_note(&self, kind: &str, name: &str, scope: &str, body: &str, source: &str) -> String {
        let scope = normalize_scope(scope);
        let id = fnv64(&format!("note|{kind}|{name}|{scope}"));
        let updated_at = now_ms();
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "INSERT INTO notes(id,kind,name,scope,body,source,updated_at) VALUES(?1,?2,?3,?4,?5,?6,?7)
                 ON CONFLICT(kind,name,scope) DO UPDATE SET body=?5, source=?6, updated_at=?7",
                params![id, kind, name, scope, body, source, updated_at],
            );
            let _ = c.execute("DELETE FROM notes_fts WHERE id=?1", params![id]);
            let _ = c.execute("INSERT INTO notes_fts(id,name,body) VALUES(?1,?2,?3)", params![id, name, body]);
        }
        let cand = note_candidate(
            id.clone(),
            kind.to_string(),
            name.to_string(),
            body.to_string(),
            scope,
            source.to_string(),
            0,
            0,
            updated_at,
        );
        self.index_doc("note", &id, &cand.chunk_texts());
        id
    }

    /// Generated page for a topic/person/group: note body plus claims
    /// mentioning the name, scope-filtered. Deterministic order.
    pub fn note_page(&self, kind: &str, name: &str, scope: &str) -> Value {
        let vis = visible_scopes(scope);
        let body: String = {
            let c = self.conn.lock().unwrap();
            let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!("SELECT body FROM notes WHERE kind=? AND name=? AND scope IN ({placeholders}) LIMIT 1");
            let mut args: Vec<&dyn rusqlite::ToSql> = vec![&kind, &name];
            for s in &vis {
                args.push(s);
            }
            c.query_row(&sql, args.as_slice(), |r| r.get::<_, String>(0)).unwrap_or_default()
        };
        let needle = name.to_lowercase();
        let mentions: Vec<Claim> = self
            .active_claims(scope)
            .into_iter()
            .filter(|c| c.text.to_lowercase().contains(&needle))
            .collect();
        let mut parts = vec![format!("# {name}")];
        if !body.trim().is_empty() {
            parts.push(body.trim().to_string());
        }
        if !mentions.is_empty() {
            let lines: Vec<String> = mentions.iter().map(|c| format!("- [{}] {}", c.kind, c.text)).collect();
            parts.push(format!("## Claims\n{}", lines.join("\n")));
        }
        json!({ "kind": kind, "name": name, "scope": normalize_scope(scope), "text": parts.join("\n\n"), "claims": mentions.len() })
    }

    pub fn list_notes(&self, scope: &str) -> Value {
        let vis = visible_scopes(scope);
        let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let c = self.conn.lock().unwrap();
        let sql = format!("SELECT kind, name, scope FROM notes WHERE scope IN ({placeholders}) ORDER BY kind, name");
        let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let mut out = Vec::new();
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(args.as_slice(), |r| {
                Ok(json!({ "kind": r.get::<_, String>(0)?, "name": r.get::<_, String>(1)?, "scope": r.get::<_, String>(2)? }))
            }) {
                out = rows.filter_map(|r| r.ok()).collect();
            }
        }
        json!({ "notes": out })
    }

    // ── media claims ────────────────────────────────────────────────

    /// Store a media descriptor claim plus its reference. The
    /// descriptor (caption, filename, transcript, or a description
    /// the session model wrote) is the claim text, so FTS and the
    /// Ternlight embedding index it like any claim and paraphrase
    /// retrieval finds the file by meaning. Dedupe is by
    /// (scope, content_hash): the same file re-sent in the same
    /// scope reinforces the one claim, merges new descriptor text,
    /// and fills missing reference fields. The same hash in another
    /// scope is a separate claim; scope isolation is unchanged and
    /// author attribution never widens it. A forgotten hash re-sent
    /// explicitly starts fresh: the tombstone is removed, because
    /// the arrival itself is the user presenting the file again.
    pub fn media_put(&self, input: &MediaInput) -> Result<Value, String> {
        let scope = normalize_scope(&input.scope);
        let media_kind = {
            let k = input.media_kind.trim().to_lowercase();
            if MEDIA_KINDS.contains(&k.as_str()) { k } else if k.is_empty() { "other".to_string() } else { k }
        };
        let caption = input.caption.clone().filter(|c| !c.trim().is_empty());
        let filename = input.filename.clone().filter(|c| !c.trim().is_empty());
        let descriptor = {
            let mut parts: Vec<String> = Vec::new();
            let d = input.descriptor.trim().to_string();
            if !d.is_empty() {
                parts.push(d);
            }
            if let Some(c) = &caption {
                if !parts.iter().any(|p| p.contains(c.trim())) {
                    parts.push(c.trim().to_string());
                }
            }
            if let Some(f) = &filename {
                if !parts.iter().any(|p| p.contains(f.trim())) {
                    parts.push(f.trim().to_string());
                }
            }
            parts.join(" | ")
        };
        if descriptor.is_empty() {
            return Err("media_put: descriptor, caption, or filename is required".into());
        }
        let path = input.path.clone().filter(|p| !p.trim().is_empty());
        let file_id = input.file_id.clone().filter(|p| !p.trim().is_empty());
        let mut content_hash = input.content_hash.trim().to_lowercase();
        if content_hash.is_empty() {
            // Derive a content hash from a readable local file so
            // dedupe still works when the harness did not hash it.
            match path.as_deref().and_then(hash_file_fnv) {
                Some(h) => content_hash = h,
                None => {
                    return Err(
                        "media_put: content_hash is required (or a readable local path)".into(),
                    )
                }
            }
        }
        let recorded_at = input.recorded_at.unwrap_or_else(now_ms);
        let author_id = input
            .author_id
            .clone()
            .filter(|a| !a.trim().is_empty());

        // Existing reference for this hash in this scope?
        let existing: Option<(String, String)> = {
            let c = self.conn.lock().unwrap();
            c.query_row(
                "SELECT m.claim_id, c.status FROM media_refs m JOIN claims c ON c.id = m.claim_id
                 WHERE m.scope=?1 AND m.content_hash=?2",
                params![scope, content_hash],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .ok()
        };
        if let Some((claim_id, status)) = existing {
            if status == "forgotten" {
                // Explicit re-arrival after forget: drop the
                // tombstone and insert fresh below.
                let c = self.conn.lock().unwrap();
                let _ = c.execute("DELETE FROM media_refs WHERE claim_id=?1", params![claim_id]);
                let _ = c.execute("DELETE FROM claims WHERE id=?1", params![claim_id]);
                let _ = c.execute("DELETE FROM claim_sessions WHERE claim_id=?1", params![claim_id]);
            } else {
                // Hash dedupe: reinforce, merge descriptor, fill gaps.
                let claim = self
                    .claims_where("WHERE id=?1", params![claim_id])
                    .into_iter()
                    .next()
                    .ok_or("media_put: existing claim vanished")?;
                let merged_descriptor = merge_descriptor(&claim.text, &descriptor);
                {
                    let c = self.conn.lock().unwrap();
                    let _ = c.execute(
                        "UPDATE claims SET status='active', superseded_by=NULL, text=?1,
                         reinforcement_count=reinforcement_count+1,
                         last_seen_at=MAX(last_seen_at, ?2) WHERE id=?3",
                        params![merged_descriptor, recorded_at, claim_id],
                    );
                    let _ = c.execute(
                        "UPDATE media_refs SET descriptor=?1, seen_count=seen_count+1,
                         last_seen_at=MAX(last_seen_at, ?2),
                         caption=COALESCE(caption, ?3), filename=COALESCE(filename, ?4),
                         mime_type=COALESCE(mime_type, ?5), path=COALESCE(path, ?6),
                         file_id=COALESCE(file_id, ?7), album_id=COALESCE(album_id, ?8),
                         width=COALESCE(width, ?9), height=COALESCE(height, ?10),
                         duration_ms=COALESCE(duration_ms, ?11),
                         size_bytes=COALESCE(size_bytes, ?12)
                         WHERE claim_id=?13",
                        params![
                            merged_descriptor, recorded_at, caption, filename,
                            input.mime_type, path, file_id, input.album_id,
                            input.width, input.height, input.duration_ms,
                            input.size_bytes, claim_id
                        ],
                    );
                    let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![claim_id]);
                    let _ = c.execute(
                        "INSERT INTO claims_fts(id,text) VALUES(?1,?2)",
                        params![claim_id, merged_descriptor],
                    );
                }
                if merged_descriptor != claim.text {
                    let chunks = memory_format::claim_embedding_texts("media", None, &merged_descriptor, "active");
                    self.index_doc("claim", &claim_id, &chunks);
                }
                self.record_claim_session(&claim_id, input.session.as_deref(), recorded_at);
                let claim = self
                    .claims_where("WHERE id=?1", params![claim_id])
                    .into_iter()
                    .next()
                    .unwrap_or(claim);
                let media = self.media_ref_for(&claim_id);
                return Ok(json!({
                    "claim": claim,
                    "media": media,
                    "deduped": true,
                    "outcome": { "deduped": true },
                }));
            }
        }

        let explicit_id = input.id.clone().filter(|i| !i.trim().is_empty());
        let id = explicit_id.clone().unwrap_or_else(|| fnv64(&format!("media|{scope}|{content_hash}")));
        if let Some(other) = self.claims_where("WHERE id=?1", params![id]).into_iter().next() {
            if other.scope != scope {
                return Err(format!("media_put: claim {id} already exists in another scope"));
            }
            return Err(format!("media_put: claim {id} already exists"));
        }
        let norm_hash = fnv64(&format!("media|{scope}|{content_hash}"));
        let source = if input.source.trim().is_empty() { "media".to_string() } else { input.source.clone() };
        {
            let c = self.conn.lock().unwrap();
            c.execute(
                "INSERT INTO claims(id,kind,key,text,norm_hash,scope,source,session,confidence,trust,status,supersedes,superseded_by,valid_from,recorded_at,usage,author_id,reinforcement_count,last_seen_at,curator_flags)
                 VALUES(?1,'media',NULL,?2,?3,?4,?5,?6,?7,?8,'active',NULL,NULL,NULL,?9,0,?10,1,?9,'')",
                params![
                    id, descriptor, norm_hash, scope, source, input.session,
                    if input.confidence > 0.0 { input.confidence.clamp(0.0, 1.0) } else { 0.9 },
                    input.trust, recorded_at, author_id
                ],
            )
            .map_err(|e| format!("media_put insert claim: {e}"))?;
            c.execute(
                "INSERT INTO media_refs(claim_id,media_kind,content_hash,descriptor,caption,filename,mime_type,path,file_id,album_id,scope,author_id,width,height,duration_ms,size_bytes,seen_count,created_at,last_seen_at)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,1,?17,?17)",
                params![
                    id, media_kind, content_hash, descriptor, caption, filename,
                    input.mime_type, path, file_id, input.album_id, scope, author_id,
                    input.width, input.height, input.duration_ms, input.size_bytes,
                    recorded_at
                ],
            )
            .map_err(|e| format!("media_put insert ref: {e}"))?;
            let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![id]);
            let _ = c.execute("INSERT INTO claims_fts(id,text) VALUES(?1,?2)", params![id, descriptor]);
        }
        // Descriptor embedding: chunked like notes and episodes, so a
        // long transcript is scored by its best chunk.
        let chunks = memory_format::claim_embedding_texts("media", None, &descriptor, "active");
        self.index_doc("claim", &id, &chunks);
        self.record_claim_session(&id, input.session.as_deref(), recorded_at);
        let claim = self.claims_where("WHERE id=?1", params![id]).into_iter().next();
        let media = self.media_ref_for(&id);
        Ok(json!({
            "claim": claim,
            "media": media,
            "deduped": false,
            "outcome": { "inserted": true },
        }))
    }

    // ── consolidation ───────────────────────────────────────────────

    fn content_hash(&self) -> String {
        // Hash-gate input: every input the curator reads, plus a day
        // bucket so decay is re-evaluated once a day on idle even
        // when nothing else changed. Same state, same day: no-op.
        let c = self.conn.lock().unwrap();
        // Streaming FNV: episode raw text can be large, so the hash
        // never materializes the whole corpus as one string.
        let mut hash_state: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for b in bytes {
                hash_state ^= *b as u64;
                hash_state = hash_state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        feed(format!("day:{};", now_ms() / 86_400_000).as_bytes());
        let push_rows = |sql: &str, feed: &mut dyn FnMut(&[u8])| {
            if let Ok(mut stmt) = c.prepare(sql) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    let mut row = String::new();
                    for i in 0..r.as_ref().column_count() {
                        match r.get::<_, rusqlite::types::Value>(i) {
                            Ok(rusqlite::types::Value::Text(t)) => row.push_str(&t),
                            Ok(rusqlite::types::Value::Integer(n)) => row.push_str(&n.to_string()),
                            Ok(rusqlite::types::Value::Real(f)) => row.push_str(&f.to_string()),
                            _ => {}
                        }
                        row.push(':');
                    }
                    Ok(row)
                }) {
                    for row in rows.filter_map(|r| r.ok()) {
                        feed(row.as_bytes());
                        feed(b";");
                    }
                }
            }
        };
        push_rows(
            // usage/opened are excluded: match and recall bump them
            // constantly, and the day bucket re-evaluates decay.
            "SELECT id, kind, COALESCE(key,''), status, norm_hash, scope, trust, recorded_at,
                    reinforcement_count, last_seen_at, curator_flags
             FROM claims ORDER BY id",
            &mut feed,
        );
        push_rows("SELECT claim_id, session FROM claim_sessions ORDER BY claim_id, session", &mut feed);
        push_rows("SELECT id, body FROM notes ORDER BY id", &mut feed);
        push_rows(
            "SELECT id, scope, COALESCE(session,''), recorded_at, curator_flags,
                    summary, raw FROM episodes ORDER BY id",
            &mut feed,
        );
        push_rows(
            "SELECT claim_id, content_hash, descriptor, COALESCE(path,''), COALESCE(file_id,''),
                    seen_count, last_seen_at FROM media_refs ORDER BY claim_id",
            &mut feed,
        );
        format!("{:x}", hash_state)
    }

    fn set_claim_flag(&self, claim_id: &str, flag: &str, on: bool) {
        let current: String = {
            let c = self.conn.lock().unwrap();
            c.query_row("SELECT curator_flags FROM claims WHERE id=?1", params![claim_id], |r| {
                r.get::<_, String>(0)
            })
            .unwrap_or_default()
        };
        let mut flags = parse_flags(&current);
        if on && !flags.iter().any(|f| f == flag) {
            flags.push(flag.to_string());
        }
        if !on {
            flags.retain(|f| f != flag);
        }
        flags.sort();
        flags.dedup();
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE claims SET curator_flags=?1 WHERE id=?2",
            params![flags.join(","), claim_id],
        );
    }

    fn set_episode_flag(&self, episode_id: &str, flag: &str, on: bool) {
        let current: String = {
            let c = self.conn.lock().unwrap();
            c.query_row("SELECT curator_flags FROM episodes WHERE id=?1", params![episode_id], |r| {
                r.get::<_, String>(0)
            })
            .unwrap_or_default()
        };
        let mut flags = parse_flags(&current);
        if on && !flags.iter().any(|f| f == flag) {
            flags.push(flag.to_string());
        }
        if !on {
            flags.retain(|f| f != flag);
        }
        flags.sort();
        flags.dedup();
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE episodes SET curator_flags=?1 WHERE id=?2",
            params![flags.join(","), episode_id],
        );
    }

    /// Move a merged duplicate's credit onto the keeper:
    /// reinforcement, last_seen, usage, opened, and sessions.
    fn transfer_claim_credit(&self, keeper_id: &str, loser: &Claim) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE claims SET reinforcement_count = reinforcement_count + ?1,
             last_seen_at = MAX(last_seen_at, ?2),
             usage = usage + (SELECT usage FROM claims WHERE id=?3),
             opened = opened + (SELECT opened FROM claims WHERE id=?3)
             WHERE id=?4",
            params![loser.reinforcement_count, loser.last_seen_at, loser.id, keeper_id],
        );
        let _ = c.execute(
            "INSERT OR IGNORE INTO claim_sessions(claim_id, session, first_seen_at, last_seen_at)
             SELECT ?1, session, first_seen_at, last_seen_at FROM claim_sessions WHERE claim_id=?2",
            params![keeper_id, loser.id],
        );
    }

    /// First-chunk stored vectors for one document kind, decoded
    /// from int8. Bounded by the caller through the id set.
    fn first_chunk_vectors(&self, kind: &str, ids: &HashSet<String>) -> HashMap<String, Vec<f32>> {
        let model = self.embedder.model_id();
        let c = self.conn.lock().unwrap();
        let mut out: HashMap<String, Vec<f32>> = HashMap::new();
        if let Ok(mut stmt) = c.prepare(
            "SELECT id, vector FROM engine_vectors WHERE kind=?1 AND model=?2 AND chunk=0",
        ) {
            if let Ok(rows) = stmt.query_map(params![kind, model], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            }) {
                for (id, blob) in rows.filter_map(|r| r.ok()) {
                    if !ids.contains(&id) || blob.len() < 5 {
                        continue;
                    }
                    let scale = f32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
                    out.insert(
                        id,
                        blob[4..].iter().map(|b| (*b as i8) as f32 * scale).collect(),
                    );
                }
            }
        }
        out
    }

    /// Semantic dedupe: merge near-identical unkeyed soft claims in
    /// the same scope and kind. Constraints, rules, corrections, and
    /// media never merge silently; keyed claims are left to
    /// supersession and undetermined handling. The keeper is the
    /// higher-trust, more-reinforced, newer claim; losers are
    /// superseded by it with their credit transferred.
    fn curator_semantic_dedupe(&self) -> Vec<Value> {
        let eligible: Vec<Claim> = self
            .claims_where(
                "WHERE status='active' AND key IS NULL
                   AND kind IN ('preference','fact','decision')
                 ORDER BY recorded_at DESC, id ASC LIMIT 1000",
                params![],
            )
            .into_iter()
            .collect();
        if eligible.len() < 2 {
            return Vec::new();
        }
        let ids: HashSet<String> = eligible.iter().map(|c| c.id.clone()).collect();
        let vectors = self.first_chunk_vectors("claim", &ids);
        let token_sets: Vec<HashSet<String>> = eligible
            .iter()
            .map(|c| matcher::tokenize(&c.text).into_iter().collect())
            .collect();
        let digit_sets: Vec<HashSet<String>> = eligible
            .iter()
            .map(|c| {
                c.text
                    .split(|ch: char| !ch.is_ascii_digit())
                    .filter(|t| !t.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .collect();
        // Union-find over duplicate pairs, deterministic pair order.
        let mut parent: Vec<usize> = (0..eligible.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for i in 0..eligible.len() {
            for j in (i + 1)..eligible.len() {
                let (a, b) = (&eligible[i], &eligible[j]);
                if a.scope != b.scope || a.kind != b.kind {
                    continue;
                }
                if digit_sets[i] != digit_sets[j] {
                    continue;
                }
                let (Some(va), Some(vb)) = (vectors.get(&a.id), vectors.get(&b.id)) else {
                    continue;
                };
                if va.len() != vb.len() {
                    continue;
                }
                let cosine: f64 = va.iter().zip(vb.iter()).map(|(x, y)| *x as f64 * *y as f64).sum();
                let inter = token_sets[i].intersection(&token_sets[j]).count() as f64;
                let union = token_sets[i].union(&token_sets[j]).count() as f64;
                let jaccard = if union > 0.0 { inter / union } else { 0.0 };
                if cosine >= SEMANTIC_DEDUPE_COSINE && jaccard >= SEMANTIC_DEDUPE_JACCARD {
                    let (ra, rb) = (find(&mut parent, i), find(&mut parent, j));
                    if ra != rb {
                        parent[rb.max(ra)] = rb.min(ra);
                    }
                }
            }
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..eligible.len() {
            let root = find(&mut parent, i);
            groups.entry(root).or_default().push(i);
        }
        let mut merged: Vec<Value> = Vec::new();
        let mut group_list: Vec<Vec<usize>> =
            groups.into_values().filter(|g| g.len() > 1).collect();
        group_list.sort_by_key(|g| eligible[g[0]].id.clone());
        for group in group_list {
            let keeper_idx = *group
                .iter()
                .max_by(|&&x, &&y| {
                    let (a, b) = (&eligible[x], &eligible[y]);
                    a.trust
                        .cmp(&b.trust)
                        .then(a.reinforcement_count.cmp(&b.reinforcement_count))
                        .then(a.last_seen_at.cmp(&b.last_seen_at))
                        .then(a.recorded_at.cmp(&b.recorded_at))
                        .then(b.id.cmp(&a.id))
                })
                .unwrap();
            let keeper = eligible[keeper_idx].clone();
            for &idx in &group {
                if idx == keeper_idx {
                    continue;
                }
                let loser = eligible[idx].clone();
                self.transfer_claim_credit(&keeper.id, &loser);
                self.mark_superseded(&loser.id, &keeper.id);
                merged.push(json!({
                    "keeper": keeper.id,
                    "merged": loser.id,
                    "scope": keeper.scope,
                    "kind": keeper.kind,
                }));
            }
        }
        merged
    }

    /// Contradiction flagging: same-key active claims whose maximal
    /// versions conflict are flagged and reported undetermined. The
    /// curator never picks a winner; bond and match already render
    /// these as undetermined through annotate_undetermined.
    fn curator_contradictions(&self) -> Vec<Value> {
        let keyed = self.claims_where(
            "WHERE status='active' AND key IS NOT NULL ORDER BY scope, key, id",
            params![],
        );
        let mut groups: HashMap<(String, String), Vec<Claim>> = HashMap::new();
        for cl in keyed {
            groups
                .entry((cl.scope.clone(), cl.key.clone().unwrap_or_default()))
                .or_default()
                .push(cl);
        }
        let mut keys: Vec<(String, String)> = groups.keys().cloned().collect();
        keys.sort();
        let mut out: Vec<Value> = Vec::new();
        for (scope, key) in keys {
            let group = &groups[&(scope.clone(), key.clone())];
            let maximal: Vec<&Claim> = group
                .iter()
                .filter(|v| !group.iter().any(|o| dominates(o, v)))
                .collect();
            let conflict = maximal.len() > 1
                && maximal
                    .iter()
                    .any(|v| normalize_text(&v.text) != normalize_text(&maximal[0].text));
            for cl in group {
                let flagged = conflict && maximal.iter().any(|m| m.id == cl.id);
                self.set_claim_flag(&cl.id, "contradiction", flagged);
            }
            if conflict {
                out.push(json!({
                    "scope": scope,
                    "key": key,
                    "status": "undetermined",
                    "claim_ids": maximal.iter().map(|c| c.id.clone()).collect::<Vec<_>>(),
                    "values": maximal.iter().map(|c| c.text.clone()).collect::<Vec<_>>(),
                }));
            }
        }
        out
    }

    /// Recurrence promotion flags: claims restated across 3 or more
    /// distinct sessions, and episodes recurring (near-identical
    /// content) across 3 or more distinct sessions in one scope.
    /// Flags only; the curator writes no claims of its own, so a
    /// human or the next session model decides promotion.
    fn curator_promotion_flags(&self) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::new();
        // Claims by distinct session count.
        let session_counts: HashMap<String, i64> = {
            let c = self.conn.lock().unwrap();
            let mut map = HashMap::new();
            if let Ok(mut stmt) =
                c.prepare("SELECT claim_id, COUNT(DISTINCT session) FROM claim_sessions GROUP BY claim_id")
            {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                }) {
                    for (id, n) in rows.filter_map(|r| r.ok()) {
                        map.insert(id, n);
                    }
                }
            }
            map
        };
        let active = self.claims_where("WHERE status='active' ORDER BY id", params![]);
        for cl in &active {
            let sessions = session_counts.get(&cl.id).copied().unwrap_or(0);
            let flagged = sessions >= PROMOTION_SESSIONS;
            self.set_claim_flag(&cl.id, "promotion_candidate", flagged);
            if flagged {
                out.push(json!({
                    "kind": "claim",
                    "id": cl.id,
                    "scope": cl.scope,
                    "claim_kind": cl.kind,
                    "sessions": sessions,
                    "reinforcement_count": cl.reinforcement_count,
                    "text": cap_chars(&cl.text, 200),
                }));
            }
        }
        // Episodes recurring across sessions, grouped within scope.
        #[derive(Clone)]
        struct Ep {
            id: String,
            scope: String,
            session: Option<String>,
            summary: String,
            raw: String,
        }
        let episodes: Vec<Ep> = {
            let c = self.conn.lock().unwrap();
            let mut rows_out = Vec::new();
            if let Ok(mut stmt) = c.prepare(
                "SELECT id, scope, session, summary, raw FROM episodes
                 ORDER BY recorded_at DESC, id ASC LIMIT 500",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok(Ep {
                        id: r.get(0)?,
                        scope: r.get(1)?,
                        session: r.get(2)?,
                        summary: r.get(3)?,
                        raw: r.get(4)?,
                    })
                }) {
                    rows_out = rows.filter_map(|r| r.ok()).collect();
                }
            }
            rows_out
        };
        let ep_ids: HashSet<String> = episodes.iter().map(|e| e.id.clone()).collect();
        let vectors = self.first_chunk_vectors("episode", &ep_ids);
        let mut parent: Vec<usize> = (0..episodes.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for i in 0..episodes.len() {
            for j in (i + 1)..episodes.len() {
                let (a, b) = (&episodes[i], &episodes[j]);
                if a.scope != b.scope {
                    continue;
                }
                let same_summary = !a.summary.trim().is_empty()
                    && normalize_text(&a.summary) == normalize_text(&b.summary);
                let cosine = match (vectors.get(&a.id), vectors.get(&b.id)) {
                    (Some(va), Some(vb)) if va.len() == vb.len() => {
                        va.iter().zip(vb.iter()).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>()
                    }
                    _ => 0.0,
                };
                if same_summary || cosine >= SEMANTIC_DEDUPE_COSINE {
                    let (ra, rb) = (find(&mut parent, i), find(&mut parent, j));
                    if ra != rb {
                        parent[rb.max(ra)] = rb.min(ra);
                    }
                }
            }
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..episodes.len() {
            let root = find(&mut parent, i);
            groups.entry(root).or_default().push(i);
        }
        let mut flagged_episodes: HashSet<String> = HashSet::new();
        let mut group_list: Vec<Vec<usize>> = groups.into_values().collect();
        group_list.sort_by_key(|g| episodes[g[0]].id.clone());
        for group in group_list {
            let sessions: HashSet<&str> = group
                .iter()
                .filter_map(|&i| episodes[i].session.as_deref())
                .filter(|s| !s.is_empty())
                .collect();
            if sessions.len() as i64 >= PROMOTION_SESSIONS {
                let first = &episodes[group[0]];
                let snippet = if first.summary.trim().is_empty() {
                    cap_chars(&first.raw, 200)
                } else {
                    cap_chars(&first.summary, 200)
                };
                for &i in &group {
                    flagged_episodes.insert(episodes[i].id.clone());
                }
                out.push(json!({
                    "kind": "episode",
                    "episode_ids": group.iter().map(|&i| episodes[i].id.clone()).collect::<Vec<_>>(),
                    "scope": first.scope,
                    "sessions": sessions.len(),
                    "text": snippet,
                }));
            }
        }
        for ep in &episodes {
            self.set_episode_flag(&ep.id, "promotion_candidate", flagged_episodes.contains(&ep.id));
        }
        out
    }

    /// Decay demotion: cold soft claims (not seen for 90+ days,
    /// never opened, never reinforced) are flagged decay_demoted,
    /// which sinks them in bond order and match ranking. Constraints
    /// and profile claims never decay; rules, corrections, and media
    /// are exempt too. Demotion is not deletion: explicit recall is
    /// unaffected, and reinforcement or an open clears it next run.
    fn curator_decay(&self) -> (Vec<String>, usize) {
        let now = now_ms();
        let cold_before = now - DECAY_COLD_DAYS * 86_400_000;
        let active = self.claims_where("WHERE status='active' ORDER BY id", params![]);
        let opened_map: HashMap<String, i64> = {
            let c = self.conn.lock().unwrap();
            let mut map = HashMap::new();
            if let Ok(mut stmt) = c.prepare("SELECT id, opened FROM claims") {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                }) {
                    for (id, n) in rows.filter_map(|r| r.ok()) {
                        map.insert(id, n);
                    }
                }
            }
            map
        };
        let mut demoted: Vec<String> = Vec::new();
        let mut cleared = 0usize;
        for cl in &active {
            let profile = cl
                .key
                .as_deref()
                .map(|k| k == "profile" || k.starts_with("profile.") || k.starts_with("user.profile"))
                .unwrap_or(false);
            let eligible = matches!(cl.kind.as_str(), "preference" | "fact" | "decision") && !profile;
            let last_seen = cl.last_seen_at.max(cl.recorded_at);
            let cold = eligible
                && last_seen < cold_before
                && cl.reinforcement_count <= 1
                && opened_map.get(&cl.id).copied().unwrap_or(0) == 0;
            let was = cl.curator_flags.iter().any(|f| f == "decay_demoted");
            if cold && !was {
                self.set_claim_flag(&cl.id, "decay_demoted", true);
            } else if !cold && was {
                self.set_claim_flag(&cl.id, "decay_demoted", false);
                cleared += 1;
            }
            if cold {
                demoted.push(cl.id.clone());
            }
        }
        (demoted, cleared)
    }

    /// Extractive episode compression: episodes whose raw text is
    /// over the cap are replaced by a verbatim extract (whole
    /// sentences from the original, selected by token centrality
    /// and position, restored to original order, capped). No model,
    /// no paraphrase: every kept sentence is a substring of the
    /// original. Deterministic for the same input.
    fn curator_compress_episodes(&self) -> (usize, usize) {
        let episodes: Vec<(String, String, String, String, Option<String>, i64)> = {
            let c = self.conn.lock().unwrap();
            let mut out = Vec::new();
            if let Ok(mut stmt) = c.prepare(
                "SELECT id, summary, raw, scope, session, recorded_at FROM episodes
                 WHERE length(raw) > ?1 ORDER BY recorded_at ASC, id ASC LIMIT 200",
            ) {
                if let Ok(rows) = stmt.query_map(params![EPISODE_RAW_CAP_CHARS as i64], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Option<String>>(4)?,
                        r.get::<_, i64>(5)?,
                    ))
                }) {
                    out = rows.filter_map(|r| r.ok()).collect();
                }
            }
            out
        };
        let mut compressed_count = 0usize;
        let mut bytes_saved = 0usize;
        for (id, summary, raw, scope, session, recorded_at) in episodes {
            let extract = extractive_compress(&raw, EPISODE_COMPRESSED_CAP_CHARS);
            if extract.len() >= raw.len() {
                continue;
            }
            bytes_saved += raw.len() - extract.len();
            {
                let c = self.conn.lock().unwrap();
                let _ = c.execute(
                    "UPDATE episodes SET raw=?1 WHERE id=?2",
                    params![extract, id],
                );
                let _ = c.execute("DELETE FROM episodes_fts WHERE id=?1", params![id]);
                let _ = c.execute(
                    "INSERT INTO episodes_fts(id, summary, raw) VALUES(?1,?2,?3)",
                    params![id, summary, extract],
                );
            }
            let cand = episode_candidate(
                id.clone(),
                summary,
                extract,
                scope,
                0.5,
                0,
                0,
                recorded_at,
                String::new(),
                session,
            );
            self.index_doc("episode", &id, &cand.chunk_texts());
            compressed_count += 1;
        }
        (compressed_count, bytes_saved)
    }

    /// Persisted curator state for hash-gated no-op reports and
    /// doctor: flags already written by the last changed run.
    fn curator_persisted_summary(&self) -> Value {
        let c = self.conn.lock().unwrap();
        let count = |sql: &str| -> i64 { c.query_row(sql, [], |r| r.get(0)).unwrap_or(0) };
        let mut promotion: Vec<Value> = Vec::new();
        if let Ok(mut stmt) = c.prepare(
            "SELECT id, scope, kind, text FROM claims
             WHERE status='active' AND curator_flags LIKE '%promotion_candidate%' ORDER BY id",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok(json!({
                    "kind": "claim",
                    "id": r.get::<_, String>(0)?,
                    "scope": r.get::<_, String>(1)?,
                    "claim_kind": r.get::<_, String>(2)?,
                    "text": cap_chars(&r.get::<_, String>(3)?, 200),
                }))
            }) {
                promotion.extend(rows.filter_map(|r| r.ok()));
            }
        }
        if let Ok(mut stmt) = c.prepare(
            "SELECT id, scope, summary FROM episodes
             WHERE curator_flags LIKE '%promotion_candidate%' ORDER BY id",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok(json!({
                    "kind": "episode",
                    "episode_ids": [r.get::<_, String>(0)?],
                    "scope": r.get::<_, String>(1)?,
                    "text": cap_chars(&r.get::<_, String>(2)?, 200),
                }))
            }) {
                promotion.extend(rows.filter_map(|r| r.ok()));
            }
        }
        json!({
            "contradictions": count("SELECT COUNT(*) FROM claims WHERE status='active' AND curator_flags LIKE '%contradiction%'"),
            "decay_demoted": count("SELECT COUNT(*) FROM claims WHERE status='active' AND curator_flags LIKE '%decay_demoted%'"),
            "promotion_flags": promotion,
        })
    }

    // ── entity aliases ──────────────────────────────────────────────

    fn alias_key(raw: &str) -> String {
        raw.trim().trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
    }

    fn upsert_alias(&self, scope: &str, canonical: &str, alias: &str, status: &str, session: Option<&str>) {
        let canonical = Self::alias_key(canonical);
        let alias = Self::alias_key(alias);
        if canonical.len() < 2 || alias.len() < 2 || canonical == alias {
            return;
        }
        let now = now_ms();
        let entity_id = fnv64(&format!("entity|{scope}|{canonical}"));
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO entities(id, scope, canonical, kind, created_at, updated_at) VALUES(?1,?2,?3,'unknown',?4,?4)
             ON CONFLICT(scope, canonical) DO UPDATE SET updated_at=?4",
            params![entity_id, scope, canonical, now],
        );
        // Rejected pairs stay rejected; confirmed never downgrades.
        let _ = c.execute(
            "INSERT INTO entity_aliases(scope, alias_key, entity_id, status, evidence, first_seen_at, last_seen_at)
             VALUES(?1,?2,?3,?4,1,?5,?5)
             ON CONFLICT(scope, alias_key) DO UPDATE SET
               entity_id = CASE WHEN status='rejected' THEN entity_id ELSE ?3 END,
               status = CASE WHEN status='rejected' THEN 'rejected'
                             WHEN status='confirmed' THEN 'confirmed'
                             ELSE ?4 END,
               evidence = evidence + 1, last_seen_at = ?5",
            params![scope, alias, entity_id, status, now],
        );
        if let Some(session) = session.filter(|x| !x.trim().is_empty()) {
            let _ = c.execute(
                "INSERT OR IGNORE INTO alias_evidence(scope, alias_key, session) VALUES(?1,?2,?3)",
                params![scope, alias, session],
            );
        }
    }

    /// Explicit alias control from harness/user: confirm or reject.
    pub fn alias_control(&self, scope: &str, canonical: &str, alias: &str, action: &str) -> Value {
        let scope = normalize_scope(scope);
        match action {
            "confirm" => {
                self.upsert_alias(&scope, canonical, alias, "confirmed", None);
                // upsert preserves rejected; explicit confirm overrides.
                let c = self.conn.lock().unwrap();
                let _ = c.execute(
                    "UPDATE entity_aliases SET status='confirmed' WHERE scope=?1 AND alias_key=?2",
                    params![scope, Self::alias_key(alias)],
                );
                json!({ "ok": true, "status": "confirmed", "canonical": Self::alias_key(canonical), "alias": Self::alias_key(alias), "scope": scope })
            }
            "reject" => {
                self.upsert_alias(&scope, canonical, alias, "candidate", None);
                let c = self.conn.lock().unwrap();
                let _ = c.execute(
                    "UPDATE entity_aliases SET status='rejected' WHERE scope=?1 AND alias_key=?2",
                    params![scope, Self::alias_key(alias)],
                );
                json!({ "ok": true, "status": "rejected", "canonical": Self::alias_key(canonical), "alias": Self::alias_key(alias), "scope": scope })
            }
            _ => json!({ "ok": false, "error": "action must be confirm or reject" }),
        }
    }

    /// Confirmed alias to canonical map, visible scopes only.
    /// Used to canonicalize entity prior votes and session hints
    /// when alias mode is active.
    fn confirmed_alias_map(&self, scope: &str) -> HashMap<String, String> {
        let vis = visible_scopes(scope);
        let ph = placeholders(&vis);
        let c = self.conn.lock().unwrap();
        let sql = format!(
            "SELECT a.alias_key, e.canonical FROM entity_aliases a
             JOIN entities e ON e.id = a.entity_id
             WHERE a.scope IN ({ph}) AND a.status='confirmed'"
        );
        let args: Vec<&dyn rusqlite::ToSql> =
            vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
        let mut out = HashMap::new();
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(args.as_slice(), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            }) {
                for (alias, canonical) in rows.filter_map(|r| r.ok()) {
                    out.insert(alias, canonical);
                }
            }
        }
        out
    }

    /// Confirmed-alias expansion for query entity keys, visible
    /// scopes only. Shadow mode logs what would expand, returns
    /// nothing, so injection is unchanged until the precision gate.
    fn alias_expansions(&self, scope: &str, keys: &[String]) -> Vec<String> {
        if keys.is_empty() {
            return Vec::new();
        }
        let vis = visible_scopes(scope);
        let ph = placeholders(&vis);
        let rows: Vec<(String, String)> = {
            let c = self.conn.lock().unwrap();
            let sql = format!(
                "SELECT a.alias_key, e.canonical FROM entity_aliases a
                 JOIN entities e ON e.id = a.entity_id
                 WHERE a.scope IN ({ph}) AND a.status='confirmed'"
            );
            let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
            let mut out = Vec::new();
            if let Ok(mut stmt) = c.prepare(&sql) {
                if let Ok(r) = stmt.query_map(args.as_slice(), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                }) {
                    out = r.filter_map(|x| x.ok()).collect();
                }
            }
            out
        };
        let key_set: HashSet<&str> = keys.iter().map(|k| k.as_str()).collect();
        let mut expanded: Vec<String> = Vec::new();
        for (alias, canonical) in rows {
            if key_set.contains(alias.as_str()) && !expanded.contains(&canonical) {
                expanded.push(canonical.clone());
            }
            if key_set.contains(canonical.as_str()) && !expanded.contains(&alias) {
                expanded.push(alias);
            }
        }
        if expanded.is_empty() {
            return Vec::new();
        }
        if self.leg_modes().1 == "active" {
            expanded
        } else {
            self.shadow_log("alias", scope, &json!({ "would_expand": expanded }));
            Vec::new()
        }
    }

    /// Deterministic alias curation: explicit "also known as" claims
    /// confirm; near-identical entity keys co-occurring across
    /// sessions become candidates, promoted at 3+ sessions with no
    /// conflicting confirmed alias. No fuzzy person merge on sight.
    fn curator_aliases(&self) -> Value {
        let claims = self.claims_where("WHERE status='active' ORDER BY id LIMIT 2000", params![]);
        let mut confirmed = 0usize;
        // Explicit statements.
        for cl in &claims {
            let lower = cl.text.to_lowercase();
            for marker in ["also known as", "a.k.a.", " aka "] {
                if let Some(pos) = lower.find(marker) {
                    let before: Vec<&str> = cl.text[..pos].split_whitespace().collect();
                    let after: Vec<&str> = cl.text[pos + marker.len()..].split_whitespace().collect();
                    if let (Some(canon), Some(alias)) = (before.last(), after.first()) {
                        self.upsert_alias(&cl.scope, canon, alias, "confirmed", cl.session.as_deref());
                        confirmed += 1;
                    }
                }
            }
        }
        // Candidate pairs: entity keys per scope with session evidence.
        let mut key_sessions: HashMap<(String, String), HashSet<String>> = HashMap::new();
        let mut key_claims: HashMap<(String, String), usize> = HashMap::new();
        for cl in &claims {
            for key in matcher::doc_entities(&[cl.text.as_str()]) {
                if key.len() < 5 {
                    continue;
                }
                let pair = (cl.scope.clone(), key);
                *key_claims.entry(pair.clone()).or_insert(0) += 1;
                if let Some(session) = &cl.session {
                    key_sessions.entry(pair).or_default().insert(session.clone());
                }
            }
        }
        let mut keys: Vec<(String, String)> = key_claims.keys().cloned().collect();
        keys.sort();
        fn edit_distance(a: &str, b: &str) -> usize {
            let a: Vec<char> = a.chars().collect();
            let b: Vec<char> = b.chars().collect();
            let mut prev: Vec<usize> = (0..=b.len()).collect();
            for i in 1..=a.len() {
                let mut cur = vec![i];
                for j in 1..=b.len() {
                    cur.push((prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1])));
                }
                prev = cur;
            }
            prev[b.len()]
        }
        let mut candidates = 0usize;
        let mut promoted = 0usize;
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                let (scope_a, a) = &keys[i];
                let (scope_b, b) = &keys[j];
                if scope_a != scope_b {
                    continue;
                }
                let near = (a.starts_with(b.as_str()) || b.starts_with(a.as_str()))
                    && a.len().abs_diff(b.len()) <= 3
                    || edit_distance(a, b) <= 2;
                if !near {
                    continue;
                }
                let (canonical, alias) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                let sessions: HashSet<String> = key_sessions
                    .get(&(scope_a.clone(), alias.clone()))
                    .cloned()
                    .unwrap_or_default()
                    .union(
                        &key_sessions
                            .get(&(scope_a.clone(), canonical.clone()))
                            .cloned()
                            .unwrap_or_default(),
                    )
                    .cloned()
                    .collect();
                // Conflict: alias already confirmed to another entity.
                let conflict: bool = {
                    let c = self.conn.lock().unwrap();
                    c.query_row(
                        "SELECT COUNT(*) FROM entity_aliases a JOIN entities e ON e.id=a.entity_id
                         WHERE a.scope=?1 AND a.alias_key=?2 AND a.status='confirmed' AND e.canonical<>?3",
                        params![scope_a, alias, canonical],
                        |r| r.get::<_, i64>(0),
                    )
                    .unwrap_or(0)
                        > 0
                };
                if conflict {
                    continue;
                }
                let status = if sessions.len() >= 3 { "confirmed" } else { "candidate" };
                for session in &sessions {
                    self.upsert_alias(scope_a, canonical, alias, status, Some(session));
                }
                if sessions.is_empty() {
                    self.upsert_alias(scope_a, canonical, alias, status, None);
                }
                if status == "confirmed" {
                    promoted += 1;
                } else {
                    candidates += 1;
                }
            }
        }
        json!({ "explicit_confirmed": confirmed, "candidates": candidates, "promoted": promoted })
    }

    // ── context linker edges ────────────────────────────────────────

    /// Build deterministic edges in consolidate: supersedes,
    /// same_key, co_session (degree-capped), co_entity (rare keys).
    /// Then decay co_retrieved, prune orphans and excess degree.
    /// Edges never join scopes: every row carries one scope and both
    /// endpoints live in it (shared endpoints carry shared scope).
    fn curator_edges(&self) -> Value {
        let claims = self.claims_where(
            "WHERE status IN ('active','superseded') ORDER BY recorded_at DESC, id ASC LIMIT 2000",
            params![],
        );
        let mut built = 0usize;
        // supersedes + same_key
        let mut by_key: HashMap<(String, String), Vec<&Claim>> = HashMap::new();
        for cl in &claims {
            if let Some(links) = &cl.supersedes {
                for old in links.split(',').filter(|x| !x.is_empty()) {
                    self.set_edge(&cl.scope, "claim", &cl.id, "claim", old, "supersedes", 1.0);
                    built += 1;
                }
            }
            if let Some(key) = &cl.key {
                by_key.entry((cl.scope.clone(), key.clone())).or_default().push(cl);
            }
        }
        for group in by_key.values() {
            for i in 0..group.len().min(9) {
                for j in (i + 1)..group.len().min(9) {
                    self.set_edge(&group[i].scope, "claim", &group[i].id, "claim", &group[j].id, "same_key", 0.9);
                    built += 1;
                }
            }
        }
        // co_session: pair each claim with the session's
        // highest-confidence claims, max degree 8 per claim.
        let session_claims: Vec<(String, String, String, f64)> = {
            let c = self.conn.lock().unwrap();
            let mut out = Vec::new();
            if let Ok(mut stmt) = c.prepare(
                "SELECT cs.session, c.id, c.scope, c.confidence FROM claim_sessions cs
                 JOIN claims c ON c.id = cs.claim_id WHERE c.status='active'
                 ORDER BY cs.session, c.confidence DESC, c.id ASC LIMIT 4000",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, f64>(3)?))
                }) {
                    out = rows.filter_map(|r| r.ok()).collect();
                }
            }
            out
        };
        let mut by_session: HashMap<(String, String), Vec<String>> = HashMap::new();
        for (session, id, scope, _conf) in session_claims {
            by_session.entry((scope, session)).or_default().push(id);
        }
        for ((scope, _session), ids) in &by_session {
            let anchors: Vec<&String> = ids.iter().take(4).collect();
            for id in ids.iter().take(64) {
                for anchor in &anchors {
                    if *anchor != id {
                        self.set_edge(scope, "claim", id, "claim", anchor, "co_session", 0.6);
                        built += 1;
                    }
                }
            }
        }
        // co_entity: rare entity keys shared by active claims.
        let active: Vec<&Claim> = claims.iter().filter(|c| c.status == "active").collect();
        let mut entity_docs: HashMap<(String, String), Vec<String>> = HashMap::new();
        for cl in &active {
            for key in matcher::doc_entities(&[cl.text.as_str()]) {
                entity_docs.entry((cl.scope.clone(), key)).or_default().push(cl.id.clone());
            }
        }
        let doc_count = active.len().max(1);
        for ((scope, key), ids) in &entity_docs {
            if !matcher::entity_is_rare(ids.len(), doc_count) || ids.len() < 2 {
                continue;
            }
            let _ = key;
            for i in 0..ids.len().min(9) {
                for j in (i + 1)..ids.len().min(9) {
                    self.set_edge(scope, "claim", &ids[i], "claim", &ids[j], "co_entity", 0.8);
                    built += 1;
                }
            }
        }
        // Decay co_retrieved by age, prune orphans, cap degree.
        let now = now_ms();
        let pruned = {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "UPDATE memory_edges SET weight = weight * 0.95
                 WHERE edge_type='co_retrieved' AND last_seen_at < ?1",
                params![now - 7 * 86_400_000],
            );
            let mut n = 0usize;
            for sql in [
                "DELETE FROM memory_edges WHERE weight < 0.2",
                "DELETE FROM memory_edges WHERE from_kind='claim' AND from_id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))",
                "DELETE FROM memory_edges WHERE to_kind='claim' AND to_id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))",
                "DELETE FROM memory_edges WHERE from_kind='note' AND from_id NOT IN (SELECT id FROM notes)",
                "DELETE FROM memory_edges WHERE to_kind='note' AND to_id NOT IN (SELECT id FROM notes)",
                "DELETE FROM memory_edges WHERE from_kind='episode' AND from_id NOT IN (SELECT id FROM episodes)",
                "DELETE FROM memory_edges WHERE to_kind='episode' AND to_id NOT IN (SELECT id FROM episodes)",
            ] {
                n += c.execute(sql, []).unwrap_or(0);
            }
            // Degree cap: keep top 16 edges per node.
            n += c
                .execute(
                    "DELETE FROM memory_edges WHERE rowid IN (
                       SELECT rowid FROM (
                         SELECT rowid, ROW_NUMBER() OVER (
                           PARTITION BY scope, from_kind, from_id ORDER BY weight DESC, hits DESC
                         ) AS rn FROM memory_edges
                       ) WHERE rn > 16
                     )",
                    [],
                )
                .unwrap_or(0);
            n
        };
        let total: i64 = {
            let c = self.conn.lock().unwrap();
            c.query_row("SELECT COUNT(*) FROM memory_edges", [], |r| r.get(0)).unwrap_or(0)
        };
        json!({ "built": built, "pruned": pruned, "total": total })
    }

    /// Retrieval feedback aggregates + retention, for consolidate.
    fn curator_feedback(&self) -> Value {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "DELETE FROM retrieval_events WHERE at < ?1",
            params![now_ms() - 90 * 86_400_000],
        );
        let _ = c.execute(
            "DELETE FROM retrieval_events WHERE id NOT IN (SELECT id FROM retrieval_events ORDER BY id DESC LIMIT 20000)",
            [],
        );
        let mut legs = serde_json::Map::new();
        if let Ok(mut stmt) = c.prepare(
            "SELECT leg, outcome, COUNT(*) FROM retrieval_events GROUP BY leg, outcome ORDER BY leg, outcome",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?))
            }) {
                for (leg, outcome, n) in rows.filter_map(|r| r.ok()) {
                    legs.insert(format!("{leg}/{outcome}"), json!(n));
                }
            }
        }
        json!({
            "events": c.query_row("SELECT COUNT(*) FROM retrieval_events", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
            "legs": legs,
            "mode": self.leg_modes().2,
        })
    }

    /// Hash-gated deterministic curator, run on idle through the
    /// existing consolidate call. Unchanged content (same day) is a
    /// no-op. Otherwise: exact dedupe, semantic dedupe with
    /// reinforcement transfer, contradiction flagging, recurrence
    /// promotion flags at 3+ sessions, decay demotion of cold soft
    /// claims, extractive episode compression, and bond core
    /// regeneration. No cue words, no extra model: rules and the
    /// existing Ternlight vectors only.
    pub fn consolidate(&self) -> Value {
        // Vector maintenance first: prune orphans and stale-model rows,
        // backfill missing chunk vectors (bounded). This runs even on
        // a hash-gated no-op, because legacy rows can lack vectors
        // while claim/note content is unchanged.
        let pruned_vectors = {
            let c = self.conn.lock().unwrap();
            let model = self.embedder.model_id();
            let mut pruned = 0usize;
            for sql in [
                "DELETE FROM engine_vectors WHERE kind='claim' AND id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))",
                "DELETE FROM engine_vectors WHERE kind='note' AND id NOT IN (SELECT id FROM notes)",
                "DELETE FROM engine_vectors WHERE kind='episode' AND id NOT IN (SELECT id FROM episodes)",
                "DELETE FROM episodes_fts WHERE id NOT IN (SELECT id FROM episodes)",
            ] {
                pruned += c.execute(sql, []).unwrap_or(0);
            }
            pruned += c
                .execute("DELETE FROM engine_vectors WHERE model <> ?1", params![model])
                .unwrap_or(0);
            pruned
        };
        let backfilled = self.backfill_vectors(128);
        let hash = self.content_hash();
        let last: String = {
            let c = self.conn.lock().unwrap();
            c.query_row("SELECT value FROM engine_meta WHERE key='consolidate_hash'", [], |r| r.get::<_, String>(0))
                .unwrap_or_default()
        };
        if hash == last {
            return json!({
                "changed": false,
                "hash": hash,
                "backfilled": backfilled,
                "pruned_vectors": pruned_vectors,
                "curator": self.curator_persisted_summary(),
            });
        }
        let mut deduped = 0usize;
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute("DELETE FROM claims_fts WHERE id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))", []);
            let _ = c.execute("DELETE FROM notes_fts WHERE id NOT IN (SELECT id FROM notes)", []);
        }
        // Collapse exact active duplicates (same scope+norm_hash):
        // keep oldest, transfer reinforcement and sessions. Media
        // norm_hash carries the content hash, so different files
        // with the same descriptor never collapse.
        let dupes = self.claims_where(
            "WHERE status='active' AND (scope, norm_hash) IN (SELECT scope, norm_hash FROM claims WHERE status='active' GROUP BY scope, norm_hash HAVING COUNT(*)>1) ORDER BY recorded_at ASC, id ASC",
            params![],
        );
        let mut keepers: HashMap<String, String> = HashMap::new();
        for cl in dupes {
            let key = format!("{}|{}", cl.scope, cl.norm_hash);
            if let Some(keeper_id) = keepers.get(&key).cloned() {
                self.transfer_claim_credit(&keeper_id, &cl);
                self.mark_superseded(&cl.id, &keeper_id);
                deduped += 1;
            } else {
                keepers.insert(key, cl.id.clone());
            }
        }
        // Curator passes, in a fixed order so the result is a
        // function of the stored content, not of timing.
        let semantic_merged = self.curator_semantic_dedupe();
        let aliases = self.curator_aliases();
        let edges = self.curator_edges();
        let feedback = self.curator_feedback();
        let contradictions = self.curator_contradictions();
        let promotion_flags = self.curator_promotion_flags();
        let (decay_demoted, decay_cleared) = self.curator_decay();
        let (episodes_compressed, compression_bytes_saved) = self.curator_compress_episodes();
        // Regenerate bond cores for every scope present.
        let scopes: Vec<String> = {
            let c = self.conn.lock().unwrap();
            let mut out = Vec::new();
            if let Ok(mut stmt) = c.prepare("SELECT DISTINCT scope FROM claims UNION SELECT scope FROM bond_docs") {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    out = rows.filter_map(|r| r.ok()).collect();
                }
            }
            out
        };
        for scope in &scopes {
            let generated = self.generate_bond(scope);
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "INSERT INTO bond_docs(scope, generated_text, content_hash, updated_at) VALUES(?1,?2,?3,?4)
                 ON CONFLICT(scope) DO UPDATE SET generated_text=?2, content_hash=?3, updated_at=?4",
                params![scope, generated, hash, now_ms()],
            );
        }
        let new_hash = self.content_hash();
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute(
                "INSERT INTO engine_meta(key,value) VALUES('consolidate_hash',?1) ON CONFLICT(key) DO UPDATE SET value=?1",
                params![new_hash],
            );
        }
        json!({
            "changed": true,
            "hash": new_hash,
            "deduped": deduped,
            "scopes": scopes,
            "backfilled": backfilled,
            "pruned_vectors": pruned_vectors,
            "curator": {
                "semantic_deduped": semantic_merged.len(),
                "semantic_merges": semantic_merged,
                "contradictions": contradictions,
                "promotion_flags": promotion_flags,
                "decay_demoted": decay_demoted,
                "decay_cleared": decay_cleared,
                "episodes_compressed": episodes_compressed,
                "compression_bytes_saved": compression_bytes_saved,
                "aliases": aliases,
                "edges": edges,
                "feedback": feedback,
                "leg_modes": {
                    "edge": self.leg_modes().0,
                    "alias": self.leg_modes().1,
                    "feedback": self.leg_modes().2,
                },
            },
        })
    }

    // ── import / export ─────────────────────────────────────────────

    pub fn import_path(&self, path: &str, scope: &str) -> Result<Value, String> {
        let p = Path::new(path);
        if p.is_dir() {
            return self.import_dir(p, scope);
        }
        let content = std::fs::read_to_string(p).map_err(|e| format!("import read: {e}"))?;
        if path.ends_with(".jsonl") {
            Ok(self.import_claims_jsonl(&content, scope))
        } else if path.ends_with(".md") {
            let manual = extract_manual(&content);
            self.set_bond_manual(scope, &manual);
            Ok(json!({ "imported": "bond", "manual_tokens": estimate_tokens(&manual) }))
        } else {
            Err(format!("import: unsupported file {path} (want .jsonl, .md, or directory)"))
        }
    }

    fn import_dir(&self, dir: &Path, scope: &str) -> Result<Value, String> {
        let mut claims = 0usize;
        let mut notes = 0usize;
        let mut bond = false;
        let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let entries = std::fs::read_dir(&d).map_err(|e| format!("import dir: {e}"))?;
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                if name == "claims.jsonl" {
                    let content = std::fs::read_to_string(&path).unwrap_or_default();
                    claims += self.import_claims_jsonl(&content, scope)["inserted"].as_u64().unwrap_or(0) as usize;
                } else if name == "bond.md" {
                    let content = std::fs::read_to_string(&path).unwrap_or_default();
                    self.set_bond_manual(scope, &extract_manual(&content));
                    bond = true;
                } else if name.ends_with(".md") {
                    let parent = path.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    let kind = match parent.as_str() {
                        "people" => "person",
                        "groups" => "group",
                        _ => "topic",
                    };
                    let note_name = name.trim_end_matches(".md").replace('-', " ");
                    let body = std::fs::read_to_string(&path).unwrap_or_default();
                    self.upsert_note(kind, &note_name, scope, &body, "import");
                    notes += 1;
                }
            }
        }
        Ok(json!({ "imported": "directory", "claims": claims, "notes": notes, "bond": bond }))
    }

    pub fn import_claims_jsonl(&self, content: &str, default_scope: &str) -> Value {
        let mut inserted = 0usize;
        let mut skipped = 0usize;
        for line in content.lines().filter(|l| !l.trim().is_empty()) {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                skipped += 1;
                continue;
            };
            let text = v["text"].as_str().unwrap_or("").to_string();
            if text.is_empty() {
                skipped += 1;
                continue;
            }
            // Media claims round-trip with their reference.
            if v["kind"].as_str() == Some("media") && v["media"].is_object() {
                let m = &v["media"];
                let input = MediaInput {
                    descriptor: m["descriptor"].as_str().unwrap_or(&text).to_string(),
                    media_kind: m["media_kind"].as_str().unwrap_or("other").to_string(),
                    content_hash: m["content_hash"].as_str().unwrap_or("").to_string(),
                    caption: m["caption"].as_str().map(str::to_string),
                    filename: m["filename"].as_str().map(str::to_string),
                    mime_type: m["mime_type"].as_str().map(str::to_string),
                    path: m["path"].as_str().map(str::to_string),
                    file_id: m["file_id"].as_str().map(str::to_string),
                    album_id: m["album_id"].as_str().map(str::to_string),
                    scope: v["scope"].as_str().unwrap_or(default_scope).to_string(),
                    author_id: v["author_id"].as_str().map(str::to_string),
                    session: v["session"].as_str().map(str::to_string),
                    source: v["source"].as_str().unwrap_or("import").to_string(),
                    trust: v["trust"].as_i64().unwrap_or(0),
                    confidence: v["confidence"].as_f64().unwrap_or(0.9),
                    recorded_at: v["recorded_at"].as_i64(),
                    width: m["width"].as_i64(),
                    height: m["height"].as_i64(),
                    duration_ms: m["duration_ms"].as_i64(),
                    size_bytes: m["size_bytes"].as_i64(),
                    id: v["id"].as_str().map(str::to_string),
                };
                match self.media_put(&input) {
                    Ok(out) => {
                        if v["status"].as_str() == Some("superseded") {
                            if let Some(id) = out["claim"]["id"].as_str() {
                                self.mark_superseded(id, "import");
                            }
                        }
                        inserted += 1;
                    }
                    Err(_) => skipped += 1,
                }
                continue;
            }
            let input = ClaimInput {
                kind: v["kind"].as_str().unwrap_or("fact").to_string(),
                key: v["key"].as_str().map(|s| s.to_string()),
                text,
                scope: v["scope"].as_str().unwrap_or(default_scope).to_string(),
                source: v["source"].as_str().unwrap_or("import").to_string(),
                session: v["session"].as_str().map(|s| s.to_string()),
                confidence: v["confidence"].as_f64().unwrap_or(0.8),
                trust: v["trust"].as_i64().unwrap_or(0),
                valid_from: v["valid_from"].as_i64(),
                valid_to: v["valid_to"].as_i64(),
                recorded_at: v["recorded_at"].as_i64(),
                id: v["id"].as_str().map(|s| s.to_string()),
                // Status rides the insert itself: a retired claim
                // never passes through active, in any line order,
                // and re-importing the same file converges instead
                // of resurrecting what it retired.
                status: v["status"].as_str().map(|s| s.to_string()),
                supersedes: v["supersedes"].as_str().map(|s| s.to_string()),
                author_id: v["author_id"].as_str().map(|s| s.to_string()),
            };
            match self.insert_claim(&input) {
                Ok((_, InsertOutcome::Inserted(_))) => inserted += 1,
                Ok((_, InsertOutcome::Retired)) => inserted += 1,
                _ => skipped += 1,
            }
        }
        json!({ "inserted": inserted, "skipped": skipped })
    }

    pub fn export_path(&self, path: &str, scope: &str) -> Result<Value, String> {
        let vis = visible_scopes(scope);
        let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let claims: Vec<Claim> = {
            let c = self.conn.lock().unwrap();
            let sql = format!("SELECT {CLAIM_COLS} FROM claims WHERE scope IN ({placeholders}) ORDER BY recorded_at ASC, id ASC");
            let args: Vec<&dyn rusqlite::ToSql> = vis.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let Ok(mut stmt) = c.prepare(&sql) else { return Err("export query failed".into()) };
            stmt.query_map(args.as_slice(), row_claim)
                .map(|rows| rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        let jsonl: String = claims
            .iter()
            .map(|c| {
                let mut v = serde_json::to_value(c).unwrap_or(json!({}));
                if let Some(media) = self.media_ref_for(&c.id) {
                    v["media"] = serde_json::to_value(media).unwrap_or(json!(null));
                }
                v.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        if path.ends_with(".jsonl") {
            std::fs::write(path, format!("{jsonl}\n")).map_err(|e| format!("export write: {e}"))?;
            return Ok(json!({ "exported": "claims", "claims": claims.len(), "path": path }));
        }
        let dir = Path::new(path);
        std::fs::create_dir_all(dir.join("notes/topics")).map_err(|e| format!("export mkdir: {e}"))?;
        std::fs::create_dir_all(dir.join("notes/people")).map_err(|e| format!("export mkdir: {e}"))?;
        std::fs::create_dir_all(dir.join("notes/groups")).map_err(|e| format!("export mkdir: {e}"))?;
        std::fs::write(dir.join("claims.jsonl"), format!("{jsonl}\n")).map_err(|e| format!("export write: {e}"))?;
        let bond = self.bond(scope, "large");
        std::fs::write(dir.join("bond.md"), bond["text"].as_str().unwrap_or("")).map_err(|e| format!("export write: {e}"))?;
        let mut notes = 0usize;
        if let Some(list) = self.list_notes(scope)["notes"].as_array() {
            for note in list {
                let kind = note["kind"].as_str().unwrap_or("topic");
                let name = note["name"].as_str().unwrap_or("note");
                let sub = match kind { "person" => "people", "group" => "groups", _ => "topics" };
                let page = self.note_page(kind, name, scope);
                let file = dir.join("notes").join(sub).join(format!("{}.md", name.replace(' ', "-")));
                if std::fs::write(file, page["text"].as_str().unwrap_or("")).is_ok() {
                    notes += 1;
                }
            }
        }
        Ok(json!({ "exported": "directory", "claims": claims.len(), "notes": notes, "path": path }))
    }

    // ── stats / doctor ──────────────────────────────────────────────

    pub fn stats(&self) -> Value {
        let c = self.conn.lock().unwrap();
        let count = |sql: &str| -> i64 { c.query_row(sql, [], |r| r.get(0)).unwrap_or(0) };
        let mut by_scope = serde_json::Map::new();
        if let Ok(mut stmt) = c.prepare("SELECT scope, status, COUNT(*) FROM claims GROUP BY scope, status ORDER BY scope, status") {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?))
            }) {
                for (scope, status, n) in rows.filter_map(|r| r.ok()) {
                    by_scope.insert(format!("{scope}/{status}"), json!(n));
                }
            }
        };
        json!({
            "claims": count("SELECT COUNT(*) FROM claims"),
            "claims_active": count("SELECT COUNT(*) FROM claims WHERE status='active'"),
            "claims_by_scope_status": by_scope,
            "notes": count("SELECT COUNT(*) FROM notes"),
            "episodes": count("SELECT COUNT(*) FROM episodes"),
            "vectors": count("SELECT COUNT(*) FROM engine_vectors"),
            "vector_docs": count("SELECT COUNT(DISTINCT kind || ':' || id) FROM engine_vectors"),
            "bond_scopes": count("SELECT COUNT(*) FROM bond_docs"),
            "media": count("SELECT COUNT(*) FROM media_refs"),
            "media_active": count("SELECT COUNT(*) FROM media_refs m JOIN claims c ON c.id=m.claim_id WHERE c.status='active'"),
            "edges": count("SELECT COUNT(*) FROM memory_edges"),
            "entities": count("SELECT COUNT(*) FROM entities"),
            "aliases_confirmed": count("SELECT COUNT(*) FROM entity_aliases WHERE status='confirmed'"),
            "aliases_candidate": count("SELECT COUNT(*) FROM entity_aliases WHERE status='candidate'"),
            "retrieval_events": count("SELECT COUNT(*) FROM retrieval_events"),
            "shadow_events": count("SELECT COUNT(*) FROM shadow_events"),
            "leg_modes": { "edge": self.leg_modes().0, "alias": self.leg_modes().1, "feedback": self.leg_modes().2, "entity_prior": self.entity_prior_mode() },
            "db_path": self.path,
            "protocol": PROTOCOL_VERSION,
        })
    }

    pub fn doctor(&self) -> Value {
        let c = self.conn.lock().unwrap();
        let integrity: String = c
            .query_row("PRAGMA integrity_check", [], |r| r.get(0))
            .unwrap_or_else(|_| "unknown".to_string());
        let journal: String = c
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap_or_default();
        let fts_orphans: i64 = c
            .query_row(
                "SELECT COUNT(*) FROM claims_fts WHERE id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))",
                [],
                |r| r.get(0),
            )
            .unwrap_or(-1);
        let cache_kb: i64 = c.query_row("PRAGMA cache_size", [], |r| r.get(0)).unwrap_or(0);
        json!({
            "ok": integrity == "ok" && fts_orphans == 0,
            "integrity": integrity,
            "journal_mode": journal,
            "fts_orphans": fts_orphans,
            "cache_size": cache_kb,
            "protocol": PROTOCOL_VERSION,
            "version": env!("CARGO_PKG_VERSION"),
            "embedder": self.embedder.model_id(),
            "semantic_threshold": SEMANTIC_THRESHOLD,
            "match_semantic_threshold": MATCH_SEMANTIC_THRESHOLD,
            "short_query_semantic_threshold": hybrid::SHORT_QUERY_SEMANTIC_THRESHOLD,
            "semantic_relative_dropoff": hybrid::RELATIVE_DROPOFF,
            "semantic_only_cap_small": SEMANTIC_ONLY_CAP_SMALL,
            "semantic_strong_cosine": STRONG_COSINE,
            "semantic_unk_ratio_max": hybrid::UNK_RATIO_MAX,
            "vectors": c.query_row("SELECT COUNT(*) FROM engine_vectors", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
            "media": c.query_row("SELECT COUNT(*) FROM media_refs", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
            "curator": {
                "semantic_dedupe_cosine": SEMANTIC_DEDUPE_COSINE,
                "promotion_sessions": PROMOTION_SESSIONS,
                "decay_cold_days": DECAY_COLD_DAYS,
                "episode_raw_cap_chars": EPISODE_RAW_CAP_CHARS,
                "episode_compressed_cap_chars": EPISODE_COMPRESSED_CAP_CHARS,
                "contradiction_claims": c.query_row("SELECT COUNT(*) FROM claims WHERE status='active' AND curator_flags LIKE '%contradiction%'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "decay_demoted_claims": c.query_row("SELECT COUNT(*) FROM claims WHERE status='active' AND curator_flags LIKE '%decay_demoted%'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "promotion_candidate_claims": c.query_row("SELECT COUNT(*) FROM claims WHERE status='active' AND curator_flags LIKE '%promotion_candidate%'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "promotion_candidate_episodes": c.query_row("SELECT COUNT(*) FROM episodes WHERE curator_flags LIKE '%promotion_candidate%'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
            },
            "episodes": c.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
            "next_four": {
                "edges": c.query_row("SELECT COUNT(*) FROM memory_edges", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "aliases_confirmed": c.query_row("SELECT COUNT(*) FROM entity_aliases WHERE status='confirmed'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "aliases_candidate": c.query_row("SELECT COUNT(*) FROM entity_aliases WHERE status='candidate'", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "retrieval_events": c.query_row("SELECT COUNT(*) FROM retrieval_events", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "shadow_events": c.query_row("SELECT COUNT(*) FROM shadow_events", [], |r| r.get::<_, i64>(0)).unwrap_or(0),
                "leg_modes": { "edge": self.leg_modes().0, "alias": self.leg_modes().1, "feedback": self.leg_modes().2, "entity_prior": self.entity_prior_mode() },
            },
            "tiers": [tier_budget("small"), tier_budget("standard"), tier_budget("large")],
        })
    }
}

/// Manual bond text is everything outside the generated markers.
pub fn extract_manual(bond_md: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let mut in_generated = false;
    for line in bond_md.lines() {
        if line.contains(GENERATED_START) {
            in_generated = true;
            continue;
        }
        if line.contains(GENERATED_END) {
            in_generated = false;
            continue;
        }
        if !in_generated {
            out.push(line);
        }
    }
    out.join("\n").trim().to_string()
}

/// Merge a re-sent descriptor into the stored one: new segments are
/// appended, repeats dropped, capped so a file re-sent forever does
/// not grow the claim without bound. Deterministic.
fn merge_descriptor(existing: &str, incoming: &str) -> String {
    let mut parts: Vec<String> = existing.split(" | ").map(str::to_string).collect();
    for seg in incoming.split(" | ") {
        let seg = seg.trim();
        if !seg.is_empty() && !parts.iter().any(|p| p.trim() == seg) {
            parts.push(seg.to_string());
        }
    }
    let joined = parts.join(" | ");
    cap_chars(&joined, FIELD_TEXT_MAX_CHARS)
}

/// FNV-1a 64 over file bytes, streamed. A dedupe hash, not a
/// security hash; harnesses that already hashed the file should
/// pass their own content_hash.
fn hash_file_fnv(path: &str) -> Option<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        for b in &buf[..n] {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Some(format!("fnv1a64:{hash:016x}"))
}

/// Verbatim extractive compression: split into sentences, score by
/// token centrality within the document plus a small early-position
/// bonus, keep the best sentences that fit the cap, restore
/// original order. Every kept sentence is a substring of the input.
/// A single over-cap sentence is cut at the cap, still verbatim.
pub fn extractive_compress(raw: &str, cap: usize) -> String {
    let sentences = split_sentences(raw);
    if sentences.len() <= 1 {
        return cap_chars(raw.trim(), cap);
    }
    let mut freq: HashMap<String, usize> = HashMap::new();
    for tok in matcher::tokenize(raw) {
        *freq.entry(tok).or_insert(0) += 1;
    }
    let mut scored: Vec<(usize, f64, &str)> = sentences
        .iter()
        .enumerate()
        .map(|(i, sent)| {
            let tokens = matcher::tokenize(sent);
            // Sorted distinct tokens: float summation order must not
            // depend on hash iteration, or ties break differently
            // between runs and the extract is not deterministic.
            let mut distinct: Vec<&String> = tokens.iter().collect();
            distinct.sort();
            distinct.dedup();
            let centrality: f64 = distinct
                .iter()
                .map(|t| (*freq.get(*t).unwrap_or(&0) as f64).ln_1p())
                .sum::<f64>()
                / (tokens.len().max(1) as f64).sqrt();
            let position = if i < 3 { 0.5 } else { 0.0 };
            (i, centrality + position, sent.as_str())
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut kept: Vec<(usize, &str)> = Vec::new();
    let mut used = 0usize;
    for (i, _, sent) in scored {
        let cost = sent.chars().count() + 1;
        if used + cost > cap {
            continue;
        }
        used += cost;
        kept.push((i, sent));
    }
    if kept.is_empty() {
        return cap_chars(sentences[0].trim(), cap);
    }
    kept.sort_by_key(|(i, _)| *i);
    kept.iter().map(|(_, s)| *s).collect::<Vec<_>>().join("\n")
}

fn split_sentences(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = raw.chars().collect();
    for (i, ch) in chars.iter().enumerate() {
        current.push(*ch);
        let boundary = match ch {
            '\n' => true,
            '.' | '!' | '?' => {
                chars
                    .get(i + 1)
                    .map(|next| next.is_whitespace())
                    .unwrap_or(true)
            }
            _ => false,
        };
        if boundary {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                out.push(trimmed);
            }
            current.clear();
        }
    }
    let trimmed = current.trim().to_string();
    if !trimmed.is_empty() {
        out.push(trimmed);
    }
    out
}
