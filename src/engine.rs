// Memory engine core (Phase A): typed claims with provenance and
// supersession, privacy scopes enforced before ranking, compaction
// harvest, bond generation with manual preservation, hot delta,
// hash-gated consolidation, generated notes pages, tier budgets.
//
// Scope model (strict isolation, both directions):
//   "owner"       sees owner + shared
//   "group:<id>"  sees group:<id> + shared
//   "shared"      sees shared only
// Owner facts never enter a group context and group facts never enter
// the owner context. Every read path filters scope in SQL before any
// ranking, top-k, or budget truncation, so a high-scoring out-of-scope
// row can never displace or leak into an in-scope result.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection};
use serde::Serialize;
use serde_json::{json, Value};

use crate::embedder::Embedder;
use crate::store::fts_query;
use crate::tokens::estimate_tokens;
use crate::util::fnv64;

pub const PROTOCOL_VERSION: i64 = 1;
pub const CLAIM_KINDS: &[&str] = &["rule", "correction", "decision", "preference", "fact", "constraint"];
/// Kinds that ride the hot delta: hard claims a pinned bond snapshot
/// must not hide until the next fold.
const HARD_KINDS: &[&str] = &["rule", "correction", "decision", "constraint"];
pub const GENERATED_START: &str = "<!-- memrie:generated:start -->";
pub const GENERATED_END: &str = "<!-- memrie:generated:end -->";

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TierBudget {
    pub tier: &'static str,
    pub bond_tokens: usize,
    pub match_tokens: usize,
    pub hot_delta_tokens: usize,
    pub match_limit: usize,
    pub recall_limit: usize,
}

pub fn tier_budget(tier: &str) -> TierBudget {
    match tier {
        "small" => TierBudget { tier: "small", bond_tokens: 600, match_tokens: 400, hot_delta_tokens: 200, match_limit: 5, recall_limit: 10 },
        "large" => TierBudget { tier: "large", bond_tokens: 4000, match_tokens: 2500, hot_delta_tokens: 1000, match_limit: 20, recall_limit: 50 },
        _ => TierBudget { tier: "standard", bond_tokens: 1500, match_tokens: 1000, hot_delta_tokens: 500, match_limit: 10, recall_limit: 25 },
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
    pub recorded_at: i64,
    pub usage: i64,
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
    pub recorded_at: Option<i64>,
    pub id: Option<String>,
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
}

const CLAIM_COLS: &str = "id, kind, key, text, scope, source, session, confidence, trust, status, supersedes, superseded_by, valid_from, recorded_at, usage";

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
        recorded_at: r.get(13)?,
        usage: r.get(14)?,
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
                usage INTEGER NOT NULL DEFAULT 0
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
            );",
        )
        .map_err(|e| format!("init engine db: {e}"))?;
        Ok(Engine { conn: Mutex::new(conn), path: path.to_string() })
    }

    pub fn path(&self) -> &str {
        &self.path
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
        let norm_hash = fnv64(&format!("{}|{}|{}", kind, input.key.clone().unwrap_or_default(), normalize_text(&text)));
        let recorded_at = input.recorded_at.unwrap_or_else(now_ms);
        let id = input.id.clone().unwrap_or_else(|| {
            fnv64(&format!("claim|{scope}|{norm_hash}|{recorded_at}|{}", input.source))
        });

        // Resurrection guard + dedupe, same scope only. A forgotten or
        // superseded claim reappearing in a later compaction summary
        // must not come back; an explicit correction may revert.
        let prior = self.claims_where(
            "WHERE scope=?1 AND id IN (SELECT id FROM claims WHERE scope=?1 AND norm_hash=?2)",
            params![scope, norm_hash],
        );
        for p in &prior {
            if p.status == "active" {
                return Ok((p.clone(), InsertOutcome::Deduped));
            }
            if (p.status == "forgotten" || p.status == "superseded") && kind != "correction" {
                return Ok((p.clone(), InsertOutcome::BlockedResurrection));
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
            status: "active".to_string(),
            supersedes: None,
            superseded_by: None,
            valid_from: input.valid_from,
            recorded_at,
            usage: 0,
        };
        {
            let c = self.conn.lock().unwrap();
            c.execute(
                "INSERT OR REPLACE INTO claims(id,kind,key,text,norm_hash,scope,source,session,confidence,trust,status,supersedes,superseded_by,valid_from,recorded_at,usage)
                 VALUES(?,?,?,?,?,?,?,?,?,?,'active',NULL,NULL,?,?,0)",
                params![claim.id, claim.kind, claim.key, claim.text, norm_hash, claim.scope, claim.source, claim.session, claim.confidence, claim.trust, claim.valid_from, claim.recorded_at],
            )
            .map_err(|e| format!("insert claim: {e}"))?;
            let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![claim.id]);
            let _ = c.execute("INSERT INTO claims_fts(id,text) VALUES(?1,?2)", params![claim.id, claim.text]);
        }

        // Key supersession: a dominating claim (or explicit correction)
        // supersedes dominated same-key claims in the same scope.
        // Incomparable conflicts stay active and read as undetermined.
        let mut superseded = Vec::new();
        if let Some(key) = &claim.key {
            let others = self.claims_where(
                "WHERE scope=?1 AND key=?2 AND status='active' AND id<>?3",
                params![scope, key, claim.id],
            );
            for other in others {
                if normalize_text(&other.text) == normalize_text(&claim.text) {
                    continue;
                }
                let wins = kind == "correction" && other.trust <= claim.trust
                    || dominates(&claim, &other);
                if wins {
                    self.mark_superseded(&other.id, &claim.id);
                    superseded.push(other.id);
                }
            }
            if !superseded.is_empty() {
                let c = self.conn.lock().unwrap();
                let _ = c.execute(
                    "UPDATE claims SET supersedes=?1 WHERE id=?2",
                    params![superseded.join(","), claim.id],
                );
            }
        }
        let mut out = claim;
        out.supersedes = if superseded.is_empty() { None } else { Some(superseded.join(",")) };
        Ok((out, InsertOutcome::Inserted(superseded)))
    }

    fn mark_superseded(&self, id: &str, by: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE claims SET status='superseded', superseded_by=?1 WHERE id=?2",
            params![by, id],
        );
        // Superseded rows stay in FTS for archive recall; match filters
        // status='active' in SQL, forgotten rows are removed.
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

    pub fn forget(&self, scope: &str, id_or_text: &str) -> Value {
        let vis = visible_scopes(scope);
        let needle = normalize_text(id_or_text);
        let mut forgotten: Vec<String> = Vec::new();
        for cl in self.active_claims(scope) {
            if !vis.contains(&cl.scope) {
                continue;
            }
            if cl.id == id_or_text || normalize_text(&cl.text) == needle || normalize_text(&cl.text).contains(&needle) && needle.len() >= 8 {
                forgotten.push(cl.id);
            }
        }
        // Exact id / exact text wins over substring matches.
        let exact: Vec<String> = self
            .active_claims(scope)
            .into_iter()
            .filter(|cl| cl.id == id_or_text || normalize_text(&cl.text) == needle)
            .map(|cl| cl.id)
            .collect();
        if !exact.is_empty() {
            forgotten = exact;
        }
        {
            let c = self.conn.lock().unwrap();
            for id in &forgotten {
                let _ = c.execute("UPDATE claims SET status='forgotten' WHERE id=?1", params![id]);
                let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![id]);
            }
        }
        json!({ "forgotten": forgotten, "count": forgotten.len(), "scope": normalize_scope(scope) })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InsertOutcome {
    Inserted(Vec<String>),
    Deduped,
    BlockedResurrection,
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
/// "decision: key=storage use faze".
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
                return Some(HarvestLine { kind: kind.to_string(), key, text });
            }
        }
    }
    None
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
    pub fn harvest(&self, session: Option<&str>, scope: &str, summary: &str) -> HarvestReport {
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
                trust: 1,
                ..Default::default()
            };
            match self.insert_claim(&input) {
                Ok((claim, InsertOutcome::Inserted(superseded))) => {
                    report.inserted.push(claim.id);
                    report.superseded.extend(superseded);
                }
                Ok((_, InsertOutcome::Deduped)) => report.deduped += 1,
                Ok((_, InsertOutcome::BlockedResurrection)) => report.blocked_resurrections += 1,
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
                b.trust.cmp(&a.trust).then(a.recorded_at.cmp(&b.recorded_at)).then(a.id.cmp(&b.id))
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

// ── match / recall / notes / consolidate / import / export ─────────

#[derive(Debug, Clone, Serialize)]
pub struct MatchHit {
    pub id: String,
    pub kind: String,
    pub text: String,
    pub scope: String,
    pub status: String,
    pub score: f64,
    pub source: String,
}

impl Engine {
    /// Lexical match over claims and notes. Scope is a WHERE clause on
    /// the FTS join, applied before BM25 ordering and before the tier
    /// limit: out-of-scope rows never enter the candidate set.
    pub fn match_query(&self, query: &str, scope: &str, tier: &str, shown: &[String]) -> Value {
        let budget = tier_budget(tier);
        let hits = self.search(query, scope, budget.match_limit * 4, false);
        let shown_set: HashSet<&str> = shown.iter().map(|s| s.as_str()).collect();
        let mut picked: Vec<MatchHit> = Vec::new();
        let mut used = 0usize;
        for hit in hits {
            if shown_set.contains(hit.id.as_str()) {
                continue;
            }
            let t = estimate_tokens(&hit.text) + 4;
            if used + t > budget.match_tokens && !picked.is_empty() {
                continue;
            }
            used += t;
            picked.push(hit);
            if picked.len() >= budget.match_limit {
                break;
            }
        }
        self.bump_usage(&picked);
        let lines: Vec<String> = picked
            .iter()
            .map(|h| {
                if h.status == "undetermined" {
                    format!("- [{} undetermined] {} (conflicting stored values; do not assume)", h.kind, h.text)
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
        })
    }

    /// Broader archive recall: includes superseded claims (marked),
    /// never forgotten ones, same scope filter before ranking.
    pub fn recall(&self, query: &str, scope: &str, tier: &str) -> Value {
        let budget = tier_budget(tier);
        let hits = self.search(query, scope, budget.recall_limit, true);
        json!({ "scope": normalize_scope(scope), "hits": hits })
    }

    fn search(&self, query: &str, scope: &str, limit: usize, include_superseded: bool) -> Vec<MatchHit> {
        let Some(match_q) = fts_query(query) else { return Vec::new() };
        let vis = visible_scopes(scope);
        let placeholders = vis.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let status_filter = if include_superseded {
            "c.status IN ('active','superseded')"
        } else {
            "c.status='active'"
        };
        let mut hits: Vec<MatchHit> = Vec::new();
        {
            let c = self.conn.lock().unwrap();
            let sql = format!(
                "SELECT c.id, c.kind, c.text, c.scope, c.status, c.source, c.trust, c.confidence, c.usage, c.recorded_at, bm25(claims_fts)
                 FROM claims_fts f JOIN claims c ON c.id=f.id
                 WHERE claims_fts MATCH ? AND c.scope IN ({placeholders}) AND {status_filter}
                 ORDER BY bm25(claims_fts) ASC LIMIT ?"
            );
            if let Ok(mut stmt) = c.prepare(&sql) {
                let mut args: Vec<&dyn rusqlite::ToSql> = vec![&match_q];
                for s in &vis {
                    args.push(s);
                }
                let lim = (limit * 4) as i64;
                args.push(&lim);
                if let Ok(rows) = stmt.query_map(args.as_slice(), |r| {
                    Ok((
                        MatchHit {
                            id: r.get(0)?, kind: r.get(1)?, text: r.get(2)?, scope: r.get(3)?,
                            status: r.get(4)?, source: r.get(5)?, score: 0.0,
                        },
                        r.get::<_, i64>(6)?, r.get::<_, f64>(7)?, r.get::<_, i64>(8)?,
                        r.get::<_, i64>(9)?, r.get::<_, f64>(10)?,
                    ))
                }) {
                    let now = now_ms();
                    for row in rows.filter_map(|r| r.ok()) {
                        let (mut hit, trust, confidence, usage, recorded_at, bm25) = row;
                        let age_days = ((now - recorded_at).max(0) as f64) / 86_400_000.0;
                        let decay = 0.5f64.powf(age_days / 180.0);
                        hit.score = (-bm25) * (0.7 + 0.3 * confidence)
                            + trust as f64 * 0.1
                            + (usage.min(20) as f64) * 0.01
                            + decay * 0.05;
                        hits.push(hit);
                    }
                }
            }
            // Notes, same scope-before-ranking rule.
            let sql = format!(
                "SELECT n.id, n.kind, n.name, n.body, n.scope, bm25(notes_fts, 0.0, 2.0, 1.0)
                 FROM notes_fts f JOIN notes n ON n.id=f.id
                 WHERE notes_fts MATCH ? AND n.scope IN ({placeholders})
                 ORDER BY bm25(notes_fts, 0.0, 2.0, 1.0) ASC LIMIT ?"
            );
            if let Ok(mut stmt) = c.prepare(&sql) {
                let mut args: Vec<&dyn rusqlite::ToSql> = vec![&match_q];
                for s in &vis {
                    args.push(s);
                }
                let lim = limit as i64;
                args.push(&lim);
                if let Ok(rows) = stmt.query_map(args.as_slice(), |r| {
                    Ok((
                        r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, f64>(5)?,
                    ))
                }) {
                    for (id, kind, name, body, nscope, bm25) in rows.filter_map(|r| r.ok()) {
                        let text = if body.trim().is_empty() {
                            name.clone()
                        } else {
                            format!("{name}: {}", body.chars().take(280).collect::<String>())
                        };
                        hits.push(MatchHit {
                            id, kind: format!("note:{kind}"), text, scope: nscope,
                            status: "active".to_string(), score: -bm25, source: "notes".to_string(),
                        });
                    }
                }
            };
        }
        // Annotate undetermined among claim hits.
        let mut claims: Vec<Claim> = hits
            .iter()
            .filter(|h| !h.kind.starts_with("note:"))
            .map(|h| Claim {
                id: h.id.clone(), kind: h.kind.clone(), key: None, text: h.text.clone(),
                scope: h.scope.clone(), source: h.source.clone(), session: None,
                confidence: 0.0, trust: 0, status: h.status.clone(), supersedes: None,
                superseded_by: None, valid_from: None, recorded_at: 0, usage: 0,
            })
            .collect();
        // Need real keys for undetermined check: reload by id.
        for cl in claims.iter_mut() {
            let found = self.claims_where("WHERE id=?1", params![cl.id]);
            if let Some(real) = found.into_iter().next() {
                *cl = real;
            }
        }
        self.annotate_undetermined(&mut claims);
        let undetermined: HashSet<String> = claims
            .into_iter()
            .filter(|c| c.status == "undetermined")
            .map(|c| c.id)
            .collect();
        for hit in hits.iter_mut() {
            if undetermined.contains(&hit.id) {
                hit.status = "undetermined".to_string();
            }
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(limit);
        hits
    }

    fn bump_usage(&self, hits: &[MatchHit]) {
        let c = self.conn.lock().unwrap();
        for hit in hits {
            let _ = c.execute("UPDATE claims SET usage=usage+1 WHERE id=?1", params![hit.id]);
        }
    }

    // ── notes ───────────────────────────────────────────────────────

    pub fn upsert_note(&self, kind: &str, name: &str, scope: &str, body: &str, source: &str) -> String {
        let scope = normalize_scope(scope);
        let id = fnv64(&format!("note|{kind}|{name}|{scope}"));
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO notes(id,kind,name,scope,body,source,updated_at) VALUES(?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT(kind,name,scope) DO UPDATE SET body=?5, source=?6, updated_at=?7",
            params![id, kind, name, scope, body, source, now_ms()],
        );
        let _ = c.execute("DELETE FROM notes_fts WHERE id=?1", params![id]);
        let _ = c.execute("INSERT INTO notes_fts(id,name,body) VALUES(?1,?2,?3)", params![id, name, body]);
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

    // ── consolidation ───────────────────────────────────────────────

    fn content_hash(&self) -> String {
        let c = self.conn.lock().unwrap();
        let mut acc = String::new();
        if let Ok(mut stmt) = c.prepare("SELECT id, status, norm_hash FROM claims ORDER BY id") {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok(format!("{}:{}:{};", r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            }) {
                for row in rows.filter_map(|r| r.ok()) {
                    acc.push_str(&row);
                }
            }
        }
        if let Ok(mut stmt) = c.prepare("SELECT id, body FROM notes ORDER BY id") {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok(format!("{}:{};", r.get::<_, String>(0)?, fnv64(&r.get::<_, String>(1)?)))
            }) {
                for row in rows.filter_map(|r| r.ok()) {
                    acc.push_str(&row);
                }
            }
        }
        fnv64(&acc)
    }

    /// Hash-gated: unchanged content is a no-op. Otherwise regenerate
    /// bond cores, prune FTS orphans, collapse exact duplicates.
    pub fn consolidate(&self) -> Value {
        let hash = self.content_hash();
        let last: String = {
            let c = self.conn.lock().unwrap();
            c.query_row("SELECT value FROM engine_meta WHERE key='consolidate_hash'", [], |r| r.get::<_, String>(0))
                .unwrap_or_default()
        };
        if hash == last {
            return json!({ "changed": false, "hash": hash });
        }
        let mut deduped = 0usize;
        {
            let c = self.conn.lock().unwrap();
            let _ = c.execute("DELETE FROM claims_fts WHERE id NOT IN (SELECT id FROM claims WHERE status IN ('active','superseded'))", []);
            let _ = c.execute("DELETE FROM notes_fts WHERE id NOT IN (SELECT id FROM notes)", []);
        }
        // Collapse exact active duplicates (same scope+hash): keep oldest.
        let dupes = self.claims_where(
            "WHERE status='active' AND (scope, norm_hash) IN (SELECT scope, norm_hash FROM claims WHERE status='active' GROUP BY scope, norm_hash HAVING COUNT(*)>1) ORDER BY recorded_at ASC",
            params![],
        );
        let mut seen: HashSet<String> = HashSet::new();
        for cl in dupes {
            let key = format!("{}|{}", cl.scope, normalize_text(&cl.text));
            if seen.contains(&key) {
                self.mark_superseded(&cl.id, "consolidate-dedupe");
                deduped += 1;
            } else {
                seen.insert(key);
            }
        }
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
        json!({ "changed": true, "hash": new_hash, "deduped": deduped, "scopes": scopes })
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
                recorded_at: v["recorded_at"].as_i64(),
                id: v["id"].as_str().map(|s| s.to_string()),
            };
            match self.insert_claim(&input) {
                Ok((_, InsertOutcome::Inserted(_))) => inserted += 1,
                _ => skipped += 1,
            }
            // Preserve forgotten/superseded status from the export.
            if let (Some(id), Some(status)) = (v["id"].as_str(), v["status"].as_str()) {
                if status == "forgotten" || status == "superseded" {
                    let c = self.conn.lock().unwrap();
                    let _ = c.execute("UPDATE claims SET status=?1 WHERE id=?2", params![status, id]);
                    let _ = c.execute("DELETE FROM claims_fts WHERE id=?1", params![id]);
                }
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
            .map(|c| serde_json::to_string(c).unwrap_or_default())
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
            "bond_scopes": count("SELECT COUNT(*) FROM bond_docs"),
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
            "embedder": crate::embedder::TernlightEmbedder::new().model_id(),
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
