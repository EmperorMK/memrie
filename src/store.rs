// Storage surface for memrie. One trait so the backing store can be swapped
// (bundled SQLite today, a faze-backed store later).

use rusqlite::Connection;
use serde::Serialize;
use std::sync::Mutex;

use crate::util::fnv64;

#[derive(Debug, Clone, Serialize)]
pub struct EpisodeRow {
    pub id: String,
    pub at: String,
    pub summary: String,
    pub raw: String,
    pub importance: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FactRow {
    pub id: String,
    pub text: String,
    pub source: String,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "recallCount")]
    pub recall_count: i64,
    pub pinned: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheRow {
    pub id: String,
    pub query: String,
    pub answer: String,
    pub embedding: String, // JSON array as stored
    pub hits: i64,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "lastHit")]
    pub last_hit: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeyedRow {
    pub id: String,
    pub scope: String,
    pub key: String,
    pub value: Option<String>,
    pub tombstone: i64,
    pub source: String,
    pub trust: i64,
    pub valid_from: Option<i64>,
    pub recorded_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatsDay {
    pub day: String,
    pub hits: i64,
    pub misses: i64,
}

pub trait Store: Send + Sync {
    // episodic
    fn episodic_count(&self) -> i64;
    fn episodic_insert(&self, id: &str, at: &str, summary: &str, raw: &str, importance: f64);
    fn episodic_oldest(&self, n: usize) -> Vec<EpisodeRow>;
    fn episodic_delete(&self, ids: &[String]);
    fn episodic_evict(&self, max: i64);
    fn episodic_recent(&self, limit: usize) -> Vec<EpisodeRow>;
    fn episodic_search(&self, q: &str, limit: usize) -> Vec<EpisodeRow>;
    // semantic
    fn semantic_find_normalized(&self, norm: &str) -> Option<String>;
    fn semantic_bump_recall(&self, id: &str);
    fn semantic_insert(&self, id: &str, text: &str, source: &str, created_at: &str);
    fn semantic_recall(&self, q: &str, limit: usize) -> Vec<FactRow>;
    fn semantic_all(&self, limit: usize) -> Vec<FactRow>;
    fn semantic_pin(&self, id: &str, pinned: i64);
    fn semantic_unpinned_count(&self) -> i64;
    fn semantic_evict(&self, keep: i64);
    // embedding cache
    fn cache_insert(&self, id: &str, query: &str, answer: &str, embedding_json: &str, now: &str);
    fn cache_all(&self) -> Vec<CacheRow>;
    fn cache_update_hit(&self, id: &str, now: &str);
    fn cache_stats_bump(&self, day: &str, hit: bool);
    fn cache_stats_days(&self, limit: usize) -> Vec<StatsDay>;
    fn cache_totals(&self) -> (i64, i64);
    fn cache_evict_expired(&self, cutoff: &str);
    // keyed facts (certain answers)
    fn keyed_insert(&self, row: &KeyedRow);
    fn keyed_versions(&self, scope: &str, key: &str) -> Vec<KeyedRow>;
    fn keyed_keys(&self, limit: usize) -> Vec<(String, String)>;
}

pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl SqliteStore {
    pub fn new(path: &str) -> SqliteStore {
        let conn = Connection::open(path).expect("open memrie db");
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                at TEXT NOT NULL,
                summary TEXT NOT NULL,
                raw TEXT NOT NULL,
                importance REAL DEFAULT 0.5
            );
            CREATE TABLE IF NOT EXISTS facts (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                recall_count INTEGER DEFAULT 0,
                pinned INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS cache (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                embedding TEXT NOT NULL,
                hits INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                last_hit TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cache_stats (
                day TEXT PRIMARY KEY,
                hits INTEGER DEFAULT 0,
                misses INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS keyed_facts (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL DEFAULT '',
                key TEXT NOT NULL,
                value TEXT,
                tombstone INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL,
                trust INTEGER NOT NULL DEFAULT 0,
                valid_from INTEGER,
                recorded_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS keyed_facts_scope_key
                ON keyed_facts(scope, key);
            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                id UNINDEXED, text, tokenize='porter unicode61'
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                id UNINDEXED, summary, raw, tokenize='porter unicode61'
            );",
        )
        .expect("init memrie db");
        // Additive migration: databases created before FTS existed open
        // as-is and get backfilled here. Orphaned index rows (from any
        // delete path) are pruned so the index never outlives its row.
        let _ = conn.execute_batch(
            "INSERT INTO facts_fts(id, text)
                 SELECT id, text FROM facts
                 WHERE id NOT IN (SELECT id FROM facts_fts);
             DELETE FROM facts_fts WHERE id NOT IN (SELECT id FROM facts);
             INSERT INTO episodes_fts(id, summary, raw)
                 SELECT id, summary, raw FROM episodes
                 WHERE id NOT IN (SELECT id FROM episodes_fts);
             DELETE FROM episodes_fts WHERE id NOT IN (SELECT id FROM episodes);",
        );
        SqliteStore {
            conn: Mutex::new(conn),
        }
    }
}

pub fn hash_id(s: &str) -> String {
    fnv64(s)
}

/// Turn a natural-language query into a safe FTS5 MATCH expression.
/// Terms are extracted as alphanumeric tokens, stopwords dropped, each
/// term quoted, and terms ORed so a question recalls facts that share
/// any meaningful word (porter stemming makes prefers/preference match).
/// Raw user input never reaches MATCH syntax, so quotes, operators and
/// other FTS5 punctuation cannot break or inject into the query.
/// Returns None when no usable term remains (empty or symbol-only).
pub fn fts_query(q: &str) -> Option<String> {
    const STOPWORDS: &[&str] = &[
        "a", "an", "the", "what", "which", "who", "whom", "when", "where", "why", "how", "is",
        "are", "was", "were", "do", "does", "did", "can", "could", "should", "would", "will",
        "shall", "may", "might", "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
        "they", "them", "this", "that", "these", "those", "of", "to", "in", "on", "at", "for",
        "with", "about", "and", "or", "but", "if", "then", "than", "so", "as", "by", "from",
        "into", "please", "tell",
    ];
    let mut terms: Vec<String> = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, terms: &mut Vec<String>| {
        if cur.chars().count() >= 2 && !STOPWORDS.contains(&cur.as_str()) {
            if !terms.contains(cur) {
                terms.push(cur.clone());
            }
        }
        cur.clear();
    };
    for ch in q.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.extend(ch.to_lowercase());
        } else {
            flush(&mut cur, &mut terms);
        }
        if terms.len() >= 32 {
            break;
        }
    }
    flush(&mut cur, &mut terms);
    if terms.is_empty() {
        return None;
    }
    Some(
        terms
            .iter()
            .map(|t| format!("\"{}\"", t.replace('"', "")))
            .collect::<Vec<_>>()
            .join(" OR "),
    )
}

/// Escape a literal substring for a LIKE ... ESCAPE '\\' fallback.
fn like_pattern(q: &str) -> String {
    let mut out = String::from("%");
    for ch in q.trim().chars() {
        if matches!(ch, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('%');
    out
}

impl Store for SqliteStore {
    fn episodic_count(&self) -> i64 {
        let c = self.conn.lock().unwrap();
        c.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))
            .unwrap_or(0)
    }

    fn episodic_insert(&self, id: &str, at: &str, summary: &str, raw: &str, importance: f64) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO episodes(id, at, summary, raw, importance) VALUES(?,?,?,?,?)",
            rusqlite::params![id, at, summary, raw, importance],
        );
        let _ = c.execute(
            "INSERT INTO episodes_fts(id, summary, raw) VALUES(?,?,?)",
            rusqlite::params![id, summary, raw],
        );
    }

    fn episodic_oldest(&self, n: usize) -> Vec<EpisodeRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare(
                "SELECT id, at, summary, raw, importance FROM episodes ORDER BY at ASC LIMIT ?",
            )
            .unwrap();
        let rows = stmt
            .query_map([n as i64], |r| {
                Ok(EpisodeRow {
                    id: r.get(0)?,
                    at: r.get(1)?,
                    summary: r.get(2)?,
                    raw: r.get(3)?,
                    importance: r.get(4)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn episodic_delete(&self, ids: &[String]) {
        let c = self.conn.lock().unwrap();
        for id in ids {
            let _ = c.execute("DELETE FROM episodes WHERE id = ?", [id]);
            let _ = c.execute("DELETE FROM episodes_fts WHERE id = ?", [id]);
        }
    }

    fn episodic_evict(&self, max: i64) {
        let c = self.conn.lock().unwrap();
        let count: i64 = c
            .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))
            .unwrap_or(0);
        if count <= max {
            return;
        }
        let excess = count - max;
        let _ = c.execute(
            "DELETE FROM episodes WHERE id IN (SELECT id FROM episodes ORDER BY importance ASC, at ASC LIMIT ?)",
            [excess],
        );
        let _ = c.execute(
            "DELETE FROM episodes_fts WHERE id NOT IN (SELECT id FROM episodes)",
            [],
        );
    }

    fn episodic_recent(&self, limit: usize) -> Vec<EpisodeRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare(
                "SELECT id, at, summary, raw, importance FROM episodes ORDER BY at DESC LIMIT ?",
            )
            .unwrap();
        let rows = stmt
            .query_map([limit as i64], |r| {
                Ok(EpisodeRow {
                    id: r.get(0)?,
                    at: r.get(1)?,
                    summary: r.get(2)?,
                    raw: r.get(3)?,
                    importance: r.get(4)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn episodic_search(&self, q: &str, limit: usize) -> Vec<EpisodeRow> {
        let c = self.conn.lock().unwrap();
        if let Some(match_q) = fts_query(q) {
            // BM25 over summary (weighted higher) and raw, with small
            // importance and recency boosts that cannot dominate relevance.
            let sql = "SELECT e.id, e.at, e.summary, e.raw, e.importance
                       FROM episodes_fts f JOIN episodes e ON e.id = f.id
                       WHERE episodes_fts MATCH ?1
                       ORDER BY (bm25(episodes_fts, 0.0, 2.0, 1.0)
                                 - e.importance * 0.3
                                 - CASE WHEN julianday('now') - julianday(e.at) < 30
                                        THEN (30 - (julianday('now') - julianday(e.at))) * 0.005
                                        ELSE 0 END) ASC
                       LIMIT ?2";
            if let Ok(mut stmt) = c.prepare(sql) {
                let rows: Vec<EpisodeRow> = stmt
                    .query_map(rusqlite::params![match_q, limit as i64], |r| {
                        Ok(EpisodeRow {
                            id: r.get(0)?,
                            at: r.get(1)?,
                            summary: r.get(2)?,
                            raw: r.get(3)?,
                            importance: r.get(4)?,
                        })
                    })
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
                    .unwrap_or_default();
                if !rows.is_empty() {
                    return rows;
                }
            }
        }
        // Fallback for empty, symbol-only, or no-FTS-hit queries.
        let like = like_pattern(q);
        let mut stmt = c
            .prepare(
                "SELECT id, at, summary, raw, importance FROM episodes
                 WHERE summary LIKE ?1 ESCAPE '\\' OR raw LIKE ?1 ESCAPE '\\'
                 ORDER BY at DESC LIMIT ?2",
            )
            .unwrap();
        let rows = stmt
            .query_map(rusqlite::params![like, limit as i64], |r| {
                Ok(EpisodeRow {
                    id: r.get(0)?,
                    at: r.get(1)?,
                    summary: r.get(2)?,
                    raw: r.get(3)?,
                    importance: r.get(4)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn semantic_find_normalized(&self, norm: &str) -> Option<String> {
        let c = self.conn.lock().unwrap();
        c.query_row(
            "SELECT id FROM facts WHERE lower(text) = ?1 LIMIT 1",
            [norm],
            |r| r.get(0),
        )
        .ok()
    }

    fn semantic_bump_recall(&self, id: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE facts SET recall_count = recall_count + 1 WHERE id = ?",
            [id],
        );
    }

    fn semantic_insert(&self, id: &str, text: &str, source: &str, created_at: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO facts(id, text, source, created_at, recall_count, pinned) VALUES(?,?,?,?,1,0)",
            rusqlite::params![id, text, source, created_at],
        );
        let _ = c.execute(
            "INSERT INTO facts_fts(id, text) VALUES(?,?)",
            rusqlite::params![id, text],
        );
    }

    fn semantic_recall(&self, q: &str, limit: usize) -> Vec<FactRow> {
        let c = self.conn.lock().unwrap();
        let mut rows: Vec<FactRow> = Vec::new();
        if let Some(match_q) = fts_query(q) {
            // BM25 relevance first. Pin and recall_count are small boosts
            // only, so a frequently recalled or pinned weak match cannot
            // outrank a strongly relevant fact.
            let sql = "SELECT f.id, f.text, f.source, f.created_at, f.recall_count, f.pinned
                       FROM facts_fts ft JOIN facts f ON f.id = ft.id
                       WHERE facts_fts MATCH ?1
                       ORDER BY (bm25(facts_fts)
                                 - f.pinned * 0.5
                                 - MIN(f.recall_count, 10) * 0.02) ASC
                       LIMIT ?2";
            if let Ok(mut stmt) = c.prepare(sql) {
                rows = stmt
                    .query_map(rusqlite::params![match_q, limit as i64], |r| {
                        Ok(FactRow {
                            id: r.get(0)?,
                            text: r.get(1)?,
                            source: r.get(2)?,
                            created_at: r.get(3)?,
                            recall_count: r.get(4)?,
                            pinned: r.get(5)?,
                        })
                    })
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
                    .unwrap_or_default();
            }
        }
        if rows.is_empty() {
            // Fallback for empty, symbol-only, or no-FTS-hit queries.
            let like = like_pattern(q);
            if let Ok(mut stmt) = c.prepare(
                "SELECT id, text, source, created_at, recall_count, pinned FROM facts
                 WHERE text LIKE ?1 ESCAPE '\\'
                 ORDER BY pinned DESC, recall_count DESC LIMIT ?2",
            ) {
                rows = stmt
                    .query_map(rusqlite::params![like, limit as i64], |r| {
                        Ok(FactRow {
                            id: r.get(0)?,
                            text: r.get(1)?,
                            source: r.get(2)?,
                            created_at: r.get(3)?,
                            recall_count: r.get(4)?,
                            pinned: r.get(5)?,
                        })
                    })
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
                    .unwrap_or_default();
            }
        }
        for row in &rows {
            let _ = c.execute(
                "UPDATE facts SET recall_count = recall_count + 1 WHERE id = ?",
                [&row.id],
            );
        }
        for row in &mut rows {
            row.recall_count += 1;
        }
        rows
    }

    fn semantic_all(&self, limit: usize) -> Vec<FactRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare(
                "SELECT id, text, source, created_at, recall_count, pinned FROM facts ORDER BY pinned DESC, recall_count DESC LIMIT ?",
            )
            .unwrap();
        let rows = stmt
            .query_map([limit as i64], |r| {
                Ok(FactRow {
                    id: r.get(0)?,
                    text: r.get(1)?,
                    source: r.get(2)?,
                    created_at: r.get(3)?,
                    recall_count: r.get(4)?,
                    pinned: r.get(5)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn semantic_pin(&self, id: &str, pinned: i64) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE facts SET pinned = ?1 WHERE id = ?2",
            rusqlite::params![pinned, id],
        );
    }

    fn semantic_unpinned_count(&self) -> i64 {
        let c = self.conn.lock().unwrap();
        c.query_row("SELECT COUNT(*) FROM facts WHERE pinned = 0", [], |r| {
            r.get(0)
        })
        .unwrap_or(0)
    }

    fn semantic_evict(&self, keep: i64) {
        let c = self.conn.lock().unwrap();
        let count: i64 = c
            .query_row("SELECT COUNT(*) FROM facts WHERE pinned = 0", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        if count <= keep {
            return;
        }
        let excess = count - keep;
        let _ = c.execute(
            "DELETE FROM facts WHERE id IN (SELECT id FROM facts WHERE pinned = 0 ORDER BY recall_count ASC, created_at ASC LIMIT ?)",
            [excess],
        );
        let _ = c.execute(
            "DELETE FROM facts_fts WHERE id NOT IN (SELECT id FROM facts)",
            [],
        );
    }

    fn cache_insert(&self, id: &str, query: &str, answer: &str, embedding_json: &str, now: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT OR REPLACE INTO cache(id, query, answer, embedding, hits, created_at, last_hit) VALUES(?,?,?,?,0,?,?)",
            rusqlite::params![id, query, answer, embedding_json, now, now],
        );
    }

    fn cache_all(&self) -> Vec<CacheRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare("SELECT id, query, answer, embedding, hits, created_at, last_hit FROM cache")
            .unwrap();
        let rows = stmt
            .query_map([], |r| {
                Ok(CacheRow {
                    id: r.get(0)?,
                    query: r.get(1)?,
                    answer: r.get(2)?,
                    embedding: r.get(3)?,
                    hits: r.get(4)?,
                    created_at: r.get(5)?,
                    last_hit: r.get(6)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn cache_update_hit(&self, id: &str, now: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "UPDATE cache SET hits = hits + 1, last_hit = ?1 WHERE id = ?2",
            rusqlite::params![now, id],
        );
    }

    fn cache_stats_bump(&self, day: &str, hit: bool) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT OR IGNORE INTO cache_stats(day, hits, misses) VALUES(?1,0,0)",
            [day],
        );
        if hit {
            let _ = c.execute(
                "UPDATE cache_stats SET hits = hits + 1 WHERE day = ?1",
                [day],
            );
        } else {
            let _ = c.execute(
                "UPDATE cache_stats SET misses = misses + 1 WHERE day = ?1",
                [day],
            );
        }
    }

    fn cache_stats_days(&self, limit: usize) -> Vec<StatsDay> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare("SELECT day, hits, misses FROM cache_stats ORDER BY day DESC LIMIT ?")
            .unwrap();
        let rows = stmt
            .query_map([limit as i64], |r| {
                Ok(StatsDay {
                    day: r.get(0)?,
                    hits: r.get(1)?,
                    misses: r.get(2)?,
                })
            })
            .unwrap();
        rows.filter_map(|r| r.ok()).collect()
    }

    fn cache_totals(&self) -> (i64, i64) {
        let c = self.conn.lock().unwrap();
        c.query_row(
            "SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM cache",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap_or((0, 0))
    }

    fn cache_evict_expired(&self, cutoff: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("DELETE FROM cache WHERE last_hit < ?1", [cutoff]);
    }

    fn keyed_insert(&self, row: &KeyedRow) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO keyed_facts(id, scope, key, value, tombstone, source, trust, valid_from, recorded_at)
             VALUES(?,?,?,?,?,?,?,?,?)",
            rusqlite::params![
                row.id, row.scope, row.key, row.value, row.tombstone,
                row.source, row.trust, row.valid_from, row.recorded_at
            ],
        );
    }

    fn keyed_versions(&self, scope: &str, key: &str) -> Vec<KeyedRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = match c.prepare(
            "SELECT id, scope, key, value, tombstone, source, trust, valid_from, recorded_at
             FROM keyed_facts WHERE scope = ?1 AND key = ?2
             ORDER BY rowid ASC",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = stmt.query_map(rusqlite::params![scope, key], |r| {
            Ok(KeyedRow {
                id: r.get(0)?,
                scope: r.get(1)?,
                key: r.get(2)?,
                value: r.get(3)?,
                tombstone: r.get(4)?,
                source: r.get(5)?,
                trust: r.get(6)?,
                valid_from: r.get(7)?,
                recorded_at: r.get(8)?,
            })
        });
        match rows {
            Ok(rows) => rows.filter_map(|r| r.ok()).collect(),
            Err(_) => Vec::new(),
        }
    }

    fn keyed_keys(&self, limit: usize) -> Vec<(String, String)> {
        let c = self.conn.lock().unwrap();
        let mut stmt = match c.prepare(
            "SELECT DISTINCT scope, key FROM keyed_facts ORDER BY scope ASC, key ASC LIMIT ?1",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = stmt.query_map([limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        });
        match rows {
            Ok(rows) => rows.filter_map(|r| r.ok()).collect(),
            Err(_) => Vec::new(),
        }
    }
}
