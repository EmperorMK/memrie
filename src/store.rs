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
    pub model: String,     // embedding space the vector belongs to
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

/// Quantize a normalized vector to int8 with one scale. Stored form
/// is 4 + dims bytes instead of dims*4 (384 dims: 388 B vs 1536 B).
/// Cosine error at 384 dims is well under the admission threshold
/// margins measured on the paraphrase bench.
pub fn quantize_i8(vector: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = vector.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let q = vector
        .iter()
        .map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// Decode a stored vector blob: int8 form ([scale f32 LE][i8...]) or
/// legacy fp32 form (dims*4 bytes) written before quantization.
pub fn decode_vector_blob(dims: i64, blob: &[u8]) -> Option<(Vec<i8>, f32)> {
    if dims <= 0 {
        return None;
    }
    let dims = dims as usize;
    if blob.len() == 4 + dims {
        let scale = f32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
        let q: Vec<i8> = blob[4..].iter().map(|b| *b as i8).collect();
        Some((q, scale))
    } else if blob.len() == dims * 4 {
        let vec: Vec<f32> = blob
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Some(quantize_i8(&vec))
    } else {
        None
    }
}

pub trait Store: Send + Sync {
    // episodic
    fn episodic_count(&self) -> i64;
    fn episodic_insert(&self, id: &str, at: &str, summary: &str, raw: &str, importance: f64);
    fn episodic_oldest(&self, n: usize) -> Vec<EpisodeRow>;
    fn episodic_delete(&self, ids: &[String]);
    fn episodic_evict(&self, max: i64);
    fn episodic_recent(&self, limit: usize) -> Vec<EpisodeRow>;
    /// FTS candidates with raw bm25 score (lower is better).
    fn episodic_fts(&self, q: &str, limit: usize) -> Vec<(EpisodeRow, f64)>;
    /// Rows eligible for vector scanning, newest first.
    fn episodic_rows(&self, limit: usize) -> Vec<EpisodeRow>;
    // semantic
    fn semantic_find_normalized(&self, norm: &str) -> Option<String>;
    fn semantic_bump_recall(&self, id: &str);
    fn semantic_insert(&self, id: &str, text: &str, source: &str, created_at: &str);
    /// FTS candidates with raw bm25 score (lower is better).
    fn semantic_fts(&self, q: &str, limit: usize) -> Vec<(FactRow, f64)>;
    /// Rows eligible for vector scanning, pinned and recalled first.
    fn semantic_rows(&self, limit: usize) -> Vec<FactRow>;
    fn semantic_bump_recalls(&self, ids: &[String]);
    fn semantic_all(&self, limit: usize) -> Vec<FactRow>;
    fn semantic_pin(&self, id: &str, pinned: i64);
    fn semantic_unpinned_count(&self) -> i64;
    fn semantic_evict(&self, keep: i64);
    // embedding cache
    fn cache_insert(
        &self,
        id: &str,
        query: &str,
        answer: &str,
        embedding_json: &str,
        model: &str,
        now: &str,
    );
    // stored vectors for semantic retrieval, stamped by embedding model
    fn embedding_put(&self, kind: &str, id: &str, model: &str, vector: &[f32]);
    fn embeddings(&self, kind: &str, model: &str) -> Vec<(String, Vec<f32>)>;
    /// Stream stored vectors one row at a time as int8 + scale, so a
    /// recall scan never materializes every vector in memory.
    fn embeddings_scan(
        &self,
        kind: &str,
        model: &str,
        f: &mut dyn FnMut(&str, &[i8], f32),
    ) {
        for (id, vec) in self.embeddings(kind, model) {
            let (q, scale) = quantize_i8(&vec);
            f(&id, &q, scale);
        }
    }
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
        // Bounded memory: 256 KiB page cache (default grows to ~2 MB),
        // no mmap (mapped pages count toward RSS), WAL single writer.
        let _ = conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA cache_size=-256;
             PRAGMA mmap_size=0;
             PRAGMA temp_store=MEMORY;
             PRAGMA busy_timeout=2000;",
        );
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
            CREATE TABLE IF NOT EXISTS embeddings (
                kind TEXT NOT NULL,
                id TEXT NOT NULL,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (kind, id, model)
            );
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
        // Additive migration: cache rows written before model stamping
        // carry hashed bag-of-words vectors. Stamp them legacy so lookup
        // never compares them against a semantic query vector.
        let has_model: bool = conn
            .prepare("SELECT COUNT(*) FROM pragma_table_info('cache') WHERE name = 'model'")
            .and_then(|mut st| st.query_row([], |r| r.get::<_, i64>(0)))
            .map(|n| n > 0)
            .unwrap_or(false);
        if !has_model {
            let _ = conn.execute_batch(
                "ALTER TABLE cache ADD COLUMN model TEXT NOT NULL DEFAULT 'legacy-hash';",
            );
        }
        let _ = conn.execute_batch(
            "DELETE FROM embeddings WHERE kind = 'fact' AND id NOT IN (SELECT id FROM facts);
             DELETE FROM embeddings WHERE kind = 'episode' AND id NOT IN (SELECT id FROM episodes);",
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
            let _ = c.execute(
                "DELETE FROM embeddings WHERE kind = 'episode' AND id = ?",
                [id],
            );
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
        let _ = c.execute(
            "DELETE FROM embeddings WHERE kind = 'episode' AND id NOT IN (SELECT id FROM episodes)",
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

    fn episodic_fts(&self, q: &str, limit: usize) -> Vec<(EpisodeRow, f64)> {
        let c = self.conn.lock().unwrap();
        let Some(match_q) = fts_query(q) else {
            return Vec::new();
        };
        // BM25 over summary (weighted higher) and raw. Importance and
        // recency boosts are applied by the hybrid ranker, not here, so
        // the score stays comparable across candidate sources.
        let sql = "SELECT e.id, e.at, e.summary, e.raw, e.importance,
                          bm25(episodes_fts, 0.0, 2.0, 1.0)
                   FROM episodes_fts f JOIN episodes e ON e.id = f.id
                   WHERE episodes_fts MATCH ?1
                   ORDER BY bm25(episodes_fts, 0.0, 2.0, 1.0) ASC
                   LIMIT ?2";
        let Ok(mut stmt) = c.prepare(sql) else {
            return Vec::new();
        };
        stmt.query_map(rusqlite::params![match_q, limit as i64], |r| {
            Ok((
                EpisodeRow {
                    id: r.get(0)?,
                    at: r.get(1)?,
                    summary: r.get(2)?,
                    raw: r.get(3)?,
                    importance: r.get(4)?,
                },
                r.get::<_, f64>(5)?,
            ))
        })
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    }

    fn episodic_rows(&self, limit: usize) -> Vec<EpisodeRow> {
        self.episodic_recent(limit)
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

    fn semantic_fts(&self, q: &str, limit: usize) -> Vec<(FactRow, f64)> {
        let c = self.conn.lock().unwrap();
        let Some(match_q) = fts_query(q) else {
            return Vec::new();
        };
        let sql = "SELECT f.id, f.text, f.source, f.created_at, f.recall_count, f.pinned,
                          bm25(facts_fts)
                   FROM facts_fts ft JOIN facts f ON f.id = ft.id
                   WHERE facts_fts MATCH ?1
                   ORDER BY bm25(facts_fts) ASC
                   LIMIT ?2";
        let Ok(mut stmt) = c.prepare(sql) else {
            return Vec::new();
        };
        stmt.query_map(rusqlite::params![match_q, limit as i64], |r| {
            Ok((
                FactRow {
                    id: r.get(0)?,
                    text: r.get(1)?,
                    source: r.get(2)?,
                    created_at: r.get(3)?,
                    recall_count: r.get(4)?,
                    pinned: r.get(5)?,
                },
                r.get::<_, f64>(6)?,
            ))
        })
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    }

    fn semantic_rows(&self, limit: usize) -> Vec<FactRow> {
        self.semantic_all(limit)
    }

    fn semantic_bump_recalls(&self, ids: &[String]) {
        let c = self.conn.lock().unwrap();
        for id in ids {
            let _ = c.execute(
                "UPDATE facts SET recall_count = recall_count + 1 WHERE id = ?",
                [id],
            );
        }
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
        let _ = c.execute(
            "DELETE FROM embeddings WHERE kind = 'fact' AND id NOT IN (SELECT id FROM facts)",
            [],
        );
    }

    fn cache_insert(
        &self,
        id: &str,
        query: &str,
        answer: &str,
        embedding_json: &str,
        model: &str,
        now: &str,
    ) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT OR REPLACE INTO cache(id, query, answer, embedding, model, hits, created_at, last_hit) VALUES(?,?,?,?,?,0,?,?)",
            rusqlite::params![id, query, answer, embedding_json, model, now, now],
        );
    }

    fn embedding_put(&self, kind: &str, id: &str, model: &str, vector: &[f32]) {
        let c = self.conn.lock().unwrap();
        let (q, scale) = quantize_i8(vector);
        let mut blob = Vec::with_capacity(4 + q.len());
        blob.extend_from_slice(&scale.to_le_bytes());
        blob.extend(q.iter().map(|v| *v as u8));
        let _ = c.execute(
            "INSERT OR REPLACE INTO embeddings(kind, id, model, dims, vector) VALUES(?,?,?,?,?)",
            rusqlite::params![kind, id, model, vector.len() as i64, blob],
        );
    }

    fn embeddings(&self, kind: &str, model: &str) -> Vec<(String, Vec<f32>)> {
        let mut out = Vec::new();
        self.embeddings_scan(kind, model, &mut |id, q, scale| {
            out.push((
                id.to_string(),
                q.iter().map(|v| *v as f32 * scale).collect(),
            ));
        });
        out
    }

    fn embeddings_scan(&self, kind: &str, model: &str, f: &mut dyn FnMut(&str, &[i8], f32)) {
        let c = self.conn.lock().unwrap();
        let Ok(mut stmt) =
            c.prepare("SELECT id, dims, vector FROM embeddings WHERE kind = ?1 AND model = ?2")
        else {
            return;
        };
        let Ok(mut rows) = stmt.query(rusqlite::params![kind, model]) else {
            return;
        };
        while let Ok(Some(row)) = rows.next() {
            let Ok(id) = row.get::<_, String>(0) else { continue };
            let Ok(dims) = row.get::<_, i64>(1) else { continue };
            let Ok(blob) = row.get::<_, Vec<u8>>(2) else { continue };
            if let Some((q, scale)) = decode_vector_blob(dims, &blob) {
                f(&id, &q, scale);
            }
        }
    }

    fn cache_all(&self) -> Vec<CacheRow> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c
            .prepare(
                "SELECT id, query, answer, embedding, hits, created_at, last_hit, model FROM cache",
            )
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
                    model: r.get(7)?,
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
