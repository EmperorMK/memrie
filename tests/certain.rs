// Certain-answer tests for keyed facts: partial priority by trust and
// valid time, undated incomparability, tombstones, write-order
// independence, scope isolation, old-database compatibility, and the
// context builder never presenting an undetermined key as settled.

use std::path::PathBuf;
use std::sync::Arc;

use memrie::context::BuildInput;
use memrie::keyed::{parse_valid_from, KeyedMemory};
use memrie::store::{SqliteStore, Store};
use memrie::Memrie;

fn temp_db(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "memrie-certain-{}-{}-{}.db",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&path);
    path
}

fn keyed(path: &PathBuf) -> KeyedMemory {
    KeyedMemory::new(Arc::new(SqliteStore::new(path.to_str().unwrap())))
}

fn date(s: &str) -> Option<i64> {
    Some(parse_valid_from(s).unwrap())
}

#[test]
fn single_version_determined() {
    let path = temp_db("single");
    let mem = keyed(&path);
    mem.set("", "user.city", "Berlin", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "determined");
    assert_eq!(a.value.as_deref(), Some("Berlin"));
    assert_eq!(a.evidence.len(), 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn missing_key_not_stored() {
    let path = temp_db("missing");
    let mem = keyed(&path);
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "not_stored");
    assert!(a.value.is_none());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn equal_trust_later_valid_from_wins() {
    let path = temp_db("later-valid");
    let mem = keyed(&path);
    mem.set("", "user.city", "Tokyo", "user", 10, date("2025-01-01"));
    mem.set("", "user.city", "Melbourne", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "determined");
    assert_eq!(a.value.as_deref(), Some("Melbourne"));
    assert_eq!(a.evidence.len(), 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn higher_trust_older_beats_lower_trust_newer() {
    let path = temp_db("trust-wins");
    let mem = keyed(&path);
    mem.set("", "user.city", "Sydney", "user", 10, date("2025-01-01"));
    mem.set("", "user.city", "Abuja", "hearsay", 1, date("2026-06-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "determined");
    assert_eq!(a.value.as_deref(), Some("Sydney"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn undated_vs_dated_equal_trust_undetermined() {
    let path = temp_db("undated");
    let mem = keyed(&path);
    mem.set("", "user.city", "Lagos", "user", 10, date("2026-01-01"));
    mem.set("", "user.city", "Munich", "user", 10, None);
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "undetermined");
    assert!(a.value.is_none());
    assert_eq!(a.evidence.len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn equal_trust_equal_valid_from_conflict_undetermined() {
    let path = temp_db("equal-valid");
    let mem = keyed(&path);
    mem.set("", "user.city", "Berlin", "user", 10, date("2026-01-01"));
    mem.set("", "user.city", "Vancouver", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "undetermined");
    assert_eq!(a.evidence.len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn agreeing_maximal_versions_determined() {
    let path = temp_db("agreeing");
    let mem = keyed(&path);
    mem.set("", "user.city", "Toronto", "user", 10, date("2026-01-01"));
    mem.set("", "user.city", "Toronto", "user", 10, None);
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "determined");
    assert_eq!(a.value.as_deref(), Some("Toronto"));
    assert_eq!(a.evidence.len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn tombstone_maximal_not_stored() {
    let path = temp_db("tombstone");
    let mem = keyed(&path);
    mem.set("", "user.city", "Tokyo", "user", 10, date("2025-01-01"));
    mem.delete("", "user.city", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "not_stored");
    assert!(a.value.is_none());
    assert_eq!(a.evidence.len(), 1);
    assert!(a.evidence[0].tombstone);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn tombstone_vs_undated_value_undetermined() {
    let path = temp_db("tombstone-undated");
    let mem = keyed(&path);
    mem.set("", "user.city", "Sydney", "user", 10, None);
    mem.delete("", "user.city", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "undetermined");
    assert_eq!(a.evidence.len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn write_order_independence() {
    // Same version set, three insertion orders, one answer. This is
    // the property newest-by-arrival violates.
    let versions: Vec<(&str, i64, Option<i64>)> = vec![
        ("Lagos", 10, date("2025-01-01")),
        ("Munich", 10, None),
        ("Kano", 1, date("2026-06-01")),
    ];
    let orders: Vec<Vec<usize>> = vec![vec![0, 1, 2], vec![2, 1, 0], vec![1, 2, 0]];
    let mut answers = Vec::new();
    for (i, order) in orders.iter().enumerate() {
        let path = temp_db(&format!("order{}", i));
        let mem = keyed(&path);
        for &idx in order {
            let (value, trust, valid) = &versions[idx];
            mem.set("", "user.city", value, "test", *trust, *valid);
        }
        let a = mem.get("", "user.city");
        let mut evidence: Vec<(Option<String>, i64, Option<i64>)> = a
            .evidence
            .iter()
            .map(|v| (v.value.clone(), v.trust, v.valid_from))
            .collect();
        evidence.sort();
        answers.push((a.status.clone(), a.value.clone(), evidence));
        let _ = std::fs::remove_file(&path);
    }
    assert_eq!(answers[0], answers[1]);
    assert_eq!(answers[1], answers[2]);
    assert_eq!(answers[0].0, "undetermined");
}

#[test]
fn scope_isolation() {
    let path = temp_db("scope");
    let mem = keyed(&path);
    mem.set(
        "alice",
        "user.city",
        "Berlin",
        "user",
        10,
        date("2026-01-01"),
    );
    mem.set("bob", "user.city", "Vancouver", "user", 10, date("2026-01-01"));
    assert_eq!(
        mem.get("alice", "user.city").value.as_deref(),
        Some("Berlin")
    );
    assert_eq!(mem.get("bob", "user.city").value.as_deref(), Some("Vancouver"));
    assert_eq!(mem.get("", "user.city").status, "not_stored");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn history_returns_all_versions() {
    let path = temp_db("history");
    let mem = keyed(&path);
    mem.set("", "user.city", "Toronto", "user", 10, date("2025-01-01"));
    mem.set("", "user.city", "Osaka", "user", 10, date("2026-01-01"));
    mem.delete("", "user.city", "user", 10, date("2026-06-01"));
    let history = mem.history("", "user.city");
    assert_eq!(history.len(), 3);
    assert!(history[2].tombstone);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn v02_database_opens_and_keyed_facts_work() {
    let path = temp_db("v02db");
    // Build a database with the v0.2.0 schema: original tables plus FTS,
    // no keyed_facts table.
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE episodes (id TEXT PRIMARY KEY, at TEXT NOT NULL,
                summary TEXT NOT NULL, raw TEXT NOT NULL, importance REAL DEFAULT 0.5);
             CREATE TABLE facts (id TEXT PRIMARY KEY, text TEXT NOT NULL,
                source TEXT NOT NULL, created_at TEXT NOT NULL,
                recall_count INTEGER DEFAULT 0, pinned INTEGER DEFAULT 0);
             CREATE TABLE cache (id TEXT PRIMARY KEY, query TEXT NOT NULL,
                answer TEXT NOT NULL, embedding TEXT NOT NULL,
                hits INTEGER DEFAULT 0, created_at TEXT NOT NULL, last_hit TEXT NOT NULL);
             CREATE TABLE cache_stats (day TEXT PRIMARY KEY,
                hits INTEGER DEFAULT 0, misses INTEGER DEFAULT 0);
             CREATE VIRTUAL TABLE facts_fts USING fts5(id UNINDEXED, text, tokenize='porter unicode61');
             CREATE VIRTUAL TABLE episodes_fts USING fts5(id UNINDEXED, summary, raw, tokenize='porter unicode61');
             INSERT INTO facts VALUES('old1','User prefers direct answers','cli','2026-12-16T00:00:00.000Z',1,0);
             INSERT INTO facts_fts VALUES('old1','User prefers direct answers');",
        )
        .unwrap();
    }
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(path.to_str().unwrap()));
    let mem = KeyedMemory::new(store);
    mem.set("", "user.city", "Tokyo", "user", 10, date("2026-01-01"));
    let a = mem.get("", "user.city");
    assert_eq!(a.status, "determined");
    assert_eq!(a.value.as_deref(), Some("Tokyo"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn context_never_presents_undetermined_as_settled() {
    let path = temp_db("context");
    let memrie = Memrie::from_db(path.to_str().unwrap());
    memrie
        .keyed
        .set("", "user.city", "Sydney", "user", 10, date("2026-01-01"));
    memrie.keyed.set("", "user.city", "Abuja", "user", 10, None);
    memrie
        .keyed
        .set("", "user.name", "Alex", "user", 10, date("2026-01-01"));
    let packet = memrie.build_context(&BuildInput {
        query: "where do I live?".to_string(),
        ..Default::default()
    });
    assert!(
        packet.prompt.contains("user.name = Alex"),
        "determined fact should enter as a fact:\n{}",
        packet.prompt
    );
    assert!(
        packet.prompt.contains("user.city: undetermined"),
        "undetermined key must be marked:\n{}",
        packet.prompt
    );
    assert!(
        !packet.prompt.contains("user.city = "),
        "undetermined key must not look settled:\n{}",
        packet.prompt
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn valid_from_parsing() {
    assert_eq!(parse_valid_from("1970-01-01").unwrap(), 0);
    assert_eq!(parse_valid_from("1970-01-02").unwrap(), 86400);
    assert_eq!(parse_valid_from("86400").unwrap(), 86400);
    assert_eq!(parse_valid_from("1970-01-01T01:00:00Z").unwrap(), 3600);
    assert!(parse_valid_from("not a date").is_err());
    assert!(parse_valid_from("2026-13-01").is_err());
}
