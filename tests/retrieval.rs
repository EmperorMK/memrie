// Retrieval tests: FTS5 + BM25 recall for facts and episodes, backfill of
// pre-FTS databases, dedup, pins, cache TTL, and hostile query strings.

use std::path::PathBuf;
use std::sync::Arc;

use memrie::cache::EmbeddingCache;
use memrie::embedder::LocalEmbedder;
use memrie::mem::episodic::EpisodicMemory;
use memrie::mem::semantic::SemanticMemory;
use memrie::store::{SqliteStore, Store};

fn temp_db(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "memrie-test-{}-{}-{}.db",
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

fn semantic(path: &PathBuf) -> SemanticMemory {
    SemanticMemory::new(Arc::new(SqliteStore::new(path.to_str().unwrap())))
}

#[test]
fn paraphrased_recall_hits() {
    let path = temp_db("paraphrase");
    let mem = semantic(&path);
    mem.add("User prefers direct answers", "test");
    mem.add("Deploy pipeline uses GitHub Actions", "test");
    // No shared substring with the fact except stemmed prefers/preference.
    let hits = mem.recall("What is the user communication style preference?", 5);
    assert!(!hits.is_empty(), "paraphrased query must recall the fact");
    assert_eq!(hits[0].text, "User prefers direct answers");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ranking_puts_relevant_first() {
    let path = temp_db("ranking");
    let mem = semantic(&path);
    mem.add(
        "The user once mentioned answers in a long meeting about budgets, hiring, travel and office supplies",
        "test",
    );
    mem.add("User prefers direct answers", "test");
    let hits = mem.recall("preference for direct answers", 5);
    assert_eq!(hits[0].text, "User prefers direct answers");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn episodic_search_by_meaning_words() {
    let path = temp_db("episodic");
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(path.to_str().unwrap()));
    let mem = EpisodicMemory::new(store);
    mem.add(
        "raw log: deployment to production failed on the migration step",
        "Production deployment failed during migration",
        0.9,
    );
    mem.add("raw log: lunch order placed", "Lunch ordered", 0.1);
    let hits = mem.search("why did the deploy fail?", 5);
    assert!(!hits.is_empty());
    assert!(hits[0].summary.contains("deployment failed"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn pre_fts_database_backfills_on_open() {
    let path = temp_db("backfill");
    // Build a database with only the original v0.1.0 schema.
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
             INSERT INTO facts VALUES('old1','User prefers direct answers','cli','2026-11-18T00:00:00.000Z',1,0);
             INSERT INTO episodes VALUES('old2','2026-11-18T00:00:00.000Z','Production deployment failed','raw deploy log',0.9);",
        )
        .unwrap();
    }
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(path.to_str().unwrap()));
    let facts = SemanticMemory::new(store.clone());
    let hits = facts.recall("communication style preference", 5);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "old1");
    let episodes = EpisodicMemory::new(store);
    let hits = episodes.search("deploy failure", 5);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "old2");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn dedup_bumps_instead_of_duplicating() {
    let path = temp_db("dedup");
    let mem = semantic(&path);
    let first = mem.add("User prefers direct answers", "test");
    let second = mem.add("user prefers direct answers", "test");
    assert_eq!(first, second);
    assert_eq!(mem.all(10).len(), 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn pin_boosts_but_does_not_dominate() {
    let path = temp_db("pin");
    let mem = semantic(&path);
    mem.add("alpha report summary", "test");
    let pinned = mem.add("alpha memo summary", "test");
    mem.pin(&pinned, 1);
    let hits = mem.recall("alpha", 5);
    assert_eq!(hits[0].id, pinned, "pinned fact should win a near tie");
    // A strongly relevant unpinned fact still beats a pinned weak match.
    mem.add("deployment deployment deployment checklist for production", "test");
    let weak = mem.add("deployment mentioned once among many unrelated words here", "test");
    mem.pin(&weak, 1);
    let hits = mem.recall("deployment checklist production", 5);
    assert!(hits[0].text.contains("checklist"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn cache_ttl_expires_old_entries() {
    let path = temp_db("ttl");
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(path.to_str().unwrap()));
    let cache = EmbeddingCache::new(store, Arc::new(LocalEmbedder::new()));
    cache.store("how to debounce", "use setTimeout").unwrap();
    assert!(cache.lookup("how to debounce", None).hit);
    // Backdate the entry past the 7-day TTL, then lookup must miss and evict.
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute(
            "UPDATE cache SET last_hit = '2020-01-01T00:00:00.000Z'",
            [],
        )
        .unwrap();
    }
    assert!(!cache.lookup("how to debounce", None).hit);
    assert_eq!(cache.stats()["totalEntries"], 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn hostile_queries_do_not_error() {
    let path = temp_db("hostile");
    let mem = semantic(&path);
    mem.add("User prefers direct answers", "test");
    for q in [
        "\"unclosed quote",
        "prefers OR NEAR(direct answers)",
        "direct* AND (answers OR",
        "'; DROP TABLE facts; --",
        "100% _underscore_ \\backslash",
        "emoji \u{1F600} query \u{65E5}\u{672C}\u{8A9E}",
        "",
        "!!! ??? ...",
        "a",
    ] {
        let _ = mem.recall(q, 5); // must not panic or error
    }
    // Table still intact and recall still works after the injection attempt.
    assert_eq!(mem.all(10).len(), 1);
    assert!(!mem.recall("preference", 5).is_empty());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn episodic_compression_wired_over_capacity() {
    let path = temp_db("compress");
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(path.to_str().unwrap()));
    let mut mem = EpisodicMemory::new(store);
    mem.max_episodes = 12;
    for i in 0..13 {
        mem.add(
            &format!("raw event number {} happened", i),
            &format!("Event {} summary sentence.", i),
            0.5,
        );
    }
    let recent = mem.recent(50);
    assert!(recent.len() <= 12, "count {} over capacity", recent.len());
    assert!(
        recent.iter().any(|e| e.summary.starts_with("Compressed")),
        "oldest episodes should be compressed, got: {:?}",
        recent.iter().map(|e| &e.summary).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_file(&path);
}
