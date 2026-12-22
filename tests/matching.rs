// Phase B matching tests: hybrid lexical (Ceraa weights + evidence
// gate) and semantic (Ternlight chunk cosine) ranking over claims,
// notes, and episodes. Parity fixtures adapt the Ceraa matcher tests
// (internal/config/memorymatch_test.go) to engine documents; the
// paraphrase fixture is the 20-query bench from examples/embed_bench.rs.

use memrie::engine::{ClaimInput, Engine};
use memrie::protocol::handle_line;
use serde_json::Value;

fn engine() -> Engine {
    Engine::open(":memory:").unwrap()
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

fn claim(e: &Engine, text: &str, scope: &str) -> String {
    claim_full(e, text, scope, 1, None)
}

fn claim_full(e: &Engine, text: &str, scope: &str, trust: i64, recorded_at: Option<i64>) -> String {
    e.insert_claim(&ClaimInput {
        kind: "fact".into(),
        text: text.into(),
        scope: scope.into(),
        source: "test".into(),
        confidence: 0.9,
        trust,
        recorded_at,
        ..Default::default()
    })
    .unwrap()
    .0
    .id
}

fn episode(e: &Engine, summary: &str, scope: &str, session: Option<&str>) -> String {
    e.insert_episode(summary, "", scope, session, 0.5, None)
}

fn filler_episodes(e: &Engine, n: usize) {
    for i in 0..n {
        episode(
            e,
            &format!("routine filler about deploys and builds and checks and notes variant {i}"),
            "owner",
            Some(&format!("filler-{i}")),
        );
    }
}

fn hit_texts(result: &Value) -> Vec<String> {
    result["hits"]
        .as_array()
        .map(|hits| {
            hits.iter()
                .map(|h| h["text"].as_str().unwrap_or_default().to_string())
                .collect()
        })
        .unwrap_or_default()
}

// ── paraphrase recall ───────────────────────────────────────────────

const DOCS: [&str; 20] = [
    "User prefers dark mode interface and blue accent colour",
    "Project deadline moved to Friday, client wants delivery earlier",
    "Password reset flow broken, login fails after email link",
    "Refund policy: money returned within fourteen days",
    "Database migration to Postgres planned for the billing service",
    "User dislikes em dashes in writing, use commas instead",
    "Wake relay uses public Nostr relays, no Cloudflare quota burn",
    "Small models around 30B fumble lexical matching recommendations",
    "Bond memory file carries standing user facts and rules",
    "Tunnel sleeps after twenty minutes idle, wakes on private message",
    "Provider model lists fetched live, no hardcoded catalogues",
    "Goal close notes save findings and reusable scripts",
    "Telegram mini app is the single interface, reply keyboard retired",
    "Security audit found group leakage risk in memory scope",
    "Binary releases verified with checksums and asset sizes",
    "Teammates based in Nigeria, Germany, Canada, Japan and Australia, each in their local timezone",
    "Resume written first person, every repository linked",
    "Compaction harvest writes rules corrections decisions preferences",
    "Hot delta sticky note carries corrections past cache seam",
    "Faze storage engine production compatibility is hard constraint",
];

const QUERIES: [(&str, usize); 20] = [
    ("he likes a dark theme with blue highlights", 0),
    ("when must the work be handed over now", 1),
    ("cannot sign in, credential recovery link fails", 2),
    ("how do I get my cash back", 3),
    ("moving billing data store to a new SQL engine", 4),
    ("avoid long dash punctuation in prose", 5),
    ("waking the dashboard without burning CDN allowance", 6),
    ("tiny language models struggle with keyword suggestions", 7),
    ("where do permanent facts about the person live", 8),
    ("connection goes dormant when unused, revives on DM", 9),
    ("fetch available models from provider, nothing baked in", 10),
    ("document findings when finishing an objective", 11),
    ("one UI surface in Telegram, keyboard buttons gone", 12),
    ("private facts leaking into group chats", 13),
    ("verify release artifacts hashes before shipping", 14),
    ("which countries and timezones are the teammates in", 15),
    ("CV in his own voice with repo links", 16),
    ("folding a session captures durable lessons", 17),
    ("corrections ride tail without busting prefix cache", 18),
    ("on-disk format must not break existing stores", 19),
];

#[test]
fn paraphrase_recall_at_1() {
    let e = engine();
    let at = now_ms();
    for doc in DOCS {
        claim_full(&e, doc, "owner", 1, Some(at));
    }
    let mut top1 = 0;
    for (query, expected) in QUERIES {
        let hits = hit_texts(&e.recall(query, "owner", "standard"));
        if hits.first().map(|t| t.as_str()) == Some(DOCS[expected]) {
            top1 += 1;
        } else {
            eprintln!("paraphrase miss q={query:?} expected {:?} got {:?}", DOCS[expected], hits.first());
        }
    }
    // Temporal-fix ep4 measures 17/20 here (vocabgrow was 18/20);
// the swap buys temporal structured 0.310 to 0.700 and bench2k
    // gains, this fixture is the named cost.
    assert!(top1 >= 17, "paraphrase recall@1 {top1}/20, want >= 17");
}

#[test]
fn paraphrase_match_admits_without_shared_words() {
    let e = engine();
    claim(&e, "User prefers dark mode interface and blue accent colour", "owner");
    claim(&e, "Deploy pipeline uses GitHub Actions for releases", "owner");
    let matched = e.match_query("he likes a dark theme with blue highlights", "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert!(
        texts.first().map(|t| t.contains("dark mode")).unwrap_or(false),
        "{matched}"
    );
    // The hit carries its semantic evidence.
    let cosine = matched["hits"][0]["cosine"].as_f64().unwrap_or(0.0);
    assert!(cosine >= 0.12, "cosine {cosine}");
}

// ── Ceraa parity fixtures ───────────────────────────────────────────

#[test]
fn parity_ranks_the_right_summary() {
    let e = engine();
    episode(&e, "Planned the og3.6 streamleap cutover: new provider config, fallback ordering, and the swap plan.", "owner", Some("tg-a"));
    episode(&e, "Rebuilt the bot after the sandbox recycle: watchdog restart, pid checks, and the poller fix.", "owner", Some("tg-b"));
    episode(&e, "Discussed the audiobook noise floor targets and the easy mode then aggressive mode detector order.", "owner", Some("tg-c"));
    let matched = e.match_query("what did we decide about the streamleap cutover", "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert!(texts.first().map(|t| t.contains("streamleap")).unwrap_or(false), "{matched}");
    // The identifier itself surfaces the episode through the entity leg.
    let by_id = e.match_query("og3.6", "owner", "standard", &[]);
    assert!(hit_texts(&by_id).iter().any(|t| t.contains("streamleap")), "{by_id}");
}

#[test]
fn parity_silence_when_nothing_fits() {
    let e = engine();
    episode(&e, "Rebuilt the bot after the sandbox recycle: watchdog restart and pid checks.", "owner", Some("tg-a"));
    let matched = e.match_query("what is the weather tomorrow", "owner", "standard", &[]);
    assert_eq!(hit_texts(&matched).len(), 0, "{matched}");
}

#[test]
fn parity_single_shared_term_tiny_corpus_gated_in_match_not_recall() {
    let e = engine();
    episode(&e, "The kern deploy plan and its build steps.", "owner", Some("tg-a"));
    let matched = e.match_query("kern", "owner", "standard", &[]);
    assert_eq!(hit_texts(&matched).len(), 0, "lone shared word must stay silent: {matched}");
    let recalled = e.recall("kern", "owner", "standard");
    assert!(hit_texts(&recalled).iter().any(|t| t.contains("kern")), "{recalled}");
}

#[test]
fn parity_single_rare_term_surfaces() {
    let e = engine();
    filler_episodes(&e, 12);
    episode(&e, "zorb pipeline audit notes and routine filler", "owner", Some("tg-rare"));
    let matched = e.match_query("zorb", "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert!(texts.first().map(|t| t.contains("zorb")).unwrap_or(false), "{matched}");
}

#[test]
fn parity_lone_synonym_stays_gated() {
    let e = engine();
    filler_episodes(&e, 12);
    episode(&e, "an audit of the retention policy", "owner", Some("tg-audit"));
    let matched = e.match_query("check", "owner", "standard", &[]);
    assert_eq!(hit_texts(&matched).len(), 0, "lone synonym hit must stay silent: {matched}");
}

#[test]
fn synonym_expansion_admits_multi_term() {
    let e = engine();
    filler_episodes(&e, 12);
    episode(&e, "audit the page click flow before release", "owner", Some("tg-a"));
    // verify->audit, browser->page, upload->click through the clusters.
    let matched = e.match_query("verify browser upload", "owner", "standard", &[]);
    assert!(
        hit_texts(&matched).iter().any(|t| t.contains("audit the page")),
        "{matched}"
    );
}

#[test]
fn entity_name_surfaces_claim() {
    let e = engine();
    filler_episodes(&e, 6);
    claim(&e, "Minara deploy checklist lives in the runbook", "owner");
    for query in ["Minara", "minara"] {
        let matched = e.match_query(query, "owner", "standard", &[]);
        assert!(
            hit_texts(&matched).iter().any(|t| t.contains("Minara")),
            "{query}: {matched}"
        );
    }
}

#[test]
fn parity_recent_outranks_stale() {
    let e = engine();
    let now = now_ms();
    e.insert_episode(
        "deploy release steps for the web tier alpha",
        "",
        "owner",
        Some("s-old"),
        0.5,
        Some(now - 60 * 86_400_000),
    );
    e.insert_episode(
        "deploy release steps for the web tier beta",
        "",
        "owner",
        Some("s-cur"),
        0.5,
        Some(now - 3_600_000),
    );
    let matched = e.match_query("deploy release steps", "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert_eq!(texts.len(), 2, "{matched}");
    assert!(texts[0].contains("beta"), "recent must lead: {texts:?}");
}

#[test]
fn usage_demotion_applies_before_the_cap() {
    // Identical text, as in the Ceraa fixture: only recency, then usage
    // demotion, can reorder these.
    let e = engine();
    let now = now_ms();
    let mut ids = Vec::new();
    for i in 0..6 {
        ids.push(e.insert_episode(
            "streamleap cutover router billing",
            "",
            "owner",
            Some(&format!("usage-{i}")),
            0.5,
            Some(now - (6 - i as i64) * 1000),
        ));
    }
    let sessions = |result: &Value| -> Vec<String> {
        result["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["session"].as_str().unwrap_or_default().to_string())
            .collect()
    };
    let query = "streamleap cutover router billing";
    let baseline = e.match_query(query, "owner", "small", &[]);
    let baseline_sessions = sessions(&baseline);
    assert_eq!(baseline_sessions.len(), 5, "small tier cap: {baseline}");
    assert_eq!(baseline_sessions[0], "usage-5", "newest leads: {baseline_sessions:?}");
    assert!(!baseline_sessions.iter().any(|s| s == "usage-0"));

    // Show the newest three more times without it ever being opened:
    // usage demotion must cost it its slot, refilled by the oldest.
    let others: Vec<String> = ids[..5].to_vec();
    for _ in 0..3 {
        e.match_query(query, "owner", "small", &others);
    }
    let weighted = e.match_query(query, "owner", "small", &[]);
    let weighted_sessions = sessions(&weighted);
    assert_eq!(weighted_sessions.len(), 5, "{weighted}");
    assert!(
        !weighted_sessions.iter().any(|s| s == "usage-5"),
        "ignored entry still holds a slot: {weighted_sessions:?}"
    );
    assert!(
        weighted_sessions.iter().any(|s| s == "usage-0"),
        "cap must refill: {weighted_sessions:?}"
    );

    // Opening it through recall lifts the demotion.
    e.recall(query, "owner", "large");
    let reopened = e.match_query(query, "owner", "small", &[]);
    assert!(
        sessions(&reopened).iter().any(|s| s == "usage-5"),
        "{reopened}"
    );
}

#[test]
fn trust_weight_reorders_close_calls() {
    let e = engine();
    let at = now_ms();
    claim_full(&e, "storage engine choice for billing alpha", "owner", 0, Some(at));
    claim_full(&e, "storage engine choice for billing beta", "owner", 5, Some(at));
    let matched = e.match_query("storage engine billing", "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert!(texts.first().map(|t| t.contains("beta")).unwrap_or(false), "{texts:?}");
}

#[test]
fn tier_caps_and_per_source_caps() {
    let e = engine();
    for i in 0..10 {
        claim(&e, &format!("deploy release steps for tier variant{i}"), "owner");
    }
    let small = e.match_query("deploy release steps", "owner", "small", &[]);
    assert!(hit_texts(&small).len() <= 5, "{small}");
    assert!(small["tokens"].as_u64().unwrap() <= 400, "{small}");

    let e = engine();
    for i in 0..4 {
        e.upsert_note("topic", &format!("deploy note {i}"), "owner", "deploy release steps and checks", "test");
        episode(&e, &format!("deploy release steps episode {i}"), "owner", Some("same-session"));
    }
    episode(&e, "deploy release steps other session", "owner", Some("other-session"));
    let matched = e.match_query("deploy release steps", "owner", "large", &[]);
    let hits = matched["hits"].as_array().unwrap();
    let notes = hits.iter().filter(|h| h["kind"].as_str().unwrap().starts_with("note:")).count();
    assert!(notes <= 2, "note cap: {matched}");
    let same_session = hits
        .iter()
        .filter(|h| h["kind"] == "episode" && h["session"] == "same-session")
        .count();
    assert!(same_session <= 2, "per-session episode cap: {matched}");
}

// ── scope privacy before top-k ──────────────────────────────────────

#[test]
fn semantic_scope_displacement_both_directions() {
    let e = engine();
    // One owner claim reachable only by paraphrase; thirty group claims
    // carrying the query's exact words. The group rows must not
    // displace the owner hit from the small-tier block, nor leak.
    claim(&e, "User prefers dark mode interface and blue accent colour", "owner");
    for i in 0..30 {
        claim(
            &e,
            &format!("he likes a dark theme with blue highlights variant{i}"),
            "group:42",
        );
    }
    let query = "he likes a dark theme with blue highlights";
    let owner = e.match_query(query, "owner", "small", &[]);
    let owner_text = owner["text"].as_str().unwrap();
    assert!(owner_text.contains("dark mode interface"), "{owner}");
    assert!(!owner_text.contains("variant"), "group leaked to owner: {owner}");

    let group = e.match_query(query, "group:42", "small", &[]);
    let group_text = group["text"].as_str().unwrap();
    assert!(group_text.contains("variant"), "{group}");
    assert!(!group_text.contains("dark mode interface"), "owner leaked to group: {group}");

    // Episodes obey the same isolation on both legs.
    episode(&e, "owner episode about the dark theme rollout", "owner", Some("s1"));
    episode(&e, "group episode about the dark theme rollout", "group:42", Some("s2"));
    let owner_recall = e.recall("dark theme rollout episode", "owner", "standard");
    assert!(!owner_recall.to_string().contains("group episode"), "{owner_recall}");
    let group_recall = e.recall("dark theme rollout episode", "group:42", "standard");
    assert!(!group_recall.to_string().contains("owner episode"), "{group_recall}");
}

// ── chunk vectors, backfill, lifecycle ──────────────────────────────

#[test]
fn long_note_chunk_vectors_find_the_needle() {
    let e = engine();
    let mut body = String::new();
    for i in 0..120 {
        body.push_str(&format!(
            "gardening notes entry {i} about soil watering sunlight pruning compost mulch beds seasons. "
        ));
    }
    body.push_str("The quokka telemetry calibration window opens at dawn for the marsupial sensor array.");
    e.upsert_note("topic", "field handbook", "owner", &body, "test");
    claim(&e, "gardening soil watering schedule for spring beds", "owner");

    let stats = e.stats();
    assert!(
        stats["vectors"].as_i64().unwrap() >= 10,
        "long note must store chunk vectors, not one pooled vector: {stats}"
    );
    let recalled = e.recall("quokka telemetry calibration dawn", "owner", "standard");
    let hits = recalled["hits"].as_array().unwrap();
    assert!(
        hits.first().map(|h| h["kind"] == "note:topic").unwrap_or(false),
        "{recalled}"
    );
    let cosine = hits[0]["cosine"].as_f64().unwrap_or(0.0);
    assert!(cosine > 0.3, "best-chunk cosine {cosine} must not be diluted");
}

#[test]
fn legacy_rows_backfill_vectors_on_search() {
    let path = std::env::temp_dir().join(format!("memrie-matching-backfill-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    {
        let e = Engine::open(path.to_str().unwrap()).unwrap();
        claim(&e, "User prefers dark mode interface and blue accent colour", "owner");
        claim(&e, "Deploy pipeline uses GitHub Actions for releases", "owner");
    }
    // Simulate a pre-Phase-B database: no stored vectors at all.
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute("DELETE FROM engine_vectors", []).unwrap();
    }
    let e = Engine::open(path.to_str().unwrap()).unwrap();
    assert_eq!(e.stats()["vectors"], 0);
    let recalled = e.recall("he likes a dark theme with blue highlights", "owner", "standard");
    assert!(
        hit_texts(&recalled).first().map(|t| t.contains("dark mode")).unwrap_or(false),
        "{recalled}"
    );
    assert!(e.stats()["vectors"].as_i64().unwrap() >= 2, "backfill must persist vectors");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn forgotten_and_superseded_semantic_lifecycle() {
    let e = engine();
    claim(&e, "User prefers dark mode interface and blue accent colour", "owner");
    e.forget("owner", "User prefers dark mode interface and blue accent colour");
    let recalled = e.recall("he likes a dark theme with blue highlights", "owner", "standard");
    assert_eq!(hit_texts(&recalled).len(), 0, "forgotten must not resurface semantically: {recalled}");

    let e = engine();
    e.harvest(None, "owner", "## Memory Harvest\n- preference: editor = nano\n", None);
    e.harvest(None, "owner", "## Memory Harvest\n- correction: editor = vim\n", None);
    let matched = e.match_query("editor nano", "owner", "standard", &[]);
    assert!(!matched["text"].as_str().unwrap().contains("nano"), "superseded in match: {matched}");
    let recalled = e.recall("editor nano", "owner", "standard");
    assert!(recalled.to_string().contains("superseded"), "{recalled}");
}

#[test]
fn protocol_episode_roundtrip() {
    let e = engine();
    let stored = handle_line(
        &e,
        &serde_json::json!({
            "id": 1, "method": "episode",
            "params": {"summary": "streamleap cutover finished", "raw": "swap plan executed",
                       "scope": "owner", "session": "s1"}
        })
        .to_string(),
    );
    assert_eq!(stored["ok"], true, "{stored}");
    let matched = handle_line(
        &e,
        r#"{"id":2,"method":"match","query":"streamleap cutover","scope":"owner","session":"s1"}"#,
    );
    assert!(matched["result"]["text"].as_str().unwrap().contains("streamleap"), "{matched}");
    let group = handle_line(
        &e,
        r#"{"id":3,"method":"match","query":"streamleap cutover","scope":"group:1"}"#,
    );
    assert_eq!(group["result"]["text"].as_str().unwrap(), "", "{group}");
}

#[test]
fn store_and_engine_share_episodes_table() {
    use memrie::mem::episodic::EpisodicMemory;
    use memrie::store::{SqliteStore, Store};
    use std::sync::Arc;

    let path = std::env::temp_dir().join(format!("memrie-matching-interop-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let path_str = path.to_str().unwrap().to_string();
    // Store first (pre-scope schema), then engine migrates it.
    let store: Arc<dyn Store> = Arc::new(SqliteStore::new(&path_str));
    let episodic = EpisodicMemory::with_local(store);
    episodic.add(
        "raw log: streamleap cutover swap executed",
        "streamleap cutover finished",
        0.9,
    );
    let e = Engine::open(&path_str).unwrap();
    // Legacy store episodes default to owner scope: visible to owner,
    // never to a group, and backfilled with chunk vectors on search.
    let matched = e.match_query("streamleap cutover", "owner", "standard", &[]);
    assert!(hit_texts(&matched).iter().any(|t| t.contains("streamleap")), "{matched}");
    let group = e.match_query("streamleap cutover", "group:42", "standard", &[]);
    assert_eq!(hit_texts(&group).len(), 0, "{group}");
    // Engine-written episodes are visible through the store search too.
    e.insert_episode("billing migration rehearsal done", "", "owner", Some("s9"), 0.5, None);
    let hits = episodic.search("billing migration rehearsal", 5);
    assert!(hits.iter().any(|h| h.summary.contains("billing migration")), "{hits:?}");
    let _ = std::fs::remove_file(&path);
}
