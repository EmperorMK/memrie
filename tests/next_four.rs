use memrie::engine::{ClaimInput, Engine};
use memrie::protocol::handle_line;

fn engine() -> Engine {
    Engine::open(":memory:").unwrap()
}

fn insert(e: &Engine, input: ClaimInput) -> String {
    e.insert_claim(&input).unwrap().0.id
}

fn base(text: &str, scope: &str) -> ClaimInput {
    ClaimInput {
        kind: "fact".into(),
        text: text.into(),
        scope: scope.into(),
        source: "test".into(),
        confidence: 0.9,
        trust: 1,
        ..Default::default()
    }
}

const JAN: i64 = 1_767_225_600_000;
const MAR: i64 = 1_772_323_200_000;
const JUN: i64 = 1_780_272_000_000;

#[test]
fn temporal_supersession_window_and_as_of() {
    let e = engine();
    insert(&e, ClaimInput {
        key: Some("editor".into()),
        text: "User editor is Vim for daily coding work".into(),
        valid_from: Some(JAN),
        recorded_at: Some(JAN),
        ..base("", "owner")
    });
    insert(&e, ClaimInput {
        key: Some("editor".into()),
        text: "User editor is Helix for daily coding work".into(),
        valid_from: Some(MAR),
        recorded_at: Some(MAR),
        ..base("", "owner")
    });
    // As-of February: Vim valid, Helix not yet.
    let feb = e.recall_as_of("editor daily coding", "owner", "standard", JAN + 86_400_000, false);
    let text = feb.to_string();
    assert!(text.contains("Vim"), "{text}");
    assert!(!text.contains("Helix"), "{text}");
    assert_eq!(feb["historical"], true);
    assert!(feb["hits"][0]["valid_to"].as_i64().unwrap() == MAR);
    // As-of June: Helix current, Vim window closed.
    let jun = e.recall_as_of("editor daily coding", "owner", "standard", JUN, false);
    assert!(jun.to_string().contains("Helix"));
    assert!(!jun.to_string().contains("Vim"));
    // Before anything existed: empty, not nearest.
    let before = e.recall_as_of("editor daily coding", "owner", "standard", JAN - 86_400_000, false);
    assert_eq!(before["hits"].as_array().unwrap().len(), 0, "{before}");
    // Timeline shows both windows ordered.
    let tl = e.timeline("owner", "editor");
    let versions = tl["versions"].as_array().unwrap();
    assert_eq!(versions.len(), 2);
    assert!(versions[0]["text"].as_str().unwrap().contains("Vim"));
    assert_eq!(versions[0]["valid_to"].as_i64().unwrap(), MAR);
    assert!(versions[1]["valid_to"].is_null());
}

#[test]
fn temporal_forgotten_only_in_explicit_history() {
    let e = engine();
    let id = insert(&e, ClaimInput {
        text: "temporary staging password hint is blue falcon".into(),
        recorded_at: Some(JAN),
        ..base("", "owner")
    });
    e.forget("owner", &id);
    let asof = e.recall_as_of("staging password hint falcon", "owner", "standard", JAN + 1000, false);
    assert!(!asof.to_string().contains("blue falcon"), "{asof}");
    let history = e.recall_as_of("staging password hint falcon", "owner", "standard", JAN + 1000, true);
    let text = history.to_string();
    assert!(text.contains("blue falcon"), "{text}");
    assert!(text.contains("forgotten"), "{text}");
    // Default recall never resurfaces it.
    assert!(!e.recall("staging password hint", "owner", "standard").to_string().contains("falcon"));
}

#[test]
fn temporal_backfilled_valid_from_before_recorded() {
    let e = engine();
    insert(&e, ClaimInput {
        key: Some("city".into()),
        text: "User home city is Berlin for residence".into(),
        valid_from: Some(JAN),
        recorded_at: Some(JUN),
        ..base("", "owner")
    });
    let feb = e.recall_as_of("home city residence Berlin", "owner", "standard", JAN + 86_400_000, false);
    assert!(feb.to_string().contains("Berlin"), "{feb}");
    assert_eq!(feb["hits"][0]["recorded_at"].as_i64().unwrap(), JUN);
}

#[test]
fn edges_second_hop_shadow_then_active() {
    let e = engine();
    // Seed matches query; neighbour shares no query words, linked by
    // co-session + co-entity through the rare name Zorblax.
    insert(&e, ClaimInput {
        session: Some("s1".into()),
        text: "Tunnel sleeps after twenty minutes idle Zorblax".into(),
        ..base("", "owner")
    });
    insert(&e, ClaimInput {
        session: Some("s1".into()),
        text: "Wake splash page publishes signed ephemeral event Zorblax".into(),
        ..base("", "owner")
    });
    insert(&e, ClaimInput {
        session: Some("s2".into()),
        text: "Group secret Zorblax splash credential detail".into(),
        ..base("", "group:7")
    });
    let report = e.consolidate();
    assert!(report["curator"]["edges"]["total"].as_i64().unwrap() > 0, "{report}");
    // Shadow default: neighbour reported, not injected.
    let shadow = e.match_query("tunnel sleeps idle minutes", "owner", "standard", &[]);
    assert!(!shadow["text"].as_str().unwrap().contains("splash"), "{shadow}");
    assert!(
        shadow["shadow_edge_hits"].to_string().contains("splash"),
        "shadow edge hits: {shadow}"
    );
    assert!(!shadow.to_string().contains("Group secret"), "scope leak: {shadow}");
    // Active: neighbour injected below direct hit.
    e.set_leg_modes("active", "shadow", "shadow");
    let active = e.match_query("tunnel sleeps idle minutes", "owner", "standard", &[]);
    let text = active["text"].as_str().unwrap();
    assert!(text.contains("splash"), "{active}");
    assert!(!active.to_string().contains("Group secret"));
    let hits = active["hits"].as_array().unwrap();
    let edge = hits.iter().find(|h| h["leg"] == "edge").expect("edge hit");
    let direct = hits.iter().find(|h| h["leg"] != "edge").expect("direct hit");
    assert!(edge["score"].as_f64().unwrap() < direct["score"].as_f64().unwrap());
}

#[test]
fn alias_explicit_confirm_expands_only_active() {
    let e = engine();
    insert(&e, base("Memrie also known as Memri stores agent memory claims", "owner"));
    insert(&e, base("Memrie hybrid recall uses semantic vectors daily", "owner"));
    insert(&e, base("Memri group only alias target secret", "group:7"));
    e.consolidate();
    // Shadow: expansion logged, recall unchanged shape.
    let shadow = e.recall("Memri", "owner", "standard");
    assert!(!shadow.to_string().contains("group only"), "{shadow}");
    e.set_leg_modes("shadow", "active", "shadow");
    let active = e.recall("Memri", "owner", "standard");
    assert!(active.to_string().contains("hybrid recall"), "{active}");
    assert!(!active.to_string().contains("group only"), "scope leak: {active}");
    // Rejected alias stops expansion.
    e.alias_control("owner", "Memrie", "Memri", "reject");
    let rejected = e.recall("Memri", "owner", "standard");
    assert!(!rejected["hits"].to_string().contains("hybrid recall"), "{rejected}");
}

#[test]
fn feedback_multiplier_clamped_and_constraint_exempt() {
    let e = engine();
    let id = insert(&e, base("deploy checklist uses blue green rollout steps", "owner"));
    let rule_id = insert(&e, ClaimInput {
        kind: "constraint".into(),
        text: "never deploy on Friday afternoon ever".into(),
        ..base("", "owner")
    });
    // Shadow: corrections logged, ranking unchanged.
    for _ in 0..3 {
        e.feedback("owner", &id, "corrected", Some("s1"));
        e.feedback("owner", &rule_id, "corrected", Some("s1"));
    }
    let shadow = e.recall("deploy checklist rollout", "owner", "standard");
    assert!(shadow.to_string().contains("blue green"), "{shadow}");
    e.set_leg_modes("shadow", "shadow", "active");
    let active = e.recall("deploy checklist rollout", "owner", "standard");
    let hit = &active["hits"][0];
    assert!(hit["score"].as_f64().unwrap() > 0.0);
    // Constraint still surfaces despite corrections (exempt demotion).
    let rule = e.match_query("deploy Friday afternoon", "owner", "standard", &[]);
    assert!(rule["text"].as_str().unwrap().contains("never deploy"), "{rule}");
    // Unknown memory and bad outcome refused, scope-checked.
    assert_eq!(e.feedback("group:7", &id, "cited", None)["ok"], false);
    assert_eq!(e.feedback("owner", &id, "bogus", None)["ok"], false);
    let report = e.consolidate();
    assert!(report["curator"]["feedback"]["events"].as_i64().unwrap() > 0);
}

#[test]
fn protocol_timeline_feedback_alias_asof() {
    let e = engine();
    insert(&e, ClaimInput {
        key: Some("editor".into()),
        text: "User editor is Vim for coding".into(),
        valid_from: Some(JAN),
        recorded_at: Some(JAN),
        ..base("", "owner")
    });
    let tl = handle_line(&e, r#"{"id":1,"method":"timeline","params":{"scope":"owner","key":"editor"}}"#);
    assert_eq!(tl["ok"], true, "{tl}");
    assert!(tl.to_string().contains("Vim"));
    let asof = handle_line(
        &e,
        &format!(
            r#"{{"id":2,"method":"recall","params":{{"query":"editor coding","scope":"owner","as_of":{}}}}}"#,
            JAN + 1000
        ),
    );
    assert_eq!(asof["result"]["historical"], true, "{asof}");
    let alias = handle_line(
        &e,
        r#"{"id":3,"method":"alias","params":{"scope":"owner","canonical":"Memrie","alias":"Memri","action":"confirm"}}"#,
    );
    assert_eq!(alias["result"]["status"], "confirmed");
}

#[test]
fn migration_from_v07_schema() {
    let dir = std::env::temp_dir().join(format!("memrie-v07-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("old.db");
    let _ = std::fs::remove_file(&path);
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE claims (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, key TEXT, text TEXT NOT NULL,
                norm_hash TEXT NOT NULL, scope TEXT NOT NULL, source TEXT NOT NULL,
                session TEXT, confidence REAL NOT NULL DEFAULT 0.8,
                trust INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'active',
                supersedes TEXT, superseded_by TEXT, valid_from INTEGER,
                recorded_at INTEGER NOT NULL, usage INTEGER NOT NULL DEFAULT 0,
                author_id TEXT, opened INTEGER NOT NULL DEFAULT 0,
                reinforcement_count INTEGER NOT NULL DEFAULT 1,
                last_seen_at INTEGER NOT NULL DEFAULT 0,
                curator_flags TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO claims(id,kind,key,text,norm_hash,scope,source,confidence,trust,status,valid_from,recorded_at,last_seen_at)
            VALUES('old1','fact','editor','User editor is Vim coding','h1','owner','test',0.9,1,'superseded',1000,1000,1000);
            INSERT INTO claims(id,kind,key,text,norm_hash,scope,source,confidence,trust,status,valid_from,recorded_at,last_seen_at)
            VALUES('new1','fact','editor','User editor is Helix coding','h2','owner','test',0.9,1,'active',2000,2000,2000);
            UPDATE claims SET superseded_by='new1' WHERE id='old1';",
        )
        .unwrap();
    }
    let e = Engine::open(path.to_str().unwrap()).unwrap();
    let tl = e.timeline("owner", "editor");
    let versions = tl["versions"].as_array().unwrap();
    assert_eq!(versions.len(), 2, "{tl}");
    // Backfilled valid_to from successor valid_from.
    assert_eq!(versions[0]["valid_to"].as_i64().unwrap(), 2000);
    let stats = e.stats();
    assert!(stats["edges"].is_number());
    let _ = std::fs::remove_dir_all(&dir);
}
