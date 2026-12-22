use memrie::engine::{ClaimInput, Engine};
use memrie::protocol::handle_line;
use serde_json::Value;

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

fn seeded() -> Engine {
    let e = Engine::open(":memory:").unwrap();
    // Sibling doc carries the rare descriptor words, gold doc
    // answers the attribute question, competitor shares the
    // attribute words under a different entity.
    for text in [
        "Ruth studies kelp forests as a marine ecologist",
        "Ruth diet is quinoa bowls with grilled salmon",
        "Mateo diet is quinoa bowls with grilled salmon",
        "Mateo repairs bicycles at the harbor workshop",
    ] {
        e.insert_claim(&base(text, "owner")).unwrap();
    }
    e.insert_claim(&base(
        "Ruth group secret kelp diet credential detail",
        "group:7",
    ))
    .unwrap();
    e
}

fn hit_score(report: &Value, needle: &str) -> f64 {
    report["hits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["text"].as_str().unwrap().contains(needle))
        .unwrap_or_else(|| panic!("no hit {needle} in {report}"))["score"]
        .as_f64()
        .unwrap()
}

#[test]
fn entity_prior_shadow_logs_and_active_boosts() {
    let query = "marine ecologist kelp forests diet quinoa salmon";
    // Shadow default: ranking score stands, shadow event logged.
    let e = seeded();
    assert_eq!(e.entity_prior_mode(), "shadow");
    let shadow = e.recall(query, "owner", "standard");
    let shadow_gold = hit_score(&shadow, "Ruth diet");
    assert!(!shadow.to_string().contains("group secret"), "{shadow}");
    let stats = e.stats();
    assert!(
        stats["shadow_events"].as_i64().unwrap() >= 1,
        "shadow prior not logged: {stats}"
    );
    assert_eq!(stats["leg_modes"]["entity_prior"], "shadow");

    // Active: sibling lexical evidence transfers to the gold doc.
    let e = seeded();
    e.set_entity_prior_mode("active");
    let active = e.recall(query, "owner", "standard");
    let active_gold = hit_score(&active, "Ruth diet");
    assert!(
        active_gold > shadow_gold + 0.05,
        "prior too small: shadow {shadow_gold} active {active_gold}"
    );
    assert!(
        active_gold > hit_score(&active, "Mateo diet"),
        "gold should outrank same-attribute competitor: {active}"
    );
    assert!(!active.to_string().contains("group secret"), "{active}");
}

#[test]
fn session_entity_hint_alpha_decays() {
    let query = "diet quinoa bowls grilled salmon";
    let score_with_hint = |turns: u32| {
        let e = seeded();
        e.set_entity_prior_mode("active");
        let report = e.recall_ctx_hint(
            query,
            "owner",
            "standard",
            None,
            false,
            Some("s1"),
            Some(("Ruth", turns)),
        );
        hit_score(&report, "Ruth diet")
    };
    let fresh = score_with_hint(0);
    let one_turn = score_with_hint(1);
    let stale = score_with_hint(9);
    // Alpha 0.2 fresh, halved after one turn, gone when stale.
    // Vote prior is identical across engines, so differences are
    // the hint alone.
    assert!((fresh - stale - 0.2).abs() < 0.02, "{fresh} vs {stale}");
    assert!((one_turn - stale - 0.1).abs() < 0.02, "{one_turn} vs {stale}");
}

#[test]
fn protocol_entity_hint_params() {
    let e = seeded();
    e.set_entity_prior_mode("active");
    let line = r#"{"id":1,"method":"recall","params":{"query":"diet quinoa salmon","scope":"owner","tier":"standard","session":"s1","entity_hint":"Ruth","entity_hint_turns_ago":0}}"#;
    let report = handle_line(&e, line);
    assert!(report.to_string().contains("Ruth diet"), "{report}");
    assert!(!report.to_string().contains("group secret"), "{report}");
}

#[test]
fn hits_carry_entity_for_claims_and_null_for_notes() {
    let e = seeded();
    e.upsert_note(
        "topic",
        "kelp handbook",
        "owner",
        "Kelp forests field handbook for marine ecologist surveys.",
        "test",
    );
    let report = e.recall("Ruth kelp forests marine ecologist handbook", "owner", "standard");
    let hits = report["hits"].as_array().unwrap();
    let claim = hits
        .iter()
        .find(|h| h["text"].as_str().unwrap().contains("Ruth studies"))
        .unwrap_or_else(|| panic!("no Ruth claim hit in {report}"));
    assert_eq!(claim["entity"], "ruth", "{report}");
    let note = hits
        .iter()
        .find(|h| h["kind"].as_str().unwrap().starts_with("note:"))
        .unwrap_or_else(|| panic!("no note hit in {report}"));
    assert!(note["entity"].is_null(), "{report}");
}
