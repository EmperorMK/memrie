use memrie::engine::{parse_harvest, tier_budget, visible_scopes, ClaimInput, Engine};
use memrie::protocol::handle_line;

fn engine() -> Engine {
    Engine::open(":memory:").unwrap()
}

fn claim(e: &Engine, kind: &str, key: Option<&str>, text: &str, scope: &str) {
    e.insert_claim(&ClaimInput {
        kind: kind.into(),
        key: key.map(|k| k.to_string()),
        text: text.into(),
        scope: scope.into(),
        source: "test".into(),
        confidence: 0.9,
        trust: 1,
        ..Default::default()
    })
    .unwrap();
}

#[test]
fn scope_visibility_matrix() {
    assert_eq!(visible_scopes("owner"), vec!["owner", "shared"]);
    assert_eq!(visible_scopes("group:42"), vec!["group:42", "shared"]);
    assert_eq!(visible_scopes("shared"), vec!["shared"]);
    assert_eq!(visible_scopes(""), vec!["owner", "shared"]);
}

#[test]
fn scope_isolation_both_directions() {
    let e = engine();
    claim(&e, "rule", None, "owner secret deploy key rotates weekly", "owner");
    claim(&e, "rule", None, "group deploy key rotates monthly", "group:42");
    claim(&e, "fact", None, "shared deploy key policy is public", "shared");

    let owner = e.match_query("deploy key rotates", "owner", "standard", &[]);
    let owner_text = owner["text"].as_str().unwrap();
    assert!(owner_text.contains("owner secret"), "{owner_text}");
    assert!(!owner_text.contains("group deploy"), "group leaked to owner: {owner_text}");
    assert!(owner_text.contains("shared deploy"), "{owner_text}");

    let group = e.match_query("deploy key rotates", "group:42", "standard", &[]);
    let group_text = group["text"].as_str().unwrap();
    assert!(group_text.contains("group deploy"), "{group_text}");
    assert!(!group_text.contains("owner secret"), "owner leaked to group: {group_text}");
    assert!(group_text.contains("shared deploy"), "{group_text}");

    let other_group = e.match_query("deploy key rotates", "group:99", "standard", &[]);
    let og = other_group["text"].as_str().unwrap();
    assert!(!og.contains("group deploy") && !og.contains("owner secret"), "{og}");

    // Bond and hot delta obey the same isolation.
    let bond = e.bond("group:42", "standard");
    assert!(!bond["text"].as_str().unwrap().contains("owner secret"));
    let hot = e.hot_delta("owner", 0, &[], "standard");
    assert!(!hot["text"].as_str().unwrap().contains("group deploy"));
    // Recall too.
    let recall = e.recall("deploy key", "group:42", "standard");
    assert!(!recall.to_string().contains("owner secret"));
}

#[test]
fn scope_filter_before_ranking_limit() {
    // Many high-scoring out-of-scope rows must not displace in-scope hits.
    let e = engine();
    for i in 0..30 {
        claim(&e, "fact", None, &format!("zebra zebra zebra group fact {i}"), "group:42");
    }
    claim(&e, "fact", None, "zebra owner fact", "owner");
    let hits = e.match_query("zebra owner", "owner", "small", &[]);
    assert!(hits["text"].as_str().unwrap().contains("zebra owner fact"), "{hits}");
}

#[test]
fn harvest_parser_labels_and_section() {
    let summary = "Some prose\n- rule: this outside line is ignored\n\n## Memory Harvest\n- rule: never push without approval\n- correction: editor = vim not nano\n**decision:** storage uses faze\n[preference] likes dark mode\n- preference: (key: theme) blue accents\n\n## Other\n- rule: also ignored\n";
    let lines = parse_harvest(summary);
    assert_eq!(lines.len(), 5, "{lines:?}");
    assert_eq!(lines[0].kind, "rule");
    assert_eq!(lines[1].key.as_deref(), Some("editor"));
    assert_eq!(lines[2].kind, "decision");
    assert_eq!(lines[4].key.as_deref(), Some("theme"));
    // No heading: labeled lines anywhere parse.
    assert_eq!(parse_harvest("- rule: a\nprose\n- decision: b").len(), 2);
}

#[test]
fn key_supersession_and_correction() {
    let e = engine();
    let report = e.harvest(Some("s1"), "owner", "## Memory Harvest\n- preference: editor = nano\n");
    assert_eq!(report.inserted.len(), 1);
    let report = e.harvest(Some("s2"), "owner", "## Memory Harvest\n- correction: editor = vim\n");
    assert_eq!(report.superseded.len(), 1, "{report:?}");
    let active = e.active_claims("owner");
    assert_eq!(active.len(), 1);
    assert!(active[0].text.contains("vim"));
    assert_eq!(active[0].source, "compaction-harvest");
    assert_eq!(active[0].session.as_deref(), Some("s2"));
    // Superseded stays in archive recall, marked.
    let recall = e.recall("editor nano", "owner", "standard");
    assert!(recall.to_string().contains("superseded"), "{recall}");
}

#[test]
fn undetermined_conflict_never_settled() {
    let e = engine();
    // Same key, same trust, both undated, different values.
    claim(&e, "preference", Some("editor"), "editor = vim", "owner");
    claim(&e, "preference", Some("editor"), "editor = emacs", "owner");
    let active = e.active_claims("owner");
    assert_eq!(active.len(), 2);
    assert!(active.iter().all(|c| c.status == "undetermined"), "{active:?}");
    let bond = e.bond("owner", "standard");
    let text = bond["text"].as_str().unwrap();
    assert!(text.contains("undetermined"), "{text}");
    assert!(text.contains("Do not assume"), "{text}");
    // A dominating claim (higher trust) settles it.
    e.insert_claim(&ClaimInput {
        kind: "preference".into(),
        key: Some("editor".into()),
        text: "editor = helix".into(),
        scope: "owner".into(),
        source: "user".into(),
        trust: 5,
        ..Default::default()
    })
    .unwrap();
    let active = e.active_claims("owner");
    assert_eq!(active.len(), 1);
    assert!(active[0].text.contains("helix"));
    assert_eq!(active[0].status, "active");
}

#[test]
fn resurrection_guard_and_forget() {
    let e = engine();
    e.harvest(None, "owner", "- rule: always use tabs for indentation\n");
    let forgotten = e.forget("owner", "always use tabs for indentation");
    assert_eq!(forgotten["count"], 1);
    // Same claim in a later compaction must not resurrect.
    let report = e.harvest(None, "owner", "- rule: always use tabs for indentation\n");
    assert_eq!(report.blocked_resurrections, 1, "{report:?}");
    assert!(e.active_claims("owner").is_empty());
    // Explicit correction may revert.
    let report = e.harvest(None, "owner", "- correction: always use tabs for indentation\n");
    assert_eq!(report.inserted.len(), 1, "{report:?}");
    // Forget in wrong scope does nothing.
    let forgotten = e.forget("group:42", "always use tabs for indentation");
    assert_eq!(forgotten["count"], 0);
    assert_eq!(e.active_claims("owner").len(), 1);
}

#[test]
fn dedupe_same_claim() {
    let e = engine();
    let r1 = e.harvest(None, "owner", "- rule: ship on fridays\n");
    let r2 = e.harvest(None, "owner", "- rule: ship on fridays\n");
    assert_eq!(r1.inserted.len(), 1);
    assert_eq!(r2.deduped, 1);
    assert_eq!(e.active_claims("owner").len(), 1);
}

#[test]
fn bond_manual_preservation_and_tiers() {
    let e = engine();
    e.set_bond_manual("owner", "# Bond\nManual standing text the user wrote.");
    for i in 0..40 {
        claim(&e, "rule", None, &format!("rule number {i} with some extra words to fill budget space"), "owner");
    }
    let small = e.bond("owner", "small");
    let text = small["text"].as_str().unwrap();
    assert!(text.contains("Manual standing text"), "{text}");
    assert!(small["tokens"].as_u64().unwrap() <= tier_budget("small").bond_tokens as u64 + 20, "{small}");
    let large = e.bond("owner", "large");
    assert!(large["text"].as_str().unwrap().contains("rule number 39"));
    // Deterministic: same state, same render and hash.
    assert_eq!(e.bond("owner", "small")["hash"], small["hash"]);
    // Manual survives consolidation and regeneration.
    e.consolidate();
    assert!(e.bond("owner", "standard")["text"].as_str().unwrap().contains("Manual standing text"));
}

#[test]
fn hot_delta_watermark_and_shown() {
    let e = engine();
    claim(&e, "preference", None, "likes tea", "owner");
    let wm = e.watermark("owner");
    std::thread::sleep(std::time::Duration::from_millis(2));
    claim(&e, "rule", None, "never deploy on friday", "owner");
    let hot = e.hot_delta("owner", wm, &[], "standard");
    let text = hot["text"].as_str().unwrap();
    assert!(text.contains("never deploy"), "{text}");
    assert!(!text.contains("likes tea"), "preference is not a hard claim: {text}");
    let id = hot["claims"][0]["id"].as_str().unwrap().to_string();
    let hot2 = e.hot_delta("owner", wm, &[id], "standard");
    assert_eq!(hot2["text"].as_str().unwrap(), "");
}

#[test]
fn consolidate_hash_gated_idempotent() {
    let e = engine();
    claim(&e, "rule", None, "a rule", "owner");
    let first = e.consolidate();
    assert_eq!(first["changed"], true, "{first}");
    let second = e.consolidate();
    assert_eq!(second["changed"], false, "{second}");
    claim(&e, "rule", None, "another rule", "owner");
    assert_eq!(e.consolidate()["changed"], true);
}

#[test]
fn notes_pages_scope_filtered() {
    let e = engine();
    e.upsert_note("person", "Ada", "owner", "Ada builds compilers.", "test");
    e.upsert_note("person", "Ada", "group:42", "Ada in group context.", "test");
    claim(&e, "fact", None, "Ada prefers Rust for parsers", "owner");
    claim(&e, "fact", None, "Ada group secret hobby", "group:42");
    let page = e.note_page("person", "Ada", "owner");
    let text = page["text"].as_str().unwrap();
    assert!(text.contains("builds compilers") && text.contains("prefers Rust"), "{text}");
    assert!(!text.contains("group secret"), "{text}");
    let group_page = e.note_page("person", "Ada", "group:42");
    assert!(!group_page["text"].as_str().unwrap().contains("prefers Rust"));
    // Notes are matchable within scope.
    let hits = e.match_query("Ada compilers", "owner", "standard", &[]);
    assert!(hits["text"].as_str().unwrap().contains("Ada"), "{hits}");
    let hits = e.match_query("Ada compilers", "group:42", "standard", &[]);
    assert!(!hits["text"].as_str().unwrap().contains("compilers"), "{hits}");
}

#[test]
fn import_export_roundtrip() {
    let dir = std::env::temp_dir().join(format!("memrie-engine-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = engine();
    e.set_bond_manual("owner", "Manual bond line.");
    claim(&e, "rule", None, "exportable rule about backups", "owner");
    e.upsert_note("topic", "backups", "owner", "Backups run nightly.", "test");
    let out = e.export_path(dir.to_str().unwrap(), "owner").unwrap();
    assert_eq!(out["claims"], 1);

    let e2 = engine();
    let imported = e2.import_path(dir.to_str().unwrap(), "owner").unwrap();
    assert_eq!(imported["claims"], 1, "{imported}");
    assert_eq!(imported["bond"], true);
    assert!(e2.bond("owner", "standard")["text"].as_str().unwrap().contains("Manual bond line"));
    assert_eq!(e2.active_claims("owner").len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn protocol_roundtrip() {
    let e = engine();
    let hello = handle_line(&e, r#"{"id":1,"method":"hello"}"#);
    assert_eq!(hello["ok"], true);
    assert_eq!(hello["result"]["protocol"], 1);
    let harvest = handle_line(
        &e,
        &serde_json::json!({"id":2,"method":"harvest","params":{"session":"s1","scope":"owner","summary":"## Memory Harvest\n- rule: protocol rule about caching\n"}}).to_string(),
    );
    assert_eq!(harvest["result"]["inserted"].as_array().unwrap().len(), 1, "{harvest}");
    let matched = handle_line(&e, r#"{"id":3,"method":"match","query":"protocol caching","scope":"owner"}"#);
    assert!(matched["result"]["text"].as_str().unwrap().contains("protocol rule"), "{matched}");
    let group = handle_line(&e, r#"{"id":4,"method":"match","query":"protocol caching","scope":"group:1"}"#);
    assert_eq!(group["result"]["text"].as_str().unwrap(), "");
    for method in ["bond", "hot_delta", "recall", "consolidate", "stats", "doctor", "notes"] {
        let resp = handle_line(&e, &format!(r#"{{"id":9,"method":"{method}","query":"caching"}}"#));
        assert_eq!(resp["ok"], true, "{method}: {resp}");
    }
    let bad = handle_line(&e, "not json");
    assert_eq!(bad["ok"], false);
    let unknown = handle_line(&e, r#"{"id":5,"method":"nope"}"#);
    assert_eq!(unknown["ok"], false);
    assert_eq!(unknown["id"], 5);
}
