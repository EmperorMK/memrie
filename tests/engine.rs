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
    let report = e.harvest(Some("s1"), "owner", "## Memory Harvest\n- preference: editor = nano\n", None);
    assert_eq!(report.inserted.len(), 1);
    let report = e.harvest(Some("s2"), "owner", "## Memory Harvest\n- correction: editor = vim\n", None);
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
    e.harvest(None, "owner", "- rule: always use tabs for indentation\n", None);
    let forgotten = e.forget("owner", "always use tabs for indentation");
    assert_eq!(forgotten["count"], 1);
    // Same claim in a later compaction must not resurrect.
    let report = e.harvest(None, "owner", "- rule: always use tabs for indentation\n", None);
    assert_eq!(report.blocked_resurrections, 1, "{report:?}");
    assert!(e.active_claims("owner").is_empty());
    // Explicit correction may revert.
    let report = e.harvest(None, "owner", "- correction: always use tabs for indentation\n", None);
    assert_eq!(report.inserted.len(), 1, "{report:?}");
    // Forget in wrong scope does nothing.
    let forgotten = e.forget("group:42", "always use tabs for indentation");
    assert_eq!(forgotten["count"], 0);
    assert_eq!(e.active_claims("owner").len(), 1);
}

#[test]
fn dedupe_same_claim() {
    let e = engine();
    let r1 = e.harvest(None, "owner", "- rule: ship on fridays\n", None);
    let r2 = e.harvest(None, "owner", "- rule: ship on fridays\n", None);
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

// ── Item 3: migration supersession + author attribution ─────────────

fn import_line(id: &str, kind: &str, key: Option<&str>, text: &str, scope: &str, status: &str, trust: i64, recorded_at: i64) -> String {
    serde_json::json!({
        "id": id, "kind": kind, "key": key, "text": text, "scope": scope,
        "source": "migration", "status": status, "trust": trust,
        "recorded_at": recorded_at, "confidence": 0.9,
    })
    .to_string()
}

fn active_ids(e: &Engine, scope: &str) -> Vec<String> {
    let mut ids: Vec<String> = e.active_claims(scope).into_iter().map(|c| c.id).collect();
    ids.sort();
    ids
}

#[test]
fn import_retired_claims_never_active_any_order_and_idempotent() {
    // Old superseded version, newer active version, a forgotten
    // claim, and an equal-trust undated conflict pair. The settled
    // set must be identical whichever order the lines arrive in,
    // and re-importing the same file must converge, not resurrect.
    let lines = vec![
        import_line("clm_old", "preference", Some("editor"), "editor = nano", "owner", "superseded", 4, 1_000),
        import_line("clm_new", "preference", Some("editor"), "editor = vim", "owner", "active", 4, 2_000),
        import_line("clm_gone", "fact", None, "the forgotten launch code word", "owner", "forgotten", 4, 1_500),
        import_line("clm_a", "preference", Some("theme"), "theme = dark", "owner", "active", 4, 1_000),
        import_line("clm_b", "preference", Some("theme"), "theme = light", "owner", "active", 4, 2_000),
    ];
    let mut orders = vec![lines.clone(), lines.clone()];
    orders[1].reverse();
    orders.push(vec![lines[1].clone(), lines[4].clone(), lines[0].clone(), lines[2].clone(), lines[3].clone()]);
    for order in orders {
        let e = engine();
        let content = order.join("\n");
        e.import_claims_jsonl(&content, "owner");
        // Idempotent re-migration, twice.
        e.import_claims_jsonl(&content, "owner");
        e.import_claims_jsonl(&content, "owner");
        assert_eq!(active_ids(&e, "owner"), vec!["clm_a", "clm_b", "clm_new"]);
        let active = e.active_claims("owner");
        // Undetermined preserved: equal trust, undated, both ride.
        let theme: Vec<_> = active.iter().filter(|c| c.key.as_deref() == Some("theme")).collect();
        assert_eq!(theme.len(), 2);
        assert!(theme.iter().all(|c| c.status == "undetermined"), "{theme:?}");
        // Forgotten never surfaces, even in archive recall.
        let recall = e.recall("forgotten launch code", "owner", "standard");
        assert!(!recall.to_string().contains("clm_gone"), "{recall}");
        // Superseded is archive-only, marked.
        let recall = e.recall("editor nano", "owner", "standard");
        assert!(recall.to_string().contains("superseded"), "{recall}");
        let matched = e.match_query("editor nano vim", "owner", "standard", &[]);
        assert!(!matched["text"].as_str().unwrap().contains("nano"), "{matched}");
    }
}

#[test]
fn import_explicit_supersedes_link_any_order() {
    // The newer claim names the one it replaces; the replaced claim
    // still says "active" in the export (inconsistent store). The
    // link retires it in either order.
    let old = import_line("clm_old", "fact", None, "the deploy host is alpha", "owner", "active", 4, 1_000);
    let mut new: serde_json::Value =
        serde_json::from_str(&import_line("clm_new", "fact", None, "the deploy host is beta", "owner", "active", 4, 2_000)).unwrap();
    new["supersedes"] = serde_json::json!("clm_old");
    for order in [vec![old.clone(), new.to_string()], vec![new.to_string(), old.clone()]] {
        let e = engine();
        e.import_claims_jsonl(&order.join("\n"), "owner");
        e.import_claims_jsonl(&order.join("\n"), "owner");
        assert_eq!(active_ids(&e, "owner"), vec!["clm_new"]);
    }
}

#[test]
fn correction_recency_decides_not_import_order() {
    // Newer correction retires the older same-key claim in either
    // order; an older correction imported after the newer fact
    // retires nothing.
    let fact = import_line("clm_fact", "preference", Some("editor"), "editor = nano", "owner", "active", 4, 1_000);
    let correction = import_line("clm_corr", "correction", Some("editor"), "editor = vim", "owner", "active", 4, 2_000);
    for order in [vec![fact.clone(), correction.clone()], vec![correction.clone(), fact.clone()]] {
        let e = engine();
        e.import_claims_jsonl(&order.join("\n"), "owner");
        assert_eq!(active_ids(&e, "owner"), vec!["clm_corr"]);
    }
    // Stale correction (recorded before the live fact), still marked
    // active in the export: it must not retire the live fact, and
    // the pair reads undetermined rather than settled either way.
    let stale = import_line("clm_stale", "correction", Some("editor"), "editor = emacs", "owner", "active", 4, 500);
    let live = import_line("clm_live", "preference", Some("editor"), "editor = vim", "owner", "active", 4, 2_000);
    for order in [vec![live.clone(), stale.clone()], vec![stale.clone(), live.clone()]] {
        let e = engine();
        e.import_claims_jsonl(&order.join("\n"), "owner");
        assert_eq!(active_ids(&e, "owner"), vec!["clm_live", "clm_stale"]);
        assert!(e.active_claims("owner").iter().all(|c| c.status == "undetermined"));
    }
    // A retired correction re-imported over a live fact stays retired
    // and retires nothing, even though correction kind normally
    // reverts the resurrection guard on the harvest path.
    let e = engine();
    e.import_claims_jsonl(&live, "owner");
    let retired_corr = import_line("clm_rc", "correction", Some("editor"), "editor = vim", "owner", "superseded", 4, 3_000);
    e.import_claims_jsonl(&retired_corr, "owner");
    e.import_claims_jsonl(&retired_corr, "owner");
    assert_eq!(active_ids(&e, "owner"), vec!["clm_live"]);
}

#[test]
fn forgotten_reimport_re_retires_and_never_downgrades() {
    let e = engine();
    let active = import_line("clm_x", "fact", None, "the staging password rotates weekly", "owner", "active", 4, 1_000);
    e.import_claims_jsonl(&active, "owner");
    assert_eq!(active_ids(&e, "owner"), vec!["clm_x"]);
    // Explicit forgotten on re-migration retires the live row.
    let forgotten = import_line("clm_x", "fact", None, "the staging password rotates weekly", "owner", "forgotten", 4, 1_000);
    e.import_claims_jsonl(&forgotten, "owner");
    assert!(active_ids(&e, "owner").is_empty());
    // A later superseded or active copy cannot downgrade or revive it.
    let superseded = import_line("clm_x", "fact", None, "the staging password rotates weekly", "owner", "superseded", 4, 1_000);
    e.import_claims_jsonl(&superseded, "owner");
    e.import_claims_jsonl(&active, "owner");
    assert!(active_ids(&e, "owner").is_empty());
    let recall = e.recall("staging password rotates", "owner", "standard");
    assert!(!recall.to_string().contains("clm_x"), "{recall}");
    // Superseded first, then forgotten: forgotten wins.
    let e2 = engine();
    e2.import_claims_jsonl(&superseded, "owner");
    e2.import_claims_jsonl(&forgotten, "owner");
    let recall = e2.recall("staging password rotates", "owner", "standard");
    assert!(!recall.to_string().contains("clm_x"), "{recall}");
}

#[test]
fn author_attribution_never_widens_scope() {
    let e = engine();
    // Group claim with a known speaker stays in its group scope:
    // attribution never promotes it to owner or shared.
    let mut group: serde_json::Value = serde_json::from_str(&import_line(
        "clm_grp", "fact", None, "the group standup moves to friday", "telegram-group:42", "active", 4, 1_000,
    ))
    .unwrap();
    group["author_id"] = serde_json::json!("tg:777");
    e.import_claims_jsonl(&group.to_string(), "owner");
    assert!(active_ids(&e, "owner").is_empty());
    assert!(active_ids(&e, "shared").is_empty());
    let group_active = e.active_claims("telegram-group:42");
    assert_eq!(group_active.len(), 1);
    assert_eq!(group_active[0].author_id.as_deref(), Some("tg:777"));
    // Harvest with an author stamps it; scope still bounds reads.
    e.harvest(None, "telegram-group:42", "- rule: group members pin the agenda\n", Some("tg:888"));
    assert!(e.active_claims("owner").iter().all(|c| c.author_id.as_deref() != Some("tg:888")));
    let recall = e.recall("pin the agenda", "telegram-group:42", "standard");
    assert!(recall.to_string().contains("tg:888"), "{recall}");
    // Shared stays shared-bounded: visible everywhere by scope, and
    // its author does not pull it into owner scope as an owner claim.
    let mut shared: serde_json::Value = serde_json::from_str(&import_line(
        "clm_sh", "fact", None, "the public roadmap ships in june", "shared", "active", 4, 1_000,
    ))
    .unwrap();
    shared["author_id"] = serde_json::json!("owner");
    e.import_claims_jsonl(&shared.to_string(), "owner");
    let owner_active = e.active_claims("owner");
    let sh = owner_active.iter().find(|c| c.id == "clm_sh").unwrap();
    assert_eq!(sh.scope, "shared");
    // Re-import backfills a missing author, never overwrites one.
    let e2 = engine();
    let bare = import_line("clm_y", "fact", None, "the owner prefers direct answers", "owner", "active", 4, 1_000);
    e2.import_claims_jsonl(&bare, "owner");
    let mut stamped: serde_json::Value = serde_json::from_str(&bare).unwrap();
    stamped["author_id"] = serde_json::json!("owner");
    e2.import_claims_jsonl(&stamped.to_string(), "owner");
    assert_eq!(e2.active_claims("owner")[0].author_id.as_deref(), Some("owner"));
}

#[test]
fn protocol_claim_status_and_author_roundtrip() {
    let e = engine();
    let retired = handle_line(
        &e,
        &serde_json::json!({"id":1,"method":"claim","params":{
            "id":"clm_p1","kind":"correction","key":"editor","text":"editor = nano",
            "scope":"owner","status":"superseded","trust":4,"recorded_at":1000,
            "author_id":"owner"}})
        .to_string(),
    );
    assert_eq!(retired["ok"], true, "{retired}");
    assert_eq!(retired["result"]["claim"]["status"], "superseded");
    assert_eq!(retired["result"]["claim"]["author_id"], "owner");
    assert!(e.active_claims("owner").is_empty());
    // Unknown status is an error, never a silent active insert.
    let bad = handle_line(
        &e,
        &serde_json::json!({"id":2,"method":"claim","params":{
            "id":"clm_p2","kind":"fact","text":"some fact here","scope":"owner","status":"undetermined"}})
        .to_string(),
    );
    assert_eq!(bad["ok"], false, "{bad}");
    assert!(e.active_claims("owner").is_empty());
}

#[test]
fn harvest_parses_ceraa_keyed_correction_shape() {
    // The exact bullet shape Ceraa's harvest template teaches and
    // DualHarvest mirrors: key bracket before the colon.
    let lines = parse_harvest(
        "## Memory Harvest\n- correction [key: ui.accent]: The accent colour is purple, not blue.\n- preference: [key: editor] editor = vim\n",
    );
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0].kind, "correction");
    assert_eq!(lines[0].key.as_deref(), Some("ui.accent"));
    assert!(lines[0].text.contains("purple"), "{lines:?}");
    assert_eq!(lines[1].key.as_deref(), Some("editor"));
    // And it retires the older same-key claim end to end.
    let e = engine();
    e.harvest(None, "owner", "## Memory Harvest\n- preference [key: ui.accent]: The accent colour is blue.\n", Some("owner"));
    let report = e.harvest(
        None,
        "owner",
        "## Memory Harvest\n- correction [key: ui.accent]: The accent colour is purple, not blue.\n",
        Some("owner"),
    );
    assert_eq!(report.superseded.len(), 1, "{report:?}");
    let active = e.active_claims("owner");
    assert_eq!(active.len(), 1);
    assert!(active[0].text.contains("purple"));
    assert_eq!(active[0].author_id.as_deref(), Some("owner"));
}
