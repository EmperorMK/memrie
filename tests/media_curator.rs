use memrie::engine::{extractive_compress, ClaimInput, Engine, MediaInput};
use memrie::protocol::handle_line;

fn engine() -> Engine {
    Engine::open(":memory:").unwrap()
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

fn media(descriptor: &str, hash: &str, scope: &str) -> MediaInput {
    MediaInput {
        descriptor: descriptor.into(),
        media_kind: "photo".into(),
        content_hash: hash.into(),
        scope: scope.into(),
        author_id: Some("owner".into()),
        source: "test".into(),
        confidence: 0.9,
        ..Default::default()
    }
}

fn claim(e: &Engine, kind: &str, key: Option<&str>, text: &str, scope: &str, session: Option<&str>, recorded_at: Option<i64>) {
    e.insert_claim(&ClaimInput {
        kind: kind.into(),
        key: key.map(str::to_string),
        text: text.into(),
        scope: scope.into(),
        source: "test".into(),
        session: session.map(str::to_string),
        confidence: 0.9,
        trust: 1,
        recorded_at,
        ..Default::default()
    })
    .unwrap();
}

#[test]
fn media_paraphrase_retrieval_returns_ref() {
    let e = engine();
    let mut input = media(
        "Screenshot of the payment gateway error page showing a declined card message",
        "sha256:aaa111",
        "owner",
    );
    input.path = Some("/tmp/memrie-media/declined.png".into());
    input.file_id = Some("tg-file-1".into());
    input.caption = Some("checkout broke again".into());
    let out = e.media_put(&input).unwrap();
    assert_eq!(out["deduped"], false, "{out}");
    assert_eq!(out["claim"]["kind"], "media");
    assert_eq!(out["media"]["content_hash"], "sha256:aaa111");
    assert_eq!(out["media"]["author_id"], "owner");

    e.media_put(&media("Photo of a beach sunset with palm trees", "sha256:bbb222", "owner")).unwrap();

    // Paraphrase: few shared words with the descriptor.
    let recall = e.recall("picture of the checkout failure where the bank refused the transaction", "owner", "standard");
    let hits = recall["hits"].as_array().unwrap();
    assert!(!hits.is_empty(), "{recall}");
    let top = &hits[0];
    assert_eq!(top["kind"], "media", "{recall}");
    assert_eq!(top["media"]["content_hash"], "sha256:aaa111", "{recall}");
    assert_eq!(top["media"]["path"], "/tmp/memrie-media/declined.png");
    assert_eq!(top["media"]["file_id"], "tg-file-1");

    // Match surface carries the ref too, and the text names the id.
    let matched = e.match_query("payment gateway declined card screenshot", "owner", "standard", &[]);
    assert!(matched["text"].as_str().unwrap().contains("[media]"), "{matched}");
    assert!(matched.to_string().contains("tg-file-1"), "{matched}");

    // Media never enters the bond core.
    let bond = e.bond("owner", "large");
    assert!(!bond["text"].as_str().unwrap().contains("declined card"), "{bond}");
}

#[test]
fn media_privacy_scope_and_author() {
    let e = engine();
    let mut group_media = media("Group photo of the whiteboard roadmap sketch", "sha256:grp1", "group:42");
    group_media.author_id = Some("tg:777".into());
    e.media_put(&group_media).unwrap();
    e.media_put(&media("Owner screenshot of the private bank balance", "sha256:own1", "owner")).unwrap();

    // Owner cannot see group media; group cannot see owner media.
    let owner_recall = e.recall("whiteboard roadmap sketch photo", "owner", "standard");
    assert!(!owner_recall.to_string().contains("sha256:grp1"), "{owner_recall}");
    let group_recall = e.recall("private bank balance screenshot", "group:42", "standard");
    assert!(!group_recall.to_string().contains("sha256:own1"), "{group_recall}");
    let group_match = e.match_query("bank balance screenshot", "group:42", "standard", &[]);
    assert!(!group_match["text"].as_str().unwrap().contains("bank"), "{group_match}");

    // Author attribution rides the ref but never widens scope.
    let group_hits = e.recall("whiteboard roadmap", "group:42", "standard");
    assert!(group_hits.to_string().contains("tg:777"), "{group_hits}");

    // Forget from the wrong scope does nothing.
    let forgotten = e.forget("owner", "sha256:grp1");
    assert_eq!(forgotten["count"], 0, "{forgotten}");
    assert!(e.recall("whiteboard roadmap", "group:42", "standard").to_string().contains("sha256:grp1"));
}

#[test]
fn media_hash_dedupe_merges_descriptor() {
    let e = engine();
    let first = e.media_put(&media("Screenshot of the deploy dashboard", "sha256:same", "owner")).unwrap();
    let mut again = media("Deploy dashboard showing green checks", "sha256:same", "owner");
    again.session = Some("s2".into());
    again.file_id = Some("tg-file-9".into());
    let second = e.media_put(&again).unwrap();
    assert_eq!(second["deduped"], true, "{second}");
    assert_eq!(second["claim"]["id"], first["claim"]["id"]);
    assert_eq!(second["media"]["seen_count"], 2);
    assert_eq!(second["media"]["file_id"], "tg-file-9", "missing fields fill on dedupe");
    assert_eq!(second["claim"]["reinforcement_count"], 2);
    let descriptor = second["media"]["descriptor"].as_str().unwrap();
    assert!(descriptor.contains("deploy dashboard") && descriptor.contains("green checks"), "{descriptor}");
    let active_media: Vec<_> = e.active_claims("owner").into_iter().filter(|c| c.kind == "media").collect();
    assert_eq!(active_media.len(), 1);

    // Same hash in another scope is a separate claim.
    let group = e.media_put(&media("Screenshot of the deploy dashboard", "sha256:same", "group:42")).unwrap();
    assert_eq!(group["deduped"], false);
    assert_ne!(group["claim"]["id"], first["claim"]["id"]);
}

#[test]
fn media_forget_deletes_ref_and_file_when_unreferenced() {
    let dir = std::env::temp_dir().join(format!("memrie-media-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join("shared.png");
    std::fs::write(&file, b"fake png bytes").unwrap();
    let path = file.to_str().unwrap().to_string();

    let e = engine();
    let mut owner = media("Owner copy of the architecture diagram", "sha256:file1", "owner");
    owner.path = Some(path.clone());
    let owner_out = e.media_put(&owner).unwrap();
    let mut group = media("Group copy of the architecture diagram", "sha256:file1", "group:42");
    group.path = Some(path.clone());
    let group_out = e.media_put(&group).unwrap();

    // Forgetting the owner copy keeps the file: the group ref remains.
    let forgotten = e.forget("owner", "sha256:file1");
    assert_eq!(forgotten["count"], 1, "{forgotten}");
    assert_eq!(forgotten["media_refs_deleted"], 1);
    assert_eq!(forgotten["files_retained"], 1, "{forgotten}");
    assert!(file.exists(), "file must survive while another scope references it");
    // Forgotten media is unrecoverable in owner scope.
    let recall = e.recall("architecture diagram", "owner", "standard");
    assert!(!recall.to_string().contains(owner_out["claim"]["id"].as_str().unwrap()), "{recall}");
    assert!(e.media_ref_for(owner_out["claim"]["id"].as_str().unwrap()).is_none());

    // Forgetting the last reference deletes the file.
    let group_id = group_out["claim"]["id"].as_str().unwrap().to_string();
    let forgotten = e.forget("group:42", &group_id);
    assert_eq!(forgotten["count"], 1, "{forgotten}");
    assert_eq!(forgotten["files_deleted"].as_array().unwrap().len(), 1, "{forgotten}");
    assert!(!file.exists(), "unreferenced file must be deleted");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn media_put_protocol_shape() {
    let e = engine();
    let hello = handle_line(&e, r#"{"id":1,"method":"hello"}"#);
    assert_eq!(hello["result"]["protocol"], 1);
    assert!(
        hello["result"]["capabilities"].as_array().unwrap().iter().any(|m| m == "media_put"),
        "{hello}"
    );
    let put = handle_line(
        &e,
        &serde_json::json!({"id":2,"method":"media_put","params":{
            "media_kind":"voice","content_hash":"sha256:voice1",
            "descriptor":"Voice note transcript about moving the launch to Thursday",
            "scope":"owner","author_id":"owner","session":"s1",
            "file_id":"tg-voice-1","duration_ms":42000,"mime_type":"audio/ogg"
        }})
        .to_string(),
    );
    assert_eq!(put["ok"], true, "{put}");
    assert_eq!(put["result"]["media"]["media_kind"], "voice");
    assert_eq!(put["result"]["media"]["duration_ms"], 42000);
    let recall = handle_line(&e, r#"{"id":3,"method":"recall","query":"launch moved Thursday voice","scope":"owner"}"#);
    assert!(recall["result"].to_string().contains("tg-voice-1"), "{recall}");
    // Missing hash and descriptor are errors, never silent inserts.
    let bad = handle_line(&e, r#"{"id":4,"method":"media_put","params":{"descriptor":"a photo","scope":"owner"}}"#);
    assert_eq!(bad["ok"], false, "{bad}");
}

#[test]
fn curator_semantic_dedupe_reinforces_and_excludes_constraints() {
    let e = engine();
    claim(&e, "fact", None, "User prefers dark mode interface and blue accent colour", "owner", Some("s1"), None);
    claim(&e, "fact", None, "The user prefers dark mode interface with blue accent colour", "owner", Some("s2"), None);
    claim(&e, "constraint", None, "Never deploy on Fridays without approval", "owner", Some("s1"), None);
    claim(&e, "constraint", None, "Never deploy on Friday without approval", "owner", Some("s2"), None);

    let report = e.consolidate();
    assert_eq!(report["changed"], true, "{report}");
    assert_eq!(report["curator"]["semantic_deduped"], 1, "{report}");

    let active = e.active_claims("owner");
    let facts: Vec<_> = active.iter().filter(|c| c.kind == "fact").collect();
    assert_eq!(facts.len(), 1, "{active:?}");
    assert!(facts[0].reinforcement_count >= 2, "keeper inherits reinforcement: {facts:?}");
    let constraints: Vec<_> = active.iter().filter(|c| c.kind == "constraint").collect();
    assert_eq!(constraints.len(), 2, "constraints never merge silently: {active:?}");

    // Hash-gated: unchanged content is a no-op.
    let second = e.consolidate();
    assert_eq!(second["changed"], false, "{second}");
}

#[test]
fn curator_contradiction_flagged_undetermined() {
    let e = engine();
    claim(&e, "preference", Some("editor"), "editor = vim", "owner", Some("s1"), None);
    claim(&e, "preference", Some("editor"), "editor = emacs", "owner", Some("s2"), None);
    let report = e.consolidate();
    let contradictions = report["curator"]["contradictions"].as_array().unwrap();
    assert_eq!(contradictions.len(), 1, "{report}");
    assert_eq!(contradictions[0]["key"], "editor");
    assert_eq!(contradictions[0]["status"], "undetermined");
    let active = e.active_claims("owner");
    assert_eq!(active.len(), 2, "curator never picks a winner");
    assert!(active.iter().all(|c| c.status == "undetermined"), "{active:?}");
    assert!(
        active.iter().all(|c| c.curator_flags.iter().any(|f| f == "contradiction")),
        "{active:?}"
    );
    let bond = e.bond("owner", "standard");
    assert!(bond["text"].as_str().unwrap().contains("undetermined"), "{bond}");
}

#[test]
fn curator_recurrence_promotion_flags_three_sessions() {
    let e = engine();
    for session in ["s1", "s2", "s3"] {
        claim(&e, "preference", None, "likes concise status updates", "owner", Some(session), None);
        e.insert_episode(
            "Deploy pipeline flaked on the cache step",
            "The deploy pipeline flaked on the cache step again during release.",
            "owner",
            Some(session),
            0.5,
            None,
        );
    }
    let report = e.consolidate();
    let flags = report["curator"]["promotion_flags"].as_array().unwrap();
    assert!(
        flags.iter().any(|f| f["kind"] == "claim" && f["sessions"].as_i64().unwrap() >= 3),
        "claim promotion flag: {report}"
    );
    assert!(
        flags.iter().any(|f| f["kind"] == "episode" && f["sessions"].as_i64().unwrap() >= 3),
        "episode promotion flag: {report}"
    );
    // Flags only: no claim was written by the curator itself.
    assert_eq!(e.active_claims("owner").len(), 1);
    let flagged = &e.active_claims("owner")[0];
    assert!(flagged.curator_flags.iter().any(|f| f == "promotion_candidate"), "{flagged:?}");
    assert!(flagged.reinforcement_count >= 3, "{flagged:?}");
}

#[test]
fn curator_decay_demotes_cold_soft_claims_only() {
    let e = engine();
    let old = now_ms() - 120 * 86_400_000;
    claim(&e, "preference", None, "cold preference for printed reports", "owner", Some("s1"), Some(old));
    claim(&e, "constraint", None, "cold constraint keep backups encrypted", "owner", Some("s1"), Some(old));
    claim(&e, "fact", Some("profile.city"), "profile city is Toronto", "owner", Some("s1"), Some(old));
    claim(&e, "preference", None, "fresh preference for direct answers", "owner", Some("s2"), None);

    let report = e.consolidate();
    let demoted = report["curator"]["decay_demoted"].as_array().unwrap();
    assert_eq!(demoted.len(), 1, "{report}");

    let active = e.active_claims("owner");
    let by_text = |needle: &str| active.iter().find(|c| c.text.contains(needle)).unwrap();
    assert!(by_text("cold preference").curator_flags.iter().any(|f| f == "decay_demoted"));
    assert!(!by_text("cold constraint").curator_flags.iter().any(|f| f == "decay_demoted"), "constraints exempt");
    assert!(!by_text("profile city").curator_flags.iter().any(|f| f == "decay_demoted"), "profile exempt");
    assert!(!by_text("fresh preference").curator_flags.iter().any(|f| f == "decay_demoted"));

    // Demoted sinks below fresh in the bond, but is not deleted and
    // explicit recall still finds it.
    let bond = e.bond("owner", "large");
    let text = bond["text"].as_str().unwrap();
    assert!(text.find("fresh preference").unwrap() < text.find("cold preference").unwrap(), "{text}");
    let recall = e.recall("printed reports preference", "owner", "standard");
    assert!(recall.to_string().contains("printed reports"), "{recall}");
}

#[test]
fn curator_episode_compression_verbatim_capped_deterministic() {
    let mut raw = String::new();
    for i in 0..80 {
        raw.push_str(&format!(
            "The release pipeline step {i} checked the cache and the deploy gate before shipping. "
        ));
        raw.push_str(&format!("A side note {i} mentioned lunch plans and weekend weather. "));
    }
    assert!(raw.len() > 4_000);
    let extract = extractive_compress(&raw, 1_600);
    assert!(extract.chars().count() <= 1_600, "capped: {}", extract.len());
    assert_eq!(extract, extractive_compress(&raw, 1_600), "deterministic");
    for sentence in extract.lines() {
        assert!(raw.contains(sentence.trim()), "verbatim sentence: {sentence}");
    }

    let e = engine();
    e.insert_episode("Release pipeline checks", &raw, "owner", Some("s1"), 0.5, None);
    let report = e.consolidate();
    assert_eq!(report["curator"]["episodes_compressed"], 1, "{report}");
    assert!(report["curator"]["compression_bytes_saved"].as_u64().unwrap() > 0, "{report}");
    // Still searchable after compression, and the next run is a no-op.
    let recall = e.recall("release pipeline cache deploy gate", "owner", "standard");
    assert!(recall.to_string().contains("Release pipeline"), "{recall}");
    assert_eq!(e.consolidate()["changed"], false);
}
