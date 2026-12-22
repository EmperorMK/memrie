// Stdio JSON-lines sidecar protocol for the memory engine.
// One request per line: {"id":1,"method":"match","params":{...}}
// (flat fields beside method are also accepted). One response per
// line: {"id":1,"ok":true,"result":{...}} or {"id":1,"ok":false,
// "error":"..."}. No HTTP port, no auth surface: the parent process
// owns the pipe. A bad line gets an error response, never a crash.

use std::io::{BufRead, Write};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::embedder::Embedder;
use crate::engine::{tier_budget, ClaimInput, Engine, MediaInput, PROTOCOL_VERSION};

pub const METHODS: &[&str] = &[
    "hello", "harvest", "claim", "media_put", "bond", "bond_manual", "match", "hot_delta",
    "forget", "recall", "timeline", "feedback", "alias", "consolidate", "note", "note_page", "notes", "episode",
    "import", "export", "stats", "doctor",
];

fn s<'a>(p: &'a Value, key: &str) -> &'a str {
    p.get(key).and_then(|v| v.as_str()).unwrap_or("")
}
fn scope_of(p: &Value) -> &str {
    let sc = s(p, "scope");
    if sc.is_empty() { "owner" } else { sc }
}

/// Optional session entity hint: entity_hint names the
/// conversation's current entity, entity_hint_turns_ago decays it.
fn entity_hint_of<'a>(p: &'a Value) -> Option<(&'a str, u32)> {
    let entity = p.get("entity_hint").and_then(|v| v.as_str())?;
    if entity.trim().is_empty() {
        return None;
    }
    let turns = p
        .get("entity_hint_turns_ago")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32;
    Some((entity, turns))
}
fn tier_of(p: &Value) -> &str {
    let t = s(p, "tier");
    if t.is_empty() { "standard" } else { t }
}
fn shown_of(p: &Value) -> Vec<String> {
    p.get("shown")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str().map(|x| x.to_string())).collect())
        .unwrap_or_default()
}

pub fn dispatch(engine: &Engine, method: &str, p: &Value) -> Result<Value, String> {
    match method {
        "hello" => Ok(json!({
            "protocol": PROTOCOL_VERSION,
            "version": env!("CARGO_PKG_VERSION"),
            "capabilities": METHODS,
            "tiers": [tier_budget("small"), tier_budget("standard"), tier_budget("large")],
            "embedder": crate::embedder::TernlightEmbedder::new().model_id(),
        })),
        "harvest" => {
            let summary = s(p, "summary");
            if summary.is_empty() {
                return Err("harvest: summary is required".into());
            }
            let session = p.get("session").and_then(|v| v.as_str());
            let author_id = p.get("author_id").and_then(|v| v.as_str());
            Ok(serde_json::to_value(engine.harvest(session, scope_of(p), summary, author_id)).unwrap_or(json!({})))
        }
        "claim" => {
            let input = ClaimInput {
                kind: {
                    let k = s(p, "kind");
                    if k.is_empty() { "fact".into() } else { k.into() }
                },
                key: p.get("key").and_then(|v| v.as_str()).map(|x| x.to_string()),
                text: s(p, "text").to_string(),
                scope: scope_of(p).to_string(),
                source: {
                    let src = s(p, "source");
                    if src.is_empty() { "protocol".into() } else { src.into() }
                },
                session: p.get("session").and_then(|v| v.as_str()).map(|x| x.to_string()),
                confidence: p.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.8),
                trust: p.get("trust").and_then(|v| v.as_i64()).unwrap_or(0),
                valid_from: p.get("valid_from").and_then(|v| v.as_i64()),
                valid_to: p.get("valid_to").and_then(|v| v.as_i64()),
                recorded_at: p.get("recorded_at").and_then(|v| v.as_i64()),
                id: p.get("id").and_then(|v| v.as_str()).map(|x| x.to_string()),
                // Migration import: status lands with the insert so a
                // superseded/forgotten claim never becomes active,
                // in any import order and on re-migration.
                status: match p.get("status").and_then(|v| v.as_str()) {
                    None | Some("") | Some("active") => None,
                    Some(st @ ("superseded" | "forgotten")) => Some(st.to_string()),
                    Some(other) => return Err(format!("claim: unknown status {other}")),
                },
                supersedes: p.get("supersedes").and_then(|v| v.as_str()).map(|x| x.to_string()),
                author_id: p.get("author_id").and_then(|v| v.as_str()).map(|x| x.to_string()),
            };
            let (claim, outcome) = engine.insert_claim(&input)?;
            Ok(json!({
                "claim": claim,
                "outcome": match outcome {
                    crate::engine::InsertOutcome::Inserted(sup) => json!({"inserted": true, "superseded": sup}),
                    crate::engine::InsertOutcome::Deduped => json!({"deduped": true}),
                    crate::engine::InsertOutcome::BlockedResurrection => json!({"blocked_resurrection": true}),
                    crate::engine::InsertOutcome::Retired => json!({"retired": true}),
                },
            }))
        }
        // Additive in protocol 1: clients that never send media_put
        // are unaffected, and match/recall hits only gain a media
        // field on media descriptor claims.
        "media_put" => {
            let opt = |keys: &[&str]| -> Option<String> {
                keys.iter()
                    .find_map(|k| p.get(k).and_then(|v| v.as_str()))
                    .filter(|v| !v.trim().is_empty())
                    .map(str::to_string)
            };
            let descriptor = opt(&["descriptor", "description", "transcript", "text"])
                .unwrap_or_default();
            let input = MediaInput {
                descriptor,
                media_kind: opt(&["media_kind", "kind"]).unwrap_or_else(|| "other".into()),
                content_hash: opt(&["content_hash", "hash", "sha256"]).unwrap_or_default(),
                caption: opt(&["caption"]),
                filename: opt(&["filename", "name"]),
                mime_type: opt(&["mime_type", "mime"]),
                path: opt(&["path", "storage_path"]),
                file_id: opt(&["file_id", "telegram_file_id"]),
                album_id: opt(&["album_id"]),
                scope: scope_of(p).to_string(),
                author_id: opt(&["author_id", "author", "sender_id", "sender"]),
                session: opt(&["session"]),
                source: opt(&["source"]).unwrap_or_else(|| "media".into()),
                trust: p.get("trust").and_then(|v| v.as_i64()).unwrap_or(0),
                confidence: p.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.9),
                recorded_at: p
                    .get("recorded_at")
                    .and_then(|v| v.as_i64())
                    .or_else(|| p.get("timestamp").and_then(|v| v.as_i64())),
                width: p.get("width").and_then(|v| v.as_i64()),
                height: p.get("height").and_then(|v| v.as_i64()),
                duration_ms: p
                    .get("duration_ms")
                    .and_then(|v| v.as_i64())
                    .or_else(|| p.get("duration").and_then(|v| v.as_i64()).map(|d| d * 1000)),
                size_bytes: p
                    .get("size_bytes")
                    .and_then(|v| v.as_i64())
                    .or_else(|| p.get("size").and_then(|v| v.as_i64())),
                id: opt(&["id", "claim_id"]),
            };
            engine.media_put(&input)
        }
        "bond" => Ok(engine.bond(scope_of(p), tier_of(p))),
        "bond_manual" => {
            engine.set_bond_manual(scope_of(p), s(p, "text"));
            Ok(json!({ "ok": true, "scope": scope_of(p) }))
        }
        "match" => Ok(engine.match_query_ctx_hint(
            s(p, "query"),
            scope_of(p),
            tier_of(p),
            &shown_of(p),
            p.get("session").and_then(|v| v.as_str()),
            entity_hint_of(p),
        )),
        "hot_delta" => Ok(engine.hot_delta(
            scope_of(p),
            p.get("since").and_then(|v| v.as_i64()).unwrap_or(0),
            &shown_of(p),
            tier_of(p),
        )),
        "forget" => {
            let target = {
                let t = s(p, "id_or_text");
                if t.is_empty() { s(p, "text") } else { t }
            };
            if target.is_empty() {
                return Err("forget: id_or_text is required".into());
            }
            Ok(engine.forget(scope_of(p), target))
        }
        "recall" => Ok(engine.recall_ctx_hint(
            s(p, "query"),
            scope_of(p),
            tier_of(p),
            p.get("as_of").and_then(|v| v.as_i64()),
            p.get("history").and_then(|v| v.as_bool()).unwrap_or(false),
            p.get("session").and_then(|v| v.as_str()),
            entity_hint_of(p),
        )),
        "timeline" => Ok(engine.timeline(scope_of(p), s(p, "key"))),
        "feedback" => Ok(engine.feedback(
            scope_of(p),
            s(p, "memory_id"),
            s(p, "outcome"),
            p.get("session").and_then(|v| v.as_str()),
        )),
        // Alias control: explicit confirm/reject from the harness or
        // user. Candidates never affect recall; confirmed aliases
        // expand only in active alias mode (shadow gate).
        "alias" => Ok(engine.alias_control(
            scope_of(p),
            s(p, "canonical"),
            s(p, "alias"),
            s(p, "action"),
        )),
        "consolidate" => Ok(engine.consolidate()),
        "note" => {
            let kind = {
                let k = s(p, "kind");
                if k.is_empty() { "topic" } else { k }
            };
            let id = engine.upsert_note(kind, s(p, "name"), scope_of(p), s(p, "body"), "protocol");
            Ok(json!({ "id": id }))
        }
        "note_page" => {
            let kind = {
                let k = s(p, "kind");
                if k.is_empty() { "topic" } else { k }
            };
            Ok(engine.note_page(kind, s(p, "name"), scope_of(p)))
        }
        "notes" => Ok(engine.list_notes(scope_of(p))),
        "episode" => {
            let summary = s(p, "summary");
            let raw = {
                let r = s(p, "raw");
                if r.is_empty() { s(p, "text") } else { r }
            };
            if summary.is_empty() && raw.is_empty() {
                return Err("episode: summary or raw is required".into());
            }
            let id = engine.insert_episode(
                summary,
                raw,
                scope_of(p),
                p.get("session").and_then(|v| v.as_str()),
                p.get("importance").and_then(|v| v.as_f64()).unwrap_or(0.5),
                p.get("recorded_at").and_then(|v| v.as_i64()),
            );
            Ok(json!({ "id": id }))
        }
        "import" => engine.import_path(s(p, "path"), scope_of(p)),
        "export" => engine.export_path(s(p, "path"), scope_of(p)),
        "stats" => Ok(engine.stats()),
        "doctor" => Ok(engine.doctor()),
        other => Err(format!("unknown method: {other}")),
    }
}

pub fn handle_line(engine: &Engine, line: &str) -> Value {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return json!({ "id": null, "ok": false, "error": format!("invalid json: {e}") }),
    };
    let id = req.get("id").cloned().unwrap_or(json!(null));
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    // Params may be nested under "params" or flat beside "method".
    let params = req.get("params").cloned().unwrap_or_else(|| req.clone());
    match dispatch(engine, method, &params) {
        Ok(result) => json!({ "id": id, "ok": true, "result": result }),
        Err(error) => json!({ "id": id, "ok": false, "error": error }),
    }
}

pub fn run(engine: Arc<Engine>) {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let response = handle_line(&engine, &line);
        let _ = writeln!(stdout, "{response}");
        let _ = stdout.flush();
    }
}
