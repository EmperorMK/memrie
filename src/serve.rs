// HTTP sidecar, port of src/server.ts (Hono) on a tiny hand-rolled HTTP/1.1 server

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::context::BuildInput;
use crate::Memrie;

pub fn run(memrie: Arc<Memrie>, port: u16) {
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("serve: could not bind port {}: {}", port, e);
            std::process::exit(1);
        }
    };
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let m = memrie.clone();
                std::thread::spawn(move || {
                    let _ = handle_conn(m, s);
                });
            }
            Err(_) => continue,
        }
    }
}

fn respond(stream: &mut std::net::TcpStream, status: u16, body: &Value) {
    let text = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        text.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(text.as_bytes());
    let _ = stream.flush();
}

fn handle_conn(memrie: Arc<Memrie>, stream: std::net::TcpStream) -> std::io::Result<()> {
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let path_full = parts.next().unwrap_or("").to_string();
    let path = path_full.split('?').next().unwrap_or("").to_string();
    let query = path_full
        .split_once('?')
        .map(|(_, q)| q.to_string())
        .unwrap_or_default();

    // headers
    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        if let Some((name, value)) = t.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body: Value = if body_bytes.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body_bytes).unwrap_or(Value::Null)
    };

    let result: Result<Value, (u16, String)> = route(&memrie, &method, &path, &query, &body);
    match result {
        Ok(v) => respond(&mut writer, 200, &v),
        Err((status, msg)) => respond(&mut writer, status, &json!({ "error": msg })),
    }
    Ok(())
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            return Some(v.to_string());
        }
    }
    None
}

fn fact_valid_from(body: &Value) -> Result<Option<i64>, (u16, String)> {
    match body.get("valid_from") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_i64().map(Some).ok_or((
            400u16,
            "valid_from must be epoch seconds or a date".to_string(),
        )),
        Some(Value::String(d)) => crate::keyed::parse_valid_from(d)
            .map(Some)
            .map_err(|e| (400u16, e)),
        Some(_) => Err((
            400u16,
            "valid_from must be epoch seconds or a date".to_string(),
        )),
    }
}

fn route(
    m: &Memrie,
    method: &str,
    path: &str,
    query: &str,
    body: &Value,
) -> Result<Value, (u16, String)> {
    match (method, path) {
        ("GET", "/") => Ok(json!({ "name": "Memrie", "version": crate::mcp::VERSION, "status": "online" })),
        ("POST", "/context/build") => {
            let input: BuildInput =
                serde_json::from_value(body.clone()).map_err(|e| (400u16, e.to_string()))?;
            let packet = m.build_context(&input);
            serde_json::to_value(packet).map_err(|e| (500u16, e.to_string()))
        }
        ("POST", "/memory/working") => {
            let content = body
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "content is required".to_string()))?;
            let role = body.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            {
                let mut w = m.working.lock().unwrap();
                w.add(role, content);
            }
            let working = m.working.lock().unwrap().all();
            Ok(json!({ "ok": true, "working": working }))
        }
        ("GET", "/memory/working") => {
            let working = m.working.lock().unwrap().all();
            Ok(serde_json::to_value(working).unwrap_or(json!([])))
        }
        ("POST", "/memory/episodic") => {
            let raw = body
                .get("raw")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "raw is required".to_string()))?;
            let summary = body
                .get("summary")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| raw.chars().take(200).collect());
            let importance = body
                .get("importance")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5);
            let id = m.episodic.add(raw, &summary, importance);
            Ok(json!({ "ok": true, "id": id }))
        }
        ("GET", "/memory/episodic") => {
            let data = match query_param(query, "q") {
                Some(q) => m.episodic.search(&q, 10),
                None => m.episodic.recent(20),
            };
            Ok(serde_json::to_value(data).unwrap_or(json!([])))
        }
        ("POST", "/memory/semantic") => {
            let text = body
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "text is required".to_string()))?;
            let source = body
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("conversation");
            let id = m.semantic.add(text, source);
            Ok(json!({ "ok": true, "id": id }))
        }
        ("GET", "/memory/semantic") => {
            let data = match query_param(query, "q") {
                Some(q) => m.semantic.recall(&q, 10),
                None => m.semantic.all(100),
            };
            Ok(serde_json::to_value(data).unwrap_or(json!([])))
        }
        ("POST", "/fact/set") => {
            let (Some(key), Some(value)) = (
                body.get("key").and_then(|v| v.as_str()),
                body.get("value").and_then(|v| v.as_str()),
            ) else {
                return Err((400u16, "key and value are required".to_string()));
            };
            let scope = body.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            let source = body
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("http");
            let trust = body.get("trust").and_then(|v| v.as_i64()).unwrap_or(0);
            let version = m
                .keyed
                .set(scope, key, value, source, trust, fact_valid_from(body)?);
            Ok(serde_json::to_value(version).unwrap_or(json!({})))
        }
        ("POST", "/fact/get") => {
            let key = body
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "key is required".to_string()))?;
            let scope = body.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            Ok(serde_json::to_value(m.keyed.get(scope, key)).unwrap_or(json!({})))
        }
        ("GET", "/fact/get") => {
            let key = query_param(query, "key").ok_or((400u16, "key is required".to_string()))?;
            let scope = query_param(query, "scope").unwrap_or_default();
            Ok(serde_json::to_value(m.keyed.get(&scope, &key)).unwrap_or(json!({})))
        }
        ("POST", "/fact/delete") => {
            let key = body
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "key is required".to_string()))?;
            let scope = body.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            let source = body
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("http");
            let trust = body.get("trust").and_then(|v| v.as_i64()).unwrap_or(0);
            let version = m
                .keyed
                .delete(scope, key, source, trust, fact_valid_from(body)?);
            Ok(serde_json::to_value(version).unwrap_or(json!({})))
        }
        ("POST", "/fact/history") => {
            let key = body
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "key is required".to_string()))?;
            let scope = body.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            Ok(json!({
                "scope": scope,
                "key": key,
                "versions": m.keyed.history(scope, key),
            }))
        }
        ("GET", "/fact/history") => {
            let key = query_param(query, "key").ok_or((400u16, "key is required".to_string()))?;
            let scope = query_param(query, "scope").unwrap_or_default();
            Ok(json!({
                "scope": scope,
                "key": key,
                "versions": m.keyed.history(&scope, &key),
            }))
        }
        ("POST", "/cache/lookup") => {
            let q = body
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or((400u16, "query is required".to_string()))?;
            let threshold = body.get("threshold").and_then(|v| v.as_f64());
            m.cache
                .lookup(q, threshold)
                .into_json()
                .map_err(|e| (500u16, e))
        }
        ("POST", "/cache/store") => {
            let (Some(q), Some(a)) = (
                body.get("query").and_then(|v| v.as_str()),
                body.get("answer").and_then(|v| v.as_str()),
            ) else {
                return Err((400u16, "query and answer are required".to_string()));
            };
            let entry = m.cache.store(q, a).map_err(|e| (500u16, e))?;
            serde_json::to_value(entry).map_err(|e| (500u16, e.to_string()))
        }
        ("GET", "/cache/stats") => Ok(m.cache.stats()),
        ("GET", "/stats") => Ok(m.stats()),
        _ => Err((404u16, "not found".to_string())),
    }
}
