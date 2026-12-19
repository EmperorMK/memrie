// Memrie MCP server (stdio transport, newline-delimited JSON-RPC 2.0)
// Port of src/mcp.ts, extended with keyed-fact certain-answer tools.

use std::io::{BufRead, Write};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::context::BuildInput;
use crate::Memrie;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn tools_json() -> Value {
    json!({
        "tools": [
            {
                "name": "memrie_build_context",
                "description": "Build packed context within token budget from memory, docs, tools, history. Returns prompt ready for LLM.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Current user query" },
                        "memory": { "type": "string", "description": "AGENTS.md content" },
                        "docs": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string" },
                                    "source": { "type": "string" },
                                    "score": { "type": "number" }
                                },
                                "required": ["content", "source", "score"]
                            }
                        },
                        "tools": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "description": { "type": "string" }
                                }
                            }
                        },
                        "history": { "type": "array", "items": { "type": "string" } },
                        "budget": {
                            "type": "object",
                            "properties": {
                                "total": { "type": "number" },
                                "memory": { "type": "number" },
                                "docs": { "type": "number" }
                            }
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "memrie_cache_lookup",
                "description": "Lookup embedding cache for similar query. Returns cached answer if similarity >= threshold.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "threshold": { "type": "number", "description": "Cosine threshold, default 0.92" }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "memrie_cache_store",
                "description": "Store query and answer in embedding cache for future hits.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "answer": { "type": "string" }
                    },
                    "required": ["query", "answer"]
                }
            },
            {
                "name": "memrie_memory_add",
                "description": "Add a distilled fact to semantic memory. Deduped and searchable.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "Fact text" },
                        "source": { "type": "string", "description": "Source, e.g. conversation" }
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "memrie_memory_recall",
                "description": "Recall facts from semantic memory by query. Returns ranked facts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "limit": { "type": "number" }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "memrie_episodic_add",
                "description": "Add an episodic event with importance. Auto-evicts and compresses.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "raw": { "type": "string" },
                        "summary": { "type": "string" },
                        "importance": { "type": "number", "description": "0-1, 0.9 for critical" }
                    },
                    "required": ["raw"]
                }
            },
            {
                "name": "memrie_working_add",
                "description": "Add a turn to working memory (RAM, current conversation).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "role": { "type": "string", "enum": ["user", "assistant", "tool"] },
                        "content": { "type": "string" }
                    },
                    "required": ["content"]
                }
            },
            {
                "name": "memrie_fact_set",
                "description": "Append a version of a keyed fact (e.g. user.city). Conflicts are decided by trust and valid time, never by arrival order. Returns the stored version.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string", "description": "Fact key, e.g. user.city" },
                        "value": { "type": "string" },
                        "source": { "type": "string", "description": "Where this version came from" },
                        "trust": { "type": "number", "description": "Source trust, higher wins. Default 0" },
                        "valid_from": { "description": "Epoch seconds or YYYY-MM-DD. Omit for an undated version, which stays incomparable at equal trust" },
                        "scope": { "type": "string", "description": "Namespace, default empty" }
                    },
                    "required": ["key", "value"]
                }
            },
            {
                "name": "memrie_fact_get",
                "description": "Certain answer for a keyed fact: determined with a value, not_stored, or undetermined with the maximal conflicting versions as evidence. Never picks a silent winner.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string" },
                        "scope": { "type": "string" }
                    },
                    "required": ["key"]
                }
            },
            {
                "name": "memrie_fact_delete",
                "description": "Append a deletion tombstone version for a keyed fact. The tombstone competes under the same trust and valid-time priority as values.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string" },
                        "source": { "type": "string" },
                        "trust": { "type": "number" },
                        "valid_from": { "description": "Epoch seconds or YYYY-MM-DD" },
                        "scope": { "type": "string" }
                    },
                    "required": ["key"]
                }
            },
            {
                "name": "memrie_fact_history",
                "description": "All stored versions of a keyed fact, oldest first.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string" },
                        "scope": { "type": "string" }
                    },
                    "required": ["key"]
                }
            }
        ]
    })
}

fn text_result(v: Value) -> Value {
    json!({ "content": [{ "type": "text", "text": serde_json::to_string_pretty(&v).unwrap_or_default() }] })
}

fn error_result(msg: String) -> Value {
    json!({ "content": [{ "type": "text", "text": format!("Error: {}", msg) }], "isError": true })
}

fn fact_valid_from(a: &serde_json::Map<String, Value>) -> Result<Option<i64>, String> {
    match a.get("valid_from") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| "valid_from must be epoch seconds or a date".to_string()),
        Some(Value::String(d)) => crate::keyed::parse_valid_from(d).map(Some),
        Some(_) => Err("valid_from must be epoch seconds or a date".to_string()),
    }
}

fn call_tool(memrie: &Memrie, name: &str, args: &Value) -> Value {
    let a = args.as_object().cloned().unwrap_or_default();
    match name {
        "memrie_build_context" => {
            let input: BuildInput = match serde_json::from_value(args.clone()) {
                Ok(i) => i,
                Err(e) => return error_result(e.to_string()),
            };
            text_result(serde_json::to_value(memrie.build_context(&input)).unwrap_or(json!({})))
        }
        "memrie_cache_lookup" => {
            let Some(query) = a.get("query").and_then(|v| v.as_str()) else {
                return error_result("query is required".into());
            };
            let threshold = a.get("threshold").and_then(|v| v.as_f64());
            match memrie.cache.lookup(query, threshold).into_json() {
                Ok(v) => text_result(v),
                Err(e) => error_result(e),
            }
        }
        "memrie_cache_store" => {
            let (Some(query), Some(answer)) = (
                a.get("query").and_then(|v| v.as_str()),
                a.get("answer").and_then(|v| v.as_str()),
            ) else {
                return error_result("query and answer are required".into());
            };
            match memrie.cache.store(query, answer) {
                Ok(entry) => text_result(serde_json::to_value(entry).unwrap_or(json!({}))),
                Err(e) => error_result(e),
            }
        }
        "memrie_memory_add" => {
            let Some(text) = a.get("text").and_then(|v| v.as_str()) else {
                return error_result("text is required".into());
            };
            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("mcp");
            let id = memrie.semantic.add(text, source);
            text_result(json!({ "id": id, "text": text }))
        }
        "memrie_memory_recall" => {
            let Some(query) = a.get("query").and_then(|v| v.as_str()) else {
                return error_result("query is required".into());
            };
            let limit = a.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            text_result(
                serde_json::to_value(memrie.semantic.recall(query, limit)).unwrap_or(json!([])),
            )
        }
        "memrie_episodic_add" => {
            let Some(raw) = a.get("raw").and_then(|v| v.as_str()) else {
                return error_result("raw is required".into());
            };
            let summary = a
                .get("summary")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| raw.chars().take(200).collect());
            let importance = a.get("importance").and_then(|v| v.as_f64()).unwrap_or(0.5);
            let id = memrie.episodic.add(raw, &summary, importance);
            text_result(json!({ "id": id }))
        }
        "memrie_working_add" => {
            let Some(content) = a.get("content").and_then(|v| v.as_str()) else {
                return error_result("content is required".into());
            };
            let role = a.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            {
                let mut w = memrie.working.lock().unwrap();
                w.add(role, content);
            }
            let working = memrie.working.lock().unwrap().all();
            text_result(json!({ "working": working }))
        }
        "memrie_fact_set" => {
            let (Some(key), Some(value)) = (
                a.get("key").and_then(|v| v.as_str()),
                a.get("value").and_then(|v| v.as_str()),
            ) else {
                return error_result("key and value are required".into());
            };
            let scope = a.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("mcp");
            let trust = a.get("trust").and_then(|v| v.as_i64()).unwrap_or(0);
            let valid_from = match fact_valid_from(&a) {
                Ok(v) => v,
                Err(e) => return error_result(e),
            };
            let version = memrie
                .keyed
                .set(scope, key, value, source, trust, valid_from);
            text_result(serde_json::to_value(version).unwrap_or(json!({})))
        }
        "memrie_fact_get" => {
            let Some(key) = a.get("key").and_then(|v| v.as_str()) else {
                return error_result("key is required".into());
            };
            let scope = a.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            text_result(serde_json::to_value(memrie.keyed.get(scope, key)).unwrap_or(json!({})))
        }
        "memrie_fact_delete" => {
            let Some(key) = a.get("key").and_then(|v| v.as_str()) else {
                return error_result("key is required".into());
            };
            let scope = a.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("mcp");
            let trust = a.get("trust").and_then(|v| v.as_i64()).unwrap_or(0);
            let valid_from = match fact_valid_from(&a) {
                Ok(v) => v,
                Err(e) => return error_result(e),
            };
            let version = memrie.keyed.delete(scope, key, source, trust, valid_from);
            text_result(serde_json::to_value(version).unwrap_or(json!({})))
        }
        "memrie_fact_history" => {
            let Some(key) = a.get("key").and_then(|v| v.as_str()) else {
                return error_result("key is required".into());
            };
            let scope = a.get("scope").and_then(|v| v.as_str()).unwrap_or("");
            text_result(json!({
                "scope": scope,
                "key": key,
                "versions": memrie.keyed.history(scope, key),
            }))
        }
        other => error_result(format!("Unknown tool: {}", other)),
    }
}

fn handle(memrie: &Memrie, method: &str, params: Option<&Value>) -> Result<Value, (i64, String)> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "memrie", "version": VERSION }
        })),
        "tools/list" => Ok(tools_json()),
        "tools/call" => {
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            let args = params
                .and_then(|p| p.get("arguments"))
                .cloned()
                .unwrap_or(json!({}));
            Ok(call_tool(memrie, name, &args))
        }
        "ping" => Ok(json!({})),
        m if m.starts_with("notifications/") => Ok(json!({})), // never reached: no id
        _ => Err((-32601, "Method not found".to_string())),
    }
}

pub fn run(memrie: Arc<Memrie>) {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = msg.get("id").cloned();
        let Some(id) = id else { continue }; // notifications get no response
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = msg.get("params");
        let resp = match handle(&memrie, method, params) {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
            }
        };
        let _ = writeln!(out, "{}", resp);
        let _ = out.flush();
    }
}
