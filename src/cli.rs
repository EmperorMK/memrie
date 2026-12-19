// CLI dispatch, port of src/cli.ts

use std::sync::Arc;

use crate::{engine::Engine, extract, mcp, protocol, serve, Memrie};

fn db_path() -> String {
    std::env::var("MEMRIE_DB").unwrap_or_else(|_| "./memrie.db".to_string())
}

fn get_flag(rest: &[String], flag: &str) -> Option<String> {
    if let Some(idx) = rest.iter().position(|a| a == flag) {
        if let Some(v) = rest.get(idx + 1) {
            return Some(v.clone());
        }
    }
    let pref = format!("{}=", flag);
    if let Some(a) = rest.iter().find(|a| a.starts_with(&pref)) {
        return Some(a[pref.len()..].to_string());
    }
    None
}

fn help() {
    println!(
        "\nMemrie - memory for any agent harness\n\nUsage:\n  memrie <command> [options]\n\nCommands:\n  extract                 Turn conversations into AGENTS.md\n    -m, --memory <file>     Path to AGENTS.md\n    -c, --conversation <file> Path to conversation file\n    -t, --text <text>       Raw conversation text\n    -u, --url <url>         URL to fetch conversation from\n\n  build                   Build packed context within token budget\n    --query <text>          Current query (required)\n    --memory <file>         Path to AGENTS.md\n    --docs <file>           Path to docs JSON [{{content, source, score}}]\n    --tools <file>          Path to tools JSON [{{name, description}}]\n    --budget <json>         Budget JSON e.g. '{{\"total\":8000,\"memory\":3000}}'\n\n  cache                   Embedding cache\n    cache store --query <q> --answer <a>\n    cache lookup --query <q>\n    cache stats\n\n  memory                  Tiered memory\n    memory working [--add <text>] [--list]\n    memory episodic [--add <text>] [--search <q>] [--list]\n    memory semantic [--add <text>] [--search <q>] [--list] [--pin <id>]\n\n  serve                   Start HTTP sidecar\n    --port <port>           Port (default 3000)\n    --db <path>             SQLite path (default ./memrie.db)\n\n  mcp                     Start MCP server (stdio) for Mastra, PydanticAI, etc.

  engine                  Memory engine sidecar (stdio JSON-lines)
    --db <path>             SQLite path (default ./memrie.db)\n\n  --help, -h              Show this help\n  --version, -v           Show version\n\nExamples:\n  memrie extract -m ./AGENTS.md -c ./chat.txt\n  memrie build --query \"Where is my order?\" --memory ./AGENTS.md\n  memrie cache store --query \"How to debounce?\" --answer \"Use setTimeout...\"\n  memrie memory semantic --add \"User prefers direct answers\"\n  memrie serve --port 3000\n  memrie mcp"
    );
}

fn run_build(rest: &[String]) {
    let query = match get_flag(rest, "--query").or_else(|| get_flag(rest, "-q")) {
        Some(q) if !q.is_empty() => q,
        _ => {
            eprintln!("build: --query is required");
            std::process::exit(1);
        }
    };
    let memory = match get_flag(rest, "--memory").or_else(|| get_flag(rest, "-m")) {
        Some(path) => std::fs::read_to_string(&path).unwrap_or_default(),
        None => String::new(),
    };
    let mut docs: Vec<crate::context::Doc> = Vec::new();
    if let Some(path) = get_flag(rest, "--docs") {
        match std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
        {
            Some(d) => docs = d,
            None => eprintln!("Failed to read docs"),
        }
    }
    let mut tools: Vec<crate::context::ToolDef> = Vec::new();
    if let Some(path) = get_flag(rest, "--tools") {
        match std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
        {
            Some(t) => tools = t,
            None => eprintln!("Failed to read tools"),
        }
    }
    let budget = get_flag(rest, "--budget").and_then(|s| serde_json::from_str(&s).ok());
    if get_flag(rest, "--budget").is_some() && budget.is_none() {
        eprintln!("Invalid budget JSON");
    }
    let memrie = Memrie::from_db(&db_path());
    let packet = memrie.build_context(&crate::context::BuildInput {
        query,
        memory: Some(memory),
        docs,
        tools,
        history: Vec::new(),
        budget,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&packet).unwrap_or_else(|_| "{}".to_string())
    );
}

fn run_cache(rest: &[String]) {
    let memrie = Memrie::from_db(&db_path());
    let sub = rest.first().map(|s| s.as_str()).unwrap_or("");
    match sub {
        "store" => {
            let (Some(q), Some(a)) = (
                get_flag(rest, "--query").or_else(|| get_flag(rest, "-q")),
                get_flag(rest, "--answer").or_else(|| get_flag(rest, "-a")),
            ) else {
                eprintln!("cache store: --query and --answer required");
                std::process::exit(1);
            };
            match memrie.cache_answer(&q, &a) {
                Ok(entry) => println!(
                    "{}",
                    serde_json::to_string_pretty(&entry).unwrap_or_else(|_| "{}".to_string())
                ),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "lookup" => {
            let Some(q) = get_flag(rest, "--query").or_else(|| get_flag(rest, "-q")) else {
                eprintln!("cache lookup: --query required");
                std::process::exit(1);
            };
            let res = memrie.cached_query(&q);
            println!(
                "{}",
                serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
            );
        }
        "stats" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&memrie.cache.stats())
                    .unwrap_or_else(|_| "{}".to_string())
            );
        }
        _ => {
            eprintln!("cache: use store, lookup, or stats");
            std::process::exit(1);
        }
    }
}

fn run_memory(rest: &[String]) {
    let memrie = Memrie::from_db(&db_path());
    let tier = rest.first().map(|s| s.as_str()).unwrap_or("");
    let add = get_flag(rest, "--add");
    let search = get_flag(rest, "--search").or_else(|| get_flag(rest, "-q"));
    let list = rest.iter().any(|a| a == "--list");
    let pin = get_flag(rest, "--pin");

    match tier {
        "working" => {
            if let Some(a) = &add {
                memrie.working.lock().unwrap().add("user", a);
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&memrie.working.lock().unwrap().all())
                    .unwrap_or_else(|_| "[]".to_string())
            );
        }
        "episodic" => {
            if let Some(a) = &add {
                let id = memrie
                    .episodic
                    .add(a, &a.chars().take(200).collect::<String>(), 0.5);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({ "id": id }))
                        .unwrap_or_else(|_| "{}".to_string())
                );
            }
            if let Some(s) = &search {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&memrie.episodic.search(s, 10))
                        .unwrap_or_else(|_| "[]".to_string())
                );
            } else if list || add.is_none() {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&memrie.episodic.recent(20))
                        .unwrap_or_else(|_| "[]".to_string())
                );
            }
        }
        "semantic" => {
            if let Some(a) = &add {
                let id = memrie.semantic.add(a, "cli");
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({ "id": id }))
                        .unwrap_or_else(|_| "{}".to_string())
                );
            }
            if let Some(p) = &pin {
                memrie.semantic.pin(p, 1);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({ "pinned": p }))
                        .unwrap_or_else(|_| "{}".to_string())
                );
            }
            if let Some(s) = &search {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&memrie.semantic.recall(s, 10))
                        .unwrap_or_else(|_| "[]".to_string())
                );
            } else if list || add.is_none() {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&memrie.semantic.all(100))
                        .unwrap_or_else(|_| "[]".to_string())
                );
            }
        }
        _ => {
            eprintln!("memory: use working, episodic, or semantic");
            std::process::exit(1);
        }
    }
}

fn print_json<T: serde::Serialize>(v: &T) {
    println!(
        "{}",
        serde_json::to_string_pretty(v).unwrap_or_else(|_| "{}".to_string())
    );
}

fn run_fact(rest: &[String]) {
    let memrie = Memrie::from_db(&db_path());
    let sub = rest.first().map(|s| s.as_str()).unwrap_or("");
    let key = match get_flag(rest, "--key") {
        Some(k) if !k.is_empty() => k,
        _ => {
            eprintln!("fact {}: --key is required", sub);
            std::process::exit(1);
        }
    };
    let scope = get_flag(rest, "--scope").unwrap_or_default();
    let source = get_flag(rest, "--source").unwrap_or_else(|| "cli".to_string());
    let trust: i64 = match get_flag(rest, "--trust") {
        Some(t) => match t.parse() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("fact {}: --trust must be an integer", sub);
                std::process::exit(1);
            }
        },
        None => 0,
    };
    let valid_from = match get_flag(rest, "--valid-from") {
        Some(d) => match crate::keyed::parse_valid_from(&d) {
            Ok(epoch) => Some(epoch),
            Err(e) => {
                eprintln!("fact {}: {}", sub, e);
                std::process::exit(1);
            }
        },
        None => None,
    };
    match sub {
        "set" => {
            let Some(value) = get_flag(rest, "--value") else {
                eprintln!("fact set: --value is required");
                std::process::exit(1);
            };
            print_json(
                &memrie
                    .keyed
                    .set(&scope, &key, &value, &source, trust, valid_from),
            );
        }
        "get" => print_json(&memrie.keyed.get(&scope, &key)),
        "delete" => {
            print_json(
                &memrie
                    .keyed
                    .delete(&scope, &key, &source, trust, valid_from),
            );
        }
        "history" => print_json(&serde_json::json!({
            "scope": scope,
            "key": key,
            "versions": memrie.keyed.history(&scope, &key),
        })),
        _ => {
            eprintln!("fact: use set, get, delete, or history");
            std::process::exit(1);
        }
    }
}

fn run_serve(rest: &[String]) {
    let port = get_flag(rest, "--port")
        .or_else(|| std::env::var("PORT").ok())
        .unwrap_or_else(|| "3000".to_string());
    let db = get_flag(rest, "--db")
        .or_else(|| std::env::var("MEMRIE_DB").ok())
        .unwrap_or_else(|| "./memrie.db".to_string());
    let port_num: u16 = port.parse().unwrap_or(3000);
    println!(
        "Starting Memrie sidecar on http://localhost:{} (db: {})",
        port_num, db
    );
    serve::run(Arc::new(Memrie::from_db(&db)), port_num);
}

pub fn main_cli() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str());
    let rest: Vec<String> = args.iter().skip(1).cloned().collect();
    match cmd {
        None | Some("--help") | Some("-h") | Some("help") => help(),
        Some("--version") | Some("-v") | Some("version") => println!("memrie {}", mcp::VERSION),
        Some("extract") => extract::run(&rest),
        Some("build") | Some("context") => run_build(&rest),
        Some("cache") => run_cache(&rest),
        Some("memory") => run_memory(&rest),
        Some("fact") => run_fact(&rest),
        Some("serve") => run_serve(&rest),
        Some("mcp") => mcp::run(Arc::new(Memrie::from_db(&db_path()))),
        Some("engine") | Some("sidecar") => {
            let db = get_flag(&rest, "--db").unwrap_or_else(db_path);
            match Engine::open(&db) {
                Ok(engine) => protocol::run(Arc::new(engine)),
                Err(e) => {
                    eprintln!("engine: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some(other) => {
            eprintln!("Unknown command: {}", other);
            help();
            std::process::exit(1);
        }
    }
}
