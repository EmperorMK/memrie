// Benchmark: Ternlight mini vs the retired hashed bag-of-words embedder on
// the 20 paraphrase queries used during evaluation, plus hybrid recall
// through SemanticMemory, embed latency, and peak RSS.
// Run: cargo run --release --example embed_bench

use std::sync::Arc;
use std::time::Instant;

use memrie::embedder::{Embedder, TernlightEmbedder};
use memrie::engine::{ClaimInput, Engine};
use memrie::memory_format;
use memrie::mem::semantic::SemanticMemory;
use memrie::store::SqliteStore;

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

/// The retired hashed bag-of-words embedder, kept here only as baseline.
fn hashed(text: &str) -> Vec<f64> {
    let mut vec = vec![0.0f64; 384];
    let mut tok = String::new();
    let mut flush = |tok: &mut String, vec: &mut Vec<f64>| {
        if tok.is_empty() {
            return;
        }
        let mut h: u32 = 0;
        for ch in tok.chars() {
            h = h.wrapping_mul(31).wrapping_add(ch as u32);
        }
        vec[(h as usize) % 384] += 1.0;
        tok.clear();
    };
    for ch in text.to_lowercase().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            tok.push(ch);
        } else {
            flush(&mut tok, &mut vec);
        }
    }
    flush(&mut tok, &mut vec);
    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
    vec.iter().map(|v| v / norm).collect()
}

fn recall_at(embed: &dyn Fn(&str) -> Vec<f64>) -> (usize, usize) {
    let dv: Vec<Vec<f64>> = DOCS.iter().map(|d| embed(d)).collect();
    let (mut h1, mut h3) = (0, 0);
    for (q, exp) in QUERIES {
        let qv = embed(q);
        let mut ranked: Vec<(f64, usize)> = dv
            .iter()
            .enumerate()
            .map(|(i, v)| (qv.iter().zip(v).map(|(a, b)| a * b).sum(), i))
            .collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        if ranked[0].1 == exp {
            h1 += 1;
        }
        if ranked[..3].iter().any(|r| r.1 == exp) {
            h3 += 1;
        }
    }
    (h1, h3)
}

fn main() {
    let tern = TernlightEmbedder::new();
    let t = Instant::now();
    let first = tern.embed(DOCS[0]).unwrap();
    let cold_ms = t.elapsed().as_secs_f64() * 1000.0;

    let (h1, h3) = recall_at(&|s| hashed(s));
    println!("hashed baseline: recall@1 {}/20 recall@3 {}/20", h1, h3);
    let (t1, t3) = recall_at(&|s| tern.embed(s).unwrap());
    // Structured docs, raw queries: the production shape after the
    // memory_format patch (docs formatted, queries untouched).
    let structured: Vec<String> = DOCS
        .iter()
        .map(|d| memory_format::fact_embedding_texts(d).join("\n"))
        .collect();
    let (s1, s3) = {
        let dv: Vec<Vec<f64>> = structured.iter().map(|d| tern.embed(d).unwrap()).collect();
        let (mut h1, mut h3) = (0, 0);
        for (q, exp) in QUERIES {
            let qv = tern.embed(q).unwrap();
            let mut ranked: Vec<(f64, usize)> = dv
                .iter()
                .enumerate()
                .map(|(i, v)| (qv.iter().zip(v).map(|(a, b)| a * b).sum(), i))
                .collect();
            ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            if ranked[0].1 == exp { h1 += 1; }
            if ranked[..3].iter().any(|r| r.1 == exp) { h3 += 1; }
        }
        (h1, h3)
    };
    println!("structured docs: recall@1 {}/20 recall@3 {}/20", s1, s3);
    println!(
        "ternlight mini:  recall@1 {}/20 recall@3 {}/20 dim={} cold_first_embed={:.1}ms",
        t1,
        t3,
        first.len(),
        cold_ms
    );

    // Hybrid recall end to end through SQLite.
    let path = std::env::temp_dir().join(format!("memrie-bench-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mem = SemanticMemory::with_local(Arc::new(SqliteStore::new(path.to_str().unwrap())));
    for d in DOCS {
        mem.add(d, "bench");
    }
    let (mut hh1, mut hh3) = (0, 0);
    for (q, exp) in QUERIES {
        let hits = mem.recall(q, 3);
        if hits.first().map(|h| h.text.as_str()) == Some(DOCS[exp]) {
            hh1 += 1;
        } else {
            println!(
                "hybrid miss exp={} q={:?} top={:?}",
                exp,
                q,
                hits.first().map(|h| h.text.as_str())
            );
        }
        if hits.iter().any(|h| h.text == DOCS[exp]) {
            hh3 += 1;
        }
    }
    println!("hybrid recall:   recall@1 {}/20 recall@3 {}/20", hh1, hh3);

    // Next-four checks: second-hop edge recall and as-of temporal.
    let e = Engine::open(":memory:").unwrap();
    let claim = |text: &str, session: &str, key: Option<&str>, valid_from: Option<i64>| {
        e.insert_claim(&ClaimInput {
            kind: "fact".into(),
            key: key.map(str::to_string),
            text: text.into(),
            scope: "owner".into(),
            source: "bench".into(),
            session: Some(session.into()),
            confidence: 0.9,
            trust: 1,
            valid_from,
            recorded_at: valid_from,
            ..Default::default()
        })
        .unwrap();
    };
    claim("Tunnel sleeps after twenty minutes idle Zorblax", "s1", None, None);
    claim("Wake splash page publishes signed ephemeral event Zorblax", "s1", None, None);
    claim("User editor is Vim for daily coding work", "s2", Some("editor"), Some(1_767_225_600_000));
    claim("User editor is Helix for daily coding work", "s3", Some("editor"), Some(1_772_323_200_000));
    e.consolidate();
    e.set_leg_modes("active", "shadow", "shadow");
    let hop = e.match_query("tunnel sleeps idle minutes", "owner", "standard", &[]);
    let hop_ok = hop["text"].as_str().unwrap_or("").contains("splash");
    let feb = e.recall_as_of("editor daily coding", "owner", "standard", 1_767_312_000_000, false);
    let asof_ok = feb.to_string().contains("Vim") && !feb.to_string().contains("Helix");
    println!("second-hop edge: {} as-of temporal: {}", if hop_ok { "hit" } else { "MISS" }, if asof_ok { "hit" } else { "MISS" });
    let _ = std::fs::remove_file(&path);

    let texts: Vec<&str> = DOCS
        .iter()
        .chain(QUERIES.iter().map(|q| &q.0))
        .cloned()
        .collect();
    let mut times = Vec::new();
    for i in 0..300 {
        let s = Instant::now();
        std::hint::black_box(tern.embed(texts[i % texts.len()]).unwrap());
        times.push(s.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let hwm = status
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .unwrap_or("");
    println!(
        "embed latency: p50={:.2}ms p95={:.2}ms mean={:.2}ms {}",
        times[150],
        times[285],
        times.iter().sum::<f64>() / 300.0,
        hwm
    );
}
