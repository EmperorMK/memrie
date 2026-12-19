// RSS breakdown probe: stage-by-stage VmRSS/VmHWM + smaps rollup.
// Run: cargo run --release --example rss_probe
use std::sync::Arc;
use std::time::Instant;

fn rss(stage: &str) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        status
            .lines()
            .find(|l| l.starts_with(k))
            .unwrap_or("")
            .to_string()
    };
    let rollup = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let pss = rollup
        .lines()
        .find(|l| l.starts_with("Pss:"))
        .unwrap_or("")
        .to_string();
    println!("{stage:<28} {} | {} | Pss {}", get("VmRSS"), get("VmHWM"), pss.trim());
}

fn main() {
    rss("start");
    let ids = tern_engine::tokenize("Hello, WÖRLD! Café naïve résumé — don't split 12345 tokens.");
    println!("tokenize tricky: {:?}", &ids[..16]);
    let ids2 = tern_engine::tokenize("User prefers dark mode interface and blue accent colour");
    println!("tokenize plain: {:?}", &ids2[..12]);
    rss("after tokenizer init");
    let t = Instant::now();
    let v = tern_engine::embed("User prefers dark mode interface and blue accent colour");
    println!("first embed {:.1}ms dim={} v0={:.5}", t.elapsed().as_secs_f64() * 1000.0, v.len(), v[0]);
    rss("after model load + 1 embed");
    let texts = [
        "he likes a dark theme with blue highlights",
        "when must the work be handed over now",
        "cannot sign in, credential recovery link fails",
        "how do I get my cash back",
        "moving billing data store to a new SQL engine",
    ];
    let mut times = Vec::new();
    for i in 0..200 {
        let s = Instant::now();
        std::hint::black_box(tern_engine::embed(texts[i % texts.len()]));
        times.push(s.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("embed p50={:.2}ms p95={:.2}ms", times[100], times[190]);
    rss("after 200 embeds");
    // Long input: full 128-token scratch path.
    let long = "memory ".repeat(120);
    std::hint::black_box(tern_engine::embed(&long));
    rss("after 128-token embed");
    // SQLite + semantic vectors: 2000 facts stored, then recall scan.
    let path = std::env::temp_dir().join(format!("memrie-rss-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mem = memrie::mem::semantic::SemanticMemory::with_local(Arc::new(
        memrie::store::SqliteStore::new(path.to_str().unwrap()),
    ));
    rss("after sqlite open");
    for i in 0..2000 {
        mem.add(&format!("fact number {i} about topic {} and preference {}", i % 50, i % 7), "probe");
    }
    rss("after 2000 facts added");
    let t = Instant::now();
    let hits = mem.recall("which preference applies to topic 12", 5);
    println!("recall 2000 facts: {} hits in {:.1}ms", hits.len(), t.elapsed().as_secs_f64() * 1000.0);
    rss("after recall scan");
    let _ = std::fs::remove_file(&path);
}
