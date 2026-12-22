// Cosine floor calibration for the starscribe-mini all-domains temporal-fix ep4
// semantic leg, structured docs (recalibrated 2026-12-22;
// previously starscribe-mini raw docs, before that Ternlight mini).
// Docs embed in structured atomic format through memory_format,
// the production shape; queries stay raw.
//
// Measures, through the exact production path (TernlightEmbedder vectors
// quantized to int8 with store::quantize_i8, cosine = int8 dot * scales,
// the same arithmetic engine.rs and mem/hybrid.rs run):
//
//   positives        20 paraphrase query -> correct doc pairs (the
//                    embed_bench fixture, recall@1 18/20)
//   negatives        100 unrelated pairs: 20 domain query fragments each
//                    paired with 5 docs from other domains (offsets 1..=5)
//   in-domain negs   each paraphrase query against the other 19 bench
//                    docs (380 pairs): topical neighbours in one corpus,
//                    the noise a real memory store actually contains
//   short positives  the paraphrase positives whose query carries fewer
//                    than 4 non-stopword tokens (matcher::tokenize)
//
// The admission floors (mem::hybrid::SEMANTIC_THRESHOLD for recall,
// MATCH_SEMANTIC_THRESHOLD for auto-injection, and the short-query
// floor) are set from these distributions; rerun after any embedder
// or quantization change before touching any of them.
// Run: cargo run --release --example cosine_calibration

use memrie::embedder::{Embedder, TernlightEmbedder};
use memrie::matcher;
use memrie::memory_format;
use memrie::store::quantize_i8;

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

/// Twenty unrelated domains: (doc statement, query fragment about it).
/// Negative pairs join a query to docs at offsets 1..=5, so no negative
/// pair shares a domain.
const DOMAINS: [(&str, &str); 20] = [
    (
        "Sourdough starter needs feeding with flour and water twice daily",
        "keeping bread starter alive between bakes",
    ),
    (
        "Jupiter has a great red spot storm larger than Earth",
        "biggest planet giant storm spot",
    ),
    (
        "The marathon route crosses the river bridge at mile eighteen",
        "long distance race course river crossing",
    ),
    (
        "Dividend stocks pay shareholders a portion of company profits quarterly",
        "income shares paying out every quarter",
    ),
    (
        "Tomato seedlings need full sun and well drained soil",
        "growing young tomato plants sunlight",
    ),
    (
        "The violin section tunes to the oboe before the concert",
        "orchestra strings tuning before performance",
    ),
    (
        "Iceland sits on the mid Atlantic ridge between tectonic plates",
        "island nation split by continental plates",
    ),
    (
        "Photosynthesis converts sunlight water and carbon dioxide into glucose",
        "plants making sugar from sunlight",
    ),
    (
        "The printing press spread books across Europe in the fifteenth century",
        "invention that mass produced books in Europe",
    ),
    (
        "Water boils at lower temperature at high altitude mountain camps",
        "boiling point drops in the mountains",
    ),
    (
        "The goalkeeper saved the penalty kick in the final minute",
        "keeper stops spot kick late in match",
    ),
    (
        "Honey bees communicate flower locations with a waggle dance",
        "bees dancing to show where flowers are",
    ),
    (
        "The violin maker varnished the spruce top with amber resin",
        "luthier finishing a wooden instrument top",
    ),
    (
        "Glaciers carve U shaped valleys as they slowly advance",
        "ice sheets shaping mountain valleys",
    ),
    (
        "The chess champion sacrificed her queen for a mating attack",
        "giving up the queen to force checkmate",
    ),
    (
        "Coral reefs support a quarter of all marine species",
        "ocean reef habitat for sea life",
    ),
    (
        "The orchestra conductor raised his baton and the hall fell silent",
        "maestro lifts baton audience quiet",
    ),
    (
        "Volcanic ash clouds grounded flights across northern Europe",
        "eruption ash stopping aeroplanes flying",
    ),
    (
        "The blacksmith hammered the glowing horseshoe on the anvil",
        "forging iron shoe for a horse",
    ),
    (
        "Penguins huddle together to survive Antarctic winter storms",
        "flightless birds grouping against polar cold",
    ),
];

fn structured(doc: &str) -> String {
    memory_format::fact_embedding_texts(doc).join("\n")
}

fn quantized_cosine(embedder: &TernlightEmbedder, a: &str, b: &str) -> f64 {
    let va: Vec<f32> = embedder
        .embed(a)
        .unwrap()
        .iter()
        .map(|x| *x as f32)
        .collect();
    let vb: Vec<f32> = embedder
        .embed(b)
        .unwrap()
        .iter()
        .map(|x| *x as f32)
        .collect();
    let (qa, sa) = quantize_i8(&va);
    let (qb, sb) = quantize_i8(&vb);
    let dot: i32 = qa
        .iter()
        .zip(qb.iter())
        .map(|(x, y)| *x as i32 * *y as i32)
        .sum();
    dot as f64 * sa as f64 * sb as f64
}

fn stats(name: &str, mut values: Vec<f64>) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    let pct = |p: f64| values[(((n - 1) as f64) * p).round() as usize];
    let mean = values.iter().sum::<f64>() / n as f64;
    println!(
        "{name:<18} n={n:<4} min={:.3} p10={:.3} p25={:.3} p50={:.3} mean={:.3} p75={:.3} p90={:.3} p95={:.3} p99={:.3} max={:.3}",
        values[0],
        pct(0.10),
        pct(0.25),
        pct(0.50),
        mean,
        pct(0.75),
        pct(0.90),
        pct(0.95),
        pct(0.99),
        values[n - 1]
    );
    for floor in [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40] {
        let above = values.iter().filter(|v| **v >= floor).count();
        println!("    >= {floor:.2}: {above}/{n}");
    }
}

fn main() {
    let embedder = TernlightEmbedder::new();

    let mut positives = Vec::new();
    let mut short_positives = Vec::new();
    for (query, expected) in QUERIES {
        let cos = quantized_cosine(&embedder, query, &structured(DOCS[expected]));
        let tokens = matcher::tokenize(query).len();
        println!("pos cos={cos:.3} tokens={tokens} q={query:?}");
        positives.push(cos);
        if tokens < 4 {
            short_positives.push(cos);
        }
    }

    let mut negatives = Vec::new();
    let mut negative_pairs: Vec<(f64, &str, &str)> = Vec::new();
    for (i, (_, query)) in DOMAINS.iter().enumerate() {
        for offset in 1..=5 {
            let doc = DOMAINS[(i + offset) % DOMAINS.len()].0;
            let cos = quantized_cosine(&embedder, query, &structured(doc));
            negatives.push(cos);
            negative_pairs.push((cos, query, doc));
        }
    }
    negative_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("\ntop unrelated negative pairs:");
    for (cos, query, doc) in negative_pairs.iter().take(10) {
        println!("neg cos={cos:.3} q={query:?} doc={doc:?}");
    }

    // Short-query negatives: each domain query truncated to its first
    // two words, against the same five unrelated docs.
    let mut short_negatives = Vec::new();
    for (i, (_, query)) in DOMAINS.iter().enumerate() {
        let short: String = query
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        for offset in 1..=5 {
            let doc = DOMAINS[(i + offset) % DOMAINS.len()].0;
            short_negatives.push(quantized_cosine(&embedder, &short, &structured(doc)));
        }
    }

    let mut in_domain = Vec::new();
    for (query, expected) in QUERIES {
        for (j, doc) in DOCS.iter().enumerate() {
            if j != expected {
                in_domain.push(quantized_cosine(&embedder, query, &structured(doc)));
            }
        }
    }

    // Same-domain pairs from DOMAINS: extra positives in ordinary
    // (non-memory) language, a sanity check on the paraphrase fixture.
    let domain_positives: Vec<f64> = DOMAINS
        .iter()
        .map(|(doc, query)| quantized_cosine(&embedder, query, &structured(doc)))
        .collect();

    println!();
    stats("positives", positives);
    stats("short positives", short_positives);
    stats("domain positives", domain_positives);
    stats("unrelated negs", negatives);
    stats("short-query negs", short_negatives);
    stats("in-domain negs", in_domain);

    // WordPiece UNK ratios (active tokens, specials excluded) for the
    // script guard: English and code should sit near zero, scripts the
    // English vocab cannot represent near one.
    println!("\nUNK ratios:");
    for text in [
        "User prefers dark mode interface and blue accent colour",
        "streamleap cutover og3.6 auxlo.xyz deploy checklist",
        "Пользователь предпочитает тёмную тему интерфейса",
        "用户偏好深色界面和蓝色强调色",
        "المستخدم يفضل الواجهة الداكنة مع اللون الأزرق",
        "Mo fẹ́ràn ojú-ìwé dúdú pẹ̀lú àwọ̀ búlúù",
        "zzqxj kvbtp wqzxj plmokn",
    ] {
        let ids = tern_engine::tokenize(text);
        let active: Vec<u32> = ids.into_iter().filter(|id| *id != 0).collect();
        let body = active.len().saturating_sub(2);
        let unk = active.iter().filter(|id| **id == 100).count();
        println!(
            "unk={:.3} ({unk}/{body}) {text:?}",
            if body == 0 {
                0.0
            } else {
                unk as f64 / body as f64
            }
        );
    }

    // Cross-script cosines against the English dark-mode doc and an
    // unrelated English doc: whether a non-Latin query's cosine means
    // anything at all in this embedding space.
    println!("\ncross-script cosines (dark-mode doc / refund doc):");
    for text in [
        "Пользователь предпочитает тёмную тему интерфейса",
        "用户偏好深色界面和蓝色强调色",
        "المستخدم يفضل الواجهة الداكنة مع اللون الأزرق",
        "he likes a dark theme with blue highlights",
    ] {
        println!(
            "cos={:.3}/{:.3} {text:?}",
            quantized_cosine(&embedder, text, &structured(DOCS[0])),
            quantized_cosine(&embedder, text, &structured(DOCS[3]))
        );
    }
}
