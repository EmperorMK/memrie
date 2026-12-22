// Cosine guard tests: calibrated floors by surface, short-query raise,
// relative drop-off, small-tier semantic-only cap, and the WordPiece
// UNK / script-mismatch guards. Calibration data and rationale live in
// src/mem/hybrid.rs and examples/cosine_calibration.rs; several fixtures
// here select pairs by measured quantized cosine so the test states the
// band it exercises instead of assuming a pair lands in it.

use std::collections::HashSet;
use std::sync::Arc;

use memrie::embedder::{Embedder, TernlightEmbedder};
use memrie::engine::{ClaimInput, Engine};
use memrie::matcher;
use memrie::memory_format;
use memrie::mem::hybrid;
use memrie::mem::semantic::SemanticMemory;
use memrie::store::{quantize_i8, SqliteStore};
use serde_json::Value;

fn engine() -> Engine {
    Engine::open(":memory:").unwrap()
}

fn claim(e: &Engine, text: &str) {
    e.insert_claim(&ClaimInput {
        kind: "fact".into(),
        text: text.into(),
        scope: "owner".into(),
        source: "test".into(),
        confidence: 0.9,
        trust: 1,
        ..Default::default()
    })
    .unwrap();
}

fn hit_texts(result: &Value) -> Vec<String> {
    result["hits"]
        .as_array()
        .map(|hits| {
            hits.iter()
                .map(|h| h["text"].as_str().unwrap_or_default().to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// Production cosine: int8-quantized vectors, dot times scales.
/// The doc side embeds structured atomic format, as claims do.
fn quantized_cosine(a: &str, b: &str) -> f64 {
    let b = &memory_format::claim_embedding_texts("fact", None, b, "active").join("\n");
    let embedder = TernlightEmbedder::new();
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

fn no_token_overlap(query: &str, doc: &str) -> bool {
    let doc_tokens: HashSet<String> = matcher::tokenize(doc).into_iter().collect();
    matcher::tokenize(query)
        .iter()
        .all(|t| !doc_tokens.contains(t))
}

const POOL: [&str; 20] = [
    "Sourdough starter needs feeding with flour and water twice daily",
    "Jupiter has a great red spot storm larger than Earth",
    "The marathon route crosses the river bridge at mile eighteen",
    "Dividend stocks pay shareholders a portion of company profits quarterly",
    "Tomato seedlings need full sun and well drained soil",
    "The violin section tunes to the oboe before the concert",
    "Iceland sits on the mid Atlantic ridge between tectonic plates",
    "Photosynthesis converts sunlight water and carbon dioxide into glucose",
    "The printing press spread books across Europe in the fifteenth century",
    "Water boils at lower temperature at high altitude mountain camps",
    "The goalkeeper saved the penalty kick in the final minute",
    "Honey bees communicate flower locations with a waggle dance",
    "The violin maker varnished the spruce top with amber resin",
    "Glaciers carve U shaped valleys as they slowly advance",
    "The chess champion sacrificed her queen for a mating attack",
    "Coral reefs support a quarter of all marine species",
    "The orchestra conductor raised his baton and the hall fell silent",
    "Volcanic ash clouds grounded flights across northern Europe",
    "The blacksmith hammered the glowing horseshoe on the anvil",
    "Penguins huddle together to survive Antarctic winter storms",
];

#[test]
fn weak_paraphrase_clears_recall_floor_not_match_floor() {
    // Measured cosine 0.156 on temporal-fix structured docs: the
    // weakest true paraphrase, between recall and match floors.
    let e = engine();
    claim(
        &e,
        "Bond memory file carries standing user facts and rules",
    );
    let query = "where do permanent facts about the person live";
    let recalled = e.recall(query, "owner", "standard");
    assert!(
        hit_texts(&recalled).iter().any(|t| t.contains("Bond")),
        "recall floor must keep the weak paraphrase: {recalled}"
    );
    let matched = e.match_query(query, "owner", "standard", &[]);
    assert_eq!(
        hit_texts(&matched).len(),
        0,
        "match floor must keep it out of auto-injection: {matched}"
    );
}

#[test]
fn short_query_faces_raised_floor() {
    // Find a short query / unrelated doc pair whose cosine clears the
    // recall floor but not the short-query floor, with no lexical
    // overlap to admit it through the other leg.
    let short_queries = [
        "tomato plants",
        "ocean reef",
        "ice sheets",
        "boiling point",
        "keeper stops",
        "biggest planet",
        "plants making",
        "volcanic ash",
        "chess champion",
        "coral reefs",
    ];
    let mut fixture = None;
    for query in short_queries {
        assert!(matcher::tokenize(query).len() < hybrid::SHORT_QUERY_MIN_TOKENS);
        for doc in POOL {
            if !no_token_overlap(query, doc) {
                continue;
            }
            let cos = quantized_cosine(query, doc);
            if (0.15..hybrid::SHORT_QUERY_SEMANTIC_THRESHOLD).contains(&cos) {
                fixture = Some((query, doc, cos));
                break;
            }
        }
        if fixture.is_some() {
            break;
        }
    }
    let (query, doc, cos) = fixture.expect("pool must contain a short-query pair in band");
    let e = engine();
    claim(&e, doc);
    let recalled = e.recall(query, "owner", "standard");
    assert_eq!(
        hit_texts(&recalled).len(),
        0,
        "short query cos {cos:.3} must not semantic-admit: {recalled}"
    );

    // The measured short paraphrase positive (cosine 0.463 on vocabgrow
    // structured docs, two content tokens) still clears the raised floor.
    let e = engine();
    claim(&e, "Refund policy: money returned within fourteen days");
    let recalled = e.recall("how do I get my cash back", "owner", "standard");
    assert!(
        hit_texts(&recalled).iter().any(|t| t.contains("Refund")),
        "{recalled}"
    );
}

#[test]
fn relative_dropoff_drops_semantic_tail() {
    let query = "he likes a dark theme with blue highlights";
    let target = "User prefers dark mode interface and blue accent colour";
    let top = quantized_cosine(query, target);
    assert!(top > 0.45, "target cosine {top:.3}");
    // A semantic-only neighbour well above the floor but more than the
    // drop-off below the top cosine.
    // Structured-doc cosine measured 0.228 on vocabgrow: above the
    // match floor, more than the drop-off below the 0.496 top.
    let tail = "midnight colour scheme with cerulean edging chosen";
    assert!(no_token_overlap(query, tail));
    assert!(
        (0.15..top - hybrid::RELATIVE_DROPOFF - 0.03).contains(&quantized_cosine(query, tail)),
        "tail cosine {:.3}",
        quantized_cosine(query, tail)
    );
    let e = engine();
    claim(&e, target);
    claim(&e, tail);
    let matched = e.match_query(query, "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    assert!(texts.iter().any(|t| t == target), "{matched}");
    assert!(
        !texts.iter().any(|t| t == tail),
        "tail below drop-off must drop from injection: {matched}"
    );
    // Explicit recall keeps the above-floor tail.
    let recalled = e.recall(query, "owner", "standard");
    assert!(
        hit_texts(&recalled).iter().any(|t| t == tail),
        "recall tail must survive: {recalled}"
    );
}

#[test]
fn small_tier_caps_semantic_only_hits() {
    let query = "he likes a dark theme with blue highlights";
    // Paraphrase variants with no shared content tokens: semantic-only
    // by construction. Keep a cluster inside one drop-off window and
    // under the strong exemption, so only the cap can remove them.
    let variants = [
        "dim screen appearance with azure accents is preferred",
        "night mode look with cobalt trim is the favourite",
        "shadowy display styling plus sapphire details are liked",
        "low light visual design with indigo touches preferred",
        "midnight colour scheme with cerulean edging chosen",
        "black background display with azure trim preferred",
        "evening mode visuals and cobalt accents favoured",
        "charcoal interface appearance plus sapphire trim",
        "gloomy palette display with indigo detailing liked",
        "sombre screen styling and cerulean touches chosen",
        "dusky palette visuals with sapphire edging favoured",
        "darkened screen appearance and cobalt detailing chosen",
    ];
    let selected: Vec<(&str, f64)> = variants
        .into_iter()
        .filter(|doc| no_token_overlap(query, doc))
        .map(|doc| (doc, quantized_cosine(query, doc)))
        .filter(|(_, cos)| (0.26..0.35).contains(cos))
        .collect();
    assert!(
        selected.len() > hybrid::SEMANTIC_ONLY_CAP_SMALL,
        "need more in-band variants than the cap, got {}",
        selected.len()
    );
    let max_cos = selected.iter().map(|(_, c)| *c).fold(f64::MIN, f64::max);
    let min_cos = selected.iter().map(|(_, c)| *c).fold(f64::MAX, f64::min);
    assert!(
        max_cos - min_cos <= hybrid::RELATIVE_DROPOFF,
        "cluster must fit one drop-off window: {min_cos:.3}..{max_cos:.3}"
    );
    assert!(max_cos < hybrid::STRONG_COSINE);
    let e = engine();
    for (doc, _) in &selected {
        claim(&e, doc);
    }
    let matched = e.match_query(query, "owner", "small", &[]);
    let texts = hit_texts(&matched);
    let kept_variants = selected
        .iter()
        .filter(|(doc, _)| texts.iter().any(|t| t == doc))
        .count();
    assert_eq!(
        kept_variants,
        hybrid::SEMANTIC_ONLY_CAP_SMALL,
        "small tier must cap semantic-only variants: {matched}"
    );
    // Standard tier has no cap: every in-band variant is admitted.
    let matched = e.match_query(query, "owner", "standard", &[]);
    let texts = hit_texts(&matched);
    let kept_variants = selected
        .iter()
        .filter(|(doc, _)| texts.iter().any(|t| t == doc))
        .count();
    assert_eq!(kept_variants, selected.len(), "{matched}");
}

#[test]
fn cross_script_and_unk_pairs_get_no_semantic_admission() {
    // Arabic query vs the refund doc measured cosine 0.095 on
    // vocabgrow structured docs, with no lexical overlap. Arabic
    // tokenizes with UNK ratio 0, so the script check is not
    // redundant with UNK: its cosine against the correct English
    // doc is -0.078, meaningless either way.
    let e = engine();
    claim(&e, "Refund policy: money returned within fourteen days");
    let recalled = e.recall(
        "المستخدم يفضل الواجهة الداكنة مع اللون الأزرق",
        "owner",
        "standard",
    );
    assert_eq!(hit_texts(&recalled).len(), 0, "{recalled}");

    // Chinese query (UNK ratio 0.857) vs the dark-mode doc, measured
    // cosine 0.148, above the recall floor: query-side guard
    // disables the leg.
    let e = engine();
    claim(
        &e,
        "User prefers dark mode interface and blue accent colour",
    );
    let recalled = e.recall("用户偏好深色界面和蓝色强调色", "owner", "standard");
    assert_eq!(hit_texts(&recalled).len(), 0, "{recalled}");

    // English query vs Chinese doc: doc-side guard, same pair reversed.
    let e = engine();
    claim(&e, "用户偏好深色界面和蓝色强调色");
    let recalled = e.recall(
        "he likes a dark theme with blue highlights",
        "owner",
        "standard",
    );
    assert_eq!(hit_texts(&recalled).len(), 0, "{recalled}");
}

#[test]
fn lexical_path_untouched_by_semantic_guards() {
    // A Chinese fact found by a Chinese query through the substring
    // fallback: disabling the semantic leg must not disable recall.
    let path = std::env::temp_dir().join(format!(
        "memrie-guards-lexical-{}-{}.db",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mem = SemanticMemory::with_local(Arc::new(SqliteStore::new(path.to_str().unwrap())));
    mem.add("用户偏好深色界面和蓝色强调色", "test");
    let hits = mem.recall("深色界面", 3);
    assert_eq!(hits.len(), 1, "{hits:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn doctor_reports_guard_constants() {
    let e = engine();
    let doctor = e.doctor();
    assert_eq!(doctor["semantic_threshold"], hybrid::SEMANTIC_THRESHOLD);
    assert_eq!(
        doctor["match_semantic_threshold"],
        hybrid::MATCH_SEMANTIC_THRESHOLD
    );
    assert_eq!(
        doctor["short_query_semantic_threshold"],
        hybrid::SHORT_QUERY_SEMANTIC_THRESHOLD
    );
    assert_eq!(
        doctor["semantic_only_cap_small"],
        hybrid::SEMANTIC_ONLY_CAP_SMALL
    );
}
