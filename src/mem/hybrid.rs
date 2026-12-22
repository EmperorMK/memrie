// Hybrid retrieval: FTS5 BM25 candidates fused with semantic vector
// candidates. Lexical keeps exact names and identifiers precise, vectors
// rescue zero-overlap paraphrase that BM25 scores exactly zero. A row is
// admitted by an FTS hit or by cosine at or above the semantic floor,
// then both signals rank it. Embedder failure degrades to FTS only.
//
// Cosine guards, calibrated in examples/cosine_calibration.rs through
// the production int8 path (quantized query and doc vectors, dot times
// scales), docs in structured atomic format, queries raw.
// Recalibrated 2026-12-22 on starscribe-mini all-domains
// temporal-fix ep4 (46,364-token vocabulary, structured docs),
// replacing the 2026-12-21 vocabgrow numbers:
//   paraphrase positives (20)      min 0.156, median 0.400,
//                                  20/20 at or above 0.12, 19/20 at
//                                  or above 0.20
//   unrelated negatives (100)      p95 about 0.21, max 0.420,
//                                  13/100 at or above 0.12
//   in-corpus negatives (380)      median 0.064, p95 0.243,
//                                  102/380 at or above 0.12, 37/380
//                                  at or above 0.20
//   short-query negatives (100)    max 0.311, 0/100 at or above
//                                  0.35; the two short paraphrase
//                                  positives sit at 0.446 and 0.508
// Floors unchanged from vocabgrow: recall 0.12, match 0.20,
// short-query 0.35. Every positive still clears recall, one more
// clears match than on vocabgrow, and short-query separation
// held. In-corpus false admission rose (71 to 102 of 380 at the
// recall floor); the relative guards below bound that tail on
// injection surfaces, and explicit recall keeps its tail by
// design.
// The floor
// is split by surface and the flood is bounded by relative guards
// instead of by the floor alone:
//   recall / explicit search   floor 0.12 (weak paraphrase survives)
//   match / auto-injection     floor 0.20 (noise stays out of context)
//   short query (<4 content tokens) floor 0.35 on either surface
//   semantic-only hits in injection surfaces (match, small tier,
//     small fact/episode blocks) must sit within RELATIVE_DROPOFF of
//     the best in-scope cosine, and the small tier caps them; explicit
//     recall keeps its above-floor tail
//   query or doc the WordPiece vocab cannot represent (UNK ratio over
//     0.25) or written in a different script than the other side:
//     semantic leg off for that pair, lexical leg untouched. Measured
//     on temporal-fix: Chinese UNK ratio 0.857, Cyrillic and Arabic
//     tokenize cleanly (ratio 0) yet their cosines against English
//     structured docs are meaningless (Arabic correct doc -0.066,
//     unrelated doc 0.128), which is why the script check exists
//     beside the UNK check.
// All guard inputs are computed after scope filtering in the engine, so
// out-of-scope rows cannot set the drop-off top, fill the cap, or leak.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::embedder::Embedder;
use crate::store::{quantize_i8, Store};

/// Cosine floor for semantic admission on recall surfaces (explicit
/// search, facts and episodes recall). Under the weakest measured
/// true paraphrase on temporal-fix structured docs (0.156); the
/// relative guards below, not this floor, bound the unrelated tail
/// (13/100 unrelated pairs clear it).
pub const SEMANTIC_THRESHOLD: f64 = 0.12;
/// Cosine floor for semantic admission into the auto-injected match
/// block. 19/20 paraphrase positives clear it; in-corpus false
/// admission falls from 102/380 to 37/380 against the recall floor.
pub const MATCH_SEMANTIC_THRESHOLD: f64 = 0.20;
/// Queries with fewer than this many non-stopword tokens carry too
/// little context for a low cosine to mean anything.
pub const SHORT_QUERY_MIN_TOKENS: usize = 4;
/// Floor for short queries on either surface. Short-query negatives
/// maxed at 0.316 (0/100 at or above this), the short paraphrase
/// positives sit at 0.417 and 0.463, so recall survives the raise.
pub const SHORT_QUERY_SEMANTIC_THRESHOLD: f64 = 0.35;
/// A semantic-only hit (no lexical admission of its own) on an
/// injection surface must sit within this much of the best
/// guard-passing in-scope cosine. A
/// strong top hit silences the topical tail under it; a weak top hit
/// (the 0.156 paraphrase) still admits its own cluster.
pub const RELATIVE_DROPOFF: f64 = 0.10;
/// Small-tier cap on semantic-only hits per result block. Lexical hits
/// never count against it, and a hit at or above STRONG_COSINE is
/// exempt: near-duplicate meaning is not flood.
pub const SEMANTIC_ONLY_CAP_SMALL: usize = 2;
pub const STRONG_COSINE: f64 = 0.55;
/// WordPiece [UNK] share above which the local vocab is not
/// representing the text and its cosine is not evidence.
pub const UNK_RATIO_MAX: f64 = 0.25;
/// Entity prior alpha: top lexical docs vote for their entity, vote
/// share times this alpha is added to every admitted doc of that
/// entity. Measured 2026-12-22 on bench2k cross-chat (descriptor
/// queries, no entity name): alpha 0.3 lifted structured R@1 0.048
/// to 0.268 and overall 0.556 to 0.643, alpha 0.4 flat, so 0.2 to
/// 0.3 is the band. Production fusion differs (per-doc FTS already
/// present), so the leg ships shadow-gated: shadow logs the would-be
/// prior and ranking change, active applies it. Admission is never
/// changed by the prior, ranking only, so it cannot inject noise
/// the gates kept out.
pub const ENTITY_PRIOR_ALPHA: f64 = 0.25;
/// Session entity hint alpha: soft boost for docs of the
/// conversation's current entity. Measured alpha 0.2: gold-entity
/// cross-chat R@1 0.285, wrong-entity 0.048 identical to baseline.
/// Alpha 0.3 reached 0.352 but wrong-entity harm appeared, so 0.2
/// is the safe setting. Decays by half per turn since mention.
pub const SESSION_ENTITY_PRIOR_ALPHA: f64 = 0.2;
/// Lexical voters considered for the entity prior, strongest first.
pub const ENTITY_PRIOR_VOTERS: usize = 10;

/// Normalize (entity, lexical weight) votes into per-entity shares
/// summing to 1. Non-positive weights and empty entities are ignored;
/// no votes yields an empty map, prior zero everywhere.
pub fn entity_vote_shares(votes: &[(String, f64)]) -> HashMap<String, f64> {
    let mut totals: HashMap<String, f64> = HashMap::new();
    let mut sum = 0.0;
    for (entity, weight) in votes {
        if entity.is_empty() || *weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        *totals.entry(entity.clone()).or_insert(0.0) += weight;
        sum += weight;
    }
    if sum <= 0.0 {
        return HashMap::new();
    }
    totals.values_mut().for_each(|v| *v /= sum);
    totals
}

/// Session hint strength after decay: alpha halved per turn since
/// the entity was mentioned, floored at zero past 8 turns where the
/// carryover is stale enough to ignore.
pub fn session_hint_alpha(turns_ago: u32) -> f64 {
    if turns_ago > 8 {
        0.0
    } else {
        SESSION_ENTITY_PRIOR_ALPHA * 0.5_f64.powi(turns_ago as i32)
    }
}

/// The floor a query actually faces: the surface base, raised for
/// short queries. `content_tokens` is the non-stopword token count
/// (matcher::tokenize length).
pub fn effective_floor(base: f64, content_tokens: usize) -> f64 {
    if content_tokens < SHORT_QUERY_MIN_TOKENS {
        base.max(SHORT_QUERY_SEMANTIC_THRESHOLD)
    } else {
        base
    }
}

/// Whether the semantic leg may run for this query at all. Only the
/// local WordPiece embedder reports an UNK ratio; remote embedders
/// always pass.
pub fn semantic_query_ok<E: Embedder + ?Sized>(embedder: &E, query: &str) -> bool {
    embedder
        .wordpiece_unk_ratio(query)
        .map(|ratio| ratio <= UNK_RATIO_MAX)
        .unwrap_or(true)
}

/// Whether the UNK/script guards apply to this embedder (local fixed
/// vocab only; a multilingual remote model legitimately crosses
/// scripts).
pub fn semantic_guards_apply<E: Embedder + ?Sized>(embedder: &E) -> bool {
    embedder.semantic_guards_apply()
}

/// Whether one document may be scored semantically against a query
/// whose dominant script is `query_script`. `chunk_texts` are the
/// texts that produced the document's vectors; the leg scores the
/// best chunk, so one representable, script-matching chunk is enough
/// (a needle chunk in an otherwise foreign-script note still counts).
pub fn doc_semantic_ok<E: Embedder + ?Sized>(
    embedder: &E,
    query_script: Option<Script>,
    chunk_texts: &[&str],
) -> bool {
    if !semantic_guards_apply(embedder) {
        return true;
    }
    chunk_texts.iter().any(|text| {
        !script_mismatch(query_script, dominant_script(text))
            && embedder
                .wordpiece_unk_ratio(text)
                .map(|ratio| ratio <= UNK_RATIO_MAX)
                .unwrap_or(true)
    })
}

/// Relative drop-off for semantic-only admission.
pub fn within_dropoff(cosine: f64, top_cosine: f64) -> bool {
    cosine >= top_cosine - RELATIVE_DROPOFF
}

/// Small-tier semantic-only cap: `already_kept` semantic-only hits are
/// in the block; strong cosines are exempt and do not consume a slot
/// (the caller only counts non-exempt keeps).
pub fn semantic_only_cap_allows(already_kept: usize, cosine: f64) -> bool {
    cosine >= STRONG_COSINE || already_kept < SEMANTIC_ONLY_CAP_SMALL
}

// ── script detection ────────────────────────────────────────────────
// Dominant-script classification over alphabetic characters, coarse
// Unicode ranges. Enough to tell Latin from Cyrillic, Arabic, Han and
// friends; mixed or identifier-heavy text yields None and the guard
// stays out of the way.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Script {
    Latin,
    Cyrillic,
    Greek,
    Arabic,
    Hebrew,
    Armenian,
    Georgian,
    Devanagari,
    Bengali,
    Tamil,
    Telugu,
    Kannada,
    Malayalam,
    Thai,
    Lao,
    Ethiopic,
    Han,
    Hiragana,
    Katakana,
    Hangul,
    Other,
}

fn script_of(c: char) -> Option<Script> {
    if !c.is_alphabetic() {
        return None;
    }
    let cp = c as u32;
    Some(match cp {
        0x0041..=0x024F | 0x1E00..=0x1EFF | 0x2C60..=0x2C7F | 0xA720..=0xA7FF | 0xAB30..=0xAB6F => {
            Script::Latin
        }
        0x0400..=0x04FF | 0x0500..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Script::Cyrillic,
        0x0370..=0x03FF | 0x1F00..=0x1FFF => Script::Greek,
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => Script::Hebrew,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => {
            Script::Arabic
        }
        0x0530..=0x058F => Script::Armenian,
        0x10A0..=0x10FF | 0x2D00..=0x2D2F => Script::Georgian,
        0x0900..=0x097F | 0xA8E0..=0xA8FF => Script::Devanagari,
        0x0980..=0x09FF => Script::Bengali,
        0x0B80..=0x0BFF => Script::Tamil,
        0x0C00..=0x0C7F => Script::Telugu,
        0x0C80..=0x0CFF => Script::Kannada,
        0x0D00..=0x0D7F => Script::Malayalam,
        0x0E00..=0x0E7F => Script::Thai,
        0x0E80..=0x0EFF => Script::Lao,
        0x1200..=0x137F | 0x1380..=0x139F | 0x2D80..=0x2DDF => Script::Ethiopic,
        0x3040..=0x309F => Script::Hiragana,
        0x30A0..=0x30FF | 0x31F0..=0x31FF => Script::Katakana,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF => Script::Han,
        0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => Script::Hangul,
        _ => Script::Other,
    })
}

/// The script carrying at least 60% of the alphabetic characters (and
/// at least 3 of them), else None: mixed text has no dominant script
/// to mismatch against.
pub fn dominant_script(text: &str) -> Option<Script> {
    let mut counts: HashMap<Script, usize> = HashMap::new();
    let mut total = 0usize;
    for c in text.chars() {
        if let Some(script) = script_of(c) {
            *counts.entry(script).or_insert(0) += 1;
            total += 1;
        }
    }
    if total < 3 {
        return None;
    }
    let (script, count) = counts.into_iter().max_by_key(|(_, n)| *n)?;
    if count * 5 >= total * 3 {
        Some(script)
    } else {
        None
    }
}

/// True only when both sides have a dominant script and they differ.
/// Latin-extended text (Yoruba, Vietnamese, Polish, Turkish or Maori
/// diacritics, for example) is Latin here,
/// so it matches English docs; the UNK guard judges representability.
pub fn script_mismatch(a: Option<Script>, b: Option<Script>) -> bool {
    matches!((a, b), (Some(x), Some(y)) if x != y)
}

pub fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

/// Fuse a raw BM25 score (negative, lower is better, None when no
/// lexical hit) with a cosine. Both legs are normalized before the
/// blend, never raw: BM25 magnitude maps through a clamped ramp (a
/// rare exact term near -5 saturates at 1, one common word near -2.5
/// lands near 0.1), and cosine maps from the admission floor to 1.
/// Rank alone cannot tell those BM25 cases apart, which is why this
/// takes the score; the clamp keeps one exact term from drowning
/// meaning the way an unbounded linear blend would.
pub fn fuse(fts_bm25: Option<f64>, cosine: Option<f64>, floor: f64) -> f64 {
    let lexical = fts_bm25
        .map(|b| ((-b - 2.0) / 4.0).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let semantic = cosine
        .map(|c| ((c - floor) / (1.0 - floor)).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    0.35 * lexical + 0.65 * semantic
}

pub fn admitted(fts_bm25: Option<f64>, cosine: Option<f64>, floor: f64) -> bool {
    fts_bm25.is_some() || cosine.map(|c| c >= floor).unwrap_or(false)
}
/// Cosines for items against the query vector, streaming stored int8
/// vectors row by row. Only the id->cosine map is kept; vectors are
/// never all materialized (2000 fp32 vectors cost about 3 MB heap,
/// measured 2026-12-19). Missing vectors are backfilled once and
/// persisted, the migration path for pre-vector databases.
pub fn cosines(
    store: &Arc<dyn Store>,
    embedder: &Arc<dyn Embedder>,
    kind: &str,
    items: &[(&str, &str)],
    qvec: Option<&[f32]>,
) -> HashMap<String, f64> {
    let model = embedder.model_id();
    let wanted: HashSet<&str> = items.iter().map(|(id, _)| *id).collect();
    let q_quant = qvec.map(|q| quantize_i8(q));
    let mut out: HashMap<String, f64> = HashMap::new();
    let mut seen: HashSet<String> = HashSet::new();
    store.embeddings_scan(kind, &model, &mut |id, q, scale| {
        if !wanted.contains(id) {
            return;
        }
        seen.insert(id.to_string());
        if let Some((qq, qscale)) = &q_quant {
            if qq.len() == q.len() {
                let dot: i32 = qq.iter().zip(q.iter()).map(|(a, b)| *a as i32 * *b as i32).sum();
                out.insert(id.to_string(), dot as f64 * *qscale as f64 * scale as f64);
            }
        }
    });
    for (id, text) in items {
        if seen.contains(*id) {
            continue;
        }
        if let Ok(v) = embedder.embed(text) {
            let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            store.embedding_put(kind, id, &model, &v32);
            if let Some(q) = qvec {
                out.insert(id.to_string(), cosine_f32(q, &v32));
            }
        }
    }
    out
}

/// Embed one new row at write time so recall never pays backfill for it.
pub fn index_row(
    store: &Arc<dyn Store>,
    embedder: &Arc<dyn Embedder>,
    kind: &str,
    id: &str,
    text: &str,
) {
    if let Ok(v) = embedder.embed(text) {
        let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
        store.embedding_put(kind, id, &embedder.model_id(), &v32);
    }
}

/// Embed several atomic units as one mean-pooled vector (the store
/// keeps one vector per fact; the engine keeps one per chunk).
pub fn index_texts(
    store: &Arc<dyn Store>,
    embedder: &Arc<dyn Embedder>,
    kind: &str,
    id: &str,
    texts: &[String],
) {
    let mut acc: Vec<f64> = Vec::new();
    for text in texts {
        if let Ok(v) = embedder.embed(text) {
            if acc.is_empty() {
                acc = vec![0.0; v.len()];
            }
            if v.len() == acc.len() {
                for (a, x) in acc.iter_mut().zip(v.iter()) {
                    *a += *x;
                }
            }
        }
    }
    if acc.is_empty() {
        return;
    }
    let norm = acc.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm = if norm == 0.0 { 1.0 } else { norm };
    let v32: Vec<f32> = acc.iter().map(|v| (*v / norm) as f32).collect();
    store.embedding_put(kind, id, &embedder.model_id(), &v32);
}

pub fn query_vector(embedder: &Arc<dyn Embedder>, query: &str) -> Option<Vec<f32>> {
    embedder
        .embed(query)
        .ok()
        .map(|v| v.iter().map(|x| *x as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::TernlightEmbedder;

    #[test]
    fn floors_split_by_surface_and_query_length() {
        assert_eq!(effective_floor(SEMANTIC_THRESHOLD, 7), SEMANTIC_THRESHOLD);
        assert_eq!(effective_floor(MATCH_SEMANTIC_THRESHOLD, 4), MATCH_SEMANTIC_THRESHOLD);
        // Short queries face the raised floor on either surface; the
        // measured short positives (0.417, 0.463) still clear it.
        assert_eq!(effective_floor(SEMANTIC_THRESHOLD, 3), SHORT_QUERY_SEMANTIC_THRESHOLD);
        assert_eq!(effective_floor(MATCH_SEMANTIC_THRESHOLD, 2), SHORT_QUERY_SEMANTIC_THRESHOLD);
        assert!(SHORT_QUERY_SEMANTIC_THRESHOLD < 0.417);
        // Weakest paraphrase positive (0.153) clears recall, not match.
        assert!(admitted(None, Some(0.153), SEMANTIC_THRESHOLD));
        assert!(!admitted(None, Some(0.153), MATCH_SEMANTIC_THRESHOLD));
    }

    #[test]
    fn dropoff_and_cap_bounds() {
        assert!(within_dropoff(0.50, 0.585));
        assert!(!within_dropoff(0.40, 0.585));
        // A weak top hit admits its own cluster.
        assert!(within_dropoff(0.153, 0.153));
        assert!(semantic_only_cap_allows(0, 0.30));
        assert!(semantic_only_cap_allows(1, 0.30));
        assert!(!semantic_only_cap_allows(2, 0.30));
        // Strong cosines are exempt from the cap.
        assert!(semantic_only_cap_allows(2, STRONG_COSINE));
        assert!(semantic_only_cap_allows(9, 0.90));
    }

    #[test]
    fn fuse_normalizes_both_legs_before_blend() {
        // Raw BM25 is unbounded; the blend must saturate, not scale.
        let strong = fuse(Some(-50.0), None, SEMANTIC_THRESHOLD);
        let exact = fuse(Some(-6.0), None, SEMANTIC_THRESHOLD);
        assert_eq!(strong, exact);
        assert!(strong <= 0.35);
        // Cosine at the floor contributes nothing, at 1 the full leg.
        assert_eq!(fuse(None, Some(SEMANTIC_THRESHOLD), SEMANTIC_THRESHOLD), 0.0);
        assert!((fuse(None, Some(1.0), SEMANTIC_THRESHOLD) - 0.65).abs() < 1e-9);
        // A common-word BM25 hit does not outrank a strong paraphrase.
        assert!(
            fuse(None, Some(0.60), SEMANTIC_THRESHOLD)
                > fuse(Some(-2.5), Some(0.0), SEMANTIC_THRESHOLD)
        );
    }

    #[test]
    fn entity_prior_shares_and_hint_decay() {
        let votes = vec![
            ("ruth".to_string(), 3.0),
            ("ruth".to_string(), 1.0),
            ("mateo".to_string(), 4.0),
            ("".to_string(), 9.0),
            ("ghost".to_string(), 0.0),
        ];
        let shares = entity_vote_shares(&votes);
        assert!((shares["ruth"] - 0.5).abs() < 1e-9);
        assert!((shares["mateo"] - 0.5).abs() < 1e-9);
        assert!(!shares.contains_key("ghost"));
        assert!(entity_vote_shares(&[]).is_empty());
        // Prior magnitude stays inside the measured band.
        assert!(ENTITY_PRIOR_ALPHA >= 0.2 && ENTITY_PRIOR_ALPHA <= 0.3);
        assert!((session_hint_alpha(0) - 0.2).abs() < 1e-9);
        assert!((session_hint_alpha(1) - 0.1).abs() < 1e-9);
        assert!((session_hint_alpha(2) - 0.05).abs() < 1e-9);
        assert_eq!(session_hint_alpha(9), 0.0);
    }

    #[test]
    fn script_detection_and_mismatch() {
        assert_eq!(dominant_script("User prefers dark mode"), Some(Script::Latin));
        // Latin-extended diacritics are Latin, not a mismatch.
        assert_eq!(dominant_script("Mo fẹ́ràn ojú-ìwé dúdú"), Some(Script::Latin));
        assert_eq!(
            dominant_script("Пользователь предпочитает тёмную тему"),
            Some(Script::Cyrillic)
        );
        assert_eq!(dominant_script("用户偏好深色界面和蓝色强调色"), Some(Script::Han));
        assert_eq!(
            dominant_script("المستخدم يفضل الواجهة الداكنة"),
            Some(Script::Arabic)
        );
        // Identifiers and digits carry no script; short text neither.
        assert_eq!(dominant_script("og3.6 auxlo.xyz 42"), Some(Script::Latin));
        assert_eq!(dominant_script("42 !!!"), None);
        assert_eq!(dominant_script("ab"), None);
        assert!(script_mismatch(Some(Script::Arabic), Some(Script::Latin)));
        assert!(!script_mismatch(Some(Script::Latin), Some(Script::Latin)));
        assert!(!script_mismatch(None, Some(Script::Latin)));
        assert!(!script_mismatch(Some(Script::Latin), None));
    }

    #[test]
    fn unk_and_script_guards_with_local_embedder() {
        let embedder = TernlightEmbedder::new();
        assert!(semantic_guards_apply(&embedder));
        assert!(semantic_query_ok(&embedder, "he likes a dark theme with blue highlights"));
        // Chinese: UNK ratio 0.857 measured, semantic leg off.
        assert!(!semantic_query_ok(&embedder, "用户偏好深色界面和蓝色强调色"));
        // Arabic tokenizes cleanly but mismatches an English doc.
        let arabic = dominant_script("المستخدم يفضل الواجهة الداكنة مع اللون الأزرق");
        assert!(!doc_semantic_ok(
            &embedder,
            arabic,
            &["Refund policy: money returned within fourteen days"]
        ));
        // English query, Chinese doc: blocked doc-side.
        assert!(!doc_semantic_ok(
            &embedder,
            Some(Script::Latin),
            &["用户偏好深色界面和蓝色强调色"]
        ));
        // One representable chunk is enough for a chunked document.
        assert!(doc_semantic_ok(
            &embedder,
            Some(Script::Latin),
            &["用户偏好深色界面和蓝色强调色", "User prefers dark mode interface"]
        ));
    }
}
