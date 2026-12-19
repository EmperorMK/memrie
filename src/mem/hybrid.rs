// Hybrid retrieval: FTS5 BM25 candidates fused with semantic vector
// candidates. Lexical keeps exact names and identifiers precise, vectors
// rescue zero-overlap paraphrase that BM25 scores exactly zero. A row is
// admitted by an FTS hit or by cosine at or above the semantic threshold,
// then both signals rank it. Embedder failure degrades to FTS only.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::embedder::Embedder;
use crate::store::{quantize_i8, Store};

/// Cosine floor for semantic admission. Below this a vector neighbour is
/// topical noise, not a memory of the thing asked about.
/// Calibrated on the paraphrase bench in examples/embed_bench.rs:
/// correct-doc cosines ran 0.13 to 0.67, so the floor sits just under
/// the weakest true paraphrase instead of at a round 0.25 that cut it.
pub const SEMANTIC_THRESHOLD: f64 = 0.12;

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
/// lexical hit) with a cosine. BM25 magnitude carries the evidence
/// strength: a rare exact term scores near -5, one common word near
/// -2.5, and only the former should outweigh meaning. Rank alone
/// cannot tell those apart, which is why this takes the score.
pub fn fuse(fts_bm25: Option<f64>, cosine: Option<f64>) -> f64 {
    let lexical = fts_bm25
        .map(|b| ((-b - 2.0) / 4.0).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let semantic = cosine
        .map(|c| ((c - SEMANTIC_THRESHOLD) / (1.0 - SEMANTIC_THRESHOLD)).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    0.35 * lexical + 0.65 * semantic
}

pub fn admitted(fts_bm25: Option<f64>, cosine: Option<f64>) -> bool {
    fts_bm25.is_some() || cosine.map(|c| c >= SEMANTIC_THRESHOLD).unwrap_or(false)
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

pub fn query_vector(embedder: &Arc<dyn Embedder>, query: &str) -> Option<Vec<f32>> {
    embedder
        .embed(query)
        .ok()
        .map(|v| v.iter().map(|x| *x as f32).collect())
}
