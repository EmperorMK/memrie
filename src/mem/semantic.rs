// Semantic memory: distilled facts, deduped, hybrid recall, pinnable.
// Recall fuses FTS5 BM25 with semantic vectors (Ternlight locally), so a
// paraphrase sharing no words with the fact still finds it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::embedder::{Embedder, TernlightEmbedder};
use crate::mem::hybrid;
use crate::store::{FactRow, Store};
use crate::util::{fnv64, now_iso};

/// Vector scan bound. Brute-force cosine over 384 dims is trivial at this
/// size, and pinned or frequently recalled facts sort first into the scan.
const SCAN_LIMIT: usize = 10_000;

pub struct SemanticMemory {
    store: Arc<dyn Store>,
    embedder: Arc<dyn Embedder>,
}

impl SemanticMemory {
    pub fn new(store: Arc<dyn Store>, embedder: Arc<dyn Embedder>) -> Self {
        SemanticMemory { store, embedder }
    }

    pub fn with_local(store: Arc<dyn Store>) -> Self {
        Self::new(store, Arc::new(TernlightEmbedder::new()))
    }

    pub fn add(&self, text: &str, source: &str) -> String {
        let norm = text.trim().to_lowercase();
        if let Some(existing) = self.store.semantic_find_normalized(&norm) {
            self.store.semantic_bump_recall(&existing);
            return existing;
        }
        let id = fnv64(text);
        self.store.semantic_insert(&id, text, source, &now_iso());
        hybrid::index_row(&self.store, &self.embedder, "fact", &id, text);
        id
    }

    pub fn recall(&self, query: &str, limit: usize) -> Vec<FactRow> {
        if limit == 0 {
            return Vec::new();
        }
        let rows = self.store.semantic_rows(SCAN_LIMIT);
        let fts = self
            .store
            .semantic_fts(query, limit.saturating_mul(4).max(limit));
        let fts_score: HashMap<String, f64> =
            fts.into_iter().map(|(row, bm25)| (row.id, bm25)).collect();

        let items: Vec<(String, String)> = rows
            .iter()
            .map(|r| (r.id.clone(), r.text.clone()))
            .collect();
        let vectors = hybrid::ensure_vectors(&self.store, &self.embedder, "fact", &items);
        let qvec = hybrid::query_vector(&self.embedder, query);

        let mut scored: Vec<(f64, FactRow)> = Vec::new();
        for row in rows {
            let rank = fts_score.get(&row.id).copied();
            let cosine = match (&qvec, vectors.get(&row.id)) {
                (Some(q), Some(v)) => Some(hybrid::cosine_f32(q, v)),
                _ => None,
            };
            if !hybrid::admitted(rank, cosine) {
                continue;
            }
            // Pin and recall history are tie-break boosts only.
            let boost = row.pinned as f64 * 0.08 + (row.recall_count.min(10) as f64) * 0.002;
            scored.push((hybrid::fuse(rank, cosine) + boost, row));
        }

        if scored.is_empty() {
            // Empty, symbol-only, or no-signal query: substring fallback,
            // pinned and recalled first, matching the old LIKE behaviour.
            let needle = query.trim().to_lowercase();
            if needle.is_empty() {
                return Vec::new();
            }
            scored = self
                .store
                .semantic_rows(SCAN_LIMIT)
                .into_iter()
                .filter(|r| r.text.to_lowercase().contains(&needle))
                .map(|r| (0.0, r))
                .collect();
        }

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        let ids: Vec<String> = scored.iter().map(|(_, r)| r.id.clone()).collect();
        self.store.semantic_bump_recalls(&ids);
        scored
            .into_iter()
            .map(|(_, mut row)| {
                row.recall_count += 1;
                row
            })
            .collect()
    }

    pub fn all(&self, limit: usize) -> Vec<FactRow> {
        self.store.semantic_all(limit)
    }

    pub fn pin(&self, id: &str, pinned: i64) {
        self.store.semantic_pin(id, pinned);
    }

    // Eviction: LRU by recall count, never evicts pinned
    pub fn evict(&self, keep: usize) {
        self.store.semantic_evict(keep as i64);
    }
}
