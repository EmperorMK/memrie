// Semantic memory: distilled facts, deduped, hybrid recall, pinnable.
// Recall fuses FTS5 BM25 with semantic vectors (Ternlight locally), so a
// paraphrase sharing no words with the fact still finds it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::embedder::{Embedder, TernlightEmbedder};
use crate::matcher;
use crate::memory_format;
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
        // Raw text is stored for display and FTS; the embedding
        // input is structured atomic format for the local model
        // (its training shape). Remote embedders keep raw input.
        if hybrid::semantic_guards_apply(&*self.embedder) {
            let units = memory_format::fact_embedding_texts(text);
            hybrid::index_texts(&self.store, &self.embedder, "fact", &id, &units);
        } else {
            hybrid::index_row(&self.store, &self.embedder, "fact", &id, text);
        }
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

        // Backfill embeds the same structured input the write path
        // uses, so lazy re-embed after a stamp change matches.
        let embed_texts: Vec<String> = rows
            .iter()
            .map(|r| {
                if hybrid::semantic_guards_apply(&*self.embedder) {
                    memory_format::fact_embedding_texts(&r.text).join("\n")
                } else {
                    r.text.clone()
                }
            })
            .collect();
        let items: Vec<(&str, &str)> = rows
            .iter()
            .zip(embed_texts.iter())
            .map(|(r, t)| (r.id.as_str(), t.as_str()))
            .collect();
        // Cosine guards (see mem::hybrid): short-query floor, query and
        // per-doc UNK/script checks, then relative drop-off and the
        // small-block semantic-only cap below.
        let floor = hybrid::effective_floor(
            hybrid::SEMANTIC_THRESHOLD,
            matcher::tokenize(query).len(),
        );
        let query_script = hybrid::dominant_script(query);
        let qvec = if hybrid::semantic_query_ok(&*self.embedder, query) {
            hybrid::query_vector(&self.embedder, query)
        } else {
            None
        };
        let cosines = hybrid::cosines(&self.store, &self.embedder, "fact", &items, qvec.as_deref());

        // Guard-passing cosines only: a doc the vocab cannot represent,
        // or in a different script than the query, gets no semantic
        // admission or bonus (its FTS hit still counts).
        let mut pending: Vec<(Option<f64>, Option<f64>, FactRow)> = Vec::new();
        let mut top_cosine = f64::MIN;
        for row in rows {
            let rank = fts_score.get(&row.id).copied();
            // Guard only where it can matter (at or above the floor);
            // below it the cosine contributes no admission or bonus,
            // and tokenizing every scanned row would tax recall.
            let cosine = cosines.get(&row.id).copied().filter(|c| {
                *c < floor
                    || hybrid::doc_semantic_ok(&*self.embedder, query_script, &[row.text.as_str()])
            });
            if let Some(c) = cosine {
                if c >= floor && c > top_cosine {
                    top_cosine = c;
                }
            }
            pending.push((rank, cosine, row));
        }

        let mut scored: Vec<(f64, bool, Option<f64>, FactRow)> = Vec::new();
        for (rank, cosine, row) in pending {
            if !hybrid::admitted(rank, cosine, floor) {
                continue;
            }
            // Small blocks: semantic-only hits must sit within the
            // drop-off of the best cosine; lexical hits are admitted
            // on their own evidence regardless, and larger explicit
            // recalls keep the tail.
            let semantic_only = rank.is_none();
            if semantic_only
                && limit <= 5
                && !cosine
                    .map(|c| hybrid::within_dropoff(c, top_cosine))
                    .unwrap_or(false)
            {
                continue;
            }
            // Pin and recall history are tie-break boosts only.
            let boost = row.pinned as f64 * 0.08 + (row.recall_count.min(10) as f64) * 0.002;
            scored.push((hybrid::fuse(rank, cosine, floor) + boost, semantic_only, cosine, row));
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
                .map(|r| (0.0, false, None, r))
                .collect();
        }

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        // Small-block cap (the build_context injection size): at most
        // SEMANTIC_ONLY_CAP_SMALL semantic-only facts unless strong,
        // applied before truncation so lexical hits refill the slots.
        if limit <= 5 {
            let mut kept_semantic_only = 0usize;
            scored.retain(|(_, semantic_only, cosine, _)| {
                if !semantic_only {
                    return true;
                }
                let cosine = cosine.unwrap_or(0.0);
                if hybrid::semantic_only_cap_allows(kept_semantic_only, cosine) {
                    if cosine < hybrid::STRONG_COSINE {
                        kept_semantic_only += 1;
                    }
                    true
                } else {
                    false
                }
            });
        }
        scored.truncate(limit);
        let ids: Vec<String> = scored.iter().map(|(_, _, _, r)| r.id.clone()).collect();
        self.store.semantic_bump_recalls(&ids);
        scored
            .into_iter()
            .map(|(_, _, _, mut row)| {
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
