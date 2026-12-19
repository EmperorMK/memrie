// Episodic memory: raw events with importance, sqlite-backed, auto-evict + compress

use std::sync::Arc;

use std::collections::HashMap;

use crate::embedder::{Embedder, TernlightEmbedder};
use crate::mem::hybrid;
use crate::store::{EpisodeRow, Store};
use crate::util::{fnv64, now_iso};

pub struct EpisodicMemory {
    store: Arc<dyn Store>,
    embedder: Arc<dyn Embedder>,
    pub max_episodes: usize,
}

impl EpisodicMemory {
    pub fn new(store: Arc<dyn Store>, embedder: Arc<dyn Embedder>) -> Self {
        EpisodicMemory {
            store,
            embedder,
            max_episodes: 500,
        }
    }

    pub fn with_local(store: Arc<dyn Store>) -> Self {
        Self::new(store, Arc::new(TernlightEmbedder::new()))
    }

    pub fn add(&self, raw: &str, summary: &str, importance: f64) -> String {
        let id = fnv64(&format!("{}{}", raw, now_millis()));
        self.store
            .episodic_insert(&id, &now_iso(), summary, raw, importance);
        hybrid::index_row(
            &self.store,
            &self.embedder,
            "episode",
            &id,
            &format!("{} {}", summary, raw),
        );
        // Over capacity: compress the oldest episodes into one summary
        // episode first, then evict by importance if still over.
        if self.store.episodic_count() > self.max_episodes as i64 {
            self.compress(self.max_episodes);
        }
        self.evict_if_needed();
        id
    }

    fn evict_if_needed(&self) {
        let count = self.store.episodic_count();
        if count <= self.max_episodes as i64 {
            return;
        }
        self.store.episodic_evict(self.max_episodes as i64);
    }

    // Compression: every N episodes, summarize oldest 10 into one
    pub fn compress(&self, threshold: usize) {
        let count = self.store.episodic_count();
        if count < threshold as i64 {
            return;
        }
        let oldest = self.store.episodic_oldest(10);
        let combined = oldest
            .iter()
            .map(|e| e.summary.clone())
            .collect::<Vec<_>>()
            .join(" | ");
        // simple compression: keep first sentence of each (first 5 ". "-separated parts)
        let compressed = format!(
            "{}.",
            combined.split(". ").take(5).collect::<Vec<_>>().join(". ")
        );
        let ids: Vec<String> = oldest.iter().map(|e| e.id.clone()).collect();
        self.store.episodic_delete(&ids);
        self.add(
            &compressed,
            &format!("Compressed {} episodes: {}", oldest.len(), compressed),
            0.3,
        );
    }

    pub fn recent(&self, limit: usize) -> Vec<EpisodeRow> {
        self.store.episodic_recent(limit)
    }

    /// Hybrid search: FTS5 BM25 fused with semantic vectors, importance
    /// as a small boost. Zero-overlap paraphrase surfaces through the
    /// vector leg, exact terms through FTS.
    pub fn search(&self, query: &str, limit: usize) -> Vec<EpisodeRow> {
        if limit == 0 {
            return Vec::new();
        }
        let rows = self.store.episodic_rows(5_000);
        let fts = self
            .store
            .episodic_fts(query, limit.saturating_mul(4).max(limit));
        let fts_score: HashMap<String, f64> =
            fts.into_iter().map(|(row, bm25)| (row.id, bm25)).collect();
        let texts: Vec<String> = rows
            .iter()
            .map(|r| format!("{} {}", r.summary, r.raw))
            .collect();
        let items: Vec<(&str, &str)> = rows
            .iter()
            .zip(texts.iter())
            .map(|(r, t)| (r.id.as_str(), t.as_str()))
            .collect();
        let qvec = hybrid::query_vector(&self.embedder, query);
        let cosines = hybrid::cosines(&self.store, &self.embedder, "episode", &items, qvec.as_deref());

        let mut scored: Vec<(f64, EpisodeRow)> = Vec::new();
        for row in rows {
            let rank = fts_score.get(&row.id).copied();
            let cosine = cosines.get(&row.id).copied();
            if !hybrid::admitted(rank, cosine) {
                continue;
            }
            let boost = row.importance * 0.03;
            scored.push((hybrid::fuse(rank, cosine) + boost, row));
        }
        if scored.is_empty() {
            let needle = query.trim().to_lowercase();
            if needle.is_empty() {
                return Vec::new();
            }
            scored = self
                .store
                .episodic_rows(5_000)
                .into_iter()
                .filter(|r| {
                    r.summary.to_lowercase().contains(&needle)
                        || r.raw.to_lowercase().contains(&needle)
                })
                .map(|r| (0.0, r))
                .collect();
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        scored.into_iter().map(|(_, row)| row).collect()
    }
}

// chrono-free millis for id salt
fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
