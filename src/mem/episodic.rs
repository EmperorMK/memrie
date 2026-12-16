// Episodic memory: raw events with importance, sqlite-backed, auto-evict + compress

use std::sync::Arc;

use crate::store::{EpisodeRow, Store};
use crate::util::{fnv64, now_iso};

pub struct EpisodicMemory {
    store: Arc<dyn Store>,
    pub max_episodes: usize,
}

impl EpisodicMemory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        EpisodicMemory { store, max_episodes: 500 }
    }

    pub fn add(&self, raw: &str, summary: &str, importance: f64) -> String {
        let id = fnv64(&format!("{}{}", raw, now_millis()));
        self.store.episodic_insert(&id, &now_iso(), summary, raw, importance);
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
            combined
                .split(". ")
                .take(5)
                .collect::<Vec<_>>()
                .join(". ")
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

    pub fn search(&self, query: &str, limit: usize) -> Vec<EpisodeRow> {
        self.store.episodic_search(query, limit)
    }
}

// chrono-free millis for id salt
fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
