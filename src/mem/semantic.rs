// Semantic memory: distilled facts, deduped, recall-ranked, pinnable

use std::sync::Arc;

use crate::store::{FactRow, Store};
use crate::util::{fnv64, now_iso};

pub struct SemanticMemory {
    store: Arc<dyn Store>,
}

impl SemanticMemory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        SemanticMemory { store }
    }

    pub fn add(&self, text: &str, source: &str) -> String {
        let norm = text.trim().to_lowercase();
        if let Some(existing) = self.store.semantic_find_normalized(&norm) {
            self.store.semantic_bump_recall(&existing);
            return existing;
        }
        let id = fnv64(text);
        self.store.semantic_insert(&id, text, source, &now_iso());
        id
    }

    pub fn recall(&self, query: &str, limit: usize) -> Vec<FactRow> {
        self.store.semantic_recall(query, limit)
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
