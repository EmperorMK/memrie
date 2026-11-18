pub mod cache;
pub mod cli;
pub mod context;
pub mod embedder;
pub mod extract;
pub mod mcp;
pub mod mem;
pub mod serve;
pub mod store;
pub mod tokens;
pub mod util;

use std::sync::{Arc, Mutex};

use cache::{CacheEntry, EmbeddingCache, LookupResult};
use context::{build_context, BuildInput, ContextPacket};
use embedder::Embedder;
use mem::episodic::EpisodicMemory;
use mem::semantic::SemanticMemory;
use mem::working::WorkingMemory;
use serde_json::json;
use store::Store;

/// Unified Memrie product for any harness
pub struct Memrie {
    pub working: Mutex<WorkingMemory>,
    pub episodic: EpisodicMemory,
    pub semantic: SemanticMemory,
    pub cache: EmbeddingCache,
}

impl Memrie {
    pub fn new(store: Arc<dyn Store>, embedder: Arc<dyn Embedder>) -> Self {
        Memrie {
            working: Mutex::new(WorkingMemory::new(6000)),
            episodic: EpisodicMemory::new(store.clone()),
            semantic: SemanticMemory::new(store.clone()),
            cache: EmbeddingCache::new(store, embedder),
        }
    }

    pub fn from_db(db_path: &str) -> Self {
        let store: Arc<dyn Store> = Arc::new(store::SqliteStore::new(db_path));
        Memrie::new(store, embedder::create_embedder())
    }

    pub fn build_context(&self, input: &BuildInput) -> ContextPacket {
        // auto-inject semantic recall based on query
        let facts = self.semantic.recall(&input.query, 5);
        let fact_block = facts
            .iter()
            .map(|f| format!("- {}", f.text))
            .collect::<Vec<_>>()
            .join("\n");
        let mut memory_parts: Vec<String> = vec![input.memory.clone().unwrap_or_default()];
        if !fact_block.is_empty() {
            memory_parts.push(format!("## Recalled facts\n{}", fact_block));
        }
        let memory = memory_parts
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut inp = input.clone();
        inp.memory = Some(memory);
        build_context(&inp)
    }

    pub fn cached_query(&self, query: &str) -> LookupResult {
        self.cache.lookup(query, None)
    }

    pub fn cache_answer(&self, query: &str, answer: &str) -> Result<CacheEntry, String> {
        self.cache.store(query, answer)
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "cache": self.cache.stats(),
            "episodic": self.episodic.recent(5),
            "semantic": self.semantic.all(5),
        })
    }
}
