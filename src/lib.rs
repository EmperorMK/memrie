pub mod cache;
pub mod cli;
pub mod context;
pub mod embedder;
pub mod engine;
pub mod protocol;
pub mod extract;
pub mod keyed;
pub mod mcp;
pub mod matcher;
pub mod memory_format;
pub mod mem;
pub mod serve;
pub mod store;
pub mod tokens;
pub mod util;

use std::sync::{Arc, Mutex};

use cache::{CacheEntry, EmbeddingCache, LookupResult};
use context::{build_context, BuildInput, ContextPacket};
use embedder::Embedder;
use keyed::KeyedMemory;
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
    pub keyed: KeyedMemory,
    pub cache: EmbeddingCache,
    /// Memory engine core (claims/bond/scopes). Present when opened
    /// from a database path; None for in-memory test construction.
    pub engine: Option<Arc<engine::Engine>>,
}

impl Memrie {
    pub fn new(store: Arc<dyn Store>, embedder: Arc<dyn Embedder>) -> Self {
        Memrie {
            working: Mutex::new(WorkingMemory::new(6000)),
            episodic: EpisodicMemory::new(store.clone(), embedder.clone()),
            semantic: SemanticMemory::new(store.clone(), embedder.clone()),
            keyed: KeyedMemory::new(store.clone()),
            cache: EmbeddingCache::new(store, embedder),
            engine: None,
        }
    }

    pub fn from_db(db_path: &str) -> Self {
        let store: Arc<dyn Store> = Arc::new(store::SqliteStore::new(db_path));
        let mut memrie = Memrie::new(store, embedder::create_embedder());
        memrie.engine = engine::Engine::open(db_path).ok().map(Arc::new);
        memrie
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
        // Certain answers over keyed facts. Determined values enter as
        // facts. Undetermined keys are marked undetermined with their
        // conflicting values, never presented as a settled fact.
        let answers = self.keyed.all_answers(50);
        if !answers.is_empty() {
            let mut lines: Vec<String> = Vec::new();
            for a in &answers {
                let label = if a.scope.is_empty() {
                    a.key.clone()
                } else {
                    format!("[{}] {}", a.scope, a.key)
                };
                match a.status.as_str() {
                    "determined" => lines.push(format!(
                        "- {} = {}",
                        label,
                        a.value.clone().unwrap_or_default()
                    )),
                    "undetermined" => {
                        let conflicts: Vec<String> = a
                            .evidence
                            .iter()
                            .map(|v| {
                                if v.tombstone {
                                    "(deleted)".to_string()
                                } else {
                                    v.value.clone().unwrap_or_default()
                                }
                            })
                            .collect();
                        lines.push(format!(
                            "- {}: undetermined, conflicting stored values: {}. Do not assume one.",
                            label,
                            conflicts.join(", ")
                        ));
                    }
                    _ => {} // not_stored keys stay out of the packet
                }
            }
            if !lines.is_empty() {
                memory_parts.push(format!(
                    "## Keyed facts (certain answers)\n{}",
                    lines.join("\n")
                ));
            }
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
