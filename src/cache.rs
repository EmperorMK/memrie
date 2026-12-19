// Embedding cache: query -> answer, similarity-gated, sqlite-backed

use serde::Serialize;
use serde_json::json;
use std::sync::Arc;

use crate::embedder::{cosine, Embedder};
use crate::store::{quantize_i8, CacheRow, StatsDay, Store};
use crate::util::{fnv64, iso_days_ago, now_iso, today};

/// Semantic queries paraphrase each other well below identity, so the
/// gate sits under the old hashed-vector 0.92: near-duplicate meaning
/// hits, merely topical queries miss.
pub const SIMILARITY_THRESHOLD: f64 = 0.85;
pub const DEFAULT_TTL_DAYS: f64 = 7.0;

#[derive(Debug, Clone, Serialize)]
pub struct CacheEntry {
    pub id: String,
    pub query: String,
    pub answer: String,
    pub embedding: Vec<f64>,
    pub hits: i64,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "lastHit")]
    pub last_hit: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LookupResult {
    pub hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry: Option<CacheEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// Stored cache vector: int8-quantized JSON {"s":scale,"q":[...]}.
/// Legacy rows hold a plain f64 array; both decode here.
fn encode_embedding(emb: &[f64]) -> String {
    let f32s: Vec<f32> = emb.iter().map(|v| *v as f32).collect();
    let (q, scale) = quantize_i8(&f32s);
    json!({ "s": scale, "q": q }).to_string()
}

fn decode_embedding(text: &str) -> Option<Vec<f64>> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    if let Some(arr) = value.as_array() {
        return Some(arr.iter().filter_map(|v| v.as_f64()).collect());
    }
    let scale = value.get("s")?.as_f64()?;
    let q = value.get("q")?.as_array()?;
    Some(q.iter().filter_map(|v| v.as_i64()).map(|v| v as f64 * scale).collect())
}

pub struct EmbeddingCache {
    store: Arc<dyn Store>,
    embedder: Arc<dyn Embedder>,
}

impl EmbeddingCache {
    pub fn new(store: Arc<dyn Store>, embedder: Arc<dyn Embedder>) -> Self {
        EmbeddingCache { store, embedder }
    }

    pub fn lookup(&self, query: &str, threshold: Option<f64>) -> LookupResult {
        // 7-day TTL: expired entries are evicted before they can hit.
        self.evict_expired(None);
        let threshold = threshold.unwrap_or(SIMILARITY_THRESHOLD);
        let q_emb = match self.embedder.embed(query) {
            Ok(v) => v,
            Err(e) => {
                return LookupResult {
                    hit: false,
                    entry: None,
                    score: Some(-1.0),
                }
                .with_err(e)
            }
        };
        let rows = self.store.cache_all();
        let mut best: Option<&CacheRow> = None;
        let mut best_score = -1.0f64;
        for r in &rows {
            // Vectors from another embedding space (including legacy
            // hashed rows) are never compared against this query.
            if r.model != self.embedder.model_id() {
                continue;
            }
            let emb: Vec<f64> = match decode_embedding(&r.embedding) {
                Some(v) => v,
                None => continue,
            };
            // handle dim mismatch (Google 3072 vs local 384) -> skip
            if emb.len() != q_emb.len() {
                continue;
            }
            let score = cosine(&q_emb, &emb);
            if score > best_score {
                best_score = score;
                best = Some(r);
            }
        }
        let day = today();
        if let Some(b) = best {
            if best_score >= threshold {
                self.store.cache_update_hit(&b.id, &now_iso());
                self.store.cache_stats_bump(&day, true);
                let emb: Vec<f64> = decode_embedding(&b.embedding).unwrap_or_default();
                return LookupResult {
                    hit: true,
                    entry: Some(CacheEntry {
                        id: b.id.clone(),
                        query: b.query.clone(),
                        answer: b.answer.clone(),
                        embedding: emb,
                        hits: b.hits + 1,
                        created_at: b.created_at.clone(),
                        last_hit: now_iso(),
                    }),
                    score: Some(best_score),
                };
            }
        }
        self.store.cache_stats_bump(&day, false);
        LookupResult {
            hit: false,
            entry: None,
            score: Some(best_score),
        }
    }

    pub fn store(&self, query: &str, answer: &str) -> Result<CacheEntry, String> {
        self.evict_expired(None);
        let emb = self.embedder.embed(query)?;
        let id = fnv64(&format!("{}{}", query, answer));
        let now = now_iso();
        let emb_json = encode_embedding(&emb);
        self.store.cache_insert(
            &id,
            query,
            answer,
            &emb_json,
            &self.embedder.model_id(),
            &now,
        );
        Ok(CacheEntry {
            id,
            query: query.to_string(),
            answer: answer.to_string(),
            embedding: emb,
            hits: 0,
            created_at: now.clone(),
            last_hit: now,
        })
    }

    pub fn stats(&self) -> serde_json::Value {
        let rows: Vec<StatsDay> = self.store.cache_stats_days(30);
        let (total_entries, total_hits) = self.store.cache_totals();
        let hit_sum: i64 = rows.iter().map(|r| r.hits).sum();
        let total: i64 = rows.iter().map(|r| r.hits + r.misses).sum();
        let hit_rate = if !rows.is_empty() {
            hit_sum as f64 / total.max(1) as f64
        } else {
            0.0
        };
        json!({
            "totalEntries": total_entries,
            "totalHits": total_hits,
            "byDay": rows,
            "hitRate": hit_rate,
        })
    }

    pub fn evict_expired(&self, ttl_days: Option<f64>) {
        let ttl = ttl_days.unwrap_or(DEFAULT_TTL_DAYS);
        self.store.cache_evict_expired(&iso_days_ago(ttl));
    }
}

impl LookupResult {
    fn with_err(self, _e: String) -> LookupResult {
        self
    }

    pub fn into_json(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|e| e.to_string())
    }
}
