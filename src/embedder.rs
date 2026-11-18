// Provider-agnostic embedder: local hash fallback, Google, OpenAI

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f64>, String>;
    fn dims(&self) -> usize;
}

/// Simple local embedder for zero-infra use: hashed bag-of-words -> 384 dims.
/// Same algorithm as the TS version so cached embeddings stay comparable.
pub struct LocalEmbedder {
    d: usize,
}

impl LocalEmbedder {
    pub fn new() -> Self {
        LocalEmbedder { d: 384 }
    }
}

impl Default for LocalEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Embedder for LocalEmbedder {
    fn dims(&self) -> usize {
        self.d
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, String> {
        let mut vec = vec![0.0f64; self.d];
        let mut tok = String::new();
        let flush = |tok: &mut String, vec: &mut Vec<f64>| {
            if tok.is_empty() {
                return;
            }
            let mut h: u32 = 0;
            for ch in tok.chars() {
                h = h.wrapping_mul(31).wrapping_add(ch as u32);
            }
            let idx = (h as usize) % self.d;
            vec[idx] += 1.0;
            tok.clear();
        };
        for ch in text.to_lowercase().chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                tok.push(ch);
            } else {
                flush(&mut tok, &mut vec);
            }
        }
        flush(&mut tok, &mut vec);
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        let norm = if norm == 0.0 { 1.0 } else { norm };
        Ok(vec.iter().map(|v| v / norm).collect())
    }
}

/// Google (Gemini) embedding API
pub struct GoogleEmbedder {
    api_key: String,
    model: String,
    d: AtomicUsize,
}

impl GoogleEmbedder {
    pub fn new(api_key: String, model: Option<String>) -> Self {
        let mut model = model.unwrap_or_else(|| "gemini-embedding-001".to_string());
        // normalize aliases: gemini-embedding-1 -> 001
        if model == "gemini-embedding-1" {
            model = "gemini-embedding-001".to_string();
        }
        let d = if model.contains("gemini-embedding") { 3072 } else { 768 };
        GoogleEmbedder { api_key, model, d: AtomicUsize::new(d) }
    }
}

impl Embedder for GoogleEmbedder {
    fn dims(&self) -> usize {
        self.d.load(Ordering::Relaxed)
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, String> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:embedContent?key={}",
            self.model, self.api_key
        );
        let body = serde_json::json!({
            "model": format!("models/{}", self.model),
            "content": { "parts": [{ "text": text }] }
        });
        let resp = ureq::post(&url)
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| format!("Google embed: {}", e))?;
        let data: serde_json::Value = resp.into_json().map_err(|e| format!("Google embed parse: {}", e))?;
        let values = data
            .pointer("/embedding/values")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Google embed: no values".to_string())?;
        let vec: Vec<f64> = values
            .iter()
            .filter_map(|v| v.as_f64())
            .collect();
        if vec.is_empty() {
            return Err("Google embed: no values".to_string());
        }
        self.d.store(vec.len(), Ordering::Relaxed);
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        let norm = if norm == 0.0 { 1.0 } else { norm };
        Ok(vec.iter().map(|v| v / norm).collect())
    }
}

/// OpenAI-compatible embedding API (works with any base url)
pub struct OpenAIEmbedder {
    api_key: String,
    base_url: String,
    model: String,
    d: AtomicUsize,
}

impl OpenAIEmbedder {
    pub fn new(api_key: String, base_url: Option<String>, model: Option<String>) -> Self {
        OpenAIEmbedder {
            api_key,
            base_url: base_url.unwrap_or_else(|| "https://api.openai.com/v1".to_string()),
            model: model.unwrap_or_else(|| "text-embedding-3-small".to_string()),
            d: AtomicUsize::new(1536),
        }
    }
}

impl Embedder for OpenAIEmbedder {
    fn dims(&self) -> usize {
        self.d.load(Ordering::Relaxed)
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, String> {
        let url = format!("{}/embeddings", self.base_url.trim_end_matches('/'));
        let body = serde_json::json!({ "model": self.model, "input": text });
        let resp = ureq::post(&url)
            .set("Content-Type", "application/json")
            .set("Authorization", &format!("Bearer {}", self.api_key))
            .send_json(body)
            .map_err(|e| format!("OpenAI embed: {}", e))?;
        let data: serde_json::Value = resp.into_json().map_err(|e| format!("OpenAI embed parse: {}", e))?;
        let arr = data
            .pointer("/data/0/embedding")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "OpenAI embed: no embedding".to_string())?;
        let vec: Vec<f64> = arr.iter().filter_map(|v| v.as_f64()).collect();
        if vec.is_empty() {
            return Err("OpenAI embed: no embedding".to_string());
        }
        self.d.store(vec.len(), Ordering::Relaxed);
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        let norm = if norm == 0.0 { 1.0 } else { norm };
        Ok(vec.iter().map(|v| v / norm).collect())
    }
}

pub fn create_embedder() -> Arc<dyn Embedder> {
    let kind = std::env::var("MEMRIE_EMBEDDER").unwrap_or_else(|_| "local".to_string()).to_lowercase();
    match kind.as_str() {
        "google" => {
            if let Ok(key) = std::env::var("GOOGLE_API_KEY") {
                return Arc::new(GoogleEmbedder::new(key, std::env::var("GOOGLE_EMBED_MODEL").ok()));
            }
            Arc::new(LocalEmbedder::new())
        }
        "openai" => {
            if let Ok(key) = std::env::var("OPENAI_API_KEY") {
                return Arc::new(OpenAIEmbedder::new(
                    key,
                    std::env::var("OPENAI_BASE_URL").ok(),
                    std::env::var("OPENAI_MODEL_EMBED").ok(),
                ));
            }
            Arc::new(LocalEmbedder::new())
        }
        _ => Arc::new(LocalEmbedder::new()),
    }
}

/// Cosine on already-normalized vectors (dot product over the shorter length)
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    (0..n).map(|i| a[i] * b[i]).sum()
}
