// Provider-agnostic embedder: local Ternlight mini, Google, OpenAI

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f64>, String>;
    fn dims(&self) -> usize;
    /// Stable identity of the embedding space. Stored vectors are stamped
    /// with it and never compared across different ids, so swapping models
    /// rebuilds the index instead of silently mixing spaces.
    fn model_id(&self) -> String {
        "unknown".to_string()
    }
    /// Share of WordPiece tokens that fell back to [UNK], when the
    /// embedder tokenizes locally with a fixed vocab. None for remote
    /// embedders: their tokenization is theirs, and multilingual
    /// models must not inherit the local English vocab's guards
    /// (UNK ratio, script mismatch) in mem::hybrid.
    fn wordpiece_unk_ratio(&self, _text: &str) -> Option<f64> {
        None
    }
    /// Whether the local-vocab semantic guards (UNK ratio, script
    /// mismatch) apply to this embedder's cosines.
    fn semantic_guards_apply(&self) -> bool {
        false
    }
}

/// Local semantic embedder: Ternlight mini, vendored in vendor/ternlight.
/// 384 dims, offline, no API key, English-focused, 128-token input.
/// Longer text is chunked and mean-pooled so episodes and notes are not
/// silently truncated to their first 128 tokens.
pub struct TernlightEmbedder;

impl TernlightEmbedder {
    pub fn new() -> Self {
        TernlightEmbedder
    }
}

impl Default for TernlightEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

/// Overlapping word windows that fit the 128-token input, as byte
/// slices of the original text (no joined-string allocations).
/// BERT wordpieces run longer than words, so 80 words stays inside.
fn chunks(text: &str) -> Vec<&str> {
    text_chunks(text, 16)
}

/// Overlapping word windows that fit the 128-token input, capped at
/// `max_chunks`. The engine stores one vector per chunk for long notes
/// and episodes so a needle deep in the text is not mean-pooled away;
/// the embedder itself mean-pools these windows for a single vector.
pub fn text_chunks(text: &str, max_chunks: usize) -> Vec<&str> {
    const WORDS: usize = 80;
    const STEP: usize = 64;
    let mut starts: Vec<usize> = Vec::new();
    let mut in_word = false;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() {
            in_word = false;
        } else if !in_word {
            starts.push(i);
            in_word = true;
        }
    }
    if starts.len() <= WORDS {
        return vec![text];
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < starts.len() && out.len() < max_chunks {
        let end_word = (start + WORDS).min(starts.len());
        let end = if end_word == starts.len() {
            text.len()
        } else {
            starts[end_word]
        };
        out.push(text[starts[start]..end].trim_end());
        if end_word == starts.len() {
            break;
        }
        start += STEP;
    }
    out
}

impl Embedder for TernlightEmbedder {
    fn dims(&self) -> usize {
        384
    }

    fn model_id(&self) -> String {
        // Starscribe-mini all-domains temporal-fix ep4 2L
        // (domain-adapted ternlight/mini fork, grown 46,364-token
        // vocabulary), swapped in 2026-12-22 over vocabgrow;
        // claims and facts embed in structured atomic
        // format (memory_format), the shape the model was trained
        // on. The stamp change is the migration: stored vectors
        // under older ids are never scanned under this id, so rows
        // re-embed lazily on first recall instead of mixing
        // embedding spaces or formats.
        "starscribe-mini-int4-v4-alldomains-temporal-structured".to_string()
    }

    fn wordpiece_unk_ratio(&self, text: &str) -> Option<f64> {
        // Same chunking the embedding path uses, so the ratio describes
        // the tokens that actually produced the vector (each chunk is
        // truncated at 128 wordpieces by the tokenizer, as in embed).
        let mut unk = 0usize;
        let mut body = 0usize;
        for part in chunks(text) {
            for id in tern_engine::tokenize(part) {
                match id {
                    // [PAD], [CLS], [SEP], [MASK]: structure, not content.
                    0 | 101 | 102 | 103 => {}
                    100 => {
                        unk += 1;
                        body += 1;
                    }
                    _ => body += 1,
                }
            }
        }
        if body == 0 {
            // Nothing the vocab can represent: semantic leg has no signal.
            return Some(1.0);
        }
        Some(unk as f64 / body as f64)
    }

    fn semantic_guards_apply(&self) -> bool {
        true
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, String> {
        let parts = chunks(text);
        let mut acc = [0.0f32; 384];
        for part in &parts {
            let v = tern_engine::embed(part);
            if v.len() != 384 {
                return Err(format!("ternlight: expected 384 dims, got {}", v.len()));
            }
            for (a, x) in acc.iter_mut().zip(v.iter()) {
                *a += *x;
            }
        }
        let norm = acc.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm = if norm == 0.0 { 1.0 } else { norm };
        Ok(acc.iter().map(|v| (*v / norm) as f64).collect())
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
        let d = if model.contains("gemini-embedding") {
            3072
        } else {
            768
        };
        GoogleEmbedder {
            api_key,
            model,
            d: AtomicUsize::new(d),
        }
    }
}

impl Embedder for GoogleEmbedder {
    fn model_id(&self) -> String {
        format!("google:{}", self.model)
    }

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
        let data: serde_json::Value = resp
            .into_json()
            .map_err(|e| format!("Google embed parse: {}", e))?;
        let values = data
            .pointer("/embedding/values")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Google embed: no values".to_string())?;
        let vec: Vec<f64> = values.iter().filter_map(|v| v.as_f64()).collect();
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
    fn model_id(&self) -> String {
        format!("openai:{}:{}", self.base_url, self.model)
    }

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
        let data: serde_json::Value = resp
            .into_json()
            .map_err(|e| format!("OpenAI embed parse: {}", e))?;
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
    let kind = std::env::var("MEMRIE_EMBEDDER")
        .unwrap_or_else(|_| "local".to_string())
        .to_lowercase();
    match kind.as_str() {
        "google" => {
            if let Ok(key) = std::env::var("GOOGLE_API_KEY") {
                return Arc::new(GoogleEmbedder::new(
                    key,
                    std::env::var("GOOGLE_EMBED_MODEL").ok(),
                ));
            }
            Arc::new(TernlightEmbedder::new())
        }
        "openai" => {
            if let Ok(key) = std::env::var("OPENAI_API_KEY") {
                return Arc::new(OpenAIEmbedder::new(
                    key,
                    std::env::var("OPENAI_BASE_URL").ok(),
                    std::env::var("OPENAI_MODEL_EMBED").ok(),
                ));
            }
            Arc::new(TernlightEmbedder::new())
        }
        _ => Arc::new(TernlightEmbedder::new()),
    }
}

/// Cosine on already-normalized vectors (dot product over the shorter length)
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    (0..n).map(|i| a[i] * b[i]).sum()
}
