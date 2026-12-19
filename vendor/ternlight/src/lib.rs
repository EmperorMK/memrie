//! tern-engine, vendored from Ternlight (MIT, soycaporal/ternlight).
//!
//! Native build of the upstream WASM inference engine: the wasm-bindgen
//! surface is replaced with plain functions, everything else is upstream
//! code. Loads the packed mini model in assets/model.bin (int4 embedding
//! table, ternary BitLinear weights), tokenizes with the embedded BERT
//! vocab, and returns a 384-dim L2-normalized embedding. Input is
//! truncated at 128 tokens; callers chunk longer text.
//!
//! Provenance and license: see README.md and LICENSE in this directory.

#[cfg(not(any(
    feature = "emb_fp32",
    feature = "emb_int8",
    feature = "emb_ternary",
    feature = "emb_int4",
)))]
compile_error!(
    "tern-engine requires exactly one embedding-format feature: \
     emb_fp32, emb_int8, emb_ternary, or emb_int4."
);

#[cfg(any(
    all(feature = "emb_fp32", feature = "emb_int8"),
    all(feature = "emb_fp32", feature = "emb_ternary"),
    all(feature = "emb_fp32", feature = "emb_int4"),
    all(feature = "emb_int8", feature = "emb_ternary"),
    all(feature = "emb_int8", feature = "emb_int4"),
    all(feature = "emb_ternary", feature = "emb_int4"),
))]
compile_error!(
    "tern-engine accepts exactly one embedding-format feature; \
     multiple were enabled. Pick one of: emb_fp32 | emb_int8 | emb_ternary | emb_int4."
);

pub mod accents;
pub mod format;
pub mod inference;
pub mod kernels;
pub mod model;
pub mod tokenizer;

/// Text to 384-dim L2-normalized embedding.
pub fn embed(text: &str) -> Vec<f32> {
    inference::embed(text)
}

/// Token IDs the tokenizer produces, padded to 128.
pub fn tokenize(text: &str) -> Vec<u32> {
    tokenizer::tokenize(text)
}

/// Human-readable summary of the loaded model header.
pub fn config_summary() -> String {
    model::config_summary()
}
