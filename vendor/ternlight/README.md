# Vendored Ternlight engine

This directory vendors the Rust inference engine and mini model from
[Ternlight](https://github.com/soycaporal/ternlight) (MIT license, see
LICENSE), version 0.1.1, as Memrie's local semantic embedder.

What is vendored, unmodified except where noted:

- `src/format.rs`, `src/kernels.rs`, `src/model.rs`, `src/tokenizer.rs`,
  `src/inference.rs`: upstream engine code.
- `src/lib.rs`: upstream module surface with the wasm-bindgen exports
  replaced by plain native functions. No math changes.
- `assets/model.bin`: Ternlight mini model, int4 embedding table,
  ternary BitLinear weights, 384-dim output, 128-token input.
  sha256 07d8cfdba5773ad69a3fe6164b6c964e87b2368cc3ad6c2bdaf8566f2e5b6c98.
  The file carries its own trailing sha256, verified at load.
- `assets/tokenizer.json`: BERT-base-uncased tokenizer.
  sha256 d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66.

The model is English-focused and distilled from all-MiniLM-L6-v2.
Updating the model means replacing model.bin with a pack whose
embedding format matches the enabled Cargo feature (emb_int4 here)
and bumping the embedder model id in src/embedder.rs so stored
vectors are rebuilt instead of compared across models.
