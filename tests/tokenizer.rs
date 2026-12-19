// Parity with the retired HuggingFace tokenizers pipeline. Expected
// ids were recorded from the v0.4.0 build before the compact native
// WordPiece tokenizer replaced it (2026-12-19).
#[test]
fn tokenizer_parity_with_hf_pipeline() {
    let tricky = tern_engine::tokenize("Hello, WÖRLD! Café naïve résumé — don't split 12345 tokens.");
    assert_eq!(
        &tricky[..16],
        &[101, 7592, 1010, 2088, 999, 7668, 15743, 13746, 1517, 2123, 1005, 1056, 3975, 13138, 19961, 19204]
    );
    let plain = tern_engine::tokenize("User prefers dark mode interface and blue accent colour");
    assert_eq!(
        &plain[..12],
        &[101, 5310, 19233, 2601, 5549, 8278, 1998, 2630, 9669, 6120, 102, 0]
    );
    assert_eq!(tricky.len(), 128);
    let last = tricky.iter().rposition(|&id| id != 0).unwrap();
    assert_eq!(tricky[last], 102);
    assert!(tricky[last + 1..].iter().all(|&id| id == 0));
}

#[test]
fn embed_is_normalized_and_deterministic() {
    let a = tern_engine::embed("User prefers dark mode interface and blue accent colour");
    let b = tern_engine::embed("User prefers dark mode interface and blue accent colour");
    assert_eq!(a.len(), 384);
    assert_eq!(a, b);
    let norm: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
}
