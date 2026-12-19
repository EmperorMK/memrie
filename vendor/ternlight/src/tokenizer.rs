//! BERT WordPiece tokenizer, compact native implementation.
//!
//! Replaces the HuggingFace `tokenizers` runtime, which cost about
//! 8.5 MB of RSS parsing tokenizer.json into hash maps (measured
//! 2026-12-19: 3.3 MB process start, 11.8 MB after tokenizer init).
//! The vocab lives in assets/vocab.bin (generated from tokenizer.json
//! by tools/make_vocab.py): token strings in id order plus a sorted
//! id index, both read in place from embedded rodata. Lookup is a
//! binary search over the sorted index, no heap structures are built,
//! and untouched vocab pages never enter RSS.
//!
//! Semantics mirror the tokenizer.json pipeline: BertNormalizer
//! (clean text, CJK spacing, lowercase, accent strip),
//! BertPreTokenizer (whitespace + punctuation split), WordPiece
//! greedy longest-match with ## continuations, [CLS]/[SEP] wrapping,
//! truncation at MAX_SEQ_LEN.

use crate::accents::strip_accent;

static VOCAB: &[u8] = include_bytes!("../assets/vocab.bin");

pub const PAD_TOKEN_ID: u32 = 0;
pub const UNK_TOKEN_ID: u32 = 100;
pub const CLS_TOKEN_ID: u32 = 101;
pub const SEP_TOKEN_ID: u32 = 102;
pub const MAX_SEQ_LEN: usize = 128;
const MAX_WORD_CHARS: usize = 100;

fn count() -> usize {
    u32::from_le_bytes([VOCAB[0], VOCAB[1], VOCAB[2], VOCAB[3]]) as usize
}

fn token_bytes(id: usize) -> &'static [u8] {
    let n = count();
    let read_off = |i: usize| -> usize {
        let p = 4 + i * 4;
        u32::from_le_bytes([VOCAB[p], VOCAB[p + 1], VOCAB[p + 2], VOCAB[p + 3]]) as usize
    };
    let blob_base = 4 + (n + 1) * 4 + n * 2;
    &VOCAB[blob_base + read_off(id)..blob_base + read_off(id + 1)]
}

fn lookup(token: &str) -> Option<u32> {
    let n = count();
    let sorted_base = 4 + (n + 1) * 4;
    let needle = token.as_bytes();
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let p = sorted_base + mid * 2;
        let id = u16::from_le_bytes([VOCAB[p], VOCAB[p + 1]]) as usize;
        match token_bytes(id).cmp(needle) {
            std::cmp::Ordering::Equal => return Some(id as u32),
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    None
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

fn is_combining_mark(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC
        | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// BertNormalizer: clean, CJK spacing, lowercase, strip accents.
fn normalize(text: &str, out: &mut String) {
    out.clear();
    for c in text.chars() {
        if c == '\0' || c == '\u{fffd}' || (c.is_control() && !c.is_whitespace()) {
            continue;
        }
        if c.is_whitespace() {
            out.push(' ');
            continue;
        }
        if is_cjk(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
            continue;
        }
        for lower in c.to_lowercase() {
            if is_combining_mark(lower) {
                continue;
            }
            out.push(strip_accent(lower));
        }
    }
}

fn is_punctuation(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    matches!(c as u32,
        0x00A1..=0x00BF | 0x2010..=0x2027 | 0x2030..=0x205E
        | 0x3001..=0x303F | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20
        | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
        || (!c.is_alphanumeric() && !is_cjk(c))
}

/// WordPiece greedy longest match for one pre-tokenized word.
fn wordpiece(word: &str, out: &mut Vec<u32>) {
    if word.chars().count() > MAX_WORD_CHARS {
        out.push(UNK_TOKEN_ID);
        return;
    }
    let start_len = out.len();
    let mut start = 0usize;
    while start < word.len() {
        let mut end = word.len();
        let mut found: Option<u32> = None;
        while start < end {
            let piece = &word[start..end];
            let candidate;
            let key: &str = if start == 0 {
                piece
            } else {
                candidate = format!("##{piece}");
                &candidate
            };
            if let Some(id) = lookup(key) {
                found = Some(id);
                break;
            }
            end = word[..end].char_indices().next_back().map(|(i, _)| i).unwrap_or(start);
        }
        match found {
            Some(id) => {
                out.push(id);
                start = end;
            }
            None => {
                out.truncate(start_len);
                out.push(UNK_TOKEN_ID);
                return;
            }
        }
    }
}

const SPECIALS: &[(&str, u32)] = &[
    ("[pad]", 0),
    ("[unk]", 100),
    ("[cls]", 101),
    ("[sep]", 102),
    ("[mask]", 103),
];

/// Active token ids only: [CLS] ... [SEP], truncated at MAX_SEQ_LEN.
pub fn tokenize_active(text: &str) -> Vec<u32> {
    let mut normalized = String::with_capacity(text.len());
    normalize(text, &mut normalized);
    let mut ids: Vec<u32> = Vec::with_capacity(32);
    ids.push(CLS_TOKEN_ID);
    for raw_word in normalized.split_whitespace() {
        if ids.len() >= MAX_SEQ_LEN - 1 {
            break;
        }
        if let Some((_, id)) = SPECIALS.iter().find(|(name, _)| raw_word == *name) {
            ids.push(*id);
            continue;
        }
        let mut word_start: Option<usize> = None;
        let mut pieces: Vec<&str> = Vec::new();
        for (i, c) in raw_word.char_indices() {
            if is_punctuation(c) {
                if let Some(s) = word_start.take() {
                    pieces.push(&raw_word[s..i]);
                }
                pieces.push(&raw_word[i..i + c.len_utf8()]);
            } else if word_start.is_none() {
                word_start = Some(i);
            }
        }
        if let Some(s) = word_start {
            pieces.push(&raw_word[s..]);
        }
        for piece in pieces {
            if ids.len() >= MAX_SEQ_LEN - 1 {
                break;
            }
            wordpiece(piece, &mut ids);
        }
    }
    ids.truncate(MAX_SEQ_LEN - 1);
    ids.push(SEP_TOKEN_ID);
    ids
}

/// Token IDs padded to MAX_SEQ_LEN (compatibility surface).
pub fn tokenize(text: &str) -> Vec<u32> {
    let mut ids = tokenize_active(text);
    while ids.len() < MAX_SEQ_LEN {
        ids.push(PAD_TOKEN_ID);
    }
    ids
}

pub fn attention_mask(token_ids: &[u32]) -> Vec<u8> {
    token_ids
        .iter()
        .map(|&id| if id == PAD_TOKEN_ID { 0 } else { 1 })
        .collect()
}
