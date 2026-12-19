// Lexical matching weights and evidence gate, ported from the Ceraa
// matcher (internal/config/textmatch.go, memorymatch.go, notematch.go,
// entitymatch.go) so Memrie ranks claims, notes, and episodes the way
// Ceraa ranks session memories and notes. The constants are the parity
// contract: same BM25 shape, synonym weight, entity score, confidence
// floor, recency decay, and usage demotion. Two deliberate deviations,
// both inherited from Memrie's existing FTS query handling: question
// words (what/when/where/...) are stopwords here, and the semantic leg
// (Ternlight cosine, see engine search) can admit a multi-token query
// the lexical gate would silence, which is the paraphrase rescue Ceraa
// never had.
//
// This module is pure: tokenization, weights, and the gate. Candidate
// generation, FTS5, vectors, and scope filtering live in engine.rs.

use std::collections::{HashMap, HashSet};

/// Short-text BM25 shape (Ceraa textBM25K1 / textBM25B).
pub const BM25_K1: f64 = 1.2;
pub const BM25_B: f64 = 0.4;
/// A query bigram found intact multiplies the lexical score.
pub const BIGRAM_BOOST: f64 = 1.5;
/// Char-trigram overlap tiebreaker weight.
pub const TRIGRAM_WEIGHT: f64 = 0.08;
/// Synonym siblings count at this fraction of an exact match.
pub const SYNONYM_WEIGHT: f64 = 0.6;
/// Confidence floor for a lexical match in the related-memory block.
pub const MIN_MATCH_SCORE: f64 = 0.35;
/// Rarity bar for the single-term evidence escape (identifier-like).
pub const RARE_TERM_IDF: f64 = 2.0;
/// Middle bar: a lone full-weight term this uncommon, with a decisive
/// field score, still names the memory.
pub const STRONG_TERM_IDF: f64 = 1.5;
/// Primary score an entity hit contributes on its own: above the floor,
/// below a decisive lexical hit.
pub const ENTITY_HIT_SCORE: f64 = 0.75;
/// Field weights. Claim text and episode summary are the recall surface
/// (Ceraa memory field); episode raw is the long tail (discarded field);
/// note name is meta, note body is body.
pub const FIELD_WEIGHT_CLAIM: f64 = 1.5;
pub const FIELD_WEIGHT_EPISODE_SUMMARY: f64 = 1.5;
pub const FIELD_WEIGHT_EPISODE_RAW: f64 = 0.6;
pub const FIELD_WEIGHT_NOTE_META: f64 = 1.75;
pub const FIELD_WEIGHT_NOTE_BODY: f64 = 1.25;
/// Same-session lift (Ceraa memorySameSessionBoost).
pub const SAME_SESSION_BOOST: f64 = 1.3;
/// Semantic bonus scale: cosine at the admission threshold adds ~0, a
/// near-identical text adds this much, comparable to a strong lexical
/// hit without drowning multi-term exact evidence.
pub const SEMANTIC_BONUS_WEIGHT: f64 = 2.0;
/// Match caps ported from Ceraa: notes take at most this many slots of
/// the related-memory block, one session's episodes at most this many.
pub const MAX_NOTE_MATCHES: usize = 2;
pub const MAX_EPISODE_MATCHES_PER_SESSION: usize = 2;

/// Synonym clusters, verbatim from Ceraa memorySynonymClusters: what the
/// model says ("verify the fix") and what a memory says ("checked, tests
/// pass") meet through these.
pub const SYNONYM_CLUSTERS: &[&[&str]] = &[
    &["check", "verify", "audit", "validate", "test"],
    &["detect", "detector", "heuristic", "score"],
    &["listen", "audio", "playback"],
    &["browser", "page", "upload", "click"],
];

pub fn synonym_siblings(term: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    for cluster in SYNONYM_CLUSTERS {
        if cluster.contains(&term) {
            for sibling in *cluster {
                if *sibling != term {
                    out.push(*sibling);
                }
            }
        }
    }
    out
}

/// Boilerplate that says nothing about what fits: Ceraa textStopwords
/// plus Memrie's question words.
const STOPWORDS: &[&str] = &[
    "a", "an", "add", "and", "be", "build", "create", "do", "for", "get", "help", "i", "in",
    "is", "it", "just", "make", "me", "my", "need", "new", "now", "of", "on", "or", "please",
    "run", "set", "should", "that", "the", "this", "to", "try", "up", "use", "using", "want",
    "with",
    // Question and pronoun words (Memrie fts_query list).
    "what", "which", "who", "whom", "when", "where", "why", "how", "are", "was", "were", "does",
    "did", "can", "could", "would", "will", "shall", "may", "might", "we", "our", "you", "your",
    "he", "she", "they", "them", "these", "those", "at", "about", "but", "if", "then", "than",
    "so", "as", "by", "from", "into", "tell",
];

fn is_stopword(tok: &str) -> bool {
    STOPWORDS.contains(&tok)
}

/// Fold common plural and verb endings so "pages"/"page" and
/// "designing"/"design" meet. Ported from Ceraa foldSuffix.
pub fn fold_suffix(tok: &str) -> String {
    if tok.len() <= 3 {
        return tok.to_string();
    }
    if tok.ends_with("ies") && tok.len() > 4 {
        return format!("{}y", &tok[..tok.len() - 3]);
    }
    for suffix in ["sses", "shes", "ches", "xes", "zes"] {
        if tok.ends_with(suffix) {
            return tok[..tok.len() - 2].to_string();
        }
    }
    if tok.ends_with("ing") && tok.len() > 5 {
        return trim_doubled(&tok[..tok.len() - 3]);
    }
    if tok.ends_with("ed") && tok.len() > 4 {
        return trim_doubled(&tok[..tok.len() - 2]);
    }
    if tok.ends_with('s') && !tok.ends_with("ss") && !tok.ends_with("us") {
        return tok[..tok.len() - 1].to_string();
    }
    tok.to_string()
}

fn trim_doubled(stem: &str) -> String {
    let bytes = stem.as_bytes();
    let n = bytes.len();
    if n > 3 && bytes[n - 1] == bytes[n - 2] && !stem.ends_with("ll") {
        stem[..n - 1].to_string()
    } else {
        stem.to_string()
    }
}

/// Split an identifier at lower-to-upper and acronym-end boundaries so
/// "LandingPageKit" matches "landing page".
fn split_camel(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 3 {
        return vec![word.to_string()];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        if chars[i].is_uppercase()
            && (chars[i - 1].is_lowercase()
                || chars[i - 1].is_ascii_digit()
                || (i + 1 < chars.len() && chars[i + 1].is_lowercase()))
        {
            parts.push(chars[start..i].iter().collect());
            start = i;
        }
    }
    parts.push(chars[start..].iter().collect());
    parts
}

fn emit_token(part: &str, out: &mut Vec<String>) {
    let tok = part.to_lowercase();
    if is_stopword(&tok) {
        return;
    }
    let tok = fold_suffix(&tok);
    if !tok.is_empty() {
        out.push(tok);
    }
}

/// The one tokenizer both query and corpus go through: lowercase, split
/// on punctuation and camelCase, drop boilerplate, fold suffixes.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut Vec<String>| {
        if !word.is_empty() {
            for part in split_camel(word) {
                emit_token(&part, out);
            }
            word.clear();
        }
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Weighted query vocabulary: exact tokens at full weight, synonym
/// siblings at SYNONYM_WEIGHT. A token already in the query keeps full
/// weight. Deterministic order: exact tokens in query order, then
/// siblings alphabetically.
pub fn query_weights(tokens: &[String]) -> Vec<(String, f64)> {
    let mut weights: HashMap<String, f64> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for tok in tokens {
        if !weights.contains_key(tok) {
            weights.insert(tok.clone(), 1.0);
            order.push(tok.clone());
        }
    }
    let mut siblings: Vec<String> = Vec::new();
    for tok in tokens {
        for sibling in synonym_siblings(tok) {
            if !weights.contains_key(sibling) && !siblings.iter().any(|s| s == sibling) {
                siblings.push(sibling.to_string());
            }
        }
    }
    siblings.sort();
    for sibling in siblings {
        weights.insert(sibling.clone(), SYNONYM_WEIGHT);
        order.push(sibling);
    }
    order
        .into_iter()
        .map(|term| {
            let w = weights[&term];
            (term, w)
        })
        .collect()
}

/// Inverse document frequency, Ceraa's formula. df is counted inside the
/// visible scopes only, so out-of-scope rows cannot move the gate.
pub fn idf(doc_count: usize, df: usize) -> f64 {
    if df == 0 || doc_count == 0 {
        return 0.0;
    }
    let n = doc_count as f64;
    let df = df as f64;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// One field's BM25 contribution for the weighted query terms.
pub fn bm25_field(
    term_weights: &[(String, f64)],
    idfs: &HashMap<String, f64>,
    tf: &HashMap<&str, usize>,
    doc_len: usize,
    avg_len: f64,
) -> f64 {
    if doc_len == 0 || avg_len <= 0.0 {
        return 0.0;
    }
    let denorm = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len as f64 / avg_len);
    let mut score = 0.0;
    for (term, weight) in term_weights {
        let Some(&count) = tf.get(term.as_str()) else { continue };
        let term_idf = idfs.get(term).copied().unwrap_or(0.0);
        if term_idf == 0.0 {
            continue;
        }
        let tf = count as f64;
        score += weight * term_idf * (BM25_K1 + 1.0) * tf / (tf + denorm);
    }
    score
}

/// Age decay, Ceraa memoryRecencyWeight: this hour ranks at 1.3x, the
/// weight eases through 1.0 at about two weeks and floors at 0.75.
pub fn recency_weight(age_days: f64) -> f64 {
    let w = 0.75 + 0.55 * (-age_days.max(0.0) / 14.0).exp();
    w.min(SAME_SESSION_BOOST)
}

/// Usage feedback, Ceraa MemoryUsageWeight: an opened memory is
/// untouched, one injected repeatedly and never opened is demoted, the
/// floor reorders but never hides a strong match.
pub fn usage_weight(injected: i64, opened: i64) -> f64 {
    if opened > 0 {
        return 1.0;
    }
    match injected {
        n if n >= 3 => 0.5,
        2 => 0.75,
        _ => 1.0,
    }
}

/// Trust lift for claims (no Ceraa analogue; claims carry trust, session
/// memories did not). Bounded so trust reorders close calls, it does not
/// outvote relevance.
pub fn trust_weight(trust: i64) -> f64 {
    (1.0 + 0.05 * trust as f64).clamp(0.8, 1.3)
}

/// Confidence factor carried over from the Phase A engine score.
pub fn confidence_weight(confidence: f64) -> f64 {
    0.7 + 0.3 * confidence.clamp(0.0, 1.0)
}

/// Ranking transform for the raw lexical score. The evidence gate and
/// confidence floor read the raw Ceraa-scale score, but ranking fuses
/// it with the semantic bonus, and raw BM25 is unbounded: one exact
/// term in a small corpus scores ~4, which would drown the cosine
/// difference between the right paraphrase and a lexical coincidence.
/// Saturating at LEXICAL_RANK_WEIGHT keeps lexical ordering intact
/// (monotonic) while letting meaning decide close calls, the same
/// balance the facts/episodes hybrid fuse strikes with normalized
/// scores. Calibrated on the 20-query paraphrase fixture: raw fusion
/// scored 17/20 recall@1, saturated fusion recovers the hybrid 18/20.
pub const LEXICAL_RANK_WEIGHT: f64 = 1.5;

pub fn lexical_rank_score(raw: f64) -> f64 {
    if raw <= 0.0 {
        return 0.0;
    }
    LEXICAL_RANK_WEIGHT * raw / (raw + 2.0)
}

/// Semantic bonus for an admitted cosine: 0 at the threshold, rising to
/// SEMANTIC_BONUS_WEIGHT at cosine 1. Below the threshold there is no
/// bonus and no admission through the semantic leg.
pub fn semantic_bonus(cosine: f64, threshold: f64) -> f64 {
    if cosine < threshold {
        return 0.0;
    }
    SEMANTIC_BONUS_WEIGHT * ((cosine - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)
}

/// The evidence gate for the related-memory block, Ceraa's primaryOK:
/// an entity hit, an intact bigram, two or more evidence terms, or a
/// single full-weight term that is rare (identifier) or strong
/// (uncommon with a decisive score). A lone synonym never passes.
/// `single` is (weight, idf) of the only evidence term, when there is
/// exactly one. The confidence floor is read separately by the caller.
pub fn lexical_gate(
    evidence_terms: usize,
    entity: bool,
    bigram: bool,
    single: Option<(f64, f64)>,
    raw_score: f64,
) -> bool {
    if entity || bigram || evidence_terms >= 2 {
        return true;
    }
    let Some((weight, term_idf)) = single else {
        return false;
    };
    if weight < 1.0 {
        return false;
    }
    term_idf >= RARE_TERM_IDF || (term_idf >= STRONG_TERM_IDF && raw_score >= 2.0 * MIN_MATCH_SCORE)
}

/// Share of the query's char trigrams that appear in the document
/// tokens: compound and partial words (auth vs authentication) break
/// ties at a weight too small to rank on its own.
pub fn trigram_overlap(query_tokens: &[String], doc_tokens: &[&[String]]) -> f64 {
    let mut query_grams: HashSet<String> = HashSet::new();
    for tok in query_tokens {
        for gram in char_trigrams(tok) {
            query_grams.insert(gram);
        }
    }
    if query_grams.is_empty() {
        return 0.0;
    }
    let mut matched: HashSet<String> = HashSet::new();
    for tokens in doc_tokens {
        for tok in *tokens {
            for gram in char_trigrams(tok) {
                if query_grams.contains(&gram) {
                    matched.insert(gram);
                }
            }
        }
    }
    matched.len() as f64 / query_grams.len() as f64
}

fn char_trigrams(tok: &str) -> Vec<String> {
    let chars: Vec<char> = tok.chars().collect();
    if chars.len() < 3 {
        return vec![tok.to_string()];
    }
    chars
        .windows(3)
        .map(|w| w.iter().collect::<String>())
        .collect()
}

// ── entities ────────────────────────────────────────────────────────
// Ported from Ceraa entitymatch.go: identifier-like tokens (capitalized,
// camelCase, acronym, digit- or separator-bearing, backticked) filtered
// by corpus rarity name a document, so a bare proper noun in a short
// follow-up surfaces it even when one shared token cannot clear the
// evidence gate on a small corpus.

const ENTITY_STOPWORDS: &[&str] = &[
    "objective", "progress", "inflight", "blocked", "errors", "fixes", "consistent", "remarks",
    "relevant", "decisions", "next", "steps", "handoff", "design", "lessons", "learnt",
    "findings", "summary", "goal", "lock", "carry", "verbatim", "completed", "active", "paused",
];

/// Raw identifier-shaped words in a text: letters/digits with internal
/// separators, the Ceraa entityRawWordRe shape.
fn raw_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else if matches!(ch, '.' | '_' | '/' | '-')
            && !cur.is_empty()
            && chars.peek().map(|c| c.is_ascii_alphanumeric()).unwrap_or(false)
        {
            cur.push(ch);
        } else {
            if cur.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
                out.push(cur.clone());
            }
            cur.clear();
        }
    }
    if cur.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
        out.push(cur);
    }
    out
}

fn backtick_spans(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else { break };
        out.push(after[..end].to_string());
        rest = &after[end + 1..];
    }
    out
}

/// Identifier-like: capitalized, camelCase, an acronym, or carrying a
/// digit or separator.
pub fn is_entity_word(raw: &str) -> bool {
    if raw.len() < 2 {
        return false;
    }
    let mut has_lower = false;
    let mut has_digit = false;
    let mut has_sep = false;
    for (i, ch) in raw.chars().enumerate() {
        match ch {
            'A'..='Z' => {
                if i > 0 && has_lower {
                    return true;
                }
            }
            'a'..='z' => has_lower = true,
            '0'..='9' => has_digit = true,
            '.' | '_' | '/' | '-' => has_sep = true,
            _ => {}
        }
    }
    let first_upper = raw.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false);
    first_upper || has_digit || has_sep
}

fn add_entity_key(keys: &mut HashSet<String>, key: &str) {
    let key = key.trim().to_lowercase();
    if key.len() < 2 || ENTITY_STOPWORDS.contains(&key.as_str()) || is_stopword(&key) {
        return;
    }
    keys.insert(key);
}

fn add_entity_word(keys: &mut HashSet<String>, raw: &str) {
    if !is_entity_word(raw) {
        return;
    }
    add_entity_key(keys, raw);
    for part in split_camel(raw) {
        if part.len() >= 3 {
            add_entity_key(keys, &part);
        }
    }
    for part in raw.split(['.', '_', '/', '-']) {
        if part.len() >= 3 {
            add_entity_key(keys, part);
        }
    }
}

/// Entity keys of one document across its fields. Heading lines are
/// structure, not names, and are skipped.
pub fn doc_entities(texts: &[&str]) -> HashSet<String> {
    let mut keys = HashSet::new();
    for text in texts {
        for span in backtick_spans(text) {
            add_entity_key(&mut keys, &span);
            for tok in tokenize(&span) {
                add_entity_key(&mut keys, &tok);
            }
        }
        for line in text.lines() {
            if line.trim_start().starts_with('#') {
                continue;
            }
            for raw in raw_words(line) {
                add_entity_word(&mut keys, &raw);
            }
        }
    }
    keys
}

/// Entity keys a query carries: identifier-like words, backticked spans,
/// and every query token (a lowercase follow-up naming a capitalized
/// document entity still meets it; the rarity filter decides).
pub fn query_entity_keys(query: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut keys: Vec<String> = Vec::new();
    let mut add = |key: &str, keys: &mut Vec<String>| {
        let key = key.trim().to_lowercase();
        if key.len() >= 2 && !seen.contains(&key) {
            seen.insert(key.clone());
            keys.push(key);
        }
    };
    for span in backtick_spans(query) {
        add(&span, &mut keys);
    }
    for raw in raw_words(query) {
        if !is_entity_word(&raw) {
            continue;
        }
        add(&raw, &mut keys);
        for part in split_camel(&raw) {
            if part.len() >= 3 {
                add(&part, &mut keys);
            }
        }
        for part in raw.split(['.', '_', '/', '-']) {
            if part.len() >= 3 {
                add(&part, &mut keys);
            }
        }
    }
    for tok in tokenize(query) {
        add(&tok, &mut keys);
    }
    keys
}

/// Identifier-like keys worth a candidate lookup of their own, for names
/// FTS tokenization splits apart (og3.6, auxlo.xyz). Ordinary lowercase
/// tokens already arrive through FTS.
pub fn query_identifier_keys(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for span in backtick_spans(query) {
        let key = span.trim().to_lowercase();
        if key.len() >= 2 && !out.contains(&key) {
            out.push(key);
        }
    }
    for raw in raw_words(query) {
        if is_entity_word(&raw) {
            let key = raw.to_lowercase();
            if !out.contains(&key) {
                out.push(key);
            }
        }
    }
    out
}

/// A key in more than roughly one document in twelve is vocabulary, not
/// a name. maxDF floor of 2 keeps tiny corpora nameable.
pub fn entity_is_rare(df: usize, doc_count: usize) -> bool {
    let max_df = (doc_count / 12).max(2);
    df <= max_df
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_folds_and_drops_boilerplate() {
        assert_eq!(tokenize("try do just now run"), Vec::<String>::new());
        assert_eq!(
            tokenize("LandingPageKit pages designing"),
            vec!["land", "page", "kit", "page", "design"]
        );
        assert_eq!(tokenize("what did we decide"), vec!["decide"]);
    }

    #[test]
    fn synonym_weights_exact_keeps_full() {
        let weights = query_weights(&tokenize("verify the check"));
        let map: HashMap<_, _> = weights.into_iter().collect();
        assert_eq!(map["verify"], 1.0);
        assert_eq!(map["check"], 1.0);
        assert_eq!(map["audit"], SYNONYM_WEIGHT);
        assert_eq!(map["test"], SYNONYM_WEIGHT);
    }

    #[test]
    fn gate_parity_cases() {
        // Two evidence terms, bigram, entity: pass.
        assert!(lexical_gate(2, false, false, None, 0.4));
        assert!(lexical_gate(1, false, true, Some((1.0, 0.5)), 0.4));
        assert!(lexical_gate(0, true, false, None, ENTITY_HIT_SCORE));
        // Lone synonym never passes, however rare.
        assert!(!lexical_gate(1, false, false, Some((SYNONYM_WEIGHT, 3.0)), 2.0));
        // Lone exact term: rare identifier passes, common word does not,
        // strong middle bar needs the decisive score too.
        assert!(lexical_gate(1, false, false, Some((1.0, 2.0)), 0.4));
        assert!(!lexical_gate(1, false, false, Some((1.0, 0.9)), 2.0));
        assert!(lexical_gate(1, false, false, Some((1.0, 1.6)), 0.7));
        assert!(!lexical_gate(1, false, false, Some((1.0, 1.6)), 0.6));
        assert!(!lexical_gate(0, false, false, None, 5.0));
    }

    #[test]
    fn lexical_rank_score_normalizes_before_blend() {
        // Raw BM25 is unbounded; ranking must saturate so one exact
        // term cannot drown the semantic bonus linearly.
        assert_eq!(lexical_rank_score(0.0), 0.0);
        assert_eq!(lexical_rank_score(-1.0), 0.0);
        assert!(lexical_rank_score(1.0) < lexical_rank_score(4.0));
        assert!(lexical_rank_score(4.0) < lexical_rank_score(40.0));
        assert!(lexical_rank_score(1_000.0) <= LEXICAL_RANK_WEIGHT);
        // Semantic bonus is likewise bounded and floor-relative.
        assert_eq!(semantic_bonus(0.10, 0.12), 0.0);
        assert_eq!(semantic_bonus(0.12, 0.12), 0.0);
        assert!((semantic_bonus(1.0, 0.12) - SEMANTIC_BONUS_WEIGHT).abs() < 1e-9);
    }

    #[test]
    fn decay_and_usage_parity() {
        assert!((recency_weight(0.0) - 1.3).abs() < 1e-9);
        assert!((recency_weight(14.0) - (0.75 + 0.55 * (-1.0f64).exp())).abs() < 1e-9);
        assert!(recency_weight(365.0) > 0.75 && recency_weight(365.0) < 0.76);
        assert_eq!(usage_weight(3, 0), 0.5);
        assert_eq!(usage_weight(2, 0), 0.75);
        assert_eq!(usage_weight(1, 0), 1.0);
        assert_eq!(usage_weight(9, 1), 1.0);
    }

    #[test]
    fn entity_keys_shape() {
        let doc = doc_entities(&["Planned the og3.6 streamleap cutover with Minara"]);
        assert!(doc.contains("og3.6"));
        assert!(doc.contains("minara"));
        assert!(!doc.contains("streamleap"));
        assert!(query_entity_keys("minara").contains(&"minara".to_string()));
        assert_eq!(query_identifier_keys("og3.6 status"), vec!["og3.6".to_string()]);
        assert!(entity_is_rare(2, 3));
        assert!(!entity_is_rare(3, 24));
        assert!(entity_is_rare(2, 24));
    }
}
