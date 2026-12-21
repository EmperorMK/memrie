//! Structured atomic memory format, ported from Starscribe training
//! (training/cairn/memory_format.py). Starscribe was trained with
//! documents in this shape and raw queries, and it wins structured
//! over raw on every suite (bench2k structured 0.458 vs raw 0.368),
//! so the embedding input for claims and semantic facts is formatted
//! here while the stored raw text stays untouched for display and
//! FTS. Notes and episodes keep chunked raw embedding: they are long
//! documents, not atomic facts.

/// One atomic memory in canonical structured form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredMemory {
    pub entity: String,
    pub category: String,
    pub fact: String,
    pub reason: Option<String>,
    pub timeframe: Option<String>,
    pub source: Option<String>,
}

impl StructuredMemory {
    pub fn to_text(&self) -> String {
        let mut parts = vec![
            format!("ENTITY: {}", self.entity.trim()),
            format!("CATEGORY: {}", self.category.trim()),
            format!("FACT: {}", self.fact.trim()),
        ];
        if let Some(reason) = self.reason.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("REASON: {reason}"));
        }
        if let Some(tf) = self.timeframe.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("TIMEFRAME: {tf}"));
        }
        if let Some(src) = self.source.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("SOURCE: {src}"));
        }
        parts.join("\n")
    }
}

const FILLER_PREFIXES: &[&str] = &[
    "just wanted to mention",
    "just fyi",
    "by the way",
    "note to self",
    "quick note",
    "i was thinking",
    "to be honest",
    "honestly",
    "actually",
    "hello",
    "hey",
    "hi",
    "so",
    "well",
    "btw",
    "fyi",
];

pub fn strip_conversational_filler(text: &str) -> String {
    let mut s = text.split_whitespace().collect::<Vec<_>>().join(" ");
    loop {
        let lower = s.to_lowercase();
        let mut changed = false;
        for prefix in FILLER_PREFIXES {
            if let Some(rest) = lower.strip_prefix(prefix) {
                // Filler must be followed by separator punctuation or
                // whitespace, and something must remain after it.
                let rest = rest.trim_start_matches([',', ':', '-', ' ']);
                if !rest.is_empty() && rest.len() < lower.len() {
                    s = s[s.len() - rest.len()..].to_string();
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            return s;
        }
    }
}

pub fn infer_category(clause: &str) -> &'static str {
    let low = clause.to_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));
    if has(&[
        "prefer", "favorite", "like using", "love using", "dislike", "always use", "never use",
        "dark mode", "neovim", "vim", "vscode", "emacs",
    ]) {
        return "Preference";
    }
    if has(&[
        "before ", "used to", "previously", "formerly", "switched from", "migrated from",
        "replaced ", "earlier ", "last year", "back in",
    ]) {
        return "Temporal state";
    }
    if has(&[
        "owner", "owned by", "led by", "maintained by", "created by", "founded", "manager",
        "works at", "role",
    ]) {
        return "Entity attribute";
    }
    if has(&[
        "because", "due to", "so that", "in order to", "to reduce", "reason", "constraint",
        "latency", "binary size", "budget",
    ]) {
        return "Architecture decision";
    }
    "Factual note"
}

pub fn infer_entity(clause: &str, known_entities: &[&str]) -> String {
    let low = clause.to_lowercase();
    let mut known: Vec<&&str> = known_entities.iter().collect();
    known.sort_by_key(|e| std::cmp::Reverse(e.len()));
    for ent in known {
        if contains_word(&low, &ent.to_lowercase()) {
            return ent.to_string();
        }
    }
    const STOP: &[&str] = &[
        "The", "This", "That", "After", "Before", "When", "Since", "Because", "User", "Note",
        "Currently", "Previously", "Today", "Yesterday",
    ];
    let tokens: Vec<&str> = clause
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))
        .filter(|t| {
            t.len() >= 3
                && t.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        })
        .collect();
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 && !STOP.contains(tok) {
            return tok.to_string();
        }
    }
    if let Some(first) = tokens.first() {
        if !STOP.contains(first) {
            return first.to_string();
        }
    }
    "User".to_string()
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(i, _)| {
        let before_ok = i == 0
            || !haystack[..i].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after = i + needle.len();
        let after_ok = after >= haystack.len()
            || !haystack[after..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_');
        before_ok && after_ok
    })
}

pub fn split_atomic_clauses(text: &str) -> Vec<String> {
    let cleaned = strip_conversational_filler(text);
    if cleaned.is_empty() {
        return Vec::new();
    }
    // Sentence boundaries, semicolons, and strong discourse pivots.
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = cleaned.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if matches!(c, '.' | '!' | '?')
            && chars.get(i + 1).is_some_and(|n| n.is_whitespace())
        {
            parts.push(std::mem::take(&mut current));
            i += 2;
            continue;
        }
        if c == ';' && chars.get(i + 1).is_some_and(|n| n.is_whitespace()) {
            parts.push(std::mem::take(&mut current));
            i += 2;
            continue;
        }
        current.push(c);
        i += 1;
    }
    parts.push(current);
    let mut clauses: Vec<String> = Vec::new();
    for part in parts {
        for sub in split_pivots(&part) {
            let clause = strip_conversational_filler(&sub)
                .trim_matches([' ', '.'])
                .to_string();
            if clause.split_whitespace().count() >= 3 {
                clauses.push(clause);
            }
        }
    }
    if clauses.is_empty() {
        vec![cleaned]
    } else {
        clauses
    }
}

fn split_pivots(part: &str) -> Vec<String> {
    let lower = part.to_lowercase();
    for pivot in [" also, ", " separately, ", " additionally, ", " meanwhile, "] {
        if let Some(pos) = lower.find(pivot) {
            let mut out = vec![part[..pos].to_string()];
            out.extend(split_pivots(&part[pos + pivot.len()..]));
            return out;
        }
    }
    vec![part.to_string()]
}

pub fn extract_reason(clause: &str) -> (String, Option<String>) {
    let lower = clause.to_lowercase();
    for marker in [
        " because ",
        " due to ",
        " after evaluating ",
        " to improve ",
        " to reduce ",
        " for better ",
        " given ",
    ] {
        if let Some(pos) = lower.find(marker) {
            let fact = clause[..pos].trim_matches([' ', ',', '.']);
            let reason = clause[pos + marker.len()..].trim_matches([' ', ',', '.']);
            if fact.split_whitespace().count() >= 3 && reason.split_whitespace().count() >= 2 {
                return (fact.to_string(), Some(reason.to_string()));
            }
        }
    }
    (clause.to_string(), None)
}

/// Convert raw text into one or more atomic structured memories, each
/// short enough for the 128-token embedder input.
pub fn segment_and_format_memory(
    text: &str,
    entity_hint: Option<&str>,
    category_hint: Option<&str>,
    timeframe_hint: Option<&str>,
) -> Vec<String> {
    const MAX_WORDS_PER_UNIT: usize = 55;
    let mut units = Vec::new();
    for clause in split_atomic_clauses(text) {
        let words: Vec<&str> = clause.split_whitespace().collect();
        let subclauses: Vec<String> = if words.len() > MAX_WORDS_PER_UNIT {
            words
                .chunks(MAX_WORDS_PER_UNIT)
                .map(|w| w.join(" "))
                .collect()
        } else {
            vec![clause.clone()]
        };
        for sub in subclauses {
            let (fact, reason) = extract_reason(&sub);
            units.push(
                StructuredMemory {
                    entity: entity_hint
                        .map(str::to_string)
                        .unwrap_or_else(|| infer_entity(&sub, &[])),
                    category: category_hint
                        .map(str::to_string)
                        .unwrap_or_else(|| infer_category(&sub).to_string()),
                    fact,
                    reason,
                    timeframe: timeframe_hint.map(str::to_string),
                    source: None,
                }
                .to_text(),
            );
        }
    }
    if units.is_empty() && !text.trim().is_empty() {
        units.push(text.trim().to_string());
    }
    units
}

/// Embedding texts for one claim. The claim kind is the category when
/// it carries meaning (preference, correction, constraint, media);
/// a generic fact kind defers to inference. A keyed claim's key is
/// the attribute under dispute, so it sharpens the category. Status
/// and validity become the timeframe: current for active claims,
/// superseded or forgotten for retired ones, so discrimination
/// training sees the same current-versus-old shape at read time.
/// Graceful fallback: empty text yields no units and the caller
/// embeds nothing, exactly as before.
pub fn claim_embedding_texts(
    kind: &str,
    key: Option<&str>,
    text: &str,
    status: &str,
) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let category = match (kind.trim(), key.map(str::trim).filter(|k| !k.is_empty())) {
        (_, Some(key)) => Some(key.to_string()),
        ("fact" | "claim" | "", None) => None,
        (kind, None) => Some(kind.to_string()),
    };
    let timeframe = match status {
        "superseded" => "superseded",
        "forgotten" => "forgotten",
        _ => "current",
    };
    segment_and_format_memory(text, None, category.as_deref(), Some(timeframe))
}

/// Embedding texts for one semantic fact (no kind or key stored).
pub fn fact_embedding_texts(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    segment_and_format_memory(text, None, None, Some("current"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_shape_matches_training_format() {
        let text = StructuredMemory {
            entity: "User".into(),
            category: "Preference".into(),
            fact: "prefers dark mode".into(),
            reason: Some("easier on eyes".into()),
            timeframe: Some("current".into()),
            source: None,
        }
        .to_text();
        assert_eq!(
            text,
            "ENTITY: User\nCATEGORY: Preference\nFACT: prefers dark mode\nREASON: easier on eyes\nTIMEFRAME: current"
        );
    }

    #[test]
    fn claim_texts_use_kind_key_and_status() {
        let units = claim_embedding_texts(
            "correction",
            Some("editor"),
            "User editor is Helix for daily coding work",
            "active",
        );
        assert_eq!(units.len(), 1);
        assert!(units[0].contains("CATEGORY: editor"), "{}", units[0]);
        assert!(units[0].contains("TIMEFRAME: current"), "{}", units[0]);
        let old = claim_embedding_texts("fact", None, "User editor was Vim before", "superseded");
        assert!(old[0].contains("TIMEFRAME: superseded"), "{}", old[0]);
    }

    #[test]
    fn atomic_split_and_reason_extraction() {
        let units = fact_embedding_texts(
            "Hey, the team migrated to Postgres because SQLite locked under load. Also, deploys moved to Fridays.",
        );
        assert_eq!(units.len(), 2, "{units:?}");
        assert!(units[0].contains("REASON: SQLite locked under load"), "{}", units[0]);
        assert!(!units[0].to_lowercase().contains("hey"), "{}", units[0]);
    }

    #[test]
    fn empty_text_falls_back_to_nothing() {
        assert!(claim_embedding_texts("fact", None, "  ", "active").is_empty());
        assert!(fact_embedding_texts("").is_empty());
    }
}
