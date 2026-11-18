// Port of scripts/extract.ts: LLM-powered conversation -> AGENTS.md memory,
// works with any OpenAI-compatible chat completions endpoint.

use std::fs;
use std::path::Path;

use crate::tokens::{estimate_tokens, MAX_TOKENS_MEM};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_MODEL: &str = "gpt-4o-mini";
const DEFAULT_MAX_CHARS: usize = 50000;
const MAX_CHARS_MEM: usize = MAX_TOKENS_MEM * 4;

#[derive(Debug, Clone, Default)]
pub struct MemoryBlock {
    pub work_context: String,
    pub personal_context: String,
    pub top_of_mind: Vec<String>,
    pub brief_history: Vec<String>,
    pub earlier_context: Vec<String>,
    pub long_term_background: Vec<String>,
}

struct ExtractConfig {
    api_key: String,
    base_url: String,
    model: String,
}

// ---------- memory block parsing / formatting ----------

/// Normalize content: any markdown header becomes "## <text>" with the first
/// letter lowercased, trailing whitespace stripped, blank runs collapsed.
fn normalize_memory(content: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in content.lines() {
        let l = line.trim_end();
        let t = l.trim_start();
        let hashes = t.chars().take_while(|c| *c == '#').count();
        if hashes >= 2 {
            let rest = t[hashes..].trim();
            let mut header = String::from("## ");
            let mut chars = rest.chars();
            if let Some(first) = chars.next() {
                header.extend(first.to_lowercase());
                header.push_str(chars.as_str());
            }
            lines.push(header);
        } else {
            lines.push(l.to_string());
        }
    }
    let mut s = lines.join("\n");
    while s.contains("\n\n\n") {
        s = s.replace("\n\n\n", "\n\n");
    }
    s
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Section {
    Work,
    Personal,
    Top,
    Brief,
    Earlier,
    Long,
}

fn match_header(header: &str) -> Option<Section> {
    let h = header.trim_start_matches('#').trim().to_lowercase();
    if h.starts_with("work context") {
        return Some(Section::Work);
    }
    if h.starts_with("personal context") {
        return Some(Section::Personal);
    }
    if h.starts_with("top of mind") {
        return Some(Section::Top);
    }
    if h.starts_with("brief history") {
        return Some(Section::Brief);
    }
    if h.starts_with("earlier context") {
        return Some(Section::Earlier);
    }
    // long[- ]?term background
    if let Some(rest) = h.strip_prefix("long") {
        let rest = rest.strip_prefix('-').or_else(|| rest.strip_prefix(' ')).unwrap_or(rest);
        if rest.starts_with("term background") {
            return Some(Section::Long);
        }
    }
    None
}

/// Split text into (header, body) pairs; a header line starts with "## ".
fn split_sections(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut cur: Option<(String, Vec<String>)> = None;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("## ") {
            if let Some((h, body)) = cur.take() {
                out.push((h, body.join("\n")));
            }
            cur = Some((t.to_string(), Vec::new()));
        } else if let Some((_, body)) = cur.as_mut() {
            body.push(line.to_string());
        }
    }
    if let Some((h, body)) = cur.take() {
        out.push((h, body.join("\n")));
    }
    out
}

fn strip_bullet(l: &str) -> String {
    let t = l.trim();
    if let Some(r) = t.strip_prefix("- ") {
        r.to_string()
    } else if let Some(r) = t.strip_prefix("* ") {
        r.to_string()
    } else {
        t.to_string()
    }
}

pub fn parse_memory(content: &str) -> MemoryBlock {
    let normalized = normalize_memory(content);
    let mut block = MemoryBlock::default();
    for (header, body) in split_sections(&normalized) {
        let Some(section) = match_header(&header) else { continue };
        match section {
            Section::Work => block.work_context = body.trim().to_string(),
            Section::Personal => block.personal_context = body.trim().to_string(),
            Section::Top => {
                block.top_of_mind = body.lines().filter(|l| !l.trim().is_empty()).map(strip_bullet).collect()
            }
            Section::Brief => {
                block.brief_history = body
                    .split("\n\n")
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            }
            Section::Earlier => {
                block.earlier_context = body
                    .split("\n\n")
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            }
            Section::Long => {
                block.long_term_background =
                    body.lines().filter(|l| !l.trim().is_empty()).map(strip_bullet).collect()
            }
        }
    }
    block
}

pub fn validate_memory(block: &MemoryBlock) -> (bool, Vec<String>) {
    let mut missing: Vec<String> = Vec::new();
    if block.work_context.trim().is_empty() {
        missing.push("work context".to_string());
    }
    if block.personal_context.trim().is_empty() {
        missing.push("personal context".to_string());
    }
    if block.top_of_mind.is_empty() {
        missing.push("top of mind".to_string());
    }
    if block.brief_history.is_empty() {
        missing.push("brief history".to_string());
    }
    if block.long_term_background.is_empty() {
        missing.push("long-term background".to_string());
    }
    (missing.is_empty(), missing)
}

pub fn format_memory(block: &MemoryBlock) -> String {
    let mut out = format!("## Work context\n{}\n\n", block.work_context);
    out += &format!("## Personal context\n{}\n\n", block.personal_context);
    out += &format!(
        "## Top of mind\n{}\n\n",
        block.top_of_mind.iter().map(|i| format!("- {}", i)).collect::<Vec<_>>().join("\n")
    );
    out += &format!("## Brief history\n{}\n\n", block.brief_history.join("\n\n"));
    out += &format!("## Earlier context\n{}\n\n", block.earlier_context.join("\n\n"));
    out += &format!(
        "## Long-term background\n{}\n",
        block.long_term_background.iter().map(|i| format!("- {}", i)).collect::<Vec<_>>().join("\n")
    );
    out
}

fn enforce_cap(block: MemoryBlock) -> MemoryBlock {
    let tokens = estimate_tokens(&format_memory(&block));
    if tokens <= MAX_TOKENS_MEM {
        return block;
    }
    let out = format_memory(&block);
    eprintln!(
        "AGENTS.md {} tokens ({} chars) exceeds {} cap, trimming...",
        tokens,
        out.len(),
        MAX_TOKENS_MEM
    );

    let mut c = block.clone();
    while estimate_tokens(&format_memory(&c)) > MAX_TOKENS_MEM {
        if !c.earlier_context.is_empty() {
            c.earlier_context.pop();
        } else if c.brief_history.len() > 1 {
            c.brief_history.pop();
        } else if c.long_term_background.len() > 1 {
            c.long_term_background.pop();
        } else if c.top_of_mind.len() > 1 {
            c.top_of_mind.pop();
        } else {
            // Last resort: hard truncate longest text field
            let candidates: [(usize, usize); 3] = [
                (c.work_context.len(), 0),
                (c.personal_context.len(), 1),
                (c.brief_history.first().map(|s| s.len()).unwrap_or(0), 2),
            ];
            let longest = candidates.iter().copied().max_by_key(|(l, _)| *l).unwrap();
            match longest.1 {
                0 => {
                    let keep = c.work_context.len().saturating_sub(200);
                    c.work_context = c.work_context.chars().take(keep).collect();
                }
                1 => {
                    let keep = c.personal_context.len().saturating_sub(200);
                    c.personal_context = c.personal_context.chars().take(keep).collect();
                }
                _ => {
                    if let Some(first) = c.brief_history.first_mut() {
                        let keep = first.len().saturating_sub(200);
                        *first = first.chars().take(keep).collect();
                    }
                }
            }
            if c.work_context.chars().count() < 10 {
                break;
            }
        }
    }

    let fin = format_memory(&c);
    eprintln!("Trimmed to {} tokens ({} chars)", estimate_tokens(&fin), fin.len());
    c
}

// ---------- LLM calls ----------

fn call_llm(cfg: &ExtractConfig, prompt: &str, max_tokens: u32) -> Result<String, String> {
    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let body = serde_json::json!({
        "model": cfg.model,
        "messages": [{ "role": "user", "content": prompt }],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    });
    let resp = ureq::post(&url)
        .set("Content-Type", "application/json")
        .set("Authorization", &format!("Bearer {}", cfg.api_key))
        .send_json(body)
        .map_err(|e| format!("API error: {}", e))?;
    let data: serde_json::Value =
        resp.into_json().map_err(|e| format!("API parse error: {}", e))?;
    Ok(data
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string())
}

fn fetch_url(url: &str) -> Result<String, String> {
    let resp = ureq::get(url).call().map_err(|e| format!("Failed to fetch {}: {}", url, e))?;
    resp.into_string().map_err(|e| format!("Failed to read {}: {}", url, e))
}

fn section_body<'a>(sections: &'a [(String, String)], name: &str) -> Option<&'a str> {
    sections.iter().find(|(h, _)| h.trim_start_matches('#').trim().to_lowercase() == name).map(|(_, b)| b.as_str())
}

fn extract_memory(
    cfg: &ExtractConfig,
    conversation_text: &str,
    existing: &MemoryBlock,
) -> Result<MemoryBlock, String> {
    let has_existing = !existing.work_context.is_empty();

    // STEP 1: Extract new facts from conversation only
    let extraction_prompt = format!(
        "Extract ONLY NEW facts from this conversation that are NOT already in existing memory.\n\nEXISTING MEMORY (do NOT repeat these facts):\n{}\n\nOUTPUT FORMAT:\n## New facts\n- <fact 1 - ONLY facts not already in existing memory>\n- <fact 2>\n...\n\n## New top of mind\n- <new active concern not already tracked>\n...\n\n## Resolved items\n- <items to remove from top of mind>\n...\n\nRULES:\n1. DO NOT extract facts already in existing memory - check carefully\n2. Only extract genuinely NEW information\n3. Be specific: names, URLs, decisions, outcomes\n4. Dense noun phrases, no conversational filler\n5. If all facts are already known, output \"## New facts\\n(none)\"\n\nCONVERSATION:\n{}\n\nOUTPUT:",
        if has_existing { format_memory(existing) } else { "(no existing memory)".to_string() },
        conversation_text
    );

    let new_facts_raw = call_llm(cfg, &extraction_prompt, 3000)?;

    let sections = split_sections(&new_facts_raw);
    let new_facts: Vec<String> = section_body(&sections, "new facts")
        .map(|b| b.lines().filter(|l| l.trim().starts_with('-')).map(|l| l.trim().trim_start_matches("- ").to_string()).collect())
        .unwrap_or_default();
    let new_top_of_mind: Vec<String> = section_body(&sections, "new top of mind")
        .map(|b| b.lines().filter(|l| l.trim().starts_with('-')).map(|l| l.trim().trim_start_matches("- ").to_string()).collect())
        .unwrap_or_default();
    let resolved_items: Vec<String> = section_body(&sections, "resolved items")
        .map(|b| b.lines().filter(|l| l.trim().starts_with('-')).map(|l| l.trim().trim_start_matches("- ").to_string()).collect())
        .unwrap_or_default();

    // STEP 2: If no existing memory, create new
    if !has_existing {
        let top_block = if !new_top_of_mind.is_empty() {
            format!("NEW TOP OF MIND:\n{}\n", new_top_of_mind.join("\n"))
        } else {
            String::new()
        };
        let create_prompt = format!(
            "Create a memory block from these extracted facts.\n\nOUTPUT FORMAT (exact structure):\n## Work context\n<1-2 sentences with dense nouns describing project/work identity>\n\n## Personal context\n<2-3 sentences about communication style, preferences>\n\n## Top of mind\n- <bullet for active decisions, open questions>\n- <max 5 bullets>\n\n## Brief history\n<paragraphs describing recent work, grouped by theme>\n\n## Earlier context\n<past phases, compressed, thematic>\n\n## Long-term background\n- <one-liner per persistent trait or background interest>\n\nNEW FACTS:\n{}\n\n{}\n\nOUTPUT:",
            new_facts.join("\n"),
            top_block
        );
        let result = call_llm(cfg, &create_prompt, 3000)?;
        return Ok(parse_memory(&result));
    }

    // STEP 3: Merge with existing memory
    let existing_str = format_memory(existing);
    let new_facts_block = if !new_facts.is_empty() {
        new_facts.iter().map(|f| format!("- {}", f)).collect::<Vec<_>>().join("\n")
    } else {
        "(none)".to_string()
    };
    let new_top_block = if !new_top_of_mind.is_empty() {
        new_top_of_mind.iter().map(|f| format!("- {}", f)).collect::<Vec<_>>().join("\n")
    } else {
        "(none)".to_string()
    };
    let resolved_block = if !resolved_items.is_empty() {
        resolved_items.iter().map(|f| format!("- {}", f)).collect::<Vec<_>>().join("\n")
    } else {
        "(none)".to_string()
    };

    let merge_prompt = format!(
        "Merge the new facts into the existing memory and output the result.\n\nEXISTING MEMORY:\n{}\n\nNEW FACTS TO ADD:\n{}\n\nNEW TOP OF MIND ITEMS:\n{}\n\nRESOLVED (REMOVE FROM TOP OF MIND):\n{}\n\nMERGE RULES:\n- Work context: COMBINE if multiple active projects (list both), REPLACE if same project\n- Personal context: PRESERVE existing, ADD new preferences only\n- Top of mind: Keep max 5 items, remove resolved, add new important ones\n- Brief history: Move OLD brief history to Earlier context, put NEW facts as new Brief history\n- Earlier context: Compress and group by theme\n- Long-term background: Keep all existing, add new traits only if truly new\n\nDEDUPLICATION RULES (CRITICAL):\n- Check ALL sections for duplicate or semantically overlapping facts\n- If a fact appears in both existing AND new: keep the MORE DETAILED version, discard the other\n- If a fact in Brief history overlaps with Earlier context: keep in Brief only if it has NEW information, otherwise discard\n- Remove near-duplicates (same fact phrased differently)\n- Do NOT let the same facts accumulate across multiple paragraphs in Brief history\n\nOutput the complete merged memory starting with \"## Work context\":",
        existing_str, new_facts_block, new_top_block, resolved_block
    );

    let merged = call_llm(cfg, &merge_prompt, 12000)?;
    Ok(parse_memory(&merged))
}

// ---------- CLI ----------

fn get_flag(rest: &[String], long: &str, short: Option<&str>) -> Option<String> {
    let mut flags: Vec<String> = vec![long.to_string()];
    if let Some(s) = short {
        flags.push(s.to_string());
    }
    for flag in flags {
        if let Some(idx) = rest.iter().position(|a| a == &flag) {
            if let Some(v) = rest.get(idx + 1) {
                return Some(v.clone());
            }
        }
        let pref = format!("{}=", flag);
        if let Some(a) = rest.iter().find(|a| a.starts_with(&pref)) {
            return Some(a[pref.len()..].to_string());
        }
    }
    None
}

fn help_text() -> String {
    "Memory Extraction - Extract structured memory from conversations\n\nUSAGE:\n  memrie extract [OPTIONS]\n\nOPTIONS:\n  -m, --memory <file>        Path to AGENTS.md (default: ./AGENTS.md)\n  -c, --conversation <file>  Path to conversation file\n  -t, --text <text>          Raw conversation text\n  -u, --url <url>            URL to fetch conversation from\n  -o, --output <file>        Output file (default: update memory file)\n  --api-key <key>            API key (or OPENAI_API_KEY env)\n  --base-url <url>           API base URL (or OPENAI_BASE_URL env)\n  --model <model>            Model name (or OPENAI_MODEL env)\n  --max-chars <n>            Truncate conversations larger than this (default 50000)\n  -h, --help                 Show this help\n\nEXAMPLES:\n  memrie extract -m ./AGENTS.md -c ./chat.txt\n  memrie extract -m ./AGENTS.md -u https://example.com/chats/xxx\n  OPENAI_BASE_URL=https://api.groq.com/openai/v1 memrie extract -m ./AGENTS.md -c ./chat.txt"
        .to_string()
}

pub fn run(rest: &[String]) {
    if rest.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", help_text());
        return;
    }

    let memory_path = get_flag(rest, "--memory", Some("-m")).unwrap_or_else(|| "./AGENTS.md".to_string());
    let conversation = get_flag(rest, "--conversation", Some("-c"));
    let text = get_flag(rest, "--text", Some("-t"));
    let url = get_flag(rest, "--url", Some("-u"));
    let output = get_flag(rest, "--output", Some("-o"));
    let max_chars: usize = get_flag(rest, "--max-chars", None)
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_CHARS);

    let cfg = ExtractConfig {
        api_key: get_flag(rest, "--api-key", None)
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .unwrap_or_default(),
        base_url: get_flag(rest, "--base-url", None)
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
        model: get_flag(rest, "--model", None)
            .or_else(|| std::env::var("OPENAI_MODEL").ok())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string()),
    };

    // Get conversation from file, URL, or direct text
    let mut conversation_text = String::new();
    if let Some(path) = &conversation {
        conversation_text = fs::read_to_string(path).unwrap_or_default();
    } else if let Some(u) = &url {
        eprintln!("Fetching {}...", u);
        match fetch_url(u) {
            Ok(t) => conversation_text = t,
            Err(e) => {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
    } else if let Some(t) = &text {
        conversation_text = t.clone();
    }

    if conversation_text.is_empty() {
        eprintln!("Error: No conversation provided. Use -c, -t, or -u.");
        std::process::exit(1);
    }

    // Truncate if too large
    if conversation_text.len() > max_chars {
        eprintln!("Truncating conversation from {} to {} chars...", conversation_text.len(), max_chars);
        let keep: String = conversation_text.chars().skip(conversation_text.chars().count() - max_chars).collect();
        conversation_text = format!("[...conversation truncated to last portion...]\n\n{}", keep);
    }

    // Read existing memory if it exists
    let mut existing = MemoryBlock::default();
    if Path::new(&memory_path).exists() {
        let content = fs::read_to_string(&memory_path).unwrap_or_default();
        existing = parse_memory(&content);
    }

    eprintln!("Extracting memory using {}...", cfg.model);
    eprintln!("Endpoint: {}", cfg.base_url);

    // Extract and compress with validation loop (max 3 retries)
    let mut updated: Option<MemoryBlock> = None;
    const MAX_RETRIES: usize = 3;
    for attempt in 1..=MAX_RETRIES {
        let result = match extract_memory(&cfg, &conversation_text, &existing) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        };
        let (valid, missing) = validate_memory(&result);
        if valid {
            eprintln!("Validation passed on attempt {}", attempt);
            updated = Some(result);
            break;
        }
        eprintln!("Validation failed on attempt {}: missing sections: {}", attempt, missing.join(", "));
        if attempt < MAX_RETRIES {
            eprintln!("Retrying...");
        } else {
            eprintln!("Max retries reached. Aborting to prevent memory corruption.");
            eprintln!("The LLM returned malformed output and could not produce valid memory.");
            std::process::exit(1);
        }
    }

    let Some(mut updated_memory) = updated else {
        eprintln!("Error: No memory produced.");
        std::process::exit(1);
    };

    // Enforce hard cap before writing
    updated_memory = enforce_cap(updated_memory);

    let out = format_memory(&updated_memory);
    let tokens = estimate_tokens(&out);
    eprintln!(
        "AGENTS.md: {}/{} tokens ({}/{} chars) - 4-char principle",
        tokens, MAX_TOKENS_MEM, out.len(), MAX_CHARS_MEM
    );

    if tokens > MAX_TOKENS_MEM {
        eprintln!("ERROR: Still over cap after trimming ({} > {}), aborting", tokens, MAX_TOKENS_MEM);
        std::process::exit(1);
    }

    match &output {
        Some(path) => {
            fs::write(path, &out).expect("write output");
            eprintln!("Memory written to {}", path);
        }
        None => {
            fs::write(&memory_path, &out).expect("write memory");
            eprintln!("Memory updated in {}", memory_path);
        }
    }

    println!("{}", out);
}
