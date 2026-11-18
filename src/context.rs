// Port of src/contextBuilder.ts: budget-based context packing

use serde::{Deserialize, Serialize};
use crate::tokens::estimate_tokens;

#[derive(Debug, Clone, Deserialize, Default)]
pub struct BudgetOverride {
    #[serde(default)] pub total: Option<usize>,
    #[serde(default)] pub system: Option<usize>,
    #[serde(default)] pub tools: Option<usize>,
    #[serde(default)] pub memory: Option<usize>,
    #[serde(default)] pub docs: Option<usize>,
    #[serde(default)] pub history: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub total: usize,
    pub system: usize,
    pub tools: usize,
    pub memory: usize,
    pub docs: usize,
    pub history: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Budget { total: 8000, system: 500, tools: 1500, memory: 3000, docs: 2400, history: 600 }
    }
}

impl Budget {
    fn resolve(o: Option<&BudgetOverride>) -> Budget {
        let d = Budget::default();
        match o {
            None => d,
            Some(o) => Budget {
                total: o.total.unwrap_or(d.total),
                system: o.system.unwrap_or(d.system),
                tools: o.tools.unwrap_or(d.tools),
                memory: o.memory.unwrap_or(d.memory),
                docs: o.docs.unwrap_or(d.docs),
                history: o.history.unwrap_or(d.history),
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Doc {
    pub content: String,
    pub source: String,
    pub score: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct BuildInput {
    pub query: String,
    #[serde(default)] pub memory: Option<String>,
    #[serde(default)] pub docs: Vec<Doc>,
    #[serde(default)] pub tools: Vec<ToolDef>,
    #[serde(default)] pub history: Vec<String>,
    #[serde(default)] pub budget: Option<BudgetOverride>,
}

#[derive(Debug, Serialize)]
pub struct Trimmed {
    pub docs: usize,
    pub history: usize,
    #[serde(rename = "memoryTrimmed")]
    pub memory_trimmed: bool,
}

#[derive(Debug, Serialize)]
pub struct ContextPacket {
    pub prompt: String,
    #[serde(rename = "tokensUsed")]
    pub tokens_used: usize,
    #[serde(rename = "tokensBudget")]
    pub tokens_budget: usize,
    pub trimmed: Trimmed,
    pub trace: Vec<String>,
}

fn fit_text(text: &str, budget_tokens: usize) -> String {
    let tokens = estimate_tokens(text);
    if tokens <= budget_tokens {
        return text.to_string();
    }
    let max_chars = budget_tokens * 4;
    let head: String = text.chars().take(max_chars).collect();
    format!("{}\n[...trimmed to fit budget...]", head)
}

pub fn build_context(input: &BuildInput) -> ContextPacket {
    let b = Budget::resolve(input.budget.as_ref());
    let mut trace: Vec<String> = Vec::new();
    let mut trimmed_docs: usize = 0;
    let mut trimmed_history: usize = 0;
    let mut memory_trimmed = false;

    // Tools block
    let mut tools_block = String::new();
    if !input.tools.is_empty() {
        let raw = input
            .tools
            .iter()
            .map(|t| format!("- {}: {}", t.name, t.description))
            .collect::<Vec<_>>()
            .join("\n");
        let fitted = fit_text(&raw, b.tools);
        if fitted != raw {
            trace.push("tools trimmed".to_string());
        }
        tools_block = fitted;
    }

    // Memory block with hard cap enforced
    let mut memory_block = input.memory.clone().unwrap_or_default();
    if !memory_block.is_empty() {
        let mem_tokens = estimate_tokens(&memory_block);
        if mem_tokens > b.memory {
            memory_block = fit_text(&memory_block, b.memory);
            memory_trimmed = true;
            trace.push(format!("memory trimmed {} -> {} tokens", mem_tokens, b.memory));
        }
    }

    // Docs sorted by score, packed until budget fills
    let mut docs_block = String::new();
    if !input.docs.is_empty() {
        let mut sorted = input.docs.clone();
        sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut used: usize = 0;
        let mut picked: Vec<&Doc> = Vec::new();
        for d in &sorted {
            let t = estimate_tokens(&d.content);
            if used + t <= b.docs {
                picked.push(d);
                used += t;
            } else {
                trimmed_docs += 1;
            }
        }
        docs_block = picked
            .iter()
            .map(|d| format!("Source: {}\n{}", d.source, d.content))
            .collect::<Vec<_>>()
            .join("\n\n---\n\n");
        if trimmed_docs > 0 {
            trace.push(format!("docs: {} kept, {} dropped over budget", picked.len(), trimmed_docs));
        }
    }

    // History packed from most recent backwards
    let mut history_block = String::new();
    if !input.history.is_empty() {
        let mut used: usize = 0;
        let mut picked: Vec<String> = Vec::new();
        for msg in input.history.iter().rev() {
            let t = estimate_tokens(msg);
            if used + t <= b.history {
                picked.insert(0, msg.clone());
                used += t;
            } else {
                trimmed_history += 1;
            }
        }
        history_block = picked.join("\n");
        if trimmed_history > 0 {
            trace.push(format!("history: {} kept, {} dropped", picked.len(), trimmed_history));
        }
    }

    let mut parts: Vec<String> = Vec::new();
    if !memory_block.is_empty() {
        parts.push(format!("## Memory\n{}", memory_block));
    }
    if !docs_block.is_empty() {
        parts.push(format!("## Retrieved Docs\n{}", docs_block));
    }
    if !tools_block.is_empty() {
        parts.push(format!("## Available Tools\n{}", tools_block));
    }
    if !history_block.is_empty() {
        parts.push(format!("## Conversation History\n{}", history_block));
    }
    parts.push(format!("## Current Query\n{}", input.query));

    let prompt = parts.join("\n\n");
    let tokens_used = estimate_tokens(&prompt);
    trace.push(format!("prompt {}/{} tokens", tokens_used, b.total));

    ContextPacket {
        prompt,
        tokens_used,
        tokens_budget: b.total,
        trimmed: Trimmed { docs: trimmed_docs, history: trimmed_history, memory_trimmed },
        trace,
    }
}
