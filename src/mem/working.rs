// Working memory: current turn, lives in RAM, never persisted

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Turn {
    pub role: String, // "user" | "assistant" | "tool"
    pub content: String,
    pub at: String,
}

pub struct WorkingMemory {
    turns: Vec<Turn>,
    max_tokens: usize,
}

impl WorkingMemory {
    pub fn new(max_tokens: usize) -> Self {
        WorkingMemory { turns: Vec::new(), max_tokens }
    }

    fn tokens(text: &str) -> usize {
        crate::tokens::estimate_tokens(text)
    }

    pub fn add(&mut self, role: &str, content: &str) {
        self.turns.push(Turn {
            role: role.to_string(),
            content: content.to_string(),
            at: crate::util::now_iso(),
        });
        self.evict_if_needed();
    }

    fn evict_if_needed(&mut self) {
        let mut total: usize = self.turns.iter().map(|t| Self::tokens(&t.content)).sum();
        while total > self.max_tokens && self.turns.len() > 1 {
            let removed = self.turns.remove(0);
            total -= Self::tokens(&removed.content);
        }
    }

    pub fn all(&self) -> Vec<Turn> {
        self.turns.clone()
    }

    pub fn clear(&mut self) {
        self.turns.clear();
    }

    pub fn to_prompt(&self) -> String {
        self.turns
            .iter()
            .map(|t| format!("{}: {}", t.role, t.content))
            .collect::<Vec<_>>()
            .join("\n")
    }
}
