// 4-char principle: 1 token ~ 4 chars

pub const MAX_TOKENS_MEM: usize = 3000;
pub const MAX_CHARS_MEM: usize = MAX_TOKENS_MEM * 4;

pub fn estimate_tokens(text: &str) -> usize {
    (text.chars().count() + 3) / 4
}
