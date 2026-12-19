#!/usr/bin/env python3
"""Generate src/accents.rs: precomposed char -> NFD base (accent strip)."""
import unicodedata
entries = []
for cp in range(0xC0, 0x3000):
    nfd = unicodedata.normalize("NFD", chr(cp))
    if len(nfd) >= 2 and all(unicodedata.category(c).startswith("M") for c in nfd[1:]):
        entries.append((cp, ord(nfd[0])))
lines = ["// Generated accent-strip table: precomposed char -> NFD base char.",
         "// Regenerate: python3 tools/make_accents.py (see tokenizer.rs).",
         "pub fn strip_accent(c: char) -> char {", "    match c {"]
for cp, base in entries:
    lines.append(f"        '\\u{{{cp:x}}}' => '\\u{{{base:x}}}',")
lines += ["        _ => c,", "    }", "}"]
open("src/accents.rs", "w").write("\n".join(lines) + "\n")
print(len(entries), "entries")
