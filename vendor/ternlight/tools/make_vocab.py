#!/usr/bin/env python3
"""Generate assets/vocab.bin from assets/tokenizer.json.

Compact WordPiece vocab replacing the HuggingFace tokenizers runtime
(which cost ~8.5MB RSS to parse tokenizer.json into hash maps).
Format (little-endian):
  u32 count
  u32 offsets[count+1]   byte offsets into blob, in token-id order
  u16 sorted[count]      token ids sorted by token bytes (binary search)
  blob                   concatenated token strings, id order
"""
import json, struct, sys

src = json.load(open("assets/tokenizer.json"))
vocab = src["model"]["vocab"]
tokens = [None] * len(vocab)
for tok, idx in vocab.items():
    tokens[idx] = tok
assert all(t is not None for t in tokens)
blob = b""
offsets = []
for tok in tokens:
    offsets.append(len(blob))
    blob += tok.encode("utf-8")
offsets.append(len(blob))
sorted_ids = sorted(range(len(tokens)), key=lambda i: tokens[i].encode("utf-8"))
out = struct.pack("<I", len(tokens))
out += struct.pack("<%dI" % len(offsets), *offsets)
out += struct.pack("<%dH" % len(sorted_ids), *sorted_ids)
out += blob
open("assets/vocab.bin", "wb").write(out)
print(f"vocab.bin {len(out)} bytes, {len(tokens)} tokens, blob {len(blob)}")
