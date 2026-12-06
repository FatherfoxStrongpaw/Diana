#!/usr/bin/env python3
"""Task 4: Build the xLSTM training dataset from Diana v3 memory-state pickles.

Reads memory/state_*.pkl (stdlib pickle format), extracts each reasoning-task
I/O record, and encodes it to a fixed-length token-id sequence of shape
[seq, 128] (deterministic content hashing — no learned embedding yet).
Output: memory_system/data/sequences.jsonl, one JSON line per sequence:
    {"id": ..., "module": ..., "tokens": [[...128 ints...], ...]}
"""

import json
import pickle
import re
import sys
from pathlib import Path

SEQ_LEN = 128
VOCAB = 256  # token-id space before projection

MODULE_CODES = {"bayesian": 0, "genetic": 1, "fuzzy": 2, "monte_carlo": 3}


def _tokenize(text: str) -> list[int]:
    """Deterministic byte-ish tokenizer: case-fold, split, hash words into VOCAB."""
    ids = []
    for word in re.findall(r"\w+", text.lower()):
        ids.append(hash(word) % VOCAB)  # PYTHONHASHSEED not stable — use own hash
    return ids


def _stable_hash(s: str) -> int:
    h = 5381
    for ch in s:
        h = ((h * 33) + ord(ch)) & 0xFFFFFFFF
    return h


def tokenize(text: str) -> list[int]:
    ids = []
    for word in re.findall(r"\w+", text.lower()):
        ids.append(_stable_hash(word) % VOCAB)
    return ids


def record_to_sequence(rec: dict, seq_len: int = SEQ_LEN) -> list[list[int]]:
    """Encode one memory-state record to a [seq_len, 128] token matrix.

    Fields are laid out in fixed slots so the model can learn structure:
    4 x module one-hot code rows, then input tokens, output tokens, params.
    """
    vecs: list[list[int]] = []
    module = str(rec.get("module", "unknown"))
    code = MODULE_CODES.get(module, 4)

    # slot 1: module identity (one row, repeated code)
    row = [code] + [0] * 127
    vecs.append(row)
    # slot 2: module name tokens
    for t in tokenize(module)[:4]:
        vecs.append([t] * 2 + [0] * 126)
    # slots 3..: input record tokens
    for t in tokenize(str(rec.get("input_data", "")))[:40]:
        vecs.append([t] * 3 + [0] * 125)
    for t in tokenize(str(rec.get("output_data", "")))[:40]:
        vecs.append([t] * 4 + [0] * 124)
    for t in tokenize(str(rec.get("operation", "")))[:10]:
        vecs.append([t] * 5 + [0] * 123)
    for t in tokenize(str(rec.get("timestamp", "")))[:10]:
        vecs.append([t] * 6 + [0] * 122)

    # pad/truncate to seq_len rows of width 128
    while len(vecs) < seq_len:
        vecs.append([0] * 128)
    vecs = [v[:128] for v in vecs[:seq_len]]
    return vecs


def load_records(memory_dir: Path) -> list[dict]:
    recs = []
    for p in sorted(memory_dir.glob("state_*.pkl")):
        try:
            recs.append(pickle.load(open(p, "rb")))
        except Exception as e:
            print(f"skip {p.name}: {e}", file=sys.stderr)
    return recs


def build(memory_dir: Path, out_path: Path) -> int:
    recs = load_records(memory_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for i, rec in enumerate(recs):
            seq = record_to_sequence(rec)
            f.write(json.dumps({
                "id": i,
                "module": str(rec.get("module", "unknown")),
                "tokens": seq,
            }) + "\n")
    return len(recs)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    n = build(root / "memory", root / "memory_system" / "data" / "sequences.jsonl")
    print(f"sequences written: {n}")
