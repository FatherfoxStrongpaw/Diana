"""TDD test for the quartet corpus generator (training data at scale)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "memory_system" / "data" / "sequences.jsonl"

requires_corpus = pytest.mark.skipif(
    not GEN.exists(), reason="sequences.jsonl not generated — run memory_system/generate_corpus.py"
)


@requires_corpus
def test_corpus_exists_with_target_count():
    assert GEN.exists(), "sequences.jsonl missing — run generate_corpus.py"
    lines = GEN.read_text().strip().splitlines()
    assert len(lines) >= 800, f"corpus too thin: {len(lines)} sequences (target >= 800)"


@requires_corpus
def test_corpus_covers_all_four_engines():
    modules = [json.loads(l)["module"] for l in GEN.read_text().strip().splitlines()]
    for m in ("bayesian", "genetic", "fuzzy", "monte_carlo"):
        assert modules.count(m) >= 100, f"module {m} underrepresented: {modules.count(m)}"


@requires_corpus
def test_corpus_records_are_valid_and_varied():
    outputs = set()
    for line in GEN.read_text().strip().splitlines():
        rec = json.loads(line)
        assert set(rec) >= {"id", "module", "tokens", "result_summary"}
        tokens = rec["tokens"]
        assert len(tokens) == 128 and all(len(r) == 128 for r in tokens)
        outputs.add(rec["result_summary"])
    # genuine task diversity: not the same result string over and over
    assert len(outputs) >= 100, f"results barely vary: {len(outputs)} distinct"
