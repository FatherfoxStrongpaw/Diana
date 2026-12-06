import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "memory_system" / "data" / "sequences.jsonl"

requires_data = pytest.mark.skipif(
    not DATA.exists(), reason="sequences.jsonl not generated — run memory_system/build_training_set.py"
)


@requires_data
def test_sequences_file_exists_and_nonempty():
    assert DATA.exists(), "sequences.jsonl not built — run build_training_set.py"
    lines = DATA.read_text().strip().splitlines()
    assert len(lines) > 0, "sequences.jsonl is empty"


@requires_data
def test_sequences_shapes_validate():
    for line in DATA.read_text().strip().splitlines():
        rec = json.loads(line)
        assert "tokens" in rec and "id" in rec and "module" in rec
        tokens = rec["tokens"]
        assert len(tokens) == 128, f"expected 128 rows, got {len(tokens)}"
        for row in tokens:
            assert len(row) == 128
            assert all(isinstance(v, int) for v in row)
