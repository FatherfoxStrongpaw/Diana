"""TDD test for Task 5: trained weights must beat the untrained baseline."""

import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "checkpoints" / "xlstm_trained.pt"
META = ROOT / "checkpoints" / "run_meta.json"

# Hoisted (external audit round three): both test functions need
# memory_system on sys.path — insert once, not per test invocation.
import sys

sys.path.insert(0, str(ROOT / "memory_system"))

requires_training = pytest.mark.skipif(
    not (META.exists() and CHECKPOINT.exists()),
    reason="trained weights not built — run memory_system/train_xlstm.py",
)


@requires_training
def test_trained_weights_improve_val_loss():
    assert META.exists(), "run_meta.json missing — run train_xlstm.py first"
    meta = json.loads(META.read_text())
    assert CHECKPOINT.exists(), "xlstm_trained.pt missing — run train_xlstm.py first"
    baseline = meta["baseline_val_loss"]
    final = meta["final_val_loss"]

    # Independent recomputation from the saved checkpoint (same eval fn, fresh load)
    from train_xlstm import build_model, evaluate

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(state)
    model.eval()

    val_path = Path(meta["val_split_file"])
    assert val_path.exists(), "validation split file missing"
    recomputed = evaluate(model, val_path)

    assert final < baseline, (
        f"final val loss {final:.4f} not better than untrained baseline {baseline:.4f}"
    )
    assert recomputed < baseline, (
        f"recomputed val loss {recomputed:.4f} not better than baseline {baseline:.4f}"
    )


@requires_training
def test_meta_records_architecture():
    """run_meta.json must record the model architecture, and it must match
    what build_model() produces now (external review round-two amendment)."""
    meta = json.loads(META.read_text())
    arch = meta.get("architecture")
    if arch is None:
        pytest.skip("legacy run_meta.json without architecture — retrain to upgrade")

    from train_xlstm import N_EMBD, VOCAB, build_model

    model = build_model()
    for key in ("n_embd", "n_hidden", "vocab"):
        assert key in arch, f"run_meta.json architecture missing key {key!r}"

    assert arch["n_embd"] == N_EMBD, (
        f"checkpoint n_embd {arch['n_embd']} != current build_model N_EMBD {N_EMBD}"
    )
    assert arch["n_hidden"] == model.block.n_hidden, (
        f"checkpoint n_hidden {arch['n_hidden']} != current build_model "
        f"n_hidden {model.block.n_hidden}"
    )
    assert arch["vocab"] == VOCAB, (
        f"checkpoint vocab {arch['vocab']} != current build_model VOCAB {VOCAB}"
    )

    # strict=True is the real fail-fast; the recorded dims just make the
    # failure readable and catch drift before the load attempt.
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(state)
    model.eval()
