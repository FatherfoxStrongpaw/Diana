"""TDD test for Task 5: trained weights must beat the untrained baseline."""

import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "checkpoints" / "xlstm_trained.pt"
META = ROOT / "checkpoints" / "run_meta.json"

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
    import sys
    sys.path.insert(0, str(ROOT / "memory_system"))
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
