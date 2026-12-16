#!/usr/bin/env python3
"""Task 5: xLSTM training loop — next-row token prediction over the
reasoning-task sequences built by build_training_set.py.

Sequence layout: each record is a [128, 128] int matrix of token ids.
Model: sLSTMBlock(n_embd=128) + linear head to the 256-token vocab.
Objective: given rows t..t-1 predict row t's lead token (cross-entropy).
Splits: last 10% of sequences held out as validation (min 1).
Outputs: checkpoints/xlstm_trained.pt + checkpoints/run_meta.json.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "memory_system"))
sys.path.insert(0, str(ROOT / "core" / "xlstm"))

from xlstm_core import sLSTMBlock  # noqa: E402

DATA = ROOT / "memory_system" / "data" / "sequences.jsonl"
CKPT_DIR = ROOT / "checkpoints"
VOCAB = 256
SEQ_LEN = 128
N_EMBD = 128
EPOCHS_DEFAULT = 60
LR = 3e-4


def build_model() -> nn.Module:
    class DianaXLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = sLSTMBlock(n_embd=N_EMBD)
            self.head = nn.Linear(N_EMBD, VOCAB)

        def forward(self, x):
            out = self.block(x)
            if isinstance(out, tuple):
                out = out[0]  # sLSTMBlock returns (output, (h, c))
            return self.head(out)

    return DianaXLSTM()


def load_split(val_file: Path) -> tuple[list[list[list[int]]], list[list[list[int]]]]:
    recs = [json.loads(l) for l in val_file.read_text().strip().splitlines()]
    tokens = [r["tokens"] for r in recs]
    n_val = max(1, int(len(tokens) * 0.10))
    return tokens[:-n_val], tokens[-n_val:]


def evaluate(model: nn.Module, val_file: Path) -> float:
    _, val = load_split(val_file)
    model.eval()
    total, count = 0.0, 0
    lossf = nn.CrossEntropyLoss()
    with torch.no_grad():
        for seq in val:
            x = torch.tensor(seq[:-1], dtype=torch.float32).unsqueeze(0)
            y = torch.tensor([row[0] for row in seq[1:]])
            logits = model(x)[0]
            total += lossf(logits, y).item()
            count += 1
    return total / count


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else EPOCHS_DEFAULT
    torch.manual_seed(42)
    CKPT_DIR.mkdir(exist_ok=True)
    model = build_model()

    _, val = load_split(DATA)
    baseline_val = evaluate(model, DATA)
    print(f"untrained baseline val loss: {baseline_val:.4f}")

    train, _ = load_split(DATA)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    model.train()
    final_epoch_loss = None
    for epoch in range(epochs):
        epoch_loss, n = 0.0, 0
        for seq in train:
            x = torch.tensor(seq[:-1], dtype=torch.float32).unsqueeze(0)
            y = torch.tensor([row[0] for row in seq[1:]])
            logits = model(x)[0]
            loss = lossf(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n += 1
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            final_epoch_loss = epoch_loss / max(n, 1)
            print(f"epoch {epoch+1}/{epochs}: train loss {final_epoch_loss:.4f}")
            tmp = CKPT_DIR / "xlstm_trained.pt.tmp"
            torch.save(model.state_dict(), tmp)
            tmp.replace(CKPT_DIR / "xlstm_trained.pt")

    final_val = evaluate(model, DATA)
    tmp = CKPT_DIR / "xlstm_trained.pt.tmp"
    torch.save(model.state_dict(), tmp)
    tmp.replace(CKPT_DIR / "xlstm_trained.pt")
    meta = {
        "baseline_val_loss": round(baseline_val, 4),
        "final_val_loss": round(final_val, 4),
        "val_split_file": str(DATA),
        "epochs": epochs,
        "train_sequences": len(train),
        "val_sequences": len(val),
        "architecture": {
            "n_embd": N_EMBD,
            "n_hidden": model.block.n_hidden,
            "vocab": VOCAB,
        },
    }
    tmp_meta = CKPT_DIR / "run_meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2))
    tmp_meta.replace(CKPT_DIR / "run_meta.json")
    print(f"final val loss: {final_val:.4f} (baseline {baseline_val:.4f})")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
