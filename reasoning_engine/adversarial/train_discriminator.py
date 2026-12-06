"""Offline burst trainer for the discriminator (Task 4.1).

Trains on real-vs-generated pairs from generate_corpus output. Loss =
BCE + HARD PENALTY term for accepting hypergraph-constraint-violating
proposals: violated samples are pushed toward score 0 with a weight far
above the BCE signal, so "looks grounded but breaks constraints" is never
an acceptable verdict.

Run: python reasoning_engine/adversarial/train_discriminator.py [--epochs N]
Trains in seconds on CPU (budget: <= 60s wall on the 5060 Ti box), prints
final AUROC + wall time, saves the checkpoint next to this file.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoning_engine.adversarial.discriminator import (  # noqa: E402
    Discriminator,
    auroc,
    build_training_pairs,
)
from reasoning_engine.hypergraph.hypergraph_memory import (  # noqa: E402
    HyperedgeType,
    HypergraphMemory,
)

CORPUS = ROOT / "memory_system" / "data" / "sequences.jsonl"
CHECKPOINT = Path(__file__).resolve().parent / "discriminator.pt"


def _corpus_hypergraph() -> HypergraphMemory:
    """Small hypergraph grounded in the corpus module vocabulary, so context
    features reflect real engine-trace structure (not synthetic filler)."""
    hg = HypergraphMemory()
    modules = ["bayesian", "genetic", "fuzzy", "monte_carlo"]
    for m in modules:
        hg.add_node(m, f"{m} reasoning engine")
    hg.add_hyperedge("h1", ["bayesian", "monte_carlo"], HyperedgeType.ASSOCIATIVE, weight=0.7)
    hg.add_hyperedge("h2", ["genetic", "bayesian"], HyperedgeType.CAUSAL, weight=0.6)
    hg.add_hyperedge("h3", ["fuzzy", "monte_carlo"], HyperedgeType.SEMANTIC, weight=0.9)
    hg.add_hyperedge("h4", ["genetic"], HyperedgeType.HIERARCHICAL, weight=1.0)
    return hg


def train(discriminator: Discriminator, pairs, epochs: int = 40,
          lr: float = 1e-3, hard_penalty_weight: float = 10.0, seed: int = 42,
          verbose: bool = False):
    """Burst-train `discriminator` on (emb, ctx, labels, violated) pairs.

    Hard penalty: mean sigmoid score on violated samples, weighted by
    hard_penalty_weight, added to the BCE loss. Violating proposals are
    driven to score ~0 REGARDLESS of how grounded their context looks.
    """
    torch.manual_seed(seed)
    emb, ctx, labels, violated = pairs
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(discriminator.parameters(), lr=lr)
    viol_mask = violated == 1.0
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        logits = discriminator(emb, ctx)
        loss = bce(logits, labels)
        if viol_mask.any():
            accepted = torch.sigmoid(logits[viol_mask])
            hard_penalty = accepted.mean()
            loss = loss + hard_penalty_weight * hard_penalty
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  loss {float(loss):.4f}")
    return discriminator, history


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    args = ap.parse_args()

    torch.manual_seed(42)
    t0 = time.time()
    pairs = build_training_pairs(args.corpus, n_real=args.n_real, seed=42,
                                 hypergraph=_corpus_hypergraph())
    disc = Discriminator()
    disc, history = train(disc, pairs, epochs=args.epochs, seed=42, verbose=True)
    emb, ctx, labels, _ = pairs
    with torch.no_grad():
        scores = disc.score(emb, ctx).numpy()
    auc = auroc(scores, labels.numpy())
    wall = time.time() - t0

    torch.save({"state_dict": disc.state_dict(),
                "embedding_dim": disc.embedding_dim,
                "context_dim": disc.context_dim}, args.checkpoint)

    print(f"AUROC {auc:.4f}  wall {wall:.1f}s  pairs {len(labels)} "
          f"(real {(labels == 1).sum().item()}, noise/violated {(labels == 0).sum().item()})")
    print(f"checkpoint: {args.checkpoint}")
    if auc <= 0.8:
        print("FAIL: AUROC <= 0.8", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
