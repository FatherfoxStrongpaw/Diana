"""Discriminator network — the GANN fifth element (Task 4.1).

A small MLP scored against hypergraph ground truth. Input = candidate
embedding + hypergraph-context features; output = realism/consistency score
in [0, 1]. Pairs with memory_system/generate_corpus.py output: real engine
traces (sequences.jsonl) are the REAL class; seeded noise vectors are the
GENERATED class.

Design notes:
- Embedding uses the SAME deterministic token-hash scheme as
  xLSTMMemory.embed_text (root fix 2026-11-25) so discriminator inputs live
  in the same vector space as hypergraph node embeddings. Reimplemented
  locally as hash_embed() because instantiating a full xLSTMMemory just to
  hash tokens would load the network for no reason; the scheme is pinned by
  test_real_samples_embed_corpus_tokens norms + a docstring cross-reference.
- Context features (HypergraphContextExtractor) summarize a candidate's
  position in the hypergraph: edge count, weights, strength, edge-type mix.
  Zero vector for unknown nodes — the discriminator learns "no grounding"
  as a weak-realism signal on its own.
- The hard penalty for hypergraph-constraint-violating proposals lives in
  train_discriminator.train() (loss side), not here.
"""

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from reasoning_engine.hypergraph.hypergraph_memory import HyperedgeType

EMBED_DIM = 128
CONTEXT_DIM = 8


def hash_embed(tokens: List, dim: int = EMBED_DIM) -> torch.Tensor:
    """Deterministic token-hash bag embedding (same scheme as
    xLSTMMemory.embed_text: md5(token)[:8] mod dim, L2-normalized).

    Accepts an iterable of tokens (ints from the corpus token stream or
    strings); empty input yields the zero vector.
    """
    vec = torch.zeros(dim)
    for tok in (tokens or []):
        s = str(tok).lower()
        h = int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
        vec[h % dim] += 1.0
    norm = vec.norm()
    if norm > 0:
        vec = vec / norm
    return vec


class HypergraphContextExtractor:
    """Fixed-length context features for a node in a HypergraphMemory.

    Feature layout (CONTEXT_DIM=8):
      [0] hyperedge count
      [1] mean edge weight
      [2] mean edge strength
      [3] fraction CAUSAL edges
      [4] fraction ASSOCIATIVE edges
      [5] fraction SEMANTIC edges
      [6] fraction HIERARCHICAL+TEMPORAL edges
      [7] node access count (log1p-scaled)
    """

    def __init__(self, hypergraph):
        self.hg = hypergraph

    def features_for(self, node_id: str) -> torch.Tensor:
        feats = torch.zeros(CONTEXT_DIM)
        node = self.hg.get_node(node_id) if self.hg is not None else None
        if node is None:
            return feats
        edges = []
        for eid in sorted(node.hyperedges):
            e = self.hg.get_hyperedge(eid)
            if e is not None:
                edges.append(e)
        if edges:
            n = len(edges)
            feats[0] = float(n)
            feats[1] = float(sum(e.weight for e in edges) / n)
            strengths = [getattr(e, "strength", 1.0) for e in edges]
            feats[2] = float(sum(strengths) / n)
            def frac(t):
                return sum(1 for e in edges if e.edge_type == t) / n
            feats[3] = frac(HyperedgeType.CAUSAL)
            feats[4] = frac(HyperedgeType.ASSOCIATIVE)
            feats[5] = frac(HyperedgeType.SEMANTIC)
            feats[6] = frac(HyperedgeType.HIERARCHICAL) + frac(HyperedgeType.TEMPORAL)
        import math
        feats[7] = math.log1p(getattr(node, "access_count", 0) or 0)
        return feats


def auroc(scores, labels) -> float:
    """Rank-based AUROC (Mann-Whitney U), no sklearn dependency."""
    import numpy as np

    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUROC needs both classes present")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt) / (len(pos) * len(neg))


class Discriminator(nn.Module):
    """2-hidden-layer MLP: (embedding || context) -> realism logit."""

    def __init__(self, embedding_dim: int = EMBED_DIM,
                 context_dim: int = CONTEXT_DIM, hidden_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.context_dim = context_dim
        self.net = nn.Sequential(
            nn.Linear(embedding_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, embedding: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Returns raw logits, shape [batch]."""
        x = torch.cat([embedding, context], dim=-1)
        return self.net(x).squeeze(-1)

    def score(self, embedding: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Realism/consistency score in [0, 1], shape [batch]."""
        return torch.sigmoid(self.forward(embedding, context))


def build_training_pairs(corpus_path, n_real: int = 200, seed: int = 42,
                         hypergraph=None, n_noise: Optional[int] = None,
                         n_violated: Optional[int] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (embeddings, contexts, labels, violated) from generate_corpus output.

    REAL (label 1): embeddings of real engine-trace token streams from
    sequences.jsonl, grounded in hypergraph context when a hypergraph is given.
    GENERATED (label 0): seeded gaussian noise vectors (no grounding).
    VIOLATED (label 0, violated=1): noise flagged as hypergraph-constraint-
    violating — the train loop applies the hard penalty to these.

    Seeded => fully reproducible.
    """
    import random

    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)

    corpus_path = Path(corpus_path)
    real_tokens: List[List[int]] = []
    with corpus_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            toks = rec.get("tokens") or []
            flat = toks[0] if toks and isinstance(toks[0], list) else toks
            if flat:
                real_tokens.append(flat)
            if len(real_tokens) >= n_real:
                break
    if len(real_tokens) < n_real:
        raise ValueError(
            f"corpus has {len(real_tokens)} usable records, need {n_real}")

    if n_noise is None:
        n_noise = n_real // 2
    if n_violated is None:
        n_violated = max(8, n_real // 6)

    extractor = HypergraphContextExtractor(hypergraph)
    known_nodes = sorted(hypergraph.nodes.keys()) if hypergraph else []

    embs, ctxs, labels, violated = [], [], [], []

    # real traces: token-hash embedding + real hypergraph context
    for i, toks in enumerate(real_tokens):
        embs.append(hash_embed(toks))
        node_id = known_nodes[i % len(known_nodes)] if known_nodes else None
        ctxs.append(extractor.features_for(node_id) if node_id else torch.zeros(CONTEXT_DIM))
        labels.append(1.0)
        violated.append(0.0)

    # noise vectors: no grounding, no violation flag
    for _ in range(n_noise):
        embs.append(torch.randn(EMBED_DIM, generator=g))
        ctxs.append(torch.zeros(CONTEXT_DIM))
        labels.append(0.0)
        violated.append(0.0)

    # constraint-violating proposals: noise WITH hypergraph context present
    # (looks grounded, violates constraints) — hard-penalty class
    for _ in range(n_violated):
        embs.append(torch.randn(EMBED_DIM, generator=g))
        node_id = known_nodes[rng.randrange(len(known_nodes))] if known_nodes else None
        ctxs.append(extractor.features_for(node_id) if node_id else torch.zeros(CONTEXT_DIM))
        labels.append(0.0)
        violated.append(1.0)

    return (torch.stack(embs), torch.stack(ctxs),
            torch.tensor(labels), torch.tensor(violated))
