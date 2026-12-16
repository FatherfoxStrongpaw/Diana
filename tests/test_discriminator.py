"""Task 4.1 tests: discriminator network + training data (GANN fifth element).

The discriminator is scored against hypergraph ground truth and pairs with
memory_system/generate_corpus.py output (real engine traces in
memory_system/data/sequences.jsonl = REAL; seeded noise = GENERATED).
"""
import sys
import time

import pytest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoning_engine.adversarial.discriminator import (
    CONTEXT_DIM,
    EMBED_DIM,
    Discriminator,
    HypergraphContextExtractor,
    auroc,
    build_training_pairs,
    hash_embed,
)
from reasoning_engine.hypergraph.hypergraph_memory import (
    HyperedgeType,
    HypergraphMemory,
)

CORPUS = ROOT / "memory_system" / "data" / "sequences.jsonl"

requires_corpus = pytest.mark.skipif(
    not CORPUS.exists(), reason="sequences.jsonl not generated — run memory_system/generate_corpus.py"
)


def _small_hypergraph():
    hg = HypergraphMemory()
    hg.add_node("bayesian", "bayesian inference engine node")
    hg.add_node("genetic", "genetic algorithm engine node")
    hg.add_node("fuzzy", "fuzzy logic engine node")
    hg.add_hyperedge("e1", ["bayesian", "genetic"], HyperedgeType.ASSOCIATIVE, weight=0.8)
    hg.add_hyperedge("e2", ["bayesian", "fuzzy"], HyperedgeType.CAUSAL, weight=0.5)
    hg.add_hyperedge("e3", ["genetic"], HyperedgeType.SEMANTIC, weight=1.0)
    return hg


class TestDiscriminatorNetwork:
    def test_forward_shape_and_score_range(self):
        torch.manual_seed(7)
        disc = Discriminator()
        emb = torch.randn(4, EMBED_DIM)
        ctx = torch.rand(4, CONTEXT_DIM)
        logits = disc(emb, ctx)
        assert logits.shape == (4,)
        scores = disc.score(emb, ctx)
        assert scores.shape == (4,)
        assert ((scores >= 0.0) & (scores <= 1.0)).all()

    def test_mlp_is_two_to_three_layers(self):
        disc = Discriminator()
        linears = [m for m in disc.net if isinstance(m, torch.nn.Linear)]
        assert 2 <= len(linears) <= 3


class TestContextFeatures:
    def test_fixed_dim_finite(self):
        ext = HypergraphContextExtractor(_small_hypergraph())
        f = ext.features_for("bayesian")
        assert f.shape == (CONTEXT_DIM,)
        assert torch.isfinite(f).all()

    def test_features_vary_with_graph(self):
        ext = HypergraphContextExtractor(_small_hypergraph())
        f_bayes = ext.features_for("bayesian")   # 2 edges, 2 types
        f_genetic = ext.features_for("genetic")  # 2 edges, 2 types
        f_fuzzy = ext.features_for("fuzzy")      # 1 edge
        assert not torch.allclose(f_bayes, f_fuzzy)
        assert not torch.allclose(f_bayes, f_genetic)

    def test_unknown_node_is_zero_vector(self):
        ext = HypergraphContextExtractor(_small_hypergraph())
        f = ext.features_for("no-such-node")
        assert f.abs().sum() == 0.0


class TestTrainingPairs:
    @requires_corpus
    def test_builds_labeled_pairs_from_corpus(self):
        pairs = build_training_pairs(CORPUS, n_real=60, seed=42)
        emb, ctx, labels, violated = pairs
        assert emb.shape[0] == ctx.shape[0] == labels.shape[0] == violated.shape[0]
        assert emb.shape[1] == EMBED_DIM and ctx.shape[1] == CONTEXT_DIM
        # both classes present, more real than noise
        assert (labels == 1).sum() >= (labels == 0).sum() > 0
        # fixed seed -> reproducible
        emb2 = build_training_pairs(CORPUS, n_real=60, seed=42)[0]
        assert torch.equal(emb, emb2)

    @requires_corpus
    def test_real_samples_embed_corpus_tokens(self):
        pairs = build_training_pairs(CORPUS, n_real=5, seed=42)
        emb = pairs[0][:5]
        # deterministic token-hash embedding: unit-norm, nonzero
        norms = emb.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(5), atol=1e-5)
        assert (emb.abs().sum(dim=-1) > 0).all()


class TestTraining:
    @requires_corpus
    def test_auroc_above_threshold_on_fixed_seed(self):
        torch.manual_seed(42)
        pairs = build_training_pairs(CORPUS, n_real=120, seed=42)
        from reasoning_engine.adversarial.train_discriminator import train

        disc = Discriminator()
        t0 = time.time()
        disc, history = train(disc, pairs, epochs=40, seed=42)
        wall = time.time() - t0
        assert wall < 60.0, f"training took {wall:.1f}s (budget 60s)"
        emb, ctx, labels, _ = pairs
        with torch.no_grad():
            scores = disc.score(emb, ctx).numpy()
        assert auroc(scores, labels.numpy()) > 0.8

    @requires_corpus
    def test_hard_penalty_suppresses_violating_proposals(self):
        """Hypergraph-constraint-violating proposals must score LOW after
        training with the hard penalty term."""
        torch.manual_seed(42)
        from reasoning_engine.adversarial.train_discriminator import train

        pairs = build_training_pairs(CORPUS, n_real=120, seed=42)
        emb, ctx, labels, violated = pairs
        disc, _ = train(Discriminator(), pairs, epochs=40, seed=42)
        with torch.no_grad():
            viol_scores = disc.score(emb[violated == 1], ctx[violated == 1])
        # violating proposals are pushed toward rejection, hard
        assert viol_scores.mean() < 0.2

    def test_loss_includes_hard_penalty_term(self):
        import inspect
        from reasoning_engine.adversarial import train_discriminator as td

        src = inspect.getsource(td.train)
        assert "penalty" in src
        assert "violated" in src


class TestCommittedCheckpoint:
    """External audit round three: the committed discriminator.pt was only
    ever exercised through the orchestrator's silent-degrade path (load
    failure -> None + logger.warning). Load it directly so a broken or
    drifted artifact fails loudly here instead of silently vanishing."""

    def test_committed_checkpoint_loads_strict(self):
        ckpt = ROOT / "reasoning_engine" / "adversarial" / "discriminator.pt"
        if not ckpt.exists():
            pytest.skip("discriminator.pt not committed/built")
        disc = Discriminator()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        disc.load_state_dict(state)  # strict=True: shape drift fails loudly
        disc.eval()
        torch.manual_seed(7)
        emb = torch.randn(2, EMBED_DIM)
        ctx = torch.rand(2, CONTEXT_DIM)
        scores = disc.score(emb, ctx)
        assert ((scores >= 0.0) & (scores <= 1.0)).all()
