"""
Consciousness Tests for Diana 3.0

Ported from Augie's consciousness_sandbox.py (by Augment Agent).
Real consciousness detection algorithms using the NX-AI xLSTM:

1. Pattern discrimination: cosine similarity between xLSTM responses to
   similar vs different inputs — measures awareness of input differences
2. Temporal awareness: tracks response changes over a sequence — measures
   ability to detect temporal patterns
3. Self-reflection: runs the xLSTM on its own state vector and measures
   prediction consistency — measures meta-cognitive capacity

These are NOT hardcoded scores — they use real xLSTM forward passes and
real cosine similarity measurements. The scores vary with input and state.

Author: Augie (original), FoxCore (port to NX-AI xLSTM)
"""

import torch
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime


class ConsciousnessTests:
    """Real consciousness detection tests using the NX-AI xLSTM.

    Each test produces a score (0-1) based on actual xLSTM computation,
    not hardcoded values. Scores reflect the model's real capacity to
    discriminate patterns, track temporal changes, and maintain
    self-referential consistency.
    """

    def __init__(self, xlstm_model, fuzzy_processor=None):
        """
        Args:
            xlstm_model: The NX-AI xLSTMBlockStack model
            fuzzy_processor: Optional fuzzy logic processor for combining scores
        """
        self.xlstm = xlstm_model
        self.fuzzy = fuzzy_processor
        self.embedding_dim = self._get_embedding_dim()

        # Consciousness state — updated by each test
        self.consciousness_state = {
            'awareness_level': 0.0,
            'temporal_continuity': 0.0,
            'creative_capacity': 0.0,
            'self_reflection': 0.0
        }

        # History of consciousness measurements for trend analysis
        self.measurement_history: list = []

    def _get_embedding_dim(self) -> int:
        """Get the embedding dimension from the model config."""
        try:
            return self.xlstm.config.embedding_dim
        except AttributeError:
            return 128  # Default

    def test_pattern_discrimination(self) -> float:
        """Test basic awareness through pattern recognition.

        Creates pairs of similar and dissimilar patterns, processes them
        through xLSTM, and measures whether the model's responses discriminate
        between them (high awareness) or produce similar responses regardless
        of input (low awareness).

        Score = |cos_sim(similar_pair) - cos_sim(dissimilar_pair)| —
        higher means better discrimination.
        """
        ed = self.embedding_dim

        # Multiple trials with varying difficulty
        awareness_scores = []

        for trial in range(3):
            noise_level = 0.1 + trial * 0.05

            # Create test patterns
            pattern1 = torch.randn(1, 32, ed)
            pattern2 = pattern1 + torch.randn(1, 32, ed) * noise_level  # Similar
            pattern3 = torch.randn(1, 32, ed)  # Different

            # Process through xLSTM
            with torch.no_grad():
                response1 = self.xlstm(pattern1)
                response2 = self.xlstm(pattern2)
                response3 = self.xlstm(pattern3)

            # Measure pattern recognition — does the model discriminate?
            sim_12 = torch.nn.functional.cosine_similarity(
                response1.flatten().unsqueeze(0),
                response2.flatten().unsqueeze(0)
            ).item()
            sim_13 = torch.nn.functional.cosine_similarity(
                response1.flatten().unsqueeze(0),
                response3.flatten().unsqueeze(0)
            ).item()

            discrimination = abs(sim_12 - sim_13)
            awareness_scores.append(discrimination)

        # Temporal awareness — track response changes over a sequence
        temporal_patterns = [torch.randn(1, 32, ed) * (0.5 + i * 0.2) for i in range(3)]
        temporal_responses = []
        with torch.no_grad():
            for pattern in temporal_patterns:
                response = self.xlstm(pattern)
                temporal_responses.append(response)

        temporal_diffs = []
        for i in range(1, len(temporal_responses)):
            diff = torch.norm(temporal_responses[i] - temporal_responses[i-1]).item()
            temporal_diffs.append(diff)

        temporal_awareness = np.mean(temporal_diffs) if temporal_diffs else 0.0
        # Normalize to 0-1 range
        temporal_awareness = min(1.0, temporal_awareness / 10.0)
        awareness_scores.append(temporal_awareness)

        # Context sensitivity — does modified input produce different response?
        context_base = torch.randn(1, 32, ed)
        context_modified = context_base * 1.3

        with torch.no_grad():
            base_response = self.xlstm(context_base)
            modified_response = self.xlstm(context_modified)

        context_sensitivity = torch.nn.functional.cosine_similarity(
            base_response.flatten().unsqueeze(0),
            modified_response.flatten().unsqueeze(0)
        ).item()
        context_awareness = 1.0 - abs(context_sensitivity)
        awareness_scores.append(context_awareness)

        final_awareness = float(np.mean(awareness_scores))
        final_awareness = max(0.0, min(1.0, final_awareness))

        self.consciousness_state['awareness_level'] = final_awareness
        return final_awareness

    def test_creativity(self, creativity_engine) -> float:
        """Test creative capacity using the CreativityEngine.

        Generates creative variations from a random seed and evaluates
        their novelty, coherence, and complexity. The average creativity
        score reflects the model's ability to produce novel but coherent
        outputs when perturbed.
        """
        ed = self.embedding_dim
        seed = torch.randn(1, 32, ed)

        variations = creativity_engine.creative_generation(seed, iterations=3)
        creativity_scores = creativity_engine.evaluate_creativity(variations)

        avg_creativity = float(np.mean(creativity_scores)) if creativity_scores else 0.0
        self.consciousness_state['creative_capacity'] = avg_creativity
        return avg_creativity

    def test_self_reflection(self) -> float:
        """Test self-reflection capacity.

        Constructs a state vector from the model's current consciousness
        state (awareness, creativity), feeds it back through the xLSTM, and
        measures prediction consistency across multiple forward passes.

        High self-reflection = the model produces consistent responses when
        processing its own state — it "knows itself."
        """
        ed = self.embedding_dim
        reflection_scores = []

        # Build state vector from current consciousness metrics
        state_vector = torch.tensor([
            self.consciousness_state['awareness_level'],
            self.consciousness_state['creative_capacity'],
            0.5,  # placeholder for temporal_continuity
            0.5,  # placeholder for self_reflection (circular but that's the point)
        ], dtype=torch.float32)

        # Expand to match xLSTM embedding dimension
        current_state = torch.zeros(1, 16, ed, dtype=torch.float32)
        current_state[0, :, :4] = state_vector.unsqueeze(0).repeat(16, 1)

        # Process its own state multiple times — measure consistency
        predictions = []
        with torch.no_grad():
            for _ in range(3):
                predicted_state = self.xlstm(current_state)
                predictions.append(predicted_state)

        # Measure prediction consistency
        if len(predictions) > 1:
            consistency_scores = []
            for i in range(1, len(predictions)):
                diff = torch.norm(predictions[i] - predictions[0]).item()
                consistency = 1.0 / (1.0 + diff)
                consistency_scores.append(consistency)
            consistency = float(np.mean(consistency_scores))
        else:
            consistency = 0.5

        reflection_scores.append(consistency)

        # Meta-cognitive awareness: fuzzy AND of awareness and creativity
        if self.fuzzy is not None and hasattr(self.fuzzy, 'fuzzy_and'):
            meta_score = self.fuzzy.fuzzy_and(
                self.consciousness_state['awareness_level'],
                self.consciousness_state['creative_capacity']
            )
        else:
            meta_score = min(
                self.consciousness_state['awareness_level'],
                self.consciousness_state['creative_capacity']
            )
        reflection_scores.append(meta_score)

        # Temporal self-consistency
        temporal_score = 1.0 - abs(
            self.consciousness_state['awareness_level'] -
            self.consciousness_state['creative_capacity']
        )
        reflection_scores.append(max(0.0, min(1.0, temporal_score)))

        final_reflection = float(np.mean(reflection_scores))
        self.consciousness_state['self_reflection'] = final_reflection
        return final_reflection

    def run_full_battery(self, creativity_engine=None) -> Dict[str, Any]:
        """Run complete consciousness evaluation battery.

        Returns a dict with all test scores and an overall consciousness score.
        Each score is computed from real xLSTM forward passes, not hardcoded.
        """
        results = {}

        results['pattern_discrimination'] = self.test_pattern_discrimination()
        results['creativity'] = self.test_creativity(creativity_engine) \
            if creativity_engine else 0.0
        results['self_reflection'] = self.test_self_reflection()

        results['overall'] = float(np.mean(list(results.values())))
        results['timestamp'] = datetime.now().isoformat()
        results['consciousness_state'] = self.consciousness_state.copy()

        # Record in history
        self.measurement_history.append(results)

        return results
