"""
Creativity Engine for Diana 3.0

Ported from Augie's consciousness_sandbox.py (by Augment Agent).
Implements Stephen Thaler's creativity machine concepts: controlled noise
injection ("neural tickling") into the xLSTM, then measurement of novelty
and coherence in the generated variations.

This is NOT theater — the algorithms are real:
- Neural tickling: adds controlled Gaussian noise to xLSTM input, processes
  through the real NX-AI xLSTM, measures how the output changes
- Creative generation: iteratively tickles and processes, producing a
  sequence of creative variations
- Creativity evaluation: measures novelty (distance from original), coherence
  (inverse of variance), and complexity (std of variation)

Author: Augie (original), FoxCore (port to NX-AI xLSTM)
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional


class CreativityEngine:
    """Implements Thaler's creativity machine concepts using the real NX-AI xLSTM.

    The engine takes a seed input, applies controlled noise (neural tickling),
    processes through xLSTM, and evaluates the creativity of the resulting
    variations. Creativity = novelty × coherence + complexity bonus.
    """

    def __init__(self, xlstm_model, fuzzy_processor=None):
        """
        Args:
            xlstm_model: The NX-AI xLSTMBlockStack model
            fuzzy_processor: Optional fuzzy logic processor for creativity
                             scoring. If None, uses simple min/max.
        """
        self.xlstm = xlstm_model
        self.fuzzy = fuzzy_processor
        self.creative_memory: List[torch.Tensor] = []

    def neural_tickle(self, input_tensor: torch.Tensor,
                      noise_level: float = 0.1) -> torch.Tensor:
        """Apply controlled noise to neural network input (Thaler's 'tickling').

        This is the core creativity mechanism: by adding noise to the xLSTM
        input, we perturb its internal state and get novel outputs. The
        noise level controls how far from the original the variation goes.
        """
        noise = torch.randn_like(input_tensor) * noise_level
        return input_tensor + noise

    def creative_generation(self, seed_input: torch.Tensor,
                            iterations: int = 5,
                            base_noise: float = 0.05) -> List[torch.Tensor]:
        """Generate creative variations through iterative neural tickling.

        Each iteration:
        1. Apply neural tickling with increasing noise level
        2. Process through the real NX-AI xLSTM
        3. Use the output as the seed for the next iteration

        Returns a list of variation tensors (one per iteration).
        """
        variations = []
        current = seed_input

        for i in range(iterations):
            # Increasing noise level — later iterations explore further
            noise_level = base_noise + i * 0.02

            # Apply neural tickling
            tickled = self.neural_tickle(current, noise_level=noise_level)

            # Process through xLSTM
            with torch.no_grad():
                output = self.xlstm(tickled)

            variations.append(output)
            current = output

        # Store in creative memory for later analysis
        self.creative_memory.extend(variations)

        return variations

    def evaluate_creativity(self, variations: List[torch.Tensor]) -> List[float]:
        """Evaluate creativity of generated variations.

        Creativity is measured as a combination of:
        - Novelty: distance from the original (first variation)
        - Coherence: inverse of internal variance (stable outputs)
        - Complexity: standard deviation of the variation

        Uses z-score normalization for better scaling across different
        magnitudes of output.

        Returns a list of creativity scores (0-1) for each variation.
        """
        if not variations:
            return []

        creativity_scores = []

        # Calculate baseline statistics for z-score normalization
        all_norms = [torch.norm(v).item() for v in variations]
        norm_mean = np.mean(all_norms)
        norm_std = np.std(all_norms) + 1e-6  # Avoid division by zero

        for i, variation in enumerate(variations):
            # --- Novelty: distance from original ---
            if i == 0:
                novelty = 0.1  # Small baseline for the original
            else:
                raw_novelty = torch.norm(variation - variations[0]).item()
                # Z-score normalization for better distribution
                novelty = max(0.0, min(1.0,
                    (raw_novelty - norm_mean) / norm_std * 0.3 + 0.5))

            # --- Coherence: inverse of internal variance ---
            variance = torch.var(variation).item()
            coherence = 1.0 / (1.0 + variance * 100)

            # --- Complexity: standard deviation ---
            complexity = min(1.0, torch.std(variation).item() * 2.0)

            # --- Combine using fuzzy logic (or simple min) ---
            if self.fuzzy is not None:
                base_creativity = self.fuzzy.fuzzy_and(novelty, coherence) \
                    if hasattr(self.fuzzy, 'fuzzy_and') else min(novelty, coherence)
            else:
                base_creativity = min(novelty, coherence)

            complexity_bonus = complexity * 0.3

            creativity = min(1.0, base_creativity + complexity_bonus)
            creativity_scores.append(creativity)

        return creativity_scores

    def get_creative_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about accumulated creative memory."""
        if not self.creative_memory:
            return {'total_variations': 0}

        norms = [torch.norm(v).item() for v in self.creative_memory]
        return {
            'total_variations': len(self.creative_memory),
            'mean_norm': float(np.mean(norms)),
            'std_norm': float(np.std(norms)),
            'min_norm': float(np.min(norms)),
            'max_norm': float(np.max(norms))
        }
