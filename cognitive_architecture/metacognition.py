"""Metacognition tail (FoxCore audit 2026-12-16, extraction step 2).

The reflection/dream/creativity/consciousness subsystem of Diana v3,
extracted from orchestrator.py as a mixin so CognitiveOrchestrator keeps
its public surface unchanged while routing logic stays separate from
reflective logic. Methods are verbatim moves:

- reflect_on_session()      -- session-level outcome reflection
- evaluate_consciousness()  -- consciousness test battery
- generate_creative_variations() -- Thaler-style creativity + discriminator wiring
- _score_proposals()        -- discriminator scoring for creative variations
- sleep_cycle()             -- the dream: reflection -> creativity -> consolidation

Instance attributes come from CognitiveOrchestrator.__init__
(integration, creativity_engine, consciousness, learner, session_id,
tasks_processed, discriminator_trace, _discriminator).
"""
import logging
from datetime import datetime
from typing import Dict, Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


class MetacognitionMixin:
    """Reflective/dream/creative capabilities for CognitiveOrchestrator."""

    def _score_proposals(self, variations) -> Dict[str, Any]:
        """Verify step of propose–verify–refine: score every proposal with the
        discriminator. >= threshold → accepted; below → refine with structured
        feedback (never a silent rejection). Fail-open when unavailable."""
        out: Dict[str, Any] = {"available": self._discriminator is not None,
                               "scores": [], "threshold": self._discriminator_threshold,
                               "accepted": [], "refine": []}
        if self._discriminator is None or not variations:
            return out
        try:
            import torch as _torch
            from reasoning_engine.adversarial.discriminator import (
                HypergraphContextExtractor,
            )
            hg = getattr(getattr(self.learner, "neuro_store", None),
                         "hypergraph", None)
            extractor = HypergraphContextExtractor(hg) if hg is not None else None
            with _torch.no_grad():
                for i, var in enumerate(variations):
                    try:
                        v = var if _torch.is_tensor(var) else _torch.as_tensor(var)
                        vec = v.reshape(-1, v.shape[-1]).mean(dim=0).flatten()
                        if vec.numel() > 128:
                            vec = vec[:128]
                        elif vec.numel() < 128:
                            vec = _torch.nn.functional.pad(vec, (0, 128 - vec.numel()))
                        if extractor is not None:
                            ctx = extractor.features_for("proposal")
                        else:
                            ctx = _torch.zeros(8)
                        score = float(self._discriminator.score(
                            vec.unsqueeze(0), ctx.unsqueeze(0)).item())
                    except Exception as e:
                        logger.warning(f"discriminator scoring failed on proposal {i}: {e}")
                        score = None
                    out["scores"].append(score)
                    if score is None:
                        continue
                    verdict = "accepted" if score >= self._discriminator_threshold else "refine"
                    self.discriminator_trace.append({
                        "proposal": i, "score": round(score, 4), "verdict": verdict})
                    if verdict == "accepted":
                        out["accepted"].append(i)
                    else:
                        out["refine"].append({
                            "index": i, "score": round(score, 4),
                            "feedback": {
                                "reason": "low_realism_score",
                                "score": round(score, 4),
                                "suggestion": ("re-propose with stronger grounding "
                                               "in hypergraph context; the "
                                               "discriminator judged this "
                                               "candidate ungrounded"),
                            }})
        except Exception as e:
            logger.warning(f"discriminator scoring pass failed: {e}")
        return out


    def reflect_on_session(self) -> Dict[str, Any]:
        """Reflect on what happened in this session - meta-cognition"""
        outcomes = self.learner.task_outcomes
        if not outcomes:
            return {'reflection': 'No tasks processed yet'}

        # Analyze patterns
        engine_usage = {}
        success_by_engine = {}
        for outcome in outcomes:
            eng = outcome['engine']
            engine_usage[eng] = engine_usage.get(eng, 0) + 1
            if eng not in success_by_engine:
                success_by_engine[eng] = []
            success_by_engine[eng].append(outcome['success'])

        # Find most reliable engine for this session
        reliability = {}
        for eng, successes in success_by_engine.items():
            reliability[eng] = sum(successes) / len(successes) if successes else 0

        best_engine = max(reliability, key=reliability.get) if reliability else 'none'

        return {
            'session_id': self.session_id,
            'tasks_processed': self.tasks_processed,
            'engine_usage_counts': engine_usage,
            'reliability_by_engine': reliability,
            'most_reliable_engine': best_engine,
            'overall_success_rate': sum(1 for o in outcomes if o['success']) / len(outcomes),
            'reflection_timestamp': datetime.now().isoformat()
        }

    def evaluate_consciousness(self) -> Dict[str, Any]:
        """Run the full consciousness evaluation battery.

        Uses real xLSTM forward passes to measure:
        - Pattern discrimination (awareness)
        - Creative capacity (neural tickling + novelty/coherence)
        - Self-reflection consistency (meta-cognition)

        Results are stored and returned. Not hardcoded — each score is
        computed from actual model computation.
        """
        if self.consciousness is None:
            return {'error': 'Consciousness tests not available'}

        report = self.consciousness.run_full_battery(
            creativity_engine=self.creativity_engine
        )
        self.last_consciousness_report = report

        # Store the consciousness state in neuro-symbolic memory
        self.integration.store_state(
            module='consciousness',
            operation='evaluation',
            input_data={'consciousness_state': self.consciousness.consciousness_state},
            output_data=report,
            metadata={'session_id': self.session_id}
        )

        return report

    def generate_creative_variations(self, seed_content: Any = None,
                                     iterations: int = 5) -> Dict[str, Any]:
        """Generate creative variations from a seed using neural tickling.

        Takes a seed (or generates one from content), applies Thaler's
        neural tickling through the xLSTM, and returns the variations
        with their creativity scores.
        """
        if self.creativity_engine is None:
            return {'error': 'Creativity engine not available'}

        # Generate seed from content or random
        if seed_content is not None:
            seed = self.integration._content_to_tensor(seed_content).unsqueeze(0)
        else:
            ed = self.integration.embedding_dim
            seed = torch.randn(1, 32, ed)

        variations = self.creativity_engine.creative_generation(seed, iterations=iterations)
        scores = self.creativity_engine.evaluate_creativity(variations)

        # Task 4.2: verify step — discriminator scores every proposal
        discriminator = self._score_proposals(variations)

        return {
            'num_variations': len(variations),
            'creativity_scores': scores,
            'avg_creativity': float(np.mean(scores)) if scores else 0.0,
            'max_creativity': float(np.max(scores)) if scores else 0.0,
            'seed_shape': list(seed.shape),
            'discriminator': discriminator
        }

    # ========================================================================
    # SLEEP / DREAM CYCLE — Memory consolidation and creative recombination
    # ========================================================================

    def sleep_cycle(self, duration: int = 10) -> Dict[str, Any]:
        """Run a sleep/dream cycle for memory consolidation.

        During sleep, the system:
        1. REPLAY: Re-encodes all stored neural memories through xLSTM,
           strengthening the most-accessed ones and letting weak ones fade
        2. DREAM: Uses the creativity engine to generate novel combinations
           of existing memories — "dreaming" about related concepts
        3. CONSOLIDATE: Stores the dream-generated insights back into
           neuro-symbolic memory as new connections

        This is inspired by biological sleep cycles where the hippocampus
        replays experiences and the cortex consolidates them into long-term
        memory, with REM sleep producing creative associations.

        Args:
            duration: Number of dream iterations (default 10)

        Returns:
            Summary of the sleep cycle activity.
        """
        import time as _time

        cycle_start = _time.time()
        results = {
            'phase': 'sleep',
            'start_time': datetime.now().isoformat(),
            'memories_replayed': 0,
            'dreams_generated': 0,
            'insights_stored': 0,
            'creativity_scores': []
        }

        # --- Phase 1: REPLAY — re-encode existing memories ---
        neural_store = self.integration._neural_store
        if neural_store:
            memories = list(neural_store.items())
            for key, embedding in memories:
                # Re-process the embedding through xLSTM to strengthen it
                try:
                    with torch.no_grad():
                        # Use the embedding as input — xLSTM processes it
                        # and produces a refined version
                        refined = self.integration.memory_system(
                            embedding.unsqueeze(0).unsqueeze(0)
                        )
                    # Update the neural store with the refined embedding
                    neural_store[key] = refined.squeeze(0).squeeze(0)
                    results['memories_replayed'] += 1
                except Exception:
                    pass  # Skip memories that can't be replayed

        # --- Phase 2: DREAM — creative recombination ---
        if self.creativity_engine is not None and neural_store:
            # Pick random pairs of memories and "dream" about their combinations
            import random
            memory_keys = list(neural_store.keys())
            dream_count = 0

            for _ in range(duration):
                if len(memory_keys) < 2:
                    break

                # Pick two random memories to combine
                k1, k2 = random.sample(memory_keys, 2)
                e1 = neural_store[k1]
                e2 = neural_store[k2]

                # Blend the two memories — this is the "dream seed"
                blend_weight = random.uniform(0.3, 0.7)
                dream_seed = (blend_weight * e1 + (1 - blend_weight) * e2)

                # Apply neural tickling to the blend — generate creative variations
                variations = self.creativity_engine.creative_generation(
                    dream_seed.unsqueeze(0).unsqueeze(0),
                    iterations=2
                )

                # Evaluate the creativity of the dream
                scores = self.creativity_engine.evaluate_creativity(variations)
                if scores:
                    results['creativity_scores'].extend(scores)
                    dream_count += 1

                    # Transplant 1c (2026-12-22, root-cause ledger fix):
                    # the creativity engine run bypasses
                    # execute_reasoning_task, so without this record every
                    # dream generation was invisible to the outcome ledger
                    # (10+ engine runs per cycle, 0 rows). Gated on the
                    # ledger being installed — fail-open, never breaks the
                    # dream (same discipline as the shim).
                    _ledger = getattr(self.integration, 'outcome_ledger', None)
                    if _ledger is not None:
                        try:
                            from datetime import datetime as _dt
                            from governance.outcome_ledger import (
                                OutcomeRecord as _OR)
                            _ledger.record(_OR(
                                task_id=f"t_dream_{_time.time():.0f}",
                                engine='creativity',
                                task_type='dream_generation',
                                operation='creative_generation',
                                timestamp=_time.time(),
                                success=True,
                                quality=float(max(scores)),
                                params={'sources': [k1, k2],
                                        'blend_weight': blend_weight},
                                provenance='dream'))
                        except Exception:
                            pass  # ledger must never break the dream

                    # If a dream is creative enough, store it as an insight
                    max_score = max(scores)
                    if max_score > 0.3:  # threshold for memorable dreams
                        # Store the dream as a new cognitive state
                        self.integration.store_state(
                            module='dream',
                            operation='recombination',
                            input_data={
                                'source_memories': [k1, k2],
                                'blend_weight': blend_weight
                            },
                            output_data={
                                'creativity_score': max_score,
                                'dream_type': 'associative'
                            },
                            metadata={
                                'phase': 'sleep',
                                'cycle': self.session_id,
                                'is_dream': True
                            }
                        )
                        results['insights_stored'] += 1

            results['dreams_generated'] = dream_count

        # --- Phase 3: CONSOLIDATE — update consciousness state ---
        if self.consciousness is not None:
            # Run a light consciousness check after sleep
            try:
                # Just test self-reflection — it's the most relevant post-sleep
                reflection = self.consciousness.test_self_reflection()
                results['post_sleep_reflection'] = reflection
            except Exception:
                pass

        results['end_time'] = datetime.now().isoformat()
        results['duration_seconds'] = _time.time() - cycle_start

        if results['creativity_scores']:
            results['avg_dream_creativity'] = float(np.mean(results['creativity_scores']))
            results['max_dream_creativity'] = float(np.max(results['creativity_scores']))

        return results
