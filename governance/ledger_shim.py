"""
Transplant 1 wiring shim — additive, config-flag gated.

Wraps CognitiveIntegrationSystem.execute_reasoning_task so every engine run
also appends to the OutcomeLedger. The original method is NOT modified and
NOT replaced — the wrapper calls it and logs what it returns. Routing is
untouched (shadow mode): the CIS LearningAccumulator keeps its own path.

Activation: env DIANA_LEDGER=1. Without the flag this module changes nothing.
"""

import os
import json
import time
import uuid
from typing import Any, Dict

from outcome_ledger import OutcomeLedger, OutcomeRecord


def _quality_from_result(engine: str, result: Any) -> float:
    """Engine-appropriate quality in [0,1]. Conservative: unknown -> 0.5 neutral."""
    if isinstance(result, dict):
        for k in ('quality', 'score', 'certainty', 'confidence'):
            if k in result:
                try:
                    return max(0.0, min(1.0, float(result[k])))
                except (TypeError, ValueError):
                    pass
    return 0.5


def install(system, ledger_path: str) -> OutcomeLedger:
    """Attach a shadow ledger to a live CognitiveIntegrationSystem instance."""
    # Double-install guard (2026-12-22): re-installing on an already
    # wrapped system double-wraps execute_reasoning_task → every engine
    # run recorded twice (poisoned reliability data). No-op instead.
    if getattr(system, '_ledger_installed', False):
        return system._outcome_ledger
    ledger = OutcomeLedger(ledger_path, shadow=True)
    orig_execute = system.execute_reasoning_task

    def execute_reasoning_task_ledgered(module: str, task: str, input_data: Dict,
                                        params: Dict = None) -> Dict:
        t0 = time.time()
        result = orig_execute(module, task, input_data, params)
        try:
            success = bool(result.get('success'))
            ale, epi = OutcomeLedger.uncertainty_from_engine(
                module, result.get('result') if success else None)
            rec = OutcomeRecord(
                task_id=f"t_{uuid.uuid4().hex[:10]}",
                engine=module,
                task_type=task,
                operation=task,
                timestamp=time.time(),
                success=success,
                quality=_quality_from_result(module, result.get('result')) if success
                        else 0.0,
                params=params or {},
                aleatoric=ale,
                epistemic=epi,
                provenance='engine-run',
                memory_key=result.get('memory_key'),
                notes=f"wall={time.time()-t0:.4f}s",
            )
            ledger.record(rec)
        except Exception as e:  # ledger must never break reasoning
            try:
                ledger.record(OutcomeRecord(
                    task_id=f"t_{uuid.uuid4().hex[:10]}", engine=module,
                    task_type=task, operation=task, timestamp=time.time(),
                    success=False, quality=0.0,
                    notes=f"ledger-error: {e}"))
            except Exception:
                pass
        return result

    system.execute_reasoning_task = execute_reasoning_task_ledgered
    system.outcome_ledger = ledger
    system._ledger_installed = True
    system._outcome_ledger = ledger
    return ledger
