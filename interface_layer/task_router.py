"""Task 7: task_router — routes parsed intents to the real quartet engines
through CognitiveIntegrationSystem (the canonical operational path).

Thin dispatch only. NO engine code is modified (no-touch rule).
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in [str(_ROOT), str(_ROOT / "memory_system")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


class RoutingError(Exception):
    """Raised when an intent cannot be routed to a quartet engine."""


def route(intent: dict):
    """Execute a parsed intent against the real engine and return its result.

    Args:
        intent: {engine, action, params} from llm_interface.parse()

    Returns:
        The engine's result (float for monte_carlo/pi, dict otherwise).

    Raises:
        RoutingError: for unknown engines or clarify-intents.
    """
    engine = intent.get("engine")
    if engine is None or intent.get("clarify"):
        raise RoutingError("intent requires clarification — no engine resolved")
    if engine not in ("monte_carlo", "bayesian", "genetic", "fuzzy"):
        raise RoutingError(f"unknown engine: {engine!r}")

    from integration.cognitive_integration import CognitiveIntegrationSystem
    params = dict(intent.get("params") or {})

    if engine == "genetic":
        # resolve the named fitness function to its callable
        from generate_corpus import FITNESS
        name = params.pop("fitness", None)
        if name not in FITNESS:
            raise RoutingError(f"unknown fitness function: {name!r}")
        input_data = {"fitness_function": FITNESS[name], "fitness_name": name}
        params.setdefault("individual_size", 8)
        params.setdefault("bounds", [(-5.0, 5.0)] * params["individual_size"])
        params.setdefault("n_generations", 30)
        size = params.pop("individual_size")
        bounds = params.pop("bounds")
        params = {"individual_size": size, "bounds": bounds,
                  "n_generations": params["n_generations"]}
    else:
        input_data = params
        params = {}

    cis = CognitiveIntegrationSystem()
    res = cis.execute_reasoning_task(
        module=engine, task=intent.get("action", ""),
        input_data=input_data, params=params or {},
    )
    if not res.get("success"):
        raise RoutingError(f"engine execution failed: {res.get('error')}")

    result = res.get("result")
    if engine == "monte_carlo":
        # pi estimate / SimulationResult — normalize to float
        if hasattr(result, "statistics"):
            stats = result.statistics
            for k in ("pi_estimate", "mean", "estimate"):
                if k in stats:
                    return float(stats[k])
            return float(next(iter(stats.values())))
        if isinstance(result, dict):
            for k in ("pi_estimate", "estimate", "result", "mean"):
                if k in result:
                    return float(result[k])
            return float(next(iter(result.values())))
        return float(result)
    if not isinstance(result, dict):
        return {"result": result}
    return result
