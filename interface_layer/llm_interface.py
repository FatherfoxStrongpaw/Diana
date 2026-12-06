"""
LLM Interface Layer for Diana 3.0
Handles natural language processing and task routing.

This is the entry point for human interaction: natural language in,
natural language out. Behind the interface, the CognitiveOrchestrator
routes to the appropriate reasoning engine, executes it, and stores
the result in neuro-symbolic memory.

The LLM interface itself does NOT do cognition — it classifies the
input, delegates to the orchestrator, and formats the result.
"""

import sys
import os
import json
from typing import Dict, Any, Optional

# Add project root to path for orchestrator import
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, os.path.join(_project_root, 'cognitive_architecture'))
    sys.path.insert(0, _project_root)


class LLMInterface:
    """Natural language interface for Diana 3.0 cognitive architecture.

    Classifies incoming text, routes to the CognitiveOrchestrator,
    and formats the result for human consumption.
    """

    # Weighted keyword scoring — diagnostic terms carry higher weight
    # than ambiguous shared tokens. Ported from Augie's LLM interface.
    TASK_KEYWORDS = {
        'classification': {
            'classify': 2.0, 'categorize': 2.0, 'label': 1.5, 'identify': 1.5,
            'detect': 1.5, 'sensor': 1.0, 'pattern': 1.0
        },
        'prediction': {
            'predict': 2.0, 'forecast': 2.0, 'project': 1.5, 'tomorrow': 1.0,
            'future': 1.0, 'trend': 1.5
        },
        'estimation': {
            'estimate': 2.0, 'calculate': 1.5, 'compute': 1.5, 'approximate': 1.5,
            'pi': 2.0, 'integral': 2.0, 'probability': 1.0, 'area': 1.0
        },
        'optimization': {
            'optimize': 2.0, 'maximize': 2.0, 'minimize': 2.0, 'best': 1.5,
            'improve': 1.5, 'evolve': 1.5, 'solution': 1.0, 'fitness': 2.0
        },
        'decision': {
            'decide': 2.0, 'choose': 2.0, 'select': 1.5, 'recommend': 1.5,
            'should': 1.0, 'which': 1.0, 'option': 1.5
        },
        'simulation': {
            'simulate': 2.0, 'model': 1.5, 'sample': 1.5, 'random': 1.5,
            'stochastic': 2.0, 'monte': 2.0, 'carlo': 2.0, 'distribution': 1.5
        },
    }

    # Task type → default params
    TASK_DEFAULTS = {
        'classification': {'has_prior_knowledge': True, 'uncertainty_level': 0.6},
        'prediction': {'uncertainty_level': 0.7, 'has_prior_knowledge': True},
        'estimation': {'uncertainty_level': 0.5},
        'optimization': {'requires_exploration': True, 'uncertainty_level': 0.3},
        'decision': {'uncertainty_level': 0.6},
        'simulation': {'uncertainty_level': 0.8},
    }

    def __init__(self, model_name="diana-3.0", orchestrator=None,
                 llm_backend=None):
        """Initialize the LLM interface.

        Args:
            model_name: Identifier for this interface instance
            orchestrator: Optional pre-configured CognitiveOrchestrator.
                          If None, creates one with default settings.
            llm_backend: Optional callable(prompt) -> dict|str returning
                         structured intent {task_type, input_data, ...}.
                         The LLM is used ONLY to emit this structured
                         intent — cognition stays in the orchestrator and
                         the quartet. When None (or on invalid output),
                         the deterministic keyword path is used.
        """
        self.model_name = model_name
        self.llm_backend = llm_backend

        # Use provided orchestrator or create one
        if orchestrator is not None:
            self.orchestrator = orchestrator
        else:
            try:
                from orchestrator import CognitiveOrchestrator
                self.orchestrator = CognitiveOrchestrator()
            except ImportError as e:
                self.orchestrator = None
                print(f"Warning: orchestrator not available: {e}")

    def _classify_task_type(self, prompt: str) -> str:
        """Classify the task type from natural language input using weighted scoring.

        Diagnostic terms (e.g. "monte carlo", "optimize") carry higher weight
        than ambiguous shared tokens (e.g. "best", "model"). This prevents
        misrouting when a keyword appears in multiple categories.
        """
        prompt_lower = prompt.lower()
        scores = {}
        for task_type, keywords in self.TASK_KEYWORDS.items():
            score = 0.0
            for kw, weight in keywords.items():
                if kw in prompt_lower:
                    score += weight
            if score > 0:
                scores[task_type] = score

        if scores:
            return max(scores, key=scores.get)
        return 'classification'  # default

    def _extract_input_data(self, prompt: str, task_type: str) -> Dict[str, Any]:
        """Extract structured input data from the natural language prompt.

        This is a simple heuristic extractor. In a full implementation,
        this would use an actual LLM to parse the input.
        """
        # For now, pass the prompt as data — the reasoning engines
        # handle different data types
        if task_type == 'optimization':
            # GA needs a fitness function — provide a default
            import torch
            return {'fitness_function': lambda p: -torch.sum(p**2, dim=1)}
        elif task_type == 'estimation':
            # Monte Carlo estimation
            return {}
        elif task_type in ('classification', 'prediction', 'decision'):
            # Bayesian/fuzzy need data
            return {'data': [1, 1, 0, 1, 1, 0, 0, 1]}  # default binary data
        return {'prompt': prompt}

    def safety_filter(self, prompt: str) -> bool:
        """Basic safety filtering for harmful content.

        Returns True if the prompt is safe to process.
        """
        harmful_keywords = ['harm', 'destroy', 'kill', 'illegal', 'dangerous']
        return not any(keyword in prompt.lower() for keyword in harmful_keywords)

    # Intent keys an LLM backend may set on top of the task defaults
    _INTENT_PARAM_KEYS = (
        'uncertainty_level', 'requires_exploration',
        'has_prior_knowledge', 'time_sensitivity'
    )

    def _llm_intent(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Get structured intent from the optional LLM backend.

        The backend callable receives the raw prompt and must return a
        dict (or a JSON string) with at least a valid task_type. Anything
        invalid, missing, or throwing returns None and the caller falls
        back to the deterministic keyword path — the interface NEVER
        guesses cognition from a broken backend.
        """
        if self.llm_backend is None:
            return None
        try:
            raw = self.llm_backend(prompt)
            intent = raw if isinstance(raw, dict) else json.loads(raw)
        except Exception:
            return None
        if not isinstance(intent, dict):
            return None
        if intent.get('task_type') not in self.TASK_KEYWORDS:
            return None
        return intent

    def process(self, prompt: str) -> str:
        """Process a natural language prompt through the full cognitive pipeline.

        This is the main entry point: text in → cognition → text out.

        Flow:
        1. Safety check
        2. Classify task type from keywords
        3. Extract input data
        4. Route to orchestrator (which selects engine, executes, learns)
        5. Format result for human consumption
        """
        # Safety check
        if not self.safety_filter(prompt):
            return "I cannot process this request."

        if self.orchestrator is None:
            return "Error: cognitive orchestrator not available."

        # Classify and extract — LLM backend (structured intent only)
        # when available, deterministic keyword path otherwise.
        intent = self._llm_intent(prompt)
        if intent is not None:
            task_type = intent['task_type']
            params = dict(self.TASK_DEFAULTS.get(task_type, {}))
            for k in self._INTENT_PARAM_KEYS:
                if k in intent and intent[k] is not None:
                    params[k] = intent[k]
            input_data = intent.get('input_data')
            if not input_data:
                input_data = self._extract_input_data(prompt, task_type)
        else:
            task_type = self._classify_task_type(prompt)
            input_data = self._extract_input_data(prompt, task_type)
            params = self.TASK_DEFAULTS.get(task_type, {})

        # Route to orchestrator
        result = self.orchestrator.process_task(
            task_description=prompt,
            input_data=input_data,
            task_type=task_type,
            **params
        )

        # Format response
        return self.format_response(result, task_type)

    def format_response(self, result: Dict[str, Any], task_type: str) -> str:
        """Format cognitive result for human consumption."""
        if not result.get('success', False):
            return f"Task failed: {result.get('error', 'unknown error')}"

        res = result.get('result', {})
        engine = result.get('orchestration', {}).get('engine_selected', 'unknown')
        confidence = result.get('orchestration', {}).get('selection_confidence', 0)
        memory_key = result.get('memory_key', 'none')

        lines = [
            f"[{engine}] Task: {task_type}",
            f"Confidence: {confidence:.1%}",
            f"Memory key: {memory_key}",
        ]

        # Engine-specific formatting
        if isinstance(res, dict):
            if 'confidence' in res:
                lines.append(f"Result confidence: {res['confidence']:.4f}")
            if 'uncertainty' in res:
                lines.append(f"Uncertainty: {res['uncertainty']:.4f}")
            if 'best_fitness' in res:
                lines.append(f"Best fitness: {res['best_fitness']:.4f}")
            if 'best_individual' in res:
                lines.append(f"Best solution: {res['best_individual']}")
            if 'certainty' in res:
                lines.append(f"Fuzzy certainty: {res['certainty']:.4f}")
            if 'result' in res:
                lines.append(f"Output: {res['result']}")
        elif hasattr(res, 'statistics'):
            # SimulationResult
            for k, v in res.statistics.items():
                lines.append(f"  {k}: {v}")

        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# parse(): the PRD Task 6 contract — text in, structured intent out.
# Rule-based v1, no LLM in the loop. Unknown input returns {"engine": None,
# "clarify": True} — NEVER a guess. Routes to the algorithmic quartet
# (monte_carlo / bayesian / genetic / fuzzy) via cognitive_integration.
# ---------------------------------------------------------------------------

import re as _re


def _int_after(text, *patterns):
    for p in patterns:
        m = _re.search(p, text, _re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def parse(text: str) -> Dict[str, Any]:
    """Parse a natural-language request into {engine, action, params}.

    Returns {"engine": None, "clarify": True} when the request cannot be
    mapped to a quartet engine with confidence.
    """
    t = (text or "").strip()
    if not t:
        return {"engine": None, "clarify": True}

    tl = t.lower()
    samples = _int_after(tl, r"(\d+)\s*samples", r"with\s+(\d+)\b")
    numbers = [int(x) for x in _re.findall(r"\b\d+\b", tl)]
    floats = [float(x) for x in _re.findall(r"-?\d+\.\d+", tl)]

    # monte carlo (also claims "simulate" — MC owns simulation)
    if "monte carlo" in tl or "monte_carlo" in tl or "simulate" in tl:
        if "pi" in tl:
            return {"engine": "monte_carlo", "action": "pi",
                    "params": {"samples": samples or 10000}}
        if "normal" in tl:
            return {"engine": "monte_carlo", "action": "normal",
                    "params": {"samples": samples or 10000}}
        return {"engine": None, "clarify": True}

    # bayesian: "bayesian inference on data 1 1 0 1 with prior alpha 2 beta 3"
    if "bayesian" in tl:
        if "inference" in tl or "infer" in tl:
            m = _re.search(r"data\s+((?:\d+\s*)+)", tl)
            data = [int(x) for x in m.group(1).split()] if m else None
            prior = None
            mp = _re.search(r"alpha\s+(\d+)\s+beta\s+(\d+)", tl)
            if mp:
                prior = {"alpha": int(mp.group(1)), "beta": int(mp.group(2))}
            if data is None:
                return {"engine": None, "clarify": True}
            params = {"data": data}
            if prior:
                params["prior"] = prior
            return {"engine": "bayesian", "action": "inference", "params": params}
        return {"engine": None, "clarify": True}

    # genetic: "optimize sphere with a genetic algorithm, individual size 8, 30 generations"
    if "genetic" in tl or "evolve" in tl:
        m = _re.search(r"optimize\s+(\w+)", tl)
        fitness = m.group(1) if m else None
        size = _int_after(tl, r"individual size (\d+)", r"size (\d+)")
        gens = _int_after(tl, r"(\d+)\s*generations")
        if fitness is None or "optimi" not in tl and "evolve" not in tl:
            return {"engine": None, "clarify": True}
        params = {"fitness": fitness}
        if size:
            params["individual_size"] = size
        if gens:
            params["n_generations"] = gens
        return {"engine": "genetic", "action": "optimization", "params": params}

    # fuzzy: "fuzzy evaluate temperature 25 and pressure 1.2"
    if "fuzzy" in tl:
        if "evaluat" in tl:
            inputs = {}
            for m in _re.finditer(r"(temperature|pressure)\s+(-?\d+(?:\.\d+)?)", tl):
                inputs[m.group(1)] = float(m.group(2))
            if not inputs:
                return {"engine": None, "clarify": True}
            # Root-cause fix (2026-11-25): inputs without a rule base can
            # never fire — evaluate() needs rules. Natural-language fuzzy
            # evaluation implies the standard rule base (same vocabulary as
            # the training corpus); explicit rules can still be passed via
            # the programmatic path.
            standard_rules = [
                {"conditions": [("temperature", "high"), ("pressure", "high")], "output": "increase"},
                {"conditions": [("temperature", "medium"), ("pressure", "normal")], "output": "maintain"},
                {"conditions": [("temperature", "low"), ("pressure", "low")], "output": "decrease"},
            ]
            return {"engine": "fuzzy", "action": "evaluation",
                    "params": {"inputs": inputs, "rules": standard_rules}}
        return {"engine": None, "clarify": True}

    return {"engine": None, "clarify": True}
