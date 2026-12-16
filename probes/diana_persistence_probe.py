"""Ember's persistence probe on Diana 3.0 (scratch; read-only toward the clone).

Question: does the CIS learner actually CONVERGE routing to ground-truth-best
engines over a long mixed stream? Speed? Stability? Which path does the work?

Ground truth (hidden from Diana): per task_type, true per-engine success probs.
Outcome simulation: Bernoulli(true_skill); quality U(0.8,1.0) on win, U(0,0.3) on loss.
"""
import sys, os, random, statistics, collections
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "cognitive_architecture"))
sys.path.insert(0, os.path.join(_REPO, "reasoning_engine", "hypergraph"))
from selection import EngineSelection, TaskProfile
from continual_learning import LearningAccumulator
from orchestrator import TaskClassifier

random.seed(20261215)
ENGINES = ["bayesian", "monte_carlo", "genetic", "fuzzy"]
SKILL = {  # ground truth Diana cannot see
    "estimation":     {"monte_carlo": 0.90, "bayesian": 0.55, "genetic": 0.40, "fuzzy": 0.50},
    "decision":       {"bayesian": 0.90, "fuzzy": 0.60, "monte_carlo": 0.50, "genetic": 0.45},
    "classification": {"fuzzy": 0.85, "bayesian": 0.70, "monte_carlo": 0.40, "genetic": 0.50},
    "optimization":   {"genetic": 0.90, "monte_carlo": 0.60, "bayesian": 0.40, "fuzzy": 0.45},
    "prediction":     {"bayesian": 0.75, "monte_carlo": 0.70, "fuzzy": 0.50, "genetic": 0.40},
}
BEST = {t: max(SKILL[t], key=SKILL[t].get) for t in SKILL}
TYPES = list(SKILL)
CLASSIFIER = TaskClassifier()
DESC = {t: f"{t} task: work a {t} problem using {'simulation' if t == 'estimation' else 'structured reasoning'}" for t in TYPES}

def simulate_outcome(engine, ttype):
    p = SKILL[ttype][engine]
    win = random.random() < p
    return win, (random.uniform(0.8, 1.0) if win else random.uniform(0.0, 0.3))

def run(rounds=300, window=50):
    acc = LearningAccumulator()
    trace = {t: [] for t in TYPES}   # (round, adapted_primary, path, confidence)
    path_counts = collections.Counter()
    flips = collections.Counter()    # primary changed vs previous same-type round
    last_primary = {}

    for r in range(1, rounds + 1):
        t = random.choice(TYPES)
        profile = TaskProfile(task_type=t, uncertainty_level=random.uniform(0.3, 0.8),
                              complexity=random.uniform(0.3, 0.7))
        base = CLASSIFIER.classify(profile)
        sel = acc.adapt_selection(base, t, DESC[t])
        if sel.rationale.startswith("Neural adaptation"):
            path = "neural"
        elif sel.rationale.startswith("exploration"):
            path = "explore"
        elif "Adapted from" in sel.rationale:
            path = "symbolic"
        elif sel.rationale.startswith("hold (evidence floor)"):
            path = "hold"
        else:
            path = "baseline"
        path_counts[path] += 1
        correct = sel.primary_engine == BEST[t]
        if t in last_primary and last_primary[t] != sel.primary_engine:
            flips[t] += 1
        last_primary[t] = sel.primary_engine
        trace[t].append((r, sel.primary_engine, path, sel.confidence))
        win, q = simulate_outcome(sel.primary_engine, t)
        acc.record_outcome(sel.primary_engine, t, success=win, quality_score=q,
                           task_description=DESC[t])

    print(f"ROUNDS={rounds} window={window}")
    print(f"path usage: {dict(path_counts)}")
    print()
    print(f"{'task_type':<15}{'best':<12}{'final-route':<12}{'acc(last100)':>12}{'acc(non-expl)':>13}{'adapt@':>8}{'flips':>6}  final-reliability(est vs truth)")
    summary = {}
    for t in TYPES:
        rows = trace[t]
        routes = [p for _, p, _, _ in rows]
        lastw = routes[-window:] + [] if window <= len(routes) else routes
        acc_win = sum(1 for p in routes[-100:] if p == BEST[t]) / min(100, len(routes))
        # honest metric: routing accuracy among non-exploration rounds
        nonexp = [p for _, p, pa, _ in rows[-200:] if pa != "explore"]
        acc_nx = sum(1 for p in nonexp if p == BEST[t]) / len(nonexp) if nonexp else 0.0
        adapt_at = next((r for i, (r, p, _, _) in enumerate(trace[t])
                         if i >= window - 1 and
                         sum(1 for _, pp, _, _ in trace[t][i-window+1:i+1] if pp == BEST[t]) / window >= 0.9), None)
        ests = {e: round(acc.get_engine_reliability_for_task(e, t), 2) for e in ENGINES}
        ests_s = " ".join(f"{e[:4]}:{ests[e]:.2f}/{SKILL[t][e]:.2f}" for e in sorted(ENGINES, key=lambda e: -SKILL[t][e]))
        print(f"{t:<15}{BEST[t]:<12}{routes[-1]:<12}{acc_win:>12.2f}{acc_nx:>13.2f}{str(adapt_at):>8}{flips[t]:>6}  {ests_s}")
        summary[t] = {"final_accuracy": acc_win, "acc_non_explore": acc_nx,
                      "adapt_round": adapt_at, "flips": flips[t],
                      "final_route": routes[-1], "best": BEST[t],
                      "estimates": ests}
    return summary

if __name__ == "__main__":
    import sys as _sys
    rounds = int(_sys.argv[1]) if len(_sys.argv) > 1 else 300
    seed = int(_sys.argv[2]) if len(_sys.argv) > 2 else None
    if seed is not None:
        random.seed(seed)  # override the default 20261215 for seed studies
    run(rounds=rounds)
