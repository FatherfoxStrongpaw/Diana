"""Instrumented rerun: name the estimation-poisoning mechanism."""
import sys, os, random, collections
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "cognitive_architecture"))
sys.path.insert(0, os.path.join(_REPO, "reasoning_engine", "hypergraph"))

from selection import EngineSelection, TaskProfile
from continual_learning import LearningAccumulator
from orchestrator import TaskClassifier

random.seed(20261215)
SKILL = {
    "estimation":     {"monte_carlo": 0.90, "bayesian": 0.55, "genetic": 0.40, "fuzzy": 0.50},
    "decision":       {"bayesian": 0.90, "fuzzy": 0.60, "monte_carlo": 0.50, "genetic": 0.45},
    "classification": {"fuzzy": 0.85, "bayesian": 0.70, "monte_carlo": 0.40, "genetic": 0.50},
    "optimization":   {"genetic": 0.90, "monte_carlo": 0.60, "bayesian": 0.40, "fuzzy": 0.45},
    "prediction":     {"bayesian": 0.75, "monte_carlo": 0.70, "fuzzy": 0.50, "genetic": 0.40},
}
TYPES = list(SKILL)
CLASSIFIER = TaskClassifier()
DESC = {t: f"{t} task: work a {t} problem" for t in TYPES}

acc = LearningAccumulator()
base_dist = {t: collections.Counter() for t in TYPES}
mc_est_play = []   # (round, baseline, routed, win)

for r in range(1, 301):
    t = random.choice(TYPES)
    profile = TaskProfile(task_type=t, uncertainty_level=random.uniform(0.3, 0.8),
                          complexity=random.uniform(0.3, 0.7))
    base = CLASSIFIER.classify(profile)
    base_dist[t][base.primary_engine] += 1
    sel = acc.adapt_selection(base, t, DESC[t])
    p = SKILL[t][sel.primary_engine]
    win = random.random() < p
    q = random.uniform(0.8, 1.0) if win else random.uniform(0.0, 0.3)
    if t == "estimation" and (sel.primary_engine == "monte_carlo" or base.primary_engine == "monte_carlo"):
        mc_est_play.append((r, base.primary_engine, sel.primary_engine, win))
    acc.record_outcome(sel.primary_engine, t, success=win, quality_score=q, task_description=DESC[t])
    if r in (50, 100, 200, 300):
        est = {e: (sum(1 for _ in [0]), ) for e in []}  # placeholder
        print(f"--- after round {r} ---")
        for tt in ("estimation", "classification"):
            plays = {e: len(acc.success_history_by_type.get(e, {}).get(tt, [])) for e in SKILL[tt]}
            means = {e: round(acc.get_engine_reliability_for_task(e, tt), 2) for e in SKILL[tt]}
            print(f"  {tt:<15} plays={plays} means={means}")

print("\nBASELINE distribution by type (classifier's static picks under sampled profiles):")
for t in TYPES:
    print(f"  {t:<15} {dict(base_dist[t])}")

print("\nestimation rounds where monte_carlo was baseline or routed (round, baseline, routed, win):")
for row in mc_est_play[:25]:
    print("  ", row)
print(f"  ... total such rounds: {len(mc_est_play)}")
