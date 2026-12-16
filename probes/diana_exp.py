"""Ember's CIS-learner experiment on Diana 3.0 (read-only, scratch).

Q1: does remembered failure actually change routing? (README claim #1)
Q2: does the new margin gate refuse to flip on thin evidence?
Q3: Gemini's find — record_outcome with an unknown engine — still fixed?
"""
import sys, os
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "cognitive_architecture"))
sys.path.insert(0, os.path.join(_REPO, "reasoning_engine", "hypergraph"))

from selection import EngineSelection, TaskProfile
from continual_learning import LearningAccumulator
from orchestrator import TaskClassifier

def fresh():
    return LearningAccumulator()

def sel(engine="bayesian", conf=0.8):
    return EngineSelection(primary_engine=engine, rationale="baseline classifier pick",
                           confidence=conf, fallback_engines=["monte_carlo", "genetic", "fuzzy"])

print("=== Q2 first: THIN evidence (1 success vs baseline 0.8 confidence) ===")
acc = fresh()
acc.record_outcome("monte_carlo", "estimation", success=True, quality_score=1.0,
                   task_description="Estimate a value by simulation")
out = acc.adapt_selection(sel("bayesian", 0.8), "estimation",
                          task_description="Estimate a value by simulation")
print(f"primary after 1 win: {out.primary_engine}  rationale: {out.rationale[:90]}")

print()
print("=== Q1: STRONG evidence (12 bayesian failures vs 10 monte_carlo wins) ===")
acc = fresh()
for i in range(12):
    acc.record_outcome("bayesian", "estimation", success=False, quality_score=0.0,
                       task_description="Estimate a value by simulation")
for i in range(10):
    acc.record_outcome("monte_carlo", "estimation", success=True, quality_score=0.97,
                       task_description="Estimate a value by simulation")
out = acc.adapt_selection(sel("bayesian", 0.8), "estimation",
                          task_description="Estimate a value by simulation")
print(f"primary after track record: {out.primary_engine}")
print(f"rationale: {out.rationale}")
print(f"confidence: {out.confidence:.3f}  fallbacks: {out.fallback_engines}")

print()
print("=== same track record, but the task description is DISSIMILAR ===")
out2 = acc.adapt_selection(sel("bayesian", 0.8), "estimation",
                           task_description="Plan a wedding seating chart")
print(f"primary: {out2.primary_engine}  rationale: {out2.rationale[:90]}")

print()
print("=== Q3: Gemini's find — unknown engine in record_outcome ===")
try:
    acc.record_outcome("unobtainium_engine", "estimation", success=True, quality_score=0.9)
    print("OK: no KeyError; unknown engine accepted and tracked")
    print(f"   reliability('unobtainium_engine') = {acc.get_engine_reliability('unobtainium_engine'):.3f}")
except KeyError as e:
    print(f"REGRESSION: KeyError {e}")

print()
print("=== bonus: TaskClassifier on my three CLI questions ===")
tc = TaskClassifier()
for desc, prof in [
    ("Should I deploy this change to production on Friday the 13th?",
     TaskProfile(task_type="decision", uncertainty_level=0.7, complexity=0.4)),
    ("Estimate the probability of rain tomorrow using simulation",
     TaskProfile(task_type="estimation", uncertainty_level=0.6, complexity=0.5)),
    ("Is this statement mostly true: the sky is cloudy",
     TaskProfile(task_type="classification", uncertainty_level=0.4, complexity=0.3)),
]:
    s = tc.classify(prof)
    print(f"  [{prof.task_type:>14}] -> {s.primary_engine:<12} conf={s.confidence:.2f} :: {desc[:50]}")
