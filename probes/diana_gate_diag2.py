"""Diag v2: mirror the FIXED neural gate (union pool), tally conditions."""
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

tallies = collections.defaultdict(lambda: {"checked": 0, "n_fail": 0, "lb_fail": 0,
                                           "margin_fail": 0, "fires": 0, "last": ""})
fires_log = []
for r in range(1, 601):
    t = random.choice(TYPES)
    profile = TaskProfile(task_type=t, uncertainty_level=random.uniform(0.3, 0.8),
                          complexity=random.uniform(0.3, 0.7))
    base = CLASSIFIER.classify(profile)
    # replicate the FIXED neural path
    similar = acc.find_similar_outcomes(DESC[t], t) if (acc.neuro_symbolic and DESC[t]) else []
    engine_scores = {}
    for s in similar:
        engine_scores[s['engine']] = engine_scores.get(s['engine'], 0) + \
            s['similarity'] * (1.0 if s['success'] else 0.0) * s['quality']
    cand_pool = [c for c, _ in sorted(engine_scores.items(), key=lambda kv: kv[1], reverse=True)]
    for c in base.fallback_engines:
        if c not in cand_pool:
            cand_pool.append(c)
    prim_stats = acc._posterior_stats(base.primary_engine, t)
    mu_p = prim_stats[0] if prim_stats else 0.5
    fired = None
    for cand in cand_pool:
        if cand == base.primary_engine:
            continue
        cs = acc._posterior_stats(cand, t)
        if cs is None:
            continue
        key = (t, cand)
        tallies[key]["checked"] += 1
        mu_c, sig_c, n_eff = cs
        lb_c = mu_c - acc.BETA_Z * sig_c
        ok_n = n_eff >= acc.BETA_NMIN
        ok_lb = lb_c > mu_p
        ok_m = (mu_c - base.confidence) >= acc.BETA_MARGIN
        if not ok_n: tallies[key]["n_fail"] += 1
        elif not ok_lb: tallies[key]["lb_fail"] += 1
        elif not ok_m: tallies[key]["margin_fail"] += 1
        else:
            tallies[key]["fires"] += 1
            fired = cand
            fires_log.append(f"r{r} {t} -> {cand} (mu={mu_c:.2f} lb={lb_c:.2f} mu_p={mu_p:.2f} conf={base.confidence:.2f} n_eff={n_eff:.0f})")
            break
        tallies[key]["last"] = (f"mu={mu_c:.2f} sig={sig_c:.2f} n_eff={n_eff:.0f} lb={lb_c:.2f} "
                                f"mu_p={mu_p:.2f} conf={base.confidence:.2f}")
    sel = base if fired else acc.adapt_selection(base, t, DESC[t])
    p = SKILL[t][sel.primary_engine]
    win = random.random() < p
    q = random.uniform(0.8, 1.0) if win else random.uniform(0.0, 0.3)
    acc.record_outcome(sel.primary_engine, t, success=win, quality_score=q, task_description=DESC[t])

print("NEURAL FIRES:", len(fires_log))
for l in fires_log[:15]:
    print("  ", l)
print("\ncondition tallies by (task_type, candidate):")
for (t, c), v in sorted(tallies.items()):
    print(f"  {t:<15}{c:<12} checked={v['checked']:<4} fires={v['fires']:<3} "
          f"n_fail={v['n_fail']:<4} lb_fail={v['lb_fail']:<4} margin_fail={v['margin_fail']:<4} | {v['last']}")
