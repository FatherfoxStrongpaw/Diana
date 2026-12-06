#!/usr/bin/env python3
"""Corpus generator: drives the real quartet engines over generated task grids
and records the I/O as xLSTM training sequences.

Design decisions (root-cause driven):
- Calls CognitiveIntegrationSystem.execute_reasoning_task — the exact operational
  path the wired system uses, so traces match production I/O.
- Serializes I/O to JSON strings; NEVER pickles callables or engine objects
  (the state_3.pkl numpy-ABI failure class).
- Seeded RNG → fully reproducible corpus.
- Output replaces memory_system/data/sequences.jsonl (original 6 records are
  regenerated first from the memory pickles, then generated tasks appended).
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent
for _p in [str(ROOT), str(ROOT / "memory_system")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_training_set import record_to_sequence  # noqa: E402

DATA = ROOT / "memory_system" / "data" / "sequences.jsonl"
N_PER_ENGINE_DEFAULT = 200

# ---- fitness functions (named, JSON-representable references) ----
# Contract: fitness_fn(population_tensor[pop, size]) -> per-individual score
# vector[pop] (maximize). Also works on a single 1-D individual.
def sphere(x):
    return -(x ** 2).sum(dim=-1 if x.dim() == 2 else 0)

def rastrigin_lite(x):
    import torch, math
    d = -1 if x.dim() == 2 else 0
    return -(10 * x.shape[d] + (x ** 2 - 10 * torch.cos(2 * math.pi * x)).sum(dim=d))

def onemax(x):
    import torch
    d = -1 if x.dim() == 2 else 0
    return (x > 0).sum(dim=d).float()

FITNESS = {"sphere": sphere, "rastrigin_lite": rastrigin_lite, "onemax": onemax}


def main():
    n_per_engine = int(sys.argv[1]) if len(sys.argv) > 1 else N_PER_ENGINE_DEFAULT
    from integration.cognitive_integration import CognitiveIntegrationSystem
    cis = CognitiveIntegrationSystem()
    rng = random.Random(42)
    t0 = datetime(2026, 11, 25, 12, 0, 0)

    # ---- start the corpus with the original 6 operational records ----
    import pickle
    records = []
    for p in sorted((ROOT / "memory").glob("state_*.pkl")):
        try:
            records.append(pickle.load(open(p, "rb")))
        except Exception as e:
            print(f"skip {p.name}: {type(e).__name__}", file=sys.stderr)

    # ---- task grids ----
    # v2 (2026-11-25, deeper corpus): wider parameter ranges and more task
    # shapes per engine. Fuzzy ranges widened to cover the full registered
    # term vocabulary (old ranges mostly landed on low/medium, so the
    # "high" terms were starved); bayesian varies num_steps and data length.
    tasks = []
    for i in range(n_per_engine):
        tasks.append(("bayesian", "inference", {
            "data": [rng.randint(0, 1) for _ in range(rng.randint(5, 120))],
            "prior": {"alpha": rng.choice([0.5, 1, 2, 5, 10, 20]),
                      "beta": rng.choice([0.5, 1, 2, 5, 10, 20])},
        }, {"num_steps": rng.choice([50, 100, 200, 300, 500])}))
    for i in range(n_per_engine):
        name = rng.choice(list(FITNESS))
        size = rng.randint(4, 24)
        tasks.append(("genetic", "optimization", {
            "fitness_function": FITNESS[name],  # real callable for the engine
            "fitness_name": name,               # JSON-serializable reference for the record
        }, {"n_generations": rng.choice([10, 20, 30, 50, 80]),
            "individual_size": size,            # forwarded via **params by execute_reasoning_task
            "bounds": [(-5.0, 5.0)] * size}))
    for i in range(n_per_engine):
        t, pr = round(rng.uniform(0, 120), 1), round(rng.uniform(0, 250), 2)
        tasks.append(("fuzzy", "evaluation", {
            "inputs": {"temperature": t, "pressure": pr},
            "rules": [
                {"conditions": [("temperature", "high"), ("pressure", "high")], "output": "increase"},
                {"conditions": [("temperature", "medium"), ("pressure", "normal")], "output": "maintain"},
                {"conditions": [("temperature", "low"), ("pressure", "low")], "output": "decrease"},
            ],
        }, {}))
    for i in range(n_per_engine // 2):
        n = rng.choice([250, 500, 1000, 2000, 5000, 10000, 20000, 50000])
        tasks.append(("monte_carlo", "pi", {}, {"n_samples": n}))
    for i in range(n_per_engine - n_per_engine // 2):
        n = rng.choice([250, 500, 1000, 2000, 5000, 10000, 20000, 50000])
        tasks.append(("monte_carlo", "normal", {}, {"n_samples": n, "dist_mean": round(rng.uniform(-5, 5), 2), "dist_std": round(rng.uniform(0.5, 3.0), 2)}))

    rng.shuffle(tasks)

    ok = fail = 0
    for i, (module, task, input_data, params) in enumerate(tasks):
        res = cis.execute_reasoning_task(module=module, task=task,
                                         input_data=input_data, params=params)
        ts = (t0 + timedelta(seconds=i)).isoformat()
        if res.get("success"):
            ok += 1
            out = json.dumps(res.get("result"), default=str)[:400]
            inp = json.dumps({k: v for k, v in input_data.items() if k != "fitness_function"},
                             default=str)
            records.append({
                "timestamp": ts, "module": module, "operation": task,
                "input_data": inp, "output_data": out,
                "metadata": {"params": {k: str(v) for k, v in params.items()},
                             "input_summary": inp[:200]},
            })
        else:
            fail += 1
            if fail <= 5:
                print(f"task {i} ({module}/{task}) failed: {res.get('error')}", file=sys.stderr)

    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w") as f:
        for i, rec in enumerate(records):
            f.write(json.dumps({
                "id": i,
                "module": str(rec.get("module", "unknown")),
                "result_summary": str(rec.get("output_data", ""))[:120],
                "tokens": record_to_sequence(rec),
            }) + "\n")

    print(f"corpus written: {len(records)} sequences ({ok} generated tasks ok, {fail} failed)")


if __name__ == "__main__":
    main()
