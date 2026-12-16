"""Ember's dream audit: museum checkpoints, dream cycle, round-trip identity."""
import sys, os, json, tempfile, shutil, random
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "cognitive_architecture"))
sys.path.insert(0, os.path.join(_REPO, "reasoning_engine", "hypergraph"))
sys.path.insert(0, os.path.join(_REPO, "memory_system"))
sys.path.insert(0, os.path.join(_REPO, "integration"))

random.seed(20261215)
from orchestrator import CognitiveOrchestrator
from selection import EngineSelection, TaskProfile

SCRATCH = tempfile.mkdtemp(prefix="diana_dream_")
print(f"scratch: {SCRATCH}")

print("\n=== PART A: museum checkpoint vs v3 loader ===")
orch = CognitiveOrchestrator(memory_dir=os.path.join(SCRATCH, "mem"),
                             checkpoint_dir=os.path.join(SCRATCH, "ckpt"))
ok = orch.integration.load_checkpoint(os.path.join(_REPO, "memory", "state_0.pkl"))
print(f"load_checkpoint(museum state_0.pkl) -> {ok}")
try:
    from integration.cognitive_integration import CognitiveState
    import pickle
    with open(os.path.join(_REPO, "memory", "state_0.pkl"), "rb") as f:
        flat = pickle.load(f)
    st = CognitiveState.from_dict(flat)
    print(f"CognitiveState.from_dict(flat museum record) -> OK: {type(st).__name__}, keys tolerated")
except Exception as e:
    print(f"CognitiveState.from_dict(flat) -> {type(e).__name__}: {str(e)[:110]}")

print("\n=== PART B: dream cycle on a seeded mind ===")
for i in range(6):
    orch.integration.store_state(
        module=["bayesian", "monte_carlo", "fuzzy", "genetic", "bayesian", "monte_carlo"][i],
        operation=["inference", "pi", "evaluation", "optimization", "decision", "var"][i],
        input_data={"seed": i, "data": [i, i + 1, 0, 1]},
        output_data={"result": f"res_{i}", "confidence": 0.7 + 0.05 * i},
        metadata={"phase": "wake", "probe": True})
print("neural store size:", len(orch.integration._neural_store))
dream = orch.sleep_cycle(duration=10)
print(f"memories_replayed : {dream['memories_replayed']}")
print(f"dreams_generated  : {dream['dreams_generated']}")
print(f"insights_stored   : {dream['insights_stored']}")
if dream['creativity_scores']:
    cs = dream['creativity_scores']
    print(f"creativity_scores : n={len(cs)} min={min(cs):.3f} max={max(cs):.3f}")
print(f"neural store after: {len(orch.integration._neural_store)}")
dream_states = [s for s in orch.integration.history if getattr(s, 'metadata', None) and s.metadata.get('is_dream')] if hasattr(orch.integration, 'history') else []
print(f"is_dream states in history: {len(dream_states)}")

print("\n=== PART C: round-trip identity ===")
random.seed(42)
PATTERN = [("estimation", "monte_carlo", True, 0.95), ("estimation", "bayesian", False, 0.1),
           ("decision", "bayesian", True, 0.9), ("decision", "fuzzy", False, 0.2),
           ("optimization", "genetic", True, 0.9), ("prediction", "monte_carlo", True, 0.8)]
for i in range(36):
    t, e, win, q = PATTERN[i % len(PATTERN)]
    orch.learner.record_outcome(e, t, success=win, quality_score=q, task_description=f"{t} pattern {i}")
ck = orch.save_checkpoint("dream_audit")
print(f"checkpoint: {os.path.basename(ck)}")
print(f"orchestration meta exists: {os.path.exists(ck.replace('.pkl', '_orchestration.json'))}")

rel_before = {e: round(orch.learner.get_engine_reliability_for_task(e, 'estimation'), 4)
              for e in ['bayesian', 'monte_carlo', 'genetic', 'fuzzy']}
post_before = {k: [round(x, 4) for x in v] for k, v in orch.learner._posterior.items()
               if k[1] == 'estimation'}

orch2 = CognitiveOrchestrator(memory_dir=os.path.join(SCRATCH, "mem2"),
                              checkpoint_dir=os.path.join(SCRATCH, "ckpt"))
loaded = orch2.integration.load_checkpoint(ck)
print(f"orch2.integration.load_checkpoint -> {loaded}")
print(f"orch2 history length: {len(orch2.integration.history)} (orch1: {len(orch.integration.history)})")

# does anything restore the LEARNER state?
meta_path = ck.replace('.pkl', '_orchestration.json')
meta = json.load(open(meta_path))
print(f"meta keys saved: {sorted(meta.keys())}")
print(f"learner posterior keys orch1: {len(orch.learner._posterior)} | orch2 after load: {len(orch2.learner._posterior)}")
rel_after = {e: round(orch2.learner.get_engine_reliability_for_task(e, 'estimation'), 4)
             for e in ['bayesian', 'monte_carlo', 'genetic', 'fuzzy']}
print(f"reliability(estimation) orch1: {rel_before}")
print(f"reliability(estimation) orch2: {rel_after}")
print(f"match: {rel_before == rel_after}")
grep = False
for root, dirs, files in os.walk(SCRATCH):
    for f in files:
        if f == os.path.basename(meta_path):
            grep = True
print(f"any code path reads _orchestration.json back? (file exists: {os.path.exists(meta_path)})")

shutil.rmtree(SCRATCH, ignore_errors=True)
print("\ndream audit done")
