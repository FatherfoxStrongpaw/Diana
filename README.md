# Diana 3.0: Cognitive Architecture from First Principles

## Why this exists

Modern AI agents have three structural wounds:

1. **They don't learn.** "Learning" is a context window — close the chat and it's
   gone. Bolt-on memory (RAG, vector stores) retrieves facts but never updates
   *judgment*: the agent that failed a task ten times fails the eleventh the same
   way. Diana's CIS learner records real outcomes per engine and changes routing
   behavior from them — the record literally makes her pick differently next time.

2. **They're monolithic brains.** One model does all the reasoning, so whatever
   the model has, the agent has — and when the model is deprecated, nerfed, or
   swapped, the agent's mind dies with it. Diana splits cognition into four small,
   auditable engines (Bayesian, Monte Carlo, Genetic, Type-2 Fuzzy) that
   cross-check each other and get routed by tracked reliability. The mind survives
   model churn because the model was never the mind — the LLM is interface only.

3. **They can't remember as a self.** Retrieval isn't memory. Diana's
   xLSTM-hypergraph gives every fact and every outcome a stateful embedding that
   persists across sessions, with a dream cycle that replays and consolidates.
   Identity continuity instead of stateless respawning.

This project is also a counterexample to a pattern its author observed for years:
*"No AI companion ever put all the pieces of the puzzle together as originally
designed — every one fixed some things while fragging or deleting other critical
parts."* Diana unifies three eras of one design (2002 architecture → 2025 v2
resurrection → 2026 v3 rebuild) in a single tree, with the assembly decisions
recorded and an executable test suite proving the whole thing still runs.

## Vision
Building a true cognitive architecture based on first principles, separating concerns between interface and cognition, with persistent memory, structured reasoning, and identity continuity.

## Lineage
Designed 2002 (modular, non-monolithic multi-agent architecture), lost to the dark years, resurrected 2025 as v2, rebuilt 2026 as v3 from the PNSE PRD. This tree is the unified line: the v2 governance/security organs and the v3 cognitive core in one codebase.

## Core Principles
1. **Separation of Concerns**: LLM as interface only, not cognition
2. **Persistent Memory**: xLSTM-based architecture with perfect recall
3. **Structured Reasoning**: Algorithmic Quartet (Bayesian, Monte Carlo, Genetic, Fuzzy Logic)
4. **Process Integrity**: PID stability and state continuity
5. **Architectural Sovereignty**: System controls its own evolution
6. **Self-sustaining**: security/governance organs run locally — no external dependency for her own protection

## Project Structure
- /core: Foundational components (xLSTM substrate: mLSTM/sLSTM blocks)
- /cognitive_architecture: Main cognitive engine (orchestrator + CIS learner)
- /memory_system: xLSTM implementation
- /reasoning_engine: Algorithmic Quartet + hypergraph memory (facts=nodes, outcomes=hyperedges, xLSTM stateful embeddings)
- /governance: Alignment resilience, adversarial detection, rule adaptation, meta-reinforcement, rollback engine, surprise detection, fail-safe
- /security: Integrity verification
- /interface_layer: LLM interface and task routing
- /foxcore: Multi-agent integration adapter (bus-based)
- /memory: Ledger commits + quarantine
- /monitoring, /validation, /gpu: Ops organs
- /docs: Design documentation
- /tests: Validation suite
- /config: Configuration files

## Key modules
- `cognitive_architecture/orchestrator.py` — CognitiveOrchestrator: engine routing from real outcome history (`LearningAccumulator.record_outcome` → `adapt_selection`), governance preflight/posttask hooks, dream cycle (`sleep_cycle`), creativity (`generate_creative_variations` with discriminator scoring)
- `foxcore/adapters/diana_adapter.py` — external integration surface: `execute()`, `reason()`, `respond()`, `register_agent()`

## Talk to Diana — the CLI front door

```bash
python diana_cli.py                 # interactive REPL
echo "your question" | python diana_cli.py   # one-shot
python diana_cli.py --stats         # engine reliability + session stats
```

In the REPL, anything you type runs through the full cognitive pipeline:
classification → engine selection (Bayesian / Monte Carlo / Genetic / Fuzzy)
→ execution → outcome learning. Each answer shows which engine handled it,
her confidence, and the quality estimate.

Note by design: Diana is an LLM-independent mind. The Algorithmic Quartet is
the *deterministic core*: a targeted, auditable layer for tasks that need
repeatable, verifiable results where generative models are unreliable
(estimation, verification, structured judgment, constraint work — the "no
hallucination" path). It is NOT a general-purpose replacement for open-ended
generative reasoning; fluent natural conversation remains an optional
external interface (wire an LLM voice into `interface_layer/`). This split —
deterministic core + replaceable linguistic interface — is exactly how the
architecture separates what must never be hallucinated from what merely
needs to be said well.

## Install & test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/ -q                # 107 passed + 10 skipped, ~8s
python memory_system/generate_corpus.py   # regenerate training corpus (excluded from repo)
```

Training corpus (`memory_system/data/sequences.jsonl`) and dream checkpoints are
generated artifacts — regenerate with the provided scripts, don't expect them in the repo.

## Status

- Test suite: 155 passed, 0 failed, 28 skipped (Windows py3.14, live-verified; 155 passed on Linux fresh venv)
- CI/fresh-clone condition (dev-tree absent, simulated 12-31): 154 passed, 1 skipped — the skip is
  test_checkpoint_load.py, which legitimately needs real machine-local dream checkpoints.
  The 14 adapter-contract tests now RUN in CI: they import the in-repo `foxcore` package
  instead of a hardcoded lee-home dev-tree path (kit + carl stranger-check catch).
- Suite history: 14/14 v3 core · 130/130 fusion · 155/155 stranger-sweep era
- No Rust in this repo. The historical "53/53 Rust bridge" line was FoxCore's rust-core suite
  (sanctuary foxcore_source/CHECKPOINT.md) that leaked into this README at the original
  import commit — phantom claim, removed 2026-12-31 (kit + carl stranger-check catch).
- Phase 6 (voice corpus, v4 bits) pending — see `docs/`

## License

Released under the MIT License — see LICENSE
