# Diana 3.0: Cognitive Architecture from First Principles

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

Note by design: Diana is an LLM-independent mind — the quartet IS the cognition.
Plain English is *processed* (routed, reasoned over, learned from), but natural
conversation requires wiring an LLM voice into `interface_layer/` — which is
exactly how the architecture separates interface from cognition.

## Install & test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/ -q                # 87 tests, ~22s
python memory_system/generate_corpus.py   # regenerate training corpus (excluded from repo)
```

Training corpus (`memory_system/data/sequences.jsonl`) and dream checkpoints are
generated artifacts — regenerate with the provided scripts, don't expect them in the repo.

## Status

- Test suite: 87 passed
- Suite history: 14/14 v3 core · 130/130 fusion · 53/53 Rust bridge
- Phase 6 (voice corpus, v4 bits) pending — see `docs/`

## License

Released under the MIT License — see LICENSE
