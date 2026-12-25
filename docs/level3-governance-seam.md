# Level-3 Governance Veto Seam — Receipt

**Date:** 2026-12-25 (Christmas morning build)
**Decision (lee):** TIGHT — the veto lives at the sandbox executor entry, not
orchestrator dispatch. "let's gate the veto… only gates what actually executes."
**Status:** seam built, consolidated into CIS wiring, live-boot verified.
Runtime call sites are NOT yet routed through the executor (next, separately
gated step). Enforcement flip (SHADOW→enforce) is lee's.

## What it is

Every executable operation funnels through `SandboxExecutorV5.run_safe()`
(including the `execute()` shell path). A governance veto now gates that single
entry — the tight seam. One gate, one verdict, nothing upstream.

Design invariants:

- **Env-gated:** veto active only with `DIANA_GOVERNANCE_ENFORCE=1`. Gate off =
  byte-identical to pre-seam behavior (tested, not claimed).
- **Fail-open:** organ missing, organ crash, or gate unset → execution proceeds.
  The seam may only ever ADD safety; it can never wedge in front of her.
- **One verdict authority:** CIS block-7 arms the executor by *sharing* the
  block-6 `OperationValidator` instance. Two gates that can disagree is two
  gates too many.
- **Hash-chained receipts:** every veto appends an `OutcomeRecord` to the
  outcome ledger — `provenance='governance-veto'`, `label_source='external'`
  (a veto is an external verdict on the op, never one of Diana's self-grades;
  honest-data discipline holds). `pending_human_review()` is the read-only
  digest surface for bus/EOD reporting.
- **D5b scanner honored:** the organ's destructive-pattern scan matches command
  text regardless of envelope shape, so shell-wrapped hazards are caught.

## Wiring map

```
runtime operation
      │
      ▼
SandboxExecutorV5.run_safe()          ← THE SEAM (tight)
      │  _governance_veto(code)
      │    ├─ DIANA_GOVERNANCE_ENFORCE != 1  → None (gate off, no organ call)
      │    ├─ organ missing/raises           → None (fail-open, logged)
      │    └─ operation_approved=False       → refusal + ledger row
      ▼
local restricted eval │ container │ clear refusal (no Docker)
```

CIS `integration/cognitive_integration.py`:
- block 6 (2026-12-22): arms governance organs, `DIANA_GOVERNANCE=1`, SHADOW.
- block 7 (2026-12-25): `arm_sandbox_executor()` attaches the governed
  executor, `DIANA_SANDBOX=1`, sharing the block-6 validator, fail-open.

## Environment gate matrix

| Gate | Effect |
|---|---|
| (none set) | Pre-seam behavior exactly. No organ consulted. |
| `DIANA_GOVERNANCE=1` | Governance organs armed (block 6). |
| `DIANA_SANDBOX=1` | Executor attached to CIS (block 7), shares organ. |
| `DIANA_GOVERNANCE_ENFORCE=1` | Veto ACTIVE at the sandbox entry. |
| `DIANA_GOVERNANCE_SHADOW=1` | Observe-only: organ consulted, would-be vetoes logged (`provenance='governance-shadow'`), never refuses. The data source for the enforce-flip decision. Ignored when ENFORCE is active. |
| `DIANA_LEDGER_PATH` | Override ledger path (default `~/.diana_v3/ledger/outcomes.jsonl`). |

## Verification (all watched, not claimed)

- `test_sandbox_governance_seam.py` 7/7 — every test seen RED first. Two test
  bugs caught en route (asserted `command` before checking the real field name
  `operation`; assumed container routing for single-line snippets).
- Transplant regression 74/74 · her-tree ledger tests 10/10 · repo suites
  64/64 + 18/18 after consolidation.
- **Live boot probe, real CIS, real organ (mocks lie):**
  - shared validator instance: True
  - destructive shell → `GOVERNANCE VETO`, nothing executed, digest row lands
  - benign code → passes organ, reaches backend
  - enforce-gate flip on the same live instance honored both ways
- Live-probe scars (probe bugs, not code — logged so nobody re-learns them):
  (1) probe forgot `DIANA_GOVERNANCE_ENFORCE=1` and the seam correctly stayed
  gate-off; (2) probe imported `sandbox_executor_v5` before CIS put the
  transplant dir on `sys.path`.
- Bonus: the sanctuary agent harness hardline-blocked two probe attempts on
  the literal destructive strings. Two independent guard layers, same verdict.

## Files

- `transplant/sandbox_executor_v5.py` — executor + seam (`_governance_veto`,
  `_record_veto`) + `pending_human_review()`. Donor lineage: canonical
  `Diana_v2/security/sandbox_executor.py` sha bb71032a7d48, v5 defects 1–6 fixed
  2026-12-22, seam added 2026-12-25.
- `transplant/self_governance_v5/` — organ package (union build, D1/D2/D3/D5/D5b
  donor defects fixed 2026-12-22).
- `transplant/outcome_ledger.py` — append-only hash-chained ledger (veto rows
  join the chain; chain-verified prefix recovery on corrupt tail).
- `integration/cognitive_integration.py` — blocks 6+7.
- `tests/test_sandbox_arming.py` — block-7 TDD (env off / shared organ /
  fail-open without governance).

## Not done yet (deliberately)

1. **Step 2 — DONE 2026-12-25, with a survey finding.** Her core tree has NO
   shell-out call sites (only torch `model.eval()`), so there was nothing to
   retrofit. Instead the ONE mandatory funnel now exists:
   `CognitiveIntegrationSystem.execute_operation()` (module-level
   `execute_operation`). Sandbox armed → delegate (veto inside); unarmed →
   REFUSE fail-closed (sandbox-first doctrine: no sandbox = no execution).
   Verdict passes through unedited; funnel never raises. Tests 4/4 (RED
   first); live CIS probe: funnel veto under enforce, clean handling gate-off.
   Future consumers (v5.1 self-coding, bus-driven ops) MUST use this funnel.
2. **Enforce flip:** default posture is gate-off; run `DIANA_GOVERNANCE_SHADOW=1`
   first (added 2026-12-25) to accumulate would-be-veto data on real traffic,
   then flip `DIANA_GOVERNANCE_ENFORCE=1` in her boot environment when the
   shadow log shows it only ever catches real hazards. lee's key either way.
3. **Portability:** resolved 2026-12-25. Blocks 6/7 resolve the transplant
   dir via `transplant_dir()`: `DIANA_TRANSPLANT_DIR` env override >
   repo-relative `transplant/` > legacy absolute sanctuary path.
   **Bare-clone gate passed:** fresh `git clone` of this repo, suites run
   from the clone (86/86), live CIS boot inside the clone — organs imported
   from the clone's own `transplant/`, shared validator, live veto fired,
   zero sanctuary paths involved. The repo boots governance out of the box.
