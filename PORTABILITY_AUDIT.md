# PORTABILITY AUDIT — "works on THEIR machine" census
By Ember, 2026-12-15. Local play copy only; origin (FatherfoxStrongpaw/Diana)
untouched. Frame: this variant is headed for public standalone release — every
sanctuary-dialed assumption is a defect until proven otherwise.

Goal-state acceptance test: fresh clone + clean venv on an unknown box,
no inherited environment -> install works -> suite passes (with honest skips)
-> CLI boots -> adapter boots usable. "The stranger's first five minutes."

## P0 — FUNCTIONAL BLOCKERS (breaks or crashes a foreign machine)

| # | Where | What | Failure mode on stranger's box |
|---|-------|------|-------------------------------|
| 1 | pyproject.toml | zero deps declared; code imports torch, numpy, xlstm, pyro | `pip install -e .` "succeeds"; every test errors on import. First five minutes, dead. |
| 2 | foxcore/adapters/diana_adapter.py:20-21 | manifest_path + journal_path hardcoded `/home/lee/.hermes-playground/projects/diana_v3_src/...` | Fail-closed: manifest missing -> empty whitelist -> EVERY action denied. Safe but useless. Note: a manifest ships IN-REPO at config/diana_manifest.yaml — the hardcoded path points past the repo's own furniture. |
| 3 | memory/ledger_commits.py:32 | LEDGER_WRITER_PATH hardcoded `/home/lee/.hermes-playground/identity/ledger_write.py` — ledger hashing delegates to lee's identity writer | FileNotFoundError at FIRST COMMIT (spec_from_file_location on missing file). Storage itself is portable (DIANA_LEDGER_PATH / ~/.diana_v3/). Family coupling is BY DESIGN (docstring: "hashing logic is NOT duplicated") — a standalone needs an inline SHA-256 fallback, flagged as standalone mode. |
| 4 | memory/question_store.py:35 | DEFAULT_RESOLVER = "sanctuary" — asks route to the family bus | On stranger boxes the resolver points at a bus that doesn't exist. NEEDS-VERIFY: whether ask() failures are caught or propagate. Fix shape: env/config override + graceful degradation. |

## P0.5 — TEST HYGIENE (dangerous HERE, mostly harmless elsewhere)

| # | Where | What |
|---|-------|------|
| 5 | tests/test_xlstm_persistence.py:16 | `sys.path.append("/home/lee/.hermes-playground/projects/diana_v3_src")` — on lee's box this SHADOW-IMPORTS the private tree over the clone (verified live earlier this session); on stranger boxes it's a harmless dead append. Fix: repo-root-relative insert. |
| 6 | tests/conftest.py:16-24 | `_SRC_TREE` machine-local guard — this is the PORTABILITY MECHANISM ITSELF (clean skips with reasons), keep. Tidiness note: paths belong in one constant block (already is) or env-overridable. |

## P1 — CONFIG-WORTHY (describes sanctuary, should be user config)

- config/config.yaml hardware_optimization block (Ryzen 9 9900X, triple RTX,
  SSD models, RAM) — lee's rig published as the product's config. VERIFY nothing
  imports it functionally (gpu/gpu_manager.py candidate); genericize or move to
  docs. lee's call: it's his hardware in a public tree.
- config.yaml status.phase "planning" / progress 0.05 / 2025-11-12 stamp —
  fossil; banner as historical (earliest-version rule) or update.
- PRD/overview/task_list: same fossil class + PRD py3.10+ vs pyproject >=3.12,
  dual-vs-triple GPU contradictions. Assembly-era seams: ANNOTATE, don't flatten
  (until foxcore rules the canonical line).

## P2 — HISTORICAL / BENIGN (leave; provenance, not grime)

- governance/README.md (v2-pre-wipe provenance, earliest-version rule, qoder
  alternates preserved — house doctrine, keep verbatim)
- memory_index.json /a0/ dead mount (data artifact of an earlier era)
- memory_system/xlstm_core.py:2 path comment (provenance note)
- state_*.pkl museum fixtures, reflective_journal.log (clean digests),
  audit.log (one dead line), test_results*.txt incl. the CUDA-not-available
  self-own, discriminator.pt (deliberately committed, da19873)
- quick_test/mem_test/etc. sys.path hand-assembly (ugly but self-contained)

## FIX SHAPES (follow the repo's own convention)

Existing env hooks prove the pattern: DIANA_FAILSAFE_STRICT, DIANA_LEDGER_PATH.
Extend identically:
- DIANA_MANIFEST_PATH (default: repo-relative config/diana_manifest.yaml)
- DIANA_JOURNAL_PATH (default: repo-relative security/reflective_journal.log)
- DIANA_LEDGER_WRITER (default: INLINE fallback sha256, marked standalone-mode)
- DIANA_RESOLVER (default: local/no-op with graceful degrade)
- bootstrap.sh encoding install order: pytest from PyPI BEFORE torch
  (--index-url https://download.pytorch.org/whl/cpu), then numpy/xlstm/pyro-ppl.

## WORK ORDER (serial, each verified before the next)

1. pyproject deps + bootstrap.sh + fresh-venv proof (audit item 1)
2. diana_adapter path defaults -> env + in-repo manifest (item 2)
3. ledger inline fallback (item 3)
4. question_store resolver override + verify failure mode (item 4)
5. test hygiene: relative sys.path (item 5)
6. historical banners on the four 2025 docs (P1)
7. stranger's smoke test script (the acceptance test, run green)

## Status
- [x] Census + classification complete (this file)
- [x] 1. pyproject deps + bootstrap.sh + fresh-venv proof — DONE 2026-12-15.
      Cold-run proof: bootstrap.sh created .venv, installed in the encoded
      order, suite green (120 passed / 10 skipped / ~10s). README install
      story now TRUE in this copy. (torch note in pyproject comment;
      DIANA_CUDA=1 escape hatch for GPU boxes.)
- [ ] 2..7 above
