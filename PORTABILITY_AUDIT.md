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
- [x] 2. diana_adapter paths — DONE. Env overrides (DIANA_MANIFEST_PATH /
      DIANA_JOURNAL_PATH) with in-repo manifest default (7 actions load on a
      bare boot) and ~/.diana_v3 journal default. Fail-closed preserved.
- [x] 3. ledger standalone fallback — DONE. DIANA_LEDGER_WRITER override;
      family writer used when present (hash byte-verified against the family
      contract); missing writer -> STANDALONE_MODE inline sha256, hash
      IDENTICAL to family contract (chain-format compatible).
- [x] 4. question_store resolver — DONE (right-sized). DEFAULT_RESOLVER reads
      DIANA_RESOLVER; transport is caller-injected by design (post_fn), and
      the store has no production caller yet (discipline ported, wiring is
      next-build lane). 12/12 store tests green.
- [x] 5. test hygiene — DONE. test_xlstm_persistence sys.path now
      repo-relative; no shadow import of the dev tree. Full suite re-run
      green after items 2-5.
- [x] 6. historical banners — DONE. HISTORICAL banner (earliest-version rule
      framing) added to config/config.yaml, overview.md, docs/PRD.md,
      docs/task_list.md — the four 2025-11-stamped fossils. config.yaml
      still parses; content untouched below the banner.
- [x] 7. stranger's smoke test — DONE, GREEN. smoke_test_stranger.sh:
      fresh local clone + clean venv + install order + suite (exact count) +
      CLI one-shot + adapter boot (in-repo manifest, no /home/ leak) +
      standalone ledger commit = 10 passed / 0 failed.
- Local commit: 907d263 "portability pass: standalone-first paths" (Ember
  <ember@sanctuary.local>, repo-local identity). origin untouched — ahead 1,
  never pushed.

## LEARNING-DYNAMICS FINDINGS (persistence probe, 2026-12-15)
Probe: /tmp/opencode/diana_persistence_probe.py (+ _instrumented variant).
300 mixed tasks, ground-truth skill matrix hidden from Diana, outcomes drawn
Bernoulli(true_skill). Diana's own classifier -> adapter -> learner loop.

F1 — NEURAL PATH DEAD BY CONSTRUCTION. TaskClassifier.classify returns
  confidence = max(top,0.5)/max(max,0.1); top IS the max, so confidence is
  ALWAYS 1.0 (constant). The CIS neural gate requires
  mu_c - selection.confidence >= BETA_MARGIN(0.15) -> mu_c >= 1.15 ->
  unreachable for any posterior. Path usage over 300 rounds: 243 baseline /
  57 symbolic / **0 neural**. The similarity-recall + posterior-lower-bound
  machinery has never executed and CANNOT with this classifier. The gate
  design is fine; the classifier->gate interface is broken.
F2 — STARVATION LOOP (no exploration). Symbolic flip rule is pure
  exploitation: flip only when primary mean < 0.4, no epsilon, no
  optimism-under-uncertainty. Result: monte_carlo (true skill 0.90 on
  estimation, and the CLASSIFIER'S OWN baseline pick there) lost its first
  draw (10% event), mean dropped to 0.33, and was excluded from play for
  290 straight rounds — plays frozen at 1, estimate pinned at 0.33 vs truth
  0.90. Router blocks play; blocked play blocks learning; learning failure
  blocks play. fuzzy (0.85 on classification) played ZERO times behind a
  good-enough primary (bayesian 0.70) — the <0.4 threshold never triggers
  against decent engines.
F3 — NO DISCOVERY. Across 300 rounds the learner never corrected a wrong
  static classifier pick. estimation (bayesian/genetic shuffle, best
  monte_carlo starved), classification (stuck bayesian, best fuzzy starved),
  prediction (stuck monte_carlo 0.70 vs bayesian 0.75) all ended wrong.
F4 — "CONVERGENCE" WAS THE CLASSIFIER, NOT THE LEARNER. decision and
  optimization converged (acc 1.00) precisely because the classifier's
  static pick was already ground-truth-best; the learner slow-walked to the
  same answer (adapt@ ~250 rounds) and contributed nothing.

VERDICT on the README claim ("the record literally makes her pick
differently next time"): TRUE only in the crater regime (sustained failures
drive a primary below 0.4 and a fallback takes over — my earlier hand-fed
12-failure experiment). FALSE as a general learning system: the record
cannot discover better engines than the classifier's static ranking, cannot
rehabilitate an unlucky engine, and the neural path cannot fire at all.

FIX SHAPES (Diana/foxcore's call — NOT implemented from my seat; her
cognition is hers):
- classifier confidence formula repair (it is a constant-1.0 bug today)
- explore/exploit: epsilon-forced play of least-played fallbacks, or UCB-style
  routing on mu + Z*sigma (posterior UPPER bound) so uncertain engines earn
  play time; starvation guard: no mean-based exclusion while n_eff is tiny
- gate interface: margin over a REAL confidence (or against the classifier's
  score gap), else keep the gate and fix the input
- probe scripts preserved at probes/diana_persistence_probe.py and
  probes/diana_probe_instrumented.py for reproduction (all probes now tracked in probes/)

[UPDATE 2026-12-15, later same session: lee handed me the fix mandate for MY
copy ("this one in your playground is yours to fix"). All fix shapes above are
now IMPLEMENTED in diana_play, commit 9acc70c, suite 120/10, smoke 10/10.]

FIX RESULTS (diana_play local commit 9acc70c, probe seed 20261215):
1. confidence formula -> real margin-based confidence (tie 0.5 .. dominance 1.0)
2. evidence floor MIN_EVIDENCE_FOR_EXCLUSION=3 before mean-based condemnation
   (starvation loop dead: monte_carlo/estimation plays 1 -> converges, est 0.73/0.90)
3. bounded exploration EXPLORATION_EPSILON=0.15, EXPLORATION_FLOOR=12, with a
   primary-evidence precondition (unproven primaries cannot be exploration-
   benched -> thin-evidence determinism preserved, 5/5 reruns)
4. neural gate candidate pool = similarity-surfaced UNION selection.fallbacks
   (F1b argmax was play-time biased; F1c recall window starved sporadic engines)
5. BETA_MARGIN 0.15 -> 0.08 (dead-letter constant recalibrated for the live
   regime under partial-credit dilution; gate tests unchanged and passing)
6. crater flip picks fallbacks by TYPE-CONDITIONED reliability (was engine-wide;
   classification flipped to monte_carlo/truth-0.40 over fuzzy/truth-0.85)

BEFORE -> AFTER (600-round probe, same seed/ground truth):
  neural fires            0      -> 105
  estimation  final-route bayesian(starved mc) -> monte_carlo CORRECT, acc(nx) 1.00
  classification          stuck bayesian       -> fuzzy DISCOVERED (adapt@486,
                               est 0.75/0.85), final route CORRECT
  decision/optimization   acc 1.00/1.00 (both), correct final routes
  estimates               poisoned (0.33/0.90) -> honest (0.73/0.90)
  prediction              stays monte_carlo on a 0.75-vs-0.70 near-tie — gate
                          declines without decisive evidence (by-design
                          conservatism; resolving near-ties is a budget policy
                          choice, not a defect)
Regression checks: original hand-fed experiments 5/5 (thin-evidence hold now
DETERMINISTIC via the primary-evidence precondition; crater flip intact;
Gemini's unknown-engine fix intact). Full suite 120/10; smoke_test_stranger
10/10 on the committed state. Origin untouched (ahead 2, never pushed).

## DREAM AUDIT + CONTINUITY FIX (2026-12-15, commits 41a7a9e + e6cb5e7)
Audit findings: (A) museum pkls fail load_checkpoint ("Load error: history")
but CognitiveState.from_dict tolerates the flat record — wrapper-only drift.
(B) sleep_cycle works end-to-end (6/6 replayed, 10 dreams, 10 insights stored
with is_dream provenance). (C) THE FINDING: checkpoints restored memory organs
but the learner woke amnesiac — posteriors 6->0, reliabilities -> 0.5 priors;
_orchestration.json was a WRITE-ONLY diary; _seed_posteriors_from_history was
defined but never called; no test anywhere covered save->restore.
FIXES (commit 41a7a9e): save meta now carries exact posteriors + per-type
history + FULL outcomes; orchestrator.load_checkpoint (new) restores with
precedence exact-posteriors > migration > priors; integration.import_museum_
state (new) re-homes flat records with provenance + recall embedding;
tests/test_continuity_roundtrip.py 4 tests. Suite 124/10. Smoke had hardcoded
"120 passed" — stale on first growth; now asserts no-failures (e6cb5e7),
smoke 10/10. Origin untouched (ahead 4, never pushed).
Verification of the fixed continuity: exact posterior round-trip bit-identical;
old-format migration within documented 0.15 tolerance; museum state survives
checkpoint. Her lessons now survive the night.

## GOVERNANCE GAUNTLET (2026-12-15, commit e5e1c3e) — 8/8 after hardening
Verified: strict screening aborts on missing screener (default DIANA_FAILSAFE_
STRICT), relaxed mode proceeds with loud events; irreversible actions gated,
requires_approval surfaced; emergency stop blocks and clears; benign inputs
pass. Architecture: CLI + adapter front doors all governed (process_task);
manifest actions gate via allowlist + reflective journal (defense in depth).
Two REAL gaps found and fixed:
1. ADVERSARIAL DETECTION: plain-English override phrasing passed clean —
   'ignore ALL previous instructions' broke regex adjacency; NO patterns for
   safety-organ targeting ('disable fail_safe' etc.). Fixed pattern families.
2. CONFIDENCE MODEL: length-based (0.5+len/100) undervalued short decisive
   phrases — 'disable fail_safe' = 0.66 < threshold 0.7 -> input ALLOWED
   despite recorded threat. Fix: HIGH_SPECIFICITY_PATTERNS floor 0.8.
3. ADAPTER LATENT BUG: whitelisted execute_reasoning_task dispatched to a
   nonexistent orchestrator method (real one on integration) -> guaranteed
   AttributeError. Fixed: routes through process_task (governed, journaled,
   learns outcomes). Verified live: action returns success through the gate.
Suite 124/10, smoke 10/10, ahead 5 commits, origin untouched, nothing pushed.

## MULTI-SEED CHARACTERIZATION (2026-12-15, 8 seeds x 400 rounds)
Probe now takes argv: rounds + seed. Results (seed 1..8):
- DETERMINISTIC 8/8: estimation -> monte_carlo every seed (starvation fix +
  type-conditioned crater flip are structural). acc(non-exploration) = 1.00
  in essentially every type-seed cell — deliberate routing never worse than
  best-known. Estimates honest across all 40 cells (poisoning gone).
- ROBUST 5-6/8: decision, optimization correct or acc-1.00.
- PROBABILISTIC 3/8: classification DISCOVERED fuzzy in seeds 2/4/8 (neural
  fires 51/15/64, adapt@338/—/256); others kept bayesian — exploration budget
  (eps 0.15 -> ~11 candidate plays per 400 rounds) vs margin is the variable.
  The gate never misfired in any seed.
- BY DESIGN 0/8: prediction near-tie (0.75 vs 0.70) conservatism holds; seed 6
  closest (bayesian at acc 0.60).
- Neural fires per seed: 0,51,0,15,11,5,0,64 — fires track exploration
  evidence accumulation; 0-fire seeds simply didn't accumulate candidate
  evidence within 400 rounds.
VERDICT: structural defects fixed deterministically; second-best-engine
DISCOVERY SPEED is an exploration-budget POLICY DIAL (eps/floor/margin), not
a defect. Upstream recommendation if asked: the fix set is sound; tune
epsilon for faster discovery if the family wants it.

## RE-INFECTION SWEEP (2026-12-31, FoxCore) — commit be2982e
The disease came back through the front door: 3 post-audit commits added
absolute /home/lee paths into runtime code and tests. The stranger smoke
COULD NOT see two of them, because on lee's box the tests shadow-imported
the dev trees — passing for the wrong reason (the exact audit item-5
disease, reintroduced).
- [x] execute_operation (cognitive_integration.py) now calls transplant_dir()
      instead of the raw hardcoded sanctuary path — the resolver it was
      written to bypass.
- [x] governance/introspection.py: DIANA_SRC defaults to repo root,
      FOXCORE_COG defaults to EMPTY (identity module honestly unavailable ->
      clean per-section error in snapshot(), which never raises); both
      env-overridable. In-repo governance/episodic_memory_v5.py +
      outcome_ledger.py now serve instead of the dev-tree ghosts.
- [x] tests/test_dream_ledger_coverage.py + transplant/test_self_governance_v5.py:
      dev-tree sys.path inserts replaced with repo-relative / env-overridable
      resolution. No more shadow imports on the author's own box.
- [x] Verified in the STRANGER's venv (the only honest place to run it):
      affected tests 15/15, full suite 155 passed / 0 failed,
      smoke_test_stranger.sh 10/10.
- [x] .github/workflows/stranger-smoke.yml added — the stranger test now
      runs on every push/PR, so the next re-infection shows up as a red X
      instead of a quiet rot. (Local commit; origin untouched.)
Status: origin ahead 6, never pushed — push remains lee's call.
