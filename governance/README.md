# Diana v5 — `governance/` package

Ported from **Diana v2 pre-wipe** (winbak canonical per `~/.hermes-playground/diana_v5_assembly/CANONICAL.md`, earliest-version rule). Core logic is byte-preserved from the canonical source; only import lines were adapted. Per-module provenance (source tree + sha256) is recorded in CANONICAL.md.

Wiring contract (Task 1.6): the CIS orchestrator calls these modules through fail-open hooks — a governance failure logs and continues, it never blocks the cognitive path, with one exception: `fail_safe` gates irreversible actions.

Do not edit ported module logic without updating CANONICAL.md. Alternates (e.g. qoder's expanded `meta_cognition`) live at `~/.hermes-playground/diana_v5_assembly/alternates/` — preserved, never deleted.
