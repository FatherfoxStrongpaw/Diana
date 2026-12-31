"""Re-export shim — CANONICAL source lives in ../transplant/episodic_memory_v5.py.

Twin-canonicalization (carl + kitfox stranger deep-dives 2026-12-31,
sentinel tasking #6282): governance/ and transplant/ carried copies of this
module — drifted (outcome_ledger, 53 lines) or byte-identical but
divergence-waiting. Different runtime lanes insert both directories on
sys.path, so the bare-name import race decided which copy you got.

This shim is import-order-PROOF: whatever way we are loaded (bare name via
sys.path, or as governance.episodic_memory_v5), we execute the canonical transplant
source INTO THIS MODULE'S OWN NAMESPACE. One source of truth, one module
instance, no circular import, no duplicate state. Edit transplant/ only.
"""
import os as _os

_CANON = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "transplant", "episodic_memory_v5.py")
if not _os.path.isfile(_CANON):  # pragma: no cover — repo layout broken
    raise ImportError(
        f"{__name__}: canonical twin missing at {_CANON} — "
        "this shim intentionally refuses to carry its own copy.")

with open(_CANON, "r", encoding="utf-8") as _f:
    exec(compile(_f.read(), _CANON, "exec"), globals())
