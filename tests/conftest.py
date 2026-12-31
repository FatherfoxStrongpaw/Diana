"""Shared fixtures for diana_v3_src tests.

Task 3.1 (ledger commits): every commit path may append to the memory
ledger. The autouse fixture points DIANA_LEDGER_PATH at a per-test tmp
file so suite runs never touch the real ~/.diana_v3/ ledger.

Portability guard: some tests exercise machine-local integration paths
(adapter manifest, identity ledger writer, scripts dir, dream checkpoints).
On a fresh clone those paths don't exist — such tests SKIP with a reason
instead of failing. On the development machine they run as before.
"""
from pathlib import Path

import pytest

_SRC_TREE = Path("/home/lee/.hermes-playground/projects/diana_v3_src")
_LOCAL_ONLY = {
    # test module -> paths that must exist for the test to be meaningful
    "test_diana_adapter.py": [],        # 12-31: adapter tests are self-contained
    "test_diana_adapter_v2_contract.py": [],  # (mock orchestrator, manifest absent -> fail-safe);
                                        # they import the IN-REPO foxcore package, so they now
                                        # run in CI/fresh clones — the old dev-tree path guard
                                        # silently skipped 14 contract tests there (carl #6290,
                                        # fixed in the 12-31 adapter-contract commit).
    "test_quarantine_fusion.py": [Path("/home/lee/.hermes-playground/scripts")],
    "test_ledger_commits.py": [Path("/home/lee/.hermes-playground/identity/ledger_write.py")],
    "test_checkpoint_load.py": [_SRC_TREE, Path("/home/lee/.diana_v3"),
                                Path("/home/lee/.hermes-playground/kingston-mirror/diana_v3")],
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        f = getattr(item, "location", (None,))[0] or ""
        mod = Path(f).name
        required = _LOCAL_ONLY.get(mod)
        if required and not all(p.exists() for p in required):
            missing = [str(p) for p in required if not p.exists()]
            item.add_marker(pytest.mark.skip(
                reason=f"machine-local paths absent on this host: {missing[0]}"
            ))


@pytest.fixture(autouse=True)
def _isolate_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("DIANA_LEDGER_PATH", str(tmp_path / "memory_ledger.jsonl"))
    yield
