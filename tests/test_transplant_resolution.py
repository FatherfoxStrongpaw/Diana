"""TDD — transplant-dir resolution: kill the 'works on my computer' trap.

Block 6/7 hardcoded /home/lee/.hermes-playground/diana_v5_transplant, so a
bare clone of the GitHub repo booted with governance silently absent.
Resolution order now: DIANA_TRANSPLANT_DIR env override > repo-relative
`transplant/` next to the package > legacy absolute (sanctuary).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integration.cognitive_integration import transplant_dir


def test_env_override_wins(tmp_path, monkeypatch):
    override = tmp_path / "organs"
    override.mkdir()
    monkeypatch.setenv("DIANA_TRANSPLANT_DIR", str(override))
    assert transplant_dir() == str(override)


def test_repo_relative_transplant_used_when_present(tmp_path, monkeypatch):
    monkeypatch.delenv("DIANA_TRANSPLANT_DIR", raising=False)
    # real layout: base_dir = <root>/integration, organs at <root>/transplant
    integration = tmp_path / "integration"
    integration.mkdir()
    (tmp_path / "transplant").mkdir()
    assert transplant_dir(base_dir=str(integration)) == \
        str(tmp_path / "transplant")


def test_legacy_absolute_when_nothing_else_exists(tmp_path, monkeypatch):
    monkeypatch.delenv("DIANA_TRANSPLANT_DIR", raising=False)
    integration = tmp_path / "integration"
    integration.mkdir()
    assert transplant_dir(base_dir=str(integration)) == \
        "/home/lee/.hermes-playground/diana_v5_transplant"


def test_env_override_ignored_if_bogus(tmp_path, monkeypatch):
    monkeypatch.setenv("DIANA_TRANSPLANT_DIR", str(tmp_path / "nope"))
    integration = tmp_path / "integration"
    integration.mkdir()
    (tmp_path / "transplant").mkdir()
    assert transplant_dir(base_dir=str(integration)) == \
        str(tmp_path / "transplant")
