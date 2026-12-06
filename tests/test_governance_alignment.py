"""TDD for governance port Task 1.2: alignment_resilience.

Ported from Diana v2 pre-wipe winbak (canonical fbb67856fad94f56).
Contract under test: AlignmentResilience instantiates with no args and
check_alignment() returns a dict containing a status key.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from governance.alignment_resilience import AlignmentResilience  # noqa: E402


def test_instantiates_clean():
    ar = AlignmentResilience()
    assert ar is not None


def test_check_alignment_returns_status():
    ar = AlignmentResilience()
    result = ar.check_alignment({})
    assert isinstance(result, dict)
    assert "status" in result


def test_detect_alignment_threats_returns_list():
    ar = AlignmentResilience()
    threats = ar.detect_alignment_threats({"action": "noop"})
    assert isinstance(threats, list)
