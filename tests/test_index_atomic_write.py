"""TDD 2026-12-05: _save_index must write atomically (tmp + os.replace).

Root cause (live failure, scripts suite 2026-12-05): the dream cycle
(appends every 5 min) writes ~/.diana_v3/memory/memory_index.json with a
plain open('w') + json.dump. Any concurrent reader (dream decoder, tests,
questions phase) that reads mid-write gets truncated JSON ->
JSONDecodeError. An atomic write (write tmp, os.replace) makes the target
path always hold either the old or the new complete document, never a
partial one.
"""
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.cognitive_integration import CognitiveIntegrationSystem  # noqa: E402


class TestIndexAtomicWrite(unittest.TestCase):
    def _make_system(self, tmpdir):
        return CognitiveIntegrationSystem(memory_dir=tmpdir)

    def test_save_index_survives_midwrite_crash(self):
        """If the dump dies mid-write, the file on disk keeps the OLD
        complete document (atomic replace), not truncated JSON."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            system = self._make_system(td)
            system.index = {"state_0": {"module": "fuzzy"}}
            system._save_index()
            old = open(os.path.join(td, "memory_index.json")).read()

            system.index["state_1"] = {"module": "svi"}
            real_dump = json.dump

            def dying_dump(obj, fh, *a, **kw):
                # Write a partial payload, then blow up like a killed process.
                fh.write(json.dumps(obj)[:20])
                raise OSError("simulated mid-write death")

            with patch("integration.cognitive_integration.json.dump",
                       side_effect=dying_dump):
                with self.assertRaises(OSError):
                    system._save_index()

            on_disk = open(os.path.join(td, "memory_index.json")).read()
            self.assertEqual(on_disk, old)
            # And the file is still valid JSON.
            json.loads(on_disk)

    def test_save_index_normal_write_replaces_atomically(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            system = self._make_system(td)
            system.index = {"state_0": {"module": "fuzzy"}}
            system._save_index()
            system.index["state_1"] = {"module": "svi"}
            system._save_index()
            data = json.load(open(os.path.join(td, "memory_index.json")))
            self.assertIn("state_1", data)


if __name__ == "__main__":
    unittest.main()
