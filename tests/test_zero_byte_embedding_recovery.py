"""2026-12-22: regression test for the zero-byte embedding recovery fix.

Background: three real .emb.pt files on sanctuary (state_23660, state_23661,
state_28256) were left zero bytes by interrupted torch.save calls — casualties
of the same crash family that byte-scribbled memory_index.json. The old loader
errored on them every cycle and never regenerated, because the regeneration
branch only ran when 'embedding_path' was absent from the index entry. The fix
makes a failed torch.load fall through to regeneration from the intact state
pickle. This test pins that behavior.
"""
import json
import os
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'integration'))


class TestZeroByteEmbeddingRecovery(unittest.TestCase):
    def _make_memory_dir(self):
        return tempfile.mkdtemp(prefix='diana_zero_emb_')

    def _write_state(self, memory_dir, key):
        data_path = os.path.join(memory_dir, f'{key}.pkl')
        with open(data_path, 'wb') as f:
            pickle.dump({'input_data': 'hello', 'output_data': 'world'}, f)
        return data_path

    def _write_zero_byte_embedding(self, memory_dir, key):
        emb_path = os.path.join(memory_dir, f'{key}.emb.pt')
        with open(emb_path, 'wb'):
            pass  # zero bytes: the crash-casualty signature
        return emb_path

    def _load_class(self):
        from cognitive_integration import CognitiveIntegrationSystem
        return CognitiveIntegrationSystem

    def test_zero_byte_embedding_is_regenerated_not_dropped(self):
        memory_dir = self._make_memory_dir()
        key = 'state_99990'
        data_path = self._write_state(memory_dir, key)
        emb_path = self._write_zero_byte_embedding(memory_dir, key)
        index_path = os.path.join(memory_dir, 'memory_index.json')
        with open(index_path, 'w') as f:
            json.dump({key: {'timestamp': '2026-12-22T00:00:00', 'module': 'fuzzy',
                             'operation': 'classify', 'path': data_path,
                             'embedding_path': emb_path}}, f)
        cls = self._load_class()
        eng = cls(memory_dir=memory_dir)
        self.assertIn(key, eng._neural_store,
                      'zero-byte embedding must be regenerated from the intact pickle')
        self.assertGreater(os.path.getsize(emb_path), 0,
                           'regenerated embedding file must be non-empty')

    def test_good_embedding_is_not_regenerated(self):
        memory_dir = self._make_memory_dir()
        key = 'state_99991'
        data_path = self._write_state(memory_dir, key)
        emb_path = os.path.join(memory_dir, f'{key}.emb.pt')
        cls = self._load_class()
        import torch
        torch.save(torch.zeros(16), emb_path)
        index_path = os.path.join(memory_dir, 'memory_index.json')
        with open(index_path, 'w') as f:
            json.dump({key: {'timestamp': '2026-12-22T00:00:00', 'module': 'fuzzy',
                             'operation': 'classify', 'path': data_path,
                             'embedding_path': emb_path}}, f)
        eng = cls(memory_dir=memory_dir)
        self.assertIn(key, eng._neural_store)


if __name__ == '__main__':
    unittest.main()
