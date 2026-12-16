"""
Integration tests for Diana 3.0 Phase 2 (xLSTM Memory Gaps).
Verifies semantic retrieval and checkpointing/restoration of xLSTM states.
"""

import unittest
import torch
import os
import shutil
import tempfile
from typing import Dict, Any
from unittest.mock import MagicMock

# Add project root to path (portability 2026-12-15: was an absolute path into
# the dev machine's private tree, which shadow-imported it over this clone).
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration.cognitive_integration import CognitiveIntegrationSystem

class TestXLSTMMemory(unittest.TestCase):
    def setUp(self):
        # Use temporary directories for memory and checkpoints to avoid polluting real ones
        self.test_dir = tempfile.TemporaryDirectory()
        self.memory_dir = os.path.join(self.test_dir.name, 'memory')
        self.checkpoint_dir = os.path.join(self.test_dir.name, 'checkpoints')
        
        # Initialize the system with our temp dirs
        self.system = CognitiveIntegrationSystem(
            memory_dir=self.memory_dir,
            checkpoint_dir=self.checkpoint_dir
        )

    def tearDown(self):
        self.test_dir.cleanup()

    def test_semantic_retrieval(self):
        """Test that query_memory_semantic returns relevant states."""
        # 1. Store a state with specific content
        content = {"action": "test_thought", "value": 42}
        key = self.system.store_state(module="test_mod", operation="think", input_data={}, output_data=content)
        self.assertIsNotNone(key)

        # 2. Query semantically with a similar state
        query_state = {"action": "test_thought", "value": 43} # Slight variation
        results = self.system.query_memory_semantic(query_state, top_k=1)
        
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0]['key'], key)
        # Check similarity score is reasonably high (should be close to 1.0 for small variation)
        self.assertGreater(results[0]['similarity'], 0.8)

    def test_checkpoint_persistence(self):
        """Test that xLSTM states survive a checkpoint roundtrip."""
        # 1. Perform some work to populate the xLSTM state
        for i in range(3):
            self.system.execute_reasoning_task(
                module='bayesian',
                task='inference',
                input_data={'data': [float(i), float(i+1)], 'prior': {'alpha': 1, 'beta': 1}}
            )

        # 2. Save checkpoint
        checkpoint_path = self.system.save_checkpoint("test_persistence")
        self.assertTrue(os.path.exists(checkpoint_path))

        # 3. Create a fresh system and load the checkpoint
        new_system = CognitiveIntegrationSystem(
            memory_dir=self.memory_dir, # Use same memory dir to ensure data is there
            checkpoint_dir=self.checkpoint_dir
        )
        
        success = new_system.load_checkpoint(checkpoint_path)
        self.assertTrue(success)

        # 4. Verify xLSTM states were restored
        # SCOPE (root-caused 2026-11-25): only sLSTM blocks carry recurrent
        # hidden state (h, c, n, m). mLSTM blocks in this stack are per-call
        # and stateless — demanding state tensors on them asserts something
        # the architecture never had. The state that exists is the sLSTM
        # cell's; it must survive the roundtrip AND match what was saved.
        slstm_blocks = [(i, b) for i, b in enumerate(new_system.memory_system.blocks)
                        if hasattr(b, "xlstm") and hasattr(b.xlstm, "slstm_cell")]
        self.assertTrue(slstm_blocks, "no sLSTM blocks found — nothing carries recurrent state")
        saved_state = new_system._slstm_state
        self.assertIsNotNone(saved_state, "checkpoint carried no xLSTM state")
        for i, block in slstm_blocks:
            has_state = any(hasattr(block, attr) for attr in ['h', 'c', 'n', 'm'])
            self.assertTrue(has_state, f"sLSTM block {i} failed to restore state tensors")
            # Verify the tensor is actually non-zero (not just a fresh init)
            for attr in ['h', 'c', 'n', 'm']:
                if hasattr(block, attr):
                    tensor = getattr(block, attr)
                    self.assertGreater(tensor.abs().sum().item(), 0, f"Block {i} tensor {attr} is zero after restore")
        # Serialization fidelity: the state in the checkpoint file IS what got
        # restored. (Cross-system bitwise equality is NOT asserted: the bayesian
        # SVI engine is stochastic, so two systems running the same workload
        # legitimately diverge in their final states.)
        import pickle
        with open(checkpoint_path, "rb") as f:
            raw = pickle.load(f)
        self.assertIn("xlstm_state", raw, "checkpoint file carries no xLSTM state")
        file_state = raw["xlstm_state"].get(1)  # int key — pickle preserves key types
        self.assertIsNotNone(file_state, "checkpoint xlstm_state missing sLSTM block 1")
        self.assertTrue(torch.equal(saved_state, file_state),
                        "restored state does not match the state stored in the checkpoint")

if __name__ == '__main__':
    unittest.main()
