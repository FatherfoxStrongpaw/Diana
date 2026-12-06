
#!/usr/bin/env python3
"""
Test script for CognitiveIntegrationSystem class.
"""

import torch
import numpy as np
from typing import Dict, Any
from pathlib import Path

# Add the project root to sys.path
import sys
sys.path.append(str(Path(__file__).parent.parent))

# Import the integration module
from integration.cognitive_integration import CognitiveIntegrationSystem


def main() -> None:
    """Main function to test the CognitiveIntegrationSystem."""
    print("\nInitializing Cognitive Integration System...")

    # Create an instance of the system
    system = CognitiveIntegrationSystem(
        memory_dir='/tmp/diana_v3_test_memory',
        checkpoint_dir='/tmp/diana_v3_test_checkpoints'
    )

    # Run the example usage
    system.example_usage()

    # Additional tests
    print("\nRunning additional integration tests...")

    # Test storing and retrieving a simple state
    test_state = {
        'test_key': torch.tensor([1.0, 2.0, 3.0]),
        'test_value': 'This is a test state'
    }
    memory_key = system.store_state(
        module='test', operation='store',
        input_data=test_state, output_data=None
    )
    retrieved_state = system.retrieve_state(memory_key)

    if retrieved_state is not None:
        print("Successfully stored and retrieved test state")
        print(f"Retrieved state keys: {list(retrieved_state.to_dict().keys())}")
    else:
        print("Failed to retrieve test state")

    # Test checkpoint saving and loading
    system.save_checkpoint('test_checkpoint')

    # Check if checkpoint file exists
    checkpoint_path = Path(system.checkpoint_dir) / 'test_checkpoint.pkl'
    if checkpoint_path.exists():
        print(f"Checkpoint saved successfully at {checkpoint_path}")
    else:
        print("Failed to save checkpoint")

    print("\nIntegration tests completed.")


if __name__ == "__main__":
    main()
