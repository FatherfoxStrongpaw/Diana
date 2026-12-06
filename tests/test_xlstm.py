
import torch
import time
import sys
import os

# Add the project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the xLSTM module
from core.xlstm import xLSTM

def test_xlstm():
    """Simplified test for xLSTM implementation."""
    print("Starting xLSTM test...")

    # Test parameters
    batch_size = 2
    seq_len = 10
    embedding_dim = 128
    hidden_dim = 128
    num_heads = 4
    num_blocks = 4
    vocab_size = 50257

    # Create xLSTM instance
    print("Creating xLSTM model...")
    model = xLSTM(vocab_size=vocab_size, embedding_dim=embedding_dim, hidden_dim=hidden_dim,
                  num_heads=num_heads, num_blocks=num_blocks)

    # Count parameters using torch built-in
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Parameter count: {param_count:,}")

    # Create test input — xLSTM expects token IDs (int), not float tensors
    print("Creating test input...")
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Test forward pass
    print("Running forward pass...")
    start_time = time.time()
    with torch.no_grad():
        output, states = model(input_ids)
    end_time = time.time()

    # Calculate inference time
    inference_time = (end_time - start_time) * 1000  # Convert to milliseconds

    # Print results
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Inference time: {inference_time:.4f} ms")

    # Verify shapes — output is (batch, seq_len, vocab_size) from logit projection
    assert output.shape[0] == batch_size, f"Batch size mismatch: {output.shape}"
    assert output.shape[1] == seq_len, f"Seq len mismatch: {output.shape}"

    print("All tests passed!")

    # Return results
    return {
        'parameter_count': param_count,
        'inference_time_ms': inference_time,
        'input_shape': list(input_ids.shape),
        'output_shape': list(output.shape),
        'status': 'success'
    }

if __name__ == '__main__':
    try:
        results = test_xlstm()

        # Save results to file
        import json
        with open('test_xlstm_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        print("Test results saved to test_xlstm_results.json")

    except Exception as e:
        print(f"Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
