
import sys
import os
import numpy as np

# Add project paths
_project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_project_root, 'memory_system'))
sys.path.insert(0, os.path.join(_project_root, 'reasoning_engine', 'bayesian'))

try:
    from xlstm_core import sLSTMBlock
    import torch

    print("Memory Check: xLSTM sLSTM block")
    block = sLSTMBlock(n_embd=128, device='cpu')
    dummy_input = torch.randn(2, 10, 128)
    output = block(dummy_input)
    # sLSTMBlock.forward returns (out, (h, c))
    if isinstance(output, tuple):
        output_tensor = output[0]
    else:
        output_tensor = output
    params = sum(p.numel() for p in block.parameters())
    print(f"Shape: {dummy_input.shape} -> {output_tensor.shape} | Params: {params:,}")

except Exception as e:
    print(f"FRAG: {str(e)[:100]}")

try:
    from bayesian_module import BayesianReasoningModule
    print("Reasoning Check: Bayesian Engine")
    b = BayesianReasoningModule()
    print(f"   BayesianReasoningModule loaded: {b.name if hasattr(b, 'name') else 'OK'}")
except Exception as e:
    print(f"Reasoning FRAG: {str(e)[:100]}")
