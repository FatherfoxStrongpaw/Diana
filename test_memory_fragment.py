
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'memory_system'))
from xlstm_core import sLSTMBlock
import torch

print("xLSTM Test:")
block = sLSTMBlock(n_embd=128, device='cpu')
dummy_input = torch.randn(2, 10, 128)
output, state = block(dummy_input)
print(f"Input shape: {dummy_input.shape}, Output shape: {output.shape}")
print(f"Parameters: {sum(p.numel() for p in block.parameters()):,}")
