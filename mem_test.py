import sys
import os

# Use local project path, not hardcoded backup paths
_project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_project_root, 'memory_system'))
import torch
from xlstm_core import sLSTMBlock

b = sLSTMBlock(n_embd=128)
x = torch.randn(2, 10, 128)
out = b(x)

# sLSTMBlock.forward returns (out, (h, c)) — a tuple of (tensor, tuple)
# Unpack properly
if isinstance(out, tuple):
    output_tensor = out[0]
else:
    output_tensor = out

print(f"INPUT: {x.shape}")
print(f"OUTPUT: {output_tensor.shape}")
p_count = sum(p.numel() for p in b.parameters())
print(f"PARAMS: {p_count:,}")
print("STATUS: OK")
