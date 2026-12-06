
# /a0/diana_v3/memory_system/xlstm_core.py
# Diana 3.0 xLSTM Memory System - 4-Block Architecture
# Implements sLSTM and mLSTM blocks with residual connections
# Matrix-based memory with exponential gating

import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class sLSTMBlock(nn.Module):
    """Scalar LSTM Block with exponential gating"""
    def __init__(self, n_embd, n_hidden=None, bias=True, device=None, dtype=None):
        super().__init__()
        if n_hidden is None:
            n_hidden = n_embd

        self.n_embd = n_embd
        self.n_hidden = n_hidden

        # Input, forget, output, and input modulation gates
        self.W_ii = nn.Linear(n_embd, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_if = nn.Linear(n_embd, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_io = nn.Linear(n_embd, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_ig = nn.Linear(n_embd, n_hidden, bias=bias, device=device, dtype=dtype)

        # Hidden state gates
        self.W_hi = nn.Linear(n_hidden, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_hf = nn.Linear(n_hidden, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_ho = nn.Linear(n_hidden, n_hidden, bias=bias, device=device, dtype=dtype)
        self.W_hg = nn.Linear(n_hidden, n_hidden, bias=bias, device=device, dtype=dtype)

        # Layer normalization
        self.ln_c = nn.LayerNorm(n_hidden, device=device, dtype=dtype)
        self.ln_h = nn.LayerNorm(n_hidden, device=device, dtype=dtype)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        # Proper initialization for different tensor dimensions
        for name, param in self.named_parameters():
            if "weight" in name:
                if param.ndim >= 2:
                    nn.init.orthogonal_(param)
                else:
                    # For 1D parameters (like layer norm), use uniform initialization
                    nn.init.uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

    def forward(self, x, hc=None):
        # x shape: (batch, seq_len, n_embd)
        batch, seq_len, _ = x.shape

        # Initialize hidden and cell states if not provided
        if hc is None:
            h = torch.zeros(batch, self.n_hidden, device=x.device, dtype=x.dtype)
            c = torch.zeros(batch, self.n_hidden, device=x.device, dtype=x.dtype)
        else:
            h, c = hc

        # Process sequence step by step
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]

            # Input gates
            i = torch.sigmoid(self.W_ii(x_t) + self.W_hi(h))
            f = torch.sigmoid(self.W_if(x_t) + self.W_hf(h))
            o = torch.sigmoid(self.W_io(x_t) + self.W_ho(h))
            g = torch.tanh(self.W_ig(x_t) + self.W_hg(h))

            # Cell state update with exponential gating
            c = f * c + i * g
            c = self.ln_c(c)  # Layer norm on cell state

            # Hidden state
            h = o * torch.tanh(c)
            h = self.ln_h(h)  # Layer norm on hidden state

            outputs.append(h)

        # Stack outputs
        out = torch.stack(outputs, dim=1)  # (batch, seq_len, n_hidden)
        return out, (h, c)

class mLSTMBlock(nn.Module):
    """Matrix LSTM Block with associative memory"""
    def __init__(self, n_embd, n_heads=4, bias=True, device=None, dtype=None):
        super().__init__()

        assert n_embd % n_heads == 0, "n_embd must be divisible by n_heads"

        self.n_embd = n_embd
        self.n_heads = n_heads
        self.head_dim = n_embd // n_heads

        # Input projection
        self.W_in = nn.Linear(n_embd, 3 * n_embd, bias=bias, device=device, dtype=dtype)

        # Forget and output gates - project to n_heads dimensions
        self.W_f = nn.Linear(n_embd, n_heads, bias=bias, device=device, dtype=dtype)
        self.W_o = nn.Linear(n_embd, n_heads, bias=bias, device=device, dtype=dtype)

        # Memory projection
        self.W_m = nn.Linear(n_embd, n_embd, bias=bias, device=device, dtype=dtype)

        # Output projection
        self.W_out = nn.Linear(n_embd, n_embd, bias=bias, device=device, dtype=dtype)

        # Layer normalization
        self.ln_x = nn.LayerNorm(n_embd, device=device, dtype=dtype)
        self.ln_h = nn.LayerNorm(n_embd, device=device, dtype=dtype)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        # Proper initialization for different tensor dimensions
        for name, param in self.named_parameters():
            if "weight" in name:
                if param.ndim >= 2:
                    nn.init.orthogonal_(param)
                else:
                    # For 1D parameters (like layer norm), use uniform initialization
                    nn.init.uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

    def forward(self, x, memory=None):
        # x shape: (batch, seq_len, n_embd)
        batch, seq_len, _ = x.shape

        # Layer norm on input
        x_norm = self.ln_x(x)

        # Project input to queries, keys, values
        qkv = self.W_in(x_norm)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Initialize memory if not provided
        if memory is None:
            memory = torch.zeros(batch, self.n_heads, self.head_dim, self.head_dim, 
                               device=x.device, dtype=x.dtype)

        # Process sequence step by step
        outputs = []
        for t in range(seq_len):
            q_t = q[:, :, t:t+1, :]  # (batch, n_heads, 1, head_dim)
            k_t = k[:, :, t:t+1, :]  # (batch, n_heads, 1, head_dim)
            v_t = v[:, :, t:t+1, :]  # (batch, n_heads, 1, head_dim)

            # Outer product for memory update
            memory_update = k_t.transpose(-1, -2) @ v_t  # (batch, n_heads, head_dim, head_dim)

            # Forget mechanism - now projecting to n_heads instead of n_embd
            f_t = torch.sigmoid(self.W_f(x_norm[:, t, :]))  # (batch, n_heads)
            f_t = f_t.view(batch, self.n_heads, 1, 1)  # Reshape to (batch, n_heads, 1, 1)
            memory = f_t * memory + memory_update

            # Output calculation
            o_t = torch.sigmoid(self.W_o(x_norm[:, t, :]))  # (batch, n_heads)
            o_t = o_t.view(batch, self.n_heads, 1, 1)  # Reshape to (batch, n_heads, 1, 1)
            read = (o_t * (q_t @ memory)).transpose(1, 2)  # (batch, 1, n_heads, head_dim)
            read = read.reshape(batch, 1, self.n_embd)

            # Project output
            out_t = self.W_out(read.squeeze(1))  # (batch, n_embd)
            outputs.append(out_t)

        # Stack outputs
        out = torch.stack(outputs, dim=1)  # (batch, seq_len, n_embd)
        out = self.ln_h(out)  # Layer norm on output

        return out, memory

class xLSTM(nn.Module):
    """xLSTM: 4-Block Architecture with residual connections
    Combines multiple sLSTM and mLSTM blocks for enhanced memory capabilities"""
    def __init__(self, n_embd=128, n_hidden=None, n_heads=4, n_blocks=4, bias=True, device=None, dtype=None):
        super().__init__()

        self.n_embd = n_embd
        self.n_blocks = n_blocks

        # Create blocks
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            if i % 2 == 0:
                # sLSTM block
                block = sLSTMBlock(n_embd, n_hidden, bias, device, dtype)
            else:
                # mLSTM block
                block = mLSTMBlock(n_embd, n_heads, bias, device, dtype)
            self.blocks.append(block)

        # Residual connections
        self.residual_norms = nn.ModuleList([
            nn.LayerNorm(n_embd, device=device, dtype=dtype) for _ in range(n_blocks)
        ])

        # Final layer norm
        self.ln_f = nn.LayerNorm(n_embd, device=device, dtype=dtype)

        # Initialize hidden states
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters"""
        for name, param in self.named_parameters():
            if "weight" in name:
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

    def forward(self, x, states=None, memories=None):
        """Forward pass through xLSTM blocks

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)
            states: List of (h, c) tuples for sLSTM blocks
            memories: List of memory tensors for mLSTM blocks

        Returns:
            out: Output tensor of shape (batch, seq_len, n_embd)
            states: Updated states
            memories: Updated memories
        """
        batch, seq_len, _ = x.shape

        # Initialize states and memories if not provided
        if states is None:
            states = []
            for block in self.blocks:
                if isinstance(block, sLSTMBlock):
                    h = torch.zeros(batch, block.n_hidden, device=x.device, dtype=x.dtype)
                    c = torch.zeros(batch, block.n_hidden, device=x.device, dtype=x.dtype)
                    states.append((h, c))
                else:
                    states.append(None)

        if memories is None:
            memories = []
            for block in self.blocks:
                if isinstance(block, mLSTMBlock):
                    mem = torch.zeros(batch, block.n_heads, block.head_dim, block.head_dim,
                                    device=x.device, dtype=x.dtype)
                    memories.append(mem)
                else:
                    memories.append(None)

        # Process through blocks with residual connections
        residual = x
        state_idx = 0
        memory_idx = 0

        for i, block in enumerate(self.blocks):
            if isinstance(block, sLSTMBlock):
                # sLSTM block
                state = states[state_idx]
                out, new_state = block(residual, state)
                states[state_idx] = new_state
                state_idx += 1
            else:
                # mLSTM block
                memory = memories[memory_idx]
                out, new_memory = block(residual, memory)
                memories[memory_idx] = new_memory
                memory_idx += 1

            # Residual connection with layer norm
            residual = self.residual_norms[i](residual + out)

        # Final layer norm
        out = self.ln_f(residual)

        return out, states, memories

# Example usage and testing
def test_xlstm():
    """Test the xLSTM implementation"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create xLSTM model
    model = xLSTM(n_embd=128, n_blocks=4, n_heads=4, device=device)
    model.to(device)

    # Print model summary
    print(f"xLSTM Model Summary:")
    print(f"- Embedding dimension: {model.n_embd}")
    print(f"- Number of blocks: {model.n_blocks}")
    print(f"- Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    import time
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, model.n_embd, device=device)

    start_time = time.time()
    with torch.no_grad():
        out, states, memories = model(x)
    end_time = time.time()

    print(f"- Forward pass time: {end_time - start_time:.4f}s")
    print(f"- Input shape: {x.shape}")
    print(f"- Output shape: {out.shape}")

    # Verify shapes
    assert out.shape == (batch_size, seq_len, model.n_embd), "Output shape mismatch"
    print(" Forward pass successful")

    return model, out, states, memories

# Run test if script is executed directly
if __name__ == "__main__":
    model, out, states, memories = test_xlstm()
    print("xLSTM implementation completed successfully!")
    print("Diana 3.0 memory system ready for integration with Algorithmic Quartet.")
