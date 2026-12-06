
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple

class sLSTMBlock(nn.Module):
    """Scalar LSTM block with exponential gating."""
    def __init__(self, embedding_dim: int, num_heads: int = 4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"

        # Linear projections for input, forget, output, and cell gates
        self.W_i = nn.Linear(embedding_dim, embedding_dim)
        self.W_f = nn.Linear(embedding_dim, embedding_dim)
        self.W_o = nn.Linear(embedding_dim, embedding_dim)
        self.W_c = nn.Linear(embedding_dim, embedding_dim)

        # Exponential gating parameters
        self.alpha = nn.Parameter(torch.ones(1))  # Decay rate
        self.beta = nn.Parameter(torch.zeros(1))  # Growth rate

        # Layer normalization
        self.ln = nn.LayerNorm(embedding_dim)

    def exponential_gate(self, x: Tensor) -> Tensor:
        """Apply exponential gating function."""
        return torch.exp(-torch.exp(self.alpha) * x.abs()) + self.beta * x.sign()

    def forward(self, x: Tensor, prev_state: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Forward pass of sLSTM block."""
        batch_size, seq_len, _ = x.shape

        # Initialize hidden state and cell state if not provided
        if prev_state is None:
            h_t = torch.zeros(batch_size, self.embedding_dim, device=x.device)
            c_t = torch.zeros(batch_size, self.embedding_dim, device=x.device)
        else:
            h_t, c_t = prev_state

        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]

            # Input gate
            i_t = torch.sigmoid(self.W_i(x_t))
            # Forget gate with exponential gating
            f_t = torch.sigmoid(self.W_f(x_t) * self.exponential_gate(h_t))
            # Output gate
            o_t = torch.sigmoid(self.W_o(x_t))
            # Cell gate
            c_hat_t = torch.tanh(self.W_c(x_t))

            # Update cell state
            c_t = f_t * c_t + i_t * c_hat_t
            # Update hidden state
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        # Stack outputs
        output = torch.stack(outputs, dim=1)
        # Apply layer normalization
        output = self.ln(output)

        return output, (h_t, c_t)
