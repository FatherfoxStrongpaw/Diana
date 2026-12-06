
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple

class mLSTMBlock(nn.Module):
    """Matrix LSTM block with matrix memory and residual connections."""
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

        # Projections for gate scalars per head
        self.W_i_gate = nn.Linear(embedding_dim, num_heads)
        self.W_f_gate = nn.Linear(embedding_dim, num_heads)

        # Matrix memory parameters
        self.M = nn.Parameter(torch.randn(num_heads, self.head_dim, self.head_dim))
        self.W_m = nn.Linear(embedding_dim, num_heads * self.head_dim * self.head_dim)

        # Residual connection
        self.residual_norm = nn.LayerNorm(embedding_dim)

        # Output projection
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x: Tensor, prev_state: Optional[Tuple[Tensor, Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        """Forward pass of mLSTM block."""
        batch_size, seq_len, _ = x.shape

        # Initialize states if not provided
        if prev_state is None:
            h_t = torch.zeros(batch_size, self.embedding_dim, device=x.device)
            c_t = torch.zeros(batch_size, self.embedding_dim, device=x.device)
            M_t = self.M.unsqueeze(0).repeat(batch_size, 1, 1, 1)  # [batch_size, num_heads, head_dim, head_dim]
        else:
            h_t, c_t, M_t = prev_state

        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]

            # Input gate (element-wise)
            i_t = torch.sigmoid(self.W_i(x_t))
            # Forget gate (element-wise)
            f_t = torch.sigmoid(self.W_f(x_t))
            # Output gate (element-wise)
            o_t = torch.sigmoid(self.W_o(x_t))
            # Cell gate (element-wise)
            c_hat_t = torch.tanh(self.W_c(x_t))

            # Update cell state
            c_t = f_t * c_t + i_t * c_hat_t

            # Compute gate scalars per head for matrix memory update
            i_t_gate = torch.sigmoid(self.W_i_gate(x_t)).view(batch_size, self.num_heads, 1, 1)
            f_t_gate = torch.sigmoid(self.W_f_gate(x_t)).view(batch_size, self.num_heads, 1, 1)

            # Update matrix memory
            delta_M = self.W_m(x_t).view(batch_size, self.num_heads, self.head_dim, self.head_dim)
            M_t = f_t_gate * M_t + i_t_gate * delta_M

            # Compute matrix memory output
            h_t_reshaped = h_t.view(batch_size, self.num_heads, self.head_dim)  # [b, h, d]
            M_t_reshaped = M_t.view(batch_size, self.num_heads, self.head_dim, self.head_dim)  # [b, h, d, d]
            m_t = torch.einsum('bhi,bhij->bhj', h_t_reshaped, M_t_reshaped)  # [b, h, d]
            m_t = m_t.view(batch_size, self.embedding_dim)  # [b, e]

            # Update hidden state
            h_t = o_t * (torch.tanh(c_t) + m_t)

            # Apply residual connection and normalization
            h_t = self.residual_norm(h_t + x_t)

            outputs.append(h_t)

        # Stack outputs
        output = torch.stack(outputs, dim=1)

        # Final output projection
        output = self.output_proj(output)

        return output, (h_t, c_t, M_t)
