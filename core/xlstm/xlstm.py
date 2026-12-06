
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class sLSTMLayer(nn.Module):
    """Scalar LSTM layer with exponential gating"""

    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"

        # Input projection
        self.input_proj = nn.Linear(input_dim, 4 * hidden_dim)

        # Conv1D for temporal dependencies (simplified)
        self.conv1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, padding=3)

        # Layer normalization
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, 
                prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass with residual connections"""

        batch_size, seq_len, _ = x.shape

        # Project input to 4x hidden dimension for i, f, g, o gates
        gates = self.input_proj(x)

        # Reshape to separate gates
        gates = gates.view(batch_size, seq_len, 4, self.num_heads, self.head_dim)
        i, f, g, o = gates.unbind(dim=2)  # input, forget, gate, output

        # Sigmoid activation for i, f, o gates
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)

        # Tanh activation for gate
        g = torch.tanh(g)

        # Initialize hidden and cell states if not provided
        if prev_state is None:
            h = torch.zeros(batch_size, self.num_heads, self.head_dim, device=x.device)
            c = torch.zeros(batch_size, self.num_heads, self.head_dim, device=x.device)
        else:
            h, c = prev_state

        # Reshape h and c for multi-head processing
        h = h.view(batch_size, self.num_heads, self.head_dim)
        c = c.view(batch_size, self.num_heads, self.head_dim)

        outputs = []

        for t in range(seq_len):
            # Get input for current timestep
            xt = x[:, t, :]  # [batch_size, input_dim]

            # Project input for current timestep
            gate_t = self.input_proj(xt)  # [batch_size, 4*hidden_dim]
            gate_t = gate_t.view(batch_size, 4, self.num_heads, self.head_dim)
            i_t, f_t, g_t, o_t = gate_t.unbind(dim=1)

            # Apply activations
            i_t = torch.sigmoid(i_t)
            f_t = torch.sigmoid(f_t)
            o_t = torch.sigmoid(o_t)
            g_t = torch.tanh(g_t)

            # Update cell state
            c = f_t * c + i_t * g_t

            # Update hidden state
            h = o_t * torch.tanh(c)

            # Reshape for output
            h_out = h.view(batch_size, self.hidden_dim)
            outputs.append(h_out)

        # Stack outputs
        out = torch.stack(outputs, dim=1)  # [batch_size, seq_len, hidden_dim]

        # Apply normalization
        out = self.norm(out)

        # Reshape final states
        final_h = h.view(batch_size, self.hidden_dim)
        final_c = c.view(batch_size, self.hidden_dim)

        return out, (final_h, final_c)


class mLSTMLayer(nn.Module):
    """Matrix LSTM layer with associative memory"""

    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"

        # Input projection
        self.input_proj = nn.Linear(input_dim, 4 * hidden_dim)

        # Memory matrix parameters
        self.memory_init = nn.Parameter(torch.zeros(num_heads, self.head_dim, self.head_dim))
        self.memory_decay = nn.Parameter(torch.ones(num_heads) * 0.95)  # Memory decay rate

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

        # Layer normalization
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, 
                prev_memory: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with matrix memory"""

        batch_size, seq_len, _ = x.shape

        # Project input
        gates = self.input_proj(x)
        gates = gates.view(batch_size, seq_len, 4, self.num_heads, self.head_dim)
        i, f, g, o = gates.unbind(dim=2)

        # Apply activations
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # Initialize memory if not provided
        if prev_memory is None:
            memory = self.memory_init.unsqueeze(0).expand(batch_size, -1, -1, -1)
        else:
            memory = prev_memory

        outputs = []

        for t in range(seq_len):
            # Get input for current timestep
            xt = x[:, t, :]  # [batch_size, input_dim]

            # Project input for current timestep
            gate_t = self.input_proj(xt)  # [batch_size, 4*hidden_dim]
            gate_t = gate_t.view(batch_size, 4, self.num_heads, self.head_dim)
            i_t, f_t, g_t, o_t = gate_t.unbind(dim=1)

            # Apply activations
            i_t = torch.sigmoid(i_t)
            f_t = torch.sigmoid(f_t)
            o_t = torch.sigmoid(o_t)
            g_t = torch.tanh(g_t)

            # Update memory matrix
            # Outer product of input and gate
            update_matrix = torch.einsum('bi,bj->bij', g_t.mean(dim=1), g_t.mean(dim=1))

            # Apply update with input and forget gates
            memory = f_t.unsqueeze(-1) * memory + i_t.unsqueeze(-1) * update_matrix.unsqueeze(1)

            # Normalize memory
            memory = memory / (memory.norm(dim=-1, keepdim=True) + 1e-8)

            # Read from memory
            read_vec = torch.einsum('bijk,bik->bij', memory, g_t)

            # Combine with output gate
            h = o_t * read_vec

            # Reshape for output
            h_out = h.view(batch_size, self.hidden_dim)
            outputs.append(h_out)

        # Stack outputs
        out = torch.stack(outputs, dim=1)  # [batch_size, seq_len, hidden_dim]

        # Apply output projection
        out = self.output_proj(out)

        # Apply normalization
        out = self.norm(out)

        return out, memory


class xLSTMBlock(nn.Module):
    """xLSTM block with alternating sLSTM and mLSTM layers"""

    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4, block_type: str = 's'):
        super().__init__()

        self.block_type = block_type

        if block_type == 's':
            self.lstm_layer = sLSTMLayer(input_dim, hidden_dim, num_heads)
        else:  # 'm'
            self.lstm_layer = mLSTMLayer(input_dim, hidden_dim, num_heads)

        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        # Normalizations
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Residual scaling
        self.res_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, 
                prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, 
                prev_memory: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """Forward pass with residual connections"""

        # First residual connection with LSTM layer
        residual = x

        if self.block_type == 's':
            out, state = self.lstm_layer(x, prev_state)
            memory = prev_memory
        else:
            out, memory = self.lstm_layer(x, prev_memory)
            state = prev_state

        # Apply normalization and residual connection
        out = self.norm1(residual * self.res_scale + out)

        # Second residual connection with FFN
        residual = out
        ffn_out = self.ffn(out)
        out = self.norm2(residual * self.res_scale + ffn_out)

        return out, {'state': state, 'memory': memory}


class xLSTM(nn.Module):
    """xLSTM model with stacked blocks"""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, 
                 num_blocks: int = 4, num_heads: int = 4, context_length: int = 256):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.context_length = context_length

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)

        # Position embedding
        self.pos_embedding = nn.Embedding(context_length, embedding_dim)

        # Input projection
        self.input_proj = nn.Linear(embedding_dim, hidden_dim)

        # xLSTM blocks
        self.blocks = nn.ModuleList()
        block_types = ['s', 'm']  # Alternating sLSTM and mLSTM blocks

        for i in range(num_blocks):
            block_type = block_types[i % 2]
            block = xLSTMBlock(hidden_dim, hidden_dim, num_heads, block_type)
            self.blocks.append(block)

        # Output normalization
        self.norm = nn.LayerNorm(hidden_dim)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor, 
                states: Optional[list] = None, 
                memories: Optional[list] = None) -> Tuple[torch.Tensor, dict]:
        """Forward pass through xLSTM blocks"""

        batch_size, seq_len = input_ids.shape

        # Ensure sequence length doesn't exceed context length
        if seq_len > self.context_length:
            input_ids = input_ids[:, -self.context_length:]
            seq_len = self.context_length

        # Create position ids
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)

        # Get token and position embeddings
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(pos_ids)

        # Combine embeddings
        x = token_emb + pos_emb

        # Project to hidden dimension
        x = self.input_proj(x)

        # Initialize states and memories if not provided
        if states is None:
            states = [None] * self.num_blocks
        if memories is None:
            memories = [None] * self.num_blocks

        # Process through blocks
        block_states = []
        block_memories = []

        for i, block in enumerate(self.blocks):
            x, block_out = block(x, states[i], memories[i])
            block_states.append(block_out['state'])
            block_memories.append(block_out['memory'])

        # Final normalization
        x = self.norm(x)

        # Output projection
        logits = self.output_proj(x)

        return logits, {'states': block_states, 'memories': block_memories}


def create_xlstm_model(vocab_size: int = 50257, embedding_dim: int = 128, hidden_dim: int = 128, 
                       num_blocks: int = 4, num_heads: int = 4, context_length: int = 256):
    """Create xLSTM model with specified configuration"""

    model = xLSTM(vocab_size, embedding_dim, hidden_dim, num_blocks, num_heads, context_length)
    return model
