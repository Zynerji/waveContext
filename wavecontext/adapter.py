"""WaveContextAdapter — cross-attention from hidden states to HiPPO state.

The core innovation of waveContext: instead of reconstructing KV vectors
from compressed state (which fails at cos < 0.99), a small cross-attention
module learns to READ useful information directly from the compressed
HiPPO state representation.

Architecture per layer:
  Query: hidden states from transformer layer [B, T, D]
  Key/Value: projected from HiPPO state [B, S, D] where S = 2*N (real+imag)
  Output: gated residual added to hidden states

The zero-init gate is critical — without it, randomly initialized
cross-attention would corrupt the model from step 0. With gate=0,
the model starts as vanilla LLaMA and training gradually increases
the adapter's influence as it learns to extract useful information.

Parameter count: ~200K per layer (tiny vs 250M per LLaMA layer).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class WaveContextAdapter(nn.Module):
    """Cross-attention adapter reading from compressed HiPPO state.

    Takes transformer hidden states as queries and compressed state
    (real + imaginary concatenated) as key/value source. Multi-head
    cross-attention with a learnable output gate initialized to zero.

    Args:
        hidden_dim: Transformer hidden dimension (e.g., 4096 for LLaMA 8B).
        state_size: HiPPO state size N per dimension.
        n_kv_heads: Number of KV heads in the source state.
        head_dim: Dimension per KV head.
        n_heads: Number of cross-attention heads.
        dropout: Attention dropout rate.
    """

    def __init__(
        self,
        hidden_dim: int,
        state_size: int,
        n_kv_heads: int,
        head_dim: int,
        n_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_size = state_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.attn_head_dim = hidden_dim // n_heads

        assert hidden_dim % n_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})"
        )

        # State input dimension: each KV head contributes head_dim * 4 * state_size
        # (k_re, k_im, v_re, v_im each [head_dim, N])
        # We flatten all heads: n_kv_heads * head_dim * 4 * N total elements
        # But that's huge. Instead, we project per-head state to sequence of tokens.
        #
        # Strategy: treat each (head_dim_idx, state_coeff) pair as a "state token"
        # Project from 4 (k_re, k_im, v_re, v_im) to hidden_dim per token
        # State sequence length = n_kv_heads * state_size (one token per coefficient per head)

        # Project the 4-channel state (k_re, k_im, v_re, v_im) per coefficient
        # Input: [B, n_kv_heads, head_dim, 4*N] -> reshape to [B, n_kv_heads*N, head_dim*4]
        # Then project to hidden_dim
        self.state_input_dim = head_dim * 4  # k_re, k_im, v_re, v_im per coeff
        self.state_seq_len = n_kv_heads * state_size  # one token per head per coeff

        # Projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.state_input_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.state_input_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Layer norm for state input (stabilizes training)
        self.state_norm = nn.LayerNorm(self.state_input_dim)

        # Layer norm for query input
        self.q_norm = nn.LayerNorm(hidden_dim)

        # Output gate: scalar initialized to 0.0
        # Model starts as vanilla LLaMA (adapter contributes nothing)
        # Training gradually opens the gate as adapter learns
        self.gate = nn.Parameter(torch.zeros(1))

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.attn_head_dim)

    def _prepare_state_tokens(
        self,
        state_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Reshape flattened HiPPO state into a sequence of state tokens.

        Args:
            state_flat: [B, n_kv_heads, head_dim, 4*N] from StateBank.get_flattened_state()
                        or [n_kv_heads, head_dim, 4*N] (unbatched).

        Returns:
            [B, state_seq_len, state_input_dim] tensor suitable for K/V projection.
            state_seq_len = n_kv_heads * N
            state_input_dim = head_dim * 4
        """
        if state_flat.dim() == 3:
            state_flat = state_flat.unsqueeze(0)  # Add batch dim

        B, H, D, C = state_flat.shape  # B, n_kv_heads, head_dim, 4*N
        N = C // 4

        # Reshape: [B, H, D, 4*N] -> [B, H, D, 4, N]
        state_4d = state_flat.view(B, H, D, 4, N)

        # Permute to [B, H, N, D, 4] -> [B, H*N, D*4]
        state_tokens = state_4d.permute(0, 1, 4, 2, 3).reshape(B, H * N, D * 4)

        return state_tokens

    def forward(
        self,
        hidden_states: torch.Tensor,
        state_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend from hidden states to compressed HiPPO state.

        Args:
            hidden_states: Transformer hidden states [B, T, hidden_dim].
            state_flat: Flattened HiPPO state [B, n_kv_heads, head_dim, 4*N]
                        or [n_kv_heads, head_dim, 4*N] (unbatched).

        Returns:
            Residual to add to hidden states [B, T, hidden_dim].
            At initialization (gate=0), returns zeros.
        """
        B, T, D = hidden_states.shape

        # Prepare state tokens: [B, S, state_input_dim]
        state_tokens = self._prepare_state_tokens(state_flat)
        state_tokens = self.state_norm(state_tokens)

        # Q from hidden states, K/V from state
        q = self.q_proj(self.q_norm(hidden_states))  # [B, T, D]
        k = self.k_proj(state_tokens)                 # [B, S, D]
        v = self.v_proj(state_tokens)                 # [B, S, D]

        # Reshape for multi-head attention
        # [B, T/S, n_heads, head_dim] -> [B, n_heads, T/S, head_dim]
        q = q.view(B, T, self.n_heads, self.attn_head_dim).transpose(1, 2)
        S = state_tokens.shape[1]
        k = k.view(B, S, self.n_heads, self.attn_head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.attn_head_dim).transpose(1, 2)

        # Scaled dot-product attention
        # [B, n_heads, T, head_dim] @ [B, n_heads, head_dim, S] -> [B, n_heads, T, S]
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # No causal mask — all state tokens are accessible from all positions
        # (the state represents compressed history, not future)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # [B, n_heads, T, S] @ [B, n_heads, S, head_dim] -> [B, n_heads, T, head_dim]
        attn_output = torch.matmul(attn_weights, v)

        # Reshape back: [B, n_heads, T, head_dim] -> [B, T, D]
        attn_output = attn_output.transpose(1, 2).reshape(B, T, D)

        # Output projection + gating
        output = self.out_proj(attn_output)

        # Gate: tanh(gate) * output
        # At init gate=0 -> tanh(0)=0 -> output is zero (model unchanged)
        # Training learns to open the gate
        return torch.tanh(self.gate) * output

    @property
    def param_count(self) -> int:
        """Total trainable parameters in this adapter."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        gate_val = torch.tanh(self.gate).item()
        return (
            f"WaveContextAdapter("
            f"hidden={self.hidden_dim}, "
            f"N={self.state_size}, "
            f"heads={self.n_heads}, "
            f"gate={gate_val:.4f}, "
            f"params={self.param_count:,})"
        )
