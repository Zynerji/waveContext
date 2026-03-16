"""HiPPO State Bank — per-layer, per-head compressed context state.

Uses HiPPO-S4D (Gu et al. 2022) to compress streaming KV vectors into
fixed-size complex state. The state transition matrices A, B are derived
analytically from HiPPO-LegS eigenvalues — ZERO TRAINING required.

State update: S[d,:] = A_d * S[d,:] + B_d * x[d]  (per dimension)
Batch update: S_new = A^n * S_prev + X^T @ W       (single matmul)

Where W[i,:] = A^(n-1-i) * B (precomputed weight matrix).

The state is [head_dim, N] complex per KV field, stored as separate
real and imaginary tensors for autograd compatibility.

This module is the FIXED backbone — only the WaveContextAdapter that
reads from this state is trained.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def build_hippo_s4d(
    N: int,
    dt: float = 0.001,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct S4D-style diagonal HiPPO initialization.

    Uses the S4D-Lin approach: directly initialize diagonal SSM parameters
    with the HiPPO-LegS spectrum, bypassing the ill-conditioned eigenvector
    computation that causes numerical blowup.

    HiPPO-LegS eigenvalues: lambda_k = -1/2 + i*pi*(2k+1)
    ZOH discretization: A_d = exp(dt * lambda), B_d = (A_d - 1) / lambda

    Args:
        N: State size (number of Legendre polynomial coefficients).
        dt: Discretization step size. Smaller = finer temporal resolution.
        device: Target device.

    Returns:
        (A_d, B_d) as complex64 tensors of shape [N].
        A_d: Discrete state transition (|A_d| < 1, stable).
        B_d: Discrete input coupling.
    """
    k = torch.arange(N, dtype=torch.float64, device=device)
    A_real = -0.5 * torch.ones(N, dtype=torch.float64, device=device)
    A_imag = math.pi * (2 * k + 1)
    A_cont = torch.complex(A_real, A_imag)

    B_cont = torch.ones(N, dtype=torch.complex128, device=device)

    # ZOH discretization
    A_d = torch.exp(dt * A_cont)
    B_d = (A_d - 1.0) / A_cont * B_cont

    return A_d.to(torch.complex64), B_d.to(torch.complex64)


class HiPPOStateBank(nn.Module):
    """Manages per-layer, per-head HiPPO-S4D compressed states.

    Stores the running compressed representation of all KV vectors that
    have been processed. The state is updated as tokens stream through
    the model, and can be read by WaveContextAdapter modules.

    The state shape per layer per head is [head_dim, N] complex, stored
    as separate real/imaginary float32 tensors.

    Args:
        n_layers: Number of transformer layers.
        n_kv_heads: Number of KV heads per layer (GQA-aware).
        head_dim: Dimension per attention head.
        state_size: Number of HiPPO state coefficients (N). Higher = better
                    approximation. 64-256 typical.
        dt: Discretization step size for HiPPO-S4D.
    """

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        state_size: int = 128,
        dt: float = 0.001,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.state_size = state_size
        self.dt = dt

        # Build analytical A, B matrices (FIXED, no training)
        A_d, B_d = build_hippo_s4d(state_size, dt)
        self.register_buffer("A_d", A_d)  # [N] complex64
        self.register_buffer("B_d", B_d)  # [N] complex64

        # State banks: [n_layers, n_kv_heads, head_dim, N] stored as real/imag
        # Separate K and V state banks
        for prefix in ("k", "v"):
            self.register_buffer(
                f"{prefix}_state_re",
                torch.zeros(n_layers, n_kv_heads, head_dim, state_size),
            )
            self.register_buffer(
                f"{prefix}_state_im",
                torch.zeros(n_layers, n_kv_heads, head_dim, state_size),
            )

        # Track number of tokens absorbed per layer
        self.register_buffer(
            "n_updates",
            torch.zeros(n_layers, dtype=torch.long),
        )

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Absorb KV vectors into state for one layer.

        Uses the closed-form batch update:
            S_new = A^n * S_prev + X^T @ W
            where W[i,:] = A^(n-1-i) * B

        This is O(1) GPU kernels regardless of sequence length.

        Args:
            layer_idx: Which transformer layer (0-indexed).
            k: Key tensor [n_kv_heads, seq_len, head_dim].
            v: Value tensor [n_kv_heads, seq_len, head_dim].
            positions: Absolute positions [seq_len] (unused, reserved for
                       future position-dependent state update).
        """
        seq_len = k.shape[1]

        # Precompute A^k powers and weight matrix W
        A_re = self.A_d.real  # [N]
        A_im = self.A_d.imag
        B_re = self.B_d.real
        B_im = self.B_d.imag

        A_abs = (A_re ** 2 + A_im ** 2).sqrt()  # [N]
        A_angle = torch.atan2(A_im, A_re)  # [N]

        powers = torch.arange(
            seq_len - 1, -1, -1,
            device=k.device, dtype=torch.float32,
        )  # [seq_len]

        # A^k = |A|^k * exp(i*k*angle)
        abs_powers = A_abs.unsqueeze(0) ** powers.unsqueeze(1)  # [seq_len, N]
        angle_k = A_angle.unsqueeze(0) * powers.unsqueeze(1)    # [seq_len, N]

        Ak_re = abs_powers * torch.cos(angle_k)  # [seq_len, N]
        Ak_im = abs_powers * torch.sin(angle_k)  # [seq_len, N]

        # W = A^k * B (complex multiply)
        W_re = Ak_re * B_re.unsqueeze(0) - Ak_im * B_im.unsqueeze(0)  # [seq_len, N]
        W_im = Ak_re * B_im.unsqueeze(0) + Ak_im * B_re.unsqueeze(0)  # [seq_len, N]

        # Carry-over: A^n * S_prev
        carry_abs = A_abs ** seq_len
        carry_angle = A_angle * seq_len
        carry_re = carry_abs * torch.cos(carry_angle)  # [N]
        carry_im = carry_abs * torch.sin(carry_angle)  # [N]

        for prefix, data in [("k", k), ("v", v)]:
            state_re = getattr(self, f"{prefix}_state_re")
            state_im = getattr(self, f"{prefix}_state_im")

            for h in range(self.n_kv_heads):
                x = data[h].float()  # [seq_len, head_dim]

                # S_contribution = X^T @ W: [head_dim, seq_len] @ [seq_len, N] -> [head_dim, N]
                contrib_re = x.T @ W_re
                contrib_im = x.T @ W_im

                # A^n * S_prev (complex multiply)
                prev_re = (
                    carry_re * state_re[layer_idx, h]
                    - carry_im * state_im[layer_idx, h]
                )
                prev_im = (
                    carry_re * state_im[layer_idx, h]
                    + carry_im * state_re[layer_idx, h]
                )

                state_re[layer_idx, h] = prev_re + contrib_re
                state_im[layer_idx, h] = prev_im + contrib_im

        self.n_updates[layer_idx] += seq_len

    def get_state(
        self,
        layer_idx: int,
        field: str = "both",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return compressed state for one layer.

        Args:
            layer_idx: Which transformer layer.
            field: "k", "v", or "both".

        Returns:
            (k_state_re, k_state_im, v_state_re, v_state_im)
            Each is [n_kv_heads, head_dim, state_size].
        """
        return (
            self.k_state_re[layer_idx],  # [n_kv_heads, head_dim, N]
            self.k_state_im[layer_idx],
            self.v_state_re[layer_idx],
            self.v_state_im[layer_idx],
        )

    def get_flattened_state(
        self,
        layer_idx: int,
    ) -> torch.Tensor:
        """Return state as a single tensor suitable for adapter input.

        Concatenates real and imaginary parts of K and V states across
        all heads into a single tensor.

        Args:
            layer_idx: Which transformer layer.

        Returns:
            [n_kv_heads, head_dim, 4 * state_size] tensor.
            Layout: [k_re | k_im | v_re | v_im] along last dim.
        """
        k_re, k_im, v_re, v_im = self.get_state(layer_idx)
        return torch.cat([k_re, k_im, v_re, v_im], dim=-1)

    def reset(self) -> None:
        """Clear all accumulated state."""
        self.k_state_re.zero_()
        self.k_state_im.zero_()
        self.v_state_re.zero_()
        self.v_state_im.zero_()
        self.n_updates.zero_()

    @property
    def memory_bytes(self) -> int:
        """Total memory used by state bank in bytes."""
        # 4 tensors (k_re, k_im, v_re, v_im) * n_layers * n_kv_heads * head_dim * N * 4 bytes
        return 4 * self.n_layers * self.n_kv_heads * self.head_dim * self.state_size * 4

    def __repr__(self) -> str:
        mb = self.memory_bytes / (1024 * 1024)
        return (
            f"HiPPOStateBank("
            f"layers={self.n_layers}, "
            f"kv_heads={self.n_kv_heads}, "
            f"head_dim={self.head_dim}, "
            f"N={self.state_size}, "
            f"dt={self.dt}, "
            f"memory={mb:.2f}MB)"
        )
