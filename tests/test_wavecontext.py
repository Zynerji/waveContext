"""Tests for waveContext components.

Tests cover:
  - HiPPOStateBank: creation, update, get_state, reset, state shapes
  - WaveContextAdapter: forward pass shapes, zero-init gate, gradient flow
  - End-to-end: small model adapter loop, loss decrease verification

These tests run on CPU with small dimensions — no GPU required.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from wavecontext.state import HiPPOStateBank, build_hippo_s4d
from wavecontext.adapter import WaveContextAdapter


# ---------------------------------------------------------------------------
# HiPPO-S4D math tests
# ---------------------------------------------------------------------------

class TestBuildHiPPOS4D:
    """Tests for the analytical HiPPO-S4D matrix construction."""

    def test_output_shapes(self):
        N = 64
        A_d, B_d = build_hippo_s4d(N, dt=0.001)
        assert A_d.shape == (N,)
        assert B_d.shape == (N,)
        assert A_d.is_complex()
        assert B_d.is_complex()

    def test_stability(self):
        """All eigenvalues of A_d must have magnitude < 1 (stable)."""
        A_d, _ = build_hippo_s4d(128, dt=0.01)
        magnitudes = A_d.abs()
        assert (magnitudes < 1.0).all(), f"Unstable eigenvalues: max |A_d| = {magnitudes.max():.6f}"

    def test_different_state_sizes(self):
        for N in [16, 64, 128, 256, 512]:
            A_d, B_d = build_hippo_s4d(N, dt=0.001)
            assert A_d.shape == (N,)
            assert B_d.shape == (N,)

    def test_different_dt(self):
        """Smaller dt should give eigenvalues closer to unit circle."""
        A_small, _ = build_hippo_s4d(64, dt=0.0001)
        A_large, _ = build_hippo_s4d(64, dt=0.01)
        # Smaller dt = less decay per step = closer to |z|=1
        assert A_small.abs().mean() > A_large.abs().mean()


# ---------------------------------------------------------------------------
# HiPPOStateBank tests
# ---------------------------------------------------------------------------

class TestHiPPOStateBank:
    """Tests for the HiPPO state bank."""

    @pytest.fixture
    def state_bank(self):
        return HiPPOStateBank(
            n_layers=4,
            n_kv_heads=2,
            head_dim=16,
            state_size=32,
            dt=0.001,
        )

    def test_creation(self, state_bank):
        assert state_bank.n_layers == 4
        assert state_bank.n_kv_heads == 2
        assert state_bank.head_dim == 16
        assert state_bank.state_size == 32

    def test_initial_state_zeros(self, state_bank):
        k_re, k_im, v_re, v_im = state_bank.get_state(0)
        assert k_re.shape == (2, 16, 32)
        assert (k_re == 0).all()
        assert (k_im == 0).all()
        assert (v_re == 0).all()
        assert (v_im == 0).all()

    def test_update_changes_state(self, state_bank):
        k = torch.randn(2, 10, 16)  # n_kv_heads, seq_len, head_dim
        v = torch.randn(2, 10, 16)
        positions = torch.arange(10)

        state_bank.update(0, k, v, positions)

        k_re, k_im, v_re, v_im = state_bank.get_state(0)
        assert not (k_re == 0).all(), "State should be non-zero after update"
        assert not (v_re == 0).all()

    def test_update_only_affects_target_layer(self, state_bank):
        k = torch.randn(2, 5, 16)
        v = torch.randn(2, 5, 16)
        positions = torch.arange(5)

        state_bank.update(0, k, v, positions)

        # Layer 0 should be updated
        k_re_0, _, _, _ = state_bank.get_state(0)
        assert not (k_re_0 == 0).all()

        # Layer 1 should still be zero
        k_re_1, _, _, _ = state_bank.get_state(1)
        assert (k_re_1 == 0).all()

    def test_n_updates_tracking(self, state_bank):
        assert state_bank.n_updates[0] == 0

        k = torch.randn(2, 7, 16)
        v = torch.randn(2, 7, 16)
        state_bank.update(0, k, v, torch.arange(7))
        assert state_bank.n_updates[0] == 7

        k2 = torch.randn(2, 3, 16)
        v2 = torch.randn(2, 3, 16)
        state_bank.update(0, k2, v2, torch.arange(7, 10))
        assert state_bank.n_updates[0] == 10

    def test_reset(self, state_bank):
        k = torch.randn(2, 5, 16)
        v = torch.randn(2, 5, 16)
        state_bank.update(0, k, v, torch.arange(5))

        state_bank.reset()

        k_re, k_im, v_re, v_im = state_bank.get_state(0)
        assert (k_re == 0).all()
        assert (v_re == 0).all()
        assert state_bank.n_updates[0] == 0

    def test_get_flattened_state(self, state_bank):
        k = torch.randn(2, 5, 16)
        v = torch.randn(2, 5, 16)
        state_bank.update(0, k, v, torch.arange(5))

        flat = state_bank.get_flattened_state(0)
        # n_kv_heads, head_dim, 4*state_size
        assert flat.shape == (2, 16, 128), f"Expected (2, 16, 128), got {flat.shape}"

    def test_memory_bytes(self, state_bank):
        expected = 4 * 4 * 2 * 16 * 32 * 4  # 4 tensors * layers * heads * dim * N * 4 bytes
        assert state_bank.memory_bytes == expected

    def test_batch_update_deterministic(self, state_bank):
        """Batch update should give same result regardless of chunking."""
        k = torch.randn(2, 20, 16)
        v = torch.randn(2, 20, 16)

        # Full batch
        state_bank.update(0, k, v, torch.arange(20))
        k_re_full, k_im_full, v_re_full, v_im_full = state_bank.get_state(0)
        k_re_full = k_re_full.clone()
        v_re_full = v_re_full.clone()

        # Reset and do in two chunks
        state_bank.reset()
        state_bank.update(0, k[:, :10], v[:, :10], torch.arange(10))
        state_bank.update(0, k[:, 10:], v[:, 10:], torch.arange(10, 20))
        k_re_chunked, _, v_re_chunked, _ = state_bank.get_state(0)

        torch.testing.assert_close(k_re_full, k_re_chunked, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(v_re_full, v_re_chunked, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# WaveContextAdapter tests
# ---------------------------------------------------------------------------

class TestWaveContextAdapter:
    """Tests for the cross-attention adapter."""

    @pytest.fixture
    def adapter(self):
        return WaveContextAdapter(
            hidden_dim=64,
            state_size=16,
            n_kv_heads=2,
            head_dim=8,
            n_heads=4,
            dropout=0.0,
        )

    def test_creation(self, adapter):
        assert adapter.hidden_dim == 64
        assert adapter.state_size == 16
        assert adapter.n_heads == 4

    def test_zero_init_gate(self, adapter):
        """Gate should be initialized to 0 (adapter starts as no-op)."""
        assert adapter.gate.item() == 0.0

    def test_forward_shape(self, adapter):
        B, T, D = 2, 10, 64
        hidden = torch.randn(B, T, D)
        # state_flat: [B, n_kv_heads, head_dim, 4*N]
        state_flat = torch.randn(B, 2, 8, 64)

        output = adapter(hidden, state_flat)
        assert output.shape == (B, T, D)

    def test_zero_gate_output(self, adapter):
        """With gate=0, adapter should output zeros."""
        hidden = torch.randn(2, 10, 64)
        state_flat = torch.randn(2, 2, 8, 64)

        output = adapter(hidden, state_flat)
        assert torch.allclose(output, torch.zeros_like(output), atol=1e-7)

    def test_nonzero_gate_output(self, adapter):
        """With gate != 0, adapter should produce non-zero output."""
        adapter.gate.data.fill_(1.0)

        hidden = torch.randn(2, 10, 64)
        state_flat = torch.randn(2, 2, 8, 64)

        output = adapter(hidden, state_flat)
        assert not torch.allclose(output, torch.zeros_like(output), atol=1e-7)

    def test_gradient_flow(self, adapter):
        """Gradients should flow through the adapter."""
        adapter.gate.data.fill_(1.0)

        hidden = torch.randn(2, 10, 64, requires_grad=True)
        state_flat = torch.randn(2, 2, 8, 64)

        output = adapter(hidden, state_flat)
        loss = output.sum()
        loss.backward()

        assert hidden.grad is not None
        assert not (hidden.grad == 0).all()

    def test_gradient_flow_through_gate(self, adapter):
        """Gate parameter should receive gradients."""
        hidden = torch.randn(2, 10, 64)
        state_flat = torch.randn(2, 2, 8, 64)

        output = adapter(hidden, state_flat)
        loss = output.sum()
        loss.backward()

        assert adapter.gate.grad is not None

    def test_unbatched_state(self, adapter):
        """Should handle unbatched state [n_kv_heads, head_dim, 4*N]."""
        hidden = torch.randn(1, 10, 64)
        state_flat = torch.randn(2, 8, 64)  # No batch dim

        output = adapter(hidden, state_flat)
        assert output.shape == (1, 10, 64)

    def test_param_count(self, adapter):
        """Should report reasonable param count."""
        count = adapter.param_count
        assert count > 0
        # Q/K/V/out projections + norms + gate
        # Should be modest (not millions for a small adapter)
        assert count < 100_000, f"Too many params: {count}"


# ---------------------------------------------------------------------------
# LoRA tests
# ---------------------------------------------------------------------------

class TestLoRA:
    """Tests for the LoRA implementation."""

    def test_lora_linear_shape(self):
        from wavecontext.model import LoRALinear

        original = nn.Linear(64, 128, bias=False)
        lora = LoRALinear(original, rank=8, alpha=8.0)

        x = torch.randn(2, 10, 64)
        y = lora(x)
        assert y.shape == (2, 10, 128)

    def test_lora_starts_as_identity(self):
        """LoRA B is zero-init, so output should match original at start."""
        from wavecontext.model import LoRALinear

        original = nn.Linear(64, 128, bias=False)
        x = torch.randn(2, 10, 64)

        y_original = original(x)

        lora = LoRALinear(original, rank=8, alpha=8.0)
        y_lora = lora(x)

        torch.testing.assert_close(y_original, y_lora, atol=1e-6, rtol=1e-6)

    def test_lora_freezes_original(self):
        """Original weights should be frozen."""
        from wavecontext.model import LoRALinear

        original = nn.Linear(64, 128, bias=False)
        lora = LoRALinear(original, rank=8, alpha=8.0)

        assert not lora.original.weight.requires_grad
        assert lora.lora_A.requires_grad
        assert lora.lora_B.requires_grad

    def test_lora_gradient_flow(self):
        from wavecontext.model import LoRALinear

        original = nn.Linear(64, 128, bias=False)
        lora = LoRALinear(original, rank=8, alpha=8.0)

        x = torch.randn(2, 10, 64)
        y = lora(x)
        loss = y.sum()
        loss.backward()

        assert lora.lora_A.grad is not None
        assert lora.lora_B.grad is not None
        assert lora.original.weight.grad is None


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestIntegration:
    """Integration tests combining state bank + adapter."""

    def test_state_to_adapter_pipeline(self):
        """Test full pipeline: update state -> adapter reads state."""
        n_layers = 2
        n_kv_heads = 2
        head_dim = 8
        state_size = 16
        hidden_dim = 32

        # Create components
        state_bank = HiPPOStateBank(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            state_size=state_size,
        )

        adapter = WaveContextAdapter(
            hidden_dim=hidden_dim,
            state_size=state_size,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_heads=4,
        )
        adapter.gate.data.fill_(1.0)  # Open gate for testing

        # Update state
        k = torch.randn(n_kv_heads, 20, head_dim)
        v = torch.randn(n_kv_heads, 20, head_dim)
        state_bank.update(0, k, v, torch.arange(20))

        # Get flattened state
        state_flat = state_bank.get_flattened_state(0)
        assert state_flat.shape == (n_kv_heads, head_dim, 4 * state_size)

        # Run adapter
        hidden = torch.randn(1, 10, hidden_dim)
        output = adapter(hidden, state_flat)
        assert output.shape == (1, 10, hidden_dim)
        assert not torch.allclose(output, torch.zeros_like(output), atol=1e-6)

    def test_adapter_training_reduces_loss(self):
        """Verify that training the adapter on a simple task reduces loss."""
        torch.manual_seed(42)

        hidden_dim = 32
        state_size = 8
        n_kv_heads = 1
        head_dim = 4

        adapter = WaveContextAdapter(
            hidden_dim=hidden_dim,
            state_size=state_size,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_heads=4,
        )

        # Simple regression target: adapter should learn to produce a specific output
        target = torch.randn(1, 5, hidden_dim)
        hidden = torch.randn(1, 5, hidden_dim)
        state_flat = torch.randn(1, n_kv_heads, head_dim, 4 * state_size)

        optimizer = torch.optim.Adam(adapter.parameters(), lr=0.01)

        initial_loss = None
        final_loss = None

        for step in range(100):
            optimizer.zero_grad()
            output = adapter(hidden, state_flat)
            loss = (output - target).pow(2).mean()
            loss.backward()
            optimizer.step()

            if step == 0:
                initial_loss = loss.item()
            if step == 99:
                final_loss = loss.item()

        assert final_loss < initial_loss, (
            f"Loss should decrease: initial={initial_loss:.6f}, final={final_loss:.6f}"
        )
        assert adapter.gate.item() != 0.0, "Gate should have moved from zero"

    def test_multi_layer_state_accumulation(self):
        """Test that state accumulates correctly across multiple layers."""
        state_bank = HiPPOStateBank(
            n_layers=4, n_kv_heads=2, head_dim=8, state_size=16,
        )

        for layer_idx in range(4):
            k = torch.randn(2, 10, 8)
            v = torch.randn(2, 10, 8)
            state_bank.update(layer_idx, k, v, torch.arange(10))

        # All layers should have state
        for layer_idx in range(4):
            k_re, _, _, _ = state_bank.get_state(layer_idx)
            assert not (k_re == 0).all(), f"Layer {layer_idx} state is all zeros"

        # Reset should clear all
        state_bank.reset()
        for layer_idx in range(4):
            k_re, _, _, _ = state_bank.get_state(layer_idx)
            assert (k_re == 0).all()


# ---------------------------------------------------------------------------
# Run with pytest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
