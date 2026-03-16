"""WaveContextLLaMA — LLaMA with HiPPO cross-attention for infinite context.

Wraps a HuggingFace LLaMA model with:
  1. HiPPOStateBank — accumulates compressed state as tokens stream through
  2. WaveContextAdapter per layer — cross-attends hidden states to compressed state
  3. LoRA on Q/V projections — lightweight fine-tuning of the base model

The base model weights are frozen. Only adapters + LoRA are trained.

Forward pass per layer:
  1. Run transformer layer normally (self-attention + FFN)
  2. Extract KV from the layer's attention and update HiPPO state
  3. Feed hidden states + compressed state through the cross-attention adapter
  4. Add adapter output as residual to hidden states
  5. Continue to next layer
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from .adapter import WaveContextAdapter
from .state import HiPPOStateBank

logger = logging.getLogger(__name__)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Linear.

    Adds a trainable low-rank decomposition A @ B to the frozen weight:
        W_new = W_frozen + alpha * (B @ A) / rank

    The original weight is frozen. Only A and B are trained.

    Args:
        original: The original nn.Linear module (will be frozen).
        rank: LoRA rank (lower = fewer params, higher = more capacity).
        alpha: LoRA scaling factor.
    """

    def __init__(self, original: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha

        # Freeze original weights
        for p in self.original.parameters():
            p.requires_grad = False

        in_features = original.in_features
        out_features = original.out_features

        # A: [rank, in_features] — initialized with Kaiming
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

        # B: [out_features, rank] — initialized to zero (starts as identity)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original frozen forward
        result = self.original(x)
        # LoRA delta: x @ A^T @ B^T * scaling
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return result + lora_out.to(result.dtype)


def _apply_lora_to_model(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    target_modules: Optional[list[str]] = None,
) -> list[LoRALinear]:
    """Apply LoRA to specified linear layers in a model.

    Args:
        model: The model to modify.
        rank: LoRA rank.
        alpha: LoRA scaling.
        target_modules: Names of linear layers to wrap. Default: q_proj, v_proj.

    Returns:
        List of created LoRALinear modules.
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    lora_modules = []

    for name, module in model.named_modules():
        for target in target_modules:
            if name.endswith(target) and isinstance(module, nn.Linear):
                # Navigate to parent module
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent_name, attr_name = parts
                    parent = model.get_submodule(parent_name)
                else:
                    parent = model
                    attr_name = parts[0]

                lora = LoRALinear(module, rank=rank, alpha=alpha)
                setattr(parent, attr_name, lora)
                lora_modules.append(lora)
                logger.debug(f"Applied LoRA to {name} (rank={rank})")

    logger.info(f"Applied LoRA to {len(lora_modules)} modules")
    return lora_modules


class WaveContextLLaMA(nn.Module):
    """LLaMA model enhanced with waveContext infinite context.

    Wraps a HuggingFace LLaMA model, adding:
      - HiPPOStateBank for compressed context accumulation
      - WaveContextAdapter per layer for cross-attention to state
      - LoRA on Q/V projections for lightweight fine-tuning

    All base model weights are frozen. Only adapters and LoRA are trained.

    Args:
        model_name: HuggingFace model name (e.g., "NousResearch/Meta-Llama-3.1-8B").
        state_size: HiPPO state size N per dimension.
        adapter_heads: Number of cross-attention heads per adapter.
        lora_rank: LoRA rank for Q/V projections.
        lora_alpha: LoRA scaling factor.
        device: Target device.
        dtype: Model dtype (default: bfloat16).
        hf_token: HuggingFace API token for gated models.
    """

    def __init__(
        self,
        model_name: str = "NousResearch/Meta-Llama-3.1-8B",
        state_size: int = 128,
        adapter_heads: int = 8,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.state_size = state_size
        self.device_str = device
        self.dtype = dtype

        # Load base model
        logger.info(f"Loading {model_name} in {dtype}...")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = hf_token or os.environ.get("HF_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=token, trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
            token=token,
            trust_remote_code=True,
        )

        # Freeze ALL base model weights
        for p in self.model.parameters():
            p.requires_grad = False

        # Extract model dimensions
        config = self.model.config
        self.n_layers = config.num_hidden_layers
        self.hidden_dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = getattr(config, "num_key_value_heads", self.n_heads)
        self.head_dim = self.hidden_dim // self.n_heads

        logger.info(
            f"Model: {self.n_layers}L, {self.hidden_dim}D, "
            f"{self.n_heads}H ({self.n_kv_heads} KV), head_dim={self.head_dim}"
        )

        # Create HiPPO State Bank
        self.state_bank = HiPPOStateBank(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            state_size=state_size,
            dt=0.001,
        )
        logger.info(f"State bank: {self.state_bank}")

        # Create one WaveContextAdapter per layer
        self.adapters = nn.ModuleList([
            WaveContextAdapter(
                hidden_dim=self.hidden_dim,
                state_size=state_size,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                n_heads=adapter_heads,
            )
            for _ in range(self.n_layers)
        ])

        adapter_params = sum(a.param_count for a in self.adapters)
        logger.info(f"Adapters: {self.n_layers} x {self.adapters[0].param_count:,} = {adapter_params:,} params")

        # Apply LoRA to Q/V projections
        self.lora_modules = _apply_lora_to_model(
            self.model, rank=lora_rank, alpha=lora_alpha,
        )
        lora_params = sum(
            p.numel() for m in self.lora_modules
            for p in [m.lora_A, m.lora_B]
        )
        logger.info(f"LoRA: {len(self.lora_modules)} modules, {lora_params:,} params")

        # Move adapters and state bank to device
        self.adapters = self.adapters.to(device).float()
        self.state_bank = self.state_bank.to(device)

        # Register forward hooks on each transformer layer
        self._hooks = []
        self._install_hooks()

        # Control flag: whether to update state and run adapters
        self._adapter_active = True
        self._accumulate_state = True

        logger.info(
            f"WaveContextLLaMA ready: "
            f"{self.trainable_param_count():,} trainable params, "
            f"state_bank={self.state_bank.memory_bytes / 1024 / 1024:.2f}MB"
        )

    def _install_hooks(self) -> None:
        """Install forward hooks on each transformer layer.

        After each layer's forward pass, the hook:
          1. Extracts KV from the layer's attention cache
          2. Updates the HiPPO state bank
          3. Runs the cross-attention adapter
          4. Adds the adapter residual to the hidden states
        """
        # Access transformer layers (LLaMA architecture)
        layers = self.model.model.layers

        for layer_idx in range(self.n_layers):

            def make_hook(idx: int):
                def hook(module, args, output):
                    if not self._adapter_active:
                        return output

                    # output is a tuple: (hidden_states, ..., present_key_value)
                    # For LLaMA, output[0] is hidden_states
                    if isinstance(output, tuple):
                        hidden_states = output[0]
                    else:
                        hidden_states = output

                    # Get the state for this layer and run adapter
                    state_flat = self.state_bank.get_flattened_state(idx)

                    # Ensure hidden_states has batch dimension
                    if hidden_states.dim() == 2:
                        hidden_states = hidden_states.unsqueeze(0)

                    # Run adapter in float32 for stability
                    adapter_input = hidden_states.float()
                    state_input = state_flat.float()

                    # Only run adapter if state has been accumulated
                    if self.state_bank.n_updates[idx] > 0:
                        residual = self.adapters[idx](adapter_input, state_input)
                        hidden_states = hidden_states + residual.to(hidden_states.dtype)

                    if isinstance(output, tuple):
                        return (hidden_states,) + output[1:]
                    return hidden_states

                return hook

            h = layers[layer_idx].register_forward_hook(make_hook(layer_idx))
            self._hooks.append(h)

    def _extract_and_update_kv(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Extract KV from attention output and update state bank.

        Args:
            layer_idx: Which layer.
            key_states: [batch, n_kv_heads, seq_len, head_dim].
            value_states: [batch, n_kv_heads, seq_len, head_dim].
            positions: [seq_len].
        """
        # Use first batch element for state update
        k = key_states[0]  # [n_kv_heads, seq_len, head_dim]
        v = value_states[0]

        with torch.no_grad():
            self.state_bank.update(layer_idx, k, v, positions)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with HiPPO state accumulation and adapter cross-attention.

        For training, call this with a chunk of tokens. The state bank should
        have been pre-loaded with prefix tokens via accumulate_prefix().

        Args:
            input_ids: Token IDs [batch, seq_len].
            labels: Target token IDs for LM loss [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            use_cache: Whether to return KV cache (for generation).

        Returns:
            Dict with 'loss' (if labels provided), 'logits', and optionally 'past_key_values'.
        """
        # Run through the model — hooks handle adapter insertion
        outputs = self.model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            use_cache=use_cache,
            output_hidden_states=False,
        )

        result = {"logits": outputs.logits}
        if outputs.loss is not None:
            result["loss"] = outputs.loss
        if use_cache and hasattr(outputs, "past_key_values"):
            result["past_key_values"] = outputs.past_key_values

        return result

    @torch.no_grad()
    def accumulate_prefix(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 512,
    ) -> None:
        """Process a prefix sequence to build up HiPPO state, without gradients.

        Runs the prefix through the model in chunks, extracting KV at each
        layer and accumulating into the state bank. No gradients are tracked.

        After this call, the state bank contains compressed context from the
        entire prefix, ready for the adapter to read during training on the
        continuation.

        Args:
            input_ids: Prefix token IDs [batch, prefix_len].
            chunk_size: Process this many tokens at a time to manage memory.
        """
        self._adapter_active = False  # Don't run adapters during prefix
        self._accumulate_state = True

        B, total_len = input_ids.shape
        device = input_ids.device

        # Process in chunks
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            chunk_ids = input_ids[:, start:end]
            positions = torch.arange(start, end, device=device)

            # Run model forward to get KV states
            outputs = self.model(
                input_ids=chunk_ids,
                use_cache=True,
                output_hidden_states=True,
            )

            # Extract KV from past_key_values and update state bank
            if hasattr(outputs, "past_key_values") and outputs.past_key_values is not None:
                for layer_idx, kv in enumerate(outputs.past_key_values):
                    # kv is (key_states, value_states) each [B, n_kv_heads, seq, head_dim]
                    k, v = kv[0], kv[1]
                    self._extract_and_update_kv(layer_idx, k, v, positions)

        self._adapter_active = True  # Re-enable adapters for training

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Generate text with waveContext infinite context.

        The state bank should be pre-loaded via accumulate_prefix() with
        context tokens. Generation uses both the immediate context window
        AND the compressed state through the adapters.

        Args:
            input_ids: Prompt token IDs [1, prompt_len].
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k sampling.
            top_p: Nucleus sampling threshold.

        Returns:
            Generated token IDs [1, prompt_len + max_new_tokens].
        """
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # Use last chunk for model input (within context window)
            context_window = min(generated.shape[1], 2048)
            model_input = generated[:, -context_window:]

            outputs = self.forward(model_input, use_cache=False)
            logits = outputs["logits"][:, -1, :] / temperature

            # Top-k filtering
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(
                    torch.softmax(sorted_logits, dim=-1), dim=-1
                )
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)

            # Check for EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return generated

    def trainable_params(self) -> list[nn.Parameter]:
        """Return only the trainable parameters (adapters + LoRA)."""
        params = []
        # Adapter parameters
        for adapter in self.adapters:
            params.extend(p for p in adapter.parameters() if p.requires_grad)
        # LoRA parameters
        for lora in self.lora_modules:
            params.extend([lora.lora_A, lora.lora_B])
        return params

    def trainable_param_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.trainable_params())

    def save_adapter(self, path: str | Path) -> None:
        """Save only the trained components (adapters + LoRA weights).

        Args:
            path: Directory to save to. Creates if doesn't exist.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save adapter weights
        adapter_state = {
            f"adapter_{i}": adapter.state_dict()
            for i, adapter in enumerate(self.adapters)
        }
        torch.save(adapter_state, path / "adapters.pt")

        # Save LoRA weights
        lora_state = {}
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                lora_state[name] = {
                    "lora_A": module.lora_A.data,
                    "lora_B": module.lora_B.data,
                }
        torch.save(lora_state, path / "lora.pt")

        # Save config
        config = {
            "model_name": self.model_name,
            "state_size": self.state_size,
            "n_layers": self.n_layers,
            "hidden_dim": self.hidden_dim,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "adapter_heads": self.adapters[0].n_heads,
        }
        torch.save(config, path / "config.pt")

        total_bytes = sum(
            (path / f).stat().st_size for f in ["adapters.pt", "lora.pt", "config.pt"]
        )
        logger.info(f"Saved adapter weights to {path} ({total_bytes / 1024 / 1024:.2f} MB)")

    def load_adapter(self, path: str | Path) -> None:
        """Load trained adapter and LoRA weights.

        Args:
            path: Directory containing adapters.pt, lora.pt, config.pt.
        """
        path = Path(path)

        # Load adapters
        adapter_state = torch.load(path / "adapters.pt", map_location="cpu", weights_only=True)
        for i, adapter in enumerate(self.adapters):
            adapter.load_state_dict(adapter_state[f"adapter_{i}"])

        # Load LoRA
        lora_state = torch.load(path / "lora.pt", map_location="cpu", weights_only=True)
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear) and name in lora_state:
                module.lora_A.data.copy_(lora_state[name]["lora_A"])
                module.lora_B.data.copy_(lora_state[name]["lora_B"])

        logger.info(f"Loaded adapter weights from {path}")

    def reset_state(self) -> None:
        """Clear the HiPPO state bank (for new sequence)."""
        self.state_bank.reset()

    def remove_hooks(self) -> None:
        """Remove all forward hooks (for cleanup)."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __del__(self):
        self.remove_hooks()
