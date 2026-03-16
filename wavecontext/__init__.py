"""waveContext — Infinite LLM context via HiPPO-S4D cross-attention.

Instead of reconstructing KV vectors from compressed state (waveKV's fatal flaw),
waveContext lets the model CROSS-ATTEND directly to the compressed HiPPO state.
A small adapter (~200K params/layer) learns to read the state, while the state
itself uses proven zero-training HiPPO-S4D compression (cos 0.94 @ 512 tokens).

Architecture:
  1. HiPPOStateBank — fixed analytical state update (no training)
  2. WaveContextAdapter — learned cross-attention from hidden states to state
  3. WaveContextLLaMA — HuggingFace LLaMA + adapters + LoRA

The key insight: waveKV achieved cos 0.94 compression but 0% generation recall
because reconstructing exact KV vectors through 32 layers fails catastrophically.
waveContext sidesteps this entirely — the adapter learns what information to
extract from the compressed representation, not how to reconstruct exact vectors.
"""

__version__ = "0.1.0"

from .state import HiPPOStateBank
from .adapter import WaveContextAdapter
from .model import WaveContextLLaMA

__all__ = ["HiPPOStateBank", "WaveContextAdapter", "WaveContextLLaMA"]
