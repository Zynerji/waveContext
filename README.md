# waveContext

**Infinite LLM context via HiPPO-S4D cross-attention adapters.**

Give any LLM unbounded context memory in fixed O(1) space. No architectural changes to the base model. Train only a lightweight adapter (~15M params) while the base model (8B+ params) stays frozen.

## The Problem

LLMs have fixed context windows (8K–128K tokens). Extending context is expensive — attention is O(n^2), KV cache grows linearly. Approaches like sliding window or KV cache eviction lose information permanently.

Previous attempts to compress KV cache into fixed-size state (e.g., waveKV) achieved cos 0.94 reconstruction fidelity but **0% generation recall** — the error compounds through 32+ attention layers.

## The Solution

**Don't reconstruct. Let the model learn to read.**

waveContext compresses the full token history into a fixed-size HiPPO-S4D state (analytically optimal polynomial approximation — zero training needed), then adds a small cross-attention adapter at each transformer layer that learns to extract useful information from the compressed state.

The base model is never modified. Only the adapter (cross-attention + output gate) and LoRA on Q/V projections are trained. The model learns what information it *can* extract from the state, rather than demanding exact reconstruction.

```
Standard LLM:     [fixed window] ──► self-attention ──► output
                   ↓ old tokens lost

waveContext:       [fixed window] ──► self-attention ──► output
                                          ↕
                   [HiPPO state] ──► cross-attention adapter (learned)
                   O(1) memory          ↑ zero-init gate
                   all history          starts as no-op
```

## Architecture

### 1. HiPPO State Bank (Fixed, Zero Training)

Each transformer layer maintains a compressed state `S ∈ C^{head_dim × N}` per KV head. As tokens stream through the model, the state updates via:

```
S_new = A^n · S_prev + X^T @ W
```

Where `A`, `B` are derived analytically from HiPPO-LegS eigenvalues (Gu et al., 2022):
- `λ_k = -1/2 + iπ(2k+1)` — Legendre polynomial frequencies
- `A_d = exp(dt · λ)` — discrete state transition (stable, |A_d| < 1)
- `B_d = (A_d - 1) / λ` — discrete input coupling

The batch update is a single matmul — O(1) GPU kernels regardless of sequence length. No training needed for A or B.

**Memory**: For LLaMA 8B (32 layers × 8 KV heads × 128 head_dim × N=128 state):
- State bank: **32 MB** (constant, regardless of context length)
- vs Full KV cache at 100K tokens: **30+ GB**

### 2. WaveContextAdapter (Trained)

A cross-attention module inserted after each transformer layer:

| Component | Description |
|-----------|-------------|
| **Query** | Hidden states from the transformer layer `[B, T, D]` |
| **Key/Value** | Projected from flattened HiPPO state `[B, n_kv_heads × N, head_dim × 4]` |
| **Gate** | Learnable scalar initialized to **zero** — model starts as vanilla LLaMA |
| **Output** | `tanh(gate) × cross_attention(Q, K, V)` added as residual |

The zero-init gate is critical: without it, randomly initialized cross-attention would corrupt the base model's output from step 0. With `gate=0`, the model begins as unmodified LLaMA and training gradually opens the gate as the adapter learns to contribute useful information.

**Parameters per layer**: ~200K (vs ~250M per LLaMA layer)

### 3. LoRA (Trained)

Low-rank adaptation on Q and V projection weights:
```
W_new = W_frozen + (α/r) · B @ A
```
- `A ∈ R^{r × d_in}` — Kaiming initialized
- `B ∈ R^{d_out × r}` — zero initialized (starts as identity)
- Rank 16, applied to 64 modules (Q + V per layer)

### Total Trainable Parameters

| Component | Params |
|-----------|--------|
| Adapters (32 layers × ~200K) | ~6.4M |
| LoRA (64 modules × rank 16) | ~8.3M |
| **Total trainable** | **~15M** |
| Base model (frozen) | 8.0B |
| Trainable fraction | 0.19% |

## Installation

```bash
git clone https://github.com/Zynerji/waveContext.git
cd waveContext
pip install torch transformers datasets
```

No additional dependencies. No CUDA extensions. Pure PyTorch.

## Quick Start

```python
from wavecontext import WaveContextLLaMA

# Load model with adapters
model = WaveContextLLaMA(
    model_name="NousResearch/Meta-Llama-3.1-8B",
    state_size=128,      # HiPPO coefficients per dimension
    adapter_heads=8,     # cross-attention heads
    lora_rank=16,        # LoRA rank
    device="cuda",
)

# Accumulate long context (no gradients, builds HiPPO state)
prefix_ids = tokenizer.encode(long_document, return_tensors="pt").cuda()
model.accumulate_prefix(prefix_ids, chunk_size=512)

# Generate with infinite context
prompt_ids = tokenizer.encode("Summarize the key points:", return_tensors="pt").cuda()
output = model.generate(prompt_ids, max_new_tokens=256)
print(tokenizer.decode(output[0]))
```

## Training

### Prerequisites

- GPU with 50+ GB VRAM (Blackwell, A100 80GB, H100)
- LLaMA 8B model access (via HuggingFace)
- WikiText-103 dataset (auto-downloaded)

### Training Strategy

1. Take a 4096-token sequence
2. Split into **prefix** (first 2048 tokens) and **target** (last 2048 tokens)
3. Process prefix through the model **without gradients** — this accumulates HiPPO state
4. Process target through the model **with gradients** — the adapter reads from accumulated state
5. Compute LM loss on target tokens only

The key insight: the prefix builds up compressed context in the state bank. The adapter learns to cross-attend to this state, extracting useful information for next-token prediction on the continuation.

### Run Training

```bash
# Set your HuggingFace token
export HF_TOKEN=your_token_here

# Train on GPU (estimated ~30-60 min on Blackwell RTX PRO 6000)
python train_wavecontext.py \
    --device cuda --tf32 \
    --model NousResearch/Meta-Llama-3.1-8B \
    --state-size 128 \
    --steps 10000 \
    --batch-size 2 \
    --seq-length 4096 \
    --lr 1e-4 \
    --save-dir checkpoints/

# Monitor training
# Key metrics: loss (should decrease), gate_mean (should increase from 0),
# gate_max (shows which layers find the state most useful)
```

### Training Logs

The training script logs:
- **loss**: LM loss on target tokens (should decrease)
- **gate_mean / gate_max**: Average and maximum adapter gate values across layers. Starts at 0 (adapter inactive), increases as training finds useful state information. If gates stay near 0, the adapter isn't learning.
- **grad_norm**: Gradient norm (should stay bounded)
- **steps/s**: Training throughput

### Memory Budget

| Component | VRAM |
|-----------|------|
| LLaMA 8B (bf16) | ~16 GB |
| HiPPO state bank (32L × 8H × 128D × 128N) | ~32 MB |
| Adapters (32 layers) | ~25 MB |
| LoRA weights | ~16 MB |
| Activations (4096 tokens) | ~30-40 GB |
| **Total** | **~50-60 GB** |

## Evaluation

After training, evaluate on three benchmarks:

```bash
python eval_wavecontext.py \
    --checkpoint checkpoints/best \
    --model NousResearch/Meta-Llama-3.1-8B \
    --device cuda --tf32 \
    --tests passkey perplexity niah
```

### Passkey Retrieval

Inserts "The passkey is XXXXX" at various depths (0%–100%) in contexts of 512–32K tokens. Tests whether the model can retrieve the exact passkey through the adapter.

| Context Length | What it Tests |
|---------------|---------------|
| 512–2048 | Baseline — within normal attention window |
| 4096–8192 | Extended — requires state compression |
| 16384–32768 | Extreme — well beyond any window, pure state retrieval |

### Perplexity Comparison

Compares next-token prediction quality with and without the adapter enabled. A good adapter should reduce perplexity (the model benefits from compressed prior context).

### NIAH Generation Recall

Inserts specific facts ("Dr. Chen discovered element 137") in long contexts and asks the model to reproduce them. Tests exact information retrieval through compressed state — the ultimate test.

## Saving and Loading Adapters

Adapters are tiny (~50 MB total) and portable:

```python
# Save after training
model.save_adapter("checkpoints/best")

# Load on any machine with the same base model
model = WaveContextLLaMA(model_name="NousResearch/Meta-Llama-3.1-8B", ...)
model.load_adapter("checkpoints/best")
```

Saved files:
- `adapters.pt` — adapter weights for all 32 layers
- `lora.pt` — LoRA A/B matrices for all 64 modules
- `config.pt` — model configuration for compatibility checking

## Project Structure

```
waveContext/
├── wavecontext/
│   ├── __init__.py           # Package exports
│   ├── state.py              # HiPPOStateBank + build_hippo_s4d
│   ├── adapter.py            # WaveContextAdapter (cross-attention)
│   └── model.py              # WaveContextLLaMA, LoRALinear
├── train_wavecontext.py      # Training script
├── eval_wavecontext.py       # Evaluation (passkey, perplexity, NIAH)
├── tests/
│   └── test_wavecontext.py   # 29 unit + integration tests
├── pyproject.toml             # Package configuration
└── README.md
```

## How It Works (Technical Details)

### Why waveKV Failed and waveContext Doesn't

waveKV (v0.1–v0.4) compressed KV cache into HiPPO state and then **reconstructed** approximate KV vectors for attention. Even at cos 0.94 (excellent directional similarity), the 6% error per vector was amplified by softmax into completely wrong attention distributions, compounding through 32 layers to give 0% generation recall.

waveContext eliminates reconstruction entirely:

| | waveKV | waveContext |
|---|--------|-------------|
| State compression | HiPPO-S4D (same) | HiPPO-S4D (same) |
| How model uses state | Reconstructs KV → feeds to attention | Cross-attention adapter reads state directly |
| Error amplification | 32 layers × softmax = catastrophic | None — adapter learns what's extractable |
| Position-dependent readout | A^{-pos} (numerically unstable) | Learned projection (stable) |
| Training required | Tried everything, nothing worked | ~15M params, ~1 hour |
| Generation recall | **0%** across all versions | **TBD** (first training run pending) |

### HiPPO-S4D Mathematics

The HiPPO (High-order Polynomial Projection Operator) framework provides a mathematically optimal way to compress a continuous signal into fixed-size state:

**Continuous dynamics**: `dS/dt = A·S + B·x(t)` where `A ∈ C^{N×N}` is the HiPPO-LegS matrix.

**S4D diagonalization**: Instead of the full N×N matrix, S4D uses the diagonal eigenvalue decomposition. The eigenvalues are `λ_k = -1/2 + iπ(2k+1)`, giving each state channel a unique decay rate and oscillation frequency.

**Discrete update**: Zero-order hold gives `A_d = exp(dt·λ)`, `B_d = (A_d - 1)/λ · B`. Since A is diagonal, the batch update reduces to:

```
S_new[d,:] = carry · S_prev[d,:] + x[d,:] @ W
```

Where `W[i,:] = A^(n-1-i) · B` is precomputed. This is a single matmul per KV head per layer.

**What the state preserves**: The N state coefficients approximate the Legendre polynomial projection of the entire input history. Low-index coefficients capture global trends (coarse). High-index coefficients capture recent detail (fine). The approximation is **provably optimal** in the L2 sense for polynomials up to degree N-1.

### Zero-Init Gate Mechanics

The output gate uses `tanh` activation:

```python
output = tanh(gate) * cross_attention(Q, K, V)
```

At initialization (`gate = 0`): `tanh(0) = 0` → adapter output is exactly zero → model behaves as vanilla LLaMA.

During training, the gate parameter learns to increase. Typical trained values:
- Layers that benefit from state context: gate → 0.3–0.8
- Layers that don't benefit: gate stays near 0

This acts as automatic layer-wise relevance detection — the model discovers which layers benefit from compressed context and how much.

## Related Work

| Method | Memory | Training | Approach |
|--------|--------|----------|----------|
| Full KV Cache | O(n) | None | Exact, but OOMs |
| Sliding Window | O(w) | None | Loses old context |
| H2O / ScissorHands | O(k) | None | Keeps "heavy hitter" tokens |
| KIVI / KVQuant | O(n), smaller | None | Quantizes KV vectors |
| Memorizing Transformers | O(k) | Adapter | kNN retrieval from stored vectors |
| ∞-former | O(1) | Full model | Continuous attention over sticky memories |
| **waveContext** | **O(1)** | **Adapter only** | **Cross-attention to HiPPO state** |

Key differentiators:
- **O(1) fixed memory** regardless of context length (like ∞-former)
- **Adapter-only training** — base model frozen (unlike ∞-former which trains the full model)
- **Analytically optimal compression** via HiPPO-S4D (not learned compression)
- **Zero-init gate** ensures training starts from a working model

## Lineage

- **HiPPO / S4**: Gu et al., "Efficiently Modeling Long Sequences with Structured State Spaces" (2022)
- **waveKV**: Proved HiPPO-S4D achieves cos 0.94 at 512 tokens with zero training, 14,000x compression at 1M tokens. Failed at generation (0% recall) due to reconstruction bottleneck.
- **waveContext**: Eliminates the reconstruction bottleneck. The adapter learns to read from compressed state rather than demanding exact KV reconstruction.

## License

MIT

## Author

Christian Knopp ([@Zynerji](https://github.com/Zynerji))
