# waveContext — Infinite LLM Context via HiPPO-S4D Cross-Attention

## Architecture

waveContext gives LLMs infinite context by letting them cross-attend to HiPPO-S4D
compressed state instead of reconstructing KV vectors (waveKV's fatal flaw).

Three components:
1. **HiPPOStateBank** — Analytical HiPPO-S4D state update (FIXED, zero training).
   Per-layer, per-head compressed state [head_dim, N] complex.
   Same math as waveKV's HiPPOFieldKV: S = A*S + B*x with analytical A,B.

2. **WaveContextAdapter** — Small cross-attention module (~200K params/layer).
   Q from hidden states, K/V projected from compressed state.
   Zero-init gate ensures model starts as vanilla LLaMA.
   One adapter per transformer layer.

3. **WaveContextLLaMA** — HuggingFace LLaMA wrapper with adapters + LoRA.
   Base model frozen. Only adapters + LoRA on Q/V are trained.
   Forward hooks insert adapter cross-attention after each layer.

## Key Insight

waveKV proved cos 0.94 compression at 512 tokens but 0% generation recall.
The problem: reconstructing exact KV vectors through 32 attention layers
requires cos > 0.99, which is unachievable without per-model training.

waveContext sidesteps this entirely. The adapter LEARNS what information
to extract from compressed state. It doesn't need exact reconstruction —
it needs useful information, which the HiPPO state provably preserves
(optimal polynomial approximation of full input history).

## File Layout

```
wavecontext/
  __init__.py           — Package exports
  state.py              — HiPPOStateBank + build_hippo_s4d
  adapter.py            — WaveContextAdapter (cross-attention)
  model.py              — WaveContextLLaMA, LoRALinear
train_wavecontext.py    — Training script (WikiText-103)
eval_wavecontext.py     — Evaluation (passkey, perplexity, NIAH)
tests/
  test_wavecontext.py   — Unit + integration tests
```

## Training

```bash
# Local test (CPU, tiny model)
python -m pytest tests/ -v

# Blackwell VM training
ssh -p PORT root@HOST -i ~/.ssh/ivhl_key
cd /root/waveContext
export HF_TOKEN=$HF_TOKEN

nohup python3 -u train_wavecontext.py \
    --device cuda --tf32 \
    --model NousResearch/Meta-Llama-3.1-8B \
    --state-size 128 \
    --steps 10000 \
    --batch-size 2 \
    --seq-length 4096 \
    --save-dir checkpoints/ \
    > train.log 2>&1 &

tail -f train.log
```

## Evaluation

```bash
python eval_wavecontext.py \
    --checkpoint checkpoints/best \
    --model NousResearch/Meta-Llama-3.1-8B \
    --device cuda --tf32 \
    --tests passkey perplexity niah
```

## Memory Budget (Blackwell 98GB)

| Component              | Memory    |
|------------------------|-----------|
| LLaMA 8B bf16          | ~16 GB    |
| HiPPO state bank       | ~32 MB    |
| Adapters (32 layers)   | ~25 MB    |
| LoRA weights           | ~16 MB    |
| Activations (4096 tok) | ~30-40 GB |
| **Total**              | ~50-60 GB |

## Trainable Parameters

- Adapters: 32 layers x ~200K = ~6.4M params
- LoRA (rank 16, Q/V): 64 modules x ~130K = ~8.3M params
- Total trainable: ~15M params (vs 8B frozen)

## Dependencies

- PyTorch >= 2.0
- transformers (HuggingFace)
- datasets (for WikiText-103)

## Credentials

- HuggingFace: $HF_TOKEN
- Model: NousResearch/Meta-Llama-3.1-8B
