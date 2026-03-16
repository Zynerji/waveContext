#!/usr/bin/env python3
"""Train waveContext adapters on WikiText-103 long sequences.

Training strategy:
  1. Take a long sequence (4096+ tokens)
  2. Split into prefix (first half) and target (second half)
  3. Process prefix through model WITHOUT gradients (accumulates HiPPO state)
  4. Process target through model WITH gradients (adapter reads from state)
  5. Compute LM loss on target tokens only

The key insight: the prefix builds up compressed context in the HiPPO state
bank. The adapters learn to cross-attend to this state, extracting useful
information for next-token prediction on the continuation.

Usage:
    python train_wavecontext.py --device cuda --tf32 --steps 5000

    # On Blackwell VM:
    nohup python3 -u train_wavecontext.py --device cuda --tf32 \
        --model NousResearch/Meta-Llama-3.1-8B \
        --state-size 128 --steps 10000 --batch-size 2 \
        --save-dir checkpoints/ > train.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_wikitext_data(tokenizer, max_length: int = 4096, split: str = "train"):
    """Load WikiText-103 and concatenate into long sequences.

    Returns a list of tokenized sequences, each of length max_length.
    """
    from datasets import load_dataset

    logger.info(f"Loading WikiText-103 ({split})...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)

    # Concatenate all text
    all_text = "\n\n".join(
        text for text in dataset["text"] if text.strip()
    )

    logger.info(f"Tokenizing {len(all_text):,} characters...")
    tokens = tokenizer.encode(all_text, add_special_tokens=False)
    logger.info(f"Total tokens: {len(tokens):,}")

    # Split into fixed-length sequences
    sequences = []
    for i in range(0, len(tokens) - max_length, max_length):
        sequences.append(tokens[i : i + max_length])

    logger.info(f"Created {len(sequences)} sequences of length {max_length}")
    return sequences


def train(args):
    """Main training loop."""
    from wavecontext.model import WaveContextLLaMA

    # Set up TF32
    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("TF32 enabled")

    # Load model
    model = WaveContextLLaMA(
        model_name=args.model,
        state_size=args.state_size,
        adapter_heads=args.adapter_heads,
        lora_rank=args.lora_rank,
        device=args.device,
        dtype=torch.bfloat16,
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
    )

    # Load training data
    sequences = load_wikitext_data(
        model.tokenizer,
        max_length=args.seq_length,
        split="train",
    )

    # Load validation data
    val_sequences = load_wikitext_data(
        model.tokenizer,
        max_length=args.seq_length,
        split="validation",
    )

    # Optimizer — only trainable params
    trainable_params = model.trainable_params()
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    # Cosine schedule with warmup
    def lr_schedule(step):
        if step < args.warmup_steps:
            return step / max(args.warmup_steps, 1)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    # AMP scaler for mixed precision
    scaler = GradScaler(enabled=args.device == "cuda")

    # Training state
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    train_losses = []
    step = 0

    prefix_len = args.seq_length // 2
    target_len = args.seq_length - prefix_len

    logger.info(
        f"\nTraining config:\n"
        f"  Model: {args.model}\n"
        f"  State size: {args.state_size}\n"
        f"  Sequence length: {args.seq_length} (prefix={prefix_len}, target={target_len})\n"
        f"  Batch size: {args.batch_size}\n"
        f"  Steps: {args.steps}\n"
        f"  LR: {args.lr}\n"
        f"  Trainable params: {model.trainable_param_count():,}\n"
        f"  Save dir: {save_dir}\n"
    )

    # Training loop
    model.adapters.train()
    t0 = time.time()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        batch_loss = 0.0

        for b in range(args.batch_size):
            # Sample a random sequence
            seq_idx = torch.randint(0, len(sequences), (1,)).item()
            tokens = sequences[seq_idx]

            # Split into prefix and target
            prefix_ids = torch.tensor(
                [tokens[:prefix_len]], dtype=torch.long, device=args.device,
            )
            target_ids = torch.tensor(
                [tokens[prefix_len:]], dtype=torch.long, device=args.device,
            )

            # Step 1: Process prefix (no gradients, accumulate state)
            model.reset_state()
            model.accumulate_prefix(prefix_ids, chunk_size=args.chunk_size)

            # Step 2: Process target WITH gradients
            # Labels are shifted target (predict next token)
            labels = target_ids.clone()

            with autocast(device_type=args.device, dtype=torch.bfloat16):
                outputs = model.forward(
                    input_ids=target_ids,
                    labels=labels,
                )
                loss = outputs["loss"] / args.batch_size

            scaler.scale(loss).backward()
            batch_loss += loss.item()

        # Gradient clipping
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_losses.append(batch_loss)

        # Logging
        if step % args.log_every == 0:
            elapsed = time.time() - t0
            steps_per_sec = step / elapsed
            lr_current = scheduler.get_last_lr()[0]

            # Gate values across layers
            gate_values = [
                torch.tanh(a.gate).item() for a in model.adapters
            ]
            gate_mean = sum(gate_values) / len(gate_values)
            gate_max = max(gate_values)

            avg_loss = sum(train_losses[-args.log_every:]) / min(args.log_every, len(train_losses))
            logger.info(
                f"Step {step}/{args.steps} | "
                f"loss={avg_loss:.4f} | "
                f"lr={lr_current:.2e} | "
                f"grad={grad_norm:.2f} | "
                f"gate_mean={gate_mean:.4f} gate_max={gate_max:.4f} | "
                f"{steps_per_sec:.2f} steps/s"
            )

        # Validation
        if step % args.eval_every == 0:
            val_loss = evaluate(model, val_sequences, args)
            logger.info(f"  VAL loss={val_loss:.4f} (best={best_val_loss:.4f})")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.save_adapter(save_dir / "best")
                logger.info(f"  Saved best checkpoint (val_loss={val_loss:.4f})")

        # Periodic save
        if step % args.save_every == 0:
            model.save_adapter(save_dir / f"step_{step}")

    # Final save
    model.save_adapter(save_dir / "final")

    # Save training log
    log_data = {
        "model": args.model,
        "state_size": args.state_size,
        "steps": args.steps,
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "trainable_params": model.trainable_param_count(),
        "elapsed_seconds": time.time() - t0,
        "gate_values": [torch.tanh(a.gate).item() for a in model.adapters],
    }
    with open(save_dir / "training_log.json", "w") as f:
        json.dump(log_data, f, indent=2)

    logger.info(
        f"\nTraining complete!\n"
        f"  Best val loss: {best_val_loss:.4f}\n"
        f"  Final train loss: {train_losses[-1]:.4f}\n"
        f"  Elapsed: {time.time() - t0:.0f}s\n"
        f"  Checkpoints: {save_dir}\n"
    )


@torch.no_grad()
def evaluate(model, val_sequences, args, max_batches: int = 20) -> float:
    """Evaluate perplexity on validation data."""
    model.adapters.eval()
    total_loss = 0.0
    n_batches = 0

    prefix_len = args.seq_length // 2

    for i in range(min(max_batches, len(val_sequences))):
        tokens = val_sequences[i]

        prefix_ids = torch.tensor(
            [tokens[:prefix_len]], dtype=torch.long, device=args.device,
        )
        target_ids = torch.tensor(
            [tokens[prefix_len:]], dtype=torch.long, device=args.device,
        )

        model.reset_state()
        model.accumulate_prefix(prefix_ids, chunk_size=args.chunk_size)

        with autocast(device_type=args.device, dtype=torch.bfloat16):
            outputs = model.forward(input_ids=target_ids, labels=target_ids)
            total_loss += outputs["loss"].item()
        n_batches += 1

    model.adapters.train()
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="Train waveContext adapters")
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--state-size", type=int, default=128)
    parser.add_argument("--adapter-heads", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--hf-token", type=str, default=None)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
