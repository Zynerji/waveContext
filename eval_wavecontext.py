#!/usr/bin/env python3
"""Evaluate waveContext on passkey retrieval, perplexity, and NIAH generation recall.

Tests:
  1. Passkey retrieval: Insert "The passkey is XXXXX" at various depths in long
     context, then ask the model to retrieve it.
  2. Perplexity comparison: waveContext vs standard LLaMA on long documents.
  3. NIAH generation recall: Insert a specific fact, ask model to reproduce it.

Usage:
    python eval_wavecontext.py --checkpoint checkpoints/best \
        --model NousResearch/Meta-Llama-3.1-8B --device cuda --tf32
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def generate_passkey_test(
    tokenizer,
    context_length: int,
    passkey_depth: float = 0.5,
    passkey: str | None = None,
) -> tuple[str, str, str]:
    """Generate a passkey retrieval test.

    Args:
        tokenizer: HuggingFace tokenizer.
        context_length: Total context length in tokens.
        passkey_depth: Where to insert the passkey (0=start, 1=end).
        passkey: The passkey to insert. Random 5-digit if None.

    Returns:
        (full_text, passkey, prompt_suffix)
    """
    if passkey is None:
        passkey = str(random.randint(10000, 99999))

    passkey_sentence = f"The passkey is {passkey}. Remember this passkey."

    # Generate filler text (boring, repetitive)
    filler_sentences = [
        "The weather has been quite pleasant this week with mild temperatures.",
        "There are many different types of trees in the forest nearby.",
        "The local library has a wonderful collection of historical books.",
        "Traffic on the main highway has been flowing smoothly today.",
        "The annual community festival is being planned for next month.",
        "Several new restaurants have opened in the downtown area recently.",
        "The school board meeting discussed budget allocations for next year.",
        "Parks and recreation services announced new weekend programs.",
        "The city council approved the new infrastructure improvement plan.",
        "Local farmers reported a good harvest season this year.",
    ]

    # Build context with passkey at specified depth
    # First, figure out how many filler tokens we need
    passkey_tokens = len(tokenizer.encode(passkey_sentence, add_special_tokens=False))
    prompt_suffix = "\n\nWhat is the passkey mentioned in the text above? The passkey is"
    suffix_tokens = len(tokenizer.encode(prompt_suffix, add_special_tokens=False))

    filler_needed = context_length - passkey_tokens - suffix_tokens
    insert_point = int(filler_needed * passkey_depth)

    # Build filler text
    filler_tokens_so_far = 0
    filler_parts_before = []
    filler_parts_after = []
    current = filler_parts_before

    i = 0
    while filler_tokens_so_far < filler_needed:
        sentence = filler_sentences[i % len(filler_sentences)]
        sentence_tokens = len(tokenizer.encode(sentence, add_special_tokens=False))

        if filler_tokens_so_far + sentence_tokens > filler_needed:
            break

        current.append(sentence)
        filler_tokens_so_far += sentence_tokens

        if filler_tokens_so_far >= insert_point and current is filler_parts_before:
            current = filler_parts_after

        i += 1

    before_text = " ".join(filler_parts_before)
    after_text = " ".join(filler_parts_after)
    full_text = f"{before_text} {passkey_sentence} {after_text}{prompt_suffix}"

    return full_text, passkey, prompt_suffix


def test_passkey_retrieval(model, args) -> dict:
    """Test passkey retrieval at various context lengths and depths.

    Returns results dict with accuracy per (context_length, depth) pair.
    """
    context_lengths = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    depths = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_trials = args.n_trials

    results = {}

    for ctx_len in context_lengths:
        for depth in depths:
            key = f"ctx{ctx_len}_depth{depth:.2f}"
            correct = 0
            total = 0

            for trial in range(n_trials):
                full_text, passkey, suffix = generate_passkey_test(
                    model.tokenizer, ctx_len, passkey_depth=depth,
                )

                tokens = model.tokenizer.encode(full_text, return_tensors="pt")
                tokens = tokens.to(args.device)

                # Split: everything before the suffix prompt is prefix
                suffix_tokens = model.tokenizer.encode(suffix, add_special_tokens=False)
                prefix_len = tokens.shape[1] - len(suffix_tokens)

                model.reset_state()

                # Accumulate prefix into HiPPO state
                prefix_ids = tokens[:, :prefix_len]
                model.accumulate_prefix(prefix_ids, chunk_size=512)

                # Generate continuation
                prompt_ids = tokens[:, prefix_len:]
                generated = model.generate(
                    prompt_ids,
                    max_new_tokens=10,
                    temperature=0.1,
                    top_k=5,
                )

                # Check if passkey appears in generated text
                generated_text = model.tokenizer.decode(
                    generated[0, prompt_ids.shape[1]:], skip_special_tokens=True,
                )
                if passkey in generated_text:
                    correct += 1
                total += 1

                logger.debug(
                    f"  {key} trial {trial}: passkey={passkey}, "
                    f"generated='{generated_text.strip()}', "
                    f"{'PASS' if passkey in generated_text else 'FAIL'}"
                )

            accuracy = correct / max(total, 1)
            results[key] = {
                "context_length": ctx_len,
                "depth": depth,
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
            }
            logger.info(
                f"Passkey {key}: {correct}/{total} = {accuracy:.1%}"
            )

    return results


def test_perplexity(model, args) -> dict:
    """Compare perplexity: waveContext vs vanilla (no adapter).

    Uses WikiText-103 validation set.
    """
    from datasets import load_dataset

    logger.info("Loading WikiText-103 validation for perplexity test...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    all_text = "\n\n".join(text for text in dataset["text"] if text.strip())

    tokens = model.tokenizer.encode(all_text, add_special_tokens=False)
    seq_len = args.seq_length
    n_eval = min(args.n_perplexity_seqs, len(tokens) // seq_len)

    results = {"with_adapter": [], "without_adapter": []}

    for i in range(n_eval):
        start = i * seq_len
        chunk = tokens[start : start + seq_len]

        input_ids = torch.tensor([chunk], dtype=torch.long, device=args.device)
        prefix_len = seq_len // 2
        prefix_ids = input_ids[:, :prefix_len]
        target_ids = input_ids[:, prefix_len:]

        # With adapter
        model.reset_state()
        model._adapter_active = True
        model.accumulate_prefix(prefix_ids, chunk_size=512)

        with torch.no_grad():
            outputs = model.forward(input_ids=target_ids, labels=target_ids)
            loss_with = outputs["loss"].item()

        results["with_adapter"].append(loss_with)

        # Without adapter (disable hooks)
        model.reset_state()
        model._adapter_active = False

        with torch.no_grad():
            outputs = model.forward(input_ids=target_ids, labels=target_ids)
            loss_without = outputs["loss"].item()

        results["without_adapter"].append(loss_without)
        model._adapter_active = True

        if (i + 1) % 5 == 0:
            avg_with = sum(results["with_adapter"]) / len(results["with_adapter"])
            avg_without = sum(results["without_adapter"]) / len(results["without_adapter"])
            logger.info(
                f"  Perplexity [{i+1}/{n_eval}]: "
                f"with_adapter={math.exp(avg_with):.2f}, "
                f"without_adapter={math.exp(avg_without):.2f}"
            )

    import math

    avg_loss_with = sum(results["with_adapter"]) / len(results["with_adapter"])
    avg_loss_without = sum(results["without_adapter"]) / len(results["without_adapter"])

    summary = {
        "with_adapter_ppl": math.exp(avg_loss_with),
        "without_adapter_ppl": math.exp(avg_loss_without),
        "with_adapter_loss": avg_loss_with,
        "without_adapter_loss": avg_loss_without,
        "n_sequences": n_eval,
        "seq_length": seq_len,
        "improvement": math.exp(avg_loss_without) - math.exp(avg_loss_with),
    }

    logger.info(
        f"Perplexity: with_adapter={summary['with_adapter_ppl']:.2f}, "
        f"without_adapter={summary['without_adapter_ppl']:.2f}, "
        f"improvement={summary['improvement']:.2f}"
    )

    return summary


def test_niah_recall(model, args) -> dict:
    """Needle-in-a-haystack generation recall test.

    Inserts a specific fact in the context, then asks the model to recall it.
    Tests whether the adapter can extract specific information from compressed state.
    """
    needles = [
        ("The capital of Freedonia is Gloriana.", "What is the capital of Freedonia?", "Gloriana"),
        ("Dr. Samantha Chen discovered element 137 in 2025.", "Who discovered element 137?", "Samantha Chen"),
        ("The secret code is 'blue whale dancing'.", "What is the secret code?", "blue whale dancing"),
        ("Project Moonbeam launched on March 15, 2024.", "When did Project Moonbeam launch?", "March 15"),
        ("The recipe calls for exactly 3.7 grams of saffron.", "How many grams of saffron does the recipe need?", "3.7"),
    ]

    context_lengths = [1024, 2048, 4096, 8192, 16384]
    results = {}

    filler_base = (
        "This is a passage of text that provides general information about various topics. "
        "It discusses everyday matters such as weather patterns, community events, and local news. "
    ) * 20

    for ctx_len in context_lengths:
        correct = 0
        total = 0

        for needle_text, question, expected in needles:
            # Build context with needle at 50% depth
            filler_tokens = model.tokenizer.encode(filler_base, add_special_tokens=False)
            needle_tokens = model.tokenizer.encode(needle_text, add_special_tokens=False)
            question_tokens = model.tokenizer.encode(
                f"\n\nQuestion: {question}\nAnswer:", add_special_tokens=False,
            )

            target_filler = ctx_len - len(needle_tokens) - len(question_tokens)
            half_filler = target_filler // 2

            # Repeat/trim filler to target length
            before_filler = (filler_tokens * (half_filler // len(filler_tokens) + 1))[:half_filler]
            after_filler = (filler_tokens * (half_filler // len(filler_tokens) + 1))[:half_filler]

            full_tokens = before_filler + needle_tokens + after_filler + question_tokens

            input_ids = torch.tensor([full_tokens], dtype=torch.long, device=args.device)

            # Split: prefix is everything up to the question
            prefix_len = len(before_filler) + len(needle_tokens) + len(after_filler)
            prefix_ids = input_ids[:, :prefix_len]
            prompt_ids = input_ids[:, prefix_len:]

            model.reset_state()
            model.accumulate_prefix(prefix_ids, chunk_size=512)

            generated = model.generate(
                prompt_ids, max_new_tokens=30, temperature=0.1, top_k=5,
            )

            generated_text = model.tokenizer.decode(
                generated[0, prompt_ids.shape[1]:], skip_special_tokens=True,
            )

            found = expected.lower() in generated_text.lower()
            if found:
                correct += 1
            total += 1

            logger.debug(
                f"  NIAH ctx={ctx_len}: needle='{expected}', "
                f"generated='{generated_text[:100].strip()}', "
                f"{'PASS' if found else 'FAIL'}"
            )

        accuracy = correct / max(total, 1)
        results[f"ctx{ctx_len}"] = {
            "context_length": ctx_len,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }
        logger.info(f"NIAH ctx={ctx_len}: {correct}/{total} = {accuracy:.1%}")

    return results


def main():
    import math

    parser = argparse.ArgumentParser(description="Evaluate waveContext")
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to adapter checkpoint dir")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--state-size", type=int, default=128)
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument("--n-trials", type=int, default=5, help="Trials per passkey test")
    parser.add_argument("--n-perplexity-seqs", type=int, default=50)
    parser.add_argument("--output", type=str, default="eval_results.json")
    parser.add_argument("--hf-token", type=str, default=None)
    parser.add_argument("--tests", type=str, nargs="+",
                        default=["passkey", "perplexity", "niah"],
                        choices=["passkey", "perplexity", "niah"])
    args = parser.parse_args()

    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Load model + adapter
    from wavecontext.model import WaveContextLLaMA

    logger.info("Loading model...")
    model = WaveContextLLaMA(
        model_name=args.model,
        state_size=args.state_size,
        device=args.device,
        dtype=torch.bfloat16,
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
    )

    logger.info(f"Loading adapter from {args.checkpoint}...")
    model.load_adapter(args.checkpoint)
    model.eval()

    # Report gate values
    gate_values = [torch.tanh(a.gate).item() for a in model.adapters]
    logger.info(
        f"Gate values: mean={sum(gate_values)/len(gate_values):.4f}, "
        f"max={max(gate_values):.4f}, min={min(gate_values):.4f}"
    )

    results = {"model": args.model, "checkpoint": args.checkpoint}

    if "passkey" in args.tests:
        logger.info("\n=== PASSKEY RETRIEVAL TEST ===")
        results["passkey"] = test_passkey_retrieval(model, args)

    if "perplexity" in args.tests:
        logger.info("\n=== PERPLEXITY TEST ===")
        results["perplexity"] = test_perplexity(model, args)

    if "niah" in args.tests:
        logger.info("\n=== NIAH GENERATION RECALL TEST ===")
        results["niah"] = test_niah_recall(model, args)

    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
