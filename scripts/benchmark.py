"""Measure real throughput, then predict the full run BEFORE you spend the quota.

The rule: never launch a long run without a number.
This tells you 'your 60,000-step run will take 4.2 hours' in about 60 seconds.

Usage:
    python scripts/benchmark.py configs/base.yaml
    python scripts/benchmark.py configs/base.yaml --steps 30
"""

from __future__ import annotations

import argparse
import time

import torch

from taxslm.config import Config
from taxslm.model.build import build_model, count_params


def human(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--steps", type=int, default=20, help="timed steps (after warmup)")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print(f"config      : {cfg.name}  (hash {cfg.hash()})")
    print(f"device      : {device}")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"gpu         : {p.name}  ({p.total_memory/1e9:.0f} GB)")
    print("=" * 60)

    vocab = cfg.tokenizer.vocab_size
    params = count_params(cfg, vocab)["total"]
    print(f"parameters  : {params/1e6:.1f}M")

    dtype = {"float32": torch.float32,
             "bfloat16": torch.bfloat16,
             "float16": torch.float16}[cfg.train.dtype]

    model = build_model(cfg, vocab).to(device)
    model.gradient_checkpointing_disable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)

    B, T = cfg.train.batch_size, cfg.model.context
    tokens_per_step = B * T * cfg.train.grad_accum
    print(f"batch x ctx : {B} x {T}  (x{cfg.train.grad_accum} accum) "
          f"= {tokens_per_step:,} tokens/step")
    print(f"dtype       : {cfg.train.dtype}\n")

    autocast = (torch.autocast(device_type=device, dtype=dtype)
                if device == "cuda" and dtype != torch.float32
                else torch.autocast(device_type="cpu", enabled=False))

    def one_step() -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.train.grad_accum):
            ids = torch.randint(0, vocab, (B, T), device=device)
            with autocast:
                loss = model(input_ids=ids, labels=ids).loss / cfg.train.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()

    print("warming up (3 steps)...")
    for _ in range(3):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()

    print(f"timing {args.steps} steps...\n")
    t0 = time.time()
    for _ in range(args.steps):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    per_step = elapsed / args.steps
    tok_per_sec = tokens_per_step / per_step
    total = per_step * cfg.train.steps
    total_tokens = tokens_per_step * cfg.train.steps

    print("=" * 60)
    print(f"per step         : {per_step*1000:8.0f} ms")
    print(f"throughput       : {tok_per_sec:8,.0f} tokens/sec")
    if device == "cuda":
        print(f"peak GPU memory  : {torch.cuda.max_memory_allocated()/1e9:8.1f} GB")
    print("-" * 60)
    print(f"configured steps : {cfg.train.steps:,}")
    print(f"tokens seen      : {total_tokens/1e6:8.0f}M")
    print(f"ESTIMATED RUN    : {human(total)}")
    print("=" * 60)

    chinchilla = 20 * params
    ratio = total_tokens / chinchilla
    print(f"\nChinchilla optimum for {params/1e6:.0f}M params: ~{chinchilla/1e6:.0f}M tokens")
    if ratio < 0.7:
        print(f"  -> you are UNDERTRAINING ({ratio:.1f}x). raise train.steps.")
    elif ratio > 3:
        print(f"  -> {ratio:.1f}x optimum. ok for a small model; check the corpus is big enough.")
    else:
        print(f"  -> {ratio:.1f}x optimum. sensible.")

    if device == "cuda" and total > 9 * 3600:
        print("\nWARNING: longer than a 9h Kaggle session.")
        print("  Your training MUST checkpoint and resume across sessions.")
    elif device == "cpu":
        print("\nNOTE: this is CPU. On a T4 expect roughly 30-60x faster.")


if __name__ == "__main__":
    main()
