"""Turn text shards into one flat array of token ids on disk.

WHY A MEMMAP AND NOT A DATASET OBJECT:
  Training reads random 512-token windows, millions of times. If that touches
  Python objects, tokenizers, or disk seeks, the GPU sits idle waiting for data.

  So we do it ONCE: tokenize everything, concatenate into a single flat uint16
  array, and memory-map it. A batch is then just numpy slicing -- microseconds,
  no Python overhead, no GPU starvation.

  uint16 holds 0..65535, so any vocab up to 65k fits. Ours is 16k.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from taxslm.config import Config


def build_bins(cfg: Config) -> None:
    tok_dir = Path(cfg.tokenizer.dir)
    if not tok_dir.exists():
        raise SystemExit(f"No tokenizer at {tok_dir}. Run scripts/train_tokenizer.py first.")
    tok = AutoTokenizer.from_pretrained(tok_dir)
    eos_id = tok.eos_token_id
    assert len(tok) < 65536, "vocab too big for uint16 - switch to uint32"

    processed = Path(cfg.data.processed_dir)
    shards = sorted(processed.glob("shard_*.txt.gz"))
    if not shards:
        raise SystemExit(f"No shards in {processed}. Run taxslm.data.build_corpus first.")

    chunks: list[np.ndarray] = []
    total = 0
    for s in shards:
        with gzip.open(s, "rt") as f:
            docs = [d for d in f.read().split("\n\n<|endoftext|>\n\n") if d.strip()]
        for doc in docs:
            # EOS between documents teaches the model where a document ENDS.
            # Without it, it learns that law flows seamlessly into a cooking blog,
            # and never learns to stop.
            enc = tok.encode(doc) + [eos_id]
            chunks.append(np.array(enc, dtype=np.uint16))
            total += len(enc)
        print(f"  {s.name}: {len(docs):,} docs, running total {total/1e6:.2f}M tokens")

    flat = np.concatenate(chunks)
    n_val = max(int(len(flat) * cfg.data.val_fraction), cfg.model.context * 8)
    train, val = flat[:-n_val], flat[-n_val:]

    train.tofile(processed / "train.bin")
    val.tofile(processed / "val.bin")

    print(f"\ntrain: {len(train):,} tokens -> train.bin ({train.nbytes/1e6:.1f} MB)")
    print(f"val  : {len(val):,} tokens -> val.bin")

    per_step = cfg.train.batch_size * cfg.model.context * cfg.train.grad_accum
    seen = per_step * cfg.train.steps
    epochs = seen / max(len(train), 1)
    print("\nhow many times will it see the corpus?")
    print(f"  tokens seen : {seen/1e6:.0f}M")
    print(f"  corpus size : {len(train)/1e6:.0f}M")
    print(f"  epochs      : {epochs:.1f}")
    if epochs > 4:
        print("  WARNING: >4 epochs. It will start memorising rather than learning.")
        print("           Get more data, or cut train.steps.")


def load_split(cfg: Config, split: str) -> np.ndarray:
    p = Path(cfg.data.processed_dir) / f"{split}.bin"
    if not p.exists():
        raise SystemExit(f"{p} missing. Run: python -m taxslm.data.tokenize_corpus <config>")
    return np.memmap(p, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, batch_size: int, context: int, device: str):
    """A batch is numpy slicing at random offsets. That is the entire dataloader."""
    ix = np.random.randint(0, len(data) - context - 1, size=batch_size)
    x = torch.from_numpy(np.stack([data[i:i + context].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + context].astype(np.int64) for i in ix]))
    if device == "cuda":
        return (x.pin_memory().to(device, non_blocking=True),
                y.pin_memory().to(device, non_blocking=True))
    return x.to(device), y.to(device)


if __name__ == "__main__":
    build_bins(Config.load(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml"))
