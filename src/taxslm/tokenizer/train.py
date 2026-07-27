"""Train your own BPE tokenizer. This is Step 1 of the ladder, for real.

Everything we traced by hand -- start from characters, glue the most frequent
pair, repeat -- happens here, `vocab_size` times, on your own corpus.

WHY YOUR OWN, AND NOT QWEN'S:
  Qwen's 151k vocabulary is built for the whole internet in 30 languages.
  Yours is built for Indian legal English. On your corpus, a domain tokenizer
  produces meaningfully fewer tokens per document -- and fewer tokens means
  more law fits in the same context, and every training step covers more text.
  A 16k vocab also keeps the embedding table small, which matters enormously
  at 30M params (see: `make size` warns if embeddings exceed 40% of the model).

Usage:
    python scripts/train_tokenizer.py configs/base.yaml
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from taxslm.config import Config

EOS = "<|endoftext|>"
PAD = "<|pad|>"
UNK = "<|unk|>"
SPECIALS = [EOS, PAD, UNK]


def iter_corpus(processed_dir: Path):
    """Stream text out of the gzipped shards. Never loads the corpus into RAM."""
    shards = sorted(processed_dir.glob("shard_*.txt.gz"))
    if not shards:
        raise SystemExit(
            f"No shards in {processed_dir}. Run:\n"
            f"  python -m taxslm.data.build_corpus <config>"
        )
    print(f"training on {len(shards)} shard(s)")
    for s in shards:
        with gzip.open(s, "rt") as f:
            for doc in f.read().split("\n\n<|endoftext|>\n\n"):
                if doc.strip():
                    yield doc


def train(cfg: Config) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token=None))
    # byte-level: every possible byte is representable, so NOTHING is ever unreadable
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=cfg.tokenizer.vocab_size,
        min_frequency=cfg.tokenizer.min_frequency,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    processed = Path(cfg.data.processed_dir)
    tok.train_from_iterator(iter_corpus(processed), trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=EOS,
        pad_token=PAD,
        unk_token=UNK,
        bos_token=EOS,
    )

    out = Path(cfg.tokenizer.dir)
    out.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(out)
    print(f"\nsaved to {out}/")
    return fast


def report(tok: PreTrainedTokenizerFast, cfg: Config) -> None:
    """Prove it works, and measure how efficient it is. Numbers, not vibes."""
    print("\n" + "=" * 68)
    print(f"vocab size : {len(tok):,}")

    samples = [
        "The assessee shall be entitled to a deduction under section 80C.",
        "Provided that no such deduction shall be allowed in the previous year.",
        "hello, how are you?",
    ]
    print("\nhow it splits your domain:")
    for s in samples:
        pieces = tok.tokenize(s)
        ratio = len(s) / len(pieces)
        print(f"\n  {s!r}")
        print(f"    {len(pieces)} tokens, {ratio:.1f} chars/token")
        print(f"    {[p.replace(chr(288), '_') for p in pieces][:14]}")

    # the check that matters: does encode->decode return the original, exactly?
    for s in samples:
        assert tok.decode(tok.encode(s)) == s, f"LOSSY ROUNDTRIP on {s!r}"
    print("\nroundtrip: lossless on all samples")

    corpus_chars = corpus_tokens = 0
    for i, doc in enumerate(iter_corpus(Path(cfg.data.processed_dir))):
        if i >= 500:
            break
        corpus_chars += len(doc)
        corpus_tokens += len(tok.encode(doc))
    eff = corpus_chars / max(corpus_tokens, 1)
    print(f"\ncorpus efficiency: {eff:.2f} chars/token over 500 docs")
    print("  (GPT-2 on general English gets ~4.0. Higher on your domain = better.)")

    stats = Path(cfg.data.processed_dir) / "corpus_stats.json"
    if stats.exists():
        s = json.loads(stats.read_text())
        est = s["total_tokens"]
        real = int(s["total_tokens"] * 4.0 / eff)
        print(f"\ncorpus token count was ESTIMATED at {est/1e6:.1f}M (chars/4)")
        print(f"with the real tokenizer it is closer to {real/1e6:.1f}M")
        print("  -> use THIS number when setting train.steps.")
    print("=" * 68)


def main() -> None:
    import sys

    cfg = Config.load(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
    report(train(cfg), cfg)


if __name__ == "__main__":
    main()
