"""Train YOUR OWN BPE tokenizer on YOUR OWN corpus.

This is Step 1 of the ladder, done for real. Same algorithm as the toy demo:
start from bytes, repeatedly glue the most frequent adjacent pair, 16,000 times.

WHY TRAIN YOUR OWN INSTEAD OF REUSING QWEN'S?
Compression. A general tokenizer spends many tokens on "assessee", "sub-section",
"notwithstanding". A tokenizer trained on legal text learns those as single pieces.
Better compression = more law per context window = cheaper training and inference.

The script reports chars-per-token on domain vs general text. That number is the
whole justification for this stage. If domain compression is not clearly better,
you have gained nothing and should just reuse an existing tokenizer.

Usage:
    python -m taxslm.tokenizer.train_bpe configs/base.yaml
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from tokenizers import Tokenizer, decoders, pre_tokenizers, processors, trainers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

EOS = "<|endoftext|>"
PAD = "<|pad|>"
SPECIALS = [EOS, PAD]


def iter_docs(shard_dir: Path):
    shards = sorted(shard_dir.glob("shard_*.txt.gz"))
    if not shards:
        raise SystemExit(
            f"No shards in {shard_dir}. Run:\n"
            f"  python -m taxslm.data.build_corpus <config>"
        )
    for s in shards:
        with gzip.open(s, "rt") as f:
            for doc in f.read().split("\n\n<|endoftext|>\n\n"):
                if doc.strip():
                    yield doc


def train(shard_dir: Path, out_dir: Path, vocab_size: int, min_frequency: int):
    tok = Tokenizer(BPE(unk_token=None))
    # ByteLevel: every byte is a valid starting token, so NOTHING is ever unreadable.
    # This is why the model can handle Hindi, emoji, or a corrupted PDF without crashing.
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_docs(shard_dir), trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=EOS,
        bos_token=EOS,
        unk_token=EOS,
        pad_token=PAD,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(out_dir)
    return fast


LEGAL = ("Notwithstanding anything contained in sub-section (2) of section 80C, "
         "the assessee shall be deemed to have furnished the return of income.")
GENERAL = ("The weather was pleasant yesterday, so we walked to the park and "
           "sat under a tree for an hour.")


def report(fast, out_dir: Path) -> None:
    print("\n" + "=" * 68)
    print(f"vocabulary : {len(fast):,} tokens")
    print(f"saved to   : {out_dir}/")
    print("=" * 68)

    print("\ncompression (higher chars/token = fewer tokens = cheaper):\n")
    for label, text in (("legal  ", LEGAL), ("general", GENERAL)):
        ids = fast(text)["input_ids"]
        cpt = len(text) / len(ids)
        print(f"  {label} : {len(ids):3d} tokens for {len(text):3d} chars "
              f"-> {cpt:.2f} chars/token")

    ids = fast(LEGAL)["input_ids"]
    pieces = [fast.decode([i]) for i in ids]
    print(f"\nhow it splits legal text:\n  {' | '.join(pieces[:24])}")

    assert fast.decode(fast(LEGAL)["input_ids"]) == LEGAL, "round-trip FAILED"
    print("\nround-trip: OK (encode -> decode returns the original exactly)")
    print("\nREAD THE COMPRESSION NUMBERS. If legal is not clearly better than")
    print("general, your corpus is not domain-heavy enough - or you should just")
    print("reuse an off-the-shelf tokenizer and skip this stage entirely.")


def main() -> None:
    from taxslm.config import Config

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = Config.load(args.config)

    if cfg.tokenizer.vocab_size > 65535:
        raise SystemExit("vocab_size must be < 65536 so token ids fit in uint16.")

    shard_dir = Path(cfg.data.processed_dir)
    out_dir = Path(cfg.tokenizer.dir)

    print(f"training BPE: vocab={cfg.tokenizer.vocab_size:,} "
          f"min_freq={cfg.tokenizer.min_frequency}")
    print(f"corpus: {shard_dir}/\n")

    fast = train(shard_dir, out_dir, cfg.tokenizer.vocab_size, cfg.tokenizer.min_frequency)
    report(fast, out_dir)


if __name__ == "__main__":
    main()
