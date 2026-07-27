"""Build the training corpus.

THREE THINGS THIS DOES THAT MATTER:

1. STREAMS. You never download 27 GB. Sources are pulled lazily and stopped the
   moment the token target is hit. A 30M-param model needs ~600M tokens (~2.5 GB).
   Downloading more than you can absorb is pure waste.

2. MIXES BY WEIGHT. General English teaches the model to speak; domain text teaches
   it your register. Domain text is scarce, so it gets repeated (upweighted).

3. RECORDS PROVENANCE. Emits corpus_stats.json with per-source token counts and
   licences - which becomes the data table in your model card. If you cannot say
   where every token came from, you cannot publish responsibly.

Usage:
    python -m taxslm.data.build_corpus configs/base.yaml
    python -m taxslm.data.build_corpus configs/base.yaml --target-tokens 50_000_000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

CHARS_PER_TOKEN = 4.0          # rough English estimate, refined once the tokenizer exists
SHARD_TOKENS = 20_000_000      # ~80 MB of text per shard


@dataclass
class Source:
    name: str
    kind: str                  # "hf" | "local"
    licence: str
    weight: float = 1.0        # >1 repeats the source (for scarce domain text)
    hf_id: str | None = None
    hf_config: str | None = None
    split: str = "train"
    text_key: str = "text"
    path: str | None = None    # for kind="local": a .jsonl or .txt file
    min_chars: int = 200

    def stream(self):
        """Yield raw document strings, lazily."""
        if self.kind == "local":
            yield from self._stream_local()
        elif self.kind == "hf":
            yield from self._stream_hf()
        else:
            raise ValueError(f"unknown source kind: {self.kind}")

    def _stream_local(self):
        p = Path(self.path)
        if not p.exists():
            print(f"  ! {self.name}: {p} not found, skipping")
            return
        if p.suffix == ".jsonl":
            with p.open() as f:
                for line in f:
                    rec = json.loads(line)
                    if txt := rec.get(self.text_key):
                        yield txt
        else:
            yield from p.read_text().split("\n\n<|endofdoc|>\n\n")

    def _stream_hf(self):
        try:
            from datasets import load_dataset
        except ImportError:
            sys.exit("pip install datasets")
        ds = load_dataset(self.hf_id, self.hf_config, split=self.split, streaming=True)
        for rec in ds:
            if txt := rec.get(self.text_key):
                yield txt


def clean(text: str) -> str:
    lines = [ln.rstrip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def build(sources: list[Source], out_dir: Path, target_tokens: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_weight = sum(s.weight for s in sources)

    seen: set[str] = set()
    stats: dict[str, dict] = {}
    shard_idx, shard_tokens, shard = 0, 0, []
    grand_total = 0

    def flush() -> None:
        nonlocal shard_idx, shard_tokens, shard
        if not shard:
            return
        p = out_dir / f"shard_{shard_idx:04d}.txt.gz"
        with gzip.open(p, "wt") as f:
            f.write("\n\n<|endoftext|>\n\n".join(shard))
        print(f"  wrote {p.name}  ({shard_tokens/1e6:.1f}M tokens)")
        shard_idx += 1
        shard_tokens = 0
        shard = []

    for src in sources:
        budget = int(target_tokens * src.weight / total_weight)
        print(f"\n[{src.name}]  licence={src.licence}  budget={budget/1e6:.0f}M tokens")

        got, docs, dupes, shorts = 0, 0, 0, 0
        for text in src.stream():
            if got >= budget:
                break
            text = clean(text)
            if len(text) < src.min_chars:
                shorts += 1
                continue
            h = hashlib.md5(text[:500].encode()).hexdigest()
            if h in seen:
                dupes += 1
                continue
            seen.add(h)

            n = int(len(text) / CHARS_PER_TOKEN)
            shard.append(text)
            got += n
            shard_tokens += n
            grand_total += n
            docs += 1

            if shard_tokens >= SHARD_TOKENS:
                flush()

        stats[src.name] = {
            "licence": src.licence,
            "weight": src.weight,
            "documents": docs,
            "tokens": got,
            "skipped_duplicates": dupes,
            "skipped_too_short": shorts,
        }
        print(f"  -> {docs:,} docs, {got/1e6:.1f}M tokens "
              f"({dupes:,} dupes, {shorts:,} too short)")

    flush()

    report = {
        "total_tokens": grand_total,
        "target_tokens": target_tokens,
        "shards": shard_idx,
        "sources": stats,
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(report, indent=2))
    return report


def sources_from_config(cfg) -> list[Source]:
    raw = getattr(cfg.data, "sources", None) or []
    if not raw:
        sys.exit(
            "No sources in your config.\n"
            "Run:  python scripts/find_sources.py\n"
            "then add a data.sources list to your YAML."
        )
    return [Source(**s) for s in raw]


def main() -> None:
    from taxslm.config import Config

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--target-tokens", type=int, default=None)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    srcs = sources_from_config(cfg)

    # default target: Chinchilla, 20 tokens per parameter
    from taxslm.model.build import count_params
    params = count_params(cfg, cfg.tokenizer.vocab_size)["total"]
    target = args.target_tokens or 20 * params

    print(f"model      : {params/1e6:.1f}M params")
    print(f"token goal : {target/1e6:.0f}M  (Chinchilla ~20 tokens/param)")
    print(f"disk needed: ~{target * CHARS_PER_TOKEN / 1e9:.1f} GB of raw text")

    out = Path(cfg.data.processed_dir)
    report = build(srcs, out, target)

    print("\n" + "=" * 70)
    print(f"TOTAL: {report['total_tokens']/1e6:.1f}M tokens "
          f"across {report['shards']} shards -> {out}/")
    got = report["total_tokens"] / max(target, 1)
    if got < 0.9:
        print(f"WARNING: only reached {got:.0%} of target. A source ran dry.")
        print("         Either add sources, or shrink the model in your config.")
    print("\nprovenance (paste this into MODEL_CARD.md):")
    print("\n| Source | Licence | Tokens |")
    print("|---|---|---|")
    for name, s in report["sources"].items():
        print(f"| {name} | {s['licence']} | {s['tokens']/1e6:.1f}M |")


if __name__ == "__main__":
    main()
