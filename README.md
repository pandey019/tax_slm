# taxslm

A small language model for Indian tax law, **trained from scratch**.

> **This is a BASE MODEL for research and fine-tuning. It is not a source of
> tax advice.** It learns the *language* of Indian tax law, not the *facts* of it.
> It will produce fluent, confident, incorrect section numbers and rates.
> For factual answers, retrieve the actual text of the section. See MODEL_CARD.md.

## Setup

```bash
make setup
source .venv/bin/activate
make test          # 13 tests, ~80s. all must pass.
```

## The pipeline

| Stage | Command | Output |
|---|---|---|
| 1. Scrape | `python -m taxslm.data.scrape probe` then `crawl`, `build` | `data/raw/`, `corpus.jsonl` |
| 2. Mix | `python scripts/mix_corpus.py configs/tiny.yaml` | `data/processed/` |
| 3. Tokenizer | `python scripts/train_tokenizer.py configs/tiny.yaml` | `artifacts/tokenizer/` |
| 4. Pretrain | `python scripts/pretrain.py configs/tiny.yaml` | `artifacts/tiny-<hash>/` |
| 5. SFT | `python scripts/sft.py configs/tiny.yaml` | `artifacts/tiny-<hash>-sft/` |
| 6. Publish | `python scripts/to_hub.py` | HF Hub |

## The rules of this repo

1. **`make smoke` before every real run.** 60 seconds. It catches the crash that
   would otherwise find you at hour six of a GPU run.
2. **Hyperparameters live in `configs/*.yaml`, never in `.py`.** Every run is
   fingerprinted by its config hash. `artifacts/base-ce04f2ad71e3/` contains the
   checkpoint, the exact config that made it, the log, and the metrics.
3. **`data/raw/` is immutable.** Never edit it. Every transform writes a new stage.
4. **Never commit data or weights.** Git is not a data store.
5. **Log the experiment in `EXPERIMENTS.md` before you launch it**, with the
   hypothesis. "I think widening the FFN will beat adding a layer at equal params."
   A run without a hypothesis is a run you will not learn from.

## Sizing

```bash
make size CFG=tiny     # 9.6M params  -> ~191M tokens needed
make size CFG=base     # 31.8M params -> ~636M tokens needed
```

## Licence

Code: Apache-2.0. Corpus derived from Indian government sources
(Section 52(1)(q), Indian Copyright Act).
