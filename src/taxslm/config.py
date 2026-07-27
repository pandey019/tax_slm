"""Config system.

RULE: hyperparameters live in YAML, never in Python.
Every run loads a config, hashes it, and stores the hash with the checkpoint.
That is how you answer 'which settings produced this model?' six months later.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    val_fraction: float = 0.005
    # each entry becomes a taxslm.data.build_corpus.Source
    sources: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TokenizerConfig:
    vocab_size: int = 16000
    min_frequency: int = 2
    dir: str = "artifacts/tokenizer"


@dataclass
class ModelConfig:
    n_layer: int = 8
    n_embd: int = 512
    n_head: int = 8
    n_kv_head: int = 4              # < n_head means grouped-query attention
    intermediate_size: int = 1408   # SwiGLU FFN width
    context: int = 512
    rope_theta: float = 10000.0
    tie_embeddings: bool = True     # share input/output embedding matrix


@dataclass
class TrainConfig:
    steps: int = 20000
    batch_size: int = 16
    grad_accum: int = 4
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500
    eval_batches: int = 20
    save_every: int = 1000
    log_every: int = 20
    dtype: str = "float32"          # bfloat16 on GPU
    compile: bool = False


@dataclass
class Config:
    name: str = "unnamed"
    seed: int = 1337
    out_dir: str = "artifacts"
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # -- loading -------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, **overrides: Any) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw = _deep_merge(raw, _unflatten(overrides))
        return cls(
            name=raw.get("name", "unnamed"),
            seed=raw.get("seed", 1337),
            out_dir=raw.get("out_dir", "artifacts"),
            data=DataConfig(**(raw.get("data") or {})),
            tokenizer=TokenizerConfig(**(raw.get("tokenizer") or {})),
            model=ModelConfig(**(raw.get("model") or {})),
            train=TrainConfig(**(raw.get("train") or {})),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        """Stable fingerprint of this exact configuration."""
        blob = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    def run_dir(self) -> Path:
        """artifacts/<name>-<confighash>/  -- unique per configuration."""
        return Path(self.out_dir) / f"{self.name}-{self.hash()}"


def _unflatten(over: dict[str, Any]) -> dict:
    """train.lr=1e-4  ->  {'train': {'lr': 1e-4}}"""
    out: dict = {}
    for k, v in over.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        nested = isinstance(v, dict) and isinstance(out.get(k), dict)
        out[k] = _deep_merge(out[k], v) if nested else v
    return out
