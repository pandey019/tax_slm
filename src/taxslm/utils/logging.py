"""Logging: console + a file inside the run directory.

Every run writes its own log next to its own checkpoints and its own config.
One folder = one experiment = everything you need to explain it later.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path


def get_logger(run_dir: str | Path, name: str = "taxslm") -> logging.Logger:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(run_dir / "run.log")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


class MetricWriter:
    """Append-only JSONL of metrics. Plot it with pandas later. No W&B account needed."""

    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def log(self, step: int, **kw: float) -> None:
        rec = {"step": step, "elapsed_s": round(time.time() - self.t0, 1), **kw}
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
