"""Determinism. Without this, you cannot reproduce your own results."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # slower, but bit-for-bit reproducible. Use when chasing a bug.
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
