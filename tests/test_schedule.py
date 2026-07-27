"""A broken LR schedule does not crash. It just quietly trains a worse model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from pretrain import lr_at  # noqa: E402

from taxslm.config import Config  # noqa: E402


def _cfg():
    return Config.load("configs/base.yaml")


def test_warmup_starts_near_zero_not_at_full_lr():
    """Full LR on step 0 of a random model blows it up. Warmup exists for a reason."""
    cfg = _cfg()
    assert lr_at(0, cfg) < cfg.train.lr / 100


def test_warmup_reaches_peak():
    cfg = _cfg()
    assert abs(lr_at(cfg.train.warmup - 1, cfg) - cfg.train.lr) < 1e-9


def test_warmup_is_monotonic():
    cfg = _cfg()
    lrs = [lr_at(i, cfg) for i in range(cfg.train.warmup)]
    assert lrs == sorted(lrs)


def test_cosine_decays_after_warmup():
    cfg = _cfg()
    mid = (cfg.train.warmup + cfg.train.steps) // 2
    assert cfg.train.min_lr < lr_at(mid, cfg) < cfg.train.lr


def test_ends_at_min_lr_not_zero():
    """If LR hits exactly 0 the last steps do nothing. Decay to min_lr."""
    cfg = _cfg()
    assert abs(lr_at(cfg.train.steps, cfg) - cfg.train.min_lr) < 1e-9
    assert lr_at(cfg.train.steps + 500, cfg) == cfg.train.min_lr


def test_never_negative():
    cfg = _cfg()
    assert all(lr_at(i, cfg) >= 0 for i in range(0, cfg.train.steps + 1, 500))
