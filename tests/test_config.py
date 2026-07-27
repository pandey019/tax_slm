from pathlib import Path

from taxslm.config import Config


def test_smoke_config_loads():
    cfg = Config.load("configs/smoke.yaml")
    assert cfg.name == "smoke"
    assert cfg.model.n_layer == 2


def test_hash_is_stable_and_sensitive():
    a = Config.load("configs/smoke.yaml")
    b = Config.load("configs/smoke.yaml")
    c = Config.load("configs/smoke.yaml", **{"train.lr": 0.999})
    assert a.hash() == b.hash()          # same config -> same fingerprint
    assert a.hash() != c.hash()          # one changed value -> different run dir


def test_run_dir_is_unique_per_config():
    a = Config.load("configs/smoke.yaml")
    b = Config.load("configs/smoke.yaml", **{"model.n_layer": 4})
    assert a.run_dir() != b.run_dir()


def test_roundtrip(tmp_path: Path):
    cfg = Config.load("configs/tiny.yaml")
    p = tmp_path / "c.yaml"
    cfg.save(p)
    assert Config.load(p).hash() == cfg.hash()
