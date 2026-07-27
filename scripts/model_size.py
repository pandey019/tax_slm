"""How big is the model, and how many tokens does it need? Allocates nothing."""
import sys

from taxslm.config import Config
from taxslm.model.build import describe

cfg = Config.load(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
print(f"\n=== {cfg.name}  (config hash {cfg.hash()}) ===\n")
print(describe(cfg, cfg.tokenizer.vocab_size))
print(f"\nrun dir would be: {cfg.run_dir()}\n")
