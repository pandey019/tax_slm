"""Train your own BPE tokenizer on your own corpus. Step 1 of the ladder, for real."""
import sys

from taxslm.config import Config
from taxslm.tokenizer.train import report, train

cfg = Config.load(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
report(train(cfg), cfg)
