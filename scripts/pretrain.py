"""THE TRAINING LOOP. Every rung of the ladder, in one place.

  tokens -> embeddings -> attention -> ffn -> logits -> loss -> gradients -> repeat

THE T4-SPECIFIC PART (read this):
  T4 is Turing (sm_75). It has NO bfloat16. You must use float16.
  fp16 has a tiny exponent range, so small gradients UNDERFLOW TO ZERO and the
  model quietly stops learning. There is no error. The loss just plateaus.

  The fix is GradScaler: multiply the loss by a large factor before backward(),
  then divide the gradients back down before the optimizer step. It also
  auto-adjusts that factor when it detects inf/nan.

  bf16 (Ampere+) needs none of this. fp16 (T4) absolutely does.

RESUMABLE: Kaggle sessions die at 9-12h. Checkpoints save the model, the
optimizer state, the scaler state and the step. Rerun with --resume and it
continues exactly where it stopped. An optimizer without its momentum buffers
is not a resumed run, it is a new one.

Usage:
    python scripts/pretrain.py configs/base.yaml
    python scripts/pretrain.py configs/base.yaml --resume
    python scripts/pretrain.py configs/base.yaml --set train.steps=100
"""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from pathlib import Path

import torch

from taxslm.config import Config
from taxslm.data.tokenize_corpus import get_batch, load_split
from taxslm.model.build import build_model, count_params
from taxslm.utils import MetricWriter, get_logger, set_seed


def lr_at(step: int, cfg: Config) -> float:
    """Linear warmup, then cosine decay. Warmup stops the model from blowing up
    in the first few hundred steps, when the gradients are enormous."""
    t = cfg.train
    if step < t.warmup:
        return t.lr * (step + 1) / t.warmup
    if step >= t.steps:
        return t.min_lr
    progress = (step - t.warmup) / max(t.steps - t.warmup, 1)
    return t.min_lr + 0.5 * (t.lr - t.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, cfg: Config):
    """Weight decay on matrices, NOT on biases or norms. Decaying a LayerNorm gain
    toward zero is actively harmful - it is a scale, not a weight."""
    decay, no_decay = [], []
    for _n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.train.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.train.lr, betas=(0.9, 0.95), eps=1e-8,
    )


@torch.no_grad()
def evaluate(model, data, cfg: Config, device: str, autocast) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.train.eval_batches):
        x, y = get_batch(data, cfg.train.batch_size, cfg.model.context, device)
        with autocast:
            losses.append(model(input_ids=x, labels=y).loss.item())
    model.train()
    return sum(losses) / len(losses)


def human(s: float) -> str:
    h, r = divmod(int(s), 3600)
    m, sec = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    args = ap.parse_args()

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        with contextlib.suppress(ValueError):
            v = float(v) if "." in v or "e" in v.lower() else int(v)
        overrides[k] = v

    cfg = Config.load(args.config, **overrides)
    set_seed(cfg.seed)

    run = cfg.run_dir()
    run.mkdir(parents=True, exist_ok=True)
    cfg.save(run / "config.yaml")          # the config that made this model lives WITH it
    log = get_logger(run)
    metrics = MetricWriter(run)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = cfg.train.dtype == "float16" and device == "cuda"
    dtype = {"float32": torch.float32,
             "float16": torch.float16,
             "bfloat16": torch.bfloat16}[cfg.train.dtype]

    train_data = load_split(cfg, "train")
    val_data = load_split(cfg, "val")

    model = build_model(cfg, cfg.tokenizer.vocab_size).to(device)
    params = count_params(cfg, cfg.tokenizer.vocab_size)["total"]
    opt = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    autocast = (torch.autocast(device_type="cuda", dtype=dtype)
                if device == "cuda" and dtype != torch.float32
                else torch.autocast(device_type="cpu", enabled=False))

    start = 0
    ckpt_path = run / "ckpt.pt"
    if args.resume:
        if not ckpt_path.exists():
            # A resume that silently starts from scratch is worse than a crash:
            # on a metered GPU you lose hours and never notice. Fail loudly.
            existing = sorted(p.parent.name for p in Path(cfg.out_dir).glob("*/ckpt.pt"))
            raise SystemExit(
                f"\n--resume was passed, but there is NO checkpoint at:\n  {ckpt_path}\n\n"
                f"The run directory is keyed on the config hash, so ANY changed\n"
                f"hyperparameter points at a different directory.\n\n"
                f"Checkpoints that do exist:\n" +
                ("".join(f"  {e}\n" for e in existing) or "  (none)\n") +
                "\nResume with the SAME config that created the checkpoint.\n"
            )
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])       # momentum buffers! not optional
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"] + 1
        log.info(f"RESUMED from step {start} ({ckpt_path})")

    log.info(f"run     : {run}")
    log.info(f"device  : {device} | dtype {cfg.train.dtype} | GradScaler {use_fp16}")
    log.info(f"params  : {params/1e6:.1f}M")
    log.info(f"corpus  : {len(train_data)/1e6:.0f}M train / {len(val_data)/1e6:.2f}M val")
    tok_per_step = cfg.train.batch_size * cfg.model.context * cfg.train.grad_accum
    log.info(f"tokens/step: {tok_per_step:,}")
    log.info(f"random-guess loss = ln({cfg.tokenizer.vocab_size}) = "
             f"{math.log(cfg.tokenizer.vocab_size):.3f}\n")

    t0 = time.time()
    best = float("inf")
    for step in range(start, cfg.train.steps + 1):
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg.train.grad_accum):
            x, y = get_batch(train_data, cfg.train.batch_size, cfg.model.context, device)
            with autocast:
                loss = model(input_ids=x, labels=y).loss / cfg.train.grad_accum
            scaler.scale(loss).backward()
            total += loss.item()

        scaler.unscale_(opt)                       # undo scaling BEFORE clipping,
        torch.nn.utils.clip_grad_norm_(            # or you clip the wrong magnitude
            model.parameters(), cfg.train.grad_clip)
        scaler.step(opt)
        scaler.update()

        if step % cfg.train.log_every == 0:
            el = time.time() - t0
            done = step - start + 1
            eta = (el / done) * (cfg.train.steps - step)
            tps = tok_per_step * done / el
            log.info(f"step {step:6d}/{cfg.train.steps} | loss {total:.4f} | "
                     f"lr {lr:.2e} | {tps:,.0f} tok/s | eta {human(eta)}")
            metrics.log(step, loss=total, lr=lr, tokens_per_sec=tps)

        if step % cfg.train.eval_every == 0 and step > start:
            vl = evaluate(model, val_data, cfg, device, autocast)
            log.info(f"  >> val loss {vl:.4f} | perplexity {math.exp(min(vl, 20)):.1f}")
            metrics.log(step, val_loss=vl, perplexity=math.exp(min(vl, 20)))
            if vl < best:
                best = vl
                model.save_pretrained(run / "best")
                log.info(f"  >> new best, saved to {run/'best'}")

        if step % cfg.train.save_every == 0 and step > start:
            torch.save({"model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "step": step,
                        "config": cfg.to_dict()}, ckpt_path)

    model.save_pretrained(run / "final")
    log.info(f"\ndone in {human(time.time()-t0)}. best val loss {best:.4f}")
    log.info(f"weights: {run/'final'}  (and {run/'best'})")


if __name__ == "__main__":
    main()
