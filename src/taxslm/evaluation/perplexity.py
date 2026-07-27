"""Measure the model properly: perplexity on held-out legal vs general text.

Perplexity = exp(average loss): how many tokens the model is effectively
choosing between per prediction. Lower is better. Measuring legal and general
SEPARATELY proves whether the model actually specialised.
"""
from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def perplexity_on_tokens(model, ids, context, device, stride=256, max_windows=200):
    model.eval()
    losses = []
    for i, s in enumerate(range(0, max(1, len(ids) - context - 1), stride)):
        if i >= max_windows:
            break
        window = ids[s:s + context + 1].astype(np.int64)
        if len(window) < 2:
            continue
        x = torch.from_numpy(window[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(window[1:]).unsqueeze(0).to(device)
        losses.append(model(input_ids=x, labels=y).loss.item())
    return math.exp(min(sum(losses) / max(len(losses), 1), 20))


def evaluate_model(model_dir, tokenizer_dir, eval_texts, context=512, device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    results = {}
    for name, docs in eval_texts.items():
        ids = np.array(tok.encode("\n\n".join(docs)), dtype=np.int64)
        results[name] = perplexity_on_tokens(model, ids, context, device)
    return results


def report(results):
    lines = ["=" * 50, "PERPLEXITY (lower = better)", "-" * 50]
    for name, ppl in sorted(results.items()):
        lines.append(f"  {name:<20} {ppl:>10.1f}")
    lines.append("-" * 50)
    if "legal" in results and "general" in results:
        if results["legal"] < results["general"]:
            lines.append(f"  legal is {results['general']/results['legal']:.2f}x lower "
                         f"-> it SPECIALISED.")
        else:
            lines.append("  legal NOT lower than general -> weak specialisation.")
    lines.append("=" * 50)
    return "\n".join(lines)
