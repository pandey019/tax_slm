"""Evaluate a trained model: legal vs general perplexity + sample generations.

Usage: python scripts/evaluate.py <model_dir> [config]
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from taxslm.config import Config
from taxslm.evaluation.perplexity import evaluate_model, report

LEGAL = [
    "The assessee shall be entitled to a deduction under the provisions of this Act "
    "in respect of any sum paid or deposited during the previous year.",
    "In the Supreme Court of India, the appellant challenged the order passed by the "
    "High Court under Article 226 of the Constitution.",
    "Provided further that no such exemption shall be allowed unless the return of "
    "income is furnished within the time prescribed under section 139.",
    "The learned counsel for the respondent submitted that the impugned judgment "
    "suffers from no infirmity and is liable to be upheld.",
]
GENERAL = [
    "The weather today is pleasant and many families spent the afternoon at the park "
    "playing games and enjoying picnics together.",
    "She opened the recipe book and gathered the ingredients to bake a chocolate cake "
    "for her friend's birthday party.",
    "The football match ended in a dramatic draw after both teams scored late goals "
    "in front of a roaring crowd.",
    "Scientists have found that regular exercise and a balanced diet can improve "
    "overall health and mood over time.",
]


def main():
    model_dir = sys.argv[1]
    cfg = Config.load(sys.argv[2]) if len(sys.argv) > 2 else Config.load("configs/base.yaml")
    print("evaluating:", model_dir)
    results = evaluate_model(model_dir, cfg.tokenizer.dir,
                             {"legal": LEGAL, "general": GENERAL}, context=cfg.model.context)
    print(report(results))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device).eval()
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer.dir)
    print("\nSAMPLE GENERATIONS:")
    for prompt in ["The assessee", "In the Supreme Court", "The petitioner"]:
        ids = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=40, do_sample=False,
                                 pad_token_id=tok.eos_token_id, repetition_penalty=1.3)
        print(f"\n  {prompt!r} ->")
        print("   ", tok.decode(out[0], skip_special_tokens=True).replace("\n", " "))


if __name__ == "__main__":
    main()
