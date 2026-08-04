"""Reader: YOUR from-scratch model, grounded on retrieved passages.

It is a base (continuation) model, not an instruct model, so it CONTINUES the
retrieved legal text rather than answering a question directly.
"""
from __future__ import annotations

from taxslm.rag.retriever import Passage

YOUR_MODEL = "balrampandey/indian-tax-law-slm-base"


class Reader:
    def __init__(self, model_id: str = YOUR_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float32).to(self.device).eval()

    def answer(self, question: str, passages: list[Passage], max_new_tokens: int = 60) -> str:
        if not passages:
            return "(no relevant passage found)"
        seed = passages[0].text[:300]
        ids = self.tok(seed, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.7, top_k=40, repetition_penalty=1.3,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(
            out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
