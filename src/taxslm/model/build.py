"""Build the model.

THE MOST IMPORTANT DECISION IN THIS REPO:
we do NOT write a custom `class MyGPT(nn.Module)`.

We build a standard `LlamaForCausalLM` with small numbers. Why:
  - `AutoModelForCausalLM.from_pretrained("you/model")` just works for strangers
  - peft / LoRA just works
  - TRL, vLLM, llama.cpp, GGUF export just work
  - no `trust_remote_code=True` (which many orgs simply ban)

A custom architecture means almost nobody will ever fine-tune your model.
You still understand every line: Llama == the tinygpt you built, plus
RoPE, RMSNorm, SwiGLU and grouped-query attention.
"""

from __future__ import annotations

from transformers import LlamaConfig, LlamaForCausalLM

from taxslm.config import Config


def build_hf_config(cfg: Config, vocab_size: int) -> LlamaConfig:
    m = cfg.model
    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=m.n_embd,
        intermediate_size=m.intermediate_size,
        num_hidden_layers=m.n_layer,
        num_attention_heads=m.n_head,
        num_key_value_heads=m.n_kv_head,
        max_position_embeddings=m.context,
        rope_theta=m.rope_theta,
        tie_word_embeddings=m.tie_embeddings,
        attention_bias=False,
        hidden_act="silu",
    )


def build_model(cfg: Config, vocab_size: int) -> LlamaForCausalLM:
    return LlamaForCausalLM(build_hf_config(cfg, vocab_size))


def count_params(cfg: Config, vocab_size: int) -> dict[str, int]:
    """Work out the parameter count WITHOUT allocating the model.

    Use this to hit a size target before you waste a single second of compute.
    """
    m = cfg.model
    d, L = m.n_embd, m.n_layer
    head_dim = d // m.n_head

    embed = vocab_size * d
    q = d * d
    k = d * (m.n_kv_head * head_dim)
    v = k
    o = d * d
    attn = q + k + v + o
    ffn = 3 * d * m.intermediate_size          # gate, up, down (SwiGLU)
    norms = 2 * d                              # two RMSNorms per block
    per_layer = attn + ffn + norms

    total = embed + L * per_layer + d          # + final norm
    if not m.tie_embeddings:
        total += vocab_size * d                # separate output head

    return {
        "embedding": embed,
        "per_layer": per_layer,
        "all_layers": L * per_layer,
        "total": total,
        "non_embedding": total - embed,
    }


def describe(cfg: Config, vocab_size: int) -> str:
    c = count_params(cfg, vocab_size)
    pct = 100 * c["embedding"] / c["total"]
    lines = [
        f"vocab           {vocab_size:>12,}",
        f"layers          {cfg.model.n_layer:>12,}",
        f"hidden          {cfg.model.n_embd:>12,}",
        f"heads / kv      {cfg.model.n_head:>7,} / {cfg.model.n_kv_head:,}",
        f"context         {cfg.model.context:>12,}",
        "-" * 30,
        f"embedding       {c['embedding']:>12,}  ({pct:.0f}%)",
        f"transformer     {c['all_layers']:>12,}",
        f"TOTAL           {c['total']:>12,}  ({c['total']/1e6:.1f}M)",
        "-" * 30,
        f"Chinchilla-ish token budget: ~{20 * c['total'] / 1e6:.0f}M tokens",
    ]
    if pct > 40:
        lines.append("WARNING: embeddings dominate. Shrink vocab_size or widen n_embd.")
    return "\n".join(lines)
