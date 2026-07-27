---
license: apache-2.0
language: [en]
tags: [indian-law, tax, base-model, from-scratch]
---

# taxslm-base

## What this is
A ~30M parameter decoder-only LM (Llama architecture) trained from scratch on a
mix of general English and open Indian tax law (Income-tax Act, GST Acts, rules,
circulars, notifications).

Standard `LlamaForCausalLM`. Loads with `AutoModelForCausalLM.from_pretrained`.
No `trust_remote_code`. Works with peft/LoRA, TRL, vLLM out of the box.

## What this is FOR
A **base model to fine-tune.** It has learned the register, structure and phrasing
of Indian statutory text.

## What this is NOT
**It is not a tax advisor and it must never be used as one.**
At this scale the model cannot reliably recall facts. It will state section numbers,
monetary limits and deadlines that are *wrong*, in fluent and authoritative prose.
That is not a bug to be fixed — it is a property of the size.

If you need correct answers, use retrieval: fetch the actual section text and
have a model read it. Do not ask the weights.

## Training data
| Source | Licence |
|---|---|
| indiacode.nic.in (Acts, rules) | Govt of India; s.52(1)(q) Copyright Act |
| incometaxindia.gov.in (circulars, notifications) | Govt of India |
| <general English corpus> | <licence> |

## Evaluation
| Metric | Value |
|---|---|
| Val perplexity (general) | TBD |
| Val perplexity (tax held-out) | TBD |
| Factual accuracy | **not evaluated — do not rely on it** |

## Limitations & bias
Trained on statutory text only. Reflects the law as of the scrape date and will
silently go stale. Contains no case law. Not evaluated for fairness.
