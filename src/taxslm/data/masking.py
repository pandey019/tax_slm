"""Label masking for supervised fine-tuning.

This lives in its own module for one reason: IT MUST BE TESTED.

If you get this wrong, nothing crashes. The loss curve looks perfect.
You just get a model that has learned to write QUESTIONS instead of ANSWERS,
and you don't find out until you try to use it.

There is no error message for this bug. Only a test.
"""

from __future__ import annotations

IGNORE_INDEX = -100          # torch's cross_entropy skips these positions


def build_sft_example(
    prompt_ids: list[int],
    answer_ids: list[int],
    eos_id: int,
    max_len: int,
) -> dict[str, list[int]]:
    """Return input_ids and labels, with the prompt masked out of the loss.

    labels[i] == IGNORE_INDEX  ->  position i contributes nothing to the loss.
    """
    input_ids = prompt_ids + answer_ids + [eos_id]
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids + [eos_id]

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]

    assert len(input_ids) == len(labels)
    return {"input_ids": input_ids, "labels": labels}


def supervised_token_count(labels: list[int]) -> int:
    """How many tokens actually produce gradient. If this is 0, you are training on nothing."""
    return sum(1 for x in labels if x != IGNORE_INDEX)


def render_mask(labels: list[int]) -> str:
    """'...........####' - eyeball the mask. Dots are ignored, hashes are learned."""
    return "".join("." if x == IGNORE_INDEX else "#" for x in labels)
