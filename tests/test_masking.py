"""The bug that has no error message."""
from taxslm.data.masking import (
    IGNORE_INDEX,
    build_sft_example,
    render_mask,
    supervised_token_count,
)


def test_prompt_is_masked_answer_is_not():
    ex = build_sft_example(prompt_ids=[1, 2, 3], answer_ids=[7, 8], eos_id=9, max_len=100)
    assert ex["input_ids"] == [1, 2, 3, 7, 8, 9]
    assert ex["labels"] == [IGNORE_INDEX] * 3 + [7, 8, 9]


def test_model_never_learns_to_write_the_prompt():
    ex = build_sft_example([1, 2, 3, 4, 5], [7], eos_id=9, max_len=100)
    for i in range(5):
        assert ex["labels"][i] == IGNORE_INDEX, "prompt token leaked into the loss!"


def test_eos_is_supervised():
    """If EOS is masked, the model never learns to STOP. It will ramble forever."""
    ex = build_sft_example([1], [7], eos_id=9, max_len=100)
    assert ex["labels"][-1] == 9


def test_lengths_always_match():
    ex = build_sft_example([1] * 50, [2] * 50, eos_id=9, max_len=64)
    assert len(ex["input_ids"]) == len(ex["labels"]) == 64


def test_something_is_actually_being_learned():
    ex = build_sft_example([1, 2], [3, 4, 5], eos_id=9, max_len=100)
    assert supervised_token_count(ex["labels"]) > 0


def test_render():
    ex = build_sft_example([1, 2], [3], eos_id=9, max_len=100)
    assert render_mask(ex["labels"]) == "..##"
