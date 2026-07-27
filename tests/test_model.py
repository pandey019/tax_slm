import torch

from taxslm.config import Config
from taxslm.data.masking import IGNORE_INDEX
from taxslm.model.build import build_model, count_params


def test_param_math_matches_reality():
    """Our calculator must agree with the real model, or size planning is a lie."""
    cfg = Config.load("configs/smoke.yaml")
    vocab = 1000
    predicted = count_params(cfg, vocab)["total"]
    actual = sum(p.numel() for p in build_model(cfg, vocab).parameters())
    assert abs(predicted - actual) / actual < 0.02, (predicted, actual)


def test_forward_and_loss():
    cfg = Config.load("configs/smoke.yaml")
    model = build_model(cfg, 1000)
    ids = torch.randint(0, 1000, (2, 16))
    labels = ids.clone()
    labels[:, :8] = IGNORE_INDEX
    out = model(input_ids=ids, labels=labels)
    assert out.logits.shape == (2, 16, 1000)
    assert torch.isfinite(out.loss)


def test_model_cannot_see_the_future():
    """The causal mask. If this fails, your loss will look amazing and mean nothing."""
    cfg = Config.load("configs/smoke.yaml")
    model = build_model(cfg, 1000).eval()
    a = torch.randint(0, 1000, (1, 10))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % 1000        # change ONLY the last token

    with torch.no_grad():
        la = model(input_ids=a).logits
        lb = model(input_ids=b).logits

    # earlier positions must be completely unaffected by a later token
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-5), "information leaked backwards!"
