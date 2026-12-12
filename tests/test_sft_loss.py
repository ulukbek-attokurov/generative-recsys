"""The causal-LM loss vs transformers 4.57.1 ForCausalLMLoss."""

from __future__ import annotations

import pytest
import torch

from genrec.sft.loss import IGNORE_INDEX, causal_lm_loss, shift_and_flatten

B, T, V = 3, 7, 11


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, V, generator=g)
    labels = torch.randint(0, V, (B, T), generator=g)
    labels[:, :3] = IGNORE_INDEX  # prompt
    labels[1, -2:] = IGNORE_INDEX  # padding in row 1 (rows have different trained-token counts)
    return logits, labels


def test_shift_and_flatten_shapes() -> None:
    logits, labels = _batch()
    lg, lb = shift_and_flatten(logits, labels)
    assert lg.shape == (B * (T - 1), V)
    assert lb.shape == (B * (T - 1),)


def test_shift_and_flatten_alignment() -> None:
    logits = torch.arange(B * T, dtype=torch.float32).view(B, T, 1).expand(B, T, V).clone()
    labels = torch.arange(B * T).view(B, T)  # label value = flat position b*T + t
    lg, lb = shift_and_flatten(logits, labels)
    # the logits at position t (value b*T+t) must be scored against the label at position t+1
    assert torch.equal(lb.float(), lg[:, 0] + 1)


@pytest.mark.parametrize("n", [None, 10, 25])
def test_matches_hf(n: int | None) -> None:
    loss_utils = pytest.importorskip("transformers.loss.loss_utils")
    logits, labels = _batch()
    ref = loss_utils.ForCausalLMLoss(logits, labels, vocab_size=V, num_items_in_batch=n)
    ours = causal_lm_loss(logits, labels, num_items_in_batch=n)
    assert torch.allclose(ours, ref, atol=1e-6), (ours.item(), ref.item())


def test_accumulation_equals_full_batch() -> None:
    """Two micro-batches with loss = sum/N_global each: their sum = the loss of the full batch."""
    logits, labels = _batch()
    n_global = int((labels[:, 1:] != IGNORE_INDEX).sum())
    full = causal_lm_loss(logits, labels)  # mean over all trained tokens
    parts = causal_lm_loss(logits[:1], labels[:1], n_global) + causal_lm_loss(
        logits[1:], labels[1:], n_global
    )
    assert torch.allclose(parts, full, atol=1e-6)
