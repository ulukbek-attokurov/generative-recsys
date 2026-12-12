"""Causal-LM loss as transformers 4.57.1 computes it (loss_utils.py:28-67)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def shift_and_flatten(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """logits (B, T, V), labels (B, T) -> logits (B*(T-1), V), labels (B*(T-1),).

    Row r of the output logits must be the prediction scored against row r of the output labels.
    """
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    return shift_logits.reshape((-1, logits.shape[-1])), shift_labels.reshape((-1,))


def causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_items_in_batch: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the scalar next-token loss over trained tokens, computed in fp32.

    Without `num_items_in_batch` this is the mean over the trained tokens of this batch. With it,
    the sum is divided by that count, so accumulated micro-batches add up to the full-batch mean.
    """
    lg, lb = shift_and_flatten(logits, labels)
    lg = lg.float()
    if num_items_in_batch is None:
        return F.cross_entropy(lg, lb, ignore_index=IGNORE_INDEX, reduction="mean")
    loss_sum = F.cross_entropy(lg, lb, ignore_index=IGNORE_INDEX, reduction="sum")
    return loss_sum / num_items_in_batch
