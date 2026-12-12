"""A plain PyTorch SFT loop that reproduces what transformers.Trainer does for upstream's sft.py.

Covers global-token loss normalisation under gradient accumulation, clipping, the warmup/decay
schedule, periodic validation, early stopping and best-checkpoint restore.
Reference: transformers 4.57.1 trainer.py:2650-2760 (step), optimization.py:99-102 (schedule).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from genrec.sft.example import IGNORE_INDEX, Example
from genrec.sft.loss import causal_lm_loss


def collate(
    examples: Sequence[Example], pad_id: int, multiple_of: int = 8
) -> dict[str, torch.Tensor]:
    """Left-pad to the longest example, rounded up to `multiple_of`; labels padded with -100.

    Same as DataCollatorForSeq2Seq in sft.py (padding_side="left", pad_to_multiple_of=8).
    """
    longest = max(len(e["input_ids"]) for e in examples)
    width = -(-longest // multiple_of) * multiple_of
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        pad = width - len(e["input_ids"])
        out["input_ids"].append([pad_id] * pad + e["input_ids"])
        out["attention_mask"].append([0] * pad + e["attention_mask"])
        out["labels"].append([IGNORE_INDEX] * pad + e["labels"])
    return {k: torch.tensor(v) for k, v in out.items()}


def epoch_groups(
    n_examples: int,
    micro_batch_size: int,
    grad_accum: int,
    seed: int,
    epoch: int,
    shuffle: bool = True,
) -> list[list[list[int]]]:
    """Example indices of one epoch: optimizer steps -> micro-batches -> example indices.

    A new seeded permutation per epoch (file order if `shuffle` is False); nothing is dropped.
    The last micro-batch and the last step may be short, as in transformers 4.57.1
    (no drop_last; trainer.py:2608-2617).
    """
    if shuffle:
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(n_examples, generator=generator).tolist()
    else:
        order = list(range(n_examples))
    micro = [order[i : i + micro_batch_size] for i in range(0, n_examples, micro_batch_size)]
    return [micro[i : i + grad_accum] for i in range(0, len(micro), grad_accum)]


def steps_per_epoch(n_examples: int, micro_batch_size: int, grad_accum: int) -> int:
    """Optimizer steps in one epoch, the count Trainer uses for the schedule (trainer.py:5682)."""
    n_micro = -(-n_examples // micro_batch_size)
    return -(-n_micro // grad_accum)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a collated micro-batch to the model's device."""
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def lr_lambda(step: int, warmup: int, total: int) -> float:
    """LR multiplier at optimizer step `step` (0-based).

    Linear 0 -> 1 over `warmup` steps, then linear 1 -> 0, reaching 0 at `total`.
    """
    if step < warmup:
        return step / max(1, warmup)
    else:
        return max(0.0, (total - step) / max(1, total - warmup))


def train_step(
    model: Any,
    batches: list[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """One optimizer step over `batches` (= the grad-accumulation micro-batches).

    Returns {"loss": full-batch mean loss, "grad_norm": norm before clipping, "lr": lr used}.
    """
    model.train()
    n = int(sum((b["labels"][:, 1:] != IGNORE_INDEX).sum() for b in batches))
    total = 0.0
    for b in batches:
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        loss = causal_lm_loss(logits, b["labels"], n)
        loss.backward()
        total += loss.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    lr = scheduler.get_last_lr()[0]
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return {"loss": total, "grad_norm": float(grad_norm), "lr": lr}


@torch.no_grad()
def evaluate(model: Any, examples: Sequence[Example], pad_id: int, micro_batch_size: int) -> float:
    """Validation loss as transformers.Trainer reports it (trainer.py:4696, :4790).

    Each micro-batch gives its own token-mean loss; the result is their mean weighted by the
    number of rows per batch, not one token mean over the whole set.
    """
    model.eval()
    device = next(model.parameters()).device
    total = 0.0
    for start in range(0, len(examples), micro_batch_size):
        chunk = examples[start : start + micro_batch_size]
        batch = to_device(collate(chunk, pad_id), device)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total += causal_lm_loss(logits, batch["labels"]).item() * len(chunk)
    return total / len(examples)


class EarlyStopping:
    """Patience counter of transformers' EarlyStoppingCallback (trainer_callback.py:735-744)."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best = math.inf
        self.misses = 0

    def update(self, loss: float) -> tuple[bool, bool]:
        """Record one validation loss; return (is_new_best, should_stop)."""
        is_new_best = loss < self.best
        self.misses = 0 if is_new_best else self.misses + 1
        self.best = min(self.best, loss)
        return is_new_best, self.misses >= self.patience


@dataclass
class FitConfig:
    """Training settings; defaults = sft.sh on one GPU (sft.sh:13-22, sft.py:99-103, :226-252)."""

    micro_batch_size: int = 16
    grad_accum: int = 64  # 1024 // 16 on one GPU (sft.py:125)
    epochs: int = 10
    lr: float = 3e-4
    warmup: int = 20
    eval_fraction: float = 0.05  # eval_steps=0.05 -> every ceil(0.05 * total) steps
    patience: int = 3
    seed: int = 42
    max_steps: int | None = None  # cap for short runs; also the length of the schedule
    shuffle: bool = True  # False = file order every epoch (parity tests)
    restore_best: bool = True  # load_best_model_at_end


def fit(
    model: Any,
    train_examples: Sequence[Example],
    valid_examples: Sequence[Example],
    pad_id: int,
    config: FitConfig,
    output_dir: str | Path | None = None,
    on_row: Callable[[dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    """Train with periodic validation, early stopping and the best weights restored.

    Returns one row per optimizer step and one row per evaluation ({"step", "eval_loss"}).
    `on_row` is called with each row as it is produced (progress logs, streaming to disk).
    """
    rows: list[dict[str, float]] = []

    def emit(row: dict[str, float]) -> None:
        rows.append(row)
        if on_row is not None:
            on_row(row)

    device = next(model.parameters()).device
    per_epoch = steps_per_epoch(len(train_examples), config.micro_batch_size, config.grad_accum)
    total = config.max_steps or config.epochs * per_epoch
    eval_every = math.ceil(config.eval_fraction * total)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, config.warmup, total)
    )
    stopper = EarlyStopping(config.patience)
    best_state: dict[str, torch.Tensor] | None = None
    step = 0
    stop = False
    for epoch in range(math.ceil(total / per_epoch)):
        groups = epoch_groups(
            len(train_examples),
            config.micro_batch_size,
            config.grad_accum,
            config.seed,
            epoch,
            config.shuffle,
        )
        for group in groups:
            batches = [
                to_device(collate([train_examples[i] for i in mb], pad_id), device) for mb in group
            ]
            row = train_step(model, batches, optimizer, scheduler)
            step += 1
            emit({"step": step, "epoch": epoch, **row})
            if step % eval_every == 0:
                eval_loss = evaluate(model, valid_examples, pad_id, config.micro_batch_size)
                emit({"step": step, "eval_loss": eval_loss})
                is_new_best, stop = stopper.update(eval_loss)
                if is_new_best and config.restore_best:
                    best_state = {
                        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                    }
            stop = stop or step >= total
            if stop:
                break
        if stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if output_dir is not None:
        model.save_pretrained(output_dir)
    return rows
