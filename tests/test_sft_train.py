"""The training loop vs transformers.Trainer (4.57.1) on a tiny Qwen2, same data order."""

from __future__ import annotations

import ast
import copy
import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from genrec.sft.example import build_example
from genrec.sft.train import (
    EarlyStopping,
    FitConfig,
    collate,
    epoch_groups,
    evaluate,
    fit,
    lr_lambda,
    steps_per_epoch,
    train_step,
)
from genrec.sft.vocab import extend_vocab, load_sid_tokens

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "MiniOneRec"
INDEX = UPSTREAM / "data/Amazon/index/Industrial_and_Scientific.index.json"
TRAIN = UPSTREAM / "data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv"
TINY = dict(
    num_hidden_layers=2,
    hidden_size=64,
    intermediate_size=256,
    num_attention_heads=4,
    num_key_value_heads=2,
)
MICRO, GA, STEPS, LR, WARMUP = 2, 2, 6, 1e-3, 2


def test_lr_lambda_matches_hf() -> None:
    opt_mod = pytest.importorskip("transformers.optimization")
    for warmup, total in [(20, 78), (2, 6), (0, 5)]:
        for s in range(total + 2):
            ref = opt_mod._get_linear_schedule_with_warmup_lr_lambda(
                s, num_warmup_steps=warmup, num_training_steps=total
            )
            assert lr_lambda(s, warmup, total) == pytest.approx(ref), (warmup, total, s)


@pytest.fixture(scope="module")
def setup():  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    if not TRAIN.exists():
        pytest.skip("upstream data missing (see README.md)")
    try:
        cfg = transformers.AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B config/tokenizer not in the HF cache")
    cfg.update(TINY)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    extend_vocab(model, tok, load_sid_tokens(INDEX))
    rows = pd.read_csv(TRAIN).head(MICRO * GA * STEPS)
    examples = [
        build_example(ast.literal_eval(r["history_item_sid"]), r["item_sid"], tok)
        for _, r in rows.iterrows()
    ]
    return transformers, model, tok, examples


def test_train_step_loss_is_full_batch_mean(setup) -> None:  # type: ignore[no-untyped-def]
    _, model, tok, examples = setup
    model = copy.deepcopy(model)
    four = examples[:4]
    with torch.no_grad():  # reference: the 4 examples as ONE batch, plain mean over trained tokens
        full = collate(four, tok.pad_token_id)
        ref = model(**full).loss.item()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    batches = [collate(four[i : i + 2], tok.pad_token_id) for i in (0, 2)]
    row = train_step(model, batches, opt, sched)
    assert row["loss"] == pytest.approx(ref, abs=1e-5)
    assert row["grad_norm"] > 0


def test_epoch_groups_real_sizes() -> None:
    groups = epoch_groups(79_834, 16, 64, seed=42, epoch=0)
    assert len(groups) == steps_per_epoch(79_834, 16, 64) == 78
    assert [len(g) for g in groups[:-1]] == [64] * 77 and len(groups[-1]) == 62
    assert len(groups[-1][-1]) == 10  # 79,834 = 4,989 x 16 + 10
    flat = [i for g in groups for m in g for i in m]
    assert sorted(flat) == list(range(79_834))  # every example exactly once


def test_epoch_groups_seeded_and_reshuffled() -> None:
    first = epoch_groups(100, 4, 3, seed=42, epoch=0)
    assert first == epoch_groups(100, 4, 3, seed=42, epoch=0)
    assert first != epoch_groups(100, 4, 3, seed=42, epoch=1)


def test_steps_per_epoch_matches_hf_formula() -> None:
    for n, m, ga in [(79_834, 16, 64), (24, 2, 2), (25, 2, 2), (7, 4, 3)]:
        n_micro = math.ceil(n / m)
        hf = max(n_micro // ga + int(n_micro % ga > 0), 1)  # trainer.py:5682-5686
        assert steps_per_epoch(n, m, ga) == hf


def test_early_stopping_matches_hf_callback() -> None:
    from types import SimpleNamespace

    from transformers import EarlyStoppingCallback

    losses = [3.0, 2.0, 2.0, 2.5, 2.1, 1.0]
    ours, hf = EarlyStopping(3), EarlyStoppingCallback(early_stopping_patience=3)
    args, state = SimpleNamespace(greater_is_better=False), SimpleNamespace(best_metric=None)
    for loss in losses:
        _, stop = ours.update(loss)
        hf.check_metric_value(args, state, None, loss)  # trainer_callback.py:735-744
        if state.best_metric is None or loss < state.best_metric:  # trainer.py:3297-3303
            state.best_metric = loss
        assert stop == (hf.early_stopping_patience_counter >= 3)
        if stop:
            break
    assert loss == 2.1  # 2.0 tie, 2.5, 2.1: three misses after the best 2.0


def test_fit_matches_hf_trainer_with_eval_and_short_last_step(setup, tmp_path) -> None:  # type: ignore[no-untyped-def]
    transformers, model, tok, examples = setup
    train_ex, valid_ex = examples[:22], examples[22:]  # 11 micro-batches -> steps of 2,2,2,2,2,1
    ours_model, hf_model = copy.deepcopy(model), copy.deepcopy(model)
    config = FitConfig(
        micro_batch_size=2,
        grad_accum=2,
        epochs=2,
        lr=LR,
        warmup=WARMUP,
        eval_fraction=0.25,
        patience=100,
        shuffle=False,
        restore_best=False,
    )
    rows = fit(ours_model, train_ex, valid_ex, tok.pad_token_id, config)

    class FixedOrderTrainer(transformers.Trainer):  # type: ignore[misc,name-defined]
        def _get_train_sampler(self, train_dataset=None):  # type: ignore[no-untyped-def]
            return torch.utils.data.SequentialSampler(self.train_dataset)

    args = transformers.TrainingArguments(
        output_dir=str(tmp_path),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=LR,
        warmup_steps=WARMUP,
        num_train_epochs=2,
        weight_decay=0.0,
        optim="adamw_torch",
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=0.25,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        seed=0,
        disable_tqdm=True,
    )
    trainer = FixedOrderTrainer(
        model=hf_model,
        args=args,
        train_dataset=train_ex,
        eval_dataset=valid_ex,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )
    trainer.train()
    hist = trainer.state.log_history
    hf_train = [r for r in hist if "loss" in r and "train_runtime" not in r]
    hf_eval = [r for r in hist if "eval_loss" in r]
    ours_train = [r for r in rows if "loss" in r]
    ours_eval = [r for r in rows if "eval_loss" in r]

    assert len(ours_train) == len(hf_train) == 12
    assert [r["step"] for r in ours_eval] == [r["step"] for r in hf_eval] == [3, 6, 9, 12]
    for o, h in zip(ours_train, hf_train, strict=True):
        assert o["loss"] == pytest.approx(h["loss"], abs=1e-4)
        assert o["grad_norm"] == pytest.approx(h["grad_norm"], rel=1e-3)
        assert o["lr"] == pytest.approx(h["learning_rate"])
    for o, h in zip(ours_eval, hf_eval, strict=True):
        assert o["eval_loss"] == pytest.approx(h["eval_loss"], abs=1e-5)
    for (n, p), (_, q) in zip(
        ours_model.named_parameters(), hf_model.named_parameters(), strict=True
    ):
        assert torch.allclose(p, q, atol=1e-5), n


def test_fit_restores_the_best_weights(setup, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _, model, tok, examples = setup
    model = copy.deepcopy(model)
    config = FitConfig(
        micro_batch_size=2, grad_accum=2, epochs=3, lr=3e-2, warmup=0, eval_fraction=0.1
    )
    rows = fit(model, examples[:16], examples[16:], tok.pad_token_id, config, tmp_path / "best")
    best = min(r["eval_loss"] for r in rows if "eval_loss" in r)
    assert evaluate(model, examples[16:], tok.pad_token_id, 2) == pytest.approx(best, abs=1e-5)
    assert (tmp_path / "best" / "model.safetensors").exists()
