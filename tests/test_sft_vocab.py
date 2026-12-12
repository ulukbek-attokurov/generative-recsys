"""Vocabulary extension and freeze hook on a tiny Qwen2 built from the real 0.5B config."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from genrec.sft.vocab import extend_vocab, freeze_all_but_new_rows, load_sid_tokens

INDEX = (
    Path(__file__).resolve().parents[1]
    / "third_party/MiniOneRec/data/Amazon/index/Industrial_and_Scientific.index.json"
)
TINY = dict(
    num_hidden_layers=2,
    hidden_size=64,
    intermediate_size=256,
    num_attention_heads=4,
    num_key_value_heads=2,
)


@pytest.fixture(scope="module")
def parts():  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    if not INDEX.exists():
        pytest.skip("upstream data missing (see README.md)")
    try:
        cfg = transformers.AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B config/tokenizer not in the HF cache")
    cfg.update(TINY)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    return model, tok, load_sid_tokens(INDEX)


@pytest.fixture()
def extended(parts):  # type: ignore[no-untyped-def]
    model, tok, sids = parts
    model, tok = copy.deepcopy(model), copy.deepcopy(tok)
    old = model.get_input_embeddings().weight.detach().clone()
    n_old = extend_vocab(model, tok, sids)
    return model, tok, sids, old, n_old


def test_sizes(extended) -> None:  # type: ignore[no-untyped-def]
    model, tok, sids, old, n_old = extended
    assert len(sids) == 560
    assert n_old == 151_665
    assert len(tok) == 152_225
    assert model.get_input_embeddings().weight.shape == (152_225, 64)
    assert model.config.vocab_size == 152_225


def test_old_rows_kept_new_rows_mean(extended) -> None:  # type: ignore[no-untyped-def]
    model, _, _, old, _ = extended
    w = model.get_input_embeddings().weight.detach()
    n_rows_before = old.shape[0]  # 151,936 (config vocab, padded), NOT 151,665
    assert torch.equal(w[:n_rows_before], old)
    assert torch.allclose(w[n_rows_before:], old.mean(0).expand_as(w[n_rows_before:]), atol=1e-4)


def test_head_still_tied(extended) -> None:  # type: ignore[no-untyped-def]
    model = extended[0]
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_matches_hf_resize(parts, extended) -> None:  # type: ignore[no-untyped-def]
    model, tok, sids = parts
    ref, ref_tok = copy.deepcopy(model), copy.deepcopy(tok)
    ref_tok.add_tokens(sids)
    ref.resize_token_embeddings(len(ref_tok))  # sft.py:159, mean_resizing=True by default
    ours = extended[0].get_input_embeddings().weight
    assert torch.allclose(ours, ref.get_input_embeddings().weight, atol=1e-4)


def _loss(model, tok) -> torch.Tensor:  # type: ignore[no-untyped-def]
    ids = torch.tensor([[100, 200, 151_665, 151_700, 152_224, tok.eos_token_id]])
    return model(input_ids=ids, labels=ids).loss


def test_only_new_rows_get_gradient(extended) -> None:  # type: ignore[no-untyped-def]
    model, tok, _, _, n_old = extended
    freeze_all_but_new_rows(model, n_old)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["model.embed_tokens.weight"]
    _loss(model, tok).backward()
    g = model.get_input_embeddings().weight.grad
    nonzero_rows = g.abs().sum(1) > 0
    assert int(nonzero_rows[:n_old].sum()) == 0
    assert int(nonzero_rows[n_old:].sum()) == 560  # tied head: every row gets softmax gradient


def test_adamw_moves_only_new_rows(extended) -> None:  # type: ignore[no-untyped-def]
    model, tok, _, _, n_old = extended
    freeze_all_but_new_rows(model, n_old)
    w = model.get_input_embeddings().weight
    before = w.detach().clone()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0
    )
    _loss(model, tok).backward()
    opt.step()
    assert torch.equal(w.detach()[:n_old], before[:n_old])
    assert not torch.equal(w.detach()[n_old:], before[n_old:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepare_for_sft_matches_our_extension(parts, dtype) -> None:  # type: ignore[no-untyped-def]
    from genrec.sft.vocab import prepare_for_sft

    model, tok, sids = parts
    ref, ref_tok = copy.deepcopy(model), copy.deepcopy(tok)
    extend_vocab(ref, ref_tok, sids)
    ours, ours_tok = copy.deepcopy(model).to(dtype), copy.deepcopy(tok)
    n_old = prepare_for_sft(ours, ours_tok, sids)
    w = ours.get_input_embeddings().weight
    assert (n_old, len(ours_tok), w.dtype) == (151_665, 152_225, dtype)
    assert ours_tok.pad_token_id == ours_tok.eos_token_id and ours_tok.padding_side == "left"
    assert ours.get_output_embeddings().weight is w and ours.config.use_cache is False
    tol = 1e-4 if dtype == torch.float32 else 1e-2
    assert torch.allclose(w.float(), ref.get_input_embeddings().weight.to(dtype).float(), atol=tol)
