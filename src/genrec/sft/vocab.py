"""Vocabulary extension for SID tokens .

Reproduces upstream's TokenExtender + add_tokens + resize_token_embeddings (sft.py:150-160) and
its freeze_LLM gradient hook (sft.py:162-181). Training uses `prepare_for_sft`; `extend_vocab` is
the same resize written out step by step, and the tests check that both agree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle


def load_sid_tokens(index_path: str | Path) -> list[str]:
    """All distinct SID tokens in the index, sorted (TokenExtender, sft.py:42-55)."""
    index: dict[str, list[str]] = json.loads(Path(index_path).read_text())
    return sorted({tok for sid in index.values() for tok in sid})


def extend_vocab(model: Any, tokenizer: Any, sid_tokens: list[str]) -> int:
    """Add SID tokens, grow the embedding matrix, mean-init the new rows, keep the head tied.

    Returns n_old = len(tokenizer) before adding (the first SID token id).
    """
    n_old = len(tokenizer)
    tokenizer.add_tokens(sid_tokens)
    old_w = model.get_input_embeddings().weight.data
    n_rows, d = old_w.shape
    new_emb = torch.nn.Embedding(len(tokenizer), d, dtype=old_w.dtype, device=old_w.device)
    with torch.no_grad():
        new_emb.weight[:n_rows] = old_w
        new_emb.weight[n_rows:] = old_w.float().mean(dim=0).to(old_w.dtype)
    model.set_input_embeddings(new_emb)
    model.config.vocab_size = new_emb.weight.shape[0]
    model.tie_weights()
    return n_old


def prepare_for_sft(model: Any, tokenizer: Any, sid_tokens: list[str]) -> int:
    """Set up a pretrained model and tokenizer exactly as upstream does before SFT.

    pad = eos and left padding (sft.py:144-147), SID tokens added and the embeddings resized
    with HF mean resizing (sft.py:158-159), KV cache off for training (sft.py:261). The model
    keeps its dtype: upstream loads it in bf16 (sft.py:135-137). Returns n_old, the first SID id.
    """
    n_old = len(tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.add_tokens(sid_tokens)
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    return n_old


def freeze_all_but_new_rows(model: Any, n_old: int) -> RemovableHandle:
    """Freeze every parameter except the embedding matrix; zero the gradient of rows < n_old.

    Returns the hook handle.
    """
    for p in model.parameters():
        p.requires_grad = False
    emb_w = model.get_input_embeddings().weight
    emb_w.requires_grad = True

    def mask_grad(grad: torch.Tensor) -> torch.Tensor:
        grad[:n_old].zero_()
        return grad

    return emb_w.register_hook(mask_grad)
