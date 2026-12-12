"""Load the upstream data files and build the three-task SFT training set (sft.py:191-203)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from genrec.sft.example import Example, TokenizerLike, build_example, encode_example
from genrec.sft.tasks import alignment_pairs, item_maps, next_title_pair


def load_tasks(
    train_csv: str | Path,
    index_json: str | Path,
    item_json: str | Path,
    tokenizer: TokenizerLike,
    max_len: int = 512,
) -> list[list[Example]]:
    """Return the examples of tasks 1, 2 and 3, each in upstream order.

    Upstream concatenates them in this order and then shuffles with seed 42 (sft.py:203, :220);
    shuffling is left to the caller. `tokenizer` must already contain the SID tokens.
    """
    index = json.loads(Path(index_json).read_text(encoding="utf-8"))
    items = json.loads(Path(item_json).read_text(encoding="utf-8"))
    sid2title, title2sid = item_maps(index, items)
    rows = pd.read_csv(train_csv, usecols=["history_item_sid", "item_sid"])
    histories = [ast.literal_eval(text) for text in rows["history_item_sid"]]
    targets = rows["item_sid"].tolist()

    def encode(pairs: list[tuple[str, str]]) -> list[Example]:
        return [encode_example(prompt, target, tokenizer, max_len) for prompt, target in pairs]

    next_sid = [
        build_example(history, target, tokenizer, max_len)
        for history, target in zip(histories, targets, strict=True)
    ]
    alignment = encode(alignment_pairs(sid2title, title2sid))
    next_title = encode(
        [
            next_title_pair(history, target, sid2title)
            for history, target in zip(histories, targets, strict=True)
        ]
    )
    return [next_sid, alignment, next_title]
