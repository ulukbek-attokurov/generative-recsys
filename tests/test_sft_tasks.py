"""SFT tasks 2 and 3 and the shared encoder, against upstream token for token."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from genrec.sft import tasks
from genrec.sft.example import build_example, encode_example, format_prompt

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "MiniOneRec"
CAT = "Industrial_and_Scientific"
BASE = UPSTREAM / "data/Amazon/index" / CAT
TRAIN = UPSTREAM / "data/Amazon/train" / f"{CAT}_5_2016-10-2018-11.csv"
ROWS = [*range(200), 3399]  # 3399: shared SID, the title comes from the other item


@pytest.fixture(scope="module")
def env() -> dict[str, Any]:
    transformers = pytest.importorskip("transformers")
    if not TRAIN.exists():
        pytest.skip("upstream data missing (see README.md)")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B tokenizer not in the HF cache")
    index = json.loads(Path(f"{BASE}.index.json").read_text())
    items = json.loads(Path(f"{BASE}.item.json").read_text())
    tok.add_tokens(sorted({t for sid in index.values() for t in sid}))
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    return {"tok": tok, "index": index, "items": items, "rows": pd.read_csv(TRAIN)}


def test_encode_example_matches_task1(env: dict[str, Any]) -> None:
    for i in ROWS:
        row = env["rows"].iloc[i]
        history = ast.literal_eval(row["history_item_sid"])
        ours = encode_example(format_prompt(history), row["item_sid"], env["tok"])
        assert ours == build_example(history, row["item_sid"], env["tok"]), i


def test_encode_example_marks_only_the_target(env: dict[str, Any]) -> None:
    ex = encode_example("### Response:\n", "<a_104><b_118><c_176>", env["tok"])
    trained = [i for i in ex["labels"] if i != -100]
    assert env["tok"].decode(trained) == "<a_104><b_118><c_176>\n<|endoftext|>"
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])


def test_item_maps_last_write_wins(env: dict[str, Any]) -> None:
    sid2title, title2sid = tasks.item_maps(env["index"], env["items"])
    assert (len(sid2title), len(title2sid)) == (3670, 3646)
    assert sid2title["".join(env["index"]["322"])] == env["items"]["2100"]["title"]


def test_alignment_matches_upstream(env: dict[str, Any]) -> None:
    from data import SidItemFeatDataset

    upstream = SidItemFeatDataset(
        f"{BASE}.item.json", f"{BASE}.index.json", env["tok"], max_len=512
    )
    pairs = tasks.alignment_pairs(*tasks.item_maps(env["index"], env["items"]))
    assert len(pairs) == len(upstream) == 7316
    for i, (prompt, target) in enumerate(pairs):
        assert encode_example(prompt, target, env["tok"]) == upstream[i], i


def test_next_title_matches_upstream(env: dict[str, Any]) -> None:
    from data import FusionSeqRecDataset, Tokenizer

    sid2title, _ = tasks.item_maps(env["index"], env["items"])
    upstream = FusionSeqRecDataset.__new__(FusionSeqRecDataset)  # skip get_inputs (36k rows)
    upstream.tokenizer, upstream.max_len = Tokenizer(env["tok"]), 512
    upstream.test, upstream.dedup, upstream.data = False, False, env["rows"]
    upstream.sid2title, upstream.sid2description = dict(sid2title), {}
    for i in ROWS:
        row = env["rows"].iloc[i]
        history = ast.literal_eval(row["history_item_sid"])
        prompt, target = tasks.next_title_pair(history, row["item_sid"], sid2title)
        assert encode_example(prompt, target, env["tok"]) == upstream.pre(i), i


def test_next_title_without_title_falls_back_to_sid() -> None:
    assert tasks.next_title_pair(["<a_1><b_2><c_3>"], "<a_9><b_9><c_9>", {})[1] == "<a_9><b_9><c_9>"
