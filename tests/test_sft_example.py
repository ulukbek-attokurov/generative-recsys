"""`build_example` must equal upstream's SidSFTDataset.pre token for token."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from genrec.sft.example import IGNORE_INDEX, build_example

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "MiniOneRec"
DATA = UPSTREAM / "data" / "Amazon"
CAT = "Industrial_and_Scientific"
TRAIN = DATA / "train" / f"{CAT}_5_2016-10-2018-11.csv"
N_ROWS = 200


@pytest.fixture(scope="module")
def tokenizer():  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    if not TRAIN.exists():
        pytest.skip("upstream data missing (see README.md)")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B tokenizer not in the HF cache")
    index = json.loads((DATA / "index" / f"{CAT}.index.json").read_text())
    new_tokens = sorted({t for sid in index.values() for t in sid})  # TokenExtender, sft.py:42-55
    tok.add_tokens(new_tokens)
    return tok


@pytest.fixture(scope="module")
def upstream_examples(tokenizer):  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(UPSTREAM))
    from data import SidSFTDataset  # upstream data.py:397

    ds = SidSFTDataset.__new__(SidSFTDataset)  # skip get_inputs (36k rows)
    from data import Tokenizer

    ds.tokenizer, ds.max_len, ds.test = Tokenizer(tokenizer), 512, False
    ds.data = pd.read_csv(TRAIN).head(N_ROWS)
    return [ds.pre(i) for i in range(N_ROWS)]


def test_build_example_matches_upstream(tokenizer, upstream_examples) -> None:  # type: ignore[no-untyped-def]
    rows = pd.read_csv(TRAIN).head(N_ROWS)
    for i, row in rows.iterrows():
        history = ast.literal_eval(row["history_item_sid"])
        ours = build_example(history, row["item_sid"], tokenizer, max_len=512)
        ref = upstream_examples[i]
        assert ours["input_ids"] == ref["input_ids"], f"row {i}: input_ids differ"
        assert ours["labels"] == ref["labels"], f"row {i}: labels differ"
        assert ours["attention_mask"] == ref["attention_mask"], f"row {i}: attention_mask differs"


def test_truncation_keeps_the_target(tokenizer) -> None:  # type: ignore[no-untyped-def]
    ex = build_example(["<a_1><b_2><c_3>"] * 10, "<a_4><b_5><c_6>", tokenizer, max_len=20)
    assert len(ex["input_ids"]) == 20
    assert ex["labels"][-1] == tokenizer.eos_token_id  # target kept, prompt start cut
    assert ex["labels"][0] == IGNORE_INDEX
