"""The full three-task training set: sizes, trained tokens, and equality with upstream."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from genrec.sft.dataset import load_tasks
from genrec.sft.example import IGNORE_INDEX, Example

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "MiniOneRec"
CAT = "Industrial_and_Scientific"
BASE = UPSTREAM / "data/Amazon/index" / CAT
TRAIN = UPSTREAM / "data/Amazon/train" / f"{CAT}_5_2016-10-2018-11.csv"
INDEX, ITEMS = f"{BASE}.index.json", f"{BASE}.item.json"


@pytest.fixture(scope="module")
def tok() -> Any:
    transformers = pytest.importorskip("transformers")
    if not TRAIN.exists():
        pytest.skip("upstream data missing (see README.md)")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B tokenizer not in the HF cache")
    index = json.loads(Path(INDEX).read_text())
    tok.add_tokens(sorted({t for sid in index.values() for t in sid}))
    return tok


@pytest.fixture(scope="module")
def loaded(tok: Any) -> list[list[Example]]:
    return load_tasks(TRAIN, INDEX, ITEMS, tok)


def test_sizes_and_trained_tokens(loaded: list[list[Example]]) -> None:
    assert [len(task) for task in loaded] == [36_259, 7_316, 36_259]
    trained = [sum(i != IGNORE_INDEX for ex in task for i in ex["labels"]) for task in loaded]
    total = sum(trained)
    assert total == 1_385_880
    assert [round(100 * n / total, 1) for n in trained] == [13.1, 9.1, 77.8]


def test_every_example_matches_upstream(tok: Any, loaded: list[list[Example]]) -> None:
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from data import FusionSeqRecDataset, SidItemFeatDataset, SidSFTDataset

    for number, build in enumerate(
        [
            lambda: SidSFTDataset(TRAIN, tok, max_len=512),
            lambda: SidItemFeatDataset(ITEMS, INDEX, tok, max_len=512),
            lambda: FusionSeqRecDataset(TRAIN, ITEMS, INDEX, tok, max_len=512),
        ]
    ):
        upstream = build()
        assert len(upstream) == len(loaded[number])
        mismatch = next((i for i, ex in enumerate(loaded[number]) if ex != upstream[i]), None)
        assert mismatch is None, f"task {number + 1}, example {mismatch}"
