"""Popularity baselines, written as evaluate.py-style pred.json so calc.py scores them.

MostPop: rank SIDs by how often they are a *target* in the source rows (train, or train + valid
for test). Recent window: the same, counted only over the last ``window_rows`` source rows (rows
are in target-time order, amazon18_data_process.py:276). Every row gets the same top-K list.

Usage (from the repo root):
    uv run python -m genrec.baselines --eval_split valid --sources train --window_rows 0 \
        --out results/baselines/valid_mostpop.json
    then score with upstream's calc.py (see README.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_DIR = Path("third_party/MiniOneRec/data/Amazon")
CATEGORY = "Industrial_and_Scientific"
SUFFIX = "_5_2016-10-2018-11.csv"


def popularity_ranking(target_sids: list[str], k: int) -> list[str]:
    """Return the k SIDs that occur most often in ``target_sids``, most frequent first.

    Ties are broken by the SID string (ascending), so the result never depends on row order.
    """
    counts = Counter(target_sids)

    return [item[0] for item in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]


def load_csv(split: str) -> pd.DataFrame:
    """Read one split (train, valid or test) of the category."""
    return pd.read_csv(DATA_DIR / split / f"{CATEGORY}{SUFFIX}")


def write_pred_json(targets: list[str], ranking: list[str], out: Path) -> None:
    """One record per eval row, in CSV row order, in the format evaluate.py writes."""
    records = [{"input": "", "output": t + "\n", "predict": ranking} for t in targets]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_split", choices=["valid", "test"], required=True)
    p.add_argument("--sources", default="train", help="splits to count, e.g. train,valid")
    p.add_argument("--window_rows", type=int, default=0, help="0 = all rows, else the last N")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    sources = a.sources.split(",")
    if a.eval_split in sources:
        raise SystemExit(f"leakage: counting on the eval split {a.eval_split}")
    src = pd.concat([load_csv(s) for s in sources], ignore_index=True)  # train first, then valid
    if a.window_rows:
        src = src.iloc[-a.window_rows :]
    ranking = popularity_ranking(list(src["item_sid"]), a.k)
    targets = list(load_csv(a.eval_split)["item_sid"])
    write_pred_json(targets, ranking, a.out)
    print(f"{a.eval_split}: {len(targets)} rows; counted {len(src)} rows of {sources}")
    print(f"top-3: {ranking[:3]}")


if __name__ == "__main__":
    main()
