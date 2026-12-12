"""Prediction sanity checks over ALL predictions of every row (calc.py stops at the first hit).

Usage:
    uv run python -m genrec.pred_checks --pred results/sft/ours/pred.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

INFO = Path(
    "third_party/MiniOneRec/data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt"
)


def load_catalog(info: Path = INFO) -> set[str]:
    """Return the set of valid SIDs."""
    return {line.split("\t")[0].strip() for line in info.read_text().splitlines() if line}


def check_predictions(
    records: list[dict[str, Any]], catalog: set[str], n_expected: int
) -> dict[str, int]:
    """Count problems over every prediction of every record (record["predict"] is a list of str)."""
    out = {
        "rows": len(records),
        "predictions": 0,
        "invalid": 0,  # non-empty prediction not in the catalog
        "empty": 0,  # prediction that is "" after .strip()
        "rows_with_duplicates": 0,  # a row where some SID appears more than once
        "rows_wrong_length": 0,  # a row whose list length != n_expected
    }
    for rec in records:
        preds = [p.strip() for p in rec["predict"]]
        out["predictions"] += len(preds)
        out["empty"] += sum([1 for pred in preds if not pred])
        out["invalid"] += len([pred for pred in preds if pred and pred not in catalog])
        out["rows_with_duplicates"] += int(len(preds) != len(set(preds)))
        out["rows_wrong_length"] += int(len(preds) != n_expected)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--n_expected", type=int, default=50)
    a = p.parse_args()
    records = json.loads(a.pred.read_text())
    res = check_predictions(records, load_catalog(), a.n_expected)
    rate = res["invalid"] / max(res["predictions"], 1)
    print(json.dumps(res), f"invalid_rate={rate:.6f}")


if __name__ == "__main__":
    main()
