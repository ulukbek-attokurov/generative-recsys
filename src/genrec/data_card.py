"""Data-card statistics for one MiniOneRec Amazon category.

Reads the shipped train/valid/test CSVs and the info file; list columns are Python reprs
and are parsed with ``ast.literal_eval`` (never ``eval``). Prints a summary and writes it as JSON.

Usage:
    uv run python -m genrec.data_card --data_dir third_party/MiniOneRec/data/Amazon \
        --category Industrial_and_Scientific --out results/data_card_stats.json
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUFFIX = "_5_2016-10-2018-11"
HISTORY_CAP = 10


def load_split(data_dir: Path, split: str, category: str) -> pd.DataFrame:
    """Read one split and parse its item-id history column into lists."""
    df = pd.read_csv(data_dir / split / f"{category}{SUFFIX}.csv")
    df["history_item_id"] = df["history_item_id"].map(ast.literal_eval)
    return df


def load_info(data_dir: Path, category: str) -> pd.DataFrame:
    """Read the catalog file: one (SID, title, item id) row per item."""
    return pd.read_csv(
        data_dir / "info" / f"{category}{SUFFIX}.txt",
        sep="\t",
        header=None,
        names=["sid", "title", "item_id"],
        quoting=3,
    )


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of item counts (0 = uniform, -> 1 = all mass on one item)."""
    x = np.sort(counts.astype(float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def split_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Size, user and history-length statistics of one split."""
    hist_len = df["history_item_id"].map(len)
    rows_per_user = df.groupby("user_id").size()
    return {
        "rows": len(df),
        "users": int(df["user_id"].nunique()),
        "distinct_targets": int(df["item_id"].nunique()),
        "history_len_mean": round(float(hist_len.mean()), 2),
        "history_len_median": float(hist_len.median()),
        "rows_at_history_cap": int((hist_len == HISTORY_CAP).sum()),
        "rows_per_user_max": int(rows_per_user.max()),
    }


def repeat_stats(df: pd.DataFrame) -> dict[str, float]:
    """How often the target item already occurs in the history."""
    in_hist = [t in h for t, h in zip(df["item_id"], df["history_item_id"], strict=True)]
    pairs = list(zip(df["item_id"], df["history_item_id"], strict=True))
    is_last = [bool(h) and t == h[-1] for t, h in pairs]
    return {
        "target_in_history_pct": round(100 * float(np.mean(in_hist)), 2),
        "target_equals_last_item_pct": round(100 * float(np.mean(is_last)), 2),
    }


def cold_stats(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    """Share of test users and test targets that never occur in train."""
    train_users = set(train["user_id"])
    hist_items = {i for h in train["history_item_id"] for i in h}
    train_items = set(train["item_id"]) | hist_items
    cold_user_rows = ~test["user_id"].isin(train_users)
    test_users = set(test["user_id"])
    return {
        "test_users_not_in_train_pct": round(
            100 * len(test_users - train_users) / len(test_users), 2
        ),
        "test_rows_from_those_users_pct": round(100 * float(cold_user_rows.mean()), 2),
        "test_targets_unseen_in_train_pct": round(
            100 * float((~test["item_id"].isin(train_items)).mean()), 2
        ),
    }


def popularity_stats(train: pd.DataFrame, catalog: list[Any], key: str) -> dict[str, Any]:
    """Popularity of train targets by ``key``: "item_id" or "item_sid" (what the model predicts;
    duplicate listings share one SID, e.g. item ids 181 and 182)."""
    counts = Counter(train[key])
    ordered = counts.most_common()
    full = np.array([counts.get(i, 0) for i in catalog])
    total = len(train)
    return {
        "top1": str(ordered[0][0]),
        "top1_share_pct": round(100 * ordered[0][1] / total, 2),
        "top10_share_pct": round(100 * sum(c for _, c in ordered[:10]) / total, 2),
        "top50_share_pct": round(100 * sum(c for _, c in ordered[:50]) / total, 2),
        "never_a_train_target": int((full == 0).sum()),
        "gini_train_targets": round(gini(full), 3),
    }


def build_card(data_dir: Path, category: str) -> dict[str, Any]:
    """Collect all statistics of one category."""
    splits = {s: load_split(data_dir, s, category) for s in ("train", "valid", "test")}
    info = load_info(data_dir, category)
    train, test = splits["train"], splits["test"]
    all_users = set().union(*(set(df["user_id"]) for df in splits.values()))
    n_samples = sum(len(df) for df in splits.values())
    # Each user's sequence of length L yields L-1 samples (amazon18_data_process.py:260), so
    # interactions = samples + users (exact if every user has >= 1 sample, true for a 5-core).
    n_inter = n_samples + len(all_users)
    n_items = len(info)
    return {
        "category": category,
        "catalog_items": n_items,
        "catalog_unique_sids": int(info["sid"].nunique()),
        "users_all_splits": len(all_users),
        "samples_all_splits": n_samples,
        "interactions_est": n_inter,
        "density_pct": round(100 * n_inter / (len(all_users) * n_items), 4),
        "splits": {s: split_stats(df) for s, df in splits.items()},
        "repeat_test": repeat_stats(test),
        "cold_test": cold_stats(train, test),
        "popularity_train_by_item_id": popularity_stats(train, list(info["item_id"]), "item_id"),
        "popularity_train_by_sid": popularity_stats(
            train, list(info["sid"].drop_duplicates()), "item_sid"
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--category", default="Industrial_and_Scientific")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    card = build_card(a.data_dir, a.category)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
