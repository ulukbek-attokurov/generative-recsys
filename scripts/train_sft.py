"""Train Qwen2.5-0.5B on semantic IDs with genrec.sft: the counterpart of upstream's sft.py.

Same inputs and settings as the reference run (sft.sh on one GPU): Qwen2.5-0.5B in bf16,
SID tokens added, tasks 1+2+3 on the train CSV, task-1 validation on the valid CSV,
micro-batch 16 x accumulation 64, 10 epochs, lr 3e-4, warmup 20, eval every 5%, patience 3, seed 42.

Writes:
  --output-dir   model + tokenizer: the best checkpoint (load_best_model_at_end),
                 loadable by evaluate.py
  --report-dir   rows.jsonl: one line per optimizer step / evaluation, streamed while training;
                 report.json: command, commits, config, sizes, best eval loss, wall time,
                 peak VRAM. Defaults to --output-dir

GPU:    see "Reproduce" in README.md
Laptop: uv run python scripts/train_sft.py --tiny --limit 64 --max-steps 3 --micro-batch-size 4 \
            --grad-accum 2 --output-dir <scratch dir>     (end-to-end dry run, CPU, ~2 min)
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import transformers

from genrec.sft.dataset import load_tasks
from genrec.sft.example import Example, build_example
from genrec.sft.train import FitConfig, fit, steps_per_epoch
from genrec.sft.vocab import load_sid_tokens, prepare_for_sft

ROOT = Path(__file__).resolve().parents[1]
# The upstream checkout: third_party/MiniOneRec, or next to src/ on a GPU machine.
UPSTREAM = ROOT / "third_party/MiniOneRec"
if not UPSTREAM.exists():
    UPSTREAM = ROOT / "MiniOneRec"
DATA_FILE = "{category}_5_2016-10-2018-11.csv"
# Tiny Qwen2 for the laptop dry run: real tokenizer and config, 2 small layers.
TINY = dict(
    num_hidden_layers=2,
    hidden_size=64,
    intermediate_size=256,
    num_attention_heads=4,
    num_key_value_heads=2,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--data-dir", type=Path, default=UPSTREAM / "data/Amazon")
    p.add_argument("--category", default="Industrial_and_Scientific")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, default=None)
    p.add_argument("--max-len", type=int, default=512)  # cutoff_len
    defaults = FitConfig()
    p.add_argument("--micro-batch-size", type=int, default=defaults.micro_batch_size)
    p.add_argument("--grad-accum", type=int, default=defaults.grad_accum)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--max-steps", type=int, default=None, help="cap (smoke / timing runs)")
    p.add_argument("--tiny", action="store_true", help="2-layer random model (dry run)")
    p.add_argument("--limit", type=int, default=None, help="first N train + valid examples")
    return p.parse_args()


def git_commit(path: Path, stamp: str) -> str:
    """Short commit of the repo at `path`; without a .git, the content of the file `stamp`."""
    out = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    if out.returncode == 0:
        return out.stdout.strip()
    stamp_file = path / stamp
    return stamp_file.read_text().strip()[:7] if stamp_file.exists() else "unknown"


def load_model(args: argparse.Namespace, dtype: torch.dtype) -> tuple[Any, Any]:
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.base_model)
    if args.tiny:
        config = transformers.AutoConfig.from_pretrained(args.base_model)
        config.update(TINY)
        config.layer_types = config.layer_types[: config.num_hidden_layers]  # else reload fails
        model = transformers.AutoModelForCausalLM.from_config(config, dtype=dtype)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    return model, tokenizer


def valid_examples(csv: Path, tokenizer: Any, max_len: int) -> list[Example]:
    """Task 1 on the valid CSV (upstream's val_data = SidSFTDataset(eval_file), sft.py:209)."""
    rows = pd.read_csv(csv, usecols=["history_item_sid", "item_sid"])
    return [
        build_example(ast.literal_eval(history), target, tokenizer, max_len)
        for history, target in zip(rows["history_item_sid"], rows["item_sid"], strict=True)
    ]


def main() -> None:
    args = parse_args()
    report_dir = args.report_dir or args.output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)  # upstream's set_seed (sft.py:117); only the tiny init uses it
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16  # upstream loads bf16 and trains in pure bf16 (sft.py:135-137)

    model, tokenizer = load_model(args, dtype)
    index_json = args.data_dir / f"index/{args.category}.index.json"
    n_old = prepare_for_sft(model, tokenizer, load_sid_tokens(index_json))
    model.to(device)

    data_file = DATA_FILE.format(category=args.category)
    tasks = load_tasks(
        args.data_dir / "train" / data_file,
        index_json,
        args.data_dir / f"index/{args.category}.item.json",
        tokenizer,
        args.max_len,
    )
    train = [ex for task in tasks for ex in task]
    valid = valid_examples(args.data_dir / "valid" / data_file, tokenizer, args.max_len)
    if args.limit is not None:
        train, valid = train[: args.limit], valid[: args.limit]

    config = FitConfig(
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    per_epoch = steps_per_epoch(len(train), config.micro_batch_size, config.grad_accum)
    total = config.max_steps or config.epochs * per_epoch
    eval_every = math.ceil(config.eval_fraction * total)
    print(
        f"train {len(train)} ({' + '.join(str(len(t)) for t in tasks)}), valid {len(valid)}, "
        f"{per_epoch} steps/epoch, {total} steps, eval every {eval_every}, "
        f"device {device}, vocab {n_old} -> {len(tokenizer)}",
        flush=True,
    )

    rows_path = report_dir / "rows.jsonl"
    start = time.perf_counter()
    with rows_path.open("w") as log:

        def on_row(row: dict[str, float]) -> None:
            row = {**row, "elapsed_s": round(time.perf_counter() - start, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if "eval_loss" in row:
                print(f"step {row['step']}: eval_loss {row['eval_loss']:.4f}", flush=True)
            elif row["step"] <= 5 or row["step"] % 10 == 0:
                print(
                    f"step {row['step']}/{total} epoch {row['epoch']}: loss {row['loss']:.4f} "
                    f"grad_norm {row['grad_norm']:.3f} lr {row['lr']:.2e} "
                    f"({row['elapsed_s']:.0f} s)",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows = fit(model, train, valid, tokenizer.pad_token_id, config, args.output_dir, on_row)
    wall = time.perf_counter() - start
    tokenizer.save_pretrained(args.output_dir)

    evals = [r for r in rows if "eval_loss" in r]
    steps = [r for r in rows if "loss" in r]
    best = min(evals, key=lambda r: r["eval_loss"]) if evals else None
    report = {
        "command": " ".join([sys.executable, *sys.argv]),
        "commit": git_commit(ROOT, "LAB_COMMIT"),
        "upstream_commit": git_commit(UPSTREAM, "FORK_COMMIT"),
        "base_model": args.base_model,
        "tiny": args.tiny,
        "config": dataclasses.asdict(config),
        "max_len": args.max_len,
        "dtype": str(dtype),
        "n_train": len(train),
        "n_train_per_task": [len(t) for t in tasks],
        "n_valid": len(valid),
        "steps_per_epoch": per_epoch,
        "steps_done": len(steps),
        "steps_planned": total,
        "early_stopped": len(steps) < total,
        "best_step": best["step"] if best else None,
        "best_eval_loss": best["eval_loss"] if best else None,
        "last_train_loss": steps[-1]["loss"] if steps else None,
        "wall_time_s": round(wall, 1),
        "s_per_step": round(wall / max(1, len(steps)), 2),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else platform.machine(),
        "peak_vram_gib": (
            round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None
        ),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
