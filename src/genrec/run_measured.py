"""Run an unchanged upstream script and record wall time + peak VRAM.

Usage (from the upstream directory):
    python ../../src/genrec/run_measured.py --out meta.json -- evaluate.py --base_model ...

The target script runs in this process via runpy (as __main__), so torch.cuda's peak counters
cover it. The upstream file is never modified.
"""

from __future__ import annotations

import argparse
import json
import platform
import runpy
import sys
import time
from pathlib import Path
from typing import Any


def _cuda_stats() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch": None}
    stats: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        gib = 1024**3
        stats |= {
            "gpu": torch.cuda.get_device_name(0),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / gib, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(0) / gib, 3),
        }
    return stats


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    split = argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args(argv[:split])
    script, *script_args = argv[split + 1 :]

    meta: dict[str, Any] = {
        "script": script,
        "args": script_args,
        "python": platform.python_version(),
    }
    sys.argv = [script, *script_args]
    # Like `python script.py`: the script dir goes first on sys.path (evaluate.py imports data.py).
    sys.path[0] = str(Path(script).resolve().parent)
    t0 = time.perf_counter()
    status = "ok"
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:  # fire may call sys.exit
        status = f"exit {exc.code}"
    except BaseException as exc:
        status = f"error {type(exc).__name__}: {exc}"
        raise
    finally:
        meta |= {"status": status, "wall_s": round(time.perf_counter() - t0, 1), **_cuda_stats()}
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(json.dumps(meta, indent=2))
        print(f"[run_measured] {json.dumps(meta)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
