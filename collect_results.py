#!/usr/bin/env python3
"""
Collect run results into a mean/std table (Execution Plan, sections 5.1 and 13).

Reads every ``runs/*/results.csv`` produced by ``train_yolo12.py`` and prints,
per variant (run-name prefix before the ``_s<seed>`` suffix):

    runs, epochs, mAP50 mean +/- std, mAP50-95 mean +/- std

Nothing is typed by hand; the numbers come straight from the run logs.

Usage:
    PYTHONPATH=/dev/shm/pylibs python3 collect_results.py [runs_dir]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# The run registry.  ``ofsw.paths`` decides between the offload target and
# the local disk, and repairs a stale symlink.
sys.path.insert(0, str(ROOT))
from ofsw.paths import resolve_runs_dir  # noqa: E402

RUNS = resolve_runs_dir(verbose=False)

# Column names in Ultralytics' results.csv (after the epoch column).
COL_P = "metrics/precision(B)"
COL_R = "metrics/recall(B)"
COL_M50 = "metrics/mAP50(B)"
COL_M = "metrics/mAP50-95(B)"

SEED_RE = re.compile(r"_s(\d+)$")

# Pipeline sanity checks, not experiments.  ``overfit`` and ``overfit_noaug``
# are trained on a 64-image split to prove the loop can memorise a small set;
# their mAP is a property of that split, not of the model, so they must not
# be reported alongside the real VisDrone results.
SANITY_RUNS = {"overfit", "overfit_noaug"}

# The fixed epoch count and early-stopping patience from PROTOCOL.md
# section 2.  They are needed to tell a finished run from an interrupted
# one.
EPOCHS = 100
PATIENCE = 30


def read_run(run_dir: Path):
    """Read a run's metrics and say whether it is COMPLETE.

    An interrupted run keeps its ``results.csv``.  Averaging it together
    with the finished runs would understate the variant and make the
    comparison against the baseline meaningless - the number would be
    dominated by how far the training happened to get, not by the
    architecture.

    A run is complete when ``train.py`` wrote its manifest (which it only
    does after a clean exit), or - for the legacy runs that predate the
    manifest - when it ran the full epoch count or stopped early by the
    patience rule.
    """
    import csv

    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    # Best epoch by fitness (mAP50-95), which is what ultralytics keeps as best.pt.
    best = max(rows, key=lambda r: float(r[COL_M]))
    last = rows[-1]
    epochs = int(float(last["epoch"]))
    complete = ((run_dir / "manifest.json").exists()
                or epochs >= EPOCHS
                or _early_stopped_rows(rows))
    return {
        "epochs": epochs,
        "complete": complete,
        "map50": float(best[COL_M50]),
        "map": float(best[COL_M]),
        "precision": float(best[COL_P]),
        "recall": float(best[COL_R]),
        "best_epoch": int(float(best["epoch"])),
        "time_h": _wall_time_h(last),
    }


def _early_stopped_rows(rows) -> bool:
    """True if the run stopped early by the patience rule.

    Ultralytics stops when ``epoch - best_epoch >= patience``, where
    ``best_epoch`` is the epoch with the best fitness
    (``0.1 * mAP50 + 0.9 * mAP50-95``).  Such a run is COMPLETE - it just
    ran fewer epochs.
    """
    best_fitness = None
    best_epoch = None
    for r in rows:
        try:
            fitness = (0.1 * float(r[COL_M50]) + 0.9 * float(r[COL_M]))
            epoch = int(float(r["epoch"]))
        except (KeyError, TypeError, ValueError):
            return False
        if best_fitness is None or fitness > best_fitness:
            best_fitness, best_epoch = fitness, epoch
    if best_epoch is None:
        return False
    return (int(float(rows[-1]["epoch"])) - best_epoch) >= PATIENCE


def _wall_time_h(row: dict) -> float:
    """Wall-clock hours for a run, or 0.0 when it is unknown.

    A reconstructed ``results.csv`` (see ``ofsw.recover_from_logs``) has an
    empty ``time`` column, because the wall clock is not in the training
    log.  The old code did ``float(last.get("time", 0.0))``, which only
    tolerates a MISSING column - an EMPTY one raises, and the table
    generator died on it.  A missing wall time is reported as 0.0 rather
    than as a crash.
    """
    try:
        return float(row.get("time") or 0.0) / 3600.0
    except (TypeError, ValueError):
        return 0.0


def main() -> int:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS
    variants: dict[str, list] = {}
    pending: dict[str, list] = {}

    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        run_name = run_dir.name
        data = read_run(run_dir)
        if data is None:
            continue
        variant = SEED_RE.sub("", run_name)
        if variant in SANITY_RUNS:
            continue
        # The aggregate table uses the COMPLETE runs only.  An unfinished
        # run is listed separately, so nothing is silently dropped.
        if data["complete"]:
            variants.setdefault(variant, []).append((run_name, data))
        else:
            pending.setdefault(variant, []).append((run_name, data))

    if not variants:
        print(f"no completed results.csv found under {runs_dir}")
        return 1

    print(f"{'variant':<34}{'n':>3}{'mAP50':>18}{'mAP50-95':>18}{'epochs':>8}{'h/run':>8}")
    print("-" * 89)
    for variant, runs in sorted(variants.items()):
        m50 = np.array([d["map50"] for _, d in runs])
        m = np.array([d["map"] for _, d in runs])
        s50 = f"{m50.mean():.4f} +/- {m50.std(ddof=1):.4f}" if len(m50) > 1 else f"{m50.mean():.4f}"
        sm = f"{m.mean():.4f} +/- {m.std(ddof=1):.4f}" if len(m) > 1 else f"{m.mean():.4f}"
        ep = max(d["epochs"] for _, d in runs)
        hr = np.mean([d["time_h"] for _, d in runs])
        print(f"{variant:<34}{len(runs):>3}{s50:>18}{sm:>18}{ep:>8}{hr:>8.2f}")
        for name, d in sorted(runs):
            print(f"    {name:<44}mAP50={d['map50']:.4f}  mAP50-95={d['map']:.4f}  "
                  f"P={d['precision']:.4f} R={d['recall']:.4f}  "
                  f"best_epoch={d['best_epoch']}  {d['time_h']:.2f}h")

    if pending:
        print()
        print("unfinished runs (not included in the means above):")
        for variant, runs in sorted(pending.items()):
            for name, d in sorted(runs):
                print(f"    {name:<44}stopped at epoch {d['epochs']}, "
                      f"mAP50-95={d['map']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
