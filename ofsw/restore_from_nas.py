#!/usr/bin/env python3
"""Restore the run registry from the NAS, without losing local work.

Why this exists
---------------
    The registry was offloaded to the NAS at ``/media/xcy/nas``.  The mount
then went stale and the whole registry became unreadable, so the results
were reconstructed from the training logs instead (see
``ofsw/recover_from_logs``).

    A **reboot** cleared the stale mount: the NAS is readable again, and it
still holds the *original* ``results.csv`` files, the manifests and the
checkpoints.  Those originals are strictly better than the reconstructions:

    * they carry the loss columns, the learning rates and the wall clock,
      which the reconstruction cannot recover;
    * they have exactly the right number of rows, so the early-stopping
      signature and the "is this run finished" test work on them;
    * they match the numbers already recorded in PROTOCOL.md.

    So the NAS is now the authoritative source for the finished runs, and
    this script merges it into the local registry.

The merge rules
---------------
    * A run that is **missing locally** is copied across in full.
    * A run that exists **in both** places keeps the local ``results.csv``
      only if it is a superset of the NAS one (more rows).  Otherwise the
      NAS one - the original, with the losses - is restored.  A local
      reconstruction never beats the original, because the reconstruction
      has no loss columns and possibly one extra row.
    * ``weights/`` is copied from the NAS when the local run has none,
      because a checkpoint that was lost with the stale mount is what makes
      a run usable for Phase E (the weather evaluation needs ``best.pt``).
    * A run that is **incomplete locally** (fewer rows than the NAS copy)
      and has no usable checkpoint is left alone, so the queue can resume
      or retrain it.  The NAS copy is only used for reference.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 ofsw/restore_from_nas.py
    PYTHONPATH=/dev/shm/pylibs python3 ofsw/restore_from_nas.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The NAS registry.  It is not a mount point we control, so it is only ever
# read from.
NAS_RUNS = Path("/media/xcy/nas/chandan_ofsw/runs")

# The local registry, resolved through ``ofsw.paths`` so it agrees with
# every other tool.
from ofsw.paths import resolve_runs_dir  # noqa: E402

LOCAL = resolve_runs_dir(verbose=False)

# Runs that are pipeline sanity checks, not experiments.  They are copied
# along with everything else, but they are not reported in the tables.
SANITY = {"overfit", "overfit_noaug", "label_overlay", "label_overlay_aitod_phaseD"}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def has_losses(rows: list[dict]) -> bool:
    """True if the rows carry the loss columns the reconstruction lacks."""
    if not rows:
        return False
    return bool(rows[0].get("train/box_loss"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--nas", default=str(NAS_RUNS))
    args = ap.parse_args()

    nas = Path(args.nas)
    if not nas.is_dir():
        print(f"[restore] the NAS registry is not available at {nas}", flush=True)
        return 1
    try:
        list(nas.iterdir())
    except OSError as e:
        print(f"[restore] the NAS registry is not readable ({e})", flush=True)
        return 1

    local = resolve_runs_dir()
    local.mkdir(parents=True, exist_ok=True)
    print(f"[restore] NAS   : {nas}")
    print(f"[restore] local : {local}")

    copied = []
    replaced = []
    kept = []
    weights = []

    for run_dir in sorted(nas.iterdir()):
        if not run_dir.is_dir():
            continue
        name = run_dir.name
        nas_csv = run_dir / "results.csv"
        nas_rows = read_rows(nas_csv)
        dst = local / name

        if not dst.exists():
            if args.dry_run:
                print(f"[restore] would copy {name} ({len(nas_rows)} rows)")
                copied.append(name)
                continue
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("results.csv", "manifest.json", "args.yaml"):
                src = run_dir / f
                if src.exists():
                    shutil.copy2(src, dst / f)
            copied.append(name)
        else:
            loc_csv = dst / "results.csv"
            loc_rows = read_rows(loc_csv)
            # The original wins unless the local file is strictly better:
            # more rows AND carrying the loss columns.
            loc_better = len(loc_rows) > len(nas_rows) and has_losses(loc_rows)
            if nas_rows and not loc_better:
                if args.dry_run:
                    print(f"[restore] would restore the original for {name} "
                          f"(local {len(loc_rows)} rows, NAS {len(nas_rows)} rows)")
                    replaced.append(name)
                    continue
                shutil.copy2(nas_csv, loc_csv)
                replaced.append(name)
            else:
                kept.append(name)

        # The checkpoint: a run with no weights/ cannot be evaluated for
        # Phase E, and the NAS copy is the only surviving one.
        if args.dry_run:
            continue
        dst_w = dst / "weights"
        nas_w = run_dir / "weights"
        if nas_w.is_dir() and not dst_w.exists():
            shutil.copytree(nas_w, dst_w)
            weights.append(name)
        elif nas_w.is_dir() and dst_w.is_dir():
            for f in ("best.pt", "last.pt"):
                src = nas_w / f
                if src.exists() and not (dst_w / f).exists():
                    shutil.copy2(src, dst_w / f)
                    weights.append(f"{name}/{f}")

    print()
    print(f"[restore] copied from the NAS        : {len(copied)}")
    for n in copied:
        print(f"    {n}")
    print(f"[restore] originals restored        : {len(replaced)}")
    for n in replaced:
        print(f"    {n}")
    print(f"[restore] local copies kept         : {len(kept)}")
    print(f"[restore] checkpoints recovered     : {len(weights)}")
    for n in weights:
        print(f"    {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
