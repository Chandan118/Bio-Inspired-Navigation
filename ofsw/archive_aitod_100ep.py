#!/usr/bin/env python3
"""Archive the AI-TOD 100-epoch records before the runs are retrained.

Why this exists
---------------
    The AI-TOD runs were still improving when the 100-epoch protocol ran
    out (best epoch 95, 96 and 100 for the three seeds), so they were
    under-trained.  The fix is to retrain them for 250 epochs.

    But a run that has FINISHED cannot be continued: Ultralytics'
    ``final_eval`` calls ``strip_optimizer`` on ``last.pt`` at the end of
    training, which sets ``epoch = -1`` and nulls the optimizer state.
    There is nothing to resume from, so the run directory has to be
    removed and the run retrained from scratch.

    The 100-epoch record is still worth keeping - it is the measurement
    that established that 100 epochs is not enough - so it is copied to
    ``results/aitod_100ep/`` first.

Usage::

    python3 ofsw/archive_aitod_100ep.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.paths import resolve_runs_dir  # noqa: E402

ROOT = _ROOT
RUNS = resolve_runs_dir(verbose=False)
OUT = ROOT / "results" / "aitod_100ep"

# The AI-TOD runs of Phase D.
AITOD_RUNS = [
    "stockaitod_s0", "stockaitod_s1", "stockaitod_s2",
    "p2aitod_s0", "p2aitod_s1", "p2aitod_s2",
    "haar_noneaitod_s0", "haar_noneaitod_s1", "haar_noneaitod_s2",
]

# Whether an existing archive file may be overwritten.  Off by default:
# the archive is the ORIGINAL 100-epoch record and must not be clobbered
# by a later queue run.  See :func:`archive`.
FORCE = False

# The protocol's epoch count for the runs this archive holds.  A run that
# did not reach it is not a 100-epoch record and is not archived.
EPOCHS = 100


def _completed_epochs(csv_path: Path) -> int:
    """The highest epoch number in a results.csv, or 0 if unreadable.

    The highest epoch NUMBER, not the number of rows: an interrupted run
    that was resumed has gaps in the middle of the CSV.  See
    ``ofsw.run_queue.completed_epochs``, which does the same thing.
    """
    import csv as _csv

    try:
        with open(csv_path) as f:
            rows = list(_csv.DictReader(f))
    except OSError:
        return 0
    best = 0
    for r in rows:
        try:
            epoch = int(float(r["epoch"]))
        except (KeyError, TypeError, ValueError):
            return 0
        best = max(best, epoch)
    return best


def _epoch_budget(run_dir: Path) -> int | None:
    """Return the epoch budget the run was TRAINED with, or None.

    The budget is the run's own record of how long it was supposed to
    train: ``manifest.json`` (written after a clean exit) or
    ``args.yaml`` (written by Ultralytics at the start of the run).

    The archive holds the 100-epoch records, so a run trained for 250
    epochs must not enter it even though it has more than 100 epochs of
    history.  The epoch COUNT alone cannot tell the two apart, so the
    budget is what the archive checks.
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            epochs = data.get("epochs")
            if isinstance(epochs, int) and epochs > 0:
                return epochs
        except (OSError, ValueError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            import yaml

            data = yaml.safe_load(args_yaml.read_text())
            epochs = data.get("epochs")
            if isinstance(epochs, int) and epochs > 0:
                return epochs
        except (OSError, ValueError, Exception):
            pass

    return None


def archive(names: list[str]) -> None:
    """Copy the named runs' records into the archive, WITHOUT overwriting.

    The archive must be written ONCE, from the original 100-epoch runs.
    It is the evidence that those runs existed and what they measured.

    The old code copied unconditionally, and ``ofsw.run_queue`` calls
    ``archive()`` on EVERY queue start - not just the AI-TOD one.  So the
    first Phase B2 queue run overwrote the archive with whatever the
    AI-TOD directories happened to contain at that moment, and the
    archive silently degraded from "the 100-epoch records" to "a copy of
    the current state of the AI-TOD directories".  It already happened:
    ``results/aitod_100ep/p2aitod_s1.csv`` holds 14 epochs and
    ``haar_noneaitod_s0.csv`` holds 30, because those are the epoch counts
    of the CRASHED runs, not of the completed 100-epoch ones.

    So an existing archived file is never overwritten.  A file that is
    already there is the original record; the copy is skipped and the
    skip is reported, so the loss is visible in the log rather than
    silent.

    ``--force`` is available for the case where the archive genuinely
    has to be rebuilt, and it is not the default: the default behaviour
    of the pipeline must be the safe one.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    skipped: list[str] = []
    incomplete: list[str] = []
    for name in names:
        run_dir = RUNS / name
        if not run_dir.exists():
            continue
        csv_src = run_dir / "results.csv"
        if csv_src.exists():
            # Only a COMPLETE run may enter the archive.
            #
            # The archive is the evidence that "the 100-epoch AI-TOD runs
            # existed and what they measured".  A run that was killed
            # halfway through measures nothing of the sort: the archive
            # held ``p2aitod_s1.csv`` with 14 epochs and
            # ``haar_noneaitod_s0.csv`` with 30, because those runs had
            # crashed and the archive copied whatever was in the directory.
            #
            # Those files are then read as "the 100-epoch AI-TOD record",
            # which is how a crashed run ends up presented as evidence.
            epochs = _completed_epochs(csv_src)
            if epochs < EPOCHS:
                incomplete.append(f"{name} ({epochs}/{EPOCHS} epochs)")
                continue
            # The archive is the 100-epoch record, so only a run that was
            # TRAINED with a 100-epoch budget may enter it.  A 250-epoch
            # AI-TOD extension run also has at least 100 epochs, so the
            # epoch-count test alone would let it in - and the archive
            # would then hold a 250-epoch curve under the name "the
            # 100-epoch record", which is exactly the kind of
            # mislabelled evidence the archive exists to prevent.
            #
            # The run's own budget is read from its manifest/args.yaml.
            # A run whose budget cannot be determined is accepted, since
            # the legacy 100-epoch runs predate both files.
            budget = _epoch_budget(run_dir)
            if budget is not None and budget != EPOCHS:
                skipped.append(f"{name}.csv (budget {budget}, not {EPOCHS})")
                continue
            dest = OUT / f"{name}.csv"
            if dest.exists() and not FORCE:
                skipped.append(dest.name)
            else:
                shutil.copy2(csv_src, dest)
                print(f"[archive] {name}/results.csv -> {dest}")
        for extra in ("manifest.json", "args.yaml"):
            src = run_dir / extra
            dest = OUT / f"{name}.{extra}"
            if src.exists():
                if dest.exists() and not FORCE:
                    skipped.append(dest.name)
                    continue
                shutil.copy2(src, dest)
        # The re-measured metrics, if they exist.
        measured = ROOT / "results" / "eval" / f"{name}.json"
        dest = OUT / f"{name}.json"
        if measured.exists():
            if dest.exists() and not FORCE:
                skipped.append(dest.name)
                continue
            shutil.copy2(measured, dest)
            print(f"[archive] {name}.json -> {dest}")
    if skipped:
        print(f"[archive] kept {len(skipped)} existing archive file(s) "
              f"(the archive is written once, not overwritten): "
              f"{', '.join(skipped[:8])}"
              f"{' ...' if len(skipped) > 8 else ''}")
    if incomplete:
        # Not an error: the archive is meant to hold the finished runs, and
        # an unfinished run has no 100-epoch record to keep.  It is
        # reported so that the gap is visible rather than silent.
        print(f"[archive] skipped {len(incomplete)} incomplete run(s) - "
              f"they are not 100-epoch records: {', '.join(incomplete)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=AITOD_RUNS)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing archive files (off by default: "
                         "the archive is the original record and must not be "
                         "clobbered by a later queue run)")
    args = ap.parse_args()
    global FORCE
    FORCE = args.force
    archive(args.runs)
    print(f"[archive] done -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
