#!/usr/bin/env python3
"""Archive the pre-J2 records of the Step 2 comparison arms.

WHY THIS EXISTS
---------------
    The Phase J2 queue puts every arm of the Step 2 comparison on one
    uniform 100-epoch schedule.  A run that has FINISHED cannot be
    continued - Ultralytics' ``final_eval`` calls ``strip_optimizer`` on
    ``last.pt``, which sets ``epoch = -1`` and nulls the optimizer state -
    so the queue's completion test deletes the run directory and retrains
    it from scratch.

    The queue's own archive hook (``ofsw/archive_aitod_100ep``) is
    hardcoded for the AI-TOD runs: it writes to ``results/aitod_100ep``,
    it only accepts a run that reached its FULL epoch budget, and it
    rejects a run whose recorded budget is not 100 epochs.  Every run in
    this archive is EARLY-STOPPED - which is exactly why it is being
    retrained - so the AI-TOD archive would refuse all of them and the
    evidence would be lost with the directories.

    So the pre-J2 records are archived here instead, into
    ``results/phaseJ_pre_j2/``.  It used to mirror
    ``results/aitod_pat30_pre_d4/``, which was the archive of the AI-TOD
    runs that Phase D4 retrained for the same reason; that archive has
    since been deleted along with the other superseded pre-J2 record sets
    (see the deletion note in PROTOCOL.md), so this script now stands on
    its own.  It recreates its output directory when it runs, so nothing
    depends on an archive that is already on disk.

WHAT IS ARCHIVED
----------------
    For each run: the training curve (``results.csv``), the run's own
    record of its budget and patience (``manifest.json``, ``args.yaml``),
    and the re-measured metrics (``results/eval/<run>.json``) if the
    shared evaluator has already measured it.

WHAT IS NOT ARCHIVED
--------------------
    The weights.  They are large, and the point of the archive is to keep
    the RECORD of what each run measured - the curve and the numbers -
    not the parameters.  The retrained run supersedes the weights.

Usage:
    python3 ofsw/archive_phaseJ_pre_j2.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "phaseJ_pre_j2"

# The arms that Phase J2 retrains.  Every one of them is early-stopped
# under the protocol's patience=30, except where noted.
#
# The competitor arms come first, then OUR arms - because our arms are
# in the queue for the same reason and the archive should make that
# symmetry obvious to anyone reading it.
NAMES = [
    "weyl_falh_s0", "weyl_falh_s1", "weyl_falh_s2",
    "coswa_wdr_s0", "coswa_wdr_s1", "coswa_wdr_s2",
    "baseline_stock_s1",
    "haarpar_static_s0", "haarpar_static_s4",
]


def _completed_epochs(csv_path: Path) -> int:
    """The highest epoch NUMBER in the curve (not the number of rows)."""
    try:
        lines = csv_path.read_text().strip().splitlines()
    except OSError:
        return 0
    best = 0
    for line in lines[1:]:
        try:
            best = max(best, int(float(line.split(",")[0])))
        except (ValueError, IndexError):
            continue
    return best


def _curve_stats(csv_path: Path) -> dict:
    """The summary of a training curve, for the archive's index."""
    import csv as _csv

    try:
        rows = list(_csv.DictReader(csv_path.open()))
    except (OSError, KeyError):
        return {}
    if not rows:
        return {}
    key = None
    for h in rows[0]:
        if "mAP50-95" in h:
            key = h
            break
    if key is None:
        return {}
    vals = []
    for r in rows:
        try:
            vals.append(float(r[key]))
        except (KeyError, TypeError, ValueError):
            continue
    if not vals:
        return {}
    best = max(vals)
    # The slope over the last 30 epochs it actually ran, in mAP50-95 per
    # 30 epochs.  This is the PROTOCOL.md 7.4.2 measure: it is what says
    # whether a run was cut while still climbing (positive) or after it
    # had already turned over (negative).  The window is the last 30
    # epochs the run DID run, so it is shorter for a run cut early.
    win = vals[-30:]
    slope30 = ((win[-1] - win[0]) / (len(win) - 1) * 30) if len(win) > 1 else 0.0
    return {
        "epochs_run": len(vals),
        "best_mAP50_95": best,
        "best_epoch": vals.index(best) + 1,
        "final_mAP50_95": vals[-1],
        "slope_per_30_epochs_last_30": slope30,
    }


def _content_changed(src: Path, dst: Path) -> bool:
    """True if the archived copy differs from its source.

    Compared BY CONTENT, not by mtime: ``shutil.copy2`` preserves the
    source's mtime, so a re-archive of an unchanged run is
    indistinguishable from a re-archive of a changed one on timestamps
    alone - and the whole point of the timestamp is to say whether the
    archived measurement moved.
    """
    if not dst.exists():
        return True
    if not src.exists():
        return False
    try:
        return src.read_bytes() != dst.read_bytes()
    except OSError:
        return True


def _prev_index_entry(index_path: Path, name: str) -> dict | None:
    """The previous INDEX entry for ``name``, or None."""
    if not index_path.exists():
        return None
    try:
        prev = json.loads(index_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    entry = prev.get(name) if isinstance(prev, dict) else None
    return entry if isinstance(entry, dict) else None


def _measured_at(src_csv: Path, fallback: str) -> str:
    """When the archived measurement was last measured.

    Taken from the source run's own ``results.csv`` mtime - which is when
    the training wrote the last epoch - falling back to the previous
    archive stamp and then to the wall clock.  Using the measurement's
    own time rather than the archiving time is what makes the stamp
    meaningful: it says when the NUMBER was produced.
    """
    try:
        if src_csv.exists():
            return __import__("time").strftime(
                "%Y-%m-%d %H:%M:%S", __import__("time").localtime(
                    src_csv.stat().st_mtime))
    except OSError:
        pass
    if fallback:
        return fallback
    return __import__("time").strftime("%Y-%m-%d %H:%M:%S")


def _write_index(index_path: Path, index: dict) -> None:
    """Write INDEX.json, but only if its content actually changed.

    Rewriting an identical file still changes its mtime, which shows up
    as a dirty working tree.  Comparing the text first keeps a no-op
    re-archive a true no-op.
    """
    text = json.dumps(index, indent=2)
    try:
        if index_path.exists() and index_path.read_text() == text:
            return
    except OSError:
        pass
    index_path.write_text(text)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    for name in NAMES:
        run_dir = RUNS / name
        if not run_dir.exists():
            print(f"[archive-J2] {name}: no run directory, skipped")
            continue
        src_csv = run_dir / "results.csv"
        if src_csv.exists():
            shutil.copy2(src_csv, OUT / f"{name}.results.csv")
            stats = _curve_stats(src_csv)
            print(f"[archive-J2] {name}/results.csv -> "
                  f"{OUT / f'{name}.results.csv'} ({stats.get('epochs_run', '?')} epochs)")
        else:
            stats = {}
            print(f"[archive-J2] {name}: no results.csv")
        for extra in ("manifest.json", "args.yaml"):
            src = run_dir / extra
            if src.exists():
                shutil.copy2(src, OUT / f"{name}.{extra}")
        # The re-measured metrics, if the shared evaluator has done this run.
        measured = ROOT / "results" / "eval" / f"{name}.json"
        if measured.exists():
            shutil.copy2(measured, OUT / f"{name}.eval.json")
            try:
                d = json.loads(measured.read_text())
                stats["measured_map50_95"] = d.get("map50_95")
            except (OSError, json.JSONDecodeError):
                pass
        # The archive is IDEMPOTENT.  ``archived_at`` used to be the wall
        # clock at the moment of archiving, which meant that re-running the
        # archiver - including the protocol check suite, which exercises
        # it - rewrote the timestamp and dirtied the working tree every
        # time.  That makes "git status is clean" useless as a signal:
        # a dirty tree no longer means the results changed.
        #
        # The timestamp now records WHEN THE ARCHIVED CONTENT WAS LAST
        # MEASURED, not when the archive file was rewritten, and it is
        # only updated when the content behind it actually changed.  The
        # archived files themselves are compared by content, so copying an
        # unchanged file does not move the timestamp either.
        content_changed = _content_changed(src_csv, OUT / f"{name}.results.csv")
        prev = _prev_index_entry(OUT / "INDEX.json", name)
        prev_at = str((prev or {}).get("archived_at", ""))
        measured_at = _measured_at(src_csv, prev_at)
        if content_changed or not prev_at:
            stats["archived_at"] = measured_at
        else:
            stats["archived_at"] = prev_at
        index[name] = stats

    _write_index(OUT / "INDEX.json", index)
    print(f"[archive-J2] wrote {OUT / 'INDEX.json'} ({len(index)} runs)")
    print(f"[archive-J2] archive: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
