#!/usr/bin/env python3
"""Rebuild ``results.csv`` for finished runs from the training logs.

Why this exists
---------------
The run registry was offloaded to a NAS, and the NAS then went stale: the
NTFS volume was left "exclusively opened" by a dead FUSE mount, so every
path under ``/media/xcy/nas`` answered ``Transport endpoint is not
connected``.  The ``runs/`` symlink pointed into that dead mount, so the
``results.csv`` of every completed run became unreadable.

The numbers themselves are not lost.  Ultralytics writes a validation
summary line to the log after every epoch, and that line carries exactly
the four metrics the tables need:

    all        548      38759      0.519      0.409      0.421      0.254
    Images  Instances     Box(P)      R      mAP50  mAP50-95

So the per-epoch history can be recovered from the log and written back
into a proper ``results.csv``, which is what ``gate.py``,
``make_tables.py`` and ``collect_results.py`` read.

The recovered file is a RECONSTRUCTION, not the original.  It is written to
a separate directory by default, so it can be inspected and compared before
it is trusted.  Two things are known to be lost:

* the ``time`` column (wall-clock per epoch), so the "wall time" column in
  the tables cannot be recovered - only the number of epochs;
* the exact float formatting of the original, and the header row's column
  order beyond the metrics that matter.

What IS reproduced exactly: the epoch index, mAP50, mAP50-95, precision and
recall for every epoch, which is what every decision rule in PROTOCOL.md
section 5 is computed from.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 ofsw/recover_from_logs.py \\
        --logs logs --out runs_recovered

    # inspect, then promote
    PYTHONPATH=/dev/shm/pylibs python3 ofsw/recover_from_logs.py \\
        --logs logs --out runs_recovered --promote
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/recover_from_logs.py`` puts ``<root>/ofsw`` on ``sys.path``
# and NOT ``<root>``, so the ``ofsw.paths`` import inside ``main()`` failed
# with ``ModuleNotFoundError: No module named 'ofsw'``.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The validation summary line Ultralytics prints after every epoch.
#
#   all        548      38759      0.519      0.409      0.421      0.254
#
# The "all" row is the only one that carries the aggregate metrics.  The
# per-class rows that precede it have a different shape (a class name in
# the first column, and the class name is not a number), so the leading
# "all" is what anchors the match.
VAL_RE = re.compile(
    r"^\s*all\s+(\d+)\s+(\d+)\s+"
    r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$"
)

# The header of a stock Ultralytics results.csv, minus the leading
# whitespace.  The trainer appends to this file every epoch, and the
# columns are the same for every variant.
CSV_HEADER = [
    "epoch",
    "time",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
    "lr/0",
    "lr/1",
    "lr/2",
]


def parse_log(path: Path) -> list[dict]:
    """Extract one metrics record per epoch from a training log.

    A subtlety that matters: Ultralytics validates the FINAL ``best.pt``
    once more after training ends, and that final validation block prints
    its own "all" summary line.  So a 100-epoch run produces **101** "all"
    lines in its log, while its ``results.csv`` has exactly 100 rows.

    Taking every "all" line verbatim therefore appends a spurious 101st row
    whose numbers are the *re-validated best checkpoint*, not the last
    epoch.  Two things break because of that extra row:

    * the reconstructed run has one epoch more than it really had, so the
      early-stopping signature (``last_epoch - best_epoch >= patience``)
      is computed against the wrong last epoch and a cleanly
      early-stopped run is reported as unfinished;
    * the reconstructed run never matches the 100-row count of the
      original, so it can never be compared against the original.

    The last "all" line is therefore dropped, and the reason is the
    ``Validating .../best.pt`` marker that Ultralytics prints just before
    it.  If that marker is absent the last line is kept, because in that
    case there is no final re-validation to remove.
    """
    rows: list[dict] = []
    # The line number of the last "Validating <...>/best.pt" marker, if any.
    final_validation_line: int | None = None
    with open(path, "rb") as f:
        for lineno, raw in enumerate(f):
            # The log is a mix of UTF-8 and ANSI escape sequences; decode
            # leniently and strip the escapes before matching.
            line = raw.decode("utf-8", errors="replace")
            line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
            if "Validating" in line and "best.pt" in line:
                final_validation_line = lineno
                continue
            m = VAL_RE.match(line)
            if not m:
                continue
            _images, _instances, prec, rec, m50, m = m.groups()
            rows.append({
                "metrics/precision(B)": prec,
                "metrics/recall(B)": rec,
                "metrics/mAP50(B)": m50,
                "metrics/mAP50-95(B)": m,
            })
    # Drop the final re-validation row, if the log has one.
    if final_validation_line is not None and rows:
        rows = rows[:-1]
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write the recovered rows in the stock Ultralytics results.csv shape.

    The loss and learning-rate columns are left empty.  They are not used
    by any decision rule, and inventing them would be worse than admitting
    they are unknown.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for i, r in enumerate(rows):
            # Ultralytics counts epochs from 1.
            w.writerow([
                i + 1,
                "",            # time - not recoverable from the log
                "", "", "",    # train losses
                r["metrics/precision(B)"],
                r["metrics/recall(B)"],
                r["metrics/mAP50(B)"],
                r["metrics/mAP50-95(B)"],
                "", "", "",    # val losses
                "", "", "",    # learning rates
            ])


def run_name_for(log_path: Path) -> str:
    """The run name a log belongs to: the file stem."""
    return log_path.stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(ROOT / "logs"),
                    help="directory holding the per-run training logs")
    ap.add_argument("--out", default=str(ROOT / "runs_recovered"),
                    help="directory to write the reconstructed runs into")
    ap.add_argument("--promote", action="store_true",
                    help="move the reconstructed runs into the live registry")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite a reconstructed run that already exists")
    args = ap.parse_args()

    logs = Path(args.logs)
    out = Path(args.out)
    if not logs.is_dir():
        print(f"[recover] no log directory at {logs}", flush=True)
        return 1

    written = []
    for log_path in sorted(logs.glob("*.log")):
        name = run_name_for(log_path)
        rows = parse_log(log_path)
        if not rows:
            print(f"[recover] {name}: no metrics in the log, skipped", flush=True)
            continue
        dest = out / name
        csv_path = dest / "results.csv"
        if csv_path.exists() and not args.overwrite:
            # Already reconstructed in a previous pass.  It is still a
            # candidate for promotion, so it is remembered rather than
            # silently dropped.
            written.append(name)
            print(f"[recover] {name}: already recovered, reusing it", flush=True)
            continue
        write_csv(csv_path, rows)
        best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        written.append(name)
        print(f"[recover] {name}: {len(rows)} epochs, "
              f"best mAP50={best['metrics/mAP50(B)']} "
              f"mAP50-95={best['metrics/mAP50-95(B)']}", flush=True)

    if not written:
        print("[recover] nothing to recover", flush=True)
        return 0

    if not args.promote:
        print(f"[recover] {len(written)} runs written to {out}. "
              f"Inspect them, then re-run with --promote to publish them.",
              flush=True)
        return 0

    # Promote: move the reconstructed runs into the live registry.  A run
    # that already exists there is never overwritten - the live copy is
    # the authoritative one, and the reconstruction is the fallback.
    from ofsw.paths import ensure_runs_dir
    registry = ensure_runs_dir()
    published = 0
    for name in written:
        src = out / name
        dst = registry / name
        if dst.exists():
            print(f"[recover] {name}: already in the registry, kept the live copy",
                  flush=True)
            continue
        src.rename(dst)
        published += 1
    print(f"[recover] published {published} runs into {registry}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
