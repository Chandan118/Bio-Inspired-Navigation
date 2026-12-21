"""Cumulative training time across resumes.

Why this exists
---------------
    Ultralytics writes the ``time`` column of ``results.csv`` as::

        time = time.time() - self.train_time_start

    and ``train_time_start`` is reset to ``time.time()`` in
    ``BaseTrainer._setup_train`` on every process start.  So a run that
    was interrupted at epoch 60 and resumed wrote a ``time`` column that
    restarted from 0.  The compute table then reported roughly 40 % of the
    real cost for that run, and any "hours per variant" comparison was
    meaningless.

    ``ofsw.train`` now offsets ``train_time_start`` on a resume, so new
    runs write a genuinely cumulative column.  But the runs that already
    exist have the broken column, and they still have to be reported
    correctly.

Recovering the true total from a CSV
-----------------------------------

    The ``time`` column of a resumed run is piecewise: it rises within a
    session and drops at the session boundary.  The true total is
    therefore the sum over the *monotonic segments* of the maximum of each
    segment.

    This handles both cases correctly:

    * A legacy (broken) CSV: ``... 5225, 155`` - two segments, maxima
      5225 and 155, total 5380 s.  Correct.
    * A fixed CSV: ``... 5225, 5380`` - the resume offset was added, so
      the column never drops, one segment, maximum 5380 s.  Correct.

    A single session is one segment, so the common case is unchanged.
"""

from __future__ import annotations

import csv
from pathlib import Path


def cumulative_seconds(csv_path) -> float:
    """The total wall-clock seconds spent on a run, across all resumes.

    Returns 0.0 when the file does not exist, has no ``time`` column, or
    cannot be parsed.  No number is invented in those cases.
    """
    path = Path(csv_path)
    if not path.exists():
        return 0.0
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, ValueError):
        return 0.0
    return cumulative_seconds_from_rows(rows)


def cumulative_seconds_from_rows(rows) -> float:
    """The total wall-clock seconds implied by a list of ``results.csv`` rows."""
    if not rows:
        return 0.0

    total = 0.0
    segment_max = 0.0
    previous = None

    for row in rows:
        raw = row.get("time")
        if raw in (None, ""):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value < 0:
            continue

        # A drop means the clock restarted: a new session began here.
        if previous is not None and value < previous:
            total += segment_max
            segment_max = value
        else:
            segment_max = max(segment_max, value)
        previous = value

    total += segment_max
    return total


def cumulative_hours(csv_path) -> float:
    """The total wall-clock hours spent on a run, across all resumes."""
    return cumulative_seconds(csv_path) / 3600.0
