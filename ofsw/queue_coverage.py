#!/usr/bin/env python3
"""Which declared jobs have no evaluation record?

WHY THIS EXISTS
---------------
    A queue file is a **declaration of intent**.  It says what was
    planned; it does not say what ran.  On 2026-12-08 the cross-check
    that this script performs found six jobs that had been declared for
    more than a month and had never trained at all, because the
    tile-mix ``data.yaml`` had a malformed ``names`` field and every one
    of them died before its first epoch.  The queue logged them as
    ``FAIL(1)`` and moved on, and the only symptom was a verdict whose
    ``method_gflops`` was ``null`` - which reads like a cost-matching
    problem and was actually a missing measurement.

    So the check is now a standing one: **every job declared in a queue
    file must have an evaluation record.**  See ``PROTOCOL.md`` 10.75
    and 10.76.

THE THREE STATES IT DISTINGUISHES
----------------------------------
    * **no run directory** - the job never started;
    * **a run directory, no ``results.csv``** - the job started and died
      (this is how the six AI-TOD arms were found);
    * **a ``results.csv`` short of the declared epochs** - the job was
      interrupted, or is still running.

    The three call for different responses, so they are reported
    separately rather than as one number.

Usage::

    python3 ofsw/queue_coverage.py
    python3 ofsw/queue_coverage.py --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUES = ROOT / "ofsw"
EVAL_SUMMARY = ROOT / "results" / "eval" / "summary.json"


def _declared_jobs() -> list[tuple[str, str, int, int | None]]:
    """Every job in every queue file: (queue, variant, seed, epochs)."""
    out = []
    for q in sorted(QUEUES.glob("queue_*.txt")):
        if q.name.endswith(".lock"):
            continue
        try:
            lines = q.read_text().split("\n")
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            variant = parts[0]
            if not parts[1].lstrip("-").isdigit():
                continue
            seed = int(parts[1])
            epochs = None
            if len(parts) > 3 and parts[3].isdigit():
                epochs = int(parts[3])
            out.append((q.name, variant, seed, epochs))
    return out


def _evaluated_runs() -> set[str]:
    if not EVAL_SUMMARY.exists():
        return set()
    try:
        summary = json.loads(EVAL_SUMMARY.read_text())
    except Exception:
        return set()
    return {rec["run"] for rec in summary if rec.get("run")}


# ---------------------------------------------------------------- #
# The Phase R AI-TOD arms are measured, but not through the eval
# summary: their numbers live in the R4 inference artifacts.
#
# `results/eval/summary.json` is the record of `ofsw.eval_all`, and the
# six `tilemix*aitod` arms were never in it.  They WERE trained (250
# epochs each) and then measured by `ofsw/phaseR_r2`, whose output is
# `results/phaseR_r4_aitod_{method,control}.json`.  Judging them by the
# eval summary alone therefore reported six finished arms as
# "incomplete", with "250/250 epochs" printed beside the label - which
# is the confusing part: the label said one thing and the count said
# the other.
#
# So an arm also counts as measured when the Phase R artifact that
# consumed its checkpoint exists and names it.  Nothing is loosened:
# the artifact has to exist, and the run has to be named inside it.
# ---------------------------------------------------------------- #
PHASE_R_ARTIFACTS = [
    ROOT / "results" / "phaseR_r4_aitod_method.json",
    ROOT / "results" / "phaseR_r4_aitod_control.json",
]


def _measured_by_phase_r() -> set[str]:
    """Runs named inside a Phase R measurement artifact that exists."""
    out: set[str] = set()
    for path in PHASE_R_ARTIFACTS:
        if not path.exists():
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        run = rec.get("run")
        if run:
            out.add(run)
    return out


def _epochs_done(variant: str, seed: int) -> int | None:
    """The epochs actually recorded for an arm, or None if no run dir."""
    csv = ROOT / "runs" / f"{variant}_s{seed}" / "results.csv"
    if not csv.exists():
        run_dir = ROOT / "runs" / f"{variant}_s{seed}"
        if run_dir.is_dir():
            return 0
        return None
    try:
        with csv.open() as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return 0


def build() -> dict:
    evaluated = _evaluated_runs() | _measured_by_phase_r()

    #
    # The same arm is often declared in SEVERAL queue files - the AI-TOD
    # tile-mix arms are in ``queue_phaseR_r4_aitod.txt``,
    # ``queue_remaining_g12.txt`` and ``queue_all_gpu2.txt`` - because
    # the project re-declared the outstanding work in each new queue.
    # Counting the arm once per queue file made the gap look three
    # times bigger than it is, and made the report read as three
    # separate failures rather than one.  The arms are therefore
    # DEDUPLICATED, and the queue files that declare each one are
    # listed together, because the fact that three queues each knew
    # about the gap is itself worth seeing.
    #
    by_arm: dict[str, dict] = {}
    for queue, variant, seed, epochs in _declared_jobs():
        run = f"{variant}_s{seed}"
        row = by_arm.setdefault(run, {
            "run": run, "queues": [], "epochs_declared": epochs})
        row["queues"].append(queue)
        if epochs is not None:
            row["epochs_declared"] = epochs

    never_started, died, incomplete, unmeasured, complete = [], [], [], [], []

    for run, row in by_arm.items():
        if run in evaluated:
            complete.append(row)
            continue
        variant, _, seed_s = run.rpartition("_s")
        n = _epochs_done(variant, int(seed_s))
        row["epochs_done"] = n
        if n is None:
            never_started.append(row)
        elif n == 0:
            died.append(row)
        elif row.get("epochs_declared") and n >= row["epochs_declared"]:
            # The run reached every epoch the queue declared, so it is
            # not "short of the declared epochs" - it is trained but
            # unmeasured, and calling that "incomplete" printed
            # "250/250 epochs" beside an "INCOMPLETE" label.  It is
            # split out so the label and the count agree.
            unmeasured.append(row)
        else:
            incomplete.append(row)

    for group in (never_started, died, incomplete, unmeasured, complete):
        group.sort(key=lambda r: r["run"])

    return {
        "declared_arms": len(by_arm),
        "declared_entries": len(_declared_jobs()),
        "complete": complete,
        "never_started": never_started,
        "started_but_no_results": died,
        "incomplete": incomplete,
        "trained_but_unmeasured": unmeasured,
        "not_evaluated_total": (len(never_started) + len(died)
                                + len(incomplete) + len(unmeasured)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args()

    rep = build()
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0

    print(f"[queue-coverage] {rep['declared_arms']} distinct arms declared "
          f"({rep['declared_entries']} queue entries)")
    print(f"    with an evaluation record: {len(rep['complete'])}")
    print(f"    never started:              {len(rep['never_started'])}")
    print(f"    started but no results.csv: "
          f"{len(rep['started_but_no_results'])}")
    print(f"    incomplete (short of the declared epochs): "
          f"{len(rep['incomplete'])}")
    print(f"    trained but unmeasured:     "
          f"{len(rep['trained_but_unmeasured'])}")

    for group, label in (
            (rep["never_started"], "NEVER STARTED"),
            (rep["started_but_no_results"], "DIED BEFORE ANY EPOCH"),
            (rep["incomplete"], "INCOMPLETE"),
            (rep["trained_but_unmeasured"], "TRAINED BUT UNMEASURED")):
        if not group:
            continue
        print(f"\n  {label}:")
        for row in group:
            extra = ""
            if "epochs_done" in row and row.get("epochs_declared"):
                extra = (f"  ({row['epochs_done']}/"
                         f"{row['epochs_declared']} epochs)")
            print(f"    {row['run']:<34}{extra}")
            print(f"        declared in: {', '.join(row['queues'])}")

    if rep["not_evaluated_total"]:
        print("\n  Each of these is a declared arm with no measurement.  "
              "See PROTOCOL.md 10.75 and 10.76.")
        return 1
    print("\n  Every declared arm has an evaluation record.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
