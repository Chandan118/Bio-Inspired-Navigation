#!/usr/bin/env python3
"""Evaluate the protocol gates and decide whether the next phase may start.

The protocol (PROTOCOL.md section 5) fixes the rule:

    KEEP a component if its mean gain over the preceding simpler variant is at
    least 0.5 AP AND larger than twice the standard error (0.26 AP at 3 seeds).
    DROP it if the gain is within one standard error or is negative.

Gate C sits between Phase B and Phase C.  Phase B produces the baselines;
the best OFSW variant from Phase B (haar_static / haar_image) is compared
against the strongest simple baseline.  Phase C is only worth its GPU time
if that comparison is at least +0.5 AP.  This script applies the rule so the
decision is never made by hand.

It exits 0 to continue, 1 to stop, so it can gate a shell pipeline.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/gate.py --gate C

Why the inline bootstrap below
-----------------------------
    Running ``python3 ofsw/gate.py`` puts ``<root>/ofsw`` on ``sys.path``, NOT
    ``<root>``.  So the very first ``from ofsw.env import ...`` failed with
    ``ModuleNotFoundError: No module named 'ofsw'`` - and it failed for
    EVERY command the protocol documents.  The project root is therefore put
    on ``sys.path`` explicitly, before any ``ofsw.*`` import.  This works in
    both invocation styles (``python3 ofsw/gate.py`` and
    ``python3 -m ofsw.gate``) and needs no environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The run registry.  ``ofsw.paths`` decides between the offload target and
# the local disk, and repairs a stale symlink.
from ofsw.paths import resolve_runs_dir  # noqa: E402

# The fixed epoch count and early-stopping patience from PROTOCOL.md
# section 2.  They are needed here to recognise a finished run.
from ofsw.run_queue import (  # noqa: E402
    EPOCHS,
    PATIENCE,
    _early_stopped,
    _run_epoch_budget,
    _run_patience,
    completed_epochs,
)

RUNS = resolve_runs_dir(verbose=False)

SEED_RE = re.compile(r"_s(\d+)$")
COL_M = "metrics/mAP50-95(B)"
COL_M50 = "metrics/mAP50(B)"

MIN_GAIN = 0.005  # 0.5 AP expressed as mAP50-95
TWO_SE_3_SEEDS = 0.0026  # 2 x 0.13 AP standard error at 3 seeds


def _run_is_complete(run_dir: Path) -> bool:
    """True if the run directory holds a FINISHED run.

    A run directory that exists is not a finished run.  ``haar_static``
    was interrupted at epochs 74, 72 and 64, and ``haar_image`` was killed
    after one epoch; both leave a ``results.csv`` behind.  Counting those
    as seeds is exactly the defect section 9.1 of PROTOCOL.md describes:
    the gate decided on a half-finished Phase B and reported a STOP that
    was really a comparison against an unfinished variant.

    A run counts as finished when it has the manifest that ``train.py``
    writes only after a clean exit, or - for the legacy runs that predate
    the manifest - when it ran the full epoch count or stopped early by
    the patience rule.

    The epoch count and the patience are the RUN'S OWN, not the
    protocol's.  The AI-TOD extension trains for 250 epochs with
    ``patience=0``, so such a run is only finished at 250 epochs.  The old
    code used the protocol's 100 epochs, so a D4 run still training at
    epoch 150 was counted as a finished seed - which is the defect
    section 9.1 of PROTOCOL.md describes, one phase later.
    """
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return False
    try:
        lines = csv_path.read_text().strip().splitlines()
    except OSError:
        return False
    if len(lines) < 2:
        return False
    if (run_dir / "manifest.json").exists():
        return True
    # The epoch count is the highest epoch NUMBER in the CSV, not the number
    # of rows: a run that was interrupted and then resumed has gaps in the
    # middle of the CSV, and counting rows would under-count it.
    budget = _run_epoch_budget(run_dir)
    patience = _run_patience(run_dir)
    if completed_epochs(csv_path) >= (budget if budget else EPOCHS):
        return True
    if patience is not None and patience <= 0:
        # No early stopping was in force: the run always completes its
        # whole budget, so it has not finished.
        return False
    return _early_stopped(csv_path, patience if patience is not None else PATIENCE)


def best_of_run(run_dir: Path) -> float | None:
    """Best mAP50-95 over the whole run (single, no-opinion number per seed).

    The re-measured number from ``ofsw.eval_all`` is preferred, because it
    was produced with the shared evaluator (conf=0.001, iou=0.6) that the
    protocol mandates, while the training runs used iou=0.7.  Mixing the
    two in a single gate decision would compare numbers that were not
    measured the same way.

    The ``results.csv`` value is used when the run has not been
    re-measured yet.

    The source is recorded alongside the value by :func:`gather`, so the
    gate can REFUSE to compare numbers that came from different
    evaluators.  The preference order above is right, but a preference is
    not a guarantee: a missing ``results/eval`` file silently demotes a
    run to the old evaluator, and a gate that then compares an
    iou=0.6 number against an iou=0.7 number is comparing two different
    measurements.
    """
    remeasured = ROOT / "results" / "eval" / f"{run_dir.name}.json"
    if remeasured.exists():
        try:
            return float(json.loads(remeasured.read_text())["map50_95"])
        except (OSError, ValueError, KeyError):
            pass

    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return None
    import csv as _csv

    with open(csv_path) as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        return None
    return max(float(r[COL_M]) for r in rows)


def measured_with(run_dir: Path) -> str:
    """Which evaluator produced the number the gate will use for this run.

    ``"eval"`` is the shared evaluator (conf=0.001, iou=0.6) - the one the
    protocol mandates.  ``"csv"`` is the training-time number, which was
    produced with Ultralytics' default iou=0.7.

    The two are NOT the same measurement.  On the runs that have both,
    the shared evaluator reads consistently HIGHER (for example
    ``p2_s0``: 0.2538 from the CSV against 0.2552 re-measured), so
    mixing them biases the comparison in a direction that depends on
    which runs happened to be re-measured - i.e. it is not even a
    consistent bias, it is a confound.
    """
    remeasured = ROOT / "results" / "eval" / f"{run_dir.name}.json"
    if remeasured.exists():
        try:
            json.loads(remeasured.read_text())
            return "eval"
        except (OSError, ValueError, KeyError):
            pass
    return "csv"


def gather(variant: str) -> list[float]:
    """Best mAP50-95 for every **completed** seed of ``variant``.

    Only finished runs are counted.  See :func:`_run_is_complete` for why
    an interrupted run must not be treated as a seed.
    """
    out = []
    for d in sorted(RUNS.glob(f"{variant}_s*")):
        if not _run_is_complete(d):
            continue
        v = best_of_run(d)
        if v is not None:
            out.append(v)
    return out


def gather_incomplete(variant: str) -> list[str]:
    """Names of the run directories of ``variant`` that are not finished."""
    out = []
    for d in sorted(RUNS.glob(f"{variant}_s*")):
        if not _run_is_complete(d):
            out.append(d.name)
    return out


def phase_b_complete(required: tuple[str, ...], seeds: int = 3) -> bool:
    """True when every Phase B variant has all of its seeds finished.

    The gate must not decide on a partial Phase B.  ``haar_none`` finishes
    before ``haar_static`` and ``haar_image``, and the gated variants are
    exactly the ones the gate is comparing, so deciding early would compare
    an unfinished variant against a finished baseline.
    """
    for v in required:
        if len(gather(v)) < seeds:
            return False
    return True


def mean_se(values: list[float]) -> tuple[float, float, float]:
    """Mean, standard deviation and standard error of the mean."""
    m = float(np.mean(values))
    if len(values) < 2:
        return m, 0.0, 0.0
    sd = float(np.std(values, ddof=1))
    return m, sd, sd / np.sqrt(len(values))


def describe(name: str, values: list[float]) -> str:
    m, sd, se = mean_se(values)
    return f"{name:<18} n={len(values)}  mAP50-95 = {m:.4f} ± {sd:.4f} (se {se:.4f})"


def gate_c() -> int:
    """Phase B gate: is any OFSW variant at least +0.5 AP over the best baseline?"""
    # The variants the gate compares.  ``haarpar_*`` are the PARALLEL
    # construction (the pretrained convolution is kept and a
    # zero-initialised Haar branch is added next to it); they are included
    # because they are the construction the plan asks to try first.
    baselines = {v: gather(v) for v in ("baseline_stock", "p2")}
    ofsw = {v: gather(v) for v in ("haar_none", "haar_static", "haar_image",
                                   "haarpar_none", "haarpar_static",
                                   "haarpar_image")}

    # Decide only on a COMPLETE Phase B.  haar_none finishes before
    # haar_static / haar_image, and those are precisely the variants the gate
    # compares, so an early decision would compare an unfinished variant
    # against a finished baseline and could wrongly stop the pipeline.
    #
    # The parallel variants are OPTIONAL for the gate: the gate must not
    # wait for an experiment that has not been queued yet.  They are
    # included in the comparison only when they are complete.
    required = ("baseline_stock", "p2", "haar_none", "haar_static", "haar_image")
    if not phase_b_complete(required):
        missing = [v for v in required if len(gather(v)) < 3]
        print(f"[gate C] waiting: Phase B incomplete, missing seeds for "
              f"{', '.join(missing)}")
        # Say which runs are unfinished, so the message names the actual
        # blocker instead of just the variant.
        for v in missing:
            for name in gather_incomplete(v):
                print(f"           {name}: not finished")
        return 2

    baselines = {k: v for k, v in baselines.items() if v}
    ofsw = {k: v for k, v in ofsw.items() if v}
    if not baselines or not ofsw:
        print("[gate C] waiting: Phase B baselines not complete yet")
        return 2

    # Every number in ONE decision must come from the SAME evaluator.
    #
    # The shared evaluator (conf=0.001, iou=0.6) and the training-time
    # evaluator (Ultralytics' default iou=0.7) do not produce the same
    # number for the same checkpoint.  On the runs measured with both, the
    # shared evaluator reads consistently higher, so a gate that mixed the
    # two would be comparing measurements of two different things - and
    # because the mixing depends on which runs happened to have been
    # re-measured, the bias is not even consistent across comparisons.
    #
    # The gate USED to do exactly this: ``best_of_run`` silently preferred
    # the re-measured number and fell back to the CSV, so a single missing
    # ``results/eval/<run>.json`` was enough to make one seed of one
    # variant incomparable with the rest.  The fallback is still useful
    # for a run that has not been re-measured yet, but the DECISION must
    # not mix the two, so the check is explicit and fails loudly.
    sources: dict[str, set[str]] = {}
    for v in list(baselines) + list(ofsw):
        for d in sorted(RUNS.glob(f"{v}_s*")):
            if not _run_is_complete(d):
                continue
            sources.setdefault(v, set()).add(measured_with(d))
    mixed = {v: s for v, s in sources.items() if len(s) > 1}
    csv_only = {v for v, s in sources.items() if s == {"csv"}}
    if mixed:
        print("[gate C] REFUSING TO DECIDE: the runs below were measured "
              "with more than one evaluator, so their numbers are not "
              "comparable.")
        for v, s in sorted(mixed.items()):
            print(f"           {v}: {sorted(s)}")
        print("           Re-measure every seed with the shared evaluator "
              "(ofsw/eval_all.py) and re-run the gate.")
        return 3
    if csv_only:
        # Not an error: every run of these variants is on the training
        # evaluator, so the comparison is internally consistent.  It is
        # still worth saying, because the protocol's headline number is
        # the shared evaluator and these will differ from it.
        print("[gate C] note: these variants are on the training-time "
              "evaluator (iou=0.7), not the shared evaluator (iou=0.6). "
              "The comparison below is internally consistent, but the "
              "absolute numbers will shift once they are re-measured:")
        for v in sorted(csv_only):
            print(f"           {v}")
        print()

    print("[gate C] baselines")
    for k, v in baselines.items():
        print("    " + describe(k, v))
    print("[gate C] OFSW variants")
    for k, v in ofsw.items():
        print("    " + describe(k, v))

    best_base_name = max(baselines, key=lambda k: mean_se(baselines[k])[0])
    best_ofsw_name = max(ofsw, key=lambda k: mean_se(ofsw[k])[0])
    base_mean = mean_se(baselines[best_base_name])[0]
    ofsw_mean = mean_se(ofsw[best_ofsw_name])[0]
    gain = ofsw_mean - base_mean

    print()
    print(f"  strongest baseline : {best_base_name}  ({base_mean:.4f})")
    print(f"  best OFSW variant  : {best_ofsw_name}  ({ofsw_mean:.4f})")
    print(f"  gain               : {gain * 100:+.2f} AP")
    print(f"  threshold          : {MIN_GAIN * 100:+.2f} AP and > 2*se"
          f" ({TWO_SE_3_SEEDS * 100:.2f} AP at 3 seeds)")

    if gain >= MIN_GAIN and gain > TWO_SE_3_SEEDS:
        print(f"\n[gate C] PASS -> Phase C may start")
        return 0
    if gain < 0:
        print(f"\n[gate C] STOP -> the OFSW modules are behind the baseline; "
              f"Phase C would not be justified.")
        return 1
    print(f"\n[gate C] HOLD -> gain is positive but below 0.5 AP. Let the "
          f"remaining Phase B seeds finish before deciding.")
    return 2


GATES = {"C": gate_c}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, choices=list(GATES))
    args = ap.parse_args()
    rc = GATES[args.gate]()
    # 0 continue, 1 stop, 2 not-ready (treated as "wait", not as a failure)
    return rc


if __name__ == "__main__":
    sys.exit(main())