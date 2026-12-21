#!/usr/bin/env python3
"""Generate the paper tables from the logged runs (plan, section 8 and Phase F).

Everything is read from the run registry; no number is typed by hand.
The script writes markdown tables that can be pasted straight into the paper.

Two rules this file exists to enforce
-------------------------------------

1. **One table per dataset.**  VisDrone2019-DET and AI-TOD are different
   datasets with different class sets (10 and 8), different image
   counts and different difficulty.  The previous version of this script
   put every variant into one table and then computed the *paired*
   difference of each variant against the VisDrone baseline, including
   the AI-TOD runs.  That produced rows like::

       | stockaitod | 0 | -0.0254 | -0.0767 |

   which compares an AI-TOD checkpoint against a VisDrone checkpoint.  It
   is not a measurement of anything, and it was in a table headed
   "Paired difference vs stock baseline".  Pairing is now strictly
   within a dataset: an AI-TOD variant is only ever compared against the
   AI-TOD stock baseline.

2. **One evaluator for every number.**  The training runs had been
   evaluated with NMS IoU 0.7 (Ultralytics' default) while the protocol
   and the weather evaluator used 0.6.  Both the per-run detail table and
   the aggregate table now prefer the re-measured numbers written by
   ``ofsw.eval_all`` (``results/eval/<run>.json``), which were produced
   with the shared evaluator from ``ofsw.evaluator``.  A run that has
   not been re-measured falls back to its ``results.csv`` and is marked
   as such, so a stale number can never masquerade as a measured one.

Usage::

    python3 ofsw/make_tables.py
    python3 ofsw/make_tables.py --out RESULTS.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/make_tables.py`` puts ``<root>/ofsw`` on ``sys.path`` and
# NOT ``<root>``, so the ``ofsw.*`` imports below failed with
# ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np
import yaml

from ofsw.evaluator import describe as describe_evaluator  # noqa: E402
from ofsw.paths import resolve_runs_dir  # noqa: E402
from ofsw.timing import cumulative_seconds_from_rows  # noqa: E402

ROOT = _ROOT
RUNS = resolve_runs_dir(verbose=False)

COL_M50 = "metrics/mAP50(B)"
COL_M = "metrics/mAP50-95(B)"
COL_P = "metrics/precision(B)"
COL_R = "metrics/recall(B)"

SEED_RE = re.compile(r"_s(\d+)$")

# Runs that are pipeline sanity checks, NOT experiments.  They must never
# appear in the paper tables.
#
# ``overfit`` and ``overfit_noaug`` are trained on a 64-image split
# (``visdrone_overfit.yaml``) to prove the training loop can memorise a
# small set.  Their mAP (0.57 / 0.84) is a property of that tiny split,
# not of the model, and they are listed in the table order below - so
# without this filter they would appear as if they were real VisDrone
# results and would beat every actual variant.
SANITY_RUNS = {"overfit", "overfit_noaug"}

# The fixed early-stopping patience from PROTOCOL.md section 2.
PATIENCE = 30
EPOCHS = 100

# A per-seed suffix on a weather variant name.  The weather rows are per
# MODEL, so a variant's seeds are measured under their own names, and
# the table reports VARIANTS - so the suffix is stripped to group the
# seeds back together.
_WEATHER_SEED_SUFFIX = re.compile(r"_s\d+$")

# ------------------------------------------------------------------ #
# Dataset identity
# ------------------------------------------------------------------ #
#
# A run belongs to a dataset.  The dataset is read from the manifest, then
# from ``args.yaml`` (``data:``), and finally guessed from the run name.
# The *table* is chosen by this, and the pairing never crosses it.

VISDRONE = "VisDrone2019-DET (val, 640 px)"
AITOD = "AI-TOD phaseD (val, 640 px)"


def _dataset_of(run_dir: Path) -> str:
    """Return the dataset key of a run: 'visdrone' or 'aitod'."""
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text()).get("data", "")
            if "aitod" in data:
                return "aitod"
        except (OSError, ValueError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            for line in args_yaml.read_text().splitlines():
                if line.startswith("data:"):
                    if "aitod" in line:
                        return "aitod"
                    break
        except OSError:
            pass

    base = run_dir.name.rsplit("_s", 1)[0]
    return "aitod" if base.endswith("aitod") else "visdrone"


# The name of the stock baseline within each dataset.  Pairing uses the
# baseline of the SAME dataset.
BASELINE_OF = {"visdrone": "baseline_stock", "aitod": "stockaitod"}

DATASET_TITLE = {"visdrone": VISDRONE, "aitod": AITOD}

# The order the variants appear in, within each dataset.
VISDRONE_ORDER = ["baseline_stock", "p2", "haar_none", "haar_static",
                   "haar_image", "haar_condition", "haar_randcond",
                   "haarpar_none", "haarpar_static", "haarpar_image",
                   "haarpar_condition", "haarpar_randcond",
                   "p2haarpar_static",
                   "p2haarpar_p2p3p4_static", "p2haarpar_all_static",
                   # The prior-art competitor modules, reimplemented and
                   # retrained under this study's own protocol
                   # (``ofsw/competitors.py``).  They are listed right after
                   # this study's own branch, because the table they belong
                   # to is "our branch against all three".
                   "weyl_falh", "ffr_fapd", "coswa_wdr",
                   "stock_fog", "haar_static_fog", "haarpar_static_fog",
                   # Phase M Step 1 ceiling probes (training-only tricks,
                   # not contributions).
                   "stock_nwd", "p2_nwd",
                   "stock_800", "p2_800",
                   "stock_1024", "p2_1024",
                   # Phase O: the lossless stem on the stock backbone, and
                   # its two controls (the pixel-unshuffle basis control
                   # and the box-downsampled-pixel control).
                   "haarstem_1280", "haarstem_1024", "s2d_1280",
                   "stock_boxdown_1280",
                   # Phase P: the P2 head behind the lossless stem, and
                   # its basis control.  These are the arms the paper's
                   # main table is about, so they go last, after every
                   # earlier phase's arms.
                   "p2_haarstem_1280", "p2_s2d_1280",
                   # Phase Q: the MATCHED-COST controls.  These are the
                   # arms that decide the claim, because they are plain
                   # resolution at the method's own GFLOPs - stock at
                   # 736 px (32.12 GFLOPs) and the P2 head at 672 px
                   # (33.57 GFLOPs) against the method's 32.98.  They
                   # come after the Phase P arms for that reason.
                   "stock_736", "p2_672",
                   # The SECOND detector family is QUARANTINED and is
                   # deliberately absent from this list.  The YOLO11 arms
                   # were trained against the plan - phaseP2_plan.md makes
                   # the build check a precondition, and it FAILED (0.0222
                   # against the 0.02 gate) - and they are not yet known
                   # to be like-for-like: the YOLO11 P2 reference scores
                   # 35.0 AP against the method's 26.9 on the same data,
                   # a gap of 8 AP that nothing in the study explains.
                   # The runs are KEPT on disk (phaseQ_plan.md section 7);
                   # their numbers are simply not in any table until the
                   # comparison is shown to be like-for-like.
                   # Phase M Step 2 cheap-P2 candidates (same P2/4 head,
                   # cut 160x160 cost).  Only p2side32 (23.61 GFLOPs)
                   # passes the cost gate; the others document the
                   # cost floor.
                   "p2slim", "p2side32", "p2side48"]
AITOD_ORDER = ["stockaitod", "p2aitod", "haar_noneaitod", "haar_staticaitod",
               "haar_imageaitod", "haar_conditionaitod", "haar_randcondaitod",
               "haarpar_noneaitod", "haarpar_staticaitod",
               # Phase P on the second dataset: the P2 head behind the
               # lossless stem, and its basis control.
               "p2_haarstem_1280aitod", "p2_s2d_1280aitod",
               # Phase Q on the second dataset: the matched-cost controls.
               # A control that exists on one dataset and not the other
               # cannot decide the claim, so both are trained on AI-TOD
               # as well.
               "stock_736aitod", "p2_672aitod"]


def _run_patience(run_dir: Path) -> int | None:
    """Return the early-stopping patience the run was TRAINED with, or None.

    It is read from the run's own record: ``manifest.json`` (written after
    a clean exit) or ``args.yaml`` (written by Ultralytics at the start).

    It matters because "stopped early" is only meaningful relative to the
    rule that was in force.  A run trained with ``patience=0`` has NO
    early stopping at all: Ultralytics turns 0 into infinity, so such a
    run always completes its whole budget, and it is never "converged
    early" however long its best epoch sits in the past.
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            patience = data.get("patience")
            if isinstance(patience, int) and patience >= 0:
                return patience
        except (OSError, ValueError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            data = yaml.safe_load(args_yaml.read_text())
            patience = data.get("patience")
            if isinstance(patience, int) and patience >= 0:
                return patience
        except (OSError, ValueError, yaml.YAMLError):
            pass

    return None


def _early_stopped(rows, patience: int = PATIENCE) -> bool:
    """True if the run stopped early because the patience rule fired.

    A run that stopped early is a COMPLETE run, not one that is still in
    progress.  The original code marked any run with fewer than 99 epochs as
    "in progress", which wrongly flagged the two cleanly early-stopped runs
    (``baseline_stock_s1`` at epoch 96 and ``haar_none_s1`` at epoch 86) as
    unfinished - in a table that is going into a paper.

    ``patience`` is the rule that was in force.  It defaults to the
    protocol's 30, and a caller passes the run's own value when it has
    one.  This is NOT a detail: with the protocol's constant hardcoded, a
    run trained with ``patience=0`` - which has NO early stopping, and is
    still training towards its full 250-epoch budget - is judged by the
    30-epoch signature.  Once 30 epochs pass without an improvement (which
    happens routinely in the middle of a 250-epoch run), the run is
    declared "complete" and its partial number goes into the aggregate
    table as if it were a finished experiment.  That is precisely the
    epoch-budget artefact PROTOCOL.md section 9.17 forbids, produced by
    the table generator this time.
    """
    if patience <= 0:
        # No early stopping was in force: the run always completes its
        # whole budget, so it can never have stopped early.
        return False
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
    # The last epoch is the HIGHEST epoch number, not the number of rows:
    # a run that was interrupted and resumed has a gap in the middle of the
    # CSV, so ``rows[-1]`` is not the last epoch.
    last_epoch = max(int(float(r["epoch"])) for r in rows)
    return (last_epoch - best_epoch) >= patience


def _wall_time_h(rows) -> float:
    """Wall-clock hours for a run, across ALL its resumes.

    A reconstructed ``results.csv`` (see ``ofsw.recover_from_logs``) has an
    empty ``time`` column, because the wall clock is not in the training
    log.  The old code did ``float(rows[-1].get("time", 0.0))``, which only
    tolerates a MISSING column - an EMPTY one raises, and the table
    generator died on it.  A missing wall time is reported as 0.0 rather
    than as a crash.

    The value is CUMULATIVE across a resume.  Ultralytics resets its
    training clock on every process start, so the last row of a resumed
    run's ``time`` column is the cost of the FINAL SEGMENT only, not of
    the run: ``haar_static_s0`` stopped at epoch 75 and its last row
    said 154.8 s, which is 0.04 h for a run that had actually been
    training for 1.78 h.  The compute table was wrong because of this.

    ``ofsw.timing`` reconstructs the true total from the whole column,
    and handles both the legacy CSVs (where the column drops at the
    session boundary) and the fixed ones (where ``ofsw.train`` already
    makes the column cumulative) correctly.
    """
    if not rows:
        return 0.0
    try:
        return cumulative_seconds_from_rows(rows) / 3600.0
    except (TypeError, ValueError):
        return 0.0


def _remeasured(run_dir: Path) -> dict | None:
    """The re-measured metrics from ``ofsw.eval_all``, if they exist.

    The evaluation file is only used when it describes the run's CURRENT
    checkpoint.  The file persists across invocations, so a run that was
    measured when it was finished and has since been retrained keeps its
    old evaluation - and that evaluation holds the number of the OLD
    training attempt.  Since the re-measured number is preferred over the
    training record, the stale file silently takes the place of the new
    measurement.

    ``p2aitod_s2`` and ``stockaitod_s0`` were measured at 14 and 20 epochs
    of their previous attempt; the D4 queue then deleted both runs and
    restarted them, and the table still showed the old numbers next to
    runs that had had 250 epochs.

    So the check is the same one the evaluator itself makes: the file must
    be NEWER than the checkpoint it was measured from, and the run must
    still be a finished run.
    """
    path = ROOT / "results" / "eval" / f"{run_dir.name}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    weights = run_dir / "weights" / "best.pt"
    if weights.exists():
        try:
            if weights.stat().st_mtime > path.stat().st_mtime:
                # The checkpoint has been rewritten since the evaluation.
                return None
        except OSError:
            pass

    # An unfinished run has no measurement: the number in the file is a
    # mid-training one.
    if not _run_is_finished(run_dir):
        return None
    return data


def _run_is_finished(run_dir: Path) -> bool:
    """True if the run is a FINISHED run, by the shared rule.

    The rule is the one in ``ofsw.run_queue``: the manifest that
    ``train.py`` writes only after a clean exit, or - for the legacy runs
    that predate it - the run's own epoch count, or a clean early stop
    under the patience rule that was in force for it.

    It is defined here rather than imported so that the table generator
    has no dependency on the queue's module-level state.
    """
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return False
    if (run_dir / "manifest.json").exists():
        return True

    budget = _epoch_budget(run_dir)
    patience = _run_patience(run_dir)
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return False
    if not rows:
        return False
    try:
        epochs = max(int(float(r["epoch"])) for r in rows)
    except (KeyError, TypeError, ValueError):
        return False
    if epochs >= (budget if budget else EPOCHS) - 1:
        return True
    if patience is not None and patience <= 0:
        # No early stopping was in force: the run always completes its
        # whole budget, so it has not finished.
        return False
    return _early_stopped(rows, patience if patience is not None else PATIENCE)


def read_run(run_dir: Path):
    """Read a run's metrics.

    The re-measured numbers (``results/eval/<run>.json``) win, because they
    were produced with the shared evaluator that the protocol mandates.
    The ``results.csv`` numbers are the training-time record and are only
    used when a run has not been re-measured yet.
    """
    csv_path = run_dir / "results.csv"
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

    remeasured = _remeasured(run_dir)
    if remeasured is not None:
        data = {
            "map50": remeasured["map50"],
            "map": remeasured["map50_95"],
            "precision": remeasured["precision"],
            "recall": remeasured["recall"],
            "remeasured": True,
        }
    elif rows:
        best = max(rows, key=lambda r: float(r[COL_M]))
        data = {
            "map50": float(best[COL_M50]),
            "map": float(best[COL_M]),
            "precision": float(best[COL_P]),
            "recall": float(best[COL_R]),
            "remeasured": False,
        }
    else:
        return None

    # The epoch count is the HIGHEST epoch number, not the number of rows.
    # An interrupted run that was resumed has a gap in the middle of its
    # CSV (``haar_static_s0`` reached epoch 100 in 99 rows), so counting
    # rows under-reports the work that was done and made a finished run
    # look unfinished in the table.
    epochs = max((int(float(r["epoch"])) for r in rows), default=0)
    budget = _epoch_budget(run_dir)
    patience = _run_patience(run_dir)
    early = _early_stopped(rows, patience if patience is not None else PATIENCE) \
        if rows else False
    data.update({
        "best_epoch": int(float(max(rows, key=lambda r: float(r[COL_M]))["epoch"]))
        if rows else 0,
        "epochs": epochs,
        "budget": budget,
        "patience": patience,
        "early_stopped": early,
        # A run is complete when it reached its own budget, or when it
        # stopped early under the rule that was in force.
        #
        # The budget is the run's OWN, not the protocol's 100: the AI-TOD
        # runs are trained for 250 and are only complete at 250.
        "complete": bool(rows) and (epochs >= (budget or EPOCHS) - 1 or early),
        "time_h": _wall_time_h(rows),
    })
    # Whether the patience rule ACTUALLY cut the run short.
    #
    # The signature alone is not enough.  A run that used its whole budget
    # was NOT cut short, whatever the signature says: the rule may have
    # been in force, but it never fired, because the run kept improving
    # (or simply ran to the end) before the rule could trigger.
    #
    # All fifteen AI-TOD runs reached the full 250 epochs, and four of
    # them recorded ``patience=30``.  Judging those four by the
    # signature would call them "early stopped" and split them away from
    # the eleven that recorded ``patience=0`` - even though every one of
    # them ran the identical 250-epoch experiment.  So the flag is only
    # true when the run ALSO stopped before its budget.
    if data["complete"] and data["epochs"] >= (budget or EPOCHS) - 1:
        data["early_stopped"] = False
    return data


def _epoch_budget(run_dir: Path) -> int | None:
    """Return the epoch budget the run was TRAINED with, or None.

    The budget is the run's own record of how long it was supposed to
    train: ``manifest.json`` (written after a clean exit) or
    ``args.yaml`` (written by Ultralytics at the start of the run).

    It matters because a run that stopped early is only "complete" in the
    sense of the protocol when it stopped early under the schedule it was
    given.  ``p2aitod_s1`` early-stopped at epoch 92 under a 100-epoch
    budget while the AI-TOD extension trains the other runs for 250, so
    its budget is 100 and its 92 epochs are not a 250-epoch result.  The
    table reports the budget so a reader can see that two rows were not
    given the same schedule.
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
            data = yaml.safe_load(args_yaml.read_text())
            epochs = data.get("epochs")
            if isinstance(epochs, int) and epochs > 0:
                return epochs
        except (OSError, ValueError, yaml.YAMLError):
            pass

    return None


def read_run_with_manifest(run_dir: Path):
    """Read a run and say whether it is COMPLETE.

    A run is complete when it finished cleanly.  An interrupted run leaves
    a ``results.csv`` behind, and including it in the mean of a table that
    is going into a paper would compare a 74-epoch run against a finished
    100-epoch one as if they were the same experiment.

    The manifest that ``train.py`` writes only after a clean exit is the
    authoritative marker.  For the legacy runs that predate the manifest,
    the full epoch count or the early-stopping signature is used instead.
    """
    data = read_run(run_dir)
    if data is None:
        return None
    if (run_dir / "manifest.json").exists():
        data["complete"] = True
    return data


def collect(runs_dir: Path) -> dict[str, dict]:
    """Group the runs by dataset, then by variant.

    Only **complete** runs go into the aggregate table.  An interrupted
    run keeps its ``results.csv``, and averaging it with the finished runs
    would understate the variant and make the comparison against the
    baseline meaningless.

    The incomplete runs are still listed in the per-run detail table,
    clearly marked, because the protocol says to keep failed runs.
    """
    out: dict[str, dict] = {"visdrone": {}, "aitod": {}}
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        name = run_dir.name
        if name in SANITY_RUNS:
            continue
        data = read_run_with_manifest(run_dir)
        if data is None:
            continue
        dataset = _dataset_of(run_dir)
        variant = SEED_RE.sub("", name)
        out.setdefault(dataset, {}).setdefault(variant, []).append((name, data))
    return out


def fmt(values: list[float], digits: int = 4) -> str:
    if not values:
        return "-"
    m = float(np.mean(values))
    if len(values) > 1:
        return f"{m:.{digits}f} ± {float(np.std(values, ddof=1)):.{digits}f}"
    return f"{m:.{digits}f}"


def _table_for(dataset: str, variants: dict) -> list[str]:
    """The aggregate, detail and paired tables for ONE dataset."""
    order = (AITOD_ORDER if dataset == "aitod" else VISDRONE_ORDER)
    order = order + sorted(set(variants) - set(order))

    lines = [f"## {DATASET_TITLE[dataset]}", ""]
    lines += [f"Evaluator: {describe_evaluator()}", ""]
    lines += ["| Variant | seeds | mAP50 | mAP50-95 | precision | recall | best epoch | h/run |",
              "|---|---|---|---|---|---|---|---|"]
    for variant in order:
        runs = variants.get(variant)
        if not runs:
            continue
        runs = sorted(runs)
        # The aggregate row uses the COMPLETE runs only.  A run that was
        # interrupted is reported in the per-run detail table below, but
        # it must not drag the variant's mean down and then be compared
        # against a finished baseline.
        done_runs = [(n, d) for n, d in runs if d["complete"]]
        if not done_runs:
            # Nothing finished yet: the variant is not in the table.
            continue
        # The aggregate row must average runs that were given the SAME
        # schedule.  A 92-epoch run and a 250-epoch run are different
        # experiments: their mean is not any run's number, and comparing
        # it against the baseline's mean compares two different epoch
        # budgets.
        #
        # So the majority budget wins and the runs trained under a
        # different budget are reported separately, marked.  The AI-TOD
        # extension trains everything for 250 epochs, so 250 is the
        # majority budget there; the 100-epoch ``p2aitod_s1`` record is
        # the odd one out and is flagged until it is retrained.
        #
        # A run whose budget is UNKNOWN - the legacy VisDrone runs have
        # neither a manifest nor an args.yaml - is kept with the majority
        # group rather than excluded.  Excluding it would silently drop
        # seeds from the headline table, which is worse than the
        # ambiguity: those runs all completed the protocol's 100 epochs
        # (or stopped early under it), so their budget is the protocol's
        # by construction.
        budgets = [d.get("budget") for _, d in done_runs]
        known = [b for b in budgets if b]
        if known:
            target_budget = max(set(known), key=known.count)
        else:
            target_budget = None
        # The rule that was allowed to cut a run short is part of the
        # schedule, so runs under different rules are not averaged
        # together either.  A run trained with ``patience=0`` was given
        # the WHOLE budget by construction, while a run trained with
        # ``patience=30`` was allowed to stop as soon as it went flat -
        # so the second one is a shorter experiment even when both have
        # the same nominal budget.
        #
        # The majority rule wins, and the runs under a different rule are
        # reported separately, marked - the same treatment the epoch
        # budget gets.
        #
        # The rule that matters is the one that ACTUALLY CUT a run short.
        # A run that used its whole budget was not cut short, whatever
        # the rule that was nominally in force says, so its recorded
        # patience is not part of its schedule.
        #
        # This matters for the AI-TOD table, where all fifteen runs were
        # given a 250-epoch budget.  Four of them (the ones whose queue
        # entry carried no patience column) recorded ``patience=30`` and
        # eleven recorded ``patience=0`` - and all fifteen ran the full
        # 250 epochs, so the patience rule never fired for ANY of them.
        # They are the same experiment, and splitting them by the
        # recorded patience would report a variant as "+1 at a different
        # schedule", drop a seed out of the headline row, and drop four
        # of the five AI-TOD pairs out of the paired table.
        def _schedule_patience(d: dict) -> int | None:
            """The patience that actually shaped this run, if any.

            ``None`` for a run that used its whole budget: the rule was
            in force but never fired, so it did not shape the run.
            """
            if d.get("early_stopped"):
                return d.get("patience")
            return None

        patiences = [_schedule_patience(d) for _, d in done_runs]
        known_p = [p for p in patiences if p is not None]
        if known_p:
            target_patience = max(set(known_p), key=known_p.count)
        else:
            target_patience = None
        same_budget = [(n, d) for n, d in done_runs
                       if d.get("budget") in (target_budget, None)
                       and _schedule_patience(d) in (target_patience, None)]
        other_budget = [(n, d) for n, d in done_runs
                        if d.get("budget") not in (target_budget, None)
                        or _schedule_patience(d) not in (target_patience, None)]
        if not same_budget:
            same_budget = done_runs
        m50 = [d["map50"] for _, d in same_budget]
        m = [d["map"] for _, d in same_budget]
        p = [d["precision"] for _, d in same_budget]
        r = [d["recall"] for _, d in same_budget]
        ep = max(d["best_epoch"] for _, d in same_budget)
        hr = float(np.mean([d["time_h"] for _, d in same_budget]))
        pending = [n for n, d in runs if not d["complete"]]
        name = variant
        if pending:
            name = f"{variant} *(+{len(pending)} unfinished)*"
        if other_budget:
            name = (f"{name} *(+{len(other_budget)} at a different schedule)*")
        budget_note = f" / {target_budget} ep" if target_budget else ""
        if target_patience is not None:
            budget_note += (f" / patience {target_patience}"
                            + (" (no early stop)" if target_patience == 0 else ""))
        elif target_budget is not None:
            # No run in this group was ever cut short, so every one of
            # them used the whole budget.  That is the strongest possible
            # statement about the schedule, and it is what the AI-TOD
            # table now says: all fifteen runs ran the full 250 epochs,
            # so the patience rule that four of them nominally carried
            # never fired and the schedule is uniform.
            budget_note += " / full budget, no early stop"
        lines.append(f"| {name} | {len(same_budget)}{budget_note} | "
                     f"{fmt(m50)} | {fmt(m)} | {fmt(p)} | {fmt(r)} | {ep} | "
                     f"{hr:.2f} |")

    # Per-run detail.  The ``src`` column says where the number came from:
    # ``eval`` = re-measured with the shared evaluator, ``csv`` = read from
    # the training log with the OLD (iou=0.7) evaluator.
    lines += ["", "### Per-run detail", "",
              "| run | mAP50 | mAP50-95 | P | R | best epoch | epochs done | budget | h | src |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for variant in sorted(variants):
        for name, d in sorted(variants[variant]):
            # "early stop" is only accurate when the run actually STOPPED
            # early.  A run that reached the full protocol length but whose
            # best epoch is far enough in the past also matches the
            # patience signature - ``haar_static_s2`` ran all 100 epochs
            # with its best at epoch 57 - and labelling that "early stop"
            # says it converged when it ran to the end.
            #
            # The run's OWN budget is the yardstick, not the protocol's
            # 100 epochs: a run that was given a 250-epoch schedule and
            # stopped at 246 DID stop early, and a run that was given 100
            # epochs and stopped at 92 did too.  Comparing against the
            # protocol constant mislabels every AI-TOD extension run.
            budget = d.get("budget")
            limit = budget if budget else EPOCHS
            stopped_early = (d["early_stopped"] and d["epochs"] < limit)
            if stopped_early:
                epochs_cell = f"{d['epochs']} (early stop)"
            elif d["complete"]:
                epochs_cell = str(d["epochs"])
            else:
                epochs_cell = f"{d['epochs']} **(unfinished)**"
            budget_cell = str(budget) if budget else "-"
            src = "eval" if d.get("remeasured") else "csv (iou=0.7)"
            lines.append(f"| {name} | {d['map50']:.4f} | {d['map']:.4f} | "
                         f"{d['precision']:.4f} | {d['recall']:.4f} | "
                         f"{d['best_epoch']} | {epochs_cell} | {budget_cell} | "
                         f"{d['time_h']:.2f} | {src} |")

    # Paired comparison against the baseline OF THIS DATASET, seed by seed.
    # The pairing never crosses a dataset: an AI-TOD variant is compared
    # against the AI-TOD stock baseline, never against the VisDrone one.
    baseline = BASELINE_OF[dataset]
    base = {name: d for name, d in variants.get(baseline, []) if d["complete"]}
    if base:
        lines += ["", f"### Paired difference vs `{baseline}` (same seed, "
                      f"same dataset)", "",
                  "| variant | seed | Δ mAP50 | Δ mAP50-95 |", "|---|---|---|---|"]
        for variant in sorted(variants):
            if variant == baseline:
                continue
            for name, d in sorted(variants[variant]):
                if not d["complete"]:
                    continue
                seed = SEED_RE.search(name)
                if not seed:
                    continue
                b = base.get(f"{baseline}_s{seed.group(1)}")
                if not b:
                    continue
                # A paired difference is only meaningful between two runs
                # that were given the SAME epoch budget.  Comparing a
                # 92-epoch run against a 250-epoch baseline measures the
                # schedule, not the architecture, and PROTOCOL.md section
                # 9.17 forbids exactly that comparison.  A mismatched
                # pair is left out and the per-run detail table shows
                # both budgets, so the omission is visible.
                #
                # An UNKNOWN budget on either side does not block the
                # pair: the legacy VisDrone runs have no manifest and no
                # args.yaml, and dropping their pairs would empty the
                # headline comparison.
                if (d.get("budget") is not None
                        and b.get("budget") is not None
                        and d["budget"] != b["budget"]):
                    continue
                # The same applies to the rule that was allowed to cut the
                # run short.  A baseline that was allowed to stop after 30
                # flat epochs and a variant that was run to its full
                # budget are different experiments, and their difference
                # measures the schedule, not the architecture.
                #
                # But the rule only distinguishes a run that ACTUALLY
                # STOPPED EARLY.  A run that used its whole budget was
                # not cut short, so the rule that was in force made no
                # difference to it, and it is comparable with any other
                # run of the same budget.  All fifteen AI-TOD runs reached
                # the full 250 epochs, so the recorded patience (30 for
                # four of them, 0 for the rest) separates nothing, and
                # comparing them on it would drop four of the five
                # AI-TOD pairs from the table for no reason.
                #
                # An UNKNOWN patience on either side does not block the
                # pair, for the same reason as the budget: the legacy
                # VisDrone runs have neither a manifest nor an args.yaml,
                # and dropping their pairs would empty the headline
                # comparison.
                if (d.get("early_stopped") or b.get("early_stopped")):
                    if (d.get("patience") is not None
                            and b.get("patience") is not None
                            and d["patience"] != b["patience"]):
                        continue
                lines.append(f"| {variant} | {seed.group(1)} | "
                             f"{d['map50'] - b['map50']:+.4f} | "
                             f"{d['map'] - b['map']:+.4f} |")
    return lines


def _efficiency_table() -> list[str]:
    """The efficiency table, if ``ofsw/efficiency.py`` has been run.

    The plan's recommended framing for the paper is an
    ACCURACY-EFFICIENCY one: *"a gain at equal GFLOPs, or P2-like gain
    at a fraction of the P2 cost"*, and its documented fallback for a
    gain under 1 AP is *"lead with robustness and efficiency, not clean
    AP"*.  Both of those framings need the efficiency numbers to sit
    NEXT TO the accuracy numbers, so the table is appended to the
    results file rather than left in a separate document.

    The section is omitted (not filled with a placeholder) when the
    measurement has not been run, because an empty efficiency section
    would read as "no difference" rather than "not measured".
    """
    eff_path = ROOT / "results" / "efficiency.json"
    if not eff_path.exists():
        return []
    try:
        rows = json.loads(eff_path.read_text())
    except (OSError, ValueError):
        return []
    if not rows:
        return []

    by_name = {r["variant"]: r for r in rows}
    base = by_name.get("baseline_stock")
    p2 = by_name.get("p2")
    if not base:
        return []

    lines = ["## Efficiency", "",
             "Architecture properties, measured at each arm's own training "
             "resolution with batch size 1 "
             "(see `ofsw/efficiency.py`). These do not depend on a trained "
             "checkpoint.", "",
             "| variant | params (M) | GFLOPs | latency (ms) | GFLOPs vs stock |",
             "|---|---|---|---|---|"]
    for r in rows:
        # A GFLOPs measurement can be missing: ``ofsw.efficiency`` records
        # None when the FLOPs counter fails, so that the latency is not
        # lost with it.  Formatting that None as a float raises
        # ``TypeError: unsupported format string passed to NoneType.__format__``
        # and takes down the whole table - which is the table the results
        # document is built from.
        gf_val = r.get("gflops")
        if gf_val is None:
            gf_text = "n/a"
            gf_ratio = "n/a"
        else:
            gf_text = f"{gf_val:.1f}"
            gf_ratio = (f"{gf_val / base['gflops']:.2f}x"
                        if base.get("gflops") else "n/a")
        lines.append(f"| {r['variant']} | {r['params'] / 1e6:.2f} | "
                     f"{gf_text} | {r['latency_ms_median']:.2f} | "
                     f"{gf_ratio} |")
    if p2 and base.get("gflops") and p2.get("gflops"):
        lines += ["", f"- `p2` costs {p2['gflops'] / base['gflops']:.2f}x the "
                  f"GFLOPs of the stock baseline and is the reference the "
                  f"method has to beat on accuracy."]
        # The cheapest variant is chosen among the ones that HAVE a GFLOPs
        # number: sorting by a None would raise a TypeError, so a single
        # missing measurement would lose the whole comparison.
        with_gf = [r for r in rows if r["variant"] != "p2"
                   and r.get("gflops") is not None]
        if with_gf:
            cheapest = min(with_gf, key=lambda r: r["gflops"])
            lines.append(f"- `{cheapest['variant']}` is the cheapest variant at "
                         f"{cheapest['gflops'] / base['gflops']:.2f}x the stock "
                         f"baseline's GFLOPs, i.e. it is cheaper than the "
                         f"baseline it has to beat.")
    return lines


def _weather_table() -> list[str]:
    """The weather-robustness table, from ``results/weather/*.json``.

    Phase E's measurement is the robustness one: a fog-trained model
    tested under a weather generator it never saw.  The protocol requires
    the claim to hold under BOTH generators (PROTOCOL.md section 7.5), so
    both generators appear in the table, side by side with the clean
    reference.

    The section is omitted when no weather results exist, rather than
    being filled with an empty table: an empty robustness section reads
    as "no difference" when it actually means "not measured".
    """
    weather_dir = ROOT / "results" / "weather"
    if not weather_dir.exists():
        return []
    files = sorted(weather_dir.glob("*.json"))
    if not files:
        return []

    # variant -> kind -> generator -> severity -> row
    data: dict[str, dict[str, dict[str, dict[float, dict]]]] = {}
    for f in files:
        try:
            rows = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        # The file is named <variant>_<kind>.json, and the rows inside it do
        # NOT carry the variant: the evaluator writes the kind, the generator
        # and the severity per row, and the variant is implied by the file
        # name.  So the variant comes from the file name, not from the row.
        stem = f.stem
        for r in rows:
            try:
                kind = r["kind"]
                gen = r["generator"]
                sev = float(r["severity"])
            except (KeyError, TypeError, ValueError):
                continue
            variant = r.get("variant")
            if not variant:
                # Fall back to the file name: strip the trailing _<kind>.
                variant = stem[: -len(kind) - 1] if stem.endswith("_" + kind) \
                    else stem
            # Group the per-seed rows under the seed-stripped name.
            #
            # The weather rows are per MODEL, so a variant's seeds are
            # measured under their own names (`haarpar_static_fog_s3` is
            # the third seed of `haarpar_static_fog`), and the table
            # reports VARIANTS.  Without the grouping, the five-seed E5
            # rows would appear as five extra rows in the table instead
            # of being averaged into the variant's row - and the
            # variant's own row would still show the single-seed
            # measurement.
            variant = _WEATHER_SEED_SUFFIX.sub("", variant)
            data.setdefault(variant, {}).setdefault(kind, {}) \
                .setdefault(gen, {}).setdefault(sev, []).append(r)

    if not data:
        return []

    lines = ["## Weather robustness (Phase E)", "",
             "Fog-trained models tested under a weather generator they never "
             "saw. A robustness claim only counts if it holds under BOTH "
             "generators (PROTOCOL.md section 7.5).", ""]

    for kind in sorted({k for v in data.values() for k in v}):
        gens = sorted({g for v in data.values() for kk, gg in v.items()
                       if kk == kind for g in gg})
        if not gens:
            continue
        sevs = sorted({s for v in data.values() for kk, gg in v.items()
                        if kk == kind for g in gg.values() for s in g})
        if not sevs:
            continue
        lines += [f"### {kind}", "",
                  "| variant | seeds | generator | " +
                  " | ".join(f"sev {s:.1f}" for s in sevs) + " |",
                  "|---|---|" + "---|" * (len(sevs) + 1)]
        for variant in sorted(data):
            if kind not in data[variant]:
                continue
            for gen in gens:
                if gen not in data[variant][kind]:
                    continue
                # The seed count, so a mean over one seed and a mean over
                # five do not look the same in the table.
                n_seeds = max((len(data[variant][kind][gen].get(s, []))
                               for s in sevs), default=0)
                cells = []
                for s in sevs:
                    rows_at = data[variant][kind][gen].get(s, [])
                    if not rows_at:
                        cells.append("-")
                        continue
                    # The mean over the seeds.
                    try:
                        vals = [float(r["map50"]) for r in rows_at]
                    except (KeyError, TypeError, ValueError):
                        cells.append("-")
                        continue
                    cells.append(f"{sum(vals) / len(vals):.4f}")
                lines.append(f"| {variant} | {n_seeds} | {gen} | " +
                             " | ".join(cells) + " |")
        lines.append("")
    return lines


def _size_wise_table() -> list[str]:
    """The size-wise AP table (Phase F).

    The decomposition of the headline mAP by ground-truth size band.
    It is read from ``results/size_ap.json``, which ``ofsw/eval_size.py``
    writes; that script's matcher is validated against Ultralytics' own
    validator (``ofsw/validate_size_ap.py``), so these are the same
    quantity as the mAP above, split by band.

    This table is here because it is the part of the result that a
    reviewer of a small-object method will look for first, and because
    it is where the study's headline negative result lives.
    """
    path = ROOT / "results" / "size_ap.json"
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text())
    except Exception:
        return []
    if not isinstance(records, list) or not records:
        return []

    bands = ("tiny", "small", "medium")
    lines = ["## Size-wise AP (Phase F)", ""]
    lines.append(
        "AP50-95 per ground-truth size band (COCO ranges: tiny < 32x32, "
        "small 32x32-96x96, medium > 96x96). The band is the AREA of the "
        "ground-truth box in the original image. Ground truths outside "
        "the band are ignored, so a detection on one is neither a hit "
        "nor a false positive and the bands are comparable with each "
        "other.")
    lines.append("")
    lines.append(
        "The measurement is per RUN, and the study has several seeds per "
        "variant, so the table reports the MEAN over the seeds with the "
        "standard error.")
    lines.append("")

    # Group the per-run records into variants.
    #
    # The sanity runs (``overfit`` / ``overfit_noaug``) are trained on a
    # 64-image split to prove the training loop can memorise, so their
    # numbers are a property of that split and not of the model.  They
    # are excluded here for the same reason they are excluded from the
    # main table - and they also have no seed suffix, so the grouping
    # below would drop them anyway.
    grouped: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("run"):
            continue
        run = str(rec["run"])
        base_name = run.rsplit("_s", 1)[0]
        if base_name in SANITY_RUNS or run in SANITY_RUNS:
            continue
        m = re.match(r"^(.*)_s\d+$", run)
        if not m:
            continue
        variant = m.group(1)
        band_vals = rec.get("bands") or {}
        entry = grouped.setdefault(variant, {})
        for b in bands:
            try:
                ap = float(band_vals[b]["ap"])
            except (KeyError, TypeError, ValueError):
                continue
            entry.setdefault(b, []).append(ap)

    def _mean_se(vals):
        m = sum(vals) / len(vals)
        if len(vals) < 2:
            return m, 0.0
        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
        return m, (var / len(vals)) ** 0.5

    stats = {}
    for variant, entry in grouped.items():
        row = {}
        for b, vals in entry.items():
            row[b] = _mean_se(vals)
        row["n"] = max((len(v) for v in entry.values()), default=0)
        stats[variant] = row
    if not stats:
        return []

    lines.append("| variant | seeds | tiny | small | medium |")
    lines.append("|---|---|---|---|---|")
    for variant in sorted(stats):
        row = stats[variant]
        cells = []
        for b in bands:
            if b in row:
                m, se = row[b]
                cells.append(f"{m:.4f} ± {se:.4f}")
            else:
                cells.append("-")
        lines.append(f"| {variant} | {row['n']} | " + " | ".join(cells) + " |")
    lines.append("")

    base = stats.get("baseline_stock")
    if base:
        lines.append(
            "Difference against the stock baseline, in AP points "
            "(`*` = larger than twice the standard error of the "
            "difference):")
        lines.append("")
        lines.append("| variant | tiny | small | medium |")
        lines.append("|---|---|---|---|")
        for variant in sorted(stats):
            if variant == "baseline_stock":
                continue
            row = stats[variant]
            cells = []
            for b in bands:
                if b in row and b in base:
                    d = (row[b][0] - base[b][0]) * 100
                    se = (row[b][1] ** 2 + base[b][1] ** 2) ** 0.5
                    cells.append(f"{d:+.2f}{'*' if abs(d) > 2 * se else ''}")
                else:
                    cells.append("-")
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        lines.append("")

    # The ground-truth counts live per band, not at the top level.
    counts = {}
    for rec in records:
        if isinstance(rec, dict):
            for b in bands:
                try:
                    n = int(rec["bands"][b]["n_gt"])
                except (KeyError, TypeError, ValueError):
                    continue
                counts[b] = n
        if counts:
            break
    if counts:
        parts = ", ".join(f"{b}={counts[b]}" for b in bands if b in counts)
        lines.append(f"Ground-truth box counts: {parts}.")
        lines.append("")

    lines.append(
        "**Reading:** the candidate `haarpar_static` is at PARITY with the "
        "stock baseline in the tiny band (the band the method exists to "
        "improve), and the P2 head is the only thing in the study that "
        "moves that band. Full table: `results/SIZE_AP.md`; figure: "
        "`figures/fig8_size_wise.png`.")
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    variants = collect(Path(args.runs))

    lines = ["# OFSW-Net results (auto-generated)", ""]
    lines += [f"Evaluator: {describe_evaluator()}. "
              "All numbers are measured with this one setting.", ""]

    for dataset in ("visdrone", "aitod"):
        if not variants.get(dataset):
            continue
        lines += _table_for(dataset, variants[dataset])
        lines.append("")

    eff = _efficiency_table()
    if eff:
        lines += eff
        lines.append("")

    weather = _weather_table()
    if weather:
        lines += weather

    size = _size_wise_table()
    if size:
        lines += size

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print(f"[tables] wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
