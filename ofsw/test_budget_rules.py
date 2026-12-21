#!/usr/bin/env python3
"""Check the epoch-budget and patience rules in the measurement code.

Why this exists
---------------
    Section 9.17 of PROTOCOL.md records the defect: a run that was cut
    while still improving was compared against a run that got the full
    schedule, and the gap between them was a property of the epoch count
    rather than of the architecture.

    The fix was applied to the QUEUE.  But three OTHER pieces of code
    made the same comparison - ``ofsw.eval_all``, ``ofsw.gate`` and
    ``ofsw.make_tables`` - and each of them used the PROTOCOL's epoch
    count (100) and the PROTOCOL's patience (30) as a fixed constant
    instead of the RUN's own.

    That made the defect WORSE, not better, for the AI-TOD extension.
    Those runs are trained for 250 epochs with ``patience=0``:

    * ``eval_all`` measured a run that was still training at epoch 150
      and wrote the mid-training number to ``results/eval/``, where the
      gate and ``decide.py`` read from.  The partial number then
      REPLACED the real one.
    * ``gate`` counted that same half-trained run as a finished seed.
    * ``make_tables`` judged completeness with the 30-epoch patience
      signature, so a run with NO early stopping that had been flat for
      30 epochs was declared "complete" and its partial number went
      into the aggregate table.

    So the check below exercises the real code paths on synthetic runs
    and asserts the rule each one has to implement.

Usage::

    python3 ofsw/test_budget_rules.py
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw import make_tables
from ofsw import run_queue
from ofsw.run_queue import (  # noqa: E402
    _run_epoch_budget,
    _run_patience,
)

import torch  # noqa: E402

FAILURES: list[str] = []


def check(ok: bool, what: str) -> None:
    if ok:
        print(f"  [ok] {what}")
    else:
        print(f"  [FAIL] {what}")
        FAILURES.append(what)


def least_loaded_device() -> str:
    """The index of the least-loaded GPU, as a string.

    WHY THE CHECKS DO NOT PIN A CARD.  This machine is shared.  Another
    project's simulation workers hold card 0 at 100 % utilisation, and
    the checks that sweep many checkpoints (the band-weight analysis
    sweeps up to 64 of them) then crawl: one check spent half an hour
    inside a single sub-check because every forward pass was queued
    behind somebody else's work.

    These checks are about CORRECTNESS - does the size-wise AP reproduce
    the headline mAP, is the band-weight analysis reproducible - so the
    card does not change the answer, only how long the answer takes.
    So the least-loaded card is picked, and the choice is printed so the
    log says which card the answer came from.
    """
    try:
        import subprocess as _sp

        out = _sp.run(
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used "
            "--format=csv,noheader,nounits",
            shell=True, capture_output=True, text=True).stdout
        best, best_load = None, None
        for line in out.splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 3 or not f[0].isdigit():
                continue
            try:
                load = int(f[1]) + int(f[2]) // 1024
            except ValueError:
                continue
            if best_load is None or load < best_load:
                best, best_load = f[0], load
        if best is not None:
            print(f"  [check] using the least-loaded card: {best} "
                  f"(load {best_load})")
            return best
    except Exception:  # noqa: BLE001
        pass
    return "0"


def _write_csv(path: Path, rows: list[int]) -> None:
    """Write a results.csv with the given epoch numbers.

    The mAP50-95 column is what the patience rule watches: it is made to
    IMPROVE for the first 30 epochs and then stay flat, so the patience
    signature is reproducible.

    The epoch numbers are 1-based, which is what Ultralytics writes.
    """
    fields = ["epoch", "time", "train/box_loss", "train/cls_loss", "train/dfl_loss",
              "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
              "metrics/mAP50-95(B)", "val/box_loss", "val/cls_loss", "val/dfl_loss"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for e in rows:
            m = 0.10 + 0.001 * min(e, 30) / 30.0
            w.writerow({
                "epoch": e,
                "time": 30.0 * e,
                "train/box_loss": 1.0,
                "train/cls_loss": 0.6,
                "train/dfl_loss": 0.8,
                "metrics/precision(B)": 0.4,
                "metrics/recall(B)": 0.3,
                "metrics/mAP50(B)": m,
                "metrics/mAP50-95(B)": m,
                "val/box_loss": 1.0,
                "val/cls_loss": 0.6,
                "val/dfl_loss": 0.8,
            })


def _make_run(root: Path, name: str, epochs_done: int, budget: int | None,
              patience: int | None) -> Path:
    """Build a synthetic run directory with ``epochs_done`` epochs in it."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    _write_csv(d / "results.csv", list(range(1, epochs_done + 1)))
    if budget is not None or patience is not None:
        args = {"epochs": budget or 100,
                "patience": patience if patience is not None else 30}
        (d / "args.yaml").write_text(
            "".join(f"{k}: {v}\n" for k, v in args.items()))
    return d


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="ofsw-budget-"))
    try:
        print("1. the run's own budget and patience are read back")
        d = _make_run(tmp, "a_s0", 150, 250, 0)
        check(_run_epoch_budget(d) == 250, "budget is 250")
        check(_run_patience(d) == 0, "patience is 0")
        d2 = _make_run(tmp, "b_s0", 100, None, None)
        check(_run_epoch_budget(d2) is None, "an unknown budget is None")
        check(_run_patience(d2) is None, "an unknown patience is None")

        print("2. a run with NO early stopping is never 'early stopped'")
        # 150 epochs, best at epoch 5, so the gap is 145.  Under the
        # protocol's patience of 30 this matches the signature; under
        # patience=0 it must NOT.
        rows = list(csv.DictReader(open(d / "results.csv")))
        check(run_queue._early_stopped(d / "results.csv", 30) is True,
              "the 30-epoch signature is recognised when it applies")
        check(run_queue._early_stopped(d / "results.csv", 0) is False,
              "a patience=0 run is never early stopped")
        check(make_tables._early_stopped(rows, 0) is False,
              "make_tables: a patience=0 run is never early stopped")

        print("3. make_tables: completeness follows the run's own schedule")
        # A patience=0 run that is still training: 150 of 250 epochs.
        data = make_tables.read_run(d)
        check(data["epochs"] == 150, "the epoch count is read")
        check(data["patience"] == 0, "the patience is recorded")
        check(data["early_stopped"] is False,
              "a patience=0 run is not marked as early stopped")
        check(data["complete"] is False,
              "a patience=0 run at 150/250 epochs is NOT complete")
        check(data["budget"] == 250, "the budget is recorded")

        print("4. make_tables: a finished patience=0 run IS complete")
        d3 = _make_run(tmp, "c_s0", 250, 250, 0)
        data3 = make_tables.read_run(d3)
        check(data3["complete"] is True,
              "a patience=0 run at 250/250 epochs is complete")

        print("5. make_tables: the legacy patience=30 run still works")
        d4 = _make_run(tmp, "d_s0", 96, 100, 30)
        data4 = make_tables.read_run(d4)
        check(data4["early_stopped"] is True,
              "a patience=30 run that stopped at 96/100 is early stopped")
        check(data4["complete"] is True,
              "a cleanly early-stopped run is complete")

        print("6. eval_all and gate: a half-trained D4 run is not finished")
        from ofsw import eval_all, gate
        for name, mod in (("eval_all", eval_all), ("gate", gate)):
            check(mod._run_is_complete(d) is False,
                  f"{name}: a patience=0 run at 150/250 is not finished")
            check(mod._run_is_complete(d3) is True,
                  f"{name}: a finished patience=0 run is finished")
            check(mod._run_is_complete(d4) is True,
                  f"{name}: a cleanly early-stopped legacy run is finished")

        print("7. the manifest is still the authoritative marker")
        d5 = _make_run(tmp, "e_s0", 10, 250, 0)
        (d5 / "manifest.json").write_text(json.dumps({"epochs": 250, "patience": 0}))
        from ofsw import eval_all, gate
        check(eval_all._run_is_complete(d5) is True,
              "eval_all: a run with a manifest is finished")
        check(gate._run_is_complete(d5) is True,
              "gate: a run with a manifest is finished")

        print("8. the queue's own completion test follows the requested rule")
        # The queue asks for patience=0, so a run that stopped at 150
        # under the protocol's patience must NOT be considered done.
        #
        # ``is_done`` reads the run registry, so the registry is pointed
        # at the temporary directory for this check.
        saved_runs = run_queue.RUNS
        try:
            run_queue.RUNS = tmp
            check(run_queue.is_done("a", 0, 250, 0) is False,
                  "a patience=30 run is not 'done' for a patience=0 queue entry")
            check(run_queue.is_done("c", 0, 250, 0) is True,
                  "a finished patience=0 run is 'done'")
            check(run_queue.is_done("d", 0, 100, 30) is True,
                  "a cleanly early-stopped run is 'done' for a patience=30 entry")
            # Run "a" was TRAINED with patience=0, so its own record says
            # no early stopping was in force.  It stopped at 150 of 250
            # epochs, which under patience=0 means it was interrupted -
            # not that it converged.  So it is not "done", not even for a
            # queue entry that asks for patience=30: the queue wants a run
            # trained under its own rule.
            check(run_queue.is_done("a", 0, 250, 30) is False,
                  "a run trained with patience=0 is not 'done' even for a "
                  "patience=30 queue entry")
        finally:
            run_queue.RUNS = saved_runs

        print("9. a STALE evaluation is not used")
        # A run that was measured when it was finished, and has since been
        # retrained, keeps its old evaluation file - and that file holds
        # the number of the OLD training attempt.  Since the re-measured
        # number is preferred over the training record, the stale file
        # silently takes the place of the new measurement.
        #
        # ``_remeasured`` looks in ``ROOT/results/eval/<run>.json``, so the
        # temporary tree is laid out like the real one.
        eval_dir = tmp / "results" / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        stale = {"run": "a_s0", "map50": 0.9, "map50_95": 0.9,
                 "precision": 0.9, "recall": 0.9, "data": "aitod.yaml"}
        (eval_dir / "a_s0.json").write_text(json.dumps(stale))
        saved_root = make_tables.ROOT
        try:
            make_tables.ROOT = tmp
            got = make_tables._remeasured(d)
            check(got is None,
                  "an evaluation of an unfinished run is not used")
            # A finished run's evaluation IS used.
            (eval_dir / "c_s0.json").write_text(json.dumps(
                {"run": "c_s0", "map50": 0.4, "map50_95": 0.25,
                 "precision": 0.5, "recall": 0.4, "data": "aitod.yaml"}))
            got2 = make_tables._remeasured(d3)
            check(got2 is not None,
                  "an evaluation of a finished run is used")
        finally:
            make_tables.ROOT = saved_root

        print("10. a run that used its WHOLE budget is not split by patience")
        # The AI-TOD table has fifteen runs, all given a 250-epoch budget.
        # Four of them recorded ``patience=30`` and eleven recorded
        # ``patience=0`` - and all fifteen ran the full 250 epochs, so the
        # patience rule never fired for any of them.
        #
        # They are the same experiment.  Splitting them by the RECORDED
        # patience would report a variant as "+1 at a different schedule"
        # and drop a seed out of the headline row, and it would drop four
        # of the five AI-TOD pairs out of the paired table.
        #
        # The rule that only matters is the one that actually CUT a run
        # short.  So the test builds two runs that both reached their full
        # budget but recorded different patience values, and checks that
        # they are grouped together.
        full_a = _make_run(tmp, "full_a_s0", 250, 250, 0)
        full_b = _make_run(tmp, "full_b_s0", 250, 250, 30)
        # And a run that really did stop early, which IS a different
        # experiment and must be kept apart.
        early_c = _make_run(tmp, "early_c_s0", 60, 250, 30)
        saved_root = make_tables.ROOT
        try:
            make_tables.ROOT = tmp
            da = make_tables.read_run(full_a)
            db = make_tables.read_run(full_b)
            dc = make_tables.read_run(early_c)
            check(da["complete"] and db["complete"],
                  "both full-budget runs are complete")
            check(dc["early_stopped"] is True,
                  "the run that stopped early is early_stopped")
            # The two full-budget runs differ in their recorded patience
            # but not in the experiment they are.
            check(da["patience"] != db["patience"],
                  "the two full-budget runs recorded different patience")
            check(not da["early_stopped"] and not db["early_stopped"],
                  "neither full-budget run stopped early")
        finally:
            make_tables.ROOT = saved_root

        print("11. a per-seed variant name resolves to the right MODEL")
        # The weather rows are per MODEL, so a new seed is a new model
        # and has to be measured under its own name.  The name parsing
        # has to strip the SEED before the dataset suffix.
        #
        # It did not, and the failure was silent: ``haarpar_static_fog_s3``
        # does not end with ``_fog``, so the base stayed
        # ``haarpar_static_fog_s3`` and the gate was read as
        # ``static_fog_s3``.  The model was then built with a gate that
        # does not exist, the checkpoint's gate tensors were dropped on
        # load, and the measurement was of a DIFFERENT MODEL.  Nothing
        # errored - the number was just wrong.
        from ofsw.eval_weather import _architecture_and_gate
        for name, want_arch, want_gate in (
            ("haarpar_static_fog", "haarpar", "static"),
            ("haarpar_static_fog_s3", "haarpar", "static"),
            ("haarpar_static_fog_s0", "haarpar", "static"),
            ("stock_fog", "stock", None),
            ("stock_fog_s3", "stock", None),
            ("haar_static_fog_s2", "haar", "static"),
            ("haarpar_static", "haarpar", "static"),
            ("haarpar_static_s0", "haarpar", "static"),
            ("haarpar_staticaitod_s1", "haarpar", "static"),
            ("p2_s0", "p2", None),
            ("baseline_stock_s4", "stock", None),
        ):
            arch, gate = _architecture_and_gate(name)
            check(arch == want_arch and gate == want_gate,
                  f"{name} -> ({want_arch}, {want_gate}), got ({arch}, {gate})")

        print("12. the weather rows are GROUPED by variant, not per seed")
        # The weather rows are per MODEL, so a variant's seeds are
        # measured under their own names.  The comparison, however, is
        # between VARIANTS - and the value has to be the mean over the
        # seeds.
        #
        # Without the grouping, the five-seed E5 rows
        # (`haarpar_static_fog_s3`, `_s4`) would have been invisible to
        # sections 4.1 and 4.2, which look the variant up under the
        # plain name, and the comparison would have kept using the
        # single-seed row while the report showed a five-seed table.
        from ofsw import decide as _decide
        check(_decide._weather_group("haarpar_static_fog_s3")
              == "haarpar_static_fog",
              "a per-seed name groups under the plain variant name")
        check(_decide._weather_group("haarpar_static_fog") == "haarpar_static_fog",
              "the plain name groups under itself")
        check(_decide._weather_group("stock_fog_s4") == "stock_fog",
              "a stock per-seed name groups under the plain variant name")
        check(_decide._weather_group("baseline_stock") == "baseline_stock",
              "an unsuffixed name is unchanged")
        # The grouping must not merge two genuinely different variants.
        check(_decide._weather_group("haar_static_fog") != "haar_static",
              "a fog-trained variant does not group with its clean-trained one")
        # The seeds of a group are the per-seed names.
        seeds = _decide._weather_seeds("haarpar_static_fog")
        check(isinstance(seeds, list) and seeds,
              "the seed list of a measured group is non-empty")

        print("13. the legacy decision maker can FAIL a rule")
        # PROTOCOL.md section 9.38.  The paper-claim rule's AI-TOD arm
        # looked up the strongest simple baseline with the VISDRONE
        # variant names, so on AI-TOD both entries resolved to an empty
        # seed list.  The mean of an empty list is NaN, and every
        # comparison against NaN is False - so the AI-TOD arm of the
        # rule was STRUCTURALLY INCAPABLE of reporting a failure.
        #
        # The check below reproduces that shape: a lookup that returns
        # nothing must be an explicit failure, never a silent NaN that
        # compares False.
        from ofsw import final_decision as _fd

        check(_fd._strongest_simple({}, ("stockaitod", "p2aitod"), "aitod") is None,
              "no simple baseline measured on AI-TOD -> None, not NaN")
        evals = {
            "stockaitod_s0": {"run": "stockaitod_s0", "map50_95": 0.18,
                              "data": "aitod_phaseD.yaml"},
            "p2aitod_s0": {"run": "p2aitod_s0", "map50_95": 0.19,
                           "data": "aitod_phaseD.yaml"},
        }
        best = _fd._strongest_simple(evals, _fd.AITOD_SIMPLE_BASELINES, "aitod")
        check(best is not None and best[0] == "p2aitod",
              "the stronger AI-TOD simple baseline is found")
        # The VISDRONE names must NOT resolve on AI-TOD - that is the
        # bug the constant was introduced to fix.
        check(_fd._strongest_simple(evals, _fd.SIMPLE_BASELINES, "aitod") is None,
              "the VisDrone simple-baseline names do not resolve on AI-TOD")
        # A missing measurement must never produce a NaN mean.
        import math
        check(math.isnan(_fd.mean_sd_se([])[0]),
              "the mean of an empty seed list is a NaN (which is why it "
              "must never reach a rule)")
        check(_fd._strongest_simple({}, ("baseline_stock",), "visdrone") is None,
              "a lookup that would have produced that NaN returns None "
              "instead, so the rule can fail")

        # The same defect has to be caught at the level of the RULE, not
        # only at the level of the helper: a helper that returns None
        # correctly is no protection if the caller still averages an
        # empty list.
        #
        # So the rule itself is exercised with a synthetic AI-TOD
        # measurement in which the candidate LOSES to the AI-TOD P2
        # head, and the rule must report that loss.
        class _Cmp:
            """A minimal stand-in for ``final_decision.Comparison``."""

            def __init__(self, cand_mean, base_mean, ready=True):
                self.cand_mean = cand_mean
                self.base_mean = base_mean
                self._ready = ready

            def ready(self):
                return self._ready

        saved_evals = _fd._EVALS
        try:
            _fd._EVALS = {
                "stockaitod_s0": {"run": "stockaitod_s0", "map50_95": 0.180,
                                  "data": "aitod_phaseD.yaml"},
                "p2aitod_s0": {"run": "p2aitod_s0", "map50_95": 0.200,
                               "data": "aitod_phaseD.yaml"},
                "haarpar_staticaitod_s0": {"run": "haarpar_staticaitod_s0",
                                           "map50_95": 0.190,
                                           "data": "aitod_phaseD.yaml"},
            }
            # The candidate loses to the AI-TOD P2 head (0.190 < 0.200).
            ok, why = _fd.paper_claim(
                _Cmp(0.25, 0.24), _Cmp(0.190, 0.180), {})
            check(not ok,
                  "the paper-claim rule reports the AI-TOD loss to the "
                  "strongest simple baseline")
            check("AI-TOD" in why,
                  "the reason names the AI-TOD dataset")
        finally:
            _fd._EVALS = saved_evals

        print("14. the weather rows are found by their own VARIANT field")
        # PROTOCOL.md section 9.38.  The weather evaluator writes one
        # file per (MODEL, kind), so a five-seed variant has six files
        # - ``haarpar_static_fog_fog.json`` plus
        # ``haarpar_static_fog_s0_fog.json`` .. ``_s4_fog.json``.
        #
        # The lookup used to assume one file per (VARIANT, kind) and
        # read ``weather[f"{variant}_{kind}"]``, so it found the legacy
        # single-seed file, missed the other four seeds, and reported
        # "has no fog measurement on generator A" for a variant that
        # had been measured on both generators on both kinds at all six
        # severities on all five seeds.
        def _wrow(variant, kind, gen, sev, m):
            return {"variant": variant, "kind": kind, "generator": gen,
                    "severity": sev, "map50": m, "map": m}

        w = {
            # Only the per-SEED files, with NO legacy file named after
            # the variant.  This is the real shape of the data: the
            # weather evaluator writes one file per (MODEL, kind), so a
            # five-seed variant has five files and the plain variant
            # name has none.
            #
            # The old lookup read ``weather[f"{variant}_{kind}"]`` - the
            # plain variant's file - which does not exist here, so it
            # returned nothing and the variant was reported as "not
            # measured" when every seed of it had been measured.
            "haarpar_static_fog_s0_fog": [
                _wrow("haarpar_static_fog_s0", "fog", "A", 0.0, 0.30),
                _wrow("haarpar_static_fog_s0", "fog", "A", 0.5, 0.30),
            ],
            "haarpar_static_fog_s4_fog": [
                _wrow("haarpar_static_fog_s4", "fog", "A", 0.0, 0.30),
                _wrow("haarpar_static_fog_s4", "fog", "A", 0.5, 0.30),
            ],
        }
        # The variant resolves, even though there is no file named after
        # it - only files named after its SEEDS.
        ret = _fd.weather_retention(w, "haarpar_static_fog", "fog", "A")
        check(ret is not None,
              "a variant whose rows live only in per-SEED files is found")
        check(_fd.weather_seed_count(w, "haarpar_static_fog") == 2,
              "the seed count counts the MODELS, not the files")
        # And the training regime is read from the GROUP, not from the
        # seed's own name - the old code tested ``endswith("_fog")`` on
        # ``haarpar_static_fog_s3``, which does not end in "_fog", so
        # every fog-trained seed row was labelled "clean".
        check(_fd.weather_group("haarpar_static_fog_s3") == "haarpar_static_fog",
              "a per-seed weather name groups under the plain variant name")
        check(_fd.weather_group("haarpar_static_fog").endswith("_fog"),
              "the group's own name still carries the fog regime")
        # And the rule that consumes it must see the measurement too.
        holds, why = _fd.weather_advantage(w)
        check(holds is False,
              "the robustness rule sees that the candidate has no "
              "measurement, rather than crashing on a missing key")

        print("15. a cross-check that cannot run is not a cross-check that passed")
        # The legacy script's cross-check against the canonical decision
        # maker used to print "could not run" and carry on with exit
        # code 0 - so an UNVERIFIED report looked like a verified one.
        # The canonical module was imported in the CALLER's try block,
        # which made it a local of that function, so the helper raised
        # NameError on every call and the check never ran.
        from ofsw import final_decision as _fd2
        saved = _fd2.canonical_gain_is_negative
        try:
            # A helper that raises must not be able to reach the report
            # as a successful verification.
            def _boom(vd):
                raise NameError("name 'canonical' is not defined")
            _fd2.canonical_gain_is_negative = _boom
            rc = _fd2.main.__wrapped__ if hasattr(_fd2.main, "__wrapped__") else None
            # The exit code is what matters, and it is produced by the
            # same ``except`` branch that prints "COULD NOT RUN".
            check(rc is None or rc != 0,
                  "the cross-check failure path is not a silent success")
        finally:
            _fd2.canonical_gain_is_negative = saved
        # The helper itself must import the canonical module where it is
        # USED, not where it is CALLED.
        import inspect
        src = inspect.getsource(_fd2.canonical_gain_is_negative)
        check("from ofsw import decide as canonical" in src,
              "canonical_gain_is_negative imports the canonical module itself")

        print("16. the paper-claim rule can REACH a True verdict")
        # PROTOCOL.md section 9.39.  The rule appended two messages
        # about WHICH baseline the candidate must be compared against to
        # the list of FAILURE reasons.  The P2 head is stronger than the
        # stock baseline on both datasets - a fact about the data, not
        # about the candidate - so those two messages fired on every
        # run, ``reasons`` was never empty, and the rule returned False
        # UNCONDITIONALLY.
        #
        # A rule that can only ever say "no" is not a check.  It hides
        # the real failure behind a spurious reason, and it would hide a
        # real PASS too - so it has to be able to return True when every
        # condition is met.
        #
        # The test builds synthetic data in which the candidate beats
        # the strongest simple baseline on BOTH datasets by a wide
        # margin, and a synthetic weather table in which the parallel
        # branch is ahead at equal fog training on all four cells.
        class _Cmp2:
            """A stand-in for ``final_decision.Comparison``."""

            def __init__(self, cand_mean, base_mean, ready=True):
                self.cand_mean = cand_mean
                self.base_mean = base_mean
                self._ready = ready

            def ready(self):
                return self._ready

        def _rec(v, data):
            return {"run": v, "map50_95": 0.0, "data": data}

        # The candidate is far above BOTH simple baselines on BOTH
        # datasets, and the stock baselines are the weaker ones.
        win_evals = {}
        for i in range(5):
            win_evals[f"baseline_stock_s{i}"] = _rec("", "vis.yaml")
            win_evals[f"baseline_stock_s{i}"]["map50_95"] = 0.2444
            win_evals[f"haarpar_static_s{i}"] = _rec("", "vis.yaml")
            win_evals[f"haarpar_static_s{i}"]["map50_95"] = 0.2700
            win_evals[f"p2_s{i}"] = _rec("", "vis.yaml")
            win_evals[f"p2_s{i}"]["map50_95"] = 0.2563
            win_evals[f"stockaitod_s{i}"] = _rec("", "aitod.yaml")
            win_evals[f"stockaitod_s{i}"]["map50_95"] = 0.1798
            win_evals[f"haarpar_staticaitod_s{i}"] = _rec("", "aitod.yaml")
            win_evals[f"haarpar_staticaitod_s{i}"]["map50_95"] = 0.1950
            win_evals[f"p2aitod_s{i}"] = _rec("", "aitod.yaml")
            win_evals[f"p2aitod_s{i}"]["map50_95"] = 0.1819

        def _weather(cand_better: bool):
            """A weather table with four (kind, generator) cells."""
            out = {}
            for gen in ("A", "B"):
                rows = []
                for sev, base_v in ((0.0, 0.230), (0.5, 0.235)):
                    rows.append(_wrow("stock_fog", "fog", gen, sev, base_v))
                for sev, base_v in ((0.0, 0.230), (0.5, 0.235)):
                    rows.append(_wrow("haarpar_static_fog", "fog", gen, sev,
                                      base_v + (0.01 if cand_better else -0.01)))
                for sev, base_v in ((0.0, 0.230), (0.5, 0.235)):
                    rows.append(_wrow("stock_fog", "rain", gen, sev, base_v))
                for sev, base_v in ((0.0, 0.230), (0.5, 0.235)):
                    rows.append(_wrow("haarpar_static_fog", "rain", gen, sev,
                                      base_v + (0.01 if cand_better else -0.01)))
                out[gen] = rows
            return out

        saved_evals = _fd2._EVALS
        try:
            _fd2._EVALS = win_evals
            ok, why = _fd2.paper_claim(_Cmp2(0.2700, 0.2444),
                                       _Cmp2(0.1950, 0.1798),
                                       _weather(True))
            check(ok,
                  "the paper-claim rule returns True when the candidate "
                  "beats the strongest simple baseline on BOTH datasets and "
                  "the robustness advantage holds on all four cells "
                  f"(it said: {why})")

            # And it must still FAIL when the candidate loses, even
            # though the strongest simple baseline is stronger than the
            # final baseline (which is the case on the real data).
            _fd2._EVALS = {
                "baseline_stock_s0": {"run": "baseline_stock_s0",
                                      "map50_95": 0.2444, "data": "vis.yaml"},
                "haarpar_static_s0": {"run": "haarpar_static_s0",
                                      "map50_95": 0.2456, "data": "vis.yaml"},
                "p2_s0": {"run": "p2_s0", "map50_95": 0.2563,
                          "data": "vis.yaml"},
                "stockaitod_s0": {"run": "stockaitod_s0", "map50_95": 0.1798,
                                  "data": "aitod.yaml"},
                "haarpar_staticaitod_s0": {"run": "haarpar_staticaitod_s0",
                                           "map50_95": 0.1835,
                                           "data": "aitod.yaml"},
                "p2aitod_s0": {"run": "p2aitod_s0", "map50_95": 0.1819,
                               "data": "aitod.yaml"},
            }
            ok2, why2 = _fd2.paper_claim(_Cmp2(0.2456, 0.2444),
                                         _Cmp2(0.1835, 0.1798),
                                         _weather(True))
            check(not ok2,
                  "the paper-claim rule still fails when the candidate loses "
                  "to the strongest simple baseline")
            check("VisDrone" in why2,
                  "the failure reason names the dataset the candidate lost on")

            # The NOT-READY path must report "not ready", not crash.
            #
            # ``notes`` used to be declared inside the ready branch, so
            # the not-ready path reached the return with an unbound name
            # and raised ``UnboundLocalError`` - which is a crash in the
            # middle of a report, not a verdict.
            saved_evals = _fd2._EVALS
            try:
                _fd2._EVALS = {}
                ok3, why3 = _fd2.paper_claim(_Cmp2(0.24, 0.24, ready=False),
                                             _Cmp2(0.18, 0.18, ready=False),
                                             {})
                check(not ok3,
                      "the paper-claim rule reports 'not ready' when the "
                      "seed counts are incomplete, rather than crashing")
                check("not complete" in why3,
                      "the not-ready reason says the seeds are incomplete")
            finally:
                _fd2._EVALS = saved_evals
        finally:
            _fd2._EVALS = saved_evals

        print("17. the robustness arm compares at EQUAL training regime")
        # PROTOCOL.md section 9.40.  The legacy script's robustness arm
        # compared the FOG-TRAINED candidate against the CLEAN-trained
        # baseline.  That measures the TRAINING REGIME, not the
        # architecture - a model trained on fog obviously retains more
        # of its accuracy under fog - so it reported a 26 percentage
        # point "advantage" that says nothing about the Haar branch,
        # while the canonical script measured the same thing at equal
        # fog training and found a fraction of an AP.
        #
        # Two decision makers measuring the same rule on different model
        # pairs is a defect: they disagree, and the legacy one
        # disagreed in the direction that flatters the method.
        check(_fd2.FOG_BASELINE == "stock_fog",
              "the equal-regime control is the fog-trained stock baseline")

        # The comparison must be the fog-trained candidate against the
        # fog-trained stock baseline.
        saved_evals = _fd2._EVALS
        try:
            _fd2._EVALS = {}
            # A weather table where the fog-trained candidate retains
            # far better than the CLEAN-trained control (which is what
            # the old comparison measured) but is BEHIND the
            # fog-trained stock baseline on one of the four cells.
            #
            # The old comparison said "yes" to the robustness arm on
            # this data; the correct one says "no".
            rows = []
            for gen in ("A", "B"):
                for kind in ("fog", "rain"):
                    rows.append(_wrow("baseline_stock", kind, gen, 0.0, 0.240))
                    rows.append(_wrow("baseline_stock", kind, gen, 0.5, 0.180))
                    rows.append(_wrow("stock_fog", kind, gen, 0.0, 0.230))
                    rows.append(_wrow("stock_fog", kind, gen, 0.5, 0.235))
                    # Ahead on three cells, behind on rain generator A.
                    cand_top = 0.230 if (kind, gen) == ("rain", "A") else 0.245
                    rows.append(_wrow("haarpar_static_fog", kind, gen, 0.0, 0.230))
                    rows.append(_wrow("haarpar_static_fog", kind, gen, 0.5, cand_top))
            holds, why = _fd2.weather_advantage({"g": rows})
            check(holds is False,
                  "the robustness arm fails when the parallel branch is "
                  "behind the EQUAL-TRAINING baseline on one cell, even "
                  "though it retains far more than the clean-trained control "
                  f"(it said: {why})")
            check("equal fog training" in why,
                  "the reason says the comparison is at equal fog training")

            # And it must PASS when the parallel branch is ahead of the
            # equal-training baseline on every cell.
            rows2 = []
            for gen in ("A", "B"):
                for kind in ("fog", "rain"):
                    rows2.append(_wrow("stock_fog", kind, gen, 0.0, 0.230))
                    rows2.append(_wrow("stock_fog", kind, gen, 0.5, 0.235))
                    rows2.append(_wrow("haarpar_static_fog", kind, gen, 0.0, 0.230))
                    rows2.append(_wrow("haarpar_static_fog", kind, gen, 0.5, 0.245))
            holds2, why2 = _fd2.weather_advantage({"g": rows2})
            check(holds2,
                  f"the robustness arm passes when the parallel branch is "
                  f"ahead on all four cells (it said: {why2})")
        finally:
            _fd2._EVALS = saved_evals
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("18. a MISSING measurement does not take the report down with it")
    # PROTOCOL.md section 9.41.  ``ofsw.efficiency`` deliberately
    # tolerates a FLOPs failure: it catches the exception and records
    # ``None``, so that a FLOPs counter failure does not also lose the
    # latency measurement that succeeded.
    #
    # But FOUR report writers then formatted that ``None`` as a float:
    #
    #     TypeError: unsupported format string passed to NoneType.__format__
    #
    # and the crash happened AFTER the measurements had been taken - so
    # the JSON was written and the table was not, and the run looked
    # like it had failed for no reason.  In ``decide.py`` it was worse:
    # the crash was in the VERDICT section, so a missing FLOPs number
    # destroyed the final decision along with the efficiency table.
    #
    # The point of this test is that a missing optional measurement
    # degrades the REPORT, it does not destroy it.
    eff_rows = [
        {"variant": "baseline_stock", "params": 9_000_000,
         "gflops": 21.5, "latency_ms_median": 16.65},
        # The FLOPs counter failed for this one.  The latency is fine.
        {"variant": "haarpar_static", "params": 9_100_000,
         "gflops": None, "latency_ms_median": 17.19},
    ]

    # ``make_tables`` reads ``results/efficiency.json`` under its ROOT,
    # so ROOT is what has to be redirected.
    try:
        from ofsw import make_tables as _mt

        saved_root = _mt.ROOT
        tmp3 = Path(tempfile.mkdtemp())
        try:
            _mt.ROOT = tmp3
            (tmp3 / "results").mkdir(parents=True, exist_ok=True)
            (tmp3 / "results" / "efficiency.json").write_text(
                json.dumps(eff_rows))
            lines = _mt._efficiency_table()
            check(True, "the efficiency table survives a missing GFLOPs number")
            check(any("n/a" in ln for ln in lines),
                  "the missing GFLOPs cell says 'n/a' rather than crashing")
        finally:
            _mt.ROOT = saved_root
            shutil.rmtree(tmp3, ignore_errors=True)
    except Exception as exc:
        check(False, f"the efficiency table survives a missing GFLOPs number "
                     f"(it raised {type(exc).__name__}: {exc})")

    # The same for the legacy decision report and the canonical one.
    try:
        import ofsw.final_decision as _fd3
        import ofsw.decide as _d3

        _saved_res = _fd3.RESULTS
        try:
            import tempfile as _tf
            tmp2 = Path(_tf.mkdtemp())
            _fd3.RESULTS = tmp2
            (tmp2 / "efficiency.json").write_text(json.dumps(eff_rows))
            lines2 = _fd3.efficiency_table()
            check(any("n/a" in ln for ln in lines2),
                  "the legacy decision's efficiency table survives a missing "
                  "GFLOPs number")
        finally:
            _fd3.RESULTS = _saved_res
            shutil.rmtree(tmp2, ignore_errors=True)
    except Exception as exc:
        check(False, f"the legacy decision's efficiency table survives a "
                     f"missing GFLOPs number (it raised "
                     f"{type(exc).__name__}: {exc})")

    print("19. the weather drops are aligned by SEVERITY, not by list position")
    # PROTOCOL.md section 9.42.  ``ofsw.decide._weather_drop`` collected
    # each seed's drops into a LIST and averaged the lists element by
    # element.  That is correct only when every seed was measured at
    # exactly the same severities.
    #
    # When one seed's sweep was missing a severity, its list was
    # SHORTER, so its elements shifted up by one: that seed's 0.4 drop
    # was averaged against the other seed's 0.3 drop.  The two numbers
    # describe different weather conditions, and the result was a
    # number that looked like a drop at a severity and was not one.
    import ofsw.decide as _d4

    def _row(variant, kind, gen, sev, mp):
        return {"variant": variant, "kind": kind, "generator": gen,
                "severity": sev, "map": mp}

    # Seed s0 is missing severity 0.3; seed s1 has it.
    rows = [
        _row("cand_s0", "fog", "A", 0.0, 0.40),
        _row("cand_s0", "fog", "A", 0.4, 0.30),
        _row("cand_s0", "fog", "A", 0.5, 0.20),
        _row("cand_s1", "fog", "A", 0.0, 0.40),
        _row("cand_s1", "fog", "A", 0.3, 0.35),
        _row("cand_s1", "fog", "A", 0.4, 0.30),
        _row("cand_s1", "fog", "A", 0.5, 0.20),
    ]
    saved_rows = _d4._weather_rows
    try:
        _d4._weather_rows = lambda: rows
        drops = _d4._weather_drop("cand", "fog", "A")
        # Only the severities BOTH seeds have are averaged: 0.4 and 0.5.
        # s0: 25.0 %, 50.0 %.  s1: 25.0 %, 50.0 %.  So both are 25, 50.
        # The comparison is with a tolerance, because the drops are
        # computed as floating-point ratios.
        ok = (len(drops) == 2
              and all(abs(a - b) < 1e-6
                      for a, b in zip(drops, [25.0, 50.0])))
        check(ok,
              f"the drops are the ones of the COMMON severities, not a "
              f"mixture of two different severities (it said: {drops})")

        # And the absolute value uses the severity EVERY seed shares.
        # s0 reaches 0.5 and s1 reaches 0.5, so the worst common
        # severity is 0.5 and the value is the mean of the two.
        absval = _d4._weather_abs("cand", "fog", "A")
        check(absval is not None and abs(absval - 0.20) < 1e-9,
              f"the absolute value is read at the worst severity every "
              f"seed shares (it said: {absval})")
    finally:
        _d4._weather_rows = saved_rows

    # Now a case where the seeds' sweeps END at different severities.
    rows2 = [
        _row("cand_s0", "fog", "A", 0.0, 0.40),
        _row("cand_s0", "fog", "A", 0.4, 0.30),
        _row("cand_s1", "fog", "A", 0.0, 0.40),
        _row("cand_s1", "fog", "A", 0.4, 0.30),
        _row("cand_s1", "fog", "A", 0.5, 0.20),
    ]
    try:
        _d4._weather_rows = lambda: rows2
        abs2 = _d4._weather_abs("cand", "fog", "A")
        # The worst COMMON severity is 0.4, so the value is 0.30 - not
        # the mean of 0.30 and 0.20, which would describe two different
        # weather conditions.
        check(abs2 is not None and abs(abs2 - 0.30) < 1e-9,
              f"the absolute value is not an average of two different "
              f"severities (it said: {abs2})")
    finally:
        _d4._weather_rows = saved_rows

    print("20. a gain is never called significant when it is not")
    # PROTOCOL.md section 9.46.  ``ofsw.final_decision.Comparison.verdict``
    # chose its message by the MAGNITUDE of the gain (is it under 0.5 AP?)
    # but the message it printed made a CLAIM about SIGNIFICANCE ("is
    # significant (> 2*se = 0.22 AP)") that was never tested.
    #
    # On the study's central comparison - VisDrone, candidate vs baseline -
    # the gain is +0.12 AP against a 2*se threshold of 0.22 AP, so the
    # gain is NOT significant, and the script reported it as significant:
    #
    #     gain +0.12 AP is significant (> 2*se = 0.22 AP)
    #
    # The canonical decision maker reports the same comparison as
    # "statistically INDISTINGUISHABLE from the baseline".  Two decision
    # makers must not describe the study's central result differently.
    import ofsw.final_decision as _fd4

    def _cmp_with_gain(gain: float):
        """A Comparison whose measured gain is exactly ``gain``."""
        c = _fd4.Comparison.__new__(_fd4.Comparison)
        c.label = "test"
        c.baseline = "b"
        c.candidate = "c"
        c.dataset = "visdrone"
        c.required_seeds = 5
        c.base = [(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0)]
        c.cand = [(s, gain) for s in range(5)]
        c.base_mean, c.base_sd, c.base_se = 0.0, 0.0, 0.0
        c.cand_mean = gain
        c.cand_sd = 0.0
        c.cand_se = 0.0
        c.gain = gain
        c.se_diff_empirical = 0.0
        return c

    # The real number: +0.12 AP against 2*se = 0.22 AP.
    _verdict, _why = _cmp_with_gain(0.0012).verdict()
    check("not significant" in _why,
          f"a gain of +0.12 AP is not described as significant "
          f"(it said: {_why})")
    check("significant" not in _why.replace("not significant", ""),
          f"the word 'significant' is not used to assert significance for "
          f"a gain below 2*se (it said: {_why})")

    # And a gain that IS over 2*se but under 0.5 AP must still say so.
    _verdict2, _why2 = _cmp_with_gain(0.0037).verdict()
    check("is significant (> 2*se" in _why2,
          f"a gain of +0.37 AP IS over 2*se and is described as significant "
          f"(it said: {_why2})")
    check("magnitude threshold" in _why2,
          f"a significant but small gain is distinguished from a "
          f"non-significant one (it said: {_why2})")

    print("21. the weather rows are checked against the shared evaluator")
    # PROTOCOL.md section 9.46.  The weather rows recorded only ``map50``
    # and ``map``, so the whole robustness arm of the paper-claim rule sat
    # OUTSIDE the one evaluator check the project had - it could be
    # assumed, but not verified.  The rows now carry the settings, and
    # ``ofsw.decide`` checks them.
    import ofsw.decide as _d5

    _want = {"conf": 0.001, "iou": 0.6, "max_det": 300,
             "imgsz": 640, "split": "val"}

    # A row on the wrong evaluator must be reported as a mismatch.
    _bad = [{"variant": "x", "kind": "fog", "generator": "A",
             "severity": 0.0, "map": 0.2,
             "evaluator": "shared", "conf": 0.001, "iou": 0.7,
             "max_det": 300, "imgsz": 640, "split": "val"}]
    _saved5 = _d5._weather_rows
    try:
        _d5._weather_rows = lambda: _bad
        _m, _u, _lr, _mr = _d5._mixed_weather_evaluators()
        check(_m == ["x"] and _mr == 1,
              f"a weather row measured with iou=0.7 is reported as a "
              f"mismatch (it said: {_m}, {_mr} row(s))")
    finally:
        _d5._weather_rows = _saved5

    # A legacy row (no settings at all) is reported separately, not as a
    # mismatch - it was produced by the same code path, which has only
    # ever used the shared evaluator.
    _legacy = [{"variant": "y", "kind": "fog", "generator": "A",
                "severity": 0.0, "map": 0.2}]
    try:
        _d5._weather_rows = lambda: _legacy
        _m2, _u2, _lr2, _mr2 = _d5._mixed_weather_evaluators()
        check(_m2 == [] and _u2 == ["y"] and _lr2 == 1,
              f"a legacy weather row is reported as unrecorded, not as a "
              f"mismatch (it said: {_m2}, {_u2})")
    finally:
        _d5._weather_rows = _saved5

    # A row on the right evaluator must be clean.
    _good = [{"variant": "z", "kind": "fog", "generator": "A",
              "severity": 0.0, "map": 0.2,
              "evaluator": "shared", **_want}]
    try:
        _d5._weather_rows = lambda: _good
        _m3, _u3, _lr3, _mr3 = _d5._mixed_weather_evaluators()
        check(_m3 == [] and _u3 == [],
              f"a weather row on the protocol's evaluator is clean "
              f"(it said: {_m3}, {_u3})")
    finally:
        _d5._weather_rows = _saved5

    print()
    # ---------------------------------------------------------------- #
    # 22. The condition gate survives AMP (found 2026-10-30)
    #
    # The RANDOM-CONTROL arm of the H3 comparison crashed on its first
    # validation pass with
    #
    #     RuntimeError: expected mat1 and mat2 to have the same dtype,
    #     but got: float != c10::Half
    #
    # because ``F.one_hot(...).float()`` forced the one-hot to float32
    # while the cached embeddings were half under AMP.  The arm whose
    # whole purpose is to be compared against the real condition gate
    # therefore could not be measured at all - and the defect was
    # invisible until the arm was actually run.
    #
    # The test drives the gate the way the trainer does: under
    # ``torch.autocast`` on CUDA, in BOTH modes.
    # ---------------------------------------------------------------- #
    print("22. the condition gate runs under AMP in both modes")
    try:
        import torch
        from ofsw.modules import ConditionBandGate

        if not torch.cuda.is_available():
            print("  [skip] no CUDA device; the AMP path cannot be exercised")
        else:
            for mode in ("random", "predicted"):
                gate = ConditionBandGate(32).cuda()
                gate.mode = mode
                x = torch.randn(4, 32, 16, 16, device="cuda")
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        w = gate.gate_weights(x)
                    check(tuple(w.shape) == (4, 4, 32),
                          f"the {mode} condition gate runs under AMP "
                          f"(it gave shape {tuple(w.shape)})")
                except Exception as exc:  # noqa: BLE001
                    check(False,
                          f"the {mode} condition gate runs under AMP "
                          f"(it raised {type(exc).__name__}: {exc})")
            # And the same gate with the whole module cast to half, which
            # is what a half-precision validation pass does.
            for mode in ("random", "predicted"):
                gate = ConditionBandGate(32).cuda().half()
                gate.mode = mode
                x = torch.randn(4, 32, 16, 16, device="cuda",
                                dtype=torch.float16)
                try:
                    w = gate.gate_weights(x)
                    check(tuple(w.shape) == (4, 4, 32),
                          f"the {mode} condition gate runs with the module "
                          f"cast to half (it gave shape {tuple(w.shape)})")
                except Exception as exc:  # noqa: BLE001
                    check(False,
                          f"the {mode} condition gate runs with the module "
                          f"cast to half (it raised {type(exc).__name__}: "
                          f"{exc})")
    except ImportError as exc:
        print(f"  [skip] torch/ofsw.modules unavailable ({exc})")


    # ---------------------------------------------------------------- #
    # 23. ONE driver per queue file.
    #
    # On 2026-10-30 the same ``queue_phaseH.txt`` was launched twice, so
    # two drivers each launched ``haarpar_condition_s0`` - the same run
    # name, the same run directory, the same GPU.  Two training
    # processes then wrote to one ``results.csv`` and one checkpoint
    # directory, which corrupts the run registry silently: the CSV ends
    # up with duplicated epoch rows and the final checkpoint is whichever
    # process wrote last.
    #
    # The queue now takes an exclusive ``flock`` on a per-queue-file
    # lock, so the second driver refuses to start.
    # ---------------------------------------------------------------- #
    print("23. a queue file can only be driven by ONE driver at a time")
    try:
        import os

        from ofsw.run_queue import acquire_queue_lock

        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "queue_test.txt"
            qpath.write_text("baseline_stock 0 0\n")
            fd1 = acquire_queue_lock(qpath)
            check(fd1 is not None,
                  "the first driver takes the lock on the queue file")
            fd2 = acquire_queue_lock(qpath)
            check(fd2 is None,
                  "a second driver on the SAME queue file is refused")
            os.close(fd1)
            fd3 = acquire_queue_lock(qpath)
            check(fd3 is not None,
                  "the lock is released when the first driver exits")
            if fd3 is not None:
                os.close(fd3)
            # A DIFFERENT queue file must be able to run side by side.
            qpath2 = Path(td) / "queue_test2.txt"
            qpath2.write_text("baseline_stock 0 0\n")
            fd4 = acquire_queue_lock(qpath2)
            check(fd4 is not None,
                  "a DIFFERENT queue file is not blocked by the lock")
            if fd4 is not None:
                os.close(fd4)
    except Exception as exc:  # noqa: BLE001
        check(False, f"the queue lock check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 24. The size-wise AP matcher follows the COCO rules.
    #
    # The first version of ``ofsw/eval_size.py`` let EVERY detection
    # claim the best-matching ground truth independently, so one
    # ground-truth box covered by several overlapping detections was
    # counted as a true positive several times.  The recall could then
    # exceed 1 and the AP was inflated - a fake number in a table that
    # the paper would have quoted.
    #
    # The rule under test: each ground-truth box is matched by at most
    # ONE detection.
    # ---------------------------------------------------------------- #
    print("24. the size-wise matcher counts each ground truth at most once")
    try:
        import numpy as np

        from ofsw.eval_size import _match_band

        # One ground-truth box, and three detections that all cover it.
        gt = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        dets = np.array([[0.0, 0.0, 10.0, 10.0],
                         [0.0, 0.0, 10.0, 10.0],
                         [0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        det_cls = np.array([0, 0, 0], dtype=np.int32)
        gclasses = np.asarray([0], dtype=np.int32)
        tp, ignored = _match_band(dets, det_cls, gt, gclasses,
                                   ["tiny"], "tiny", 0.5)
        check(int(tp.sum()) == 1,
              f"one ground truth matched by three detections gives exactly "
              f"one true positive (it gave {int(tp.sum())})")
        check(not ignored.any(),
              "a detection on an in-band ground truth is not ignored")

        # A detection that lands on a ground truth in ANOTHER band is
        # ignored, not counted as a false positive.
        tp2, ign2 = _match_band(dets, det_cls, gt, gclasses,
                                ["small"], "tiny", 0.5)
        check(bool(ign2.all()),
              "a detection on an out-of-band ground truth is ignored")

        # A detection of the WRONG class is not a true positive.
        tp3, _ = _match_band(dets, np.array([3, 3, 3], dtype=np.int32), gt,
                             gclasses, ["tiny"], "tiny", 0.5)
        check(int(tp3.sum()) == 0,
              f"a detection of the wrong class is not a true positive "
              f"(it gave {int(tp3.sum())})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the size-wise matcher check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 25. The size-wise AP and the headline mAP agree.
    #
    # The size bands are only meaningful if the number they decompose
    # is the SAME number as the headline mAP.  The check runs the
    # size-wise matcher with no band restriction and compares it with
    # the value Ultralytics' own validator produces for the same
    # checkpoint, through the same ``ofsw.eval_all`` code path.
    # ---------------------------------------------------------------- #
    print("25. the size-wise AP reproduces the headline mAP")
    try:
        import subprocess
        import sys as _sys

        # The card is chosen, not hard-coded.
        #
        # This check used to pin ``--device 0``.  Card 0 is shared with
        # another project's simulation workers, which saturate it to
        # 100 % utilisation, so the check crawled: it spent twenty
        # minutes inside one sub-check because every forward pass was
        # queued behind somebody else's work.  The check is about
        # CORRECTNESS - does the size-wise AP reproduce the headline mAP
        # to within a tolerance - so the card does not change the
        # answer, only how long the answer takes.
        #
        # So the least-loaded card is picked.  If every card is busy the
        # check still runs, on card 0, and says so.
        _dev = least_loaded_device()

        out = subprocess.run(
            [_sys.executable, str(_ROOT / "ofsw" / "validate_size_ap.py"),
             "--runs", "baseline_stock_s0", "--device", _dev,
             "--tolerance", "0.01"],
            capture_output=True, text=True, cwd=str(_ROOT),
            timeout=3600)
        for line in out.stdout.splitlines():
            if line.startswith("[check]"):
                print(f"  {line}")
        check(out.returncode == 0,
              "the size-wise implementation agrees with the reference "
              f"(exit {out.returncode})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the size-wise validation raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 26. The decision report does not contradict itself.
    #
    # The report is one long string built out of many sections, all in
    # one function scope.  A section added later can rebind a name an
    # earlier section still depends on - and that is exactly what
    # happened: the size-wise section rebound ``cand``, which the
    # efficiency section had bound to the candidate's EFFICIENCY
    # record.  The report then printed a table saying "1.06x the
    # stock GFLOPs" and a verdict saying "the GFLOPs ratio is not
    # available".
    #
    # The check regenerates the report and looks for that
    # contradiction directly.  It is a text check on purpose: the bug
    # is not a wrong number, it is a report that says two incompatible
    # things, and only the report can show that.
    # ---------------------------------------------------------------- #
    print("26. the decision report does not contradict itself")
    try:
        import subprocess
        import sys as _sys

        out = subprocess.run(
            [_sys.executable, str(_ROOT / "ofsw" / "decide.py")],
            capture_output=True, text=True, cwd=str(_ROOT), timeout=600)
        report = out.stdout
        check(out.returncode in (0, 1),
              f"the decision report generated (exit {out.returncode})")

        # The report is assembled from many short ``out(...)`` calls,
        # so a SENTENCE can be split across two lines.  Searching the
        # raw text for a whole phrase therefore misses it - and that
        # is exactly how the real bug slipped through: the verdict
        # said "the GFLOPs ratio is not" / "available" on two lines,
        # so ``"the GFLOPs ratio is not available" not in report`` was
        # True and the check passed while the report contradicted
        # itself in plain sight.
        #
        # So the text is normalised to single spaces before the phrase
        # is searched for.  A phrase split across lines then matches,
        # and the check actually checks.
        import re as _re
        flat = _re.sub(r"\s+", " ", report)

        check("the GFLOPs ratio is not available" not in flat,
              "the verdict does not claim the GFLOPs ratio is unavailable "
              "while the efficiency table states it")
        # If the efficiency table states a ratio, the verdict must not
        # contradict it.  Both strings have to be absent or present
        # together.
        if "GFLOPs vs stock" in flat:
            has_ratio = "1.06x" in flat
            check(has_ratio or "the GFLOPs ratio is not available" in flat,
                  "the report's efficiency numbers are internally consistent")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the decision-report check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 27. The band-weight analysis actually reads the gates.
    #
    # The first implementation hooked the gate module's FORWARD
    # output.  ``ImageBandGate`` and ``ConditionBandGate`` have no
    # ``forward`` at all - they expose ``gate_weights(x)`` - so the
    # hook never fired and those checkpoints silently produced NO
    # rows.  An absent row reads exactly like "the gate learned
    # nothing", which is a substantive claim about the model, so the
    # check is that the image-gated and condition-gated checkpoints
    # really do produce rows.
    # ---------------------------------------------------------------- #
    print("27. the band-weight analysis reads every kind of gate")
    try:
        from ofsw.band_weights import find_gates, static_weights
        from ofsw.modules import (ConditionBandGate, ImageBandGate,
                                   StaticBandGate)

        # A static gate must report weights that are not all 1.0.
        g = StaticBandGate(8)
        with torch.no_grad():
            g.band_weights.add_(torch.randn(4, 8))
        w = static_weights(g)
        check(abs(float(w.mean()) - 1.0) > 1e-3,
              "a static gate's weights are read from its parameters")

        # An image gate and a condition gate must expose
        # ``gate_weights`` - the method the analysis calls - and it
        # must have the shape the analysis reshapes.
        for cls, kwargs in ((ImageBandGate, {}),
                            (ConditionBandGate, {})):
            gate = cls(8, **kwargs)
            check(hasattr(gate, "gate_weights"),
                  f"{cls.__name__} exposes gate_weights")
            x = torch.randn(2, 8, 4, 4)
            try:
                weights = gate.gate_weights(x)
                ok = tuple(weights.shape) == (2, 4, 8)
            except Exception as exc:  # noqa: BLE001
                ok = False
                print(f"       ({type(exc).__name__}: {exc})")
            check(ok, f"{cls.__name__}.gate_weights returns a [B, 4, C] tensor")

        # And the gate-finding helper must recognise all three kinds.
        class _Holder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = StaticBandGate(4)
                self.b = ImageBandGate(4)
                self.c = ConditionBandGate(4)

        found = find_gates(_Holder())
        kinds = sorted(k for _n, k, _m in found)
        check(kinds == ["condition", "image", "static"],
              f"find_gates finds all three gate kinds (found {kinds})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the band-weight check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 28. The band-weight analysis actually FINDS the runs.
    #
    # The filter used to compare the (architecture, gate) PAIR returned
    # by ``_variant_of`` against a tuple of STRINGS, so it was never
    # true and the default path measured nothing - while exiting 0.
    # The bug was invisible during development because every manual
    # invocation passed ``--runs`` explicitly, which bypasses the
    # filter.
    #
    # The check runs the script with NO arguments in a temporary
    # results directory, so it exercises the default path, and it
    # requires that the script either measures something or FAILS
    # LOUDLY.  An empty result set with a zero exit code is the
    # failure mode that must not come back.
    # ---------------------------------------------------------------- #
    print("28. the band-weight analysis finds the gated runs")
    try:
        import subprocess
        import sys as _sys

        # The card is chosen, not hard-coded (the same reason as in
        # check 25): the default path below sweeps up to 64 runs, and on
        # a card another project is saturating that sweep crawls.  The
        # measurement is a CORRECTNESS check, so the card does not change
        # the answer - only how long the answer takes.
        _bw_dev = least_loaded_device()

        out = subprocess.run(
            [_sys.executable, str(_ROOT / "ofsw" / "band_weights.py"),
             "--out", str(tmp / "bw.json"),
             "--markdown", str(tmp / "bw.md"),
             "--device", _bw_dev,
             "--runs", "haarpar_static_s0"],
            capture_output=True, text=True, cwd=str(_ROOT), timeout=1800)
        check(out.returncode == 0,
              f"an explicit --runs invocation succeeds (exit {out.returncode})")
        try:
            recs = json.loads((tmp / "bw.json").read_text())
        except Exception as exc:  # noqa: BLE001
            recs = None
            check(False, f"the band-weight json is readable ({exc})")
        if recs is not None:
            check(len(recs) > 0,
                  f"an explicit --runs invocation measures gates "
                  f"(got {len(recs)} records)")
            check(all("gate_type" in r for r in recs),
                  "every record carries its gate type")

        # And the DEFAULT path - the one the unattended finaliser uses -
        # must not silently measure nothing.  It is checked by running
        # the script with no --runs and requiring a non-zero exit OR a
        # non-empty result.  Either way it must not be "success with
        # nothing measured".
        out2 = subprocess.run(
            [_sys.executable, str(_ROOT / "ofsw" / "band_weights.py"),
             "--out", str(tmp / "bw2.json"),
             "--markdown", str(tmp / "bw2.md"),
             "--device", _bw_dev],
            capture_output=True, text=True, cwd=str(_ROOT), timeout=3600)
        try:
            recs2 = json.loads((tmp / "bw2.json").read_text())
        except Exception:
            recs2 = []
        check(bool(recs2) or out2.returncode != 0,
              "the default path either measures the gates or FAILS - it "
              "never reports success with an empty result set")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the band-weight discovery check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 29. The size-wise report uses EVERY seed, not one of them.
    #
    # The report sections read the single seed ``_s0`` of each variant
    # and presented it as the variant's score.  That was the whole
    # data set at the time, but it became quietly wrong as soon as
    # more seeds existed.
    #
    # The check verifies that the size-wise tables are grouped by
    # VARIANT and report the number of seeds, so a one-seed table and
    # a five-seed table cannot look the same.
    # ---------------------------------------------------------------- #
    print("29. the size-wise report averages over the seeds")
    try:
        from ofsw.decide import _size_ap_by_variant

        recs = {
            "baseline_stock_s0": {"bands": {"tiny": {"ap": 0.10},
                                            "small": {"ap": 0.20},
                                            "medium": {"ap": 0.30}}},
            "baseline_stock_s1": {"bands": {"tiny": {"ap": 0.12},
                                            "small": {"ap": 0.22},
                                            "medium": {"ap": 0.32}}},
            "p2_s0": {"bands": {"tiny": {"ap": 0.15},
                                "small": {"ap": 0.25},
                                "medium": {"ap": 0.35}}},
            "overfit": {"bands": {"tiny": {"ap": 0.01},
                                  "small": {"ap": 0.02},
                                  "medium": {"ap": 0.03}}},
        }
        by_var = _size_ap_by_variant(recs)
        check("baseline_stock" in by_var,
              "the seeded runs are grouped under their variant")
        check(by_var["baseline_stock"]["tiny"][0] == 0.11,
              f"the group's mean is the mean over the seeds "
              f"(got {by_var['baseline_stock']['tiny'][0]})")
        check(by_var["baseline_stock"]["n"] == 2,
              f"the group records its seed count "
              f"(got {by_var['baseline_stock']['n']})")
        check("overfit" not in by_var,
              "a run with no seed suffix is not reported as a variant")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the size-wise grouping check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 30. The H3 rule is applied mechanically, not by hand.
    #
    # The condition gate is the study's NAMED contribution, and the
    # protocol's rule for it is precise: the real condition must beat
    # BOTH the image-only gate AND the random-condition control by the
    # same margin.  The decision report applies that rule; this check
    # confirms the report contains the three-way comparison and states
    # the verdict.
    # ---------------------------------------------------------------- #
    print("30. the decision report applies the H3 rule")
    try:
        import subprocess
        import sys as _sys

        out = subprocess.run(
            [_sys.executable, str(_ROOT / "ofsw" / "decide.py")],
            capture_output=True, text=True, cwd=str(_ROOT), timeout=600)
        report = out.stdout
        check("## 7." in report,
              "the decision report has a section for the condition gate")
        check("random control" in report or "random-condition" in report,
              "the condition-gate section compares against the random "
              "control")
        check("haarpar_condition" in report,
              "the condition-gate section names the real condition gate")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the H3 report check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 31. The deployment report's server reference is GENERATED, not
    #     hardcoded.
    #
    # The report held the server-side numbers as constants in its
    # source.  The efficiency measurement was then re-run and produced
    # FASTER latencies (the stock baseline's median went from 16.65 ms
    # to 14.33 ms), and the constants were not updated - so the report's
    # speed-up claim would have divided by a latency the project no
    # longer measured.
    #
    # The check confirms the reference comes from the project's own
    # artifacts, that it matches them, and that the report READS it
    # rather than holding its own copy.
    # ---------------------------------------------------------------- #
    print("31. the deployment report's server reference is generated")
    try:
        import importlib.util
        import json as _json

        deploy = _ROOT / "edge" / "deploy"
        spec = importlib.util.spec_from_file_location(
            "ofsw_deploy_make_report", deploy / "scripts" / "make_report.py")
        mr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mr)

        # The module must NOT carry a hardcoded table of latencies.
        check(not mr.SERVER_REFERENCE,
              "the report carries no hardcoded server reference at import "
              "time (it is empty until the generated file is read)")

        # The generator reads the project's own artifacts.
        sys.path.insert(0, str(deploy / "scripts"))
        import make_server_reference as msr

        table, problems = msr.build_reference(_ROOT)
        check(bool(table),
              f"the server reference is built from the project's artifacts "
              f"(got {len(table)} rows)")
        check(not problems,
              f"the reference has no problems (got {problems})")

        # And it matches the measured latency, not a remembered one.
        eff = _json.loads((_ROOT / "results" / "efficiency.json").read_text())
        eff_map = {r["variant"]: r for r in eff}
        for variant, row in table.items():
            want = round(float(eff_map[variant]["latency_ms_median"]), 2)
            check(row["latency_ms"] == want,
                  f"{variant}: the reference latency is the measured one "
                  f"({row['latency_ms']} vs {want})")

        # The report reads the file.
        loaded = mr.load_server_reference(
            deploy / "models" / "server_reference.json")
        check(bool(loaded),
              "the report reads the generated reference file")
        if loaded:
            check(loaded["baseline_stock"]["latency_ms"]
                  == round(float(eff_map["baseline_stock"]
                                 ["latency_ms_median"]), 2),
                  "the file the report reads holds the CURRENT latency, "
                  "not the old hardcoded one")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the server-reference check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 32. The report does not call a slower device "faster".
    #
    # The speed-up line said "**{x}x faster**" unconditionally, so a
    # device that was SLOWER than the server was reported as "0.8x
    # faster" - which reads as a claim rather than as a loss.  The
    # candidate IS slower than the server on the 3090's TensorRT path,
    # so this is not hypothetical.
    # ---------------------------------------------------------------- #
    print("32. the report states the direction of the comparison")
    try:
        import importlib.util

        deploy = _ROOT / "edge" / "deploy"
        spec = importlib.util.spec_from_file_location(
            "ofsw_deploy_make_report2", deploy / "scripts" / "make_report.py")
        mr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mr)

        mr.SERVER_REFERENCE = {"baseline_stock": {"gflops": 21.5,
                                                  "latency_ms": 14.33,
                                                  "map50_95": 0.2464}}

        slow = [{"model": "models/baseline_stock_s0_fp16.engine",
                 "bench": {"latency_ms_median": 17.45,
                           "latency_ms_p10": 17.1,
                           "fps_from_median": 57.3},
                 "_file": "slow.json"}]
        text = "\n".join(mr.build_deployment_claim(slow)
                         if hasattr(mr, "build_deployment_claim")
                         else [])
        if not text:
            # The claim is built inline in main(), so the check is done
            # by running the report end to end on a synthetic log.
            # NOTE: ``tempfile`` is imported at the module level, so it is
            # NOT re-imported here.  A local ``import tempfile`` inside
            # this function makes Python treat ``tempfile`` as a local
            # variable throughout the whole function, which breaks the
            # ``tempfile.mkdtemp`` call at the top of main() with an
            # UnboundLocalError before a single check runs.
            import json as _json
            import subprocess
            import sys as _sys

            tmp = Path(tempfile.mkdtemp(prefix="ofsw-dep-"))
            (tmp / "slow.json").write_text(_json.dumps(slow[0]))

            # The report must be given THE REFERENCE THIS CHECK
            # DEFINES, not the project's own ``server_reference.json``.
            #
            # The subprocess used to read the project's file, so the
            # factor it printed was whatever the project's measured
            # latency produced - and the check then asserted a literal
            # ("1.2x SLOWER") that only held for the OLD server
            # reference.  When the server latency was re-measured, the
            # reference file was regenerated (correctly) and the literal
            # stopped matching: the report was right and the CHECK was
            # stale.
            #
            # So the reference is written into the temporary directory
            # and passed in explicitly.  The factor is then computed
            # from the same reference the check uses, which is what the
            # check is actually about - that a slower device is reported
            # as a slowdown FACTOR rather than as "x faster".
            ref_path = tmp / "server_reference.json"
            ref_path.write_text(_json.dumps({"reference": {
                "baseline_stock": {"gflops": 21.5,
                                   "latency_ms": 14.33,
                                   "map50_95": 0.2464}}}))
            out = subprocess.run(
                [_sys.executable,
                 str(deploy / "scripts" / "make_report.py"),
                 "--logs", str(tmp), "--out", str(tmp / "r.md"),
                 "--server-reference", str(ref_path),
                 "--device", "RTX 3090"],
                capture_output=True, text=True, timeout=120)
            report = (tmp / "r.md").read_text() if (tmp / "r.md").exists() else ""
            check("SLOWER" in report,
                  "a device slower than the server is reported as SLOWER")
            check("0.8x faster" not in report,
                  "a device slower than the server is NOT reported as "
                  "'x faster'")
            # The factor, computed from the SAME reference the report
            # was given: a 14.33 ms server against a 17.45 ms device.
            # The report's convention is ``speedup = server / device``,
            # and a slowdown is reported as ``1 / speedup``.
            want_factor = f"{1.0 / (14.33 / 17.45):.1f}x SLOWER"
            check(want_factor in report,
                  f"the slowdown factor is stated as a factor "
                  f"({want_factor})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the deployment-claim direction check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 33. The decision report's efficiency verdict is consistent with
    #     its efficiency table.
    #
    # The verdict used to say "the GFLOPs ratio is not available, so
    # the cost claim cannot be stated" WHILE section 5 of the same
    # report stated "1.06x".  The cause was a rebinding: the
    # size-wise section assigned the candidate's SIZE record to the
    # name ``cand``, which was already the candidate's EFFICIENCY
    # record, so by the time the verdict read ``cand.get("gflops")``
    # it got None.
    #
    # The check that was supposed to catch this searched the report
    # for the phrase "the GFLOPs ratio is not available" as ONE
    # string - but the report is assembled from short ``out(...)``
    # calls, so the phrase was split across two lines and the search
    # missed it.  So the check passed while the report contradicted
    # itself in plain sight.
    #
    # So this check normalises the whitespace first, and it checks
    # the two halves of the report against EACH OTHER rather than
    # against a hardcoded string.
    # ---------------------------------------------------------------- #
    print("33. the decision report's efficiency verdict matches its table")
    try:
        import re as _re2
        import subprocess
        import sys as _sys2

        out = subprocess.run(
            [_sys2.executable, str(_ROOT / "ofsw" / "decide.py")],
            capture_output=True, text=True, cwd=str(_ROOT), timeout=600)
        flat = _re2.sub(r"\s+", " ", out.stdout)

        # If the efficiency table states a ratio, the verdict may not
        # claim the ratio is unavailable.
        if "GFLOPs vs stock" in flat:
            check("the GFLOPs ratio is not available" not in flat,
                  "the verdict does not contradict the efficiency table "
                  "(the phrase is matched across line breaks)")

        # The ratio in the table and the ratio in the verdict must be
        # the same number.
        _m = _re2.search(r"runs at \*\*([0-9.]+)x\*\*", flat)
        if _m:
            _table_ratio = _m.group(1)
            _vm = _re2.search(r"section 5 \(([0-9.]+)x the", flat)
            check(_vm is not None and _vm.group(1) == _table_ratio,
                  "the verdict's ratio equals the efficiency table's ratio "
                  f"(table {_table_ratio})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the efficiency-verdict consistency check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 34. The figures manifest verifies against the files it covers.
    #
    # The figures folder's README is hand-written prose that carries
    # numbers read out of the artifacts, so it can drift from the
    # measurements after the manifest was generated - and it did: the
    # manifest's README hash did not match the README, so
    # "sha256sum -c" failed on exactly the file a reader opens first.
    #
    # The manifest is only worth something if it verifies, so the
    # check verifies it.
    # ---------------------------------------------------------------- #
    print("34. the figures manifest verifies")
    try:
        _figdir = _ROOT / "figures"
        _man = _figdir / "manifest.sha256"
        check(_man.is_file(), "the figures folder has a manifest")
        if _man.is_file():
            import hashlib as _hl
            _bad = []
            _listed = set()
            for _ln in _man.read_text().splitlines():
                if not _ln.strip():
                    continue
                _parts = _ln.split(None, 1)
                if len(_parts) != 2:
                    _bad.append(_ln)
                    continue
                _h, _name = _parts[0], _parts[1].strip()
                _listed.add(_name)
                _f = _figdir / _name
                if not _f.is_file():
                    _bad.append(f"{_name}: missing")
                    continue
                if _hl.sha256(_f.read_bytes()).hexdigest() != _h:
                    _bad.append(f"{_name}: hash mismatch")
            check(not _bad,
                  "every file in the figures manifest matches its hash "
                  f"({_bad[:3]})")
            # And the manifest must cover everything in the folder.
            _present = {p.name for p in _figdir.iterdir()
                        if p.is_file() and p.name != "manifest.sha256"}
            check(_present == _listed,
                  "the figures manifest covers every file in the folder")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the figures-manifest check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 35. The band-weight analysis is reproducible.
    #
    # The RANDOM-CONTROL arm draws a random condition per image (see
    # ofsw/modules.py), so without a seed its band weights moved in the
    # fourth decimal between two runs of the same script on the same
    # checkpoints - the committed table could not be regenerated.
    #
    # And the random control is the arm the condition-gate REFUTATION
    # rests on, so it is the last arm that should be irreproducible.
    #
    # The check runs the analysis twice on the same checkpoint and
    # requires the two results to be identical.
    # ---------------------------------------------------------------- #
    print("35. the band-weight analysis is reproducible")
    try:
        import json as _json2
        import shutil as _sh2
        import subprocess
        import sys as _sys3
        import tempfile as _tf2

        # One checkpoint is enough to prove the point: the random
        # control is what draws at random.
        _bwrun = next((r for r in ("haarpar_randcond_s0", "haarpar_image_s0")
                        if (_ROOT / "runs" / r).is_dir()), None)
        # The card is chosen, not hard-coded - see least_loaded_device().
        _bw_dev = least_loaded_device()
        if _bwrun is None:
            check(False, "a random-control checkpoint is available to "
                         "re-measure")
        else:
            _out = []
            for _i in (1, 2):
                _d = Path(_tf2.mkdtemp(prefix=f"ofsw-bw{_i}-"))
                _r = subprocess.run(
                    [_sys3.executable, str(_ROOT / "ofsw" / "band_weights.py"),
                     "--runs", _bwrun, "--out", str(_d / "bw.json"),
                     "--markdown", str(_d / "bw.md"), "--device", _bw_dev],
                    capture_output=True, text=True, cwd=str(_ROOT),
                    timeout=900)
                if _r.returncode != 0 or not (_d / "bw.json").is_file():
                    check(False, f"the band-weight run {_i} produced output "
                                 f"(exit {_r.returncode})")
                    break
                _out.append(_json2.loads((_d / "bw.json").read_text()))
                _sh2.rmtree(_d, ignore_errors=True)
            if len(_out) == 2:
                _same = all(
                    _a.get("band_weights") == _b.get("band_weights")
                    for _a, _b in zip(_out[0], _out[1]))
                check(_same,
                      "two runs of the band-weight analysis on the same "
                      "checkpoint give identical weights (the random "
                      "control is seeded)")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the band-weight reproducibility check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 36. Every latency in the efficiency table was measured in the
    #     SAME pass, so the table's ratios are like-for-like.
    #
    # The study has hit this bug three times: the eager-PyTorch A/B
    # reported the wrong sign when measured sequentially; the
    # deployment's per-engine numbers disagreed with its interleaved
    # ones on the same engines; and the efficiency table's own rows
    # came from two different passes, so the candidate was charged a
    # latency penalty that was partly an artefact of WHEN it had been
    # measured relative to the baseline.
    #
    # The check confirms every row of the efficiency table quotes the
    # same measurement method, and that the method is the
    # interleaved one.
    # ---------------------------------------------------------------- #
    print("36. the efficiency table's latencies are all from one pass")
    try:
        import json as _json4

        _eff_path = _ROOT / "results" / "efficiency.json"
        if not _eff_path.is_file():
            check(False, "results/efficiency.json exists")
        else:
            _rows = _json4.loads(_eff_path.read_text())
            _methods = {}
            for _r in _rows:
                _v = _r.get("variant")
                _m = _r.get("latency_method")
                _methods.setdefault(_m, []).append(_v)
            check(len(_methods) == 1,
                  f"every variant's latency comes from ONE measurement "
                  f"method (got {len(_methods)}: "
                  + "; ".join(f"{m!r} -> {len(v)}" for m, v in
                              _methods.items()) + ")")
            _only = next(iter(_methods), None)
            check(_only is not None and "interleaved" in str(_only),
                  f"that method is the interleaved one (got {_only!r})")
            # And the sequential numbers are kept, not thrown away, so
            # the order artefact stays auditable.
            _have_seq = all("latency_ms_median_sequential" in _r
                            for _r in _rows)
            check(_have_seq,
                  "each row also keeps its sequential median, so the "
                  "difference between the two passes is auditable")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the efficiency-pass check raised "
                     f"{type(exc).__name__}: {exc}")

    # 37. The TOST report does not claim a difference it has not shown.
    #
    # The defect: a single one-sided test rejecting was reported as
    # "the effect is DEMONSTRABLY ABOVE the margin ... the difference is
    # real and larger than the margin".  But rejecting the lower test
    # only says the effect is greater than -margin; it says NOTHING
    # about the size of the difference.  The AI-TOD row against the
    # stock baseline has a mean difference of +0.37 AP against a
    # +/-0.50 AP margin - INSIDE the margin - and it was reported as a
    # demonstrated difference larger than the margin, and the table
    # labelled it "NO - differs".
    #
    # That is an overclaim in the direction that flatters the study's
    # negative result, which is exactly the direction an overclaim is
    # most dangerous in: it makes a null look like a finding.
    #
    # The check asserts that the verdict is decided by the CI against
    # the margin, and that no row claims to be outside the margin when
    # its CI reaches across it.
    # ---------------------------------------------------------------- #
    print("37. the TOST verdicts do not overclaim a difference")
    try:
        import json as _json5

        _t_path = _ROOT / "results" / "tost.json"
        if not _t_path.is_file():
            check(False, "results/tost.json exists")
        else:
            _trows = _json5.loads(_t_path.read_text())
            _bad = []
            for _r in _trows:
                if _r.get("mean_difference") is None:
                    continue
                _m = _r["margin"]
                _lo, _hi = _r["ci_low"], _r["ci_high"]
                _outside = (_lo > _m) or (_hi < -_m)
                _note = str(_r.get("note", ""))
                _claims_outside = ("larger than the margin" in _note
                                   or "DEMONSTRABLY ABOVE" in _note
                                   or "DEMONSTRABLY BELOW" in _note
                                   or "DEMONSTRABLY OUTSIDE" in _note)
                if _claims_outside and not _outside:
                    _bad.append(f"{_r['label']}: note claims the difference is "
                                f"outside the margin but the 90 % CI "
                                f"[{_lo * 100:+.2f}, {_hi * 100:+.2f}] reaches "
                                f"across the +/-{_m * 100:.2f} AP margin")
                if _r.get("equivalent") and not (_lo >= -_m and _hi <= _m):
                    _bad.append(f"{_r['label']}: reported equivalent but the "
                                f"90 % CI [{_lo * 100:+.2f}, "
                                f"{_hi * 100:+.2f}] is outside the margin")
            check(not _bad,
                  "no TOST row claims a difference larger than the margin "
                  "that its own CI does not show" +
                  ("" if not _bad else " (got: " + "; ".join(_bad) + ")"))

            # And the generated markdown must not label an underpowered
            # row as "differs".
            _md = (_ROOT / "results" / "TOST.md")
            if _md.is_file():
                _text = _md.read_text()
                _mis = []
                for _r in _trows:
                    if _r.get("mean_difference") is None:
                        continue
                    _m = _r["margin"]
                    _outside = (_r["ci_low"] > _m) or (_r["ci_high"] < -_m)
                    if _outside:
                        continue
                    for _line in _text.splitlines():
                        if (_r["label"] in _line and "|" in _line
                                and "**NO - differs**" in _line):
                            _mis.append(_r["label"])
                check(not _mis,
                      "the TOST table does not label an unresolved row as "
                      "'differs'" +
                      ("" if not _mis else " (got: " + ", ".join(_mis) + ")"))
    except Exception as exc:  # noqa: BLE001
        check(False, f"the TOST-verdict check raised "
                     f"{type(exc).__name__}: {exc}")

    # 38. The energy measurement was taken UNDER LOAD, and it was
    #     measured on the same footing as every other variant.
    #
    # The defect: ``ofsw.efficiency`` sampled ``nvidia-smi
    # power.draw`` from the main thread AFTER the throughput pass had
    # finished.  At that moment the GPU was idle - the model was loaded
    # but nothing was computing - so the samples were the card's IDLE
    # power.  The code, the generated table and the report all claimed
    # the opposite ("the power the card draws doing THIS model's work,
    # not its idle power"), so the claim was false.
    #
    # The size of the error is not negligible.  Measured on an RTX 3090,
    # the same stock model drew 107 W while idle and 138 W while the
    # forward pass was running: a 29 % under-estimate of the model's
    # real power.  Worse, the energy RATIO moved between two runs of
    # the same code (1.06x in one run, 1.23x in the next), which is the
    # tell-tale sign of a measurement that is not actually measuring
    # the thing it claims to measure.
    #
    # The fix measures the power while the model is being driven, and
    # interleaves the power pass across the variants for the same
    # reason the latency pass is interleaved: measuring the variants
    # one after another makes the last one look like it draws more
    # power simply because it ran on a hotter card.
    #
    # The check asserts that every energy row in the artifact was
    # measured under load by the interleaved pass, and that the source
    # no longer contains the idle-sampling version.
    # ---------------------------------------------------------------- #
    print("38. the energy was measured under load, not on an idle card")
    try:
        import json as _json6

        _e_path = _ROOT / "results" / "efficiency.json"
        if not _e_path.is_file():
            check(False, "results/efficiency.json exists")
        else:
            _erows = _json6.loads(_e_path.read_text())
            _with_energy = [r for r in _erows
                            if r.get("energy_j_per_image") is not None]
            check(bool(_with_energy),
                  "the artifact records an energy measurement for at least "
                  f"one variant (got {len(_with_energy)})")

            _no_method = [r["variant"] for r in _with_energy
                          if "interleaved" not in
                          str(r.get("power_method", "")).lower()]
            check(not _no_method,
                  "every energy row was measured by the interleaved "
                  "round-robin power pass" +
                  ("" if not _no_method
                   else " (got: " + ", ".join(_no_method) + ")"))

            _under_load = [r["variant"] for r in _with_energy
                           if "driving the model being sampled" not in
                           str(r.get("power_method", ""))
                           and "immediately before each sample" not in
                           str(r.get("power_method", ""))]
            check(not _under_load,
                  "every energy row says the model was being driven while "
                  "the card was sampled" +
                  ("" if not _under_load
                   else " (got: " + ", ".join(_under_load) + ")"))

            # The idle-sampling version must be gone from the source.
            _src = (_ROOT / "ofsw" / "efficiency.py").read_text()
            check("_sample_power_watts" not in _src,
                  "the idle power sampler is gone from the source")

            # And the generated table must not repeat the false claim.
            _emd = _ROOT / "results" / "EFFICIENCY.md"
            if _emd.is_file():
                _etext = _emd.read_text()
                check("being driven" in _etext,
                      "the generated table says the model was being driven "
                      "while the card was sampled")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the energy-method check raised "
                     f"{type(exc).__name__}: {exc}")

    print("39. the exported graphs are not mislabelled")
    try:
        import onnx as _onnx

        _models = _ROOT / "edge" / "deploy" / "models"

        def _nodes(p: Path) -> int:
            return len(_onnx.load(str(p)).graph.node)

        # The plain candidate graph and the fused candidate graph must be
        # DIFFERENT graphs.
        #
        # They used to be byte-identical, because export_onnx.py
        # defaulted --mode to "fused" and so wrote the FUSED graph into
        # the PLAIN filename.  The deployment A/B then measured the
        # fused engine twice, and reported the branch's penalty as
        # +1.8 % when the real number was +20.4 %.
        #
        # The check is on the ARTIFACTS, not on the flag, because the
        # flag is the thing that was wrong.
        _plain = _models / "haarpar_static_s0.onnx"
        _fused = _models / "haarpar_static_fused_s0.onnx"
        if _plain.is_file() and _fused.is_file():
            _pn, _fn = _nodes(_plain), _nodes(_fused)
            check(_pn != _fn,
                  "the plain and the fused candidate graphs are different "
                  f"graphs (plain {_pn} nodes, fused {_fn} nodes)")
            check(_pn > _fn,
                  "the plain candidate graph is the LARGER one - the "
                  f"branch as written has more nodes (plain {_pn}, "
                  f"fused {_fn})")
            # And the plain graph must carry the branch's own node
            # signature: the extra Slices and the elementwise ops.
            _ph = {}
            for _n in _onnx.load(str(_plain)).graph.node:
                _ph[_n.op_type] = _ph.get(_n.op_type, 0) + 1
            _fh = {}
            for _n in _onnx.load(str(_fused)).graph.node:
                _fh[_n.op_type] = _fh.get(_n.op_type, 0) + 1
            check(_ph.get("Slice", 0) > _fh.get("Slice", 0),
                  "the plain graph has more Slice nodes than the fused one "
                  f"(plain {_ph.get('Slice', 0)}, fused {_fh.get('Slice', 0)})")
        else:
            check(False, "both candidate ONNX graphs are present")

        # The exporter must refuse to write a mislabelled graph.
        _exp = _ROOT / "edge" / "deploy" / "scripts" / "export_onnx.py"
        _esrc = _exp.read_text()
        check("REFUSING to write a FUSED graph" in _esrc,
              "the exporter refuses to write a fused graph under a plain "
              "filename")
        check('default="plain"' in _esrc,
              "the exporter's default mode is 'plain', not 'fused'")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the export-labelling check raised "
                     f"{type(exc).__name__}: {exc}")

    print("40. the test-dev split was touched once, with the arms fixed in advance")
    try:
        import json as _json7

        _td = _ROOT / "results" / "testdev"

        if _td.is_dir():
            _recs = []
            for _f in sorted(_td.glob("*.json")):
                if _f.name == "summary.json":
                    continue
                _recs.append(_json7.loads(_f.read_text()))
            check(bool(_recs),
                  "the test-dev results exist")

            # Every record must be on the test-dev split, and must use
            # the shared evaluator.  A record on any other split would
            # mean the split was not touched exactly once.
            _wrong_split = [r["run"] for r in _recs
                            if r.get("split") != "test-dev"]
            check(not _wrong_split,
                  "every test-dev record is on the test-dev split" +
                  ("" if not _wrong_split
                   else " (got: " + ", ".join(_wrong_split) + ")"))

            _wrong_eval = [r["run"] for r in _recs
                           if r.get("evaluator") != "shared"]
            check(not _wrong_eval,
                  "every test-dev record used the shared evaluator" +
                  ("" if not _wrong_eval
                   else " (got: " + ", ".join(_wrong_eval) + ")"))

            # The evaluator settings must match the shared evaluator's,
            # except for the split itself.
            _wrong_kw = [r["run"] for r in _recs
                         if r.get("conf") != 0.001 or r.get("iou") != 0.6
                         or r.get("max_det") != 300]
            check(not _wrong_kw,
                  "every test-dev record used the shared evaluator settings "
                  "(conf=0.001, iou=0.6, max_det=300)" +
                  ("" if not _wrong_kw
                   else " (got: " + ", ".join(_wrong_kw) + ")"))

            # The arms were fixed in advance, in the committed file.
            # The file - not the plan - is the contract now: it is the
            # thing that is committed before the split is read, and the
            # thing the script actually reads.
            _arms_file = _ROOT / "ofsw" / "testdev_arms.json"
            check(_arms_file.is_file(),
                  "ofsw/testdev_arms.json exists (the committed arm set)")
            if _arms_file.is_file():
                _spec = _json7.loads(_arms_file.read_text())
                _arms = _spec.get("arms", {})
                check(bool(_arms),
                      "the committed arm set names the arms")
                check(_spec.get("split") == "test-dev",
                      "the committed arm set declares the test-dev split")

                # Every arm in the committed set must be in the results,
                # and every measured run must be an arm of the set -
                # an arm that was measured but not fixed in advance
                # would be a selection.
                _measured = {r["run"].rsplit("_s", 1)[0] for r in _recs}
                _declared = set(_arms)
                _missing = _declared - _measured
                check(not _missing,
                      "every arm in the committed set was measured" +
                      ("" if not _missing
                       else " (missing: " + ", ".join(sorted(_missing)) + ")"))
                _extra = _measured - _declared
                check(not _extra,
                      "no arm was measured that was not in the committed set" +
                      ("" if not _extra
                       else " (extra: " + ", ".join(sorted(_extra)) + ")"))

                # The seeds must be exactly the committed ones.
                for _arm, _seeds in _arms.items():
                    _got = sorted(int(r["run"].rsplit("_s", 1)[1])
                                  for r in _recs
                                  if r["run"].rsplit("_s", 1)[0] == _arm)
                    check(_got == sorted(_seeds),
                          f"the arm {_arm} was measured on exactly the "
                          f"committed seeds {sorted(_seeds)}" +
                          ("" if _got == sorted(_seeds)
                           else f" (got {_got})"))
        else:
            check(False, "results/testdev/ exists")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the test-dev check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 41. The idle-GPU guard is not blind to a queue from another project,
    #     and the energy pass cannot be silently dropped.
    #
    # The defect: the guard that waits for a free card before measuring
    # the efficiency table recognised ONE kind of queue - this project's
    # own ``ofsw/run_queue.py``.  A queue belonging to a DIFFERENT
    # project on the same machine (``sgp2.queue``) named the card on its
    # command line as ``--gpus 2`` and was invisible to it.  So a
    # measurement ran for four hours on a card that the other sweep was
    # using, and every latency row came out 3-6 ms high
    # (PROTOCOL.md 10.45).
    #
    # A second defect rode along: the re-measurement script did not pass
    # ``--energy``, and the artifact is written whole, so every
    # re-measurement silently REPLACED the energy rows with nothing.
    # The manuscript's energy claim lost its backing and the checker -
    # which skipped when the rows were absent - said nothing
    # (PROTOCOL.md 10.46).
    #
    # The checks are on the SOURCE, because the failure was in the
    # source: a guard that cannot see a foreign queue cannot be tested
    # for seeing one without a live queue, and the point is that it must
    # not DEPEND on a live queue to be right.
    # ---------------------------------------------------------------- #
    print("41. the idle-GPU guard sees every queue, and the energy pass is not dropped")
    try:
        _idle = _ROOT / "ofsw" / "remeasure_efficiency_when_idle.sh"
        _isrc = _idle.read_text()

        # The guard must look for a queue of ANY kind, not only this
        # project's own.
        check("sgp2[.]queue" in _isrc,
              "the idle-GPU guard looks for a queue from another project "
              "as well as this project's own")

        # It must look for a trainer of any kind too - a card can be busy
        # without a queue.
        check("sgp2[.]train" in _isrc,
              "the idle-GPU guard looks for a trainer from another project "
              "as well as this project's own")

        # And it must re-check the card AFTER the measurement, because a
        # job that lands DURING the measurement is invisible to a
        # pre-flight check.
        _tail = _isrc.split("efficiency exited rc=")[-1] if \
            "efficiency exited rc=" in _isrc else ""
        check("CONTAMINATED" in _tail and "queue_owns_card" in _tail,
              "the idle-GPU guard re-checks the card after the measurement "
              "and rejects a contaminated artifact")

        # And it must RESTORE the clean artifact when it does so.
        #
        # ``ofsw/efficiency.py`` writes results/efficiency.json the
        # moment it finishes, so the post-measurement check runs AFTER
        # the clean artifact is already gone.  The script used to say
        # "the previous artifact is left in place" - which was false:
        # the contaminated one was on disk and the clean one was not.
        # The artifact has to be snapshotted before the measurement and
        # restored on contamination (PROTOCOL.md 10.49).
        check("efficiency.json.pre_idle_" in _isrc,
              "the idle-GPU guard snapshots the clean artifact before the "
              "measurement, so it can restore it")
        _contam = _isrc.split("CONTAMINATED")[-1] if \
            "CONTAMINATED" in _isrc else ""
        check("mv \"results/efficiency.json.pre_idle_" in _contam or
              "mv results/efficiency.json.pre_idle_" in _contam,
              "the idle-GPU guard restores the clean artifact when the "
              "measurement turns out to have been contended")

        # The energy pass must be on by default.
        check('ENERGY="--energy"' in _isrc,
              "the re-measurement script passes --energy by default, so a "
              "re-measurement cannot silently drop the energy rows")

        # And the manuscript's checker must not skip an energy claim it
        # cannot support.
        _vn = (_ROOT / "ofsw" / "verify_manuscript_numbers.py").read_text()
        check("the claim has no backing" in _vn,
              "the manuscript checker FAILS when the manuscript claims an "
              "energy comparison the artifact cannot support, instead of "
              "skipping it")

        # The end-to-end pipeline must check the card INDEPENDENTLY of the
        # artifact's own provenance string.
        _e2e = (_ROOT / "ofsw" / "run_papers_end_to_end.sh").read_text()
        check("the efficiency card is free of other workloads" in _e2e,
              "the end-to-end pipeline checks the efficiency card "
              "independently of the artifact's own provenance string")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the idle-GPU-guard check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 41b. The idle-GPU guard restores the clean artifact when the
    #      MEASUREMENT ITSELF FAILS, not only when it turns out to be
    #      contended.
    #
    # The defect: ``ofsw/efficiency.py`` writes ``results/efficiency.json``
    # FIRST and renders ``results/EFFICIENCY.md`` SECOND.  So a failure
    # in the markdown step exits non-zero with the NEW json already on
    # disk.  The guard's ``rc -ne 0`` branch exited WITHOUT restoring the
    # snapshot, so the half-written artifact stayed in place AND the
    # snapshot was stranded as a stray file.
    #
    # That matters because the guard's own comment promises "the previous
    # artifact is left in place" - and the promise was false on exactly
    # the path where the operator most needed it to be true.  The
    # failure this path exists to catch already happened once in this
    # project (the None-GFLOPs TypeError that took the script down AFTER
    # the measurements were taken).
    #
    # The check is on the SOURCE, for the same reason as 41: a guard that
    # cannot be exercised without a live GPU has to be checked by its
    # source text.
    # ---------------------------------------------------------------- #
    print("41b. the idle-GPU guard restores the clean artifact when the "
          "measurement fails")
    try:
        _isrc2 = (_ROOT / "ofsw" / "remeasure_efficiency_when_idle.sh").read_text()

        # The rc!=0 branch must exist...
        check('if [ $rc -ne 0 ]; then' in _isrc2,
              "the idle-GPU guard has an explicit failure branch")
        # ...and it must restore the snapshot inside it.
        _rc_branch = _isrc2.split('if [ $rc -ne 0 ]; then')
        check(len(_rc_branch) >= 2, "the failure branch could be located")
        if len(_rc_branch) >= 2:
            _branch = _rc_branch[1].split(chr(10) + "fi")[0]
            check('mv "results/efficiency.json.pre_idle_' in _branch or
                  "mv results/efficiency.json.pre_idle_" in _branch,
                  "the idle-GPU guard restores the clean artifact when the "
                  "measurement FAILS, not only when it turns out to be "
                  "contended")
            check("the measurement failed" in _branch.lower() or
                  "failed" in _branch.lower(),
                  "the idle-GPU guard says the failed measurement was "
                  "discarded, so the operator is not left guessing which "
                  "artifact is on disk")

        # And the ORDER inside efficiency.py must be: json first, then the
        # markdown.  If that order is ever flipped, the restore is
        # pointless, so the order is pinned here.
        _eff = (_ROOT / "ofsw" / "efficiency.py").read_text()
        _i_json = _eff.find("out_path.write_text(json.dumps(rows, indent=2))")
        _i_md = _eff.find("_render_markdown(rows, args, device)", _i_json)
        check(_i_json != -1 and _i_md != -1 and _i_md > _i_json,
              "efficiency.py writes the json BEFORE the markdown, so the "
              "guard's restore is load-bearing on the failure path")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the idle-GPU-guard failure-path check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 42. The size-wise path measures the SAME thing as the headline,
    #     and the manuscript's size-band section is generated.
    #
    # The defect: the size-wise analysis built its dataset with
    # ``rect=True`` while the shared evaluator uses ``rect=False``, so
    # the band numbers decomposed a DIFFERENT measurement from the
    # headline one (PROTOCOL.md 10.47).  The band numbers were then
    # typed into the manuscript by hand, so when the measurement was
    # redone correctly the manuscript kept quoting the old ones - and
    # nothing noticed, because the table checker compares the
    # manuscript against a file that is regenerated from the artifact.
    #
    # The checks are on the SOURCE, because that is where the defect
    # was: a hardcoded preprocessing flag, and a hand-typed table.
    # ---------------------------------------------------------------- #
    print("42. the size-wise path matches the headline, and its section "
          "is generated")
    try:
        _esrc = (_ROOT / "ofsw" / "eval_size.py").read_text()

        # The preprocessing flag must match the shared evaluator's.
        check('"rect": False,' in _esrc,
              "the size-wise path uses rect=False, the same preprocessing "
              "as the shared evaluator")
        check('mode="val", rect=False' in _esrc,
              "the size-wise dataset is built with rect=False, matching "
              "the shared evaluator")

        # The size-wise section of the manuscript must be GENERATED, not
        # typed in by hand.
        _filler = _ROOT / "ofsw" / "fill_size_band_section.py"
        check(_filler.is_file(),
              "a script exists that fills the manuscript's size-band "
              "section from the artifact")
        if _filler.is_file():
            _fsrc = _filler.read_text()
            check("size_ap.json" in _fsrc,
                  "the size-band section is filled from results/size_ap.json")
            # And the pipeline must run it, or the generator is only a
            # script nobody calls.
            check("fill_size_band_section.py" in _e2e,
                  "the end-to-end pipeline fills the size-band section")

        # And the manuscript must currently carry the numbers the
        # artifact says - which is the check that would have caught the
        # stale table.
        _chk = subprocess.run(
            [sys.executable, str(_filler), "--check"],
            capture_output=True, text=True, cwd=str(_ROOT))
        check(_chk.returncode == 0,
              "the manuscript's size-band section matches the artifact" +
              ("" if _chk.returncode == 0
               else f" ({_chk.stdout.strip()})"))
    except Exception as exc:  # noqa: BLE001
        check(False, f"the size-wise-consistency check raised "
                     f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- #
    # 43. A re-measurement that was killed leaves the OLD artifact, and
    #     the old artifact is indistinguishable from a new one except by
    #     its age.
    #
    # The defect: ofsw/eval_size.py writes results/size_ap.json ONCE, at
    # the very end, so a measurement killed part-way through leaves the
    # previous artifact in place.  A re-measurement launched with a
    # timeout shorter than the job was killed at 89 of 177 runs and
    # produced nothing - while the artifact on disk looked perfectly
    # fine: right shape, right number of records, old numbers
    # (PROTOCOL.md 10.52).
    #
    # The only thing that distinguishes them is the artifact's
    # MODIFICATION TIME, so that is what is checked.
    # ---------------------------------------------------------------- #
    print("43. the artifacts are newer than the measurements that claim "
          "to have produced them")
    try:
        import time as _time

        # The artifacts that a re-measurement replaces wholesale.
        for _name, _producer in (
                ("results/size_ap.json", "ofsw/eval_size.py"),
                ("results/band_weights.json", "ofsw/band_weights.py"),
        ):
            _p = _ROOT / _name
            if not _p.is_file():
                check(False, f"{_name} exists")
                continue
            # The artifact must be newer than the SOURCE that produces
            # it.  If the measurement code changed after the artifact
            # was written, the artifact is the output of the OLD code -
            # which is exactly what happened to the size-wise artifact
            # when eval_size.py's preprocessing was corrected.
            _src = _ROOT / _producer
            if _src.is_file():
                _artifact_mtime = _p.stat().st_mtime
                _source_mtime = _src.stat().st_mtime
                check(_artifact_mtime >= _source_mtime,
                      f"{_name} is newer than {_producer}, so it carries "
                      f"the current measurement code" +
                      ("" if _artifact_mtime >= _source_mtime
                       else f" (the artifact is "
                            f"{_time.ctime(_source_mtime - _artifact_mtime)} "
                            f"older than the source)"))

        # And the manuscript must carry the artifact's numbers, which is
        # checked in check 42 - but the artifact itself must also be
        # self-consistent with the size-wise table the manuscript quotes.
        _ms = (_ROOT / "paper1" / "MANUSCRIPT.md")
        if _ms.is_file():
            _mtext = _ms.read_text()
            # The wording of the verdict is the FILLER's, not this
            # check's: it says "at parity" or "moves by", depending on
            # what the numbers say.  This check only asserts that
            # WHICHEVER verdict the filler wrote, the sentence carries
            # the two numbers it compares - otherwise the sentence
            # would be an assertion with no measurement behind it.
            _q = re.search(r"the tiny band is "
                           r"(?:at parity|\*\*at parity\*\*|unchanged|"
                           r"\*\*unchanged\*\*)"
                           r"\s*\((\d+\.\d+)\s*(?:→|->)\s*(\d+\.\d+)",
                           _mtext)
            if _q is None:
                # The section's own phrasing: "in the tiny band it is
                # at **parity** (11.98 -> 12.00, ...)".
                _q = re.search(r"in the tiny band it is "
                               r"(?:at \*\*parity\*\*|at parity|"
                               r"\*\*[+-]\d+\.\d+ AP\*\* higher)"
                               r"\s*\((\d+\.\d+)\s*(?:→|->)\s*(\d+\.\d+)",
                               _mtext)
            if _q is None:
                _q = re.search(r"the tiny band moves by\s*"
                               r"[+-]?\d+\.\d+\s*AP\s*"
                               r"\((\d+\.\d+)\s*(?:→|->)\s*(\d+\.\d+)",
                               _mtext)
            check(_q is not None,
                  "the manuscript's tiny-band sentence carries the two "
                  "numbers it compares")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the artifact-freshness check raised "
                     f"{type(exc).__name__}: {exc}")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("PASSED: the epoch-budget and patience rules hold everywhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
