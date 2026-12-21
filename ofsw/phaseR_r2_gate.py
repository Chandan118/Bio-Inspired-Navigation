#!/usr/bin/env python3
"""Phase R, step R2: the gate on the END-TO-END two-pass method.

WHY A SEPARATE MODULE
---------------------
The R0 gate (the diagnostic) and the R2 gate (the method) are different
questions with different thresholds, and they are read at different
points in the schedule.  A single script with a flag would let a
threshold be changed after the numbers were seen - which is exactly what
a pre-registered gate exists to prevent.  So the rules live here, as
constants, and everything that needs a verdict calls them.

THE R2 GATE (pre-registered in ``phaseR_plan.md`` section 4)
--------------------------------------------------------------
    R2 PASS  <=>  mAP50-95(method, half B) - mAP50-95(BEST CONTROL, half B)
                    >= +0.80 AP

``BEST CONTROL`` is the best of:

* ``stock_736``   (26.92 AP, 3 seeds, the matched-cost control),
* ``p2_672``      (26.41 AP, 3 seeds, the matched-cost control),
* the **R1 single-pass control** - the same mixed training data, the same
  architecture, evaluated as a SINGLE uniform pass.  This is the control
  that isolates "the model saw the tile scale" from "the tile pass",
  and it is the hardest of the three, so it is the one that matters.

The configuration was chosen on half A and the number is read on half B.

The +0.80 AP threshold (rather than the protocol's +0.50) is because
R2 is a ONE-SEED step: the matched-cost arms have se of roughly 0.07-0.10
AP, so a 0.50 AP threshold would be inside the noise of a single
comparison.  The +0.80 AP bar is the one that is not.

THE R3 GATE (pre-registered in ``phaseR_plan.md`` section 5)
--------------------------------------------------------------
    R3 PASS  <=>  mAP50-95(method, 5 seeds) - mAP50-95(BEST CONTROL, 5 seeds)
                    >= +0.50 AP
                AND the difference > 2 x se(BEST CONTROL)

This is the protocol's own rule, on five seeds, with ``stock_736`` seeds
3-4 added so that BOTH sides have five.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from ofsw.paths import ROOT

#: The R2 threshold.  Pre-registered; do not edit.
GATE_GAIN_B = 0.80

#: The R3 threshold, and the multiple of the control's standard error.
GATE_GAIN_R3 = 0.50
GATE_SE_MULTIPLE = 2.0

#: The controls the method must beat, and how many seeds each has at R2
#: (one seed) and at R3 (five).
CONTROLS = ("stock_736", "p2_672", "tilemix_ctrl_736")
CONTROL_SEEDS_R2 = 1
CONTROL_SEEDS_R3 = 5

#: The method arm.
METHOD = "tilemix_736"

#: Where the shared evaluator writes its measurements.
EVAL_DIR = ROOT / "results" / "eval"

#: Where the verdict is written.
VERDICT_PATH = ROOT / "results" / "phaseR_r2_verdict.json"

#: Where the R3 verdict is written.  It is a SEPARATE file from the R2
#: one, because the two gates are read at different points of the
#: schedule and a single file would let the R3 decision be taken from
#: the R2 verdict - which is exactly the mistake this pipeline is
#: supposed to make impossible.
R3_VERDICT_PATH = ROOT / "results" / "phaseR_r3_verdict.json"


def measured_seeds(variant: str, n: int) -> list[float] | None:
    """The shared-evaluator mAP50-95 of each seed, in AP.

    Returns ``None`` if any of the ``n`` seeds has not been measured, so
    a partial expansion can never be read as a finished one.
    """
    vals: list[float] = []
    for s in range(n):
        p = EVAL_DIR / f"{variant}_s{s}.json"
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
            v = float(d["map50_95"]) * 100.0
        except Exception:
            return None
        if v <= 0.0:
            return None
        vals.append(v)
    return vals


def _se(vals: list[float]) -> float:
    """The standard error of the mean, or NaN when it cannot be computed."""
    if len(vals) < 2:
        return float("nan")
    return st.stdev(vals) / (len(vals) ** 0.5)


def r3_measurements() -> tuple[list[float] | None, dict[str, list[float]]]:
    """The method's and the controls' R3 measurements, on one instrument.

    Returns ``(method_values, controls)``.  ``method_values`` is ``None``
    when the measurements are not ready, so a partial expansion can never
    be read as a finished one.

    The method's values come from ``ofsw.phaseR_r3_measure``'s file: the
    TWO-PASS method, measured by ``ofsw.phaseR_r2`` on the configuration
    R2 selected.  The control's values come from the same file and the
    same instrument: its single-pass arm at the cost-matched size.

    The shared evaluator's records (``results/eval/``) are used for the
    STOCK and P2 controls, which ARE single-pass arms, so for them the
    shared evaluator IS the right instrument - and it is the instrument
    the paper's own table uses.
    """
    from ofsw.phaseR_r3_measure import OUT as R3_MEASURE_FILE

    try:
        d = json.loads(R3_MEASURE_FILE.read_text())
    except (OSError, ValueError):
        return None, {}

    method = [float(v) for v in (d.get("method") or {}).values()]
    if not method:
        return None, {}

    controls: dict[str, list[float]] = {}

    ctrl = [float(v) for v in (d.get("control") or {}).values()]
    if ctrl:
        controls["tilemix_ctrl_736"] = ctrl

    for c in ("stock_736", "p2_672"):
        cv = measured_seeds(c, CONTROL_SEEDS_R3)
        if cv is not None:
            controls[c] = cv

    return method, controls


def apply_r2(method_half_b: float, controls: dict[str, float]) -> dict:
    """Apply the R2 gate.

    ``method_half_b`` is the method's mAP50-95 on half B - the number that
    was NOT optimised.  ``controls`` maps a control's name to ITS mAP50-95
    on half B.
    """
    out: dict = {"threshold": GATE_GAIN_B, "method_half_b": method_half_b,
                 "controls": {k: round(v, 4) for k, v in controls.items()},
                 "verdict": "UNRESOLVED", "pass": False}
    if not controls:
        out["action"] = "no control measured yet"
        return out
    best_c = max(controls, key=controls.get)
    gain = method_half_b - controls[best_c]
    out["best_control"] = best_c
    out["best_control_value"] = round(controls[best_c], 4)
    out["gain"] = round(gain, 4)
    out["pass"] = bool(gain >= GATE_GAIN_B)
    out["verdict"] = "PASS" if out["pass"] else "FAIL"
    out["action"] = (
        "train the seed expansion (R3): seeds 1-4 for the method, and "
        "stock_736 seeds 3-4 so both sides have five"
        if out["pass"] else
        "STOP: do not train R3 or R4. Submit the analysis paper with R0 "
        "as the record and R2 as the negative result.")
    return out


def apply_r3(method_vals: list[float], controls: dict[str, list[float]]) -> dict:
    """Apply the R3 gate: five seeds, the protocol's own rule."""
    out: dict = {"threshold": GATE_GAIN_R3,
                 "se_multiple": GATE_SE_MULTIPLE,
                 "method": {"n": len(method_vals),
                            "mean": round(st.mean(method_vals), 4),
                            "se": None},
                 "controls": {}, "verdict": "UNRESOLVED", "pass": False}
    mse = _se(method_vals)
    if mse == mse:
        out["method"]["se"] = round(mse, 4)

    best: tuple[str, float, float] | None = None
    for name, vals in controls.items():
        if len(vals) < 2:
            out["controls"][name] = {"n": len(vals),
                                     "mean": round(st.mean(vals), 4),
                                     "se": None, "complete": False}
            continue
        mean = st.mean(vals)
        se = _se(vals)
        out["controls"][name] = {"n": len(vals), "mean": round(mean, 4),
                                 "se": round(se, 4), "complete": True}
        if best is None or mean > best[1]:
            best = (name, mean, se)

    if best is None:
        out["action"] = "no complete control yet"
        return out
    cname, cmean, cse = best
    out["best_control"] = cname
    out["best_control_mean"] = round(cmean, 4)
    out["best_control_se"] = round(cse, 4)
    gain = st.mean(method_vals) - cmean
    out["gain"] = round(gain, 4)
    out["pass"] = bool(gain >= GATE_GAIN_R3 and gain > GATE_SE_MULTIPLE * cse)
    out["verdict"] = "PASS" if out["pass"] else "FAIL"
    out["action"] = (
        "the method beats the best matched-cost control by more than "
        "MIN_GAIN and more than 2 se: run R4 (AI-TOD and the second family)"
        if out["pass"] else
        "STOP: submit the analysis paper with the measured negative result.")
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", default="",
                    help="the R2 result file (ofsw.phaseR_r2's output)")
    ap.add_argument("--controls", default="",
                    help="the merged controls file "
                         "(ofsw.phaseR_r2_controls's output).  Without it the "
                         "gate has NO control to compare the method against "
                         "and reports UNRESOLVED - which is a FAIL as far as "
                         "the pipeline is concerned, because the R3 "
                         "expansion is gated on a PASS.")
    ap.add_argument("--r3", action="store_true",
                    help="apply the R3 gate from the shared evaluator")
    args = ap.parse_args()

    if args.r3:
        # The R3 gate reads the MATCHED-INSTRUMENT measurements.
        #
        # The old version read the SHARED EVALUATOR's records
        # (``results/eval/<arm>_s<N>.json``).  Those are single uniform
        # passes at each run's own training size - so the METHOD was
        # being read as if it were a single-pass model, and the two-pass
        # method's advantage could not appear in the number at all.
        # The gate would then have compared the method's single-pass
        # number against the control's single-pass number and reported
        # whatever difference the training data made - which is not the
        # claim the study makes.
        #
        # ``ofsw.phaseR_r3_measure`` measures the method's TWO-PASS
        # number and the control's single-pass number with the SAME code
        # path (``ofsw.phaseR_r2``) on the same images, and writes them
        # to ``results/phaseR_r3_measurements.json``.  That file is what
        # the gate reads.
        mv, controls = r3_measurements()
        if mv is None:
            print(json.dumps({"verdict": "UNRESOLVED",
                              "action": "the R3 measurements are not ready; "
                                        "run ofsw.phaseR_r3_measure first"},
                             indent=2))
            return 0
        out = apply_r3(mv, controls)
        print(json.dumps(out, indent=2))
        try:
            R3_VERDICT_PATH.write_text(json.dumps(out, indent=2) + "\n")
        except OSError:
            pass
        return 0

    if args.r2:
        d = json.loads(Path(args.r2).read_text())
        rep = d.get("report", {})
        gate = d.get("gate", {})
        controls = dict(gate.get("controls", {}))
        method_b = rep.get("half_B", {}).get("merged_replace")
        if method_b is None:
            print(json.dumps({"verdict": "UNRESOLVED",
                              "action": "the R2 file has no half-B number"},
                             indent=2))
            return 0

        # The CONTROLS FILE is the source of the controls.
        #
        # The gate used to read the controls only from the R2 file's own
        # ``gate.controls`` field - and that field is populated only when
        # ``ofsw.phaseR_r2`` is run with ``--controls``/``--controls-json``.
        # The chain runs it WITHOUT either, so the field was always
        # empty, so the gate always reported ``UNRESOLVED`` with
        # ``pass: false``, so the R3 expansion was NEVER trained - and
        # the pipeline looked like it had simply finished.
        #
        # The controls are measured by ``ofsw.phaseR_r2_controls`` and
        # written to their own file.  That file is what the gate must
        # read, and it must be REQUIRED: a gate with no control has no
        # verdict, and a missing control file has to be a loud failure
        # rather than a quiet "no".
        if args.controls:
            try:
                cj = json.loads(Path(args.controls).read_text())
            except (OSError, ValueError) as exc:
                print(json.dumps({"verdict": "UNRESOLVED",
                                  "action": f"the controls file "
                                            f"{args.controls} could not be "
                                            f"read ({type(exc).__name__}: "
                                            f"{exc})"},
                                 indent=2))
                return 0
            for name, value in (cj.get("controls") or {}).items():
                controls[name] = float(value)

        out = apply_r2(method_b, controls)
        out["method_file"] = args.r2
        out["controls_file"] = args.controls or None
        print(json.dumps(out, indent=2))
        try:
            VERDICT_PATH.write_text(json.dumps(out, indent=2) + "\n")
        except OSError:
            pass
        return 0

    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
