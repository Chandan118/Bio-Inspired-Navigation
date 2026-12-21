#!/usr/bin/env python3
"""Phase R, step R4: the gate on the OTHER DATASET and the OTHER FAMILY.

WHY A SEPARATE MODULE
----------------------
    The R2 and R3 gates are pre-registered thresholds with a specific
    meaning, and they are read at specific points of the schedule.  The
    R4 gate has the SAME thresholds (phaseR_plan.md section 6: "the same
    gate on both") but is applied to a DIFFERENT dataset and a DIFFERENT
    detector family - and those two have their own cost budgets, their own
    controls and their own arm names.

    A threshold that can move after the measurement is not a threshold, so
    the R4 thresholds are imported from ``ofsw.phaseR_r2_gate`` rather
    than written out again here.  There is exactly ONE place where
    "+0.80 AP" is written down.

WHAT THE GATE IS
----------------
    R4 PASS (on a dataset)  <=>  mAP50-95(method, half B)
                                 - mAP50-95(BEST CONTROL, half B)
                                 >= +0.80 AP

    The same rule as R2, because the plan says "the same gate on both".
    The R4 gate is one-seed, exactly like R2: it is a DECISION INPUT, not
    a paper number.  The paper's headline gate is the R3 gate.

    For the second family the gate is a GENERALITY check on one seed, so
    it is reported as such and the same +0.80 AP threshold is used.  It
    is NOT a five-seed claim.

THE CONTROLS
------------
    On AI-TOD the controls are the AI-TOD matched-cost arms
    (``stock_736aitod`` at 736 px, 31.92 GFLOPs, and ``p2_672aitod`` at
    672 px, 33.56 GFLOPs) plus the AI-TOD single-pass control trained on
    the same tile-mix data (``tilemix_ctrl_736aitod``).

    On the second family the control is the second family's single-pass
    control (``tilemix_ctrl_736yolo11``) - the same recipe, evaluated as
    one uniform pass - plus the family's own P2 reference where it
    exists.

Usage::

    python3 -m ofsw.phaseR_r4_gate --dataset aitod \\
        --method results/phaseR_r4_aitod_method.json \\
        --control results/phaseR_r4_aitod_control.json \\
        --stock results/phaseR_r4_aitod_stock736.json \\
        --p2 results/phaseR_r4_aitod_p2672.json \\
        --out results/phaseR_r4_aitod_verdict.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ofsw.paths import ROOT
from ofsw.phaseR_r2_gate import GATE_GAIN_B

#: The primary merge, and the arm the gate is read on.  ``merged_replace``
#: is the method's intent (the tile pass is authoritative where it ran).
PRIMARY_ARM = "merged_replace"

#: The single-pass control's arm in each R2 result file.
#:
#: The control is TRAINED at 736 px (the plan's wording), but the
#: cost-matched INFERENCE size in the P2 architecture is 672 px (at
#: 736 px the P2 model measures 40.84 GFLOPs, 17 % over the budget).
#: So the control is read at 672 px, which is the cost-matched number.
#:
#: BUT the matched size is a property of the ARCHITECTURE, and the second
#: detector family is a different architecture.  The measured GFLOPs of
#: ``yolo11_p2_1280_s0`` (ofsw.phaseR_costs) are:
#:
#:   672 px -> 31.86 GF  (-5.09 %)  just OUTSIDE the +-5 % tolerance
#:   704 px -> 34.98 GF  (+4.20 %)  INSIDE it
#:
#: So in the second family the cost-matched single pass is 704 px.  Reading
#: that family's control at 672 px would compare the method against a
#: control that is CHEAPER than the budget allows - an unfair comparison
#: in the method's favour, which is the direction that would inflate the
#: headline number.  So the control arm is chosen from the MEASURED costs
#: in the result file, not hardcoded.
CONTROL_ARM = "uniform_672"

#: The candidate single-pass arms, in the order they are preferred.
#:
#: The FIRST one that is within the cost tolerance of the budget wins.
#: The order is a tie-break: the smallest over-budget-free one, so a
#: family with an exact match gets it.
CONTROL_ARM_CANDIDATES = ("uniform_672", "uniform_704", "uniform_736",
                          "uniform_640")

#: The stock control's own arm: the STOCK architecture's matched-cost
#: size, which IS 736 px for that architecture (31.92 GFLOPs).
STOCK_ARM = "uniform_736"


def load(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def half_b(d: dict | None, arm: str) -> float | None:
    """The half-B mAP50-95 of one arm in one R2 result file."""
    if not d:
        return None
    try:
        return float(d["configs"][arm]["half_B"][PRIMARY_ARM])
    except Exception:
        return None


def cost_matched_arm(d: dict | None) -> str:
    """The single-pass arm whose MEASURED cost is within the budget.

    The cost is read from the result file itself, which measured it on the
    real checkpoint.  So the arm is the one that is actually cost-matched
    for THIS architecture, rather than one hardcoded for the first
    family.

    If no candidate is within the tolerance - which would mean the
    measurement is broken - the first candidate is returned, and the
    gate's own output records the arm it used and its cost, so the
    reader can see it.
    """
    if not d:
        return CONTROL_ARM
    cfgs = d.get("configs") or {}
    budget = d.get("budget_gflops")
    if not budget:
        return CONTROL_ARM
    for name in CONTROL_ARM_CANDIDATES:
        c = cfgs.get(name)
        if not c:
            continue
        if c.get("within_budget"):
            return name
    return CONTROL_ARM


def apply_gate(method_b: float | None,
               controls: dict[str, float]) -> dict:
    """Apply the R4 gate on one dataset or family."""
    out: dict = {"threshold": GATE_GAIN_B, "method_half_b": method_b,
                 "controls": {k: round(v, 4) for k, v in controls.items()},
                 "verdict": "UNRESOLVED", "pass": False}
    if method_b is None:
        out["action"] = "the method's half-B number was not measured"
        return out
    if not controls:
        out["action"] = "no control measured yet"
        return out
    best_c = max(controls, key=controls.get)
    gain = method_b - controls[best_c]
    out["best_control"] = best_c
    out["best_control_value"] = round(controls[best_c], 4)
    out["gain"] = round(gain, 4)
    out["pass"] = bool(gain >= GATE_GAIN_B)
    out["verdict"] = "PASS" if out["pass"] else "FAIL"
    out["action"] = (
        "the method clears the pre-registered bar on this dataset/family"
        if out["pass"] else
        "STOP: do not train further. Submit the analysis paper with the "
        "measured negative result.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--family", default="yolov12")
    ap.add_argument("--method", required=True)
    ap.add_argument("--control", default="")
    ap.add_argument("--stock", default="")
    ap.add_argument("--p2", default="")
    ap.add_argument("--out", default=str(ROOT / "results" /
                                         "phaseR_r4_verdict.json"))
    args = ap.parse_args()

    method = load(args.method)
    controls: dict[str, float] = {}
    detail: dict[str, dict] = {}

    # The control's own single pass, from the control's result file.
    #
    # The control's arm is CHOSEN BY ITS MEASURED COST, because the
    # cost-matched size is a property of the architecture and the second
    # detector family is a different one.  See ``cost_matched_arm``.
    for name, path, arm in (("tilemix_ctrl", args.control, None),
                            ("stock_736", args.stock, STOCK_ARM),
                            ("p2_672", args.p2, None)):
        if not path:
            continue
        d = load(path)
        if arm is None:
            arm = cost_matched_arm(d)
        v = half_b(d, arm)
        if v is None:
            continue
        controls[name] = v
        cfg = d["configs"].get(arm, {})
        detail[name] = {"value": round(v, 4), "run": d.get("run"),
                         "arm": arm, "gflops": cfg.get("gflops"),
                         "within_budget": cfg.get("within_budget")}

    method_b = half_b(method, "uniform_672")
    # The method's own two-pass number, on the configuration that was
    # SELECTED on half A.  The gate is read on half B, and the selected
    # configuration is the method's own - so the gate reads the report's
    # half-B number, not a uniform arm.
    selected = (method or {}).get("report", {}).get("selected")
    if selected:
        try:
            method_b = float(method["configs"][selected]["half_B"]
                             [PRIMARY_ARM])
        except Exception:
            pass

    # The method's own two-pass configuration has to be within the budget
    # too.  If the SELECTED configuration is outside it, the comparison
    # is not cost-matched and the gate must not report a clean number
    # without saying so.
    selected_cfg = (method or {}).get("configs", {}).get(selected or "", {})
    method_cost_ok = bool(selected_cfg.get("within_budget"))

    out = apply_gate(method_b, controls)
    out["dataset"] = args.dataset
    out["family"] = args.family
    out["detail"] = detail
    out["method_file"] = args.method
    out["selected_config"] = selected
    out["method_gflops"] = selected_cfg.get("gflops")
    out["method_within_budget"] = method_cost_ok
    if not method_cost_ok:
        out["warning"] = (
            "the method's selected two-pass configuration is OUTSIDE the "
            "cost tolerance, so this comparison is NOT cost-matched.  The "
            "verdict below must not be read as a cost-matched result.")
        out["pass"] = False
        out["verdict"] = "FAIL"
        out["action"] = ("STOP: the selected configuration is not "
                         "cost-matched, so the gate cannot be applied.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"[r4-gate] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
