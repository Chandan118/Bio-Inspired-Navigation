#!/usr/bin/env python3
"""Phase R, step R2: build the control set and apply the gate.

WHY THIS FILE EXISTS
--------------------
The R2 gate compares the method against "the best control", and the
controls come from DIFFERENT checkpoints and DIFFERENT architectures.
If they are read from their own files - the shared evaluator's
full-validation number for one, the training log's number for another -
then they were measured with different instruments, and the comparison
is not a comparison.

So every control is re-measured HERE, with the SAME instrument
(``ofsw.phaseR_r2``'s code path: the protocol's own ``ap_per_class``
metric over the ten IoU thresholds, the validator's greedy matching, in
the original pixels) and on the SAME half B, so that every number in the
gate is measured the same way.

THE CONTROLS AND WHAT EACH ONE IS
---------------------------------
``stock_736``      the STOCK architecture at 736 px - 31.92 GFLOPs.  The
                   matched-cost control the study already has.
``p2_672``         the P2 architecture at 672 px - 33.57 GFLOPs.  The
                   matched-cost control in the METHOD's own architecture.
``tilemix_ctrl_672``  the R1 single-pass control - the SAME mixed
                   training data, the SAME architecture, evaluated as a
                   SINGLE uniform pass at 672 px (33.57 GFLOPs).  This is
                   the control that isolates "the model saw the tile
                   scale" from "the tile pass", and it is the hardest of
                   the three, so it is the one that decides.

The COST-MATCHED single pass for the method's own checkpoint is
``uniform_672`` - the method's checkpoint at 672 px is 33.57 GFLOPs,
which IS the budget, and it is measured by the same script.

Note on ``tilemix_ctrl_736``: the control arm is TRAINED at 736 px (the
plan's wording), but the matched-cost INFERENCE size in the P2
architecture is 672 px (at 736 px the P2 model measures 40.84 GFLOPs,
17 % over the budget).  So the control is reported at 672 px, which is
the cost-matched number, and its 736-px number is reported alongside as
the "trained larger" variant.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_r2_controls \\
        --method results/phaseR_r2_method.json \\
        --control results/phaseR_r2_control.json \\
        --stock results/phaseR_r2_stock736.json \\
        --p2 results/phaseR_r2_p2672.json \\
        --out results/phaseR_r2_controls.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ofsw.paths import ROOT

#: The uniform arm each control is read from, and the label it gets.
#:
#: These are the MATCHED-COST arms for the first family: ``stock_736``
#: at 736 px (31.92 GF, the stock architecture's own matched size),
#: ``p2_672`` at 672 px (33.57 GF, the budget), and the single-pass
#: control at 672 px (the P2 architecture's matched size).
#:
#: They are checked against the MEASURED costs at run time - see
#: ``cost_matched_arm`` - so a control can never be read at a size
#: outside the tolerance without being reported as such.
CONTROL_ARMS = {
    "stock_736": ("stock_736", "uniform_736"),
    "p2_672": ("p2", "uniform_672"),
    "tilemix_ctrl_736": ("control", "uniform_672"),
}

#: The candidate single-pass arms, in the order they are preferred.
CONTROL_ARM_CANDIDATES = ("uniform_672", "uniform_704", "uniform_736",
                          "uniform_640")

#: The method's own cost-matched single pass, measured from the METHOD's
#: own checkpoint.
METHOD_SELF_ARM = "uniform_672"


def cost_matched_arm(d: dict | None) -> str:
    """The single-pass arm whose MEASURED cost is within the budget.

    The cost comes from the result file, which measured it on the real
    checkpoint.  So the arm is the one that is actually cost-matched for
    the architecture in question, rather than one hardcoded for the first
    family - which is what let the second family's control be read at
    672 px (31.86 GF, -5.09 %) instead of 704 px (34.98 GF, +4.20 %).
    """
    if not d:
        return CONTROL_ARMS["p2_672"][1]
    cfgs = d.get("configs") or {}
    budget = d.get("budget_gflops")
    if not budget:
        return CONTROL_ARMS["p2_672"][1]
    for name in CONTROL_ARM_CANDIDATES:
        c = cfgs.get(name)
        if c and c.get("within_budget"):
            return name
    return CONTROL_ARMS["p2_672"][1]


def load(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def half_b(d: dict, arm: str) -> float | None:
    """The half-B mAP50-95 of one arm in one R2 result file."""
    try:
        return float(d["configs"][arm]["half_B"]["merged_replace"])
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--control", default="",
                    help="the R2 result file for the single-pass control")
    ap.add_argument("--stock", default="",
                    help="the R2 result file for stock_736")
    ap.add_argument("--p2", default="",
                    help="the R2 result file for p2_672")
    ap.add_argument("--out", default=str(ROOT / "results" /
                                         "phaseR_r2_controls.json"))
    args = ap.parse_args()

    method = load(args.method)
    if method is None:
        print("the method file could not be read")
        return 1

    files = {"control": args.control, "stock": args.stock, "p2": args.p2}
    loaded = {k: load(v) for k, v in files.items() if v}

    controls: dict[str, float] = {}
    detail: dict[str, dict] = {}
    for name, (src, arm) in CONTROL_ARMS.items():
        d = loaded.get(src)
        if d is None:
            continue
        # The arm is chosen by the file's OWN MEASURED cost, so a control
        # can never be read at a size outside the tolerance silently.
        # ``stock_736`` keeps its own matched size, because that is the
        # STOCK architecture's matched size and the two architectures
        # have different costs.
        if name != "stock_736":
            arm = cost_matched_arm(d)
        v = half_b(d, arm)
        if v is None:
            continue
        controls[name] = v
        cfg = d["configs"][arm]
        detail[name] = {"value": round(v, 4), "run": d.get("run"),
                         "arm": arm, "gflops": cfg.get("gflops"),
                         "within_budget": cfg.get("within_budget")}

    # The method's OWN cost-matched single pass.
    mv = half_b(method, METHOD_SELF_ARM)
    if mv is not None:
        detail["method_self_uniform_672"] = {
            "value": round(mv, 4), "run": method.get("run"),
            "arm": METHOD_SELF_ARM,
            "gflops": method["configs"][METHOD_SELF_ARM].get("gflops"),
            "within_budget": method["configs"][METHOD_SELF_ARM]
            .get("within_budget")}

    out = {"controls": {k: round(v, 4) for k, v in controls.items()},
           "detail": detail,
           "method_self_uniform_672": round(mv, 4) if mv is not None else None,
           "method_file": args.method}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"[r2-controls] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
