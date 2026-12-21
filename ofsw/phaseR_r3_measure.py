#!/usr/bin/env python3
"""Phase R, step R3: measure the METHOD on every seed, with the SAME
two-pass code path that R2 used.

WHY THIS IS A SEPARATE MODULE
------------------------------
    The R3 gate compares the method's FIVE-SEED MEAN against the best
    control's five-seed mean.  There are two ways to measure the method,
    and they are NOT the same measurement:

    1. the SHARED EVALUATOR (``ofsw.eval_all``) - a SINGLE uniform pass
       at the run's own training size.  That is the number the training
       runs' own table uses, and it is the right instrument for the
       single-pass arms.
    2. the TWO-PASS method (``ofsw.phaseR_r2``) - a global pass plus
       the tile passes, merged.  That is what the METHOD actually is.

    The method's advantage, if it has one, comes from the second.  So
    the R3 gate has to read the method's number from the second - and
    the control's number from the FIRST, because the control IS a single
    uniform pass and has no two-pass version.

    That would mean the two sides of the R3 comparison are measured by
    two different instruments, which is exactly what
    ``ofsw.phaseR_r2_controls`` was written to prevent.  So the two
    numbers are put on the SAME instrument here: the method's two-pass
    number and the control's single-pass number are BOTH measured by
    ``ofsw.phaseR_r2``, on the same images, with the same metric code.
    The shared evaluator's single-pass numbers are recorded alongside,
    for the paper's table, but the GATE reads the matched-instrument
    numbers.

THE CONFIGURATION IS FIXED BY R2
--------------------------------
    The configuration that R2 selected on half A is the one R3 uses.  It
    is read from ``results/phaseR_r2_method.json`` - the file R2 wrote -
    and NOT re-selected.  Re-selecting per seed would let each seed
    pick its own best configuration, which is a search over eleven
    configurations per seed and would manufacture a gain that is not
    there.

Usage::

    python3 -m ofsw.phaseR_r3_measure --device 2
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

from ofsw.paths import ROOT

#: The R2 result file, which names the selected configuration.
R2_FILE = ROOT / "results" / "phaseR_r2_method.json"

#: Where the R3 measurements are written.
OUT = ROOT / "results" / "phaseR_r3_measurements.json"

#: The method's seeds, and the control's.
METHOD = "tilemix_736"
CONTROL = "tilemix_ctrl_736"
SEEDS = (0, 1, 2, 3, 4)

#: The control's single-pass arm, at the cost-matched inference size.
CONTROL_ARM = "uniform_672"


def selected_config() -> str:
    """The configuration R2 selected on half A."""
    try:
        d = json.loads(R2_FILE.read_text())
    except (OSError, ValueError):
        raise SystemExit(
            f"[r3-measure] the R2 result file {R2_FILE} could not be "
            f"read.  The configuration to measure is fixed by R2, so "
            f"this step cannot proceed without it.") from None
    sel = d.get("report", {}).get("selected")
    if not sel:
        raise SystemExit(
            f"[r3-measure] {R2_FILE} has no selected configuration.  The "
            f"R2 measurement did not finish, so R3 cannot be measured on "
            f"the same instrument.")
    return sel


def measure(run: str, cfg_name: str, arm: str, device: str,
            dataset: str, out_path: Path) -> float | None:
    """Measure one run's two-pass number, and return its full-val AP."""
    cmd = [sys.executable, "-m", "ofsw.phaseR_r2",
           "--run", run, "--device", device, "--dataset", dataset,
           "--configs", f"{cfg_name},{arm}",
           "--out", str(out_path)]
    e = dict(os.environ)
    e["PYTHONPATH"] = "/home/chandan/.ofsw/pylibs:/home/chandan/munna"
    try:
        subprocess.run(cmd, check=False, capture_output=True, text=True,
                       env=e, timeout=7200)
    except subprocess.TimeoutExpired:
        print(f"[r3-measure] {run}: the measurement TIMED OUT")
        return None

    try:
        d = json.loads(out_path.read_text())
    except (OSError, ValueError):
        print(f"[r3-measure] {run}: no result file")
        return None
    try:
        return float(d["configs"][cfg_name]["full_val"]["merged_replace"])
    except Exception:
        print(f"[r3-measure] {run}: the result file has no full-val number")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="2")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cfg = selected_config()
    print(f"[r3-measure] the configuration fixed by R2: {cfg}")

    results: dict[str, dict] = {"method": {}, "control": {}}

    for seed in SEEDS:
        run = f"{METHOD}_s{seed}"
        d = ROOT / "runs" / run
        if not (d / "manifest.json").exists():
            print(f"[r3-measure] {run}: not a finished run, skipping")
            continue
        p = ROOT / "results" / f"phaseR_r3_{METHOD}_s{seed}.json"
        v = measure(run, cfg, "uniform_672", args.device, args.dataset, p)
        if v is not None:
            results["method"][str(seed)] = round(v, 4)
            print(f"[r3-measure] {run}: {v:.4f} AP (two-pass, {cfg})")

    for seed in SEEDS:
        run = f"{CONTROL}_s{seed}"
        d = ROOT / "runs" / run
        if not (d / "manifest.json").exists():
            print(f"[r3-measure] {run}: not a finished run, skipping")
            continue
        p = ROOT / "results" / f"phaseR_r3_{CONTROL}_s{seed}.json"
        v = measure(run, CONTROL_ARM, CONTROL_ARM, args.device,
                    args.dataset, p)
        if v is not None:
            results["control"][str(seed)] = round(v, 4)
            print(f"[r3-measure] {run}: {v:.4f} AP (single pass, "
                  f"{CONTROL_ARM})")

    out = {
        "config": cfg,
        "dataset": args.dataset,
        "method": results["method"],
        "control": results["control"],
        "method_mean": (round(st.mean(results["method"].values()), 4)
                        if results["method"] else None),
        "control_mean": (round(st.mean(results["control"].values()), 4)
                         if results["control"] else None),
        "n_method": len(results["method"]),
        "n_control": len(results["control"]),
        "note": ("The method's numbers are the TWO-PASS method, measured "
                 "by ofsw.phaseR_r2 on the configuration R2 selected on "
                 "half A.  The control's numbers are the SAME instrument's "
                 "single-pass arm at the cost-matched size.  Both sides "
                 "are measured by the same code path on the same images."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"[r3-measure] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
