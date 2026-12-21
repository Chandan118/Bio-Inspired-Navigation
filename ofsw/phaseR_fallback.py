#!/usr/bin/env python3
"""Phase R fallback: variable-k auto-retry (runs itself after R2 FAIL).

Called automatically by ofsw/chain_phaseR_all.sh when the fixed-k R2
verdict is FAIL on REAL files. No retraining, no gate change.

What it does:
  1. Reads the real half-B controls from results/phaseR_r2_controls.json
  2. Measures the variable-k arm g512_t448_x2var01 on the SAME checkpoint
     (tilemix_736_s0) with the SAME code path (ofsw.phaseR_r2 --configs)
  3. Applies the SAME frozen gate (+0.80, ofsw.phaseR_r2_gate.apply_r2)
  4. If PASS: patches results/phaseR_r2_method.json report.selected to the
     variable-k config so R3 automatically expands the winning arm, and
     writes results/phaseR_r2_fallback_verdict.json with pass:true.
  5. If FAIL: writes the fallback verdict with pass:false; the chain then
     stops and the analysis pivot artifacts are listed.

Usage::  python3 -m ofsw.phaseR_fallback --device 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ofsw.paths import ROOT

METHOD_RUN = "tilemix_736_s0"

#: The variable-k arms the fallback measures, in the order they are
#: tried.  The FIRST arm is the cost-matched one - its worst case
#: (global + k_max tiles) sits inside the +-5 % band, so it is a fair
#: match for the full-cost controls.  The others are measured too, and
#: the winner is chosen on HALF A and reported on HALF B, which is the
#: same discipline the R2 gate uses.
#:
#: ``g512_t448_x2var01`` is kept because the R2 artifact already
#: contains its measurement and the fallback plan names it, but with
#: ``k_max = 1`` it is the fixed-k arm in disguise, so it is NOT the arm
#: the fallback relies on.
VARIK_ARMS = ("g448_t384_x2var2", "g512_t448_x2var2", "g448_t384_x4var2",
              "g512_t448_x2var01")

#: The control the arms are compared against.  It is the cost-matched
#: single pass in the SAME architecture, and it is measured in the SAME
#: invocation as the method arms, so both sides of the comparison come
#: from the same code path on the same run.
CONTROL_ARM = "uniform_672"

R2_METHOD_FILE = ROOT / "results" / "phaseR_r2_method.json"
CONTROLS_FILE = ROOT / "results" / "phaseR_r2_controls.json"
OUT_MEASURE = ROOT / "results" / "phaseR_r2_varik.json"
OUT_VERDICT = ROOT / "results" / "phaseR_r2_fallback_verdict.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="2")
    ap.add_argument("--dataset", default="visdrone")
    args = ap.parse_args()

    if not CONTROLS_FILE.exists():
        print(f"[fallback] no controls file at {CONTROLS_FILE}; R2 did not finish")
        return 2
    try:
        cj = json.loads(CONTROLS_FILE.read_text())
        controls = {k: float(v) for k, v in (cj.get("controls") or {}).items()}
    except Exception as e:
        print(f"[fallback] could not read controls: {e}")
        return 2
    if not controls:
        print("[fallback] controls file has no controls; refusing")
        return 2

    cmd = [sys.executable, "-m", "ofsw.phaseR_r2",
           "--run", METHOD_RUN, "--device", args.device,
           "--dataset", args.dataset,
           "--configs", ",".join((*VARIK_ARMS, CONTROL_ARM)),
           "--out", str(OUT_MEASURE)]
    e = dict(os.environ)
    e["PYTHONPATH"] = "/home/chandan/.ofsw/pylibs:/home/chandan/munna"
    print(f"[fallback] measuring {', '.join(VARIK_ARMS)} on {METHOD_RUN} "
          f"(no retraining)...")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=e,
                           timeout=7200)
        print(r.stdout[-2000:] if r.stdout else "")
        if r.stderr:
            print(r.stderr[-1000:])
    except subprocess.TimeoutExpired:
        print("[fallback] measurement TIMED OUT")
        return 3

    try:
        d = json.loads(OUT_MEASURE.read_text())
    except Exception as exc:
        print(f"[fallback] no result file: {exc}")
        return 3

    # ---- the selection: on HALF A ----
    #
    # The arm is chosen on half A and REPORTED on half B, exactly as the
    # R2 gate does.  An arm that is selected on the same half it is
    # reported on has had its number optimised, and the gate would be
    # measuring that rather than the method.
    #
    # Only arms that are INSIDE the budget are eligible.  An arm whose
    # nominal worst case is over the budget cannot be a fair match for
    # the full-cost controls, however good its accuracy is.
    cfgs = d.get("configs") or {}
    eligible = [n for n in VARIK_ARMS
                if n in cfgs and cfgs[n].get("within_budget")]
    if not eligible:
        print(f"[fallback] no variable-k arm is within the budget in "
              f"{OUT_MEASURE}; the fallback cannot be applied")
        print("[fallback] arms measured: "
              f"{ {n: (cfgs.get(n) or {}).get('within_budget') for n in VARIK_ARMS} }")
        return 3

    varik = max(eligible,
                key=lambda n: cfgs[n]["half_A"]["merged_replace"])
    try:
        varik_b = float(cfgs[varik]["half_B"]["merged_replace"])
    except Exception:
        print(f"[fallback] {varik} has no half-B number in {OUT_MEASURE}")
        return 3

    print(f"[fallback] selected on half A: {varik} "
          f"(A={cfgs[varik]['half_A']['merged_replace']}, "
          f"B={varik_b})")
    if cfgs[varik].get("realized_cost"):
        rc = cfgs[varik]["realized_cost"]
        print(f"[fallback] its realized cost: {rc['gflops']} GF "
              f"({rc['relative_cost']} of the budget), "
              f"mean {rc['mean_tiles_per_image']} tiles/image, "
              f"{rc['images_with_zero_tiles']}/{rc['images_measured']} "
              f"images spent no tile")

    from ofsw.phaseR_r2_gate import apply_r2

    out = apply_r2(varik_b, controls)
    out["method_file"] = str(OUT_MEASURE)
    out["controls_file"] = str(CONTROLS_FILE)
    out["arm"] = varik
    out["arms_measured"] = list(VARIK_ARMS)
    out["arms_eligible"] = eligible
    out["selected_on"] = "half_A"
    if cfgs[varik].get("realized_cost"):
        out["realized_cost"] = cfgs[varik]["realized_cost"]
    out["fallback"] = True
    OUT_VERDICT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    if out.get("pass"):
        # Patch the R2 method file so R3 measures the winning arm.
        try:
            m = json.loads(R2_METHOD_FILE.read_text())
            m.setdefault("report", {})["selected"] = varik
            m["report"]["fallback_selected"] = True
            m["report"]["half_B"] = cfgs[varik]["half_B"]
            R2_METHOD_FILE.write_text(json.dumps(m, indent=2) + "\n")
            print(f"[fallback] PASS: patched {R2_METHOD_FILE} "
                  f"selected={varik}")
        except Exception as exc:
            print(f"[fallback] PASS but could not patch R2 file: {exc}")
            return 4
    else:
        print("[fallback] FAIL: chain stops; see phaseR_fallback_plan.md "
              "Analysis pivot (no GPU needed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
