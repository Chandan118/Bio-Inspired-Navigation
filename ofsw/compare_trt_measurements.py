#!/usr/bin/env python3
"""Compare the new matched-arm TensorRT measurement with the old one.

Why this exists
---------------
The paper's matched-cost TensorRT latency was measured once, into
``edge/deploy/logs/phaseQ_trt.json``, and that artifact does not record
whether the card was idle when the measurement ran.  The measurement was
repeated on a card whose idleness was verified before and after the run
(``ofsw/measure_matched_trt_when_idle.sh``), and the result landed in
``results/matched_trt_latency.json``.

The pre-registered rule for this comparison is in
``paper1/GAP_CLOSING_PLAN.md`` §4.2:

    if the re-measurement disagrees with the existing file by more than
    10 % on any arm, the OLD file is reported as superseded and the
    discrepancy is investigated and recorded in PROTOCOL.md before any
    number is quoted.

This script makes that check mechanical.  It prints the per-arm comparison,
states whether the 10 % rule fired, and computes the METHOD-MINUS-CONTROL
latency ratio in both files - because that ratio, not the absolute
milliseconds, is the number the paper's claim rests on: the method's cost
advantage is a FLOPs advantage, and whether it is also a LATENCY advantage
is a separate question that the two files answer independently.

Usage::

    python3 ofsw/compare_trt_measurements.py
    python3 ofsw/compare_trt_measurements.py --json results/trt_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OLD = ROOT / "edge" / "deploy" / "logs" / "phaseQ_trt.json"
NEW = ROOT / "results" / "matched_trt_latency.json"

#: The pre-registered tolerance.  A disagreement larger than this on any
#: arm means the old artifact is superseded and the discrepancy must be
#: investigated and recorded before any number is quoted.
TOLERANCE = 0.10

#: The arms, and which one each is.  The control is the plain 736-px
#: stock model - the matched-cost control the paper's cost claim rests on.
ARMS = {
    "p2_haarstem_1280_s0_fp16": "the method (1280 px, stride-4 stem)",
    "stock_736_s0_fp16": "the matched-cost plain control (736 px)",
    "p2_672_s0_fp16": "the matched-cost P2 control (672 px)",
    "stock_800_s0_fp16": "the plain 800-px arm",
}


def _measurements(path: Path) -> dict:
    """The measurement map, whether or not the file has a provenance block."""
    data = json.loads(path.read_text())
    if "measurements" in data:
        return data["measurements"]
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    if not OLD.exists() or not NEW.exists():
        raise SystemExit("[trt] FATAL: one of the two measurements is missing")

    old = _measurements(OLD)
    new = _measurements(NEW)

    rows = []
    for arm, role in ARMS.items():
        if arm not in old or arm not in new:
            continue
        o = old[arm]["latency_ms_median"]
        n = new[arm]["latency_ms_median"]
        rel = (n - o) / o
        rows.append({
            "arm": arm,
            "role": role,
            "old_ms": o,
            "new_ms": n,
            "rel_change": rel,
            "exceeds_tolerance": abs(rel) > TOLERANCE,
        })

    def _ratio(meas: dict) -> dict:
        m = meas["p2_haarstem_1280_s0_fp16"]["latency_ms_median"]
        c = meas["stock_736_s0_fp16"]["latency_ms_median"]
        p2 = meas["p2_672_s0_fp16"]["latency_ms_median"]
        return {
            "method_over_control": m / c,
            "method_over_p2_control": m / p2,
            "method_ms": m,
            "control_ms": c,
        }

    old_ratio = _ratio(old)
    new_ratio = _ratio(new)

    fired = any(r["exceeds_tolerance"] for r in rows)

    out = {
        "tolerance": TOLERANCE,
        "old_file": str(OLD.relative_to(ROOT)),
        "new_file": str(NEW.relative_to(ROOT)),
        "rows": rows,
        "tolerance_fired": fired,
        "old_ratio": old_ratio,
        "new_ratio": new_ratio,
        "ratio_stable": abs(new_ratio["method_over_control"]
                            - old_ratio["method_over_control"]) < 0.05,
    }

    print("=== the matched arms' TensorRT fp16 latency: old vs new ===")
    print(f"{'arm':34s} {'old ms':>8s} {'new ms':>8s} {'change':>9s}")
    for r in rows:
        flag = "  <-- EXCEEDS the 10% tolerance" if r["exceeds_tolerance"] else ""
        print(f"{r['arm']:34s} {r['old_ms']:8.3f} {r['new_ms']:8.3f} "
              f"{r['rel_change']:>+8.1%}{flag}")

    print()
    print("=== the method's latency relative to the plain control ===")
    print(f"  old file: {old_ratio['method_over_control']:.3f}x "
          f"({old_ratio['method_ms']:.3f} vs {old_ratio['control_ms']:.3f} ms)")
    print(f"  new file: {new_ratio['method_over_control']:.3f}x "
          f"({new_ratio['method_ms']:.3f} vs {new_ratio['control_ms']:.3f} ms)")
    if out["ratio_stable"]:
        print("  -> the RATIO is stable across the two measurements "
              "(within 5%), so the finding does not depend on which file is used.")
    else:
        print("  -> the RATIO moved by more than 5%: the discrepancy must be "
              "investigated before any number is quoted.")

    print()
    if fired:
        print("[trt] The 10% rule FIRED: the old artifact is SUPERSEDED and the")
        print("[trt] discrepancy is recorded in PROTOCOL.md before any number is")
        print("[trt] quoted.  The new artifact is the one to use.")
    else:
        print("[trt] The 10% rule did NOT fire: the two measurements agree on")
        print("[trt] every arm.  The new artifact is used anyway, because its")
        print("[trt] provenance (an idle card, verified before and after) is")
        print("[trt] something the old one does not carry.")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[trt] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
