#!/usr/bin/env python3
"""Probe the GFLOPs of a candidate SOTA arm, to pick its input size.

``paper1/GAP_CLOSING_PLAN.md`` §2.3 pre-declares the rule: the SOTA arm's
input size is chosen **by measured GFLOPs** so that it lands within
**+-5 %** of 31.92 GF - the ``stock_736`` control's cost.  This script is
that probe: it measures the candidate at a grid of input sizes and reports
the one that satisfies the rule.

It uses ``ofsw/flops.py`` - the same measurement the YOLO11 family used -
so the numbers are comparable with every other cost number in the study.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/probe_sota_gflops.py \
        --weights /tmp/rtdetr-l.pt --sizes 640 704 768 800 832 --target 31.92
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True,
                    help="the checkpoint to probe (a .pt file)")
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[640, 704, 768, 800, 832, 896])
    ap.add_argument("--target", type=float, default=31.92,
                    help="the target GFLOPs (the stock_736 control's cost)")
    ap.add_argument("--tol-pct", type=float, default=5.0,
                    help="the tolerance band, in percent")
    ap.add_argument("--out", default="results/sota_gflops_probe.json")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))

    from ofsw.flops import gflops_or_raise

    rows = []
    for size in args.sizes:
        try:
            # Rebuild the model from the checkpoint at THIS size, because
            # a DETR's cost is set by its input size and the checkpoint's
            # own stored size is the one it was released at.
            from ultralytics import RTDETR
            model = RTDETR(args.weights).model
            gf = gflops_or_raise(model, imgsz=size)
        except Exception as exc:  # noqa: BLE001
            print(f"[probe] {size} px: FAILED ({exc})")
            rows.append({"imgsz": size, "gflops": None, "error": str(exc)})
            continue
        pct = (gf - args.target) / args.target * 100.0
        ok = abs(pct) <= args.tol_pct
        print(f"[probe] {size:5d} px: {gf:7.3f} GF  "
              f"({pct:+.2f}% vs {args.target})  {'IN BAND' if ok else ''}")
        rows.append({"imgsz": size, "gflops": round(gf, 3),
                     "pct_vs_target": round(pct, 3), "in_band": ok})

    in_band = [r for r in rows if r.get("in_band")]
    print()
    if in_band:
        best = min(in_band, key=lambda r: abs(r["pct_vs_target"]))
        print(f"[probe] the size that satisfies the rule is {best['imgsz']} px "
              f"({best['gflops']} GF, {best['pct_vs_target']:+.2f}%)")
    else:
        print("[probe] NO size in the grid lands within the band.  The grid "
              "must be widened before the arm is chosen.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "weights": args.weights,
        "target_gflops": args.target,
        "tolerance_pct": args.tol_pct,
        "rows": rows,
        "chosen_imgsz": in_band[0]["imgsz"] if in_band else None,
    }, indent=2))
    print(f"[probe] wrote {out}")
    return 0 if in_band else 1


if __name__ == "__main__":
    raise SystemExit(main())