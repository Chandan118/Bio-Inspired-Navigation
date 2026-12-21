"""Measure the SOTA arm's cost **as the study will actually train it**.

``ofsw/probe_sota_gflops.py`` probes a **released checkpoint**, which is
what the pre-registered rule (``paper1/GAP_CLOSING_PLAN.md`` §2.3) asks
for: the input size is chosen so the arm's cost lands within +-5 % of
31.92 GF.

But the released checkpoint carries COCO's 80-class head, and the study's
dataset has 10 classes, so the head that will actually be trained is
**smaller** than the released one.  This script measures the model the
study will really build - same yaml, same ``nc``, same weight transfer -
and records BOTH numbers, so the paper's cost table can quote the number
that belongs to the arm that was trained.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/measure_sota_arm_cost.py \
        --variant yolov10s --nc 10 --sizes 704 736 768 --target 31.92
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="yolov10s")
    ap.add_argument("--nc", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[704, 736, 768])
    ap.add_argument("--target", type=float, default=31.92)
    ap.add_argument("--tol-pct", type=float, default=5.0)
    ap.add_argument("--out", default="results/sota_arm_cost.json")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))

    from ofsw.flops import gflops_detail
    from ofsw.train import build_model

    model = build_model(args.variant, nc=args.nc)

    rows = []
    for size in args.sizes:
        detail = gflops_detail(model, imgsz=size)
        gf = detail["gflops"]
        pct = (gf - args.target) / args.target * 100.0
        ok = abs(pct) <= args.tol_pct
        print(f"[cost] {args.variant} nc={args.nc} @ {size:5d} px: "
              f"{gf:7.3f} GF ({pct:+.2f}% vs {args.target}) "
              f"[{detail['method']}]  {'IN BAND' if ok else ''}")
        rows.append({
            "imgsz": size,
            "gflops": round(gf, 3),
            "pct_vs_target": round(pct, 3),
            "in_band": ok,
            "method": detail["method"],
            "traced_at": detail["traced_at"],
            "scale": detail["scale"],
        })

    in_band = [r for r in rows if r["in_band"]]
    chosen = None
    if in_band:
        # The tie is broken the way PROTOCOL.md 10.60 records it: the
        # control's OWN input size wins, so the comparison table's rows
        # differ in one respect each.
        chosen = next((r for r in in_band if r["imgsz"] == 736),
                      min(in_band, key=lambda r: abs(r["pct_vs_target"])))
        print(f"[cost] the chosen size is {chosen['imgsz']} px "
              f"({chosen['gflops']} GF, {chosen['pct_vs_target']:+.2f}%)")
    else:
        print("[cost] NO size is in the band.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "variant": args.variant,
        "nc": args.nc,
        "target_gflops": args.target,
        "tolerance_pct": args.tol_pct,
        "rows": rows,
        "chosen_imgsz": chosen["imgsz"] if chosen else None,
        "note": ("Measured on the model the study will actually train "
                 "(nc=10 head), not on the released 80-class checkpoint. "
                 "The released-checkpoint probe is in "
                 "results/sota_gflops_probe_yolov10s.json."),
    }, indent=2))
    print(f"[cost] wrote {out}")
    return 0 if chosen else 1


if __name__ == "__main__":
    raise SystemExit(main())