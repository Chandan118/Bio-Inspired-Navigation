#!/usr/bin/env python3
"""Probe the GFLOPs of the RF-DETR candidates, to pick the G1 arm's size.

``paper1/GAP_CLOSING_PLAN.md`` §2.2 pre-declares the candidate order:
**RF-DETR first**, then YOLOv10/YOLOv11-large as a fallback, then other
DETRs.  §2.3 pre-declares the cost rule: the SOTA arm's input size is
chosen **by measured GFLOPs** so that it lands within **+-5 %** of
31.92 GF - the ``stock_736`` control's cost - measured with the same
``ofsw/flops.py`` that every other cost number in the study uses.

The earlier probe (``results/sota_gflops_probe.json``) measured RT-DETR-L,
which is *not* on the pre-declared candidate list, and RT-DETR-L costs
110 GF at 640 px - 3.5x the target - so no size in any grid lands in the
band.  This script does the measurement the plan actually asks for.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs:/tmp/rfdetr_libs \
        python3 ofsw/probe_rfdetr_gflops.py --variants nano small medium
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The RF-DETR variants and their pre-declared candidate order.
VARIANTS = ("nano", "small", "medium", "large", "base")


def build(variant: str, resolution: int):
    """Build an RF-DETR model of ``variant`` at ``resolution``.

    ``pretrain_weights=None`` is deliberate: this probe measures the
    *architecture's* cost, and the released checkpoint's own stored
    resolution is not the size the arm will run at.  The checkpoint is
    downloaded later, for the arm that is actually trained.
    """
    from rfdetr.config import (RFDETRBaseConfig, RFDETRLargeConfig,
                               RFDETRMediumConfig, RFDETRNanoConfig,
                               RFDETRSmallConfig)
    from rfdetr.models import build_model

    cfg_cls = {
        "nano": RFDETRNanoConfig,
        "small": RFDETRSmallConfig,
        "medium": RFDETRMediumConfig,
        "large": RFDETRLargeConfig,
        "base": RFDETRBaseConfig,
    }[variant]

    cfg = cfg_cls(resolution=resolution, pretrain_weights=None)
    return build_model(cfg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["nano", "small", "medium"],
                    choices=list(VARIANTS))
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[384, 448, 512, 576, 640, 704, 768])
    ap.add_argument("--target", type=float, default=31.92)
    ap.add_argument("--tol-pct", type=float, default=5.0)
    ap.add_argument("--out", default="results/rfdetr_gflops_probe.json")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))

    from ofsw.flops import gflops_or_raise

    out_rows = []
    hits = []
    for variant in args.variants:
        for size in args.sizes:
            try:
                model = build(variant, size)
                gf = gflops_or_raise(model, imgsz=size)
            except Exception as exc:  # noqa: BLE001
                print(f"[probe] {variant} {size}px: FAILED ({type(exc).__name__}: {exc})")
                out_rows.append({"variant": variant, "imgsz": size,
                                 "gflops": None, "error": f"{type(exc).__name__}: {exc}"})
                continue
            pct = (gf - args.target) / args.target * 100.0
            ok = abs(pct) <= args.tol_pct
            if ok:
                hits.append({"variant": variant, "imgsz": size, "gflops": gf,
                             "pct_vs_target": pct})
            print(f"[probe] {variant:6s} {size:5d}px: {gf:7.3f} GF  "
                  f"({pct:+.2f}% vs {args.target})  {'IN BAND' if ok else ''}")
            out_rows.append({"variant": variant, "imgsz": size,
                             "gflops": round(gf, 3),
                             "pct_vs_target": round(pct, 3), "in_band": ok})

    print()
    if hits:
        best = min(hits, key=lambda r: abs(r["pct_vs_target"]))
        print(f"[probe] the size that satisfies the rule is {best['variant']} "
              f"@ {best['imgsz']} px ({best['gflops']} GF, "
              f"{best['pct_vs_target']:+.2f}%)")
    else:
        print("[probe] NO (variant, size) in the grid lands within the band.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "target_gflops": args.target,
        "tolerance_pct": args.tol_pct,
        "candidate_order": list(VARIANTS),
        "rows": out_rows,
        "chosen": hits[0] if hits else None,
    }, indent=2))
    print(f"[probe] wrote {out}")
    return 0 if hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
