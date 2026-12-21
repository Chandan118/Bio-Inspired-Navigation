#!/usr/bin/env python3
"""Measure the GFLOPs of the checkpoints the Phase R automation will cost.

CPU only (``thop`` on a CPU copy), so it does not touch the GPU that the
training is using.

It prints, for every checkpoint of interest, the cost of every candidate
inference size, so the matched-cost configurations for AI-TOD (R4) and for
the second family (R4) can be chosen from MEASUREMENTS rather than from a
scale law.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

from ultralytics.nn.tasks import attempt_load_one_weight  # noqa: E402

from ofsw.flops import gflops_or_raise  # noqa: E402

RUNS = ROOT / "runs"

CHECKPOINTS = [
    ("p2_672_s0", "the VisDrone P2 control (the budget's owner)"),
    ("stock_736_s0", "the VisDrone matched-cost control"),
    ("p2_672aitod_s0", "the AI-TOD P2 control"),
    ("stock_736aitod_s0", "the AI-TOD matched-cost control"),
    ("yolo11_p2_1280_s0", "the second family's P2 reference"),
]

#: Every size that is a multiple of 32 (the model's stride), so the
#: measurement is of a size the model can actually run at.
SIZES = [128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
         512, 544, 576, 608, 640, 656, 672, 688, 704, 736]


def main() -> int:
    only = sys.argv[1:]
    for name, what in CHECKPOINTS:
        if only and name not in only:
            continue
        ck = RUNS / name / "weights" / "best.pt"
        if not ck.exists():
            print(f"{name}: no checkpoint, skipped")
            continue
        model = attempt_load_one_weight(str(ck))[0].float().eval()
        print(f"\n=== {name}  ({what})")
        for s in SIZES:
            try:
                g = gflops_or_raise(model, s)
            except Exception as exc:  # noqa: BLE001
                print(f"   {s:>4} px : FAILED ({type(exc).__name__})")
                continue
            print(f"   {s:>4} px : {g:7.2f} GF")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
