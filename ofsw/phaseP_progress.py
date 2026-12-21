#!/usr/bin/env python3
"""Overlay the Phase P training curves on the plain-P2 reference.

This is a PROGRESS read, not the gate.  The gate is decided on the shared
evaluator, after the run finishes.  But the training-time curve is the
earliest honest signal available, and if the arm is going to miss the
gate by a wide margin, that shows up in the curve long before epoch 100.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


def curve(name):
    p = RUNS / name / "results.csv"
    if not p.exists():
        return []
    out = []
    with p.open() as fh:
        for row in csv.DictReader(fh):
            k = next((c for c in row if "mAP50-95" in c), None)
            if k and row[k]:
                out.append((int(row["epoch"]), float(row[k]) * 100))
    return out


def main():
    series = {
        "p2_s0 (the reference)": curve("p2_s0"),
        "p2_haarstem_1280_s0": curve("p2_haarstem_1280_s0"),
        "p2_s2d_1280_s0": curve("p2_s2d_1280_s0"),
    }
    max_ep = max((len(v) for v in series.values()), default=0)
    if not max_ep:
        print("no curves yet")
        return 1

    ref = dict(series["p2_s0 (the reference)"])
    print(f"epoch | {'p2_s0':>9} | {'haarstem':>9} | {'delta':>7} | "
          f"{'s2d':>9} | {'delta':>7}")
    for e in range(1, max_ep + 1):
        r = ref.get(e)
        h = dict(series["p2_haarstem_1280_s0"]).get(e)
        s = dict(series["p2_s2d_1280_s0"]).get(e)
        f = lambda v: f"{v:9.2f}" if v is not None else " " * 9
        d = lambda a, b: f"{a - b:+7.2f}" if (a is not None and b is not None) \
            else " " * 7
        print(f"{e:5d} | {f(r)} | {f(h)} | {d(h, r)} | {f(s)} | {d(s, r)}")

    # The final comparison at the last common epoch.
    common = sorted(set(ref) & set(dict(series["p2_haarstem_1280_s0"])))
    if common:
        e = common[-1]
        hr = ref[e]
        hh = dict(series["p2_haarstem_1280_s0"])[e]
        ss = dict(series["p2_s2d_1280_s0"]).get(e)
        print(f"\nat epoch {e}:  p2={hr:.2f}  haar={hh:.2f} "
              f"({hh - hr:+.2f})  s2d={ss:.2f}" if ss is not None else "")
        print(f"basis difference (haar - s2d) at epoch {e}: "
              f"{hh - ss:+.2f}" if ss is not None else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
