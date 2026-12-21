#!/usr/bin/env python3
"""Recompute the Candidate 1 statistics from the cached measurements.

The MEASUREMENTS are expensive (30 validator passes over 548 images) and
are cached in ``results/phaseR_cand1.json`` as ``records``.  The
STATISTICS are cheap and pure arithmetic, so they are recomputed here
whenever the code changes - the numbers in the artifact can then never
disagree with the code that produced them.

This is the same separation the study uses elsewhere: ``ofsw/tost.py``
recomputes its table from ``results/eval/`` rather than from a number
typed by hand.

Usage::

    python3 -m ofsw.phaseR_cand1_stats --json results/phaseR_cand1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/chandan/.ofsw/pylibs")

import numpy as np  # noqa: E402

from ofsw.phaseR_cand1 import (  # noqa: E402
    MARGIN_AP,
    MATCHED_SIZE,
    MIN_GAIN_AP,
    _t_ppf,
    _t_sf_two_sided,
    paired_tost,
    welch_t,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Recompute the Candidate 1 statistics from the cached "
                    "measurements")
    ap.add_argument("--json", default=str(ROOT / "results" / "phaseR_cand1.json"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    art = json.loads(Path(args.json).read_text())
    recs = art["records"]

    # Group the cached measurements by (arm, imgsz).
    by_arm: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for r in recs:
        key = (r["arm"], int(r["imgsz"]))
        by_arm.setdefault(key, []).append((int(r["seed"]), float(r["map50_95"])))

    def vals(arm: str, size: int) -> np.ndarray:
        pairs = sorted(by_arm.get((arm, size), []))
        return np.asarray([v for _s, v in pairs], dtype=float)

    sizes = sorted({s for _a, s in by_arm})

    hi = vals("high_trained", MATCHED_SIZE)
    lo = vals("native_trained", MATCHED_SIZE)
    n = min(len(hi), len(lo))
    hi, lo = hi[:n], lo[:n]

    delta = float(hi.mean() - lo.mean())
    paired = paired_tost(hi, lo, MARGIN_AP)
    unpaired = welch_t(hi, lo)

    se_u = unpaired["se"]
    if se_u > 0:
        df_u = unpaired["df"]
        p_lower = _t_sf_two_sided((delta + MARGIN_AP) / se_u, df_u)
        p_upper = _t_sf_two_sided((delta - MARGIN_AP) / se_u, df_u)
        p_tost_u = max(p_lower, p_upper)
        crit_u = _t_ppf(0.95, df_u)
        lo_u, hi_u = delta - crit_u * se_u, delta + crit_u * se_u
        equivalent_u = bool(lo_u >= -MARGIN_AP and hi_u <= MARGIN_AP)
    else:
        p_lower = p_upper = p_tost_u = float("nan")
        lo_u = hi_u = float("nan")
        equivalent_u = False

    # The DECISION rule, as pre-registered in phaseR_candidate1_plan.md:
    # PASS iff T - C >= 0.5 AP AND T - C > 2 x se(T - C), where se is
    # the UNPAIRED Welch standard error across the five seeds of each arm.
    se_of_difference = se_u
    passes_gain = bool(delta >= MIN_GAIN_AP)
    passes_se = bool(delta > 2 * se_of_difference)
    alive = bool(passes_gain and passes_se)

    curve = {}
    for s in sizes:
        h, l = vals("high_trained", s), vals("native_trained", s)
        if len(h) and len(l):
            curve[str(s)] = {
                "high_trained_mean": float(h.mean()),
                "native_trained_mean": float(l.mean()),
                "delta": float(h.mean() - l.mean()),
                "n": int(min(len(h), len(l))),
            }

    art.update({
        "n_pairs": n,
        "delta_ap": delta,
        "min_gain_ap": MIN_GAIN_AP,
        "paired_tost": paired,
        "unpaired_tost": {"mean": delta, "se": float(se_u),
                           "ci_low": float(lo_u), "ci_high": float(hi_u),
                           "p_lower": float(p_lower), "p_upper": float(p_upper),
                           "p_tost": float(p_tost_u), "equivalent": equivalent_u},
        "unpaired_welch_t": unpaired,
        "equivalent_under_both_tests": bool(paired["equivalent"] and equivalent_u),
        "decision": {
            "rule": "PASS iff (T - C) >= 0.5 AP AND (T - C) > 2 x se(T - C), "
                    "se from the UNPAIRED Welch test across the five seeds "
                    "of each arm",
            "delta_ap": delta,
            "se_of_difference": float(se_of_difference),
            "two_se": float(2 * se_of_difference),
            "passes_min_gain": passes_gain,
            "passes_two_se": passes_se,
            "candidate_1_alive": alive,
        },
        "curve": curve,
        "candidate_1_alive": alive,
        "verdict": ("ALIVE: the 1024-trained model clears MIN_GAIN at a "
                    "matched inference cost; report the training cost "
                    "next to it."
                    if alive else
                    "DEAD: the 1024-trained model does not clear MIN_GAIN "
                    "at a matched inference cost."),
    })

    out = args.out or args.json
    Path(out).write_text(json.dumps(art, indent=2, default=float))

    print("=" * 76)
    print(f"CANDIDATE 1 - Train High, Test Cheap - {n} seeds at "
          f"{MATCHED_SIZE} px (matched inference cost)")
    print("=" * 76)
    print(f"  1024-trained @ {MATCHED_SIZE}: {hi.mean():.4f} AP "
          f"(se {hi.std(ddof=1)/np.sqrt(n):.4f})")
    print(f"   736-trained @ {MATCHED_SIZE}: {lo.mean():.4f} AP "
          f"(se {lo.std(ddof=1)/np.sqrt(n):.4f})")
    print(f"  delta = {delta:+.4f} AP   MIN_GAIN = {MIN_GAIN_AP} AP   "
          f"se(T-C) = {se_of_difference:.4f}   2 x se = {2*se_of_difference:.4f}")
    print("-" * 76)
    print(f"  paired TOST:   p = {paired['p_tost']:.4f}  "
          f"90% CI [{paired['ci_low']:+.3f}, {paired['ci_high']:+.3f}]  "
          f"equivalent: {paired['equivalent']}")
    print(f"  unpaired TOST: p = {p_tost_u:.4f}  "
          f"90% CI [{lo_u:+.3f}, {hi_u:+.3f}]  equivalent: {equivalent_u}")
    print(f"  Welch t:       t = {unpaired['t']:.3f}  df = {unpaired['df']:.1f}  "
          f"p = {unpaired['p']:.4f}")
    print("-" * 76)
    print("  the curve (the same comparison at other inference sizes):")
    for s in sizes:
        c = curve.get(str(s))
        if c:
            print(f"    @{s:>4} px:  1024-trained {c['high_trained_mean']:7.3f}  "
                  f"736-trained {c['native_trained_mean']:7.3f}  "
                  f"delta {c['delta']:+.3f}")
    print("-" * 76)
    print(f"  gate: >= 0.5 AP {'PASS' if passes_gain else 'FAIL'}   "
          f"> 2 x se {'PASS' if passes_se else 'FAIL'}")
    print(f"  VERDICT: {art['verdict']}")
    print(f"  written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
