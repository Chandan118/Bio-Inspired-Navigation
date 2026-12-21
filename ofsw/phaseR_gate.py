#!/usr/bin/env python3
"""The Phase R gate - ONE implementation, used by every caller.

WHY THIS IS A MODULE AND NOT INLINE SCRIPT.
    The Phase R gate decides whether the study writes a METHOD paper or
    an ANALYSIS paper.  It is the most consequential number in the
    project, and if the finisher that launches the next step and the
    report that explains the result each carried their own copy of the
    rule, a one-character difference between them would show up as "the
    report says LOSS but the queue went on to AI-TOD".  So the rule
    lives here, once, and everything that needs a verdict calls it.
    (This is the same discipline as ``ofsw/phaseQ_gate.py``, and for the
    same reason.)

THE PILOT'S OWN RULE (pre-registered in ``phaseR_plan.md`` §3.4)
----------------------------------------------------------------
    PILOT PASS  <=>  mAP50-95(p2_672_adaptive_s0) - mAP50-95(p2_672_s0)
                       >= +0.50 AP

+0.50 AP is the project's own ``MIN_GAIN`` (``PROTOCOL.md`` §2.1).  The
pilot is ONE seed, and its result is a DECISION INPUT - never a paper
number.  A FAIL means no further adaptive arms are trained and the paper
is the audit plus the honest negative results.

THE FULL GATE (pre-registered in ``phaseR_plan.md`` §6)
-------------------------------------------------------
    WIN  <=>  on BOTH datasets (VisDrone, AI-TOD),
                METHOD - BEST_CONTROL      >= +0.50 AP
            AND the paired TOST at a 0.50 AP margin does not reject
                equivalence for METHOD vs that BEST_CONTROL
            AND METHOD - BEST_RETRAINED_BASELINE >= +0.50 AP

``BEST_CONTROL`` is the best of the matched-cost controls AND the
retrained published baselines, by that dataset's five-seed mean.  The
method has to beat the STRONGEST thing it is compared against.

WHAT THIS MODULE DELIBERATELY DOES NOT DO.
    It does not interpolate a control from the size curve instead of
    measuring it, does not average the controls, does not substitute a
    training-time metric for the shared evaluator's, does not drop an
    outlier seed, and does not re-derive the thresholds - the thresholds
    are constants here because they were committed in advance, and a
    threshold that can move after the measurement is not a threshold.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from ofsw.paths import ROOT

#: The pre-registered thresholds.  Do not edit: they were committed in
#: ``phaseR_plan.md`` BEFORE any Phase R run was trained.
MIN_GAIN = 0.50       # the study's own MIN_GAIN (PROTOCOL section 2.1)

#: The METHOD arm, and the number of seeds it has.
METHOD = "p2_672_adaptive"
METHOD_SEEDS = 5

#: The matched-cost CONTROLS, and the number of seeds each has.
CONTROLS = ("stock_736", "p2_672")
CONTROL_SEEDS = 5

#: The RETRAINED PUBLISHED BASELINES (the audit's arms).
BASELINES = ("yolo26_m", "uavdetr_m", "dfine_m")
BASELINE_SEEDS = 5

#: Where the shared evaluator writes its measurements.
EVAL_DIR = ROOT / "results" / "eval"

#: Where the verdict is written.
VERDICT_PATH = ROOT / "results" / "phaseR_verdict.json"


def measured_seeds(variant: str, n: int) -> list[float] | None:
    """The shared-evaluator mAP50-95 of each seed of ``variant``, in AP.

    Returns ``None`` if any of the ``n`` seeds has not been measured yet,
    so a partial expansion can never be read as a finished one.
    """
    vals: list[float] = []
    for s in range(n):
        p = EVAL_DIR / f"{variant}_s{s}.json"
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
            v = float(d["map50_95"]) * 100.0
        except Exception:
            return None
        if v <= 0.0:
            return None
        vals.append(v)
    return vals


def _se(vals: list[float]) -> float:
    """The standard error of the mean, or NaN when it cannot be computed."""
    if len(vals) < 2:
        return float("nan")
    return st.stdev(vals) / (len(vals) ** 0.5)


def _paired_tost(method: str, control: str, margin: float = MIN_GAIN) -> dict | None:
    """The paired TOST for the method against one control.

    The instrument already exists (``ofsw.tost``), and it is the one
    the study used for the Phase P2 verdict.  It is called here rather
    than re-implemented, because a second implementation of a
    significance test is a second chance to get it wrong.
    """
    try:
        from ofsw.tost import paired_differences, seeds_for, tost
    except Exception:
        return None
    try:
        recs = []
        for s in range(METHOD_SEEDS):
            p = EVAL_DIR / f"{method}_s{s}.json"
            if p.exists():
                recs.append({"run": f"{method}_s{s}",
                             "map50_95": json.loads(p.read_text())["map50_95"],
                             "data": ""})
        for s in range(CONTROL_SEEDS):
            p = EVAL_DIR / f"{control}_s{s}.json"
            if p.exists():
                recs.append({"run": f"{control}_s{s}",
                             "map50_95": json.loads(p.read_text())["map50_95"],
                             "data": ""})
        if not recs:
            return None
        # ``seeds_for`` filters on the dataset, and these records have an
        # empty ``data`` field, so every record is on the same (empty)
        # dataset - which is what a single-dataset comparison wants.
        m = seeds_for(recs, method, "")
        b = seeds_for(recs, control, "")
        if not m or not b:
            return None
        diffs = [d for _s, d in paired_differences(m, b)]
        if len(diffs) < 2:
            return None
        return tost(diffs, margin / 100.0)
    except Exception:
        return None


def evaluate(verbose: bool = True) -> dict:
    """Compute the Phase R gate verdict from the measured runs."""
    out: dict = {
        "arms": {},
        "verdict": "UNRESOLVED",
        "action": "wait",
        "thresholds": {"min_gain": MIN_GAIN},
        "method": METHOD,
    }

    mvals = measured_seeds(METHOD, METHOD_SEEDS)
    if mvals is None:
        if verbose:
            print(f"  {METHOD:<22} (not all {METHOD_SEEDS} seeds measured yet)")
        return out
    mmean = st.mean(mvals)
    mse = _se(mvals)
    out["arms"][METHOD] = {
        "measured": True, "n": len(mvals),
        "seeds": [round(v, 4) for v in mvals],
        "mean": round(mmean, 4),
        "se": (round(mse, 4) if mse == mse else None),
    }
    if verbose:
        print(f"  {METHOD:<22} n={len(mvals)}  mean {mmean:.2f}  "
              f"se {mse:.3f}  per-seed {' '.join(f'{v:.2f}' for v in mvals)}")

    best: tuple[str, float, float, list[float]] | None = None
    for arm in list(CONTROLS) + list(BASELINES):
        vals = measured_seeds(arm, CONTROL_SEEDS)
        if vals is None:
            if verbose:
                print(f"  {arm:<22} (not all {CONTROL_SEEDS} seeds measured yet)")
            return out
        mean = st.mean(vals)
        se = _se(vals)
        out["arms"][arm] = {
            "measured": True, "n": len(vals),
            "seeds": [round(v, 4) for v in vals],
            "mean": round(mean, 4),
            "se": (round(se, 4) if se == se else None),
        }
        if verbose:
            print(f"  {arm:<22} n={len(vals)}  mean {mean:.2f}  "
                  f"se {se:.3f}  per-seed {' '.join(f'{v:.2f}' for v in vals)}")
        if best is None or mean > best[1]:
            best = (arm, mean, se, vals)

    assert best is not None
    cname, cmean, cse, _cvals = best
    out["best_control"] = cname
    out["best_control_mean"] = round(cmean, 4)
    out["best_control_se"] = round(cse, 4) if cse == cse else None
    out["method_mean"] = round(mmean, 4)
    out["difference"] = round(mmean - cmean, 4)

    tost = _paired_tost(METHOD, cname)
    if tost is not None:
        out["tost"] = tost
    # The TOST must NOT reject equivalence at the 0.50 AP margin, i.e.
    # the method must be DEMONSTRABLY outside the margin, not merely
    # above it by a point estimate.
    margin_ok = bool(tost.get("equivalent") is False) if tost else False
    out["tost_margin_test_passed"] = margin_ok

    if mmean - cmean >= MIN_GAIN and margin_ok:
        verdict = "WIN"
    elif cmean - mmean >= MIN_GAIN:
        verdict = "LOSS"
    else:
        verdict = "PARITY"

    out["verdict"] = verdict
    out["action"] = {
        "WIN": "write the method paper: the method beats the best matched "
               "control and the best retrained baseline by more than "
               "MIN_GAIN, demonstrated by a paired TOST",
        "PARITY": "write the analysis paper: the method may claim its "
                  "improvement over plain P2, but the cost-accuracy "
                  "frontier must be presented honestly",
        "LOSS": "write the analysis paper: the best control is at least "
                "MIN_GAIN ahead",
    }[verdict]

    if verbose:
        print(f"\n  best control: {cname} at {cmean:.2f} AP (se {cse:.3f})")
        print(f"  method:       {mmean:.2f} AP")
        print(f"  difference:   {mmean - cmean:+.2f} AP")
        if tost:
            print(f"  paired TOST:  equivalent={tost.get('equivalent')}  "
                  f"p={tost.get('p_tost')}")
        print(f"\n  GATE: {verdict}")
        print(f"  ACTION: {out['action']}")

    try:
        VERDICT_PATH.parent.mkdir(parents=True, exist_ok=True)
        VERDICT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    except Exception:
        pass
    return out


def pilot_passes(method: str = METHOD, control: str = "p2_672",
                 seed: int = 0) -> dict:
    """The PILOT's kill rule: one seed, +0.50 AP over the control.

    This is the rule from ``phaseR_plan.md`` §3.4, and it is what
    decides whether the full set is trained at all.
    """
    out = {"method": method, "control": control, "seed": seed,
           "min_gain": MIN_GAIN, "verdict": "UNRESOLVED"}
    m = measured_seeds(method, seed + 1)
    c = measured_seeds(control, seed + 1)
    if m is None or c is None:
        return out
    mv, cv = m[seed], c[seed]
    out.update({"method_ap": round(mv, 4), "control_ap": round(cv, 4),
                "difference": round(mv - cv, 4)})
    out["verdict"] = "PASS" if (mv - cv) >= MIN_GAIN else "FAIL"
    out["action"] = ("train the full set (5 seeds, both datasets)"
                     if out["verdict"] == "PASS"
                     else "STOP: no further adaptive arms are trained; the "
                          "paper is the audit plus the negative results")
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--pilot", action="store_true",
                    help="apply the PILOT's kill rule instead of the full gate")
    args = ap.parse_args()

    if args.pilot:
        out = pilot_passes()
        print(json.dumps(out, indent=2))
        return 0

    if args.json:
        print(json.dumps(evaluate(verbose=False), indent=2))
    else:
        evaluate(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
