"""The Phase Q gate - ONE implementation, used by every caller.

WHY THIS IS A MODULE AND NOT INLINE SCRIPT.
    The Phase Q gate decides whether the study writes the method paper or the
    analysis paper.  It is the single most consequential number in the
    project, and if the finisher that launches the next step and the report
    that explains the result each carried their own copy of the rule, a
    one-character difference between them would show up as "the report says
    LOSS but the queue went on to AI-TOD".  So the rule lives here, once, and
    everything that needs a verdict calls it.  (This is the same discipline as
    ``ofsw/phaseP2_gate.py``, and for the same reason.)

THE RULE (pre-registered in ``phaseQ_plan.md`` before any control was trained).
    Let ``M`` be the five-seed mean of ``p2_haarstem_1280`` measured with the
    SHARED evaluator (26.93 AP), and let ``C`` be the mean of the BETTER of
    the two matched-cost controls:

        stock_736   32.12 GFLOPs   (-2.6 % of the method's 32.979)
        p2_672      33.57 GFLOPs   (+1.8 % of the method's 32.979)

    Let ``se(C)`` be the standard error of that control's three-seed mean.

    WIN     ``M - C >= 0.50``  AND  ``M - C > 2 * se(C)``
    PARITY  ``|M - C| < 0.50``
    LOSS    ``C - M >= 0.50``

    0.50 AP is the study's own ``MIN_GAIN`` (PROTOCOL section 2.1) and
    "more than 2 x se" is the margin rule every other arm of this study is
    decided by.  The three-way reading is the same shape as the Phase P
    STRONG/WEAK/FAIL rule.

    The controls are the BETTER of the two that decides, because a claim
    cannot survive against a control that was chosen for it: the method has
    to beat the strongest of the two matched controls, not the weaker one.

WHAT THIS MODULE DELIBERATELY DOES NOT DO.
    It does not interpolate a control from the size curve instead of measuring
    it, does not average the two controls, does not substitute a training-time
    metric for the shared evaluator's, does not drop an outlier seed, and does
    not re-derive the thresholds - the thresholds are constants here because
    they were committed in advance, and a threshold that can move after the
    measurement is not a threshold.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from ofsw.paths import ROOT

#: The pre-registered thresholds.  Do not edit: they were committed in
#: ``phaseQ_plan.md`` BEFORE any control was trained.
MIN_GAIN = 0.50       # the study's own MIN_GAIN (PROTOCOL section 2.1)
SE_MULTIPLIER = 2.0   # the study's margin rule

#: The METHOD arm, and the number of seeds it has.
METHOD = "p2_haarstem_1280"
METHOD_SEEDS = 5

#: The two MATCHED-COST controls, and the number of seeds each has.
#: The order is the order in the plan, and the verdict takes the BETTER of
#: the two - so the order does not affect the outcome.
CONTROLS = ("stock_736", "p2_672")
CONTROL_SEEDS = 3

#: Where the shared evaluator writes its measurements.
EVAL_DIR = ROOT / "results" / "eval"

#: Where the verdict is written, so a later caller does not have to
#: recompute it and cannot disagree with it.
VERDICT_PATH = ROOT / "results" / "phaseQ_verdict.json"


def measured_seeds(variant: str, n: int) -> list[float] | None:
    """The shared-evaluator mAP50-95 of each seed of ``variant``, in AP.

    Returns ``None`` if any of the ``n`` seeds has not been measured yet, so
    a partial expansion can never be read as a finished one.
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


def evaluate(verbose: bool = True) -> dict:
    """Compute the Phase Q gate verdict from the measured runs.

    Returns a dict with the verdict (``WIN`` / ``PARITY`` / ``LOSS`` /
    ``UNRESOLVED``), the numbers behind it, and the action the protocol
    prescribes.
    """
    out: dict = {
        "arms": {},
        "verdict": "UNRESOLVED",
        "action": "wait",
        "thresholds": {"min_gain": MIN_GAIN, "se_multiplier": SE_MULTIPLIER},
    }

    mvals = measured_seeds(METHOD, METHOD_SEEDS)
    if mvals is None:
        if verbose:
            print(f"  {METHOD:<22} (not all {METHOD_SEEDS} seeds measured yet)")
        return out
    mmean = st.mean(mvals)
    mse = _se(mvals)
    out["arms"][METHOD] = {
        "measured": True,
        "n": len(mvals),
        "seeds": [round(v, 4) for v in mvals],
        "mean": round(mmean, 4),
        "se": (round(mse, 4) if mse == mse else None),
    }
    if verbose:
        print(f"  {METHOD:<22} n={len(mvals)}  mean {mmean:.2f}  "
              f"se {mse:.3f}  per-seed {' '.join(f'{v:.2f}' for v in mvals)}")

    best: tuple[str, float, float, list[float]] | None = None
    for arm in CONTROLS:
        vals = measured_seeds(arm, CONTROL_SEEDS)
        if vals is None:
            if verbose:
                print(f"  {arm:<22} (not all {CONTROL_SEEDS} seeds measured yet)")
            return out
        mean = st.mean(vals)
        se = _se(vals)
        out["arms"][arm] = {
            "measured": True,
            "n": len(vals),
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
    cname, cmean, cse, cvals = best
    out["best_control"] = cname
    out["best_control_mean"] = round(cmean, 4)
    out["best_control_se"] = (round(cse, 4) if cse == cse else None)
    out["method_mean"] = round(mmean, 4)
    out["difference"] = round(mmean - cmean, 4)

    margin_ok = (mmean - cmean) > SE_MULTIPLIER * cse if cse == cse else False
    if mmean - cmean >= MIN_GAIN and margin_ok:
        verdict = "WIN"
    elif cmean - mmean >= MIN_GAIN:
        verdict = "LOSS"
    else:
        verdict = "PARITY"

    out["verdict"] = verdict
    out["margin_test_passed"] = bool(margin_ok)
    out["action"] = {
        "WIN": "write the method paper: the method beats the matched-cost "
               "control by more than MIN_GAIN and by more than 2 standard "
               "errors",
        "PARITY": "the method may still claim its improvement over plain P2, "
                  "but the cost-accuracy frontier must be presented honestly: "
                  "matched-resolution controls reach similar accuracy",
        "LOSS": "write the analysis paper: plain resolution at matched cost "
                "is better",
    }[verdict]

    if verbose:
        print(f"\n  best control: {cname} at {cmean:.2f} AP (se {cse:.3f})")
        print(f"  method:       {mmean:.2f} AP")
        print(f"  difference:   {mmean - cmean:+.2f} AP")
        print(f"\n  GATE: {verdict}")
        print(f"    WIN:    method - control >= {MIN_GAIN} and > "
              f"{SE_MULTIPLIER:g}*se(control)")
        print(f"    PARITY: |method - control| < {MIN_GAIN}")
        print(f"    LOSS:   control - method >= {MIN_GAIN}")
        print(f"  ACTION: {out['action']}")

    try:
        VERDICT_PATH.parent.mkdir(parents=True, exist_ok=True)
        VERDICT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    except Exception:
        pass
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true",
                    help="print the verdict as JSON and nothing else")
    args = ap.parse_args()

    if args.json:
        print(json.dumps(evaluate(verbose=False), indent=2))
    else:
        evaluate(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
