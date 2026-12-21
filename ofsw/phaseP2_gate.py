"""The Phase P2 five-seed gate - ONE implementation, used by every caller.

WHY THIS IS A MODULE AND NOT INLINE SCRIPT.
    The five-seed gate decides whether the study continues (AI-TOD, the second
    detector family) or stops and the analysis paper is written instead.  It
    is therefore the single most consequential number in the project.  If the
    finisher that launches the next phase and the report that explains the
    result each carried their own copy of the rule, a one-character
    difference between them would show up as "the report says FAIL but the
    queue went on to AI-TOD".  So the rule lives here, once, and everything
    that needs a verdict calls it.

THE RULE (pre-registered in ``phaseP2_plan.md`` before seeds 1-4 started).
    Let ``M`` be the five-seed mean of ``p2_haarstem_1280`` measured with the
    SHARED evaluator, and ``se(M)`` its standard error.  The reference is
    plain ``p2`` at 25.62 AP (the frozen 5-seed mean).

    STRONG   ``M >= 26.39``  AND  ``M - 25.62 >= 2 * se(M)``
    WEAK     ``M >= 26.13``  but the margin test fails
    FAIL     ``M < 26.13``   -> stop; write the analysis paper

    STRONG and WEAK both continue to AI-TOD and the second family; they
    differ in whether a MARGIN may be claimed.  FAIL stops.

WHAT THIS MODULE DELIBERATELY DOES NOT DO.
    It does not average across arms, does not substitute a training-time
    metric for the shared evaluator's, does not drop an outlier seed, and
    does not re-derive the thresholds - the thresholds are constants here
    because they were committed in advance, and a threshold that can move
    after the measurement is not a threshold.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from ofsw.paths import ROOT

#: The pre-registered thresholds.  Do not edit: they were committed in
#: ``phaseP2_plan.md`` BEFORE seeds 1-4 were launched.
PASS_BAR = 26.39      # plain P2 (25.62) + 3 % relative
WEAK_BAR = 26.13      # the study's frozen Tier-2 bar
REFERENCE = 25.62     # plain ``p2``, the frozen 5-seed mean

#: The two arms of the paired comparison.  The first is the METHOD, the
#: second is the BASIS CONTROL that says whether the wavelet matters.
ARMS = ("p2_haarstem_1280", "p2_s2d_1280")

#: Where the shared evaluator writes its measurements.
EVAL_DIR = ROOT / "results" / "eval"

#: Where the verdict is written, so a later caller does not have to
#: recompute it and cannot disagree with it.
VERDICT_PATH = ROOT / "results" / "phaseP2_verdict.json"


def measured_seeds(variant: str, n: int = 5) -> list[float] | None:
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


def evaluate(verbose: bool = True) -> dict:
    """Compute the Phase P2 gate verdict from the measured runs.

    Returns a dict with the verdict (``STRONG`` / ``WEAK`` / ``FAIL`` /
    ``UNRESOLVED``), the numbers behind it, and the action the protocol
    prescribes.
    """
    out: dict = {"arms": {}, "verdict": "UNRESOLVED", "action": "wait"}

    for arm in ARMS:
        vals = measured_seeds(arm)
        if vals is None:
            out["arms"][arm] = {"measured": False}
            if verbose:
                print(f"  {arm:<22} (not all five seeds measured yet)")
            return out
        mean = st.mean(vals)
        se = _se(vals)
        out["arms"][arm] = {
            "measured": True,
            "seeds": [round(v, 4) for v in vals],
            "mean": round(mean, 4),
            "se": (round(se, 4) if se == se else None),
        }
        if verbose:
            print(f"  {arm:<22} n={len(vals)}  mean {mean:.2f}  "
                  f"se {se:.3f}  per-seed {' '.join(f'{v:.2f}' for v in vals)}")

    h = out["arms"][ARMS[0]]
    s = out["arms"][ARMS[1]]
    mean_h = h["mean"]
    se_h = h["se"] if h["se"] is not None else float("nan")

    # The BASIS comparison: the two arms differ only in the wavelet basis
    # and are trained on the same data at the same size, so the difference
    # is reported PAIRED.
    d = [a - b for a, b in zip(h["seeds"], s["seeds"])]
    dm = st.mean(d)
    dse = _se(d)
    out["basis_difference"] = {
        "mean": round(dm, 4),
        "se": (round(dse, 4) if dse == dse else None),
        "n": len(d),
    }
    if verbose:
        print(f"\n  basis difference (haar - s2d): {dm:+.2f} AP "
              f"(se {dse:.3f})")

    margin_ok = (mean_h - REFERENCE) >= 2 * se_h if se_h == se_h else False
    if mean_h >= PASS_BAR and margin_ok:
        verdict = "STRONG"
    elif mean_h >= WEAK_BAR:
        verdict = "WEAK"
    else:
        verdict = "FAIL"

    out["verdict"] = verdict
    out["mean_method"] = mean_h
    out["margin_over_reference"] = round(mean_h - REFERENCE, 4)
    out["margin_test_passed"] = bool(margin_ok)
    out["thresholds"] = {"pass": PASS_BAR, "weak": WEAK_BAR,
                         "reference": REFERENCE}
    out["action"] = {
        "STRONG": "run AI-TOD and the second detector family; a margin may "
                  "be claimed",
        "WEAK": "run AI-TOD and the second detector family; report the gain "
                "with its interval and do NOT claim a margin",
        "FAIL": "stop; do not run AI-TOD or the second family; write the "
                "analysis paper",
    }[verdict]

    if verbose:
        print(f"\n  GATE on the five-seed mean {mean_h:.2f}: {verdict}")
        print(f"    STRONG: mean >= {PASS_BAR} and mean - {REFERENCE} >= 2*se")
        print(f"    WEAK:   mean >= {WEAK_BAR}")
        print(f"    FAIL:   mean < {WEAK_BAR}  -> stop, do not run steps 2-4")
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
