#!/usr/bin/env python3
"""Phase R, Candidate 1: the decisive test, with NO training.

WHAT THIS IS
------------
``ofsw/phaseR_probe.py`` measured the headroom question on ONE seed:
``stock_1024_s0`` trained at 1024 px and evaluated at 736 px reaches
27.35 AP, against ``stock_736_s0``'s 27.05 AP at the same inference
cost.  The gap was +0.30 AP - below the protocol's own 0.50 AP
``MIN_GAIN`` - and it was ONE seed, so it was a hint rather than a
result.

Candidate 1 ("Train High, Test Cheap") says: train at 1024, test at
736, and keep the resolution knowledge.  The hypothesis is that the
+0.30 AP becomes a real gain once it is measured properly, on FIVE
seeds of each side.

This script runs that measurement.  It needs NO training: the five
``stock_1024`` checkpoints and the five ``stock_736`` checkpoints are
already trained.  It costs a few minutes of GPU.

THE DECISION RULE (pre-registered, before the measurement)
-----------------------------------------------------------
The comparison is at an IDENTICAL inference cost (736 px, 31.9 GFLOPs on
both sides), so the only thing that differs is the TRAINING resolution.

    Candidate 1 is DEAD  <=>  the five-seed mean of the 1024-trained
                               model at 736 px does not exceed the
                               five-seed mean of the 736-trained model
                               at 736 px by the protocol's MIN_GAIN.

``PROTOCOL.md`` section 5 sets MIN_GAIN at 0.5 AP, and it is the same
number the paper's bar uses, so the same number decides here.

The statistical statement is made with a PAIRED TOST at the +-0.5 AP
margin, because the paired comparison is what the study's own
``ofsw/tost.py`` does, AND with an UNPAIRED Welch test, because the two
arms are DIFFERENT ARCHITECTURES and seed pairing has no real basis
between them.  A reviewer can object to the pairing, so both are
reported and the equivalence claim is only made if BOTH support it.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_cand1 \
        --device 1 --out results/phaseR_cand1.json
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

#: The protocol's MIN_GAIN, in AP points.  The same number the paper's
#: bar uses, so the same number decides here.
MIN_GAIN_AP = 0.5

#: The equivalence margin for the TOST, in AP points.
MARGIN_AP = 0.5

#: The inference sizes both arms are evaluated at.  736 is the matched
#: comparison; 640 and 800 are the curve around it, so the result is a
#: curve and not a single point that could be an accident.
EVAL_SIZES = [640, 736, 800]

#: The size at which the matched-cost comparison is made.
MATCHED_SIZE = 736

#: The two arms: the same inference cost, a different training resolution.
ARMS = {
    "high_trained": {"run": "stock_1024_s{seed}", "trained_at": 1024},
    "native_trained": {"run": "stock_736_s{seed}", "trained_at": 736},
}

SEEDS = [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------------------
def probe_run(run: str, imgsz: int, device: str, dataset: str = "visdrone"
              ) -> float | None:
    """Measure one checkpoint at one input size; returns mAP50-95 in AP."""
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.phaseR_probe import _val_args

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    if not weights.exists():
        return None
    model = attempt_load_one_weight(str(weights))[0].float()
    va = _val_args(weights, imgsz, device)
    # The DATASET is a parameter, not a constant: VisDrone's labels and
    # AI-TOD's are different files, so a hardcoded yaml would evaluate
    # the AI-TOD checkpoint against the WRONG ground truth - which
    # produces a number, and a plausible-looking one, that measures
    # nothing.
    #
    # The AI-TOD yaml must be the one the checkpoints were TRAINED on:
    # ``datasets/aitod_phaseD/aitod_phaseD.yaml`` (1495 train / 374 val).
    # The other candidate, ``datasets/aitod_yolo/aitod.yaml``, points at
    # an ``images/val`` directory that holds ZERO images on this machine
    # (only the labels were converted), so evaluating against it raises
    # FileNotFoundError.  The phaseD split is also the one every AI-TOD
    # arm in ``runs/`` was trained on - see ``runs/*aitod*/args.yaml`` -
    # so it is the only choice that makes the numbers comparable with
    # the rest of the study.
    if dataset != "visdrone":
        va = dict(va)
        va["data"] = str(ROOT / "datasets" / "aitod_phaseD"
                         / "aitod_phaseD.yaml")
    validator = DetectionValidator(args=va)
    out = validator(model=model)
    return float(out["metrics/mAP50-95(B)"]) * 100.0


# --------------------------------------------------------------------------------------
# the statistics
# --------------------------------------------------------------------------------------
def welch_t(a: np.ndarray, b: np.ndarray) -> dict:
    """A two-sided Welch t-test on two INDEPENDENT samples.

    The two arms are different architectures, so the seeds are not
    genuinely paired: the seed fixes the initialisation and the data
    order, but not the same thing in two different models.  The unpaired
    test is the conservative one, so it is reported next to the paired
    TOST.
    """
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return {"t": float("nan"), "df": float("nan"),
                "p": float("nan"), "se": float("nan")}
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return {"t": float("nan"), "df": float("nan"),
                "p": float("nan"), "se": 0.0}
    t = (m1 - m2) / se
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    # The two-sided p from the study's OWN Student-t implementation in
    # ofsw/tost.py, so this number and the committed TOST result come
    # from the same distribution code.
    p = _t_sf_two_sided(t, df)
    return {"t": float(t), "df": float(df), "p": float(p), "se": float(se)}


def _t_sf_two_sided(t: float, df: float) -> float:
    """The two-sided p-value of a Student-t.

    Taken from the study's OWN implementation in ``ofsw/tost.py``, which
    is the code that produced the committed ``results/tost.json``.  Using
    the same distribution code means this script and that artifact cannot
    disagree about what a p-value is.

    (This module previously carried its own incomplete-beta
    implementation.  It was wrong - ``I_0.5(0.5, 0.5)`` came out as
    -3.93 - and a wrong p-value is worse than no p-value, because it
    looks like a measurement.  The one in ofsw/tost.py is the validated
    one.)
    """
    from ofsw.tost import _t_cdf, _t_sf
    if not np.isfinite(t) or not np.isfinite(df):
        return float("nan")
    if t > 0:
        return 2.0 * _t_sf(t, df)
    return 2.0 * _t_cdf(t, df)


def _t_ppf(p: float, df: float) -> float:
    """The Student-t quantile, from the study's own implementation."""
    from ofsw.tost import _t_ppf as _ppf
    return _ppf(p, df)


def paired_tost(a: np.ndarray, b: np.ndarray, margin: float) -> dict:
    """The paired TOST on the seed-paired differences."""
    d = a - b
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if se == 0:
        return {"mean": mean, "se": 0.0, "ci_low": mean, "ci_high": mean,
                "p_lower": float("nan"), "p_upper": float("nan"),
                "p_tost": float("nan"), "equivalent": False,
                "per_seed_difference": {str(i): float(v)
                                        for i, v in enumerate(d)}}
    t_lower = (mean + margin) / se
    t_upper = (mean - margin) / se
    p_lower = _t_sf_two_sided(t_lower, n - 1)
    p_upper = _t_sf_two_sided(t_upper, n - 1)
    p_tost = max(p_lower, p_upper)
    # The 90 % two-sided Student-t quantile, from the study's own
    # implementation - not a hardcoded table entry, so it cannot drift
    # from the distribution the p-values come from.
    crit = _t_ppf(0.95, n - 1)
    lo, hi = mean - crit * se, mean + crit * se
    equivalent = bool(lo >= -margin and hi <= margin)
    return {"mean": mean, "se": float(se), "sd": float(sd),
            "ci_low": float(lo), "ci_high": float(hi),
            "p_lower": float(p_lower), "p_upper": float(p_upper),
            "p_tost": float(p_tost), "equivalent": equivalent,
            "margin": margin,
            "per_seed_difference": {str(i): float(v) for i, v in enumerate(d)}}


# --------------------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Phase R Candidate 1: the decisive 5-seed test at a "
                    "matched inference cost, with no training")
    ap.add_argument("--device", default="1")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_cand1.json"))
    ap.add_argument("--dataset", default="visdrone",
                    help="visdrone or aitod. Without it the AI-TOD arm "
                         "would be evaluated against VISDRONE's labels, "
                         "which produces a plausible-looking number that "
                         "measures nothing.")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # The ARM NAMES depend on the dataset, because the checkpoints do.
    # On AI-TOD the 1024-trained and the 672-trained checkpoints are the
    # ones that exist; on VisDrone they are the 1024 and the 736.
    if args.dataset == "aitod":
        arms = dict(ARMS)
        arms["high_trained"] = {"run": "stock_1024aitod_s{seed}",
                                "trained_at": 1024}
        arms["native_trained"] = {"run": "stock_736aitod_s{seed}",
                                  "trained_at": 736}
    else:
        arms = ARMS

    aps: dict[str, dict[int, list[float]]] = {
        a: {s: [] for s in EVAL_SIZES} for a in arms}
    records: list[dict] = []

    # The GFLOPs, from the REAL checkpoint, at every size under test:
    # the claim "identical inference cost" has to be measured, not assumed.
    gflops: dict[str, dict[int, float]] = {a: {} for a in arms}
    try:
        from ultralytics.nn.tasks import attempt_load_one_weight
        from ofsw.flops import gflops_or_raise
        for arm_name, arm in arms.items():
            run = arm["run"].format(seed=seeds[0])
            w = ROOT / "runs" / run / "weights" / "best.pt"
            if w.exists():
                m = attempt_load_one_weight(str(w))[0].float().cpu()
                for s in EVAL_SIZES:
                    gflops[arm_name][s] = round(gflops_or_raise(m, s), 3)
    except Exception as exc:  # pragma: no cover - reported, not hidden
        print(f"[cand1] GFLOPs could not be measured: {exc}")

    for seed in seeds:
        for arm_name, arm in arms.items():
            run = arm["run"].format(seed=seed)
            for size in EVAL_SIZES:
                ap = probe_run(run, size, args.device, args.dataset)
                if ap is None:
                    print(f"[cand1] {run}: NO CHECKPOINT - skipped")
                    continue
                aps[arm_name][size].append(ap)
                records.append({"arm": arm_name, "run": run, "seed": seed,
                                "imgsz": size,
                                "trained_at": arm["trained_at"],
                                "gflops": gflops[arm_name].get(size),
                                "map50_95": round(ap, 4)})
                print(f"[cand1] {arm_name:<16} {run:<18} "
                      f"trained@{arm['trained_at']} eval@{size} "
                      f"{ap:6.3f} AP", flush=True)

    hi = np.asarray(aps["high_trained"][MATCHED_SIZE], dtype=float)
    lo = np.asarray(aps["native_trained"][MATCHED_SIZE], dtype=float)
    n = min(len(hi), len(lo))
    hi, lo = hi[:n], lo[:n]

    if n < 2:
        print("[cand1] not enough paired measurements")
        return 1

    delta = float(hi.mean() - lo.mean())
    paired = paired_tost(hi, lo, MARGIN_AP)
    unpaired = welch_t(hi, lo)

    # The unpaired TOST as well: the conservative version of the same
    # equivalence question.
    se_u = unpaired["se"]
    if se_u > 0:
        t_lower = (delta + MARGIN_AP) / se_u
        t_upper = (delta - MARGIN_AP) / se_u
        p_lower = _t_sf_two_sided(t_lower, n + n - 2)
        p_upper = _t_sf_two_sided(t_upper, n + n - 2)
        p_tost_u = max(p_lower, p_upper)
        crit_u = _t_ppf(0.95, n + n - 2)
        lo_u = delta - crit_u * se_u
        hi_u = delta + crit_u * se_u
        equivalent_u = bool(lo_u >= -MARGIN_AP and hi_u <= MARGIN_AP)
    else:
        p_tost_u = float("nan")
        lo_u = hi_u = float("nan")
        equivalent_u = False

    # The DECISION: Candidate 1 is alive only if it clears MIN_GAIN.
    alive = bool(delta >= MIN_GAIN_AP)
    # And the equivalence statement holds only if BOTH tests agree.
    equivalent_both = bool(paired["equivalent"] and equivalent_u)

    out = {
        "purpose": "Candidate 1 (Train High, Test Cheap): does training at "
                   "1024 px beat training at 736 px when BOTH are evaluated "
                   "at 736 px (identical inference cost)?",
        "seeds": seeds,
        "n_pairs": n,
        "matched_size": MATCHED_SIZE,
        "eval_sizes": EVAL_SIZES,
        "records": records,
        "gflops": gflops,
        "curve": {
            str(size): {
                "high_trained_mean": float(np.mean(aps["high_trained"][size]))
                if aps["high_trained"][size] else float("nan"),
                "native_trained_mean": float(np.mean(aps["native_trained"][size]))
                if aps["native_trained"][size] else float("nan"),
                "delta": float(np.mean(aps["high_trained"][size])
                               - np.mean(aps["native_trained"][size]))
                if aps["high_trained"][size] and aps["native_trained"][size]
                else float("nan"),
            } for size in EVAL_SIZES
        },
        "arms": {
            "high_trained": {"mean": float(hi.mean()), "sd": float(hi.std(ddof=1)),
                             "se": float(hi.std(ddof=1) / np.sqrt(n)),
                             "values": [float(v) for v in hi],
                             "trained_at": 1024, "imgsz": MATCHED_SIZE},
            "native_trained": {"mean": float(lo.mean()), "sd": float(lo.std(ddof=1)),
                               "se": float(lo.std(ddof=1) / np.sqrt(n)),
                               "values": [float(v) for v in lo],
                               "trained_at": 736, "imgsz": MATCHED_SIZE},
        },
        "delta_ap": delta,
        "min_gain_ap": MIN_GAIN_AP,
        "paired_tost": paired,
        "unpaired_tost": {"mean": delta, "se": float(se_u),
                           "ci_low": float(lo_u), "ci_high": float(hi_u),
                           "p_lower": float(p_lower) if se_u > 0 else float("nan"),
                           "p_upper": float(p_upper) if se_u > 0 else float("nan"),
                           "p_tost": float(p_tost_u),
                           "equivalent": equivalent_u},
        "unpaired_welch_t": unpaired,
        "equivalent_under_both_tests": equivalent_both,
        "candidate_1_alive": alive,
        "verdict": ("ALIVE: the 1024-trained model clears MIN_GAIN at a "
                    "matched inference cost; report the training cost "
                    "next to it."
                    if alive else
                    "DEAD: the 1024-trained model does not clear MIN_GAIN "
                    "at a matched inference cost."),
        "note": "The seeds are NOT genuinely paired across the two arms - "
                "they are different architectures, so the seed fixes a "
                "different random draw in each. The paired TOST is "
                "reported because it is the study's own convention, and "
                "the unpaired TOST and Welch test are reported because "
                "they are the conservative version of the same question.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))

    print("\n" + "=" * 76)
    print(f"CANDIDATE 1 - Train High, Test Cheap - {n} seeds at "
          f"{MATCHED_SIZE} px (matched inference cost)")
    print("=" * 76)
    print(f"  1024-trained @ {MATCHED_SIZE}: {hi.mean():.4f} AP "
          f"(se {hi.std(ddof=1)/np.sqrt(n):.4f})")
    print(f"   736-trained @ {MATCHED_SIZE}: {lo.mean():.4f} AP "
          f"(se {lo.std(ddof=1)/np.sqrt(n):.4f})")
    print(f"  delta = {delta:+.4f} AP   MIN_GAIN = {MIN_GAIN_AP} AP")
    print("-" * 76)
    print(f"  paired TOST:   p = {paired['p_tost']:.4f}  "
          f"90% CI [{paired['ci_low']:+.3f}, {paired['ci_high']:+.3f}]  "
          f"equivalent: {paired['equivalent']}")
    print(f"  unpaired TOST: p = {p_tost_u:.4f}  "
          f"90% CI [{lo_u:+.3f}, {hi_u:+.3f}]  equivalent: {equivalent_u}")
    print(f"  Welch t:       t = {unpaired['t']:.3f}  df = {unpaired['df']:.1f}  "
          f"p = {unpaired['p']:.4f}")
    print("-" * 76)
    print(f"  VERDICT: {out['verdict']}")
    print(f"  written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
