#!/usr/bin/env python3
"""Paired TOST equivalence test for the study's parity claims.

WHY THIS EXISTS
---------------
REPORT.md section 12.2 lists a missing limitation:

    The candidate-vs-baseline comparison is a null result, not an
    equivalence test.  Parity here means "the effect is not distinguishable
    from zero at this sample size".  A paired TOST would be the right
    instrument for claiming equivalence.

The study reports "parity" (candidate +0.12 AP against the stock
baseline, se 0.10 AP) on the strength of a NON-SIGNIFICANT difference.
That is a weaker statement than equivalence: a null result is consistent
with a small effect that the sample size could not resolve.  Claiming
equivalence needs an instrument that can actually demonstrate it.

**TOST** (two one-sided tests) does that.  For a margin ``delta``, the
null hypothesis of non-equivalence is ``|mu_diff| >= delta``.  It is
rejected when BOTH one-sided tests reject:

    lower bound of the CI  >  -delta      (one-sided t-test, lower tail)
    upper bound of the CI  <   delta      (one-sided t-test, upper tail)

If both reject, the effect is *demonstrably* inside the margin, and
equivalence is established at that margin.

THE TEST IS PAIRED
------------------
The seeds are matched: seed *i* of the candidate and seed *i* of the
baseline share the initialisation, the data order and the augmentation
stream.  Pairing removes the between-seed variance - which is by far the
largest term here - and is therefore much more sensitive than comparing
two independent means.

This matters concretely.  The candidate-vs-baseline difference is
+0.12 AP with an UNPAIRED se of 0.10 AP.  A paired test on the same
data is typically several times tighter, because the seed-to-seed
variation largely cancels.

WHY THE MARGIN IS +/-0.5 AP
---------------------------
0.5 AP is the protocol's own MIN_GAIN rule (PROTOCOL.md section 5): a
gain smaller than this is not a contribution.  So the question "are the
two models equivalent?" is asked at exactly the margin that decides
whether a difference would have mattered.  The margin is stated in the
output, and it is configurable, so a reader who prefers a tighter or
looser margin can see the answer at that margin too.

WHAT IT CANNOT SHOW
-------------------
A TOST that FAILS to reject does not prove the models differ.  With five
seeds, the study can only demonstrate equivalence at a margin the data
support.  The output says so explicitly, in both directions, rather than
leaving the reader to infer it from a p-value.

Usage::

    python3 ofsw/tost.py
    python3 ofsw/tost.py --margin 0.003
    python3 ofsw/tost.py --pairs haarpar_static:p2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np

ROOT = _ROOT
SEED_RE = re.compile(r"_s(\d+)$")

#: The protocol's own MIN_GAIN rule, in mAP50-95 units.
PROTOCOL_MIN_GAIN = 0.005

#: The comparisons the study's parity claims rest on.  Each is
#: ``(label, candidate variant, baseline variant, dataset)``.
#
# The AI-TOD variants carry the dataset in the name, so the AI-TOD
# candidate is ``haarpar_staticaitod`` and the AI-TOD stock baseline is
# ``stockaitod``.
DEFAULT_PAIRS = [
    ("candidate vs stock, VisDrone", "haarpar_static", "baseline_stock", "visdrone"),
    ("candidate vs P2, VisDrone", "haarpar_static", "p2", "visdrone"),
    ("candidate vs stock, AI-TOD", "haarpar_staticaitod", "stockaitod", "aitod"),
    ("candidate vs P2, AI-TOD", "haarpar_staticaitod", "p2aitod", "aitod"),
]


def load_records() -> list[dict]:
    """Every re-measured run, from ``results/eval/summary.json``.

    Only the runs that are still FINISHED are returned: the summary file
    persists across invocations, and a run that was measured when it was
    finished and has since been retrained keeps its old record, which
    holds the number of the old training attempt.
    """
    from ofsw.decide import _eval_records

    return _eval_records()


def variant_of(run: str) -> str:
    """The variant name of a run: the name without its per-seed suffix."""
    return SEED_RE.sub("", run)


def dataset_of(record: dict) -> str:
    """``"aitod"`` or ``"visdrone"``, from the record's own data path."""
    data = str(record.get("data", ""))
    if "aitod" in data.lower():
        return "aitod"
    return "visdrone"


def seeds_for(records: list[dict], variant: str, dataset: str) -> dict[int, float]:
    """``{seed: mAP50-95}`` for a variant on a dataset."""
    out: dict[int, float] = {}
    for rec in records:
        if variant_of(rec["run"]) != variant:
            continue
        if dataset_of(rec) != dataset:
            continue
        m = SEED_RE.search(rec["run"])
        if not m:
            continue
        try:
            out[int(m.group(1))] = float(rec["map50_95"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def paired_differences(cand: dict[int, float], base: dict[int, float]
                       ) -> list[tuple[int, float]]:
    """The per-seed differences, over the seeds BOTH sides have.

    Only the seeds that exist on both sides are used.  An unpaired
    comparison would silently change the seed set between the two
    variants, which is exactly the artefact the pairing is meant to
    avoid.
    """
    shared = sorted(set(cand) & set(base))
    return [(s, cand[s] - base[s]) for s in shared]


def tost(diffs: list[float], margin: float) -> dict:
    """A two-one-sided-tests equivalence test on the paired differences.

    Returns a dict with the decision, the confidence interval, the two
    one-sided p-values and the TOST p-value (the larger of the two, which
    is the correct combination for TOST).
    """
    n = len(diffs)
    out = {
        "n": n,
        "margin": margin,
        "mean_difference": None,
        "sd": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "p_lower": None,
        "p_upper": None,
        "p_tost": None,
        "equivalent": None,
        "note": "",
    }
    if n < 2:
        out["note"] = ("fewer than two paired seeds; a TOST needs at least "
                       "two to estimate a variance")
        return out

    d = np.asarray(diffs, dtype=float)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1

    # A zero-variance sample has no standard error, so the t statistic is
    # undefined.  The case is not hypothetical: a run whose per-seed
    # differences are all exactly zero would produce it, and a division by
    # zero would abort the whole report over one degenerate row.
    #
    # The answer in that case is unambiguous.  If every difference is
    # exactly zero, the mean difference is exactly zero, the 90 % CI is
    # the single point 0, and that point is inside any positive margin -
    # so the models are exactly equivalent at that margin.
    if se == 0.0:
        out.update({
            "mean_difference": mean,
            "sd": 0.0,
            "se": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "p_lower": 0.0,
            "p_upper": 0.0,
            "p_tost": 0.0,
            "equivalent": True,
            "note": (f"every paired difference is exactly {mean * 100:+.2f} AP "
                     f"(zero variance), so the 90 % CI is the single point "
                     f"{mean * 100:+.2f} AP and lies inside the "
                     f"+/-{margin * 100:.2f} AP margin"),
        })
        return out

    # The two one-sided tests.  Each rejects one side of the
    # non-equivalence null hypothesis ``|mu| >= margin``:
    #
    #   lower test: H0 "mu <= -margin" against H1 "mu > -margin".
    #               Rejecting it shows the effect is above -margin.
    #   upper test: H0 "mu >= +margin" against H1 "mu < +margin".
    #               Rejecting it shows the effect is below +margin.
    #
    # Equivalence is established when BOTH are rejected.
    #
    # The upper test's statistic is ``(mean - margin) / se``, and its
    # p-value is the LOWER tail ``P(T <= t)``.  Getting the sign wrong
    # here inverts the whole test: a mean well BELOW the margin would
    # produce a LARGE p-value and be reported as non-equivalent, which is
    # the exact opposite of the truth.  The paired test against the stock
    # baseline is the case that exposed it - the mean difference is
    # +0.12 AP against a 0.5 AP margin, so the upper test must reject
    # decisively.
    t_lower = (mean - (-margin)) / se
    t_upper = (mean - margin) / se
    p_lower = _t_sf(t_lower, df)     # P(T > t_lower): the lower test
    p_upper = _t_cdf(t_upper, df)    # P(T < t_upper): the upper test

    out.update({
        "mean_difference": mean,
        "sd": sd,
        "se": se,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": max(p_lower, p_upper),
        # A 90 % CI is the CI that corresponds to the two-sided
        # alpha = 0.05 used by the TOST: each one-sided test uses
        # alpha = 0.05, so the joint interval is the 90 % interval.
        "ci_low": mean - _t_ppf(0.95, df) * se,
        "ci_high": mean + _t_ppf(0.95, df) * se,
    })
    out["equivalent"] = bool(p_lower < 0.05 and p_upper < 0.05)
    if out["equivalent"]:
        out["verdict"] = "EQUIVALENT"
        out["note"] = (f"equivalence DEMONSTRATED at +/-{margin * 100:.2f} AP: "
                       f"the whole 90 % CI lies inside the margin")
    elif p_lower < 0.05 or p_upper < 0.05:
        # One of the two one-sided tests rejected: the effect is
        # DEMONSTRABLY on one side of the margin.  This is a real
        # difference, and the direction says which side.
        #
        # ``p_lower`` rejects "mu <= -margin", so a small p_lower means
        # the effect is demonstrably ABOVE the lower margin (i.e. the
        # difference is real and positive).  ``p_upper`` rejects
        # "mu >= +margin", so a small p_upper means the effect is
        # demonstrably BELOW the upper margin.
        #
        # Only ONE of the two can reject when the effect is inside the
        # margin on one side, so the direction is whichever one rejected.
        #
        # BUT "one side rejected" does NOT mean the effect is OUTSIDE the
        # margin.  The one-sided test rejects the null "mu <= -margin",
        # and rejecting it only says the effect is *greater than* the
        # lower margin - which is a statement about the lower edge, not
        # about the size of the difference.  A mean of +0.37 AP against a
        # +/-0.50 AP margin is INSIDE the margin, and its 90 % CI
        # [-0.05, +0.80] extends beyond it; that is an underpowered test,
        # not a demonstrated difference.
        #
        # The distinction matters because the two readings support
        # different claims.  "Demonstrably outside the margin" is a real
        # finding and a different model.  "One side rejected" means the
        # sample cannot rule out the margin's size, and the honest
        # statement is that the equivalence is NOT demonstrated.
        #
        # So the direction of the rejected test picks the SIDE the effect
        # is on, and the CI decides whether the effect is actually
        # outside the margin.
        ci_low, ci_high = out["ci_low"], out["ci_high"]
        above = ci_low > margin       # the whole CI is above +margin
        below = ci_high < -margin      # the whole CI is below -margin
        if above or below:
            side = "ABOVE" if above else "BELOW"
            out["verdict"] = "DIFFERS"
            out["note"] = (f"the effect is DEMONSTRABLY {side} the margin: "
                           f"{mean * 100:+.2f} AP against a "
                           f"+/-{margin * 100:.2f} AP margin, with the whole "
                           f"90 % CI [{ci_low * 100:+.2f}, "
                           f"{ci_high * 100:+.2f}] on that side. The models "
                           f"are NOT equivalent - the difference is real and "
                           f"larger than the margin")
        else:
            # One side rejected, but the CI still reaches across the
            # margin, so the effect is NOT demonstrably outside it.
            direction = "positive" if p_lower < 0.05 else "negative"
            out["verdict"] = "UNRESOLVED"
            out["note"] = (f"equivalence NOT demonstrated at "
                           f"+/-{margin * 100:.2f} AP: the 90 % CI "
                           f"[{ci_low * 100:+.2f}, {ci_high * 100:+.2f}] "
                           f"extends beyond the margin, and only the "
                           f"{direction} one-sided test rejected. The effect "
                           f"({mean * 100:+.2f} AP) is NOT demonstrably "
                           f"outside the margin - this does NOT show the "
                           f"models differ, it shows the sample size cannot "
                           f"rule out a difference of that size")
    else:
        out["verdict"] = "UNRESOLVED"
        out["note"] = (f"equivalence NOT demonstrated at +/-{margin * 100:.2f} AP: "
                       f"the CI extends beyond the margin. This does NOT show "
                       f"the models differ - it shows the sample size cannot "
                       f"rule out a difference of that size")
    return out


# ------------------------------------------------------------------ #
# The t distribution, without SciPy
# ------------------------------------------------------------------ #
def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction for the incomplete beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 3.0e-16:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """The regularised incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                + a * math.log(x) + b * math.log(1.0 - x))
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + b * math.log(1.0 - x) + a * math.log(x)
    ) * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    """P(T <= t) for a Student-t with ``df`` degrees of freedom."""
    x = df / (df + t * t)
    ib = _betai(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t > 0 else 0.5 * ib


def _t_sf(t: float, df: float) -> float:
    """P(T > t) for a Student-t with ``df`` degrees of freedom."""
    return 1.0 - _t_cdf(t, df)


def _t_ppf(p: float, df: float) -> float:
    """The quantile function of the Student-t distribution.

    A bisection on the CDF, which is slower than Newton's method but
    cannot fail to converge and is exact enough for a five-seed study.
    """
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ------------------------------------------------------------------ #
def run(records: list[dict], pairs, margin: float) -> list[dict]:
    """Run the TOST for each requested comparison."""
    out = []
    for label, cand_v, base_v, dataset in pairs:
        cand = seeds_for(records, cand_v, dataset)
        base = seeds_for(records, base_v, dataset)
        pairs_found = paired_differences(cand, base)
        diffs = [d for _s, d in pairs_found]
        res = tost(diffs, margin)
        res.update({
            "label": label,
            "candidate": cand_v,
            "baseline": base_v,
            "dataset": dataset,
            "candidate_seeds": sorted(cand),
            "baseline_seeds": sorted(base),
            "paired_seeds": [s for s, _d in pairs_found],
            "per_seed_difference": {str(s): d for s, d in pairs_found},
            "candidate_mean": float(np.mean(list(cand.values()))) if cand else None,
            "baseline_mean": float(np.mean(list(base.values()))) if base else None,
        })
        out.append(res)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=PROTOCOL_MIN_GAIN,
                    help="equivalence margin in mAP50-95 units "
                         f"(default {PROTOCOL_MIN_GAIN}, the protocol's 0.5 AP)")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="comparisons as <candidate>:<baseline>[:dataset]; "
                         "the dataset defaults to visdrone")
    ap.add_argument("--out", default=str(ROOT / "results" / "TOST.md"))
    ap.add_argument("--json-out", default=str(ROOT / "results" / "tost.json"))
    args = ap.parse_args()

    records = load_records()
    print(f"[tost] {len(records)} measured run(s)")

    pairs = DEFAULT_PAIRS
    if args.pairs:
        pairs = []
        for spec in args.pairs:
            parts = spec.split(":")
            cand, base = parts[0], parts[1]
            dataset = parts[2] if len(parts) > 2 else "visdrone"
            pairs.append((f"{cand} vs {base}, {dataset}", cand, base, dataset))

    results = run(records, pairs, args.margin)

    lines = [
        "# Paired TOST equivalence tests",
        "",
        "Generated by `ofsw/tost.py`. Every number is read from the measured",
        "artifacts in `results/eval/`; none is typed by hand.",
        "",
        f"**Equivalence margin: +/-{args.margin * 100:.2f} mAP50-95 points.**",
        "",
        "The margin is the protocol's own MIN_GAIN rule (PROTOCOL.md section 5):",
        "a difference smaller than 0.5 AP is not a contribution. So the question",
        "\"are these two models equivalent?\" is asked at exactly the margin that",
        "decides whether a difference would have mattered.",
        "",
        "The test is **paired** on the seed: seed *i* of the candidate and seed",
        "*i* of the baseline share the initialisation, the data order and the",
        "augmentation stream, so the between-seed variance cancels. That is what",
        "makes the test sensitive enough to demonstrate equivalence at five seeds",
        "at all.",
        "",
        "A TOST that FAILS to reject is **not** evidence that the models differ.",
        "It is evidence that the sample size cannot rule out a difference of the",
        "margin's size. The table says which of the two happened.",
        "",
        "## Results",
        "",
        "| comparison | dataset | n pairs | mean diff (AP) | se (AP) | 90 % CI (AP) | p lower | p upper | TOST p | equivalent? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r["mean_difference"] is None:
            lines.append(f"| {r['label']} | {r['dataset']} | {r['n']} | - | - | - | - | - | - | **not testable** |")
            continue
        if r["equivalent"]:
            eq = "**YES**"
        elif r["p_lower"] < 0.05 or r["p_upper"] < 0.05:
            # One side rejected.  Whether that is a DEMONSTRATED difference
            # or an underpowered test is decided by whether the whole 90 %
            # CI sits outside the margin - not by the one-sided p-values.
            ci_outside = (r["ci_low"] > r["margin"]) or (r["ci_high"] < -r["margin"])
            eq = "**NO - differs**" if ci_outside else "no (underpowered)"
        else:
            eq = "no (underpowered)"
        lines.append(
            f"| {r['label']} | {r['dataset']} | {r['n']} | "
            f"{r['mean_difference'] * 100:+.2f} | {r['se'] * 100:.2f} | "
            f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}] | "
            f"{r['p_lower']:.4f} | {r['p_upper']:.4f} | {r['p_tost']:.4f} | {eq} |"
        )

    lines += ["", "## Notes", ""]
    for r in results:
        lines.append(f"- **{r['label']}** ({r['dataset']}): {r['note']}.")
        if r["paired_seeds"]:
            per = ", ".join(f"seed {s}: {d * 100:+.2f} AP"
                            for s, d in sorted(r["per_seed_difference"].items(),
                                               key=lambda kv: int(kv[0])))
            lines.append(f"  Per-seed paired differences - {per}.")
        if r["candidate_seeds"] and r["baseline_seeds"]:
            lines.append(f"  Seeds: candidate {r['candidate_seeds']}, "
                         f"baseline {r['baseline_seeds']}.")
        lines.append("")

    lines += [
        "## How to read a failure",
        "",
        "If a row says \"equivalence NOT demonstrated\", the study cannot claim",
        "the two models are equivalent. It may still report parity as a null",
        "result, but it must say so in those words, and the claim carries the",
        "sample size with it. The difference between the two is not cosmetic:",
        "\"no difference detected\" and \"demonstrably equivalent\" are different",
        "claims, and only the second one survives review.",
        "",
        "## The three verdicts, and what each one licenses",
        "",
        "| verdict | what it means | what it licenses |",
        "|---|---|---|",
        "| **YES** | both one-sided tests rejected; the whole 90 % CI is inside the margin | \"the two models are **equivalent** at this margin\" - the strongest statement available |",
        "| **NO - differs** | the whole 90 % CI lies outside the margin on one side | \"the two models **demonstrably differ** by more than the margin\" |",
        "| **no (underpowered)** | the CI still reaches across the margin | \"a difference of the margin's size **cannot be ruled out**\" - and **nothing** about the models differing |",
        "",
        "The third verdict is the one that is easy to get wrong. A single",
        "one-sided test rejecting does **not** mean the effect is outside the",
        "margin: rejecting the lower test says the effect is greater than",
        "-margin, which is a statement about the lower edge and says nothing",
        "about the size of the difference. A mean of +0.37 AP against a",
        "+/-0.50 AP margin is **inside** the margin, and reporting it as a",
        "demonstrated difference would overclaim.",
        "",
        "The verdict is therefore decided by the **CI against the margin**, not",
        "by the one-sided p-values: the CI is what says whether the effect is",
        "demonstrably outside the margin or merely unresolved.",
        "",
    ]

    out_md = Path(args.out)
    out_md.write_text("\n".join(lines))
    print(f"[tost] wrote {out_md}")

    out_json = Path(args.json_out)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[tost] wrote {out_json}")

    for r in results:
        if r["mean_difference"] is None:
            print(f"  {r['label']:<38} {r['note']}")
            continue
        # The verdict must be the ONE the analysis computed, not a
        # collapse of the two non-equivalent verdicts into a single
        # phrase.  "not demonstrated" is the verdict for an
        # UNRESOLVED comparison, and it is a different finding from
        # "DIFFERS" - the first says the sample cannot resolve the
        # comparison, the second says the models demonstrably differ by
        # more than the margin.  Printing "not demonstrated" for both
        # made a demonstrated difference (the AI-TOD 800-px arm, whose
        # whole 90 % CI is above the margin) read as an unresolved
        # one.
        verdict = r.get("verdict") or (
            "EQUIVALENT" if r["equivalent"] else "UNRESOLVED")
        print(f"  {r['label']:<38} diff {r['mean_difference'] * 100:+.2f} AP "
              f"(se {r['se'] * 100:.2f}), 90% CI "
              f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}], "
              f"TOST p={r['p_tost']:.4f} -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
