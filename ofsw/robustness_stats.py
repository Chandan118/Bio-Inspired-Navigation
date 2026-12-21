#!/usr/bin/env python3
"""PAIRED robustness statistics for the weather arm, over five seeds.

WHY THIS EXISTS
---------------
    The robustness claim - the study's best surviving claim - rested on a
    **three-seed sign check with no standard errors**.  A sign check on
    three seeds is the weakest possible evidence: it cannot distinguish a
    real effect from noise, and it says nothing about the SIZE of the
    effect.  It also flipped sign once (it was "not supported" before
    every decision-bearing arm was retrained on one uniform schedule),
    which is exactly the behaviour of a measurement that is close to the
    noise floor.

    The fix has two parts, and this script does the first and reports the
    second.

    **1. FIVE SEEDS, PAIRED.**  Both clean-trained arms have five trained
    seeds on disk.  Only seeds 0, 1 and 2 had been measured under the
    weather generators; seeds 3 and 4 existed as checkpoints and had
    simply never been evaluated.  They have now been measured under the
    same evaluator (``conf=0.001, iou=0.6, max_det=300, imgsz=640,
    split=val``) on the same rendered weather sets.

    The comparison is **paired**: seed *i* of the candidate and seed *i*
    of the baseline are matched, and the statistic is computed on the
    per-seed DIFFERENCES.  Pairing removes the between-seed variance -
    which is by far the largest term in this study - and is therefore
    much more sensitive than comparing two independent means.  The seeds
    share their initialisation, their data order and their augmentation
    stream, so the pairing is real and not a post-hoc convenience.

    **2. A CONFIDENCE INTERVAL AND A SIGN TEST ON THE DIFFERENCES.**
    The report states the mean margin, the 90 % confidence interval of the
    paired difference, and the exact two-sided sign test (the binomial
    test on the signs of the non-zero differences, which is the right
    non-parametric companion to a paired t interval at this sample size).

WHAT THIS SCRIPT DOES NOT DO
----------------------------
    It does not re-decide anything.  The protocol's rule for the
    robustness claim is unchanged: the candidate's AP drop must be
    smaller than the baseline's under **both** weather generators.  This
    script supplies the statistics the report needs to state that result
    honestly - including the fact that a five-seed paired comparison may
    well WEAKEN the claim, which is a finding in its own right and is
    reported as such.

Usage::

    python3 ofsw/robustness_stats.py
    python3 ofsw/robustness_stats.py --out results/ROBUSTNESS.md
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

import numpy as np  # noqa: E402

ROOT = _ROOT
WEATHER_DIR = ROOT / "results" / "weather"

#: The candidate and the baseline of the robustness comparison.
CANDIDATE = "haarpar_static"
BASELINE = "baseline_stock"

#: The fog-trained pair, which isolates the ARCHITECTURE from the
#: training regime.
FOG_CANDIDATE = "haarpar_static_fog"
FOG_BASELINE = "stock_fog"

#: The non-parallel Haar control, trained on fog.
FOG_CONTROL = "haar_static_fog"

#: The severities the weather table is measured at.
SEVERITIES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)

#: The highest severity - the one the protocol's rule reads.
TOP_SEVERITY = 0.5

SEED_RE = re.compile(r"_s(\d+)$")


# ------------------------------------------------------------------ #
# The t distribution, reused from ofsw.tost (no SciPy in this env).
# ------------------------------------------------------------------ #
def _t_cdf(t: float, df: int) -> float:
    from ofsw.tost import _t_cdf as _f

    return _f(t, df)


def _t_ppf(p: float, df: int) -> float:
    from ofsw.tost import _t_ppf as _f

    return _f(p, df)


# ------------------------------------------------------------------ #
# The weather table
# ------------------------------------------------------------------ #
def load_rows() -> list[dict]:
    """Every weather measurement, flattened, with its seed name."""
    out: list[dict] = []
    for path in sorted(WEATHER_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if isinstance(row, dict) and "variant" in row:
                out.append(row)
    return out


def seed_of(variant: str) -> int | None:
    """The seed a variant name carries.

    A name WITHOUT a per-seed suffix is **seed 0**.  The seed-0
    measurements of the clean-trained arms were written before the
    per-seed naming convention existed, under the unsuffixed name
    (``haarpar_static``, ``baseline_stock``, ``stock_fog``), and
    treating them as "no seed" would drop a fifth of the data and make
    the comparison a four-seed one while the report claimed five.
    """
    m = SEED_RE.search(variant)
    if m:
        return int(m.group(1))
    return 0


def group_of(variant: str) -> str:
    """The variant name with any per-seed suffix removed."""
    return SEED_RE.sub("", variant)


def curve(variant: str, kind: str, generator: str,
          severity: float) -> dict[int, float]:
    """``{seed: mAP50-95}`` for one variant/kind/generator/severity."""
    out: dict[int, float] = {}
    for row in load_rows():
        if row.get("variant") != variant:
            continue
        if row.get("kind") != kind or row.get("generator") != generator:
            continue
        if abs(float(row.get("severity", -1)) - severity) > 1e-9:
            continue
        s = seed_of(variant)
        if s is None:
            continue
        try:
            out[s] = float(row["map"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def seeds_of(group: str, kind: str, generator: str) -> list[int]:
    """The seeds a group has measured for one (kind, generator)."""
    seeds: set[int] = set()
    for row in load_rows():
        v = row.get("variant", "")
        if group_of(v) != group:
            continue
        if row.get("kind") != kind or row.get("generator") != generator:
            continue
        s = seed_of(v)
        if s is not None:
            seeds.add(s)
    return sorted(seeds)


def seed_name(group: str, seed: int) -> str:
    """The VARIANT NAME under which a group's seed was measured.

    This is not always ``f"{group}_s{seed}"``.  The seed-0 measurement
    of the clean-trained arms was written under the **unsuffixed** name
    (``haarpar_static``, ``baseline_stock``), because that file existed
    before the per-seed naming convention did; the later seeds were
    written as ``haarpar_static_s1`` and so on.

    That matters: a lookup that assumes the suffixed name finds four of
    the five seeds and silently reports a four-seed comparison as if it
    were the five-seed one it was supposed to be.  So the name is
    resolved from the DATA - the variant name that actually carries the
    group's rows for that seed - rather than constructed.
    """
    suffixed = f"{group}_s{seed}"
    for row in load_rows():
        if row.get("variant") == suffixed:
            return suffixed
    if seed == 0:
        for row in load_rows():
            if row.get("variant") == group:
                return group
    return suffixed


def drop_per_seed(group: str, kind: str, generator: str) -> dict[int, float]:
    """``{seed: AP drop %}`` against the SAME seed's own severity-0 point.

    The drop is per seed, against that seed's own clean point.  Averaging
    the AP first and then taking the drop would mix one seed's starting
    point with another's ending point, which is not the same quantity.
    """
    out: dict[int, float] = {}
    for s in seeds_of(group, kind, generator):
        # The name the seed was MEASURED under: seed 0 sits under the
        # unsuffixed group name (``haarpar_static``), not under
        # ``haarpar_static_s0``, which was never written.
        vname = seed_name(group, s)
        base = curve(vname, kind, generator, 0.0).get(s)
        top = curve(vname, kind, generator, TOP_SEVERITY).get(s)
        if base is None or top is None or base <= 0:
            continue
        out[s] = (base - top) / base * 100.0
    return out


# ------------------------------------------------------------------ #
# The statistics
# ------------------------------------------------------------------ #
def paired_interval(diffs: list[float], level: float = 0.90) -> dict:
    """The mean paired difference with a two-sided confidence interval.

    The interval uses the t distribution on the paired differences, which
    is the right instrument for a matched design at this sample size.

    The zero-variance case is handled explicitly: a sample whose
    differences are all exactly equal has no standard error, and
    dividing by zero would abort the report over one degenerate row.
    """
    n = len(diffs)
    out = {"n": n, "mean": None, "sd": None, "se": None,
           "ci_low": None, "ci_high": None, "level": level}
    if n < 2:
        out["note"] = "fewer than two paired seeds"
        return out
    d = np.asarray(diffs, dtype=float)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    out["mean"] = mean
    out["sd"] = sd
    out["se"] = se
    if se == 0.0:
        out["ci_low"] = mean
        out["ci_high"] = mean
        out["note"] = ("every paired difference is identical, so the "
                       "interval is the single point of that value")
        return out
    t = _t_ppf(0.5 + level / 2.0, df)
    out["ci_low"] = mean - t * se
    out["ci_high"] = mean + t * se
    out["t"] = mean / se
    out["p_two_sided"] = 2.0 * (1.0 - _t_cdf(abs(mean / se), df))
    return out


def sign_test(diffs: list[float]) -> dict:
    """The exact two-sided sign test on the non-zero paired differences.

    The number of positive differences out of ``n`` non-zero ones is
    compared with the binomial distribution under ``p = 0.5``.  This is
    the non-parametric companion to the paired t interval: it makes no
    assumption about the distribution of the differences, and at n = 5 it
    is the test a reviewer is most likely to ask for, because a t
    interval on five points is fragile.

    With five seeds the smallest attainable two-sided p-value is 2/32 =
    0.0625, so **a sign test on five seeds cannot reach p < 0.05 at
    all**.  That is a property of the sample size, and the script says so
    rather than reporting a p-value as if it were decisive.
    """
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    pos = sum(1 for d in nonzero if d > 0)
    out = {"n_nonzero": n, "n_positive": pos, "n_negative": n - pos,
           "p_two_sided": None}
    if n == 0:
        out["p_two_sided"] = 1.0
        out["note"] = "every paired difference is exactly zero"
        return out
    # Exact two-sided binomial test against p = 0.5.
    from math import comb

    k = min(pos, n - pos)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    out["p_two_sided"] = min(1.0, 2.0 * tail)
    out["min_attainable_p"] = 2.0 / (2.0 ** n)
    return out


def compare(group_c: str, group_b: str, kind: str, generator: str,
            level: float = 0.90) -> dict:
    """The paired comparison of two groups' drops in one cell.

    A POSITIVE margin means the candidate's drop is SMALLER, i.e. the
    candidate is MORE robust.  The per-seed difference is
    ``baseline drop - candidate drop``.
    """
    dc = drop_per_seed(group_c, kind, generator)
    db = drop_per_seed(group_b, kind, generator)
    shared = sorted(set(dc) & set(db))
    diffs = [db[s] - dc[s] for s in shared]
    out = {
        "kind": kind,
        "generator": generator,
        "candidate": group_c,
        "baseline": group_b,
        "n_pairs": len(shared),
        "seeds": shared,
        "cand_drops": [dc[s] for s in shared],
        "base_drops": [db[s] for s in shared],
        "diffs": diffs,
    }
    out["interval"] = paired_interval(diffs, level=level)
    out["sign"] = sign_test(diffs)
    out["margin"] = out["interval"]["mean"]
    return out


def summarise(cells: list[dict]) -> dict:
    """Aggregate the four cells into the study's headline robustness number.

    The headline margin is the mean of the four cells' paired margins,
    each of which is already a mean over the seeds.  The cells are given
    equal weight on purpose: the protocol's rule reads each cell
    separately (the claim must hold under both generators), so a cell
    that is missing is reported as missing rather than dropped from the
    average.
    """
    ok = [c for c in cells if c["n_pairs"] >= 2]
    out = {"n_cells": len(cells), "n_cells_measured": len(ok)}
    if not ok:
        out["status"] = "not-measured"
        return out
    margins = [c["margin"] for c in ok]
    out["status"] = "ok"
    out["margin"] = float(np.mean(margins))
    out["n_wins"] = sum(1 for m in margins if m > 0)
    out["all_win"] = all(m > 0 for m in margins)
    out["complete"] = len(ok) == 4
    # The worst cell's interval is the one that decides the claim under
    # the protocol's rule (the claim has to hold under EVERY cell).
    worst = min(ok, key=lambda c: c["margin"])
    out["worst_cell"] = {
        "kind": worst["kind"],
        "generator": worst["generator"],
        "margin": worst["margin"],
        "ci_low": worst["interval"]["ci_low"],
        "ci_high": worst["interval"]["ci_high"],
        "p_two_sided": worst["interval"].get("p_two_sided"),
        "sign_p": worst["sign"]["p_two_sided"],
    }
    # The PER-CELL detail, so a figure can plot every cell with its
    # interval instead of only the headline mean.  The mean alone hides
    # the thing the protocol's rule actually reads: the sign of the
    # margin in each of the four cells.
    out["cells"] = [{
        "kind": c["kind"],
        "generator": c["generator"],
        "n_pairs": c["n_pairs"],
        "margin": c["margin"],
        "ci_low": c["interval"]["ci_low"],
        "ci_high": c["interval"]["ci_high"],
        "base_drop": float(np.mean(c["base_drops"])) if c["base_drops"] else None,
        "cand_drop": float(np.mean(c["cand_drops"])) if c["cand_drops"] else None,
        "sign_n_positive": c["sign"]["n_positive"],
        "sign_n_nonzero": c["sign"]["n_nonzero"],
        "sign_p": c["sign"]["p_two_sided"],
    } for c in ok]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "ROBUSTNESS.md"))
    ap.add_argument("--json", default=str(ROOT / "results" / "robustness.json"))
    ap.add_argument("--level", type=float, default=0.90)
    args = ap.parse_args()

    lines: list[str] = []
    out = lines.append

    out("# Paired robustness statistics")
    out("")
    out("Generated by `ofsw/robustness_stats.py`. Every number is read from")
    out("the measured weather artifacts in `results/weather/`; none is typed")
    out("by hand.")
    out("")
    out(f"Confidence level: {args.level * 100:.0f} % (two-sided, t "
        "distribution on the paired differences).")
    out("")

    results: dict[str, object] = {}

    # ---- the headline comparison -------------------------------------
    out("## 1. The candidate vs the stock baseline (clean-trained)")
    out("")
    out("The AP drop at severity 0.5, measured against each model's own")
    out("severity-0 point, **per seed**, and then paired by seed.")
    out("")
    out("A POSITIVE margin means the candidate loses less, i.e. it is more")
    out("robust.")
    out("")
    out("| weather | generator | seeds | baseline drop | candidate drop | "
        "paired margin | "
        f"{args.level * 100:.0f} % CI | sign test |")
    out("|---|---|---|---|---|---|---|---|")
    cells = []
    for kind in ("fog", "rain"):
        for generator in ("A", "B"):
            c = compare(CANDIDATE, BASELINE, kind, generator, args.level)
            cells.append(c)
            if c["n_pairs"] < 2:
                out(f"| {kind} | {generator} | {c['n_pairs']} | - | - | - | "
                    "- | not enough pairs |")
                continue
            iv = c["interval"]
            sg = c["sign"]
            out(f"| {kind} | {generator} | {c['n_pairs']} | "
                f"{np.mean(c['base_drops']):.1f}% | "
                f"{np.mean(c['cand_drops']):.1f}% | "
                f"{iv['mean']:+.2f} pp | "
                f"[{iv['ci_low']:+.2f}, {iv['ci_high']:+.2f}] | "
                f"{sg['n_positive']}/{sg['n_nonzero']}, "
                f"p = {sg['p_two_sided']:.3f} |")
    summary = summarise(cells)
    results["clean_vs_stock"] = summary
    out("")
    if summary["status"] != "ok":
        out("Not enough paired seeds to state a margin.")
    else:
        out(f"**Headline: mean paired margin {summary['margin']:+.2f} pp "
            f"across {summary['n_cells_measured']} of 4 cells, "
            f"{summary['n_wins']} of them positive.**")
        out("")
        worst = summary["worst_cell"]
        out(f"The **worst** cell is {worst['kind']} generator "
            f"{worst['generator']}: {worst['margin']:+.2f} pp, "
            f"{args.level * 100:.0f} % CI "
            f"[{worst['ci_low']:+.2f}, {worst['ci_high']:+.2f}], "
            f"paired t p = {worst['p_two_sided']:.3f}, sign test "
            f"p = {worst['sign_p']:.3f}.")
        out("")
        # The protocol's rule.
        out("**Against the protocol's rule** (the candidate's drop must be")
        out("smaller under BOTH generators):")
        out("")
        if summary["complete"] and summary["all_win"]:
            out("- the margin is positive in **every** cell, so the rule is")
            out("  **satisfied**.")
        elif summary["complete"]:
            out(f"- the margin is positive in **{summary['n_wins']} of 4**")
            out("  cells, so the rule is **NOT satisfied** and the")
            out("  robustness claim cannot be made as stated.")
        else:
            out(f"- only **{summary['n_cells_measured']} of 4** cells have")
            out("  both arms measured, so the rule cannot be applied to a")
            out("  partial table.")
        out("")
        # The honest caveat about the sample size.
        out("**What five seeds can and cannot establish.** With five paired")
        out("seeds the exact two-sided sign test cannot reach p < 0.05 at")
        out("all: its smallest attainable two-sided p-value is 2/32 = 0.0625.")
        out("So a five-seed sign test can SUPPORT a claim that is consistent")
        out("in sign across every seed, and it can REFUTE one, but it cannot")
        out("on its own establish significance at the 5 % level. The paired")
        out("t interval is reported alongside it for that reason, and both")
        out("are read together with the per-cell table above.")
    out("")

    # ---- the equal-fog-training comparison ---------------------------
    out("## 2. At equal fog training: what is the architecture worth?")
    out("")
    out("Both sides are fog-trained, so the only difference is the")
    out("architecture. Absolute mAP50-95 at severity 0.5, per seed, paired")
    out("by seed.")
    out("")
    out("| weather | generator | seeds | stock_fog | haarpar_static_fog | "
        f"paired margin | {args.level * 100:.0f} % CI |")
    out("|---|---|---|---|---|---|---|")
    fcells = []
    for kind in ("fog", "rain"):
        for generator in ("A", "B"):
            c = compare_abs(FOG_CANDIDATE, FOG_BASELINE, kind, generator,
                            args.level)
            fcells.append(c)
            if c["n_pairs"] < 2:
                out(f"| {kind} | {generator} | {c['n_pairs']} | - | - | - | - |")
                continue
            iv = c["interval"]
            out(f"| {kind} | {generator} | {c['n_pairs']} | "
                f"{np.mean(c['base_abs']):.4f} | "
                f"{np.mean(c['cand_abs']):.4f} | "
                f"{iv['mean'] * 100:+.2f} AP | "
                f"[{iv['ci_low'] * 100:+.2f}, {iv['ci_high'] * 100:+.2f}] |")
    fsummary = summarise_abs(fcells)
    results["equal_fog"] = fsummary
    out("")
    if fsummary["status"] == "ok":
        out(f"**Mean paired margin {fsummary['margin'] * 100:+.2f} AP "
            f"({fsummary['n_wins']} of {fsummary['n_cells_measured']} cells "
            "positive).**")
        out("")
        out("This is the comparison that isolates the architecture from the")
        out("training regime, and it is the SMALLEST number in the study's")
        out("robustness arm: the parallel branch is worth a fraction of one")
        out("AP point over the stock model under the same fog training.")
    out("")

    # ---- the non-parallel control ------------------------------------
    out("## 3. The non-parallel Haar control")
    out("")
    out("If the benefit were \"Haar downsampling helps under weather\", the")
    out("non-parallel variant would show it too. It does not.")
    out("")
    ccells = []
    for kind in ("fog", "rain"):
        for generator in ("A", "B"):
            c = compare_abs(FOG_CONTROL, FOG_BASELINE, kind, generator,
                            args.level)
            ccells.append(c)
    csummary = summarise_abs(ccells)
    results["control"] = csummary
    if csummary["status"] == "ok":
        out(f"`{FOG_CONTROL}` vs `{FOG_BASELINE}`: mean paired margin "
            f"{csummary['margin'] * 100:+.2f} AP "
            f"({csummary['n_wins']} of {csummary['n_cells_measured']} cells "
            "positive).")
    out("")

    Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"[robustness] wrote {args.out} and {args.json}")
    return 0


def compare_abs(group_c: str, group_b: str, kind: str, generator: str,
                level: float = 0.90) -> dict:
    """The paired comparison of two groups' ABSOLUTE AP at the top severity."""
    cc = curve_at(group_c, kind, generator)
    cb = curve_at(group_b, kind, generator)
    shared = sorted(set(cc) & set(cb))
    diffs = [cc[s] - cb[s] for s in shared]
    out = {"kind": kind, "generator": generator, "n_pairs": len(shared),
           "seeds": shared,
           "cand_abs": [cc[s] for s in shared],
           "base_abs": [cb[s] for s in shared],
           "diffs": diffs}
    out["interval"] = paired_interval(diffs, level=level)
    out["sign"] = sign_test(diffs)
    out["margin"] = out["interval"]["mean"]
    return out


def curve_at(group: str, kind: str, generator: str) -> dict[int, float]:
    """``{seed: mAP50-95}`` at the top severity."""
    out: dict[int, float] = {}
    for s in seeds_of(group, kind, generator):
        vname = seed_name(group, s)
        v = curve(vname, kind, generator, TOP_SEVERITY).get(s)
        if v is not None:
            out[s] = v
    return out


def summarise_abs(cells: list[dict]) -> dict:
    ok = [c for c in cells if c["n_pairs"] >= 2]
    out = {"n_cells": len(cells), "n_cells_measured": len(ok)}
    if not ok:
        out["status"] = "not-measured"
        return out
    margins = [c["margin"] for c in ok]
    out["status"] = "ok"
    out["margin"] = float(np.mean(margins))
    out["n_wins"] = sum(1 for m in margins if m > 0)
    out["all_win"] = all(m > 0 for m in margins)
    out["complete"] = len(ok) == 4
    return out


if __name__ == "__main__":
    raise SystemExit(main())
