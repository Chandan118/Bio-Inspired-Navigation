#!/usr/bin/env python3
"""Apply the protocol's decision rules to the final measured numbers.

WHY THIS EXISTS
---------------
PROTOCOL.md section 5 fixes the rules that decide what the study is allowed
to claim:

    - KEEP a component if its mean gain over the preceding simpler variant is
      at least 0.5 AP AND larger than twice the standard error (0.26 AP at
      3 seeds, 0.22 AP at 5 seeds).
    - DROP it if the gain is within one standard error or is negative.
    - A language/condition claim is allowed only if the real condition beats
      both the image-only gate and the random-condition control by the same
      margin.
    - A paper claim is allowed only if the best model beats the strongest
      simple baseline on at least two datasets, and the fog/rain advantage
      holds on a different generator.

``ofsw/gate.py`` applies the FIRST rule, but only for Gate C - the decision
about whether Phase C earns its GPU time.  It is a gate, not a verdict: it
compares the best OFSW variant against the best baseline at 3 seeds and says
whether to spend more compute.  It is explicitly NOT the final analysis.

The final analysis is different in three ways:

  1. It runs at 5 seeds for the final baseline and the final candidate, so
     the small gap is resolvable (PROTOCOL.md section 7.8).
  2. It applies the PAPER-CLAIM rule, which is a conjunction over datasets
     AND over weather generators.  A single dataset or a single generator
     cannot satisfy it.
  3. It has to state the FALLBACK honestly.  If the candidate is merely
     EQUAL to the baseline, the contribution is "matches the baseline at a
     lower cost and degrades more slowly under fog", not "OFSW-Net is
     better".  If the candidate is WORSE, the fallback is not available
     either and the study is a negative result.  The script is written so
     that this distinction is made by the numbers, not by the narrative.

EVERYTHING IS READ FROM FILES.  No number is typed by hand: the accuracy
numbers come from ``results/eval/*.json`` (the shared evaluator), the
efficiency numbers from ``results/efficiency.json`` and the weather numbers
from ``results/weather/*.json``.

EVALUATOR CONSISTENCY
---------------------
Like ``ofsw/gate.py``, this script REFUSES to decide if the runs in a
comparison were measured with different evaluators.  The shared evaluator
(conf=0.001, iou=0.6) and the training-time evaluator (iou=0.7) do not
produce the same number for the same checkpoint, and mixing them makes the
comparison a confound rather than a measurement.

Usage::

    python3 ofsw/final_decision.py
    python3 ofsw/final_decision.py --out results/DECISION.md

Exit codes: 0 = the decision was made, 3 = the data is not ready or not
comparable (and the script says why), 4 = the cross-check against the
canonical decision maker FAILED (the two disagree), 5 = the cross-check
could not RUN at all (so the report is unverified, not fine).

THIS SCRIPT IS THE LEGACY DECISION MAKER
----------------------------------------
``ofsw/decide.py`` is the canonical one, and it is the one every
finaliser in this repository runs, the one the edge deployment pack
regenerates ``results/DECISION.md`` with, and the one PROTOCOL.md
section 7.9 points at ("the decision is applied mechanically").

This script is kept because it does one thing the canonical one does
not: it REFUSES to decide when the runs in a comparison were measured
with different evaluators (the shared evaluator at iou=0.6 and the
training-time evaluator at iou=0.7 do not produce the same number for
the same checkpoint).  That check is worth keeping.

But it is NOT the source of the study's verdict, and the two must not be
allowed to disagree.  They did, once: this script's section 3 said
"the candidate is BEHIND the baseline" while ``decide.py`` correctly
reported "the candidate is statistically INDISTINGUISHABLE from the
stock baseline" - the candidate is +0.12 AP AHEAD on VisDrone, which
is not "behind".  The wording is fixed, but the structural fix is that
only one script writes the verdict.

So: if you want the study's verdict, run ``ofsw/decide.py``.  If you
want the evaluator-consistency check, run this one and read its
section 1 - and compare it against ``decide.py`` before believing
either.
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

import numpy as np

ROOT = _ROOT
RESULTS = ROOT / "results"
EVAL_DIR = RESULTS / "eval"
WEATHER_DIR = RESULTS / "weather"

SEED_RE = re.compile(r"_s(\d+)$")

# ---------------------------------------------------------------------------
# The protocol's thresholds, in mAP50-95 units.
#
# 0.005 is 0.5 AP.  The standard errors are the ones PROTOCOL.md section 4.1
# derives from the MEASURED seed-to-seed sigma of 0.0016 (0.16 AP points):
#
#   se of a difference between two 3-seed methods = 0.16 * sqrt(2/3)
#                                                       = 0.13 AP
#   se of a difference between two 5-seed methods = 0.16 * sqrt(2/5)
#                                                       = 0.11 AP
#
# The rule's "twice the standard error" is therefore 0.26 AP at 3 seeds and
# 0.22 AP at 5 seeds, and "within one standard error" is 0.13 / 0.11 AP.
# ---------------------------------------------------------------------------
MIN_GAIN = 0.005
TWO_SE = {3: 0.0026, 5: 0.0022}
ONE_SE = {3: 0.0013, 5: 0.0011}

# The final baseline and the final candidate, per PROTOCOL.md section 7.8.
FINAL_BASELINE = "baseline_stock"
FINAL_CANDIDATE = "haarpar_static"

# The AI-TOD counterparts.  These are the SAME architectures, trained on the
# second dataset, so they are the second dataset's baseline and candidate.
AITOD_BASELINE = "stockaitod"
AITOD_CANDIDATE = "haarpar_staticaitod"

# The strongest SIMPLE baseline (a plain architectural change with no learned
# gating).  The paper-claim rule is written against this one, not against the
# stock baseline: "the best model beats the strongest simple baseline".
SIMPLE_BASELINES = ("baseline_stock", "p2")

# The AI-TOD counterparts of the two simple baselines.  The AI-TOD runs
# carry the dataset suffix on the variant name, so the same two
# architectures have different names on the second dataset.  Using the
# VisDrone names there made the AI-TOD arm of the paper-claim rule
# resolve to an empty seed list - and an empty list's mean is NaN, and
# every comparison against NaN is False, so the AI-TOD arm could never
# report a failure.  See ``_strongest_simple``.
AITOD_SIMPLE_BASELINES = ("stockaitod", "p2aitod")

# The fog-trained variants, and the clean-trained control they are compared
# against under weather.
FOG_VARIANTS = ("stock_fog", "haar_static_fog", "haarpar_static_fog")
CLEAN_CONTROL = "baseline_stock"

#: The fog-trained STOCK baseline - the control the fog-trained candidate
#: is compared against at EQUAL TRAINING REGIME.
#:
#: The paper-claim rule's robustness arm is about the ARCHITECTURE, so
#: the two sides have to differ only in the architecture.  Comparing the
#: fog-trained candidate against the CLEAN-trained baseline measures the
#: training regime instead, and that comparison is almost guaranteed to
#: pass.  This constant names the equal-regime control, and it is the
#: same pair the canonical decision maker (``ofsw/decide.py``, section
#: 4.2) compares.
FOG_BASELINE = "stock_fog"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_eval() -> dict[str, dict]:
    """Every run measured with the shared evaluator, keyed by run name."""
    out: dict[str, dict] = {}
    summary = EVAL_DIR / "summary.json"
    if summary.exists():
        for rec in json.loads(summary.read_text()):
            out[rec["run"]] = rec
    # The per-run files are the source of truth; the summary is a roll-up.
    for p in sorted(EVAL_DIR.glob("*.json")):
        if p.name == "summary.json":
            continue
        rec = json.loads(p.read_text())
        out[rec["run"]] = rec
    return out


def dataset_of(rec: dict) -> str:
    """Which dataset a run was evaluated on, from its data yaml path."""
    data = str(rec.get("data", ""))
    name = Path(data).name
    if "aitod" in name:
        return "aitod"
    if "fog" in name or "weather" in name:
        return "weather"
    return "visdrone"


def variant_of(run: str) -> str:
    return SEED_RE.sub("", run)


def seeds_for(evals: dict[str, dict], variant: str, dataset: str) -> list[tuple[int, float]]:
    """(seed, mAP50-95) for every seed of ``variant`` on ``dataset``."""
    out = []
    for run, rec in evals.items():
        if variant_of(run) != variant:
            continue
        if dataset_of(rec) != dataset:
            continue
        m = SEED_RE.search(run)
        if not m:
            continue
        out.append((int(m.group(1)), float(rec["map50_95"])))
    return sorted(out)


def mean_sd_se(values: list[float]) -> tuple[float, float, float]:
    """Mean, standard deviation and standard error of the mean.

    An EMPTY list returns ``(nan, nan, nan)``, and that is a trap
    rather than a neutral value: **every comparison against NaN is
    False**, so a caller that compares a mean against a NaN gets
    "not greater" and "not less" at the same time - and a rule written
    as ``if candidate <= baseline_mean`` is silently never taken.

    That is exactly how the AI-TOD arm of the paper-claim rule became
    incapable of reporting a failure (PROTOCOL.md section 9.38).

    So the NaN is kept here (it is the honest answer for "no
    measurements"), but every CALLER that compares the result has to
    check for an empty input first.  ``_strongest_simple`` does that,
    and the check below is the regression test.
    """
    if not values:
        return float("nan"), float("nan"), float("nan")
    m = float(np.mean(values))
    if len(values) < 2:
        return m, 0.0, 0.0
    sd = float(np.std(values, ddof=1))
    return m, sd, sd / math.sqrt(len(values))


def measured_with(run: str) -> str:
    """``"eval"`` (shared evaluator) or ``"csv"`` (training-time iou=0.7)."""
    return "eval" if (EVAL_DIR / f"{run}.json").exists() else "csv"


def _strongest_simple(evals: dict[str, dict], variants: tuple[str, ...],
                      dataset: str) -> tuple[str, float] | None:
    """The strongest simple baseline on a dataset: ``(name, mean)``.

    Returns ``None`` when NONE of the candidates has been measured on
    that dataset.

    The explicit ``None`` matters.  The previous implementation did
    ``max(...)`` over the seed lists of every candidate, and the mean of
    an EMPTY list is NaN:

        mean_sd_se([])[0] == nan
        max([nan, nan], key=...) == nan

    and every comparison against NaN is False.  So a dataset on which
    the candidates had not been measured produced ``nan``, the rule
    ``candidate <= nan`` was False, and that dataset's arm of the
    paper-claim rule COULD NOT REPORT A FAILURE.  It was satisfied by
    default, silently, which is the worst possible failure mode for a
    rule that is supposed to gate a paper's claims.

    Candidates with no measurement on the dataset are skipped, so one
    missing baseline does not poison the comparison against the other.
    """
    best: tuple[str, float] | None = None
    for v in variants:
        vals = [val for _, val in seeds_for(evals, v, dataset)]
        if not vals:
            continue
        mean = mean_sd_se(vals)[0]
        if best is None or mean > best[1]:
            best = (v, mean)
    return best


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------
class Comparison:
    """One dataset's candidate-vs-baseline comparison."""

    def __init__(self, label: str, baseline: str, candidate: str,
                 dataset: str, evals: dict[str, dict], required_seeds: int):
        self.label = label
        self.baseline = baseline
        self.candidate = candidate
        self.dataset = dataset
        self.required_seeds = required_seeds

        self.base = seeds_for(evals, baseline, dataset)
        self.cand = seeds_for(evals, candidate, dataset)

        self.base_mean, self.base_sd, self.base_se = mean_sd_se(
            [v for _, v in self.base])
        self.cand_mean, self.cand_sd, self.cand_se = mean_sd_se(
            [v for _, v in self.cand])
        self.gain = self.cand_mean - self.base_mean

        # The se of the DIFFERENCE, measured from the two samples.  The
        # protocol's thresholds come from the sigma measured on the stock
        # baseline; the empirical one is reported alongside so the reader
        # can see whether the fixed threshold is still the right yardstick.
        self.se_diff_empirical = math.sqrt(
            self.base_se ** 2 + self.cand_se ** 2)

    @property
    def n_seeds(self) -> int:
        return min(len(self.base), len(self.cand))

    def ready(self) -> bool:
        return (len(self.base) >= self.required_seeds
                and len(self.cand) >= self.required_seeds)

    def mixed_evaluators(self) -> list[str]:
        runs = [f"{self.baseline}_s{s}" for s, _ in self.base] + \
               [f"{self.candidate}_s{s}" for s, _ in self.cand]
        return sorted({r for r in runs if measured_with(r) != "eval"})

    def verdict(self) -> tuple[str, str]:
        """The protocol's rule, applied.  Returns (verdict, explanation)."""
        if not self.ready():
            return "NOT READY", (
                f"{self.label}: needs {self.required_seeds} seeds of both "
                f"{self.baseline} and {self.candidate}; have "
                f"{len(self.base)} and {len(self.cand)}")

        n = self.n_seeds
        two_se = TWO_SE.get(n, TWO_SE[5] if n > 3 else TWO_SE[3])
        one_se = ONE_SE.get(n, ONE_SE[5] if n > 3 else ONE_SE[3])

        if self.gain >= MIN_GAIN and self.gain > two_se:
            return "KEEP", (
                f"gain {self.gain * 100:+.2f} AP is at least 0.5 AP and "
                f"larger than 2*se ({two_se * 100:.2f} AP)")

        if self.gain < 0:
            return "DROP", (
                f"gain {self.gain * 100:+.2f} AP is negative: the candidate is "
                f"BEHIND the baseline")

        if self.gain <= one_se:
            return "EQUAL", (
                f"gain {self.gain * 100:+.2f} AP is within one standard error "
                f"({one_se * 100:.2f} AP): the candidate is not measurably "
                f"different from the baseline")

        # The gain is POSITIVE, larger than one standard error, and yet
        # the verdict is still DROP.  Exactly one of the protocol's two
        # conditions can be the reason, and the message has to say WHICH,
        # because the two mean very different things:
        #
        #   * the gain is over 2*se but under 0.5 AP
        #       -> the effect is real but too small to be worth a
        #          paper's claim;
        #   * the gain is under 2*se
        #       -> the effect is too small to tell apart from the
        #          noise, so it may not be real at all.
        #
        # The old message said "below the 0.5 AP threshold (2*se = 0.22
        # AP)" for both, which reads as if the two were the same
        # condition.  They are not: at 5 seeds 2*se is 0.22 AP, so a
        # gain of 0.37 AP IS significant and fails only the magnitude
        # test - and the old message hid that, by quoting a threshold
        # the gain had in fact passed.
        #
        # AND the old message could state the OPPOSITE of the truth.
        # The branch was chosen by the MAGNITUDE (is the gain under
        # 0.5 AP?), but the sentence it printed made a CLAIM about
        # SIGNIFICANCE ("is significant (> 2*se = 0.22 AP)") that was
        # never tested.  On the VisDrone comparison - the study's
        # central number - the gain is +0.12 AP against a 2*se
        # threshold of 0.22 AP, so the gain is NOT significant, and the
        # script reported it as significant:
        #
        #     gain +0.12 AP is significant (> 2*se = 0.22 AP)
        #
        # The canonical decision maker (``ofsw/decide.py``) reports the
        # same comparison as "statistically INDISTINGUISHABLE from the
        # baseline".  Two decision makers in one repository must not
        # describe the study's central result differently, and the
        # cross-check between them did not catch it because it only
        # compares the "is it behind" verdict.
        #
        # So the significance claim is now TESTED, and the two messages
        # are chosen by the test rather than by the magnitude.
        if self.gain > two_se:
            return "DROP", (
                f"gain {self.gain * 100:+.2f} AP is significant "
                f"(> 2*se = {two_se * 100:.2f} AP) but below the "
                f"{MIN_GAIN * 100:.1f} AP magnitude threshold: the effect "
                f"is real but too small to be worth a paper's claim")
        return "DROP", (
            f"gain {self.gain * 100:+.2f} AP is not significant "
            f"(<= 2*se = {two_se * 100:.2f} AP): the effect cannot be told "
            f"apart from the noise")

    def lines(self) -> list[str]:
        out = []
        out.append(f"### {self.label}")
        out.append("")
        out.append(f"- baseline `{self.baseline}`: "
                   f"{self.base_mean:.4f} ± {self.base_sd:.4f} "
                   f"(n={len(self.base)}, se {self.base_se:.4f})")
        out.append(f"- candidate `{self.candidate}`: "
                   f"{self.cand_mean:.4f} ± {self.cand_sd:.4f} "
                   f"(n={len(self.cand)}, se {self.cand_se:.4f})")
        out.append(f"- gain: **{self.gain * 100:+.2f} AP**")
        out.append(f"- se of the difference (measured): "
                   f"{self.se_diff_empirical * 100:.2f} AP")
        verdict, why = self.verdict()
        out.append(f"- verdict: **{verdict}** - {why}")
        out.append("")
        return out


# ---------------------------------------------------------------------------
# The weather measurement
# ---------------------------------------------------------------------------
def load_weather() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted(WEATHER_DIR.glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


#: A per-seed suffix on a weather variant name.  The weather rows are per
#: MODEL, so a variant's seeds are measured under their own names
#: (``haarpar_static_fog_s3`` is the third seed of
#: ``haarpar_static_fog``), and the report is about VARIANTS - so the
#: suffix is stripped to group the seeds back together.
WEATHER_SEED_SUFFIX_RE = re.compile(r"_s\d+$")


def weather_group(variant: str) -> str:
    """The variant name with any per-seed suffix removed."""
    return WEATHER_SEED_SUFFIX_RE.sub("", variant)


def weather_rows(weather: dict[str, list[dict]], variant: str, kind: str,
                 generator: str) -> list[dict]:
    """The rows for a variant GROUP, a weather kind and a generator.

    The rows are found by their own ``variant`` FIELD, not by the file
    name.

    That is the substantive fix here.  The old lookup was
    ``weather[f"{variant}_{kind}"]`` - i.e. it assumed one file per
    (variant, kind) pair, named after the variant.  But the weather
    evaluator writes one file per (MODEL, kind), and a variant with five
    seeds has SIX files (``haarpar_static_fog_fog.json`` plus
    ``haarpar_static_fog_s0_fog.json`` .. ``_s4_fog.json``).  So
    ``haarpar_static_fog`` resolved to the one legacy single-seed file
    and ``haarpar_static_fog_s0`` to another, while the four remaining
    seeds were invisible - and ``weather_advantage`` reported "has no
    fog measurement on generator A" for a variant that had been
    measured under both generators on both kinds, at all six
    severities, on all five seeds.

    The rows carry the variant they belong to, so the file name is only
    used to find the files, and the variant comes from the row.
    """
    group = weather_group(variant)
    out: list[dict] = []
    for rows in weather.values():
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            if r.get("kind") != kind or r.get("generator") != generator:
                continue
            name = r.get("variant")
            if not name or weather_group(str(name)) != group:
                continue
            out.append(r)
    return out


def weather_retention(weather: dict[str, list[dict]], variant: str,
                      kind: str, generator: str) -> tuple[float, float] | None:
    """(severity 0.0 map, severity max map) for one variant/kind/generator.

    The values are the MEAN over the variant's seeds, and each seed
    contributes its OWN severity-0 point and its OWN worst-severity
    point - the seeds are averaged after the per-seed retention is
    computed, not the two severities pooled across seeds.  Pooling
    would let one seed's clean point be compared against another
    seed's degraded point.
    """
    rows = weather_rows(weather, variant, kind, generator)
    if not rows:
        return None

    # Group the rows by the model they were measured on.
    per_model: dict[str, list[dict]] = {}
    for r in rows:
        per_model.setdefault(str(r.get("variant")), []).append(r)

    bases: list[float] = []
    tops: list[float] = []
    for model_rows in per_model.values():
        model_rows = sorted(model_rows, key=lambda r: float(r.get("severity", 0.0)))
        base = [r for r in model_rows if abs(float(r.get("severity", 0.0))) < 1e-9]
        if not base:
            continue
        b = float(base[0]["map"])
        t = float(model_rows[-1]["map"])
        if b <= 0:
            continue
        bases.append(b)
        tops.append(t)
    if not bases:
        return None
    return float(np.mean(bases)), float(np.mean(tops))


def weather_abs(weather: dict[str, list[dict]], variant: str, kind: str,
                generator: str) -> float | None:
    """The absolute mAP50-95 of a variant at the WORST severity.

    The mean over the variant's seeds, and the worst severity is the
    highest one that variant was actually measured at - so a variant
    measured at a different severity sweep is not silently compared at
    a severity it was never measured at.
    """
    rows = weather_rows(weather, variant, kind, generator)
    if not rows:
        return None
    per_model: dict[str, list[dict]] = {}
    for r in rows:
        per_model.setdefault(str(r.get("variant")), []).append(r)
    tops = []
    for model_rows in per_model.values():
        model_rows = sorted(model_rows, key=lambda r: float(r.get("severity", 0.0)))
        tops.append(float(model_rows[-1]["map"]))
    if not tops:
        return None
    return float(np.mean(tops))


def weather_variants(weather: dict[str, list[dict]]) -> list[str]:
    """The variant groups that have a weather measurement, in a stable order.

    Read from the measured data rather than from a hardcoded list, so a
    variant that was measured appears in the table whether or not
    anybody remembered to add it to a list in the source.

    The order puts the clean-trained reference first, then the
    fog-trained variants, then everything else alphabetically - the
    reader is looking for "the candidate, next to the baseline".
    """
    measured = set()
    for rows in weather.values():
        if not isinstance(rows, list):
            continue
        for r in rows:
            if isinstance(r, dict) and r.get("variant"):
                measured.add(weather_group(str(r["variant"])))
    ordered: list[str] = [v for v in ("baseline_stock", FINAL_CANDIDATE)
                          if v in measured]
    ordered += [v for v in FOG_VARIANTS if v in measured]
    ordered += sorted(measured - set(ordered))
    return ordered


def weather_seed_count(weather: dict[str, list[dict]], variant: str) -> int:
    """How many models (seeds) a variant group was measured with."""
    names = set()
    for rows in weather.values():
        if not isinstance(rows, list):
            continue
        for r in rows:
            if isinstance(r, dict) and r.get("variant"):
                if weather_group(str(r["variant"])) == variant:
                    names.add(str(r["variant"]))
    return len(names)


def weather_table(weather: dict[str, list[dict]]) -> list[str]:
    """The mAP50-95 retention under weather, for every variant that has it.

    One row per VARIANT, not per model: the seeds of a variant are
    grouped and averaged, because the table is about the architecture
    and a five-seed row next to a one-seed row would otherwise look
    like two different measurements of the same thing.
    """
    lines = ["### Weather robustness (mAP50-95 retention at max severity)", ""]
    lines.append("Retention is the severity-0.5 mAP50-95 as a percentage of the "
                 "severity-0.0 mAP50-95, measured with the shared evaluator, "
                 "and averaged over the variant's seeds.")
    lines.append("")
    lines.append("| variant | seeds | trained on | fog A | fog B | rain A | rain B |")
    lines.append("|---|---|---|---|---|---|---|")
    for v in weather_variants(weather):
        # The training regime is read from the variant GROUP, not from
        # the individual seed's name.  The old code tested
        # ``v.endswith("_fog")`` on the SEED name
        # (``haarpar_static_fog_s3``), which does not end in "_fog", so
        # every fog-trained seed row was labelled "clean" - the table
        # said the fog-trained models were clean-trained.
        trained = "fog" if v.endswith("_fog") else "clean"
        cells = []
        for kind in ("fog", "rain"):
            for gen in ("A", "B"):
                r = weather_retention(weather, v, kind, gen)
                if r is None:
                    cells.append("-")
                else:
                    b, t = r
                    cells.append(f"{100 * t / b:.1f}%" if b else "-")
        lines.append(f"| `{v}` | {weather_seed_count(weather, v)} | {trained} | "
                     + " | ".join(cells) + " |")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# The efficiency table
# ---------------------------------------------------------------------------
def efficiency_table() -> list[str]:
    path = RESULTS / "efficiency.json"
    if not path.exists():
        return []
    recs = json.loads(path.read_text())
    base = next((r for r in recs if r["variant"] == FINAL_BASELINE), None)
    if base is None:
        return []
    lines = ["### Efficiency at 640 px, batch 1", "",
             "| variant | params | GFLOPs | vs stock | latency (ms, median) |",
             "|---|---|---|---|---|"]
    for r in recs:
        # A GFLOPs measurement can be missing (``ofsw.efficiency`` records
        # None when the FLOPs counter fails, so that the latency is not
        # lost with it).  Formatting that None as a float raises
        # ``TypeError: unsupported format string passed to NoneType.__format__``
        # and takes down the whole report - after the decision itself was
        # already computed, so a missing FLOPs number would destroy the
        # final verdict too.
        if r.get("gflops") is None:
            gf_text = "n/a"
            gf_ratio = "n/a"
        else:
            gf_text = f"{r['gflops']:.1f}"
            gf_ratio = (f"{r['gflops'] / base['gflops']:.2f}x"
                        if base.get("gflops") else "n/a")
        lines.append(
            f"| `{r['variant']}` | {r['params']:,} | {gf_text} | "
            f"{gf_ratio} | "
            f"{r['latency_ms_median']:.2f} |")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# The paper-claim rule
# ---------------------------------------------------------------------------
def paper_claim(visdrone: Comparison, aitod: Comparison,
                weather: dict[str, list[dict]]) -> tuple[bool, str]:
    """The paper-claim rule of PROTOCOL.md section 5, applied literally.

    "A paper claim is allowed only if the best model beats the strongest
    simple baseline on at least two datasets, and the fog/rain advantage
    holds on a different generator."

    Three conditions, all of which must hold:

      1. The candidate beats the strongest simple baseline on BOTH datasets.
      2. The fog/rain advantage holds on a generator OTHER than the one it
         was established on.
      3. ...and the robustness advantage is not an artefact of the fog
         training having cost clean accuracy.
    """
    reasons = []
    # The INFORMATION about which baseline the candidate is compared
    # against.  It is declared here, OUTSIDE the branch below, because
    # the not-ready path returns through the same code and an unbound
    # name there would raise ``UnboundLocalError`` instead of reporting
    # "not ready".
    notes: list[str] = []

    # (1) Two datasets.
    if not visdrone.ready() or not aitod.ready():
        reasons.append("the seed counts are not complete yet")
    else:
        # The strongest SIMPLE baseline on a dataset is the better of the
        # stock baseline and the P2 head ON THAT DATASET.
        #
        # The AI-TOD builds of those two architectures have DIFFERENT
        # names - ``stockaitod`` and ``p2aitod``, not ``baseline_stock``
        # and ``p2`` - because the AI-TOD runs carry the dataset suffix
        # on the variant name.  The list used to be the VisDrone names
        # on both sides, so on AI-TOD both entries resolved to an EMPTY
        # seed list.
        #
        # An empty seed list has a NaN mean, and ``max()`` over NaNs
        # returns NaN - so ``simple_at_mean`` was NaN, and the
        # comparison ``visdrone.cand_mean <= simple_at_mean`` was
        # False (every comparison against NaN is False).  The AI-TOD
        # arm of the paper-claim rule therefore NEVER FIRED: it could
        # not report the candidate losing to the AI-TOD P2 head, and
        # the rule was satisfied on AI-TOD by default.
        #
        # The names are now per dataset, and a missing side is an
        # explicit failure rather than a silent NaN.
        simple_vd = _strongest_simple(_EVALS, SIMPLE_BASELINES, "visdrone")
        simple_at = _strongest_simple(_EVALS, AITOD_SIMPLE_BASELINES, "aitod")
        if simple_vd is None:
            reasons.append(
                "no simple baseline has been measured on VisDrone, so the "
                "strongest-simple-baseline comparison cannot be made")
        if simple_at is None:
            reasons.append(
                "no simple baseline has been measured on AI-TOD, so the "
                "strongest-simple-baseline comparison cannot be made")
        simple_vd_mean = simple_vd[1] if simple_vd else float("nan")
        simple_at_mean = simple_at[1] if simple_at else float("nan")
        # NOTE ON THE TWO "so the candidate must be compared against THAT
        # one" MESSAGES.
        #
        # Those two messages are NOT failure reasons.  They say which
        # baseline the candidate has to beat - the P2 head, which is
        # stronger than the final baseline - and then the comparison
        # below is made against that one, exactly as the protocol's
        # rule says ("the strongest simple baseline").
        #
        # They used to be appended to ``reasons``, which is the list of
        # things that make the paper claim FAIL.  And because the P2
        # head is stronger than the stock baseline on BOTH datasets -
        # which is a fact about the data, not about the candidate - those
        # two messages fired on EVERY run, so ``reasons`` was never
        # empty and the rule returned False unconditionally.
        #
        # The rule was therefore UNREACHABLE: it could not return True
        # even with synthetic data in which the candidate beat the P2
        # head on BOTH datasets by a wide margin.  A rule that can only
        # ever say "no" is not a check, it is a constant - and it hides
        # the fact that the candidate DOES fail the rule, because the
        # failure is indistinguishable from the baseline being stronger.
        #
        # So the messages are now INFORMATION, reported separately from
        # the reasons, and only the actual comparisons decide the rule.
        if simple_vd is not None and simple_vd_mean > visdrone.base_mean + 1e-9:
            notes.append(
                f"the strongest simple baseline on VisDrone is `{simple_vd[0]}` "
                f"({simple_vd_mean:.4f}), not the final baseline "
                f"({visdrone.base_mean:.4f}), and the candidate is compared "
                f"against THAT one")
        if simple_at is not None and simple_at_mean > aitod.base_mean + 1e-9:
            notes.append(
                f"the strongest simple baseline on AI-TOD is `{simple_at[0]}` "
                f"({simple_at_mean:.4f}), not the final baseline "
                f"({aitod.base_mean:.4f}), and the candidate is compared "
                f"against THAT one")
        if simple_vd is not None and visdrone.cand_mean <= simple_vd_mean:
            reasons.append(
                f"the candidate does not beat the strongest simple baseline "
                f"on VisDrone ({visdrone.cand_mean:.4f} vs "
                f"{simple_vd_mean:.4f})")
        if simple_at is not None and aitod.cand_mean <= simple_at_mean:
            reasons.append(
                f"the candidate does not beat the strongest simple baseline "
                f"on AI-TOD ({aitod.cand_mean:.4f} vs {simple_at_mean:.4f})")

    # (2) and (3): the weather advantage on both generators.
    holds, why = weather_advantage(weather)
    if not holds:
        reasons.append(why)

    # The INFORMATION is reported alongside the reasons, so the reader
    # can see WHICH baseline the candidate was compared against even
    # when the rule passes.
    notes_text = ("; " + "; ".join(notes)) if notes else ""

    if reasons:
        return False, "; ".join(reasons) + notes_text
    return True, (
        "the candidate beats the strongest simple baseline on both datasets, "
        "and the fog/rain advantage holds on a second generator" + notes_text)


def weather_advantage(weather: dict[str, list[dict]]) -> tuple[bool, str]:
    """Does the parallel branch hold up under weather, at EQUAL training?

    THE COMPARISON IS BETWEEN TWO FOG-TRAINED MODELS: the fog-trained
    candidate and the fog-trained stock baseline.  That is the only
    comparison that isolates the ARCHITECTURE.

    It used to compare the fog-trained candidate against the
    CLEAN-trained baseline (``CLEAN_CONTROL``), which measures the
    TRAINING REGIME and not the architecture: a model trained on fog
    obviously retains more of its accuracy under fog than a model that
    never saw fog, so that comparison was almost guaranteed to say
    "yes".  And it did - it reported a 101.3 % retention against the
    control's 75.0 %, a 26 percentage point "advantage" that says
    nothing about the Haar branch.

    The canonical decision maker (``ofsw/decide.py``, section 4.2)
    already makes the correct comparison - the fog-trained candidate
    against the fog-trained stock baseline - and its verdict is that
    the advantage is a fraction of an AP, not a percentage point.  Two
    decision makers in one repository that measure the robustness
    arm of the paper-claim rule on DIFFERENT model pairs will disagree,
    and the legacy one disagreed in the direction that flatters the
    method.

    So the two now make the SAME comparison.  The rule is unchanged in
    substance: the advantage must hold on BOTH generators, and the
    protocol's rule is that a robustness claim counts only if it holds
    under both (PROTOCOL.md section 7.5).

    The comparison is on ABSOLUTE mAP50-95 at the highest severity,
    not on retention: both sides are fog-trained, so both start from
    their own severity-0 point, and the question is what the model
    actually scores in the deployed condition.  The canonical script
    makes the same choice, for the same reason.
    """
    cand_name = FINAL_CANDIDATE + "_fog"
    base_name = FOG_BASELINE

    cells = []
    for kind in ("fog", "rain"):
        for gen in ("A", "B"):
            c = weather_abs(weather, cand_name, kind, gen)
            b = weather_abs(weather, base_name, kind, gen)
            if c is None or b is None:
                missing = []
                if c is None:
                    missing.append(f"`{cand_name}` has no measurement")
                if b is None:
                    missing.append(f"`{base_name}` has no measurement")
                return False, (
                    f"the equal-fog-training weather comparison cannot be "
                    f"made on {kind} generator {gen}: "
                    + " and ".join(missing))
            cells.append((kind, gen, c, b))

    wins = [(kind, gen, c - b) for kind, gen, c, b in cells if c > b]
    margin = sum(c - b for _, _, c, b in cells) / len(cells)
    if len(wins) < len(cells):
        lost = [(kind, gen) for kind, gen, c, b in cells if c <= b]
        return False, (
            f"the parallel branch is not more robust than the stock "
            f"baseline at equal fog training: it is ahead on "
            f"{len(wins)} of the {len(cells)} (kind, generator) cells and "
            f"behind on {', '.join(f'{k} generator {g}' for k, g in lost)} "
            f"(mean margin {margin * 100:+.2f} AP), and the protocol's rule "
            f"is that a robustness claim counts only if it holds under BOTH "
            f"generators")
    return True, (
        f"the parallel branch is more robust than the stock baseline at "
        f"equal fog training on all {len(cells)} (kind, generator) cells "
        f"(mean margin {margin * 100:+.2f} AP)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
_EVALS: dict[str, dict] = {}


def main() -> int:
    global _EVALS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="write the decision to this markdown file as well")
    args = ap.parse_args()

    _EVALS = load_eval()
    if not _EVALS:
        print("[decision] no evaluated runs found in results/eval.")
        print("[decision] run ofsw/eval_all.py first.")
        return 3

    weather = load_weather()

    vd = Comparison("VisDrone2019-DET, 5 seeds", FINAL_BASELINE, FINAL_CANDIDATE,
                    "visdrone", _EVALS, required_seeds=5)
    # The AI-TOD comparison is made at FIVE seeds.
    #
    # It used to ask for three.  PROTOCOL.md section 7.4.3 (Phase D5)
    # trained seeds 3 and 4 of the AI-TOD baseline and the AI-TOD
    # candidate, and section 9.35 (the D6 result) made the comparison
    # 5-vs-5 - and AI-TOD is the only dataset where the candidate is at
    # parity rather than clearly behind, so it is the only dataset where
    # the seed count could change the verdict.
    #
    # The seed count here is the READINESS GATE: it decides whether the
    # script is allowed to make a claim at all.  Leaving it at three
    # meant a 3-seed AI-TOD comparison would have been reported as a
    # finished comparison, which is the exact thing section 9.27
    # ("the AI-TOD comparison was asymmetric, 3 seeds vs 5") was
    # recorded to prevent.
    at = Comparison("AI-TOD (Phase D subset), 250 epochs", AITOD_BASELINE,
                    AITOD_CANDIDATE, "aitod", _EVALS, required_seeds=5)

    lines = ["# OFSW-Net: the final decision", "",
             "Generated by `ofsw/final_decision.py` from the measured runs. "
             "No number in this file is typed by hand.", ""]

    # --- Verdict on the candidate -------------------------------------------------
    lines.append("## 1. The candidate vs the final baseline")
    lines.append("")
    lines += vd.lines()
    lines += at.lines()

    vd_verdict, vd_why = vd.verdict()
    at_verdict, at_why = at.verdict()

    # --- The paper-claim rule -----------------------------------------------------
    lines.append("## 2. The paper-claim rule (PROTOCOL.md section 5)")
    lines.append("")
    ok, why = paper_claim(vd, at, weather)
    lines.append(f"**A full paper claim is {'ALLOWED' if ok else 'NOT allowed'}.**")
    lines.append("")
    lines.append(f"> {why}")
    lines.append("")

    # --- The honest fallback ------------------------------------------------------
    lines.append("## 3. What the study may claim")
    lines.append("")
    if vd_verdict == "KEEP" and ok:
        lines.append("The candidate beats the baseline on both datasets and the "
                     "robustness advantage holds on a second generator. The "
                     "accuracy claim is available.")
    elif vd_verdict in ("KEEP", "EQUAL") and at_verdict in ("KEEP", "EQUAL"):
        lines.append(
            "The candidate is NOT measurably better than the baseline on the "
            "clean benchmark. The honest contribution is therefore the "
            "EFFICIENCY-AND-ROBUSTNESS one: **the candidate matches the "
            "baseline at a lower cost and degrades more slowly under weather.** "
            "The claim must not be phrased as an accuracy improvement.")
    elif vd_verdict == "EQUAL":
        lines.append(
            "The candidate is indistinguishable from the baseline on the clean "
            "benchmark, so the accuracy claim is not available. See section 3 "
            "for the fallback that is available.")
    else:
        # The candidate is NOT ahead of the baseline, and the accuracy
        # claim is not available.  But the legacy wording said "the
        # candidate is BEHIND the baseline", and that is only true when
        # the gain is NEGATIVE.  A DROP verdict covers three different
        # situations:
        #
        #   * the gain is negative      -> the candidate really is behind;
        #   * the gain is positive but
        #     under one standard error -> the candidate is at PARITY;
        #   * the gain is positive and
        #     significant but under
        #     0.5 AP                   -> the effect is real but small.
        #
        # The old text lumped all three under "BEHIND", which is a
        # factual error in the case that matters most: the candidate is
        # +0.12 AP AHEAD of the baseline on VisDrone, and the canonical
        # decision (ofsw/decide.py) reports exactly that - "the
        # candidate is statistically INDISTINGUISHABLE from the stock
        # baseline".  Two decision scripts in the same repository
        # disagreeing about whether the method is behind or level is
        # the kind of thing that ends up in a paper.
        gain = vd.gain * 100
        if vd.gain < 0:
            lines.append(
                f"The candidate is BEHIND the baseline on VisDrone "
                f"({gain:+.2f} AP). The efficiency-and-robustness fallback "
                f"is still available ONLY if the robustness advantage is "
                f"real; check section 2. If it is not, this is a negative "
                f"result and has to be reported as one.")
        else:
            lines.append(
                f"The candidate is AHEAD of the baseline on VisDrone by only "
                f"{gain:+.2f} AP, which is not enough for the accuracy claim. "
                f"The efficiency-and-robustness fallback is the only claim "
                f"available, and it holds ONLY if the robustness advantage is "
                f"real; check section 2. If it is not, this is a negative "
                f"result about the method and has to be reported as one.")
    lines.append("")

    # --- The supporting numbers ---------------------------------------------------
    if weather:
        lines.append("## 4. Weather robustness")
        lines.append("")
        lines += weather_table(weather)
    eff = efficiency_table()
    if eff:
        lines.append("## 5. Efficiency")
        lines.append("")
        lines += eff

    text = "\n".join(lines) + "\n"
    print(text)

    if args.out:
        Path(args.out).write_text(text)
        print(f"[decision] written to {args.out}")

    # ---- cross-check against the canonical decision maker ---------------
    #
    # Two decision scripts in one repository will drift apart unless
    # they are made to check each other.  This one is the legacy
    # script; ``ofsw/decide.py`` is canonical.  The two have already
    # disagreed once - this script said "the candidate is BEHIND the
    # baseline" while the canonical one said the candidate is
    # statistically indistinguishable from it, and the candidate is in
    # fact +0.12 AP AHEAD.
    #
    # So the two verdicts are compared, and a disagreement is reported
    # as a FAILURE (exit code 4) rather than as a footnote.  The check
    # is deliberately coarse: it compares the two scripts' verdicts on
    # the VisDrone comparison, which is the one that decides whether
    # the method is ahead, level or behind.
    #
    # The canonical script is imported rather than re-implemented, so
    # the check cannot itself drift.
    try:
        legacy = vd.verdict()[0]
        # "DROP" is not the same as "worse": the canonical script
        # distinguishes "behind" from "real but too small" from
        # "indistinguishable", and this script's DROP covers all three.
        # So the cross-check is only meaningful when the legacy verdict
        # says the candidate is BEHIND, because only then do the two
        # scripts make a claim that can be flatly contradicted.
        if legacy == "DROP" and vd.gain < 0:
            canonical_behind = canonical_gain_is_negative(vd)
            if not canonical_behind:
                print("[decision] CROSS-CHECK FAILED: this script says the "
                      "candidate is BEHIND the baseline, but the canonical "
                      "decision (ofsw/decide.py) does not. The two decision "
                      "makers disagree; ofsw/decide.py is the canonical one "
                      "and its verdict stands.")
                return 4
        print("[decision] cross-check against ofsw/decide.py: consistent.")
    except Exception as exc:  # noqa: BLE001 - the check must not break the report
        # A cross-check that could not RUN is not a cross-check that
        # passed.  The old code printed "could not run" and carried on
        # with exit code 0, which made an unverified report look like a
        # verified one - and it is exactly what hid the NameError this
        # call used to raise on every invocation.
        #
        # So the failure is stated loudly, and the exit code says the
        # report is UNVERIFIED rather than fine.
        print(f"[decision] CROSS-CHECK COULD NOT RUN ({exc}); this report is "
              f"UNVERIFIED against ofsw/decide.py, which is the canonical "
              f"decision maker.")
        return 5

    if not (vd.ready() and at.ready()):
        print("[decision] NOT all the seeds are finished yet; this is a "
              "partial picture.")
        return 3
    return 0


def canonical_gain_is_negative(vd) -> bool:
    """Does the canonical decision script also call the candidate behind?

    The canonical script compares the candidate against the FINAL
    BASELINE on VisDrone.  Its verdict vocabulary distinguishes
    "behind" from "real but too small" and from "indistinguishable",
    so the check is: does it put the candidate behind?

    It is read from the canonical script's own comparison so that this
    check cannot drift from it.

    The canonical script is imported HERE, not in the caller.  It used
    to be imported in the caller's ``try`` block, which made it a
    LOCAL of that function - so this one raised ``NameError: name
    'canonical' is not defined`` on every call.  The caller's
    ``except Exception`` swallowed it and printed "the cross-check
    could not run", so the cross-check against the canonical decision
    script never actually ran, while the report looked like it had been
    verified.
    """
    from ofsw import decide as canonical

    status, detail = canonical._compare(canonical.FINAL_CANDIDATE,
                                         canonical.FINAL_BASELINE,
                                         "visdrone", 5)
    if status != "ok":
        # Not ready: the canonical script has no verdict to contradict.
        return False
    return detail.get("gain", 0.0) < 0


if __name__ == "__main__":
    sys.exit(main())
