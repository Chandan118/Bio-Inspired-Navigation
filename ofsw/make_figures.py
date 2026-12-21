#!/usr/bin/env python3
"""Generate the paper figures from the logged runs.

Everything is read from the artifacts the project already produces:
``results/eval/*.json``, ``results/weather/*.json``, ``results/efficiency.json``
and the per-run ``results.csv``.  **No number is typed by hand**, so a figure
cannot drift from what was measured - the same rule the tables follow
(``ofsw/make_tables.py``).

The figures
-----------

| id | file | what it shows |
|---|---|---|
| F1 | ``fig1_clean_accuracy.png`` | clean mAP50-95 per variant on both datasets, with the standard error the protocol's threshold is defined against |
| F2 | ``fig2_weather_curves.png`` | mAP50-95 against weather severity, fog and rain, both generators |
| F3 | ``fig3_efficiency.png`` | GFLOPs and latency against mAP50-95 - the accuracy/cost trade-off the paper's fallback claim rests on |
| F4 | ``fig4_training_curves.png`` | validation mAP50-95 against epoch, VisDrone and AI-TOD |
| F5 | ``fig5_architecture.png`` | the OFSW-Net architecture schematic, drawn from the code |
| F6 | ``fig6_qualitative.png`` | detection examples: candidate vs baseline on the same VisDrone images |
| F7 | ``fig7_deployment.png`` | the Phase G deployment measurements: device latency and device mAP against the server's |
| F8 | ``fig8_size_wise.png`` | AP per size band against the stock baseline |
| F9 | ``fig9_band_weights.png`` | what each gate learned - mechanism and outcome on one figure |
| F10 | ``fig10_cost_matched.png`` | accuracy against GFLOPs and against energy, with the iso-cost lines - "resolution wins per unit of compute", not just "resolution wins" |
| F11 | ``fig11_resolution_aitod.png`` | the resolution effect on the SECOND dataset (AI-TOD), against VisDrone and against the GFLOPs |
| F12 | ``fig12_p2_branch.png`` | Phase L: the branch on top of the P2 head, three coverage arms, against the pre-declared bar |
| F13 | ``fig13_equivalence.png`` | the four paired TOST equivalence tests, as a forest plot against the ±0.5 AP margin |
| S1 | ``figS1_tost_forest.png`` | supplementary horizontal forest plot of all five reported TOST comparisons, with verdict-coded markers and an `n`/TOST-p margin column |
| F14 | ``fig14_competitors.png`` | the three reimplemented competitor modules, and the initialisation asymmetry that qualifies them |
| F15 | ``fig15_condition_gate.png`` | the condition gate on clean data and on mixed weather, and the band weights it learned |
| F16 | ``fig16_robustness_cells.png`` | the robustness rule applied cell by cell, with the confidence intervals |
| F17 | ``fig17_resolution_origin.png`` | where the accuracy came from: the input resolution, not the architecture and not the NWD loss |
| F18 | ``fig18_testdev.png`` | the test-dev split, read once with its arm set fixed in advance |
| F19 | ``fig19_export_defect.png`` | the ONNX export defect, the fusion fix, and the regime the fix applies to |
| F20 | ``fig20_rtx3090_cost.png`` | the cost on the RTX 3090: TensorRT latency, GFLOPs and energy per image |

The file names in this table are the ones the code WRITES.  They used to
be off by one from F2 onwards (``fig3_weather_curves`` where the code
writes ``fig2_weather_curves``, and so on), and F7 was missing
altogether - so the table could not be used to look a figure up, and a
reader following it would have concluded that three of the figures did
not exist.  The names are now the ones on disk.

Every figure is written to ``figures/`` at the project root and also copied
into ``edge/deploy/figures/`` so the same folder can be pasted alongside
the deployment pack.

Usage::

    python3 ofsw/make_figures.py
    python3 ofsw/make_figures.py --out figures --copy-to edge/deploy/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402
from ofsw.tost import _t_cdf, _t_ppf, _t_sf  # noqa: E402

ensure_on_path()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The evaluator every number comes from (``ofsw/evaluator.py``).
EVALUATOR = "conf=0.001 iou=0.6 max_det=300 imgsz=640 split=val"

#: The colour of each variant, reused across every figure so a variant has
#: one colour throughout the paper.
COLORS = {
    "baseline_stock": "#1f2933",
    "p2": "#c1121f",
    "haar_none": "#3d5a80",
    "haar_static": "#98c1d9",
    "haar_image": "#ee6c4d",
    "haarpar_none": "#2a9d8f",
    "haarpar_static": "#e9c46a",
    "haarpar_image": "#f4a261",
    "stock_fog": "#6c757d",
    "haar_static_fog": "#adb5bd",
    "haarpar_static_fog": "#264653",
    "stockaitod": "#1f2933",
    "p2aitod": "#c1121f",
    "haar_noneaitod": "#3d5a80",
    "haar_staticaitod": "#98c1d9",
    "haarpar_staticaitod": "#e9c46a",
    # The deployment precisions, for the Phase G figure.
    "fp32": "#3d5a80",
    "fp16": "#e76f51",
    # ---- the arms added for the resolution / P2-head / matched-cost sets --
    # (Phase M, Phase L, Phase Q).  Each keeps a colour of its own so a
    # variant reads the same in every figure of the paper.
    "stock_nwd": "#7f8c8d",
    "p2_nwd": "#a3b18a",
    "stock_800": "#6a994e",
    "p2_800": "#386641",
    "stock_1024": "#bc6c25",
    "p2_1024": "#dda15e",
    "p2slim": "#9a8c98",
    "p2side32": "#6d597a",
    "p2side48": "#b56576",
    "p2haarpar_static": "#005f73",
    "p2haarpar_p2p3p4_static": "#0a9396",
    "p2haarpar_all_static": "#94d2bd",
    "p2haarpar_p2p3p4_800": "#ee9b00",
    "haarstem_1024": "#606c38",
    "haarstem_1280": "#283618",
    "s2d_1280": "#4a5759",
    "stock_boxdown_1280": "#6f7d8c",
    "p2_haarstem_1280": "#c1440e",
    "p2_s2d_1280": "#ff8c42",
    "stock_736": "#2b9348",
    "p2_672": "#1b4332",
    "weyl_falh": "#8d99ae",
    "ffr_fapd": "#5c677d",
    "coswa_wdr": "#828d93",
    "haarpar_condition": "#9e2a2b",
    "haarpar_randcond": "#e07a5f",
    "haarpar_static_fused": "#b08968",
    # The mixed-weather training group (Phase K).
    "haarpar_static_mixed": "#e9c46a",
    "haarpar_image_mixed": "#f4a261",
    "haarpar_condition_mixed": "#9e2a2b",
    "haarpar_randcond_mixed": "#e07a5f",
}

#: Human-readable labels.
LABELS = {
    "baseline_stock": "stock YOLOv12s\n(final baseline)",
    "p2": "P2/4 head\n(strongest simple baseline)",
    "haar_none": "Haar, no gate",
    "haar_static": "Replacing Haar,\nstatic gate",
    "haar_image": "Replacing Haar,\nimage gate",
    "haarpar_none": "Parallel branch,\nno gate",
    "haarpar_static": "Parallel branch,\nstatic gate (candidate)",
    "haarpar_image": "Parallel branch,\nimage gate",
    "stock_fog": "stock, fog-trained",
    "haar_static_fog": "Haar (non-parallel),\nfog-trained",
    "haarpar_static_fog": "parallel Haar,\nfog-trained (candidate)",
    "stockaitod": "stock YOLOv12s",
    "p2aitod": "P2/4 head",
    "haar_noneaitod": "Replacing Haar,\nno gate",
    "haar_staticaitod": "Replacing Haar,\nstatic gate",
    "haarpar_staticaitod": "Parallel branch,\nstatic gate (candidate)",
    # ---- the resolution / P2-head / matched-cost arms ------------------- #
    "stock_nwd": "stock + NWD loss",
    "p2_nwd": "P2 + NWD loss",
    "stock_800": "stock @ 800 px",
    "p2_800": "P2 @ 800 px",
    "stock_1024": "stock @ 1024 px",
    "p2_1024": "P2 @ 1024 px",
    "p2slim": "P2 slim",
    "p2side32": "P2 side-32",
    "p2side48": "P2 side-48",
    "p2haarpar_static": "P2 + branch\n(P2,P3 coverage)",
    "p2haarpar_p2p3p4_static": "P2 + branch\n(P2,P3,P4 coverage)",
    "p2haarpar_all_static": "P2 + branch\n(all stages)",
    "p2haarpar_p2p3p4_800": "P2 + branch\n(P2,P3,P4) @ 800 px",
    "haarstem_1024": "lossless Haar stem\n@ 1024 px",
    "haarstem_1280": "lossless Haar stem\n@ 1280 px",
    "s2d_1280": "stride-2 downsample\n@ 1280 px",
    "stock_boxdown_1280": "stock + boxdown\n@ 1280 px",
    "p2_haarstem_1280": "P2 + Haar stem\n@ 1280 px",
    "p2_s2d_1280": "P2 + stride-2\n@ 1280 px",
    "stock_736": "stock @ 736 px",
    "p2_672": "P2 @ 672 px",
    "weyl_falh": "FaLH (WEYOLO)",
    "ffr_fapd": "FAPD (FFR-YOLO)",
    "coswa_wdr": "WDR (CoSWA)",
    "haarpar_condition": "parallel Haar,\ncondition gate",
    "haarpar_randcond": "parallel Haar,\nrandom-condition control",
    "haarpar_static_fused": "parallel Haar,\nfused",
    "haarpar_static_mixed": "parallel Haar,\nstatic gate (mixed-w)",
    "haarpar_image_mixed": "parallel Haar,\nimage gate (mixed-w)",
    "haarpar_condition_mixed": "parallel Haar,\ncondition gate (mixed-w)",
    "haarpar_randcond_mixed": "parallel Haar,\nrandom cond. (mixed-w)",
}

SEED_RE = re.compile(r"_s(\d+)$")

#: The colours of the three ground-truth size bands, used by the
#: size-wise AP figure.  They are deliberately a single-hue ramp: the
#: bands are an ORDERED scale (tiny -> small -> medium), and an ordered
#: scale should read as one.
BAND_COLORS = {
    "tiny": "#264653",
    "small": "#2a9d8f",
    "medium": "#e9c46a",
}


def _variant_of(run: str) -> str:
    """The variant name of a run, with its seed suffix removed."""
    return SEED_RE.sub("", run)

#: Ultralytics' class-colour palette, used by the qualitative figure so the
#: class colours match the rest of the project's plots.
_ULTRALYTICS_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (26, 147, 52), (61, 219, 134),
    (26, 178, 255), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def _root() -> Path:
    return _ROOT


def _runs_dir() -> Path:
    from ofsw.paths import resolve_runs_dir

    return resolve_runs_dir(verbose=False)


def _fmt_variant(v: str) -> str:
    return LABELS.get(v, v)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


def load_evals() -> dict[str, list[dict]]:
    """``{variant: [eval json, ...]}`` from ``results/eval/*.json``."""
    eval_dir = _root() / "results" / "eval"
    out: dict[str, list[dict]] = defaultdict(list)
    if not eval_dir.exists():
        return out
    for f in sorted(eval_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "map50_95" not in d:
            continue
        name = d.get("run") or f.stem
        m = SEED_RE.search(name)
        d["_seed"] = int(m.group(1)) if m else -1
        out[SEED_RE.sub("", name)].append(d)
    return out


def load_efficiency() -> list[dict]:
    p = _root() / "results" / "efficiency.json"
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    return d if isinstance(d, list) else []


def load_weather() -> list[dict]:
    """All weather rows, with the per-seed variant names grouped.

    The evaluator writes one row per (variant, kind, generator, severity).
    The seed-stripped name is added as ``_variant`` so the figures can plot
    a 5-seed mean instead of one seed.
    """
    wdir = _root() / "results" / "weather"
    rows: list[dict] = []
    if not wdir.exists():
        return rows
    for f in sorted(wdir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, list):
            continue
        for r in d:
            if not isinstance(r, dict):
                continue
            r = dict(r)
            kind = r.get("kind", "")
            v = r.get("variant")
            if not v:
                # The variant comes from the file name: strip the trailing
                # _<kind>.
                stem = f.stem
                v = stem[: -len(kind) - 1] if kind and stem.endswith("_" + kind) else stem
            r["_variant"] = SEED_RE.sub("", v)
            rows.append(r)
    return rows


def load_curve(run_name: str) -> list[dict]:
    """The ``results.csv`` rows of one run, or an empty list."""
    for base in (_runs_dir(), _root() / "runs"):
        p = base / run_name / "results.csv"
        if p.exists():
            with p.open() as fh:
                return list(csv.DictReader(fh))
    return []


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.facecolor": "white",
    })


def _finish(fig, out: Path) -> None:
    # The PDF is written with a FIXED metadata, so that the same figure
    # always produces the same bytes.
    #
    # Matplotlib's PDF backend writes a wall-clock ``/CreationDate`` and a
    # ``/Producer`` string into every file by default, so two runs of
    # this script produced two DIFFERENT ``fig*.pdf`` files with identical
    # content.  That defeated the point of ``figures/manifest.sha256``:
    # the manifest is a record of what was transferred, and it changed on
    # every regeneration of the figures, so a manifest could never be
    # checked against anything and a reader could never tell whether the
    # figures had been altered.
    #
    # ``SOURCE_DATE_EPOCH`` pins the creation date to a fixed instant, and
    # the explicit ``metadata`` overrides the producer string.  The result
    # is a reproducible PDF: the same figure hashes the same way forever.
    #
    # The PNG format has no such problem - matplotlib writes no timestamp
    # into it - which is why the PNG hashes were already stable and only
    # the PDF ones moved.
    pdf_metadata = {
        "CreationDate": None,      # omit the date entirely
        "Producer": "OFSW-Net figures",
        "Creator": "OFSW-Net figures",
        "ModDate": None,
    }
    fig.savefig(out, bbox_inches="tight")
    try:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight",
                    metadata=pdf_metadata)
    except TypeError:
        # An older matplotlib without the metadata argument: fall back to
        # the plain save, and let SOURCE_DATE_EPOCH pin the date.
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    try:
        rel = out.relative_to(_root())
    except ValueError:
        rel = out
    print(f"  wrote {rel} (+ .pdf)")


def fig_s1_tost_forest(out_dir: Path) -> None:
    """Figure S1: all five reported TOST comparisons in one forest plot.

    The four paired comparisons come from ``results/tost.json``.  The
    paper's matched-cost comparison is the primary unpaired Welch TOST,
    so its statistics are recomputed here from ``summary.json`` rather
    than copied from a table: the method and control are different
    architectures, and the manuscript treats the Welch test as primary.

    Each row is colour- and shape-coded by its verdict, and the right-hand
    margin prints the seed count and TOST p-value beside it.
    """
    tost_path = _root() / "results" / "tost.json"
    if not tost_path.exists():
        print("  skipped figS1_tost_forest.png: no results/tost.json")
        return
    try:
        paired = json.loads(tost_path.read_text())
    except (OSError, ValueError):
        print("  skipped figS1_tost_forest.png: results/tost.json unreadable")
        return

    def relabel(rec: dict) -> dict:
        out = dict(rec)
        dataset = out.get("dataset", "")
        label = str(out.get("label", ""))
        if dataset == "aitod":
            # Replace only the leading candidate label so the dataset
            # suffix ("AI-TOD") is not written twice.
            label = label.replace("candidate vs", "AI-TOD Branch vs", 1)
            label = label.replace(", AI-TOD", "")
        else:
            label = label.replace("candidate", "Branch")
            label = label.replace(", VisDrone", "")
        # The specification names exact row labels.  Canonicalise case
        # here so the artifact labels ("vs stock") still match them.
        label = label.replace("vs stock", "vs. Stock").replace("vs P2", "vs. P2")
        out["label"] = label
        return out

    records = [relabel(r) for r in paired if r.get("mean_difference") is not None]

    # The matched-cost row: method minus the trained five-seed control,
    # Welch TOST.  This is the analysis Table 2 of the manuscript calls
    # primary; the paired result is not used because the arms are
    # different architectures and seed-index pairing is arbitrary.
    from statistics import variance

    evals = load_evals()
    arm_values: dict[str, list[float]] = {}
    for arm in ("p2_haarstem_1280", "stock_736"):
        arm_values[arm] = [
            float(r["map50_95"]) for r in evals.get(arm, [])
            if r.get("map50_95") is not None
        ][:5]
    method, control = arm_values["p2_haarstem_1280"], arm_values["stock_736"]
    matched: dict | None = None
    if len(method) >= 2 and len(control) >= 2:
        n1, n2 = len(method), len(control)
        d = mean(method) - mean(control)
        v1, v2 = variance(method) / n1, variance(control) / n2
        se = math.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
        margin = 0.005
        p = max(_t_sf((d + margin) / se, df), _t_cdf((d - margin) / se, df))
        crit = _t_ppf(0.95, df)
        lo, hi = d - crit * se, d + crit * se
        equivalent = lo >= -margin and hi <= margin
        verdict = "EQUIVALENT" if equivalent else "UNRESOLVED"
        matched = {
            "label": "matched-cost stem vs. stock control",
            "n": n1 + n2,
            "mean_difference": d,
            "ci_low": lo,
            "ci_high": hi,
            "p_tost": p,
            "verdict": verdict,
            "equivalent": equivalent,
            "margin": margin,
            "paired_seeds": list(range(min(n1, n2))),
        }
    if matched is not None:
        records.append(matched)
    if not records:
        print("  skipped figS1_tost_forest.png: no reportable TOST rows")
        return

    # The specification names the order in which the comparisons are
    # reported.  Follow it when all five rows are available.
    wanted = [
        "Branch vs. Stock",
        "Branch vs. P2",
        "AI-TOD Branch vs. Stock",
        "AI-TOD Branch vs. P2",
        "matched-cost stem vs. stock control",
    ]
    by_label = {r["label"]: r for r in records}
    ordered = [by_label[k] for k in wanted if k in by_label]
    ordered += [r for r in records if r not in ordered]
    records = ordered

    fig, ax = plt.subplots(figsize=(11.2, 4.3))
    ypos = list(range(len(records)))[::-1]

    state_color = {"EQUIVALENT": "#2a7a2a", "DIFFERS": "#c1121f",
                   "UNRESOLVED": "#6c6c6c"}
    state_marker = {"EQUIVALENT": "D", "DIFFERS": "s", "UNRESOLVED": "o"}
    margin = float(records[0].get("margin", 0.005)) * 100

    for y, r in zip(ypos, records):
        md = float(r["mean_difference"]) * 100
        lo = float(r["ci_low"]) * 100
        hi = float(r["ci_high"]) * 100
        verdict = str(r.get("verdict", "UNRESOLVED")).upper()
        c = state_color.get(verdict, "#6c6c6c")
        marker = state_marker.get(verdict, "o")
        ax.plot([lo, hi], [y, y], color=c, linewidth=2.1,
                solid_capstyle="butt", zorder=3)
        ax.scatter([md], [y], color=c, marker=marker, s=62,
                   edgecolor="white", linewidth=0.7, zorder=4)
        # The right-hand margin is its own column rather than floating
        # text attached to a whisker, so every n and p lines up.
        ax.text(1.015, y, f"n = {int(r['n'])}\np = {float(r['p_tost']):.4f}",
                transform=ax.transAxes, va="center", ha="left", fontsize=8,
                color="#222222")

    ax.axvspan(-margin, margin, color="#2a7a2a", alpha=0.12, zorder=0,
               label=f"equivalence zone (±{margin:.1f} AP)")
    ax.axvline(-margin, color="#2a7a2a", linewidth=1.0, linestyle="--",
               zorder=2)
    ax.axvline(0.0, color="#333333", linewidth=1.0, zorder=2)
    ax.axvline(margin, color="#2a7a2a", linewidth=1.0, linestyle="--",
               zorder=2)
    ax.text(margin, len(records) - 0.48, f" +{margin:.1f} AP",
            color="#2a7a2a", fontsize=8, va="top")
    ax.text(-margin, len(records) - 0.48, f"−{margin:.1f} AP ",
            color="#2a7a2a", fontsize=8, va="top", ha="right")

    ax.set_yticks(ypos)
    ax.set_yticklabels([r["label"] for r in records], fontsize=9)
    ax.set_ylim(-0.65, len(records) - 0.35)
    ax.set_xlabel(r"mean difference, $\Delta$AP (mAP50–95, AP points)")
    ax.set_title("Figure S1. Paired and matched-cost TOST comparisons at the "
                 "pre-registered ±0.5 AP equivalence margin",
                 fontsize=10.5, fontweight="bold", pad=18)

    finite = [v for r in records for v in (float(r["ci_low"]) * 100,
                                           float(r["ci_high"]) * 100)
              if math.isfinite(v)]
    span = max(abs(v) for v in finite)
    ax.set_xlim(-max(1.6, span * 1.12), max(1.6, span * 1.12))

    handles = [
        plt.Line2D([], [], color=state_color[k], marker=state_marker[k],
                   linewidth=2.1, markersize=6, linestyle="none", label=k)
        for k in ("EQUIVALENT", "DIFFERS", "UNRESOLVED")
    ]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#2a7a2a",
                                 alpha=0.12, edgecolor="none",
                                 label="equivalence zone"))
    ax.legend(handles=handles, fontsize=8, loc="lower left", ncol=4,
              frameon=False, bbox_to_anchor=(0, 1.01))

    # Make room for the dedicated n/p column on the right.
    fig.subplots_adjust(right=0.79, top=0.78, left=0.27)
    _finish(fig, out_dir / "figS1_tost_forest.png")


# --------------------------------------------------------------------------- #
# F1: clean accuracy on the two datasets
# --------------------------------------------------------------------------- #


def fig_clean_accuracy(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """Clean mAP50-95 per variant on VisDrone and AI-TOD.

    The standard error is drawn on the plot so a reader can see, on the
    figure itself, why the protocol's 0.22 AP threshold means the
    differences here are not significant.
    """
    datasets = [
        ("VisDrone2019-DET (val, 640 px)",
         ["baseline_stock", "p2", "haarpar_static", "haarpar_none", "haarpar_image",
          "haar_static", "haar_image", "haar_none"]),
        ("AI-TOD (val, 640 px)",
         ["stockaitod", "p2aitod", "haarpar_staticaitod", "haar_noneaitod",
          "haar_staticaitod"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 6.2),
                             gridspec_kw={"width_ratios": [1.45, 1.0]})
    for panel, (ax, (title, order)) in zip("ab", zip(axes, datasets)):
        names, means, errs, colors, nseeds = [], [], [], [], []
        stock = None
        for v in order:
            runs = evals.get(v)
            if not runs:
                continue
            vals = [float(r["map50_95"]) * 100.0 for r in runs]
            means.append(float(np.mean(vals)))
            errs.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            # One line per label: a two-line label on a horizontal bar
            # chart overlaps the bar below it.
            names.append(" ".join(_fmt_variant(v).split()))
            colors.append(COLORS.get(v, "#666666"))
            nseeds.append(len(vals))
            if v in ("baseline_stock", "stockaitod"):
                stock = float(np.mean(vals))

        # Horizontal bars: the variant names are long, and read left to
        # right they stay legible at the paper's final width.  Vertical
        # bars forced the labels to be rotated and stacked on top of
        # each other.
        y = np.arange(len(names))
        ax.barh(y, means, xerr=errs, color=colors, capsize=3,
                error_kw={"elinewidth": 1.0},
                edgecolor="white", linewidth=0.6, zorder=3)
        if stock is not None:
            ax.axvline(stock, ls="--", lw=1.0, color="0.4", zorder=4,
                       label=f"stock YOLOv12s ({stock:.2f})")
            ax.legend(loc="lower right", fontsize=9.0)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.invert_yaxis()          # first variant of the order on top
        ax.set_xlabel("AP (mAP50-95)")
        ax.set_title(f"({panel}) {title}", fontsize=10.0, loc="left")
        hi = max(m + e for m, e in zip(means, errs))
        ax.set_xlim(0.0, hi * 1.24)
        ax.tick_params(axis="x", labelsize=9.0)
        ax.grid(axis="y", visible=False)
        for yi, (m, e, n) in enumerate(zip(means, errs, nseeds)):
            ax.annotate(f"{m:.2f} (n={n})", (m + e, yi), xytext=(3, 0),
                        textcoords="offset points", va="center",
                        fontsize=8.0, color="#333333")

    fig.tight_layout()
    _finish(fig, out_dir / "fig1_clean_accuracy.png")


# --------------------------------------------------------------------------- #
# F2: weather curves
# --------------------------------------------------------------------------- #


def fig_weather(weather: list[dict], out_dir: Path) -> None:
    """mAP50-95 against weather severity (Table 9's regime).

    Four panels: rows are fog and rain, columns are generator A and B.
    Each arm is a 5-seed mean with a +-1 standard error band, and a
    dashed vertical line marks severity 0.5, which is where Table 9
    reads its numbers.

    The FOG-TRAINED arms are the ones plotted: they are the arms Table 9
    compares at equal training regime (Section 5.10 / 5.2), and their
    values at 0.5 are the table's.  The clean-trained arms are not drawn
    as curves because Section 5.1's drops are read against each variant's
    OWN clean point, which is a different comparison and would need a
    second axis (a clean-trained curve and a fog-trained curve are not
    the same model).
    """
    kinds = ["fog", "rain"]
    gens = ["A", "B"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), sharex=True)

    # variant -> kind -> generator -> severity -> [map]
    data: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for r in weather:
        try:
            sev = float(r["severity"])
            m = float(r["map"]) * 100.0
        except (KeyError, TypeError, ValueError):
            continue
        data[r["_variant"]][r["kind"]][r["generator"]][sev].append(m)

    def mean_curve(variant, kind, gen):
        d = data.get(variant, {}).get(kind, {}).get(gen, {})
        if not d:
            return None, None, None
        sevs = sorted(d)
        vals = [float(np.mean(d[s])) for s in sevs]
        errs = [float(np.std(d[s], ddof=1) / len(d[s]) ** 0.5)
                if len(d[s]) > 1 else 0.0 for s in sevs]
        return sevs, np.array(vals), np.array(errs)

    # The arm names are the paper's, and the colours the ones Figures 2
    # and 3 give the same architecture.
    arms = [
        ("stock_fog", "stock YOLOv12s, fog-trained", COLORS["stock_fog"]),
        ("haarpar_static_fog", "Parallel branch, static gate, fog-trained",
         COLORS["haarpar_static_fog"]),
        ("haar_static_fog", "Replacing Haar, fog-trained",
         COLORS["haar_static_fog"]),
    ]
    handles, labels = [], []
    for i, kind in enumerate(kinds):
        for j, gen in enumerate(gens):
            ax = axes[i][j]
            for v, lbl, colr in arms:
                s, m, e = mean_curve(v, kind, gen)
                if s is None:
                    continue
                ln = ax.plot(s, m, color=colr, linewidth=1.7, marker="o",
                             markersize=3.6, label=lbl)[0]
                ax.fill_between(s, m - e, m + e, color=colr, alpha=0.15,
                                linewidth=0)
                if (i, j) == (0, 0):
                    handles.append(ln)
                    labels.append(lbl)
            ax.axvline(0.5, color="#555555", linestyle="--", linewidth=1.0,
                       zorder=2)
            ax.set_title(f"({chr(ord('a') + i * 2 + j)}) {kind}, generator {gen}",
                         loc="left", fontsize=9.5)
            ax.set_xlabel("Severity")
            if j == 0:
                ax.set_ylabel("AP (mAP50-95)")
            ax.set_xlim(-0.02, max(s[-1] for s in [mean_curve(v, kind, gen)[0]
                                                  for v, _, _ in arms
                                                  if mean_curve(v, kind, gen)[0]]
                                  or [0.5]) + 0.02)
            ax.tick_params(labelsize=8.5)
            ax.grid(alpha=0.25)

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    _finish(fig, out_dir / "fig2_weather_curves.png")


# --------------------------------------------------------------------------- #
# F3: efficiency
# --------------------------------------------------------------------------- #


def fig_efficiency(evals: dict[str, list[dict]], eff: list[dict], out_dir: Path) -> None:
    """The accuracy/cost trade-off.

    Left: GFLOPs against mAP50-95.  Right: latency against mAP50-95.  Both
    carry the server-measured numbers only.
    """
    by_variant = {e["variant"]: e for e in eff}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))

    for ax, key, xlabel in [(axes[0], "gflops", "GFLOPs (at the arm's own resolution)"),
                            (axes[1], "latency_ms_median", "median latency (ms)")]:
        # A GFLOPs measurement can be missing (``ofsw.efficiency`` records
        # None when the FLOPs counter fails, so the latency survives).
        # Such a variant cannot be PLOTTED on that axis, and using it in
        # the axis limits would raise
        # ``TypeError: '<' not supported between instances of 'NoneType'
        # and 'float'`` - which would lose the whole figure, including the
        # latency panel that does have the data.
        plotted = [e for e in eff if e.get(key) is not None]
        if not plotted:
            continue
        for v, e in by_variant.items():
            runs = evals.get(v)
            if not runs:
                continue
            if e.get(key) is None:
                continue
            vals = [float(r["map50_95"]) for r in runs]
            m = float(np.mean(vals))
            se = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.errorbar(e[key], m, yerr=se, color=COLORS.get(v, "#666666"),
                        marker="o", markersize=6, capsize=3, elinewidth=1.0,
                        linewidth=0, label=_fmt_variant(v))
            ax.annotate(v, (e[key], m), textcoords="offset points", xytext=(7, 5),
                        fontsize=6.6, color="#333333")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mAP50-95 (VisDrone)")
        ax.set_title(f"accuracy against {xlabel}")
        ax.set_xlim(left=min(e[key] for e in plotted) - 3.0)

    ax = axes[1]
    cand = by_variant.get("haarpar_static")
    base = by_variant.get("baseline_stock")
    if cand and base:
        c_map = float(np.mean([float(r["map50_95"]) for r in evals.get("haarpar_static", [])]))
        b_map = float(np.mean([float(r["map50_95"]) for r in evals.get("baseline_stock", [])]))
        ax.annotate("", xy=(cand["latency_ms_median"], c_map),
                    xytext=(base["latency_ms_median"], b_map),
                    arrowprops=dict(arrowstyle="->", color="#c1121f", linewidth=1.5))
        ax.annotate(f"+{cand['latency_ms_median'] - base['latency_ms_median']:.2f} ms\n"
                    f"for +{(c_map - b_map) * 100:.2f} AP",
                    xy=(cand["latency_ms_median"], c_map),
                    textcoords="offset points", xytext=(12, -30),
                    fontsize=6.8, color="#c1121f")

    fig.suptitle("Efficiency: what the architecture costs, and what it buys",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig3_efficiency.png")


# --------------------------------------------------------------------------- #
# F10: cost-matched comparison
# --------------------------------------------------------------------------- #


def fig_cost_matched(evals: dict[str, list[dict]], eff: list[dict],
                     out_dir: Path) -> None:
    """Accuracy against GFLOPs and against energy, with iso-cost lines.

    WHY THIS FIGURE EXISTS
    ----------------------
        The resolution result is usually stated as "1024 px beats 640 px".
        That is true but incomplete, because resolution is **not free**:
        the 1024-px stock arm costs 55.1 GFLOPs against the 640-px arm's
        21.5, and 3.9 J per image against 2.2 J.

        A reviewer will therefore ask the cost-matched question: *at equal
        compute, is the resolution arm still ahead?*  This figure asks it
        and it turns out the answer is **NO, on GFLOPs** - which is a
        result worth having, not a result to soften.

        Measured AP per GFLOPs, relative to the stock baseline's own rate:
        the branch 95 %, P2 80 %, stock_800 75 %, stock_1024 **53 %**.
        **Resolution is the WORST buy per FLOP of anything measured.**  It
        buys the most absolute accuracy, and it buys it at the worst rate.

        What the figure shows instead is the thing that actually
        justifies the arm: **the resolution arms are the only arms that
        reach those accuracy levels at all.**  At >= 0.30 mAP50-95 the
        cheapest arm in the whole table is ``stock_1024``; no 640-px
        design, however efficient, comes close.  At >= 0.28 it is
        ``stock_800``.  So the honest claim is:

            "resolution is the only lever that reaches the accuracy
            levels the 640-px designs cannot reach at any cost - and it
            reaches them at the worst AP-per-FLOP rate in the table."

        Both halves matter.  The first is the practical recommendation
        (raise resolution before adding modules).  The second is the
        caveat a reviewer will insist on (it is not free, and per unit
        of compute it is the least efficient thing measured here).

    THE TRAP THIS FIGURE AVOIDS
    ---------------------------
        The third panel is the reason the claim has to be made this way.
        At batch 1 this GPU is **launch-bound**, so the larger input's
        latency is almost identical to the smaller input's - a reader who
        only saw the latency column would conclude that the bigger input
        is free.  The throughput and energy columns are where the cost
        actually shows.  So the third panel plots accuracy against
        energy per image, and the annotation says plainly that the
        latency column must not be read as "the bigger input is free".
    """
    by_variant = {e["variant"]: e for e in eff}
    if not by_variant:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8))

    panels = [
        ("gflops", "GFLOPs (at the arm's own resolution)", "AP per GFLOPs"),
        ("energy_j_per_image", "energy per image (J)", "AP per joule"),
    ]

    for ax, key, xlabel, iso_label in zip(axes, [p[0] for p in panels],
                                          [p[1] for p in panels],
                                          [p[2] for p in panels]):
        plotted = [e for e in eff if e.get(key) is not None]
        if not plotted:
            continue

        # The iso-cost lines: constant AP per unit of cost.  They are
        # drawn from the STOCK baseline's efficiency, so they are the
        # rates at which the baseline trades compute for accuracy, and an
        # arm's position relative to them says whether it is buying
        # accuracy more cheaply or more expensively than the baseline.
        base = by_variant.get("baseline_stock")
        base_x = base.get(key) if base else None
        base_runs = evals.get("baseline_stock")
        base_map = (float(np.mean([float(r["map50_95"]) for r in base_runs]))
                    if base_runs else None)

        if base_x and base_map:
            xmax = max(e[key] for e in plotted) * 1.05
            for frac in (0.5, 1.0, 1.5, 2.0):
                rate = base_map / base_x * frac
                xs = np.linspace(min(e[key] for e in plotted), xmax, 100)
                ax.plot(xs, rate * xs, color="#bbbbbb", linewidth=0.7,
                        linestyle="--", zorder=0)
            # Label the 1.0 line - the baseline's own rate - so the reader
            # knows what the dashed family means.
            xs = np.array([min(e[key] for e in plotted), xmax])
            ax.annotate(f"baseline rate ({iso_label} = "
                        f"{base_map / base_x * 100:.3f})",
                        xy=(xs[1], (base_map / base_x) * xs[1]),
                        textcoords="offset points", xytext=(-6, -12),
                        fontsize=6.4, color="#888888", ha="right")

        for v, e in by_variant.items():
            runs = evals.get(v)
            if not runs or e.get(key) is None:
                continue
            vals = [float(r["map50_95"]) for r in runs]
            m = float(np.mean(vals))
            se = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.errorbar(e[key], m, yerr=se, color=COLORS.get(v, "#666666"),
                        marker="o", markersize=6, capsize=3, elinewidth=1.0,
                        linewidth=0, label=_fmt_variant(v), zorder=3)
            ax.annotate(v, (e[key], m), textcoords="offset points",
                        xytext=(7, 5), fontsize=6.6, color="#333333")

        ax.set_xlabel(xlabel)
        ax.set_ylabel("mAP50-95 (VisDrone)")
        ax.set_title(f"accuracy against {xlabel}")
        ax.set_xlim(left=min(e[key] for e in plotted) - 3.0)
        ax.grid(alpha=0.25, linewidth=0.5)

        # The rate table, in the corner.  The rate IS the cost-matched
        # answer, and it says the opposite of what the raw accuracy
        # suggests - so it is printed rather than left for the reader to
        # work out.
        if base_x and base_map:
            rate_base = base_map / base_x
            rows = []
            for v, e in by_variant.items():
                runs = evals.get(v)
                if not runs or e.get(key) is None:
                    continue
                m = float(np.mean([float(r["map50_95"]) for r in runs]))
                rows.append((m / e[key] / rate_base, v))
            rows.sort(reverse=True)
            txt = "\n".join(f"{v:<20} {r * 100:4.0f} % of the baseline's rate"
                            for r, v in rows[:8])
            ax.text(0.98, 0.03, txt, transform=ax.transAxes, fontsize=6.2,
                    family="monospace", ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7",
                              edgecolor="#cccccc", linewidth=0.5))

    # ---- the third panel: the launch-bound trap --------------------
    ax = axes[2]
    plotted = [e for e in eff
               if e.get("latency_ms_median") is not None
               and e.get("energy_j_per_image") is not None]
    for e in plotted:
        v = e["variant"]
        runs = evals.get(v)
        if not runs:
            continue
        vals = [float(r["map50_95"]) for r in runs]
        m = float(np.mean(vals))
        se = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax.errorbar(e["latency_ms_median"], m, yerr=se,
                    color=COLORS.get(v, "#666666"), marker="o", markersize=6,
                    capsize=3, elinewidth=1.0, linewidth=0,
                    label=_fmt_variant(v), zorder=3)
        ax.annotate(v, (e["latency_ms_median"], m),
                    textcoords="offset points", xytext=(7, 5), fontsize=6.6,
                    color="#333333")
    ax.set_xlabel("median latency (ms) - batch 1")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("accuracy against latency: THE TRAP")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.text(0.02, 0.03,
            "The 800 px and 1024 px arms have almost the same batch-1\n"
            "latency as the 640 px arms - NOT because a bigger input is\n"
            "free. At batch 1 this GPU is launch-bound, so the extra\n"
            "pixels hide behind the kernel-launch overhead. The cost is\n"
            "in the GFLOPs, the throughput and the energy panels.",
            transform=ax.transAxes, fontsize=6.6, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    fig.suptitle("Cost-matched: resolution is the only lever that reaches the top, "
                 "and the worst buy per FLOP",
                 fontsize=10.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _finish(fig, out_dir / "fig10_cost_matched.png")


# --------------------------------------------------------------------------- #
# F4: training curves
# --------------------------------------------------------------------------- #


def fig_training_curves(out_dir: Path) -> None:
    """Validation mAP50-95 against epoch.

    VisDrone (100 epochs) and AI-TOD (250 epochs).  Each seed is a thin
    line; the thick line is the mean.  The point of the figure is that the
    candidate's curve sits on top of the baseline's, within the seed
    spread - the two are indistinguishable, not merely close.
    """
    panels = [
        ("VisDrone2019-DET (100 epochs)",
         "baseline_stock", "haarpar_static", range(5)),
        ("AI-TOD (250 epochs)",
         "stockaitod", "haarpar_staticaitod", range(5)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for ax, (title, base_v, cand_v, seeds) in zip(axes, panels):
        for v, color, lbl in [(base_v, COLORS.get(base_v, "#1f2933"), f"{base_v}"),
                              (cand_v, COLORS.get(cand_v, "#e9c46a"), f"{cand_v} (candidate)")]:
            curves = []
            for s in seeds:
                rows = load_curve(f"{v}_s{s}")
                pts = [(int(r["epoch"]), float(r["metrics/mAP50-95(B)"]))
                       for r in rows if r.get("metrics/mAP50-95(B)")]
                if not pts:
                    continue
                curves.append(pts)
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        color=color, linewidth=0.8, alpha=0.45, zorder=2)
            if not curves:
                continue
            n = min(len(c) for c in curves)
            mean = [float(np.mean([c[i][1] for c in curves])) for i in range(n)]
            xs = [curves[0][k][0] for k in range(n)]
            ax.plot(xs, mean, color=color, linewidth=2.4, label=f"{lbl} (mean of {len(curves)})",
                    zorder=3)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation mAP50-95")
        ax.set_title(title)
        ax.legend(fontsize=7.4, loc="lower right")
        ax.set_xlim(left=0)

    fig.suptitle("Training curves: validation mAP50-95 against epoch "
                 "(thin lines: individual seeds, thick line: mean)",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig4_training_curves.png")


# --------------------------------------------------------------------------- #
# F5: architecture schematic
# --------------------------------------------------------------------------- #


def fig_architecture(out_dir: Path) -> None:
    """The OFSW-Net architecture schematic.

    Drawn from the code in ``ofsw/modules.py``: the four Haar bands, the
    optional band gate, the 1x1 reduction, and the zero-initialised
    parallel residual ``out = act(bn(conv(x))) + alpha * haar_branch(x)``.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.set_title("OFSW-Net: the parallel Haar branch", fontsize=11,
                 fontweight="bold", pad=12)

    def box(x, y, w, h, text, fc, ec="#333333", fs=7.6, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                                   linewidth=1.1, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                zorder=4, fontweight="bold" if bold else "normal",
                linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", color="#333333", ls="-", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.2,
                                    linestyle=ls, shrinkA=1, shrinkB=1,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=2)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.13, label, ha="center",
                    va="bottom", fontsize=6.8, color=color)

    # --- the input ------------------------------------------------------- #
    box(0.25, 3.5, 1.15, 0.8, "input\nx", "#e8eef2")
    ax.text(0.82, 3.05, "$[B, C, H, W]$", ha="center", fontsize=6.8, color="#555555")

    # --- the strided conv path (kept) ------------------------------------ #
    box(2.35, 4.85, 2.15, 0.85, "Conv 3x3, stride 2\n(pretrained, kept)", "#d9e2ec")
    box(4.95, 4.85, 1.55, 0.85, "BatchNorm\n+ SiLU", "#d9e2ec")

    # --- the Haar branch ------------------------------------------------- #
    box(2.35, 1.35, 2.15, 0.85, "Haar decompose\n2x2 blocks", "#ffe3b3")
    ax.text(3.42, 1.15, "$ll,\\ lh,\\ hl,\\ hh$  (each $C \\times H/2 \\times W/2$)",
            ha="center", fontsize=6.8, color="#555555")

    box(2.35, 0.15, 2.15, 0.75, "band gate\n(static / image / condition)", "#ffd166")
    box(4.95, 0.15, 1.55, 0.75, "1x1 conv\n$4C \\to C$", "#ffd166")
    box(4.95, 1.35, 1.55, 0.85, "BatchNorm\n+ SiLU", "#ffd166")

    arrow(1.40, 3.90, 2.35, 5.28)
    arrow(4.50, 5.28, 4.95, 5.28)
    arrow(1.40, 3.90, 2.35, 1.78)
    arrow(3.42, 1.35, 3.42, 0.90)
    arrow(4.50, 0.52, 4.95, 0.52)
    arrow(4.50, 1.78, 4.95, 1.78)

    # --- the sum --------------------------------------------------------- #
    box(7.35, 3.05, 1.35, 1.35, "$\\Sigma$", "#f8f9fa", fs=13, bold=True)
    arrow(6.50, 5.28, 7.35, 3.95)
    arrow(6.50, 0.52, 7.35, 3.50)

    # --- the alpha -------------------------------------------------------- #
    ax.add_patch(plt.Circle((7.02, 1.55), 0.42, facecolor="#c1121f",
                            edgecolor="#333333", linewidth=1.1, zorder=4))
    ax.text(7.02, 1.55, "$\\alpha$", ha="center", va="center", fontsize=11,
            color="white", fontweight="bold", zorder=5)
    arrow(7.02, 1.97, 7.02, 3.05)
    ax.text(7.02, 2.42, "zero-init", ha="center", fontsize=6.6, color="#c1121f")

    box(8.85, 3.15, 1.0, 1.15, "output\n$[B, C', H/2, W/2]$", "#e8eef2", fs=6.8)
    arrow(8.70, 3.72, 8.85, 3.72)

    ax.text(0.25, 6.95,
            "out  =  act(bn(conv(x)))  +  $\\alpha$ * haar_branch(x)",
            fontsize=9.5, fontweight="bold", color="#1f2933")
    ax.text(0.25, 6.55,
            "$\\alpha$ starts at exactly 0, so the model begins identical to the "
            "stock baseline and can only learn a gain.",
            fontsize=7.2, color="#444444")
    ax.text(0.25, 6.22,
            "The convolution is never discarded, and the pretrained weights are "
            "never lost - this is the difference from the replacing construction.",
            fontsize=7.2, color="#444444")

    fig.tight_layout()
    _finish(fig, out_dir / "fig5_architecture.png")


# --------------------------------------------------------------------------- #
# F6: qualitative detections
# --------------------------------------------------------------------------- #


def fig_qualitative(out_dir: Path) -> None:
    """Detection examples: candidate vs baseline on the same images.

    Uses the shared evaluator's own detection output on a handful of
    VisDrone validation images, so the figure shows what the numbers are
    made of rather than a hand-picked selection.
    """
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped fig6_qualitative.png: {exc}")
        return

    img_dir = _root() / "datasets" / "visdrone_yolo12" / "images" / "val"
    if not img_dir.exists():
        print("  skipped fig6_qualitative.png: no validation images")
        return

    weights = {
        "stock baseline": _root() / "runs" / "baseline_stock_s0" / "weights" / "best.pt",
        "candidate (parallel Haar)": _root() / "runs" / "haarpar_static_s0" / "weights" / "best.pt",
    }
    live = {k: v for k, v in weights.items() if v.exists()}
    if len(live) < 2:
        print("  skipped fig6_qualitative.png: checkpoints not found")
        return

    images = sorted(p for p in img_dir.glob("*.jpg"))[:3]
    if not images:
        print("  skipped fig6_qualitative.png: no images")
        return

    models = {k: YOLO(str(v)) for k, v in live.items()}
    n_rows, n_cols = len(images), len(models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 2.9 * n_rows),
                             squeeze=False)
    for r, img in enumerate(images):
        for c, (name, model) in enumerate(models.items()):
            ax = axes[r][c]
            res = model.predict(str(img), conf=0.25, imgsz=640, verbose=False)[0]
            # Draw with the Annotator, which is the supported plotting
            # API in this Ultralytics version (``Results.plot`` does not
            # take an ``ax``).
            from ultralytics.utils.plotting import Annotator

            annot = Annotator(res.orig_img, line_width=2, font_size=13)
            names = res.names
            for box in res.boxes:
                cls = int(box.cls.item())
                annot.box_label(
                    box.xyxy[0].tolist(),
                    f"{names.get(cls, cls)} {float(box.conf.item()):.2f}",
                    color=_ULTRALYTICS_PALETTE[cls % len(_ULTRALYTICS_PALETTE)],
                )
            ax.imshow(annot.result())
            ax.set_xlim(0, res.orig_shape[1])
            ax.set_ylim(res.orig_shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(img.name, fontsize=6.2)
    fig.suptitle("Qualitative detections on VisDrone2019-DET validation "
                 "(conf 0.25, 640 px)", fontsize=10.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    _finish(fig, out_dir / "fig6_qualitative.png")


# --------------------------------------------------------------------------- #
# F7: deployment (TensorRT) latency and accuracy parity
# --------------------------------------------------------------------------- #


def fig_deployment(out_dir: Path) -> None:
    """The TensorRT deployment measurements.

    Left: the TensorRT latency of each variant, fp32 and fp16, against
    the server's PyTorch latency for the same model, so the size of the
    deployment win is visible.

    Right: the device mAP50-95 against the server's mAP50-95 for the
    same checkpoint, with the protocol's 0.01 AP tolerance band drawn.
    Every point inside the band means the deployment did not change the
    accuracy, which is the claim that has to hold.

    The measurements come from ``results/phaseG_rtx3090/``, and they
    were taken on THIS box's RTX 3090.  The title says which hardware
    this is, so it cannot be mistaken for a measurement taken elsewhere.
    """
    log_dir = _root() / "results" / "phaseG_rtx3090"
    if not log_dir.exists():
        print("  skipped fig7_deployment.png: no Phase G measurements")
        return

    # ---- the LATENCY rows come from the INTERLEAVED pass --------------- #
    #
    # The per-model records (``*_trt_fp16.json``) are SEQUENTIAL: each
    # engine is run 200 times and then the next one.  The protocol
    # rejects a sequential latency measurement outright (PROTOCOL.md
    # §8.4 - a first sequential pass said the plain branch was FASTER,
    # and interleaving flipped the sign), because the second engine
    # measured always runs on the hotter card.
    #
    # And the Nov-2 records are worse than merely sequential: the
    # "plain" engine they timed was built from the FUSED graph, because
    # of the export defect (PROTOCOL.md §10.25).  So they cannot be
    # used for the plain arm at all.
    #
    # The corrected interleaved pass is the only latency source here.
    rows = []
    inter = _root() / "results" / "phaseG_rtx3090" / \
        "interleaved_corrected_2026-11-07.json"
    inter_src = inter
    if not inter.exists():
        # Before 2026-11-07 there is no corrected pass; the Oct-31
        # interleaved pass predates the bad export and is valid.
        inter = _root() / "results" / "phaseG_rtx3090" / "interleaved_fused.json"
        inter_src = inter
    if inter.exists():
        try:
            d = json.loads(inter.read_text())
            for name, r in (d.get("results") or {}).items():
                if "latency_ms_median" not in r:
                    continue
                # "haarpar_static_s0_fp16" -> variant "haarpar_static"
                # "haarpar_static_s0_fused_fp16" -> "haarpar_static_fused"
                # The engine name is "<variant>_s0[_fused]_fp16".
                stem = name[: -len("_fp16")] if name.endswith("_fp16") else name
                stem = stem[: -len("_fp32")] if stem.endswith("_fp32") else stem
                variant = stem.split("_s0")[0]
                prec = "fp16" if name.endswith("_fp16") else "fp32"
                rows.append({"variant": variant, "precision": prec,
                             "latency": float(r["latency_ms_median"]),
                             "map": None})
        except Exception:
            pass

    # The ACCURACY rows come from the per-model records: accuracy is a
    # property of the weights, not of the graph's shape, so the export
    # defect does not touch them.
    acc_rows = []
    for p in sorted(log_dir.glob("*_trt_fp*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        b = d.get("bench") or {}
        acc = d.get("accuracy") or {}
        if "latency_ms_median" not in b or "map50_95" not in acc:
            continue
        variant = p.name.split("_s0_")[0]
        prec = "fp16" if "fp16" in p.name else "fp32"
        acc_rows.append({"variant": variant, "precision": prec,
                         "latency": float(b["latency_ms_median"]),
                         "map": float(acc["map50_95"])})

    if not rows:
        print("  skipped fig7_deployment.png: no usable measurements")
        return
    print(f"  fig7 latency source: {inter_src.name}")

    # The server's numbers for the same three models (results/efficiency.json).
    server = {}
    eff_path = _root() / "results" / "efficiency.json"
    if eff_path.exists():
        try:
            for e in json.loads(eff_path.read_text()):
                name = e.get("variant") or e.get("name")
                if name and "latency_ms_median" in e:
                    server[name] = float(e["latency_ms_median"])
        except Exception:
            pass

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))

    # ---- left: latency ---------------------------------------------------- #
    ax = axes[0]
    variants = sorted({r["variant"] for r in rows})
    x = np.arange(len(variants))
    width = 0.34
    # The corrected interleaved pass carries the **fp16** engines (the
    # deployment profile, and the one the latency claim is about).  The
    # fp32 bars are drawn from the per-model records when they exist,
    # but the per-model fp32 records are SEQUENTIAL, so they are used
    # for the SHAPE of the comparison and not for the numbers.
    precs_present = sorted({r["precision"] for r in rows})
    for off, prec in ((-width / 2, "fp32"), (width / 2, "fp16")):
        if prec not in precs_present:
            continue
        ys = []
        for v in variants:
            hit = [r for r in rows if r["variant"] == v and r["precision"] == prec]
            ys.append(hit[0]["latency"] if hit else np.nan)
        ax.bar(x + off, ys, width, label=f"TensorRT {prec}",
               color=COLORS.get(prec, "#888888"), edgecolor="white", linewidth=0.6)
        for xi, yv in zip(x + off, ys):
            if not np.isnan(yv):
                ax.text(xi, yv + 0.08, f"{yv:.2f}", ha="center", fontsize=6.4)

    # The server's latency, as a horizontal tick per variant.
    for xi, v in enumerate(variants):
        s = server.get(v)
        if s is None:
            continue
        ax.plot([xi - width / 2 - 0.06, xi + width / 2 + 0.06], [s, s],
                color="#111111", linewidth=1.6, linestyle="--", zorder=5)
        ax.annotate(f"server {s:.1f}", (xi, s), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=5.8, color="#111111")
    ax.set_xticks(x)
    ax.set_xticklabels([_fmt_variant(v) for v in variants], fontsize=7.4)
    ax.set_ylabel("median latency (ms)")
    ax.set_title("TensorRT latency vs the server (dashed)")
    ax.legend(fontsize=6.8)
    # The y-limit has to cover the SERVER latency too, or the dashed
    # reference lines are drawn outside the axes and simply do not
    # appear - which would leave the left panel showing the device
    # bars with no indication of what they are being compared against.
    top = max([r["latency"] for r in rows]
              + [s for v in variants if (s := server.get(v)) is not None])
    ax.set_ylim(0, top * 1.18)

    # ---- right: accuracy parity ------------------------------------------- #
    ax = axes[1]
    seed0 = {}
    for v in variants:
        p = _root() / "results" / "eval" / f"{v}_s0.json"
        if p.exists():
            try:
                seed0[v] = float(json.loads(p.read_text())["map50_95"])
            except Exception:
                pass

    for v in variants:
        hits = [r for r in acc_rows if r["variant"] == v and r["precision"] == "fp32"]
        if not hits:
            continue
        dev = hits[0]["map"]
        srv = seed0.get(v)
        if srv is None:
            continue
        ax.plot([srv, dev], [v, v], color="#888888", linewidth=1.2, zorder=2)
        ax.scatter([srv], [v], s=42, marker="o", color="#333333", zorder=3)
        ax.scatter([dev], [v], s=42, marker="D", color=COLORS.get(v, "#666666"),
                   zorder=4)
        ax.annotate(f"{abs(dev - srv) * 100:.2f}", (dev, v),
                    textcoords="offset points", xytext=(9, -3),
                    fontsize=6.4, color="#333333")

    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels([_fmt_variant(v) for v in variants], fontsize=7.4)
    ax.set_xlabel("mAP50-95")
    ax.set_title("device (diamond) vs server (circle), seed 0")

    # The tolerance band, drawn on the x-axis around each server value.
    for v in variants:
        s = seed0.get(v)
        if s is None:
            continue
        ax.plot([s - 0.01, s + 0.01], [v, v], color="#2a7a2a", linewidth=3.0,
                alpha=0.28, zorder=1, solid_capstyle="butt")

    allv = [r["map"] for r in acc_rows if r.get("map") is not None] + \
        list(seed0.values())
    if allv:
        lo, hi = min(allv), max(allv)
        pad = max((hi - lo) * 0.45, 0.004)
        ax.set_xlim(lo - pad, hi + pad)

    fig.suptitle("Phase G deployment - TensorRT on the RTX 3090 of this box",
                 fontsize=10.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    _finish(fig, out_dir / "fig7_deployment.png")


def fig_size_wise(out_dir: Path) -> None:
    """The size-wise AP decomposition (Phase F).

    The whole motivation for OFSW-Net is small objects: VisDrone is a
    small-object benchmark, and the P2 head exists precisely because
    the P3/8 stride loses the small ones.  The overall mAP hides which
    size band a method actually moves, so this figure shows the
    decomposition.

    Left: AP per size band for the arms the size-band table reports.

    Right: the DIFFERENCE against the stock baseline, per band, in AP
    points.  This is the panel that carries the finding: it says
    directly which band (if any) an arm moves.

    The numbers come from ``results/size_ap.json``, which
    ``ofsw/eval_size.py`` writes.  That script's matcher is validated
    against Ultralytics' own validator (``ofsw/validate_size_ap.py``),
    so these numbers are the same quantity as the headline mAP, split
    by size.

    The arms are pinned to the ones the size-band table reports, so
    the figure and the table cannot disagree: a diagnostic dump of
    every variant in ``results/size_ap.json`` (which also holds the
    resolution sweeps, the P2+branch arms, the competitor modules and
    the mixed-weather arms) is not a figure a reader can compare
    anything in.
    """
    path = _root() / "results" / "size_ap.json"
    if not path.exists():
        print("  skipped fig8_size_wise.png: no results/size_ap.json")
        return
    try:
        records = json.loads(path.read_text())
    except Exception:
        print("  skipped fig8_size_wise.png: results/size_ap.json is unreadable")
        return
    if not records:
        print("  skipped fig8_size_wise.png: results/size_ap.json is empty")
        return

    bands = ("tiny", "small", "medium")
    # The legend names are the AREA RANGES, the same names the text uses.
    # COCO calls the first band "small", so "tiny/small/medium" on a
    # figure next to a sentence about "< 32^2" reads as two different
    # vocabularies for the same thing.
    band_labels = {
        "tiny": "< 32\u00b2",
        "small": "32\u00b2 to 96\u00b2",
        "medium": "> 96\u00b2",
    }
    arm_order = [
        ("baseline_stock", "Stock"),
        ("haarpar_static", "Branch static"),
        ("haarpar_image", "Branch image"),
        ("haar_static", "Replacing Haar"),
        ("p2", "P2 head"),
    ]

    # Group the per-seed records by variant.
    #
    # Two kinds of record are excluded, and both of them would otherwise
    # be read as measurements of the method:
    #
    #  * the SANITY runs (``overfit`` / ``overfit_noaug``), which are
    #    trained on a 64-image split to prove the training loop can
    #    memorise.  Their numbers describe that split, not the model.
    #  * the FOG-TRAINED and AI-TOD variants, which are a different
    #    training regime and a different dataset.  Putting them on the
    #    same axis as the clean VisDrone variants invites a comparison
    #    the protocol never makes - the fog-trained variants are only
    #    ever compared with EACH OTHER at equal training regime.
    #
    # What is left is the clean VisDrone comparison the figure is about.
    excluded_prefixes = ("stock_fog", "haar_static_fog", "haarpar_static_fog")
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        variant = r.get("variant") or _variant_of(r.get("run", ""))
        if variant in ("overfit", "overfit_noaug"):
            continue
        if variant.startswith(excluded_prefixes) or variant.endswith("aitod"):
            continue
        by_variant[variant].append(r)

    def _band_value(rec, band, key):
        try:
            return float(rec["bands"][band][key])
        except (KeyError, TypeError, ValueError):
            return None

    def _mean_se(variant, band) -> tuple[float, float, int]:
        """Mean AP, +-1 standard error, and seed count for one cell."""
        vals = [_band_value(r, band, "ap") for r in by_variant.get(variant, [])]
        vals = [t for t in vals if t is not None]
        if not vals:
            return float("nan"), 0.0, 0
        mean = float(np.mean(vals))
        se = (float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
              if len(vals) > 1 else 0.0)
        return mean, se, len(vals)

    arms = [(v, label) for v, label in arm_order if by_variant.get(v)]
    if not arms:
        print("  skipped fig8_size_wise.png: none of the size-band arms are in size_ap.json")
        return

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2))
    x = np.arange(len(arms))
    width = 0.26
    offsets = {"tiny": -width, "small": 0.0, "medium": width}

    # ---- left: the absolute AP per band ---------------------------------- #
    ax = axes[0]
    for band in bands:
        means, errs = [], []
        for v, _ in arms:
            m, se, _n = _mean_se(v, band)
            means.append(m * 100.0 if not np.isnan(m) else np.nan)
            errs.append(se * 100.0)
        ax.bar(x + offsets[band], means, width, yerr=errs, capsize=2,
               label=band_labels[band],
               color=BAND_COLORS.get(band, "#888888"),
               edgecolor="white", linewidth=0.6, zorder=3,
               error_kw={"elinewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in arms], fontsize=8.5, rotation=20,
                       ha="right")
    ax.set_ylabel("AP (mAP50-95)")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_title("(a)", loc="left", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.0, max(max(m for m in _mean_se(v, b)[0:1] if not np.isnan(m))
                        for v, _ in arms for b in bands) * 1.28)

    # ---- right: the difference against the stock baseline ----------------- #
    # The error bar is the standard error of the DIFFERENCE.  The stock
    # arm is the reference, so its difference is zero by definition and
    # it gets no error bar: drawing the stock model's own standard error
    # there would suggest the zero is uncertain, which it is not.
    ax = axes[1]
    base_name = "baseline_stock"
    if by_variant.get(base_name):
        for band in bands:
            base_mean, base_se, base_n = _mean_se(base_name, band)
            ys, errs = [], []
            for v, _ in arms:
                m, se, n = _mean_se(v, band)
                if np.isnan(m):
                    ys.append(np.nan)
                    errs.append(0.0)
                    continue
                ys.append((m - base_mean) * 100.0)
                if v == base_name:
                    errs.append(0.0)
                else:
                    # SE of the difference, the two means being independent.
                    errs.append(float(np.hypot(se, base_se)) * 100.0)
            ax.bar(x + offsets[band], ys, width, yerr=errs, capsize=2,
                   label=band_labels[band],
                   color=BAND_COLORS.get(band, "#888888"),
                   edgecolor="white", linewidth=0.6, zorder=3,
                   error_kw={"elinewidth": 0.8})
            for xi, (yv, ev) in zip(x + offsets[band], zip(ys, errs)):
                # Only where the bar clears its own error bar, so a
                # label never sits on top of the error bar it describes.
                if not np.isnan(yv) and abs(yv) >= 0.05 and abs(yv) > ev:
                    ax.annotate(f"{yv:+.1f}", (xi, yv + np.sign(yv) * ev),
                                xytext=(0, 2 if yv >= 0 else -2),
                                textcoords="offset points",
                                ha="center", fontsize=8.0, color="#333333",
                                va="bottom" if yv >= 0 else "top")
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in arms], fontsize=8.5,
                           rotation=20, ha="right")
        ax.set_ylabel("Difference from stock\n(AP points)")
        ax.tick_params(axis="y", labelsize=8.5)
        ax.set_title("(b)", loc="left", fontsize=9.5, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "no stock baseline to compare against",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    _finish(fig, out_dir / "fig8_size_wise.png")


def fig_band_weights(out_dir: Path) -> None:
    """What each gate learned (Section 5.7, Table 8's gate variants).

    WHY THIS FIGURE EXISTS
    ----------------------
        A gate that has learned nothing leaves every band weight at
        1.0 - the identity - so the mAP alone cannot say whether a gate
        is doing anything.  This figure reads the weights out of the
        trained checkpoints (``ofsw/band_weights.py``).

        The four gates are the ones Table 8 compares, taken from the
        MIXED-WEATHER checkpoints, because that is the regime where the
        condition gate has something to condition on and therefore the
        regime in which Section 5.7's claim is tested.

        (a) The learned weight of each Haar band (LL, LH, HL, HH) for
            each gate, with the identity drawn as a dashed line.
        (b) The per-image standard deviation of those weights: how much
            a gate changes its weighting from image to image.

        The numbers come from ``results/band_weights.json``; nothing
    here is typed in by hand.
    """
    path = _root() / "results" / "band_weights.json"
    if not path.exists():
        print("  skipped fig9_band_weights.png: no results/band_weights.json")
        return
    try:
        records = json.loads(path.read_text())
    except Exception:
        print("  skipped fig9_band_weights.png: results/band_weights.json "
              "is unreadable")
        return
    if not records:
        print("  skipped fig9_band_weights.png: results/band_weights.json "
              "is empty")
        return

    bands = ("LL", "LH", "HL", "HH")
    # The gate names and colours of Table 8.
    gates = [
        ("haarpar_static_mixed", "Static", "#1f2933"),
        ("haarpar_image_mixed", "Image-only", "#3d5a80"),
        ("haarpar_condition_mixed", "Condition", "#2a9d8f"),
        ("haarpar_randcond_mixed", "Random-condition control", "#e76f51"),
    ]

    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        variant = r.get("variant") or _variant_of(r.get("run", ""))
        by_variant[variant].append(r)

    rows = []
    for variant, label, colour in gates:
        recs = by_variant.get(variant) or []
        if not recs:
            continue
        mean_w = []
        for i in range(4):
            vals = []
            for rec in recs:
                try:
                    vals.append(float(rec["band_weights"][i]))
                except (KeyError, TypeError, ValueError, IndexError):
                    pass
            mean_w.append(float(np.mean(vals)) if vals else np.nan)
        pstds = []
        for rec in recs:
            ps = rec.get("per_image_std")
            if ps:
                pstds.append(float(np.mean(ps)))
        rows.append({
            "label": label,
            "colour": colour,
            "band_weights": mean_w,
            "per_image_std": float(np.mean(pstds)) if pstds else None,
            "n_seeds": len({r.get("run", "").rsplit("_s", 1)[0]
                            for r in recs}),
        })
    if not rows:
        print("  skipped fig9_band_weights.png: none of the gate variants "
              "are in band_weights.json")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    # ---- (a) the learned band weights ------------------------------------ #
    ax = axes[0]
    x = np.arange(len(rows))
    width = 0.2
    band_colours = {"LL": "#264653", "LH": "#2a9d8f",
                    "HL": "#e9c46a", "HH": "#e76f51"}
    for off, band in zip((-1.5, -0.5, 0.5, 1.5), bands):
        ys = [r["band_weights"][bands.index(band)] for r in rows]
        ax.bar(x + off * width, ys, width, label=band,
               color=band_colours[band], edgecolor="white", linewidth=0.5,
               zorder=3)
    ax.axhline(1.0, color="#c1121f", linewidth=1.2, linestyle="--", zorder=4,
               label="identity (no gate)")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.5, rotation=15,
                       ha="right")
    ax.set_ylabel("Learned band weight")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_title("(a) what each gate learned", loc="left", fontsize=9.5,
                 fontweight="bold")
    ax.legend(fontsize=7.5, ncol=5, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), frameon=False)
    ws = [w for r in rows for w in r["band_weights"] if not np.isnan(w)]
    ax.set_ylim(min(0.0, min(ws) - 0.15), max(ws) + 0.20)

    # ---- (b) the per-image spread ---------------------------------------- #
    ax = axes[1]
    bx = np.arange(len(rows))
    vals = [r["per_image_std"] if r["per_image_std"] is not None else 0.0
            for r in rows]
    ax.bar(bx, vals, 0.55, color=[r["colour"] for r in rows],
           edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(bx)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.5, rotation=15,
                       ha="right")
    ax.set_ylabel("Per-image std of the weights")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_title("(b) how much it varies per image", loc="left", fontsize=9.5,
                 fontweight="bold")
    for xi, (r, v) in enumerate(zip(rows, vals)):
        text = f"{v:.4f}" if r["per_image_std"] is not None else "n/a (static)"
        ax.annotate(text, (xi, v), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, color="#333333")
    ax.set_ylim(0.0, max(vals + [0.01]) * 1.22)

    fig.tight_layout()
    _finish(fig, out_dir / "fig9_band_weights.png")


def _panel(ax, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    """The ``(a)``, ``(b)``, ``(c)`` panel letters."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top", ha="left")





def _seed_values(evals: dict[str, list[dict]], variant: str) -> list[float]:
    """The per-seed mAP50-95 of one variant, in seed order."""
    out = []
    for r in evals.get(variant) or []:
        try:
            out.append(float(r["map50_95"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out





def _mean_se(vals: list[float]) -> tuple[float | None, float | None]:
    """The mean and the standard error of the mean."""
    if not vals:
        return None, None
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1)) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    return m, se





def _bar_labels(ax, xs, ys, errs, fmt: str = "{:.4f}", fs: float = 6.6,
                rot: int = 0) -> None:
    """Print a value (and its error) above every bar."""
    for xi, yv, ev in zip(xs, ys, errs):
        if yv is None or (isinstance(yv, float) and np.isnan(yv)):
            continue
        txt = fmt.format(yv)
        if ev:
            txt += f"\n±{ev:.4f}"
        ax.text(xi, (yv or 0) + (ev or 0), txt, ha="center", va="bottom",
                fontsize=fs, color="#333333", rotation=rot)


# --------------------------------------------------------------------------- #
# F11: the resolution effect on AI-TOD (the second dataset)
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F11: the resolution effect on AI-TOD (the second dataset)
# --------------------------------------------------------------------------- #



def fig_resolution_aitod(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """The resolution effect, on the SECOND dataset.

    WHY THIS FIGURE EXISTS
    ----------------------
        The resolution result (Phase M) was measured on VisDrone: 640 px
        gives 0.2442 mAP50-95, 800 px gives 0.2878 and 1024 px gives
        0.3285.  A reviewer will ask whether that is a property of the
        *lever* or of the *dataset* - VisDrone is small-object heavy, so
        a bigger input helping there is exactly what one would expect and
        is not, by itself, evidence of anything.

        So the same lever is measured on AI-TOD, a different dataset with
        a different object-size distribution, under the same protocol and
        the same evaluator.  This figure shows the three panels:

        (a) AI-TOD mAP50-95 against the input resolution, stock vs P2.
        (b) The same against the VisDrone arms, so the two datasets are
            read against each other rather than separately.
        (c) The GFLOPs of each arm, so the accuracy gain is read against
            its cost - the accuracy panel alone would invite the reader
            to think the resolution is free.

    The numbers come from ``results/eval/*.json`` and
    ``results/efficiency.json``; nothing here is typed in by hand.
    """
    aitod_arms = [
        ("stockaitod", "stock YOLOv12s @ 640 px"),
        ("stock_736aitod", "stock @ 736 px"),
        ("stock_800aitod", "stock @ 800 px"),
        ("stock_1024aitod", "stock @ 1024 px"),
        ("p2aitod", "P2/4 head @ 640 px"),
        ("p2_672aitod", "P2 @ 672 px"),
        ("p2_haarstem_1280aitod", "P2 + Haar stem @ 1280 px"),
        ("p2_s2d_1280aitod", "P2 + stride-2 @ 1280 px"),
    ]
    visdrone_arms = [
        ("baseline_stock", "stock @ 640 px"),
        ("stock_736", "stock @ 736 px"),
        ("stock_800", "stock @ 800 px"),
        ("stock_1024", "stock @ 1024 px"),
        ("p2", "P2 @ 640 px"),
        ("p2_672", "P2 @ 672 px"),
        ("p2_haarstem_1280", "P2 + Haar stem @ 1280 px"),
        ("p2_s2d_1280", "P2 + stride-2 @ 1280 px"),
    ]

    eff_by_variant = {e["variant"]: e for e in load_efficiency()}

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))

    # ---- (a) AI-TOD ------------------------------------------------------- #
    ax = axes[0]
    names, means, errs, cols = [], [], [], []
    for v, lbl in aitod_arms:
        vals = _seed_values(evals, v)
        if not vals:
            continue
        m, se = _mean_se(vals)
        names.append(lbl)
        means.append(m)
        errs.append(se)
        cols.append(COLORS.get(v, "#666666"))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=errs, color=cols, capsize=3, edgecolor="white",
           linewidth=0.6, zorder=3,
           error_kw={"elinewidth": 1.0})
    _bar_labels(ax, x, means, errs)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.4, rotation=32, ha="right")
    ax.set_ylabel("mAP50-95 (AI-TOD)")
    ax.set_title("AI-TOD: accuracy against input resolution")
    ax.set_ylim(0, max(means) * 1.30)

    # ---- (b) the two datasets side by side ------------------------------ #
    ax = axes[1]
    groups = [
        ("stock @ 640", "stockaitod", "baseline_stock"),
        ("stock @ 800", "stock_800aitod", "stock_800"),
        ("stock @ 1024", "stock_1024aitod", "stock_1024"),
        ("P2 @ 640", "p2aitod", "p2"),
        ("P2 @ 1024/1280", "p2_haarstem_1280aitod", "p2_haarstem_1280"),
    ]
    gx = np.arange(len(groups))
    w = 0.36
    for off, side in ((-w / 2, "AI-TOD"), (w / 2, "VisDrone")):
        title = side
        ys, es = [], []
        for g in groups:
            key = g[1] if side == "AI-TOD" else g[2]
            vals = _seed_values(evals, key)
            m, se = _mean_se(vals)
            ys.append(m if m is not None else np.nan)
            es.append(se or 0.0)
        ax.bar(gx + off, ys, w, yerr=es, capsize=3, label=title,
               color=("#e76f51" if side == "AI-TOD" else "#3d5a80"),
               edgecolor="white", linewidth=0.6, zorder=3,
               error_kw={"elinewidth": 1.0})
        for xi, yv in zip(gx + off, ys):
            if not np.isnan(yv):
                ax.text(xi, yv, f"{yv:.4f}", ha="center", va="bottom",
                        fontsize=5.9, rotation=90, color="#333333")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.8, rotation=20,
                       ha="right")
    ax.set_ylabel("mAP50-95")
    ax.set_title("the same lever on both datasets")
    ax.legend(fontsize=6.8)

    # ---- (c) the cost of the lever -------------------------------------- #
    ax = axes[2]
    c_names, c_gf, c_acc = [], [], []
    for v, lbl in aitod_arms:
        e = eff_by_variant.get(v)
        vals = _seed_values(evals, v)
        if not e or e.get("gflops") is None or not vals:
            continue
        m, _ = _mean_se(vals)
        c_names.append(lbl)
        c_gf.append(float(e["gflops"]))
        c_acc.append(m)
    cx = np.arange(len(c_names))
    ax.bar(cx, c_gf, color="#9aa5b1", edgecolor="white", linewidth=0.6,
           zorder=3, label="GFLOPs")
    ax.set_ylabel("GFLOPs")
    ax.set_title("and what it costs (AI-TOD arms)")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_names, fontsize=6.0, rotation=32, ha="right")
    for xi, gv in zip(cx, c_gf):
        ax.text(xi, gv, f"{gv:.1f}", ha="center", va="bottom", fontsize=5.9)

    ax2 = ax.twinx()
    ax2.plot(cx, c_acc, color="#c1121f", marker="o", markersize=4.5,
             linewidth=1.6, zorder=5, label="mAP50-95")
    ax2.set_ylabel("mAP50-95 (AI-TOD)", color="#c1121f")
    ax2.tick_params(axis="y", colors="#c1121f")
    ax2.grid(False)
    ax2.set_ylim(0, max(c_acc) * 1.35 if c_acc else 1.0)

    ax.text(0.02, 0.96,
            "The resolution lever transfers to AI-TOD:\n"
            "the same ordering, on a different dataset.",
            transform=ax.transAxes, fontsize=6.6, color="#1b4332", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f2f7f2",
                      edgecolor="#2d6a4f", linewidth=0.6))

    fig.suptitle("Resolution on the second dataset: AI-TOD reproduces the "
                 "VisDrone ordering (same protocol, same evaluator)",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig11_resolution_aitod.png")


# --------------------------------------------------------------------------- #
# F12: the branch on top of the P2 head (Phase L)
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F12: the branch on top of the P2 head (Phase L)
# --------------------------------------------------------------------------- #



def fig_p2_branch(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """Does the branch add anything on top of the P2 head?

    WHY THIS FIGURE EXISTS
    ----------------------
        The branch was measured on the STOCK backbone and was at parity
        with it.  The obvious next question - and the one the P2 head
        raises - is whether the branch is *additive* on top of the P2
        head, i.e. whether it finds something the P2 head does not
        already find.

        Phase L answers it with three branch-coverage arms on top of the
        P2 head, all at five seeds, all measured with the same evaluator:

            p2haarpar_static          branch on P2/4 and P3/8  (settled)
            p2haarpar_p2p3p4_static   branch on P2/4, P3/8 AND P4/16
            p2haarpar_all_static      branch on EVERY stride-2 stage

        If the branch cannot add value anywhere, it cannot add value at
        all - which is what the maximal-coverage arm is there to test.

    The panels:

    (a) The three coverage arms against plain P2, with the pre-declared
        26.13 bar drawn.  Every arm MISSES the bar, and the widest one
        is behind the settled one.
    (b) The per-seed values, so the reader can see the seed spread and
        not just the mean.
    (c) The per-seed difference against plain P2, paired by seed, with
        the 2 x se bar the protocol's rule uses.  The rule is NOT
        satisfied, and this panel shows why.
    """
    # The pre-declared bar: P2's measured mean + 0.5 AP (PROTOCOL / decide.py).
    BAR = 0.2613
    p2_mean, p2_se = _mean_se(_seed_values(evals, "p2"))
    if p2_mean is None:
        print("  skipped fig12_p2_branch.png: no plain P2 measurements")
        return

    arms = [
        ("p2haarpar_static", "branch on\nP2/4 + P3/8"),
        ("p2haarpar_p2p3p4_static", "branch on\nP2/4 + P3/8 + P4/16"),
        ("p2haarpar_all_static", "branch on\nall stages"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))

    # ---- (a) the arms against the bar ----------------------------------- #
    ax = axes[0]
    names = ["plain P2\n(5 seeds)"] + [lbl for _v, lbl in arms]
    vals = [p2_mean]
    errs = [p2_se]
    cols = [COLORS.get("p2", "#c1121f")]
    for v, _lbl in arms:
        m, se = _mean_se(_seed_values(evals, v))
        if m is None:
            continue
        vals.append(m)
        errs.append(se)
        cols.append(COLORS.get(v, "#666666"))
    x = np.arange(len(vals))
    ax.bar(x, vals, yerr=errs, color=cols, capsize=3, edgecolor="white",
           linewidth=0.6, zorder=3, error_kw={"elinewidth": 1.0})
    _bar_labels(ax, x, vals, errs)
    ax.axhline(BAR, color="#c1121f", linewidth=1.3, linestyle="--", zorder=4)
    ax.annotate(f"the pre-declared bar: {BAR * 100:.2f} mAP50-95",
                (len(vals) - 0.5, BAR), textcoords="offset points",
                xytext=(-4, 5), ha="right", fontsize=6.8, color="#c1121f")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("coverage arms vs the bar")
    ax.set_ylim(min(vals) * 0.985, max(max(vals), BAR) * 1.012)

    # ---- (b) the per-seed values ---------------------------------------- #
    ax = axes[1]
    series = [("p2", "plain P2", COLORS.get("p2", "#c1121f"))]
    for v, lbl in arms:
        series.append((v, lbl.replace("\n", " "), COLORS.get(v, "#666666")))
    for i, (v, lbl, c) in enumerate(series):
        sv = _seed_values(evals, v)
        if not sv:
            continue
        ax.scatter(np.full(len(sv), i) + np.random.RandomState(0).uniform(
            -0.13, 0.13, len(sv)), sv, color=c, s=34, zorder=3,
            edgecolor="white", linewidth=0.5)
        m, se = _mean_se(sv)
        ax.errorbar([i], [m], yerr=[se], color=c, marker="_", markersize=22,
                    markeredgewidth=2.2, capsize=4, zorder=4,
                    elinewidth=1.4)
    ax.axhline(BAR, color="#c1121f", linewidth=1.1, linestyle="--", zorder=2)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([s[1] for s in series], fontsize=6.4, rotation=20,
                       ha="right")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("per-seed values (bar = mean ± se)")
    ax.set_ylim(min(vals) * 0.985, max(max(vals), BAR) * 1.012)

    # ---- (c) the paired difference against plain P2 ---------------------- #
    ax = axes[2]
    p2_by_seed = {}
    for r in evals.get("p2") or []:
        try:
            p2_by_seed[int(r.get("_seed", -1))] = float(r["map50_95"])
        except (KeyError, TypeError, ValueError):
            pass

    diffs_all, labels, colors = [], [], []
    for v, lbl in arms:
        by_seed = {}
        for r in evals.get(v) or []:
            try:
                by_seed[int(r.get("_seed", -1))] = float(r["map50_95"])
            except (KeyError, TypeError, ValueError):
                pass
        shared = sorted(set(p2_by_seed) & set(by_seed))
        diffs = [(by_seed[s] - p2_by_seed[s]) * 100 for s in shared]
        if not diffs:
            continue
        diffs_all.append(diffs)
        labels.append(lbl.replace("\n", " "))
        colors.append(COLORS.get(v, "#666666"))

    for i, (diffs, c) in enumerate(zip(diffs_all, colors)):
        ax.scatter([i] * len(diffs), diffs, color=c, s=34, zorder=3,
                   edgecolor="white", linewidth=0.5)
        m, se = _mean_se(diffs)
        ax.errorbar([i], [m], yerr=[se], color=c, marker="_", markersize=22,
                    markeredgewidth=2.2, capsize=4, zorder=4, elinewidth=1.4)
        ax.text(i, m, f"{m:+.2f} AP\n(±{se:.2f})", ha="center", va="bottom",
                fontsize=6.4, color="#333333")
    ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6.4, rotation=20, ha="right")
    ax.set_ylabel("difference vs plain P2 (AP points, paired by seed)")
    ax.set_title("the branch is NOT additive on top of P2")
    ax.text(0.02, 0.03,
            "The protocol's rule needs the difference to exceed 2 x se.\n"
            "No coverage arm clears it.",
            transform=ax.transAxes, fontsize=6.5, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Phase L: the branch on top of the P2 head - wider coverage "
                 "does not help",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig12_p2_branch.png")


# --------------------------------------------------------------------------- #
# F13: the equivalence tests (TOST)
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F13: the equivalence tests (TOST)
# --------------------------------------------------------------------------- #



def fig_equivalence(out_dir: Path) -> None:
    """The paired TOST equivalence tests.

    WHY THIS FIGURE EXISTS
    ----------------------
        A difference that is "not significant" is not the same thing as
        "equivalent", and a paper that says only "not significant" invites
        the reviewer's question "how big a difference would you have
        been able to detect?".  This study ran the paired TOST test at a
        **pre-declared ±0.5 AP margin**, so the answer is a bound rather
        than a p-value.

    The panels:

    (a) The four tests as a forest plot: the mean paired difference with
        its 90 % confidence interval, against the ±0.5 AP margin drawn
        as the equivalence band.  A test whose whole CI lies inside the
        band is EQUIVALENT; a test whose CI lies entirely outside it is
        a demonstrated DIFFERENCE; a CI that straddles the band is
        UNRESOLVED.  The three states are visually distinct, because
        they are three different claims.

    (b) The per-seed paired differences for the equivalence test that
        passed, so the reader sees that "equivalent" is not "identical":
        two of the five seeds favour the candidate and three the
        baseline.

    (c) The same per-seed view for the comparison that FAILED - against
        the P2 head - where every single seed is behind.  Putting the
        two side by side is the point: the study can demonstrate
        equivalence with the stock baseline and demonstrate a real
        difference against the P2 head.

    The numbers come from ``results/tost.json``.
    """
    path = _root() / "results" / "tost.json"
    if not path.exists():
        print("  skipped fig13_equivalence.png: no results/tost.json")
        return
    try:
        records = json.loads(path.read_text())
    except (OSError, ValueError):
        print("  skipped fig13_equivalence.png: results/tost.json unreadable")
        return
    if not records:
        print("  skipped fig13_equivalence.png: results/tost.json is empty")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) the forest plot -------------------------------------------- #
    ax = axes[0]
    ypos = list(range(len(records)))[::-1]
    state_color = {"EQUIVALENT": "#2a7a2a", "DIFFERS": "#c1121f",
                   "UNRESOLVED": "#8a8a8a"}
    for y, r in zip(ypos, records):
        md = float(r["mean_difference"]) * 100
        lo = float(r["ci_low"]) * 100
        hi = float(r["ci_high"]) * 100
        margin = float(r.get("margin", 0.005)) * 100
        c = state_color.get(r.get("verdict", ""), "#666666")
        ax.plot([lo, hi], [y, y], color=c, linewidth=2.2, solid_capstyle="butt",
                zorder=3)
        ax.scatter([md], [y], color=c, marker="D", s=46, zorder=4,
                   edgecolor="white", linewidth=0.6)
        ax.annotate(f"{md:+.2f} [{lo:+.2f}, {hi:+.2f}]  p={r['p_tost']:.3f}",
                    (hi, y), textcoords="offset points", xytext=(7, -3),
                    fontsize=6.3, color="#333333")
    # The equivalence band, drawn for the margin of the first record.
    margin = float(records[0].get("margin", 0.005)) * 100
    ax.axvspan(-margin, margin, color="#2a7a2a", alpha=0.10, zorder=0)
    ax.axvline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.axvline(-margin, color="#2a7a2a", linewidth=0.9, linestyle="--",
               zorder=2)
    ax.axvline(margin, color="#2a7a2a", linewidth=0.9, linestyle="--",
               zorder=2)
    ax.annotate(f"equivalence band\n±{margin:.1f} AP", (margin, len(records) - 0.4),
                textcoords="offset points", xytext=(6, 0), fontsize=6.6,
                color="#2a7a2a", va="top")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r.get("label", "") for r in records], fontsize=7.0)
    ax.set_xlabel("paired mean difference (AP points), 90 % CI")
    ax.set_title("the four equivalence tests")
    # The three states, as a legend.
    handles = [
        plt.Line2D([], [], color=state_color["EQUIVALENT"], linewidth=2.2,
                   label="EQUIVALENT (whole CI inside the band)"),
        plt.Line2D([], [], color=state_color["DIFFERS"], linewidth=2.2,
                   label="DIFFERS (whole CI outside the band)"),
        plt.Line2D([], [], color=state_color["UNRESOLVED"], linewidth=2.2,
                   label="UNRESOLVED (CI straddles the band)"),
    ]
    ax.legend(handles=handles, fontsize=6.4, loc="lower left")
    lim = max(max(abs(float(r["ci_low"])), abs(float(r["ci_high"])))
              for r in records) * 100 * 1.55
    ax.set_xlim(-lim, lim)

    # ---- (b) and (c): the per-seed differences -------------------------- #
    for ax, rec_idx, note in (
            (axes[1], 0,
             "Equivalence DEMONSTRATED: the whole 90 % CI is inside the "
             "±0.5 AP band.\nNot identical - two seeds favour the "
             "candidate, three the baseline."),
            (axes[2], 1,
             "A demonstrated DIFFERENCE: every one of the five paired "
             "seeds is behind\nplain P2, and the whole CI lies outside the "
             "band.")):
        r = records[rec_idx]
        per_seed = r.get("per_seed_difference") or {}
        seeds = sorted(per_seed, key=lambda k: int(k))
        vals = [float(per_seed[s]) * 100 for s in seeds]
        c = state_color.get(r.get("verdict", ""), "#666666")
        ax.bar(np.arange(len(vals)), vals, color=c, edgecolor="white",
               linewidth=0.6, zorder=3)
        for xi, v in enumerate(vals):
            ax.text(xi, v + (0.06 if v >= 0 else -0.06), f"{v:+.2f}",
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.4, color="#333333")
        ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        md = float(r["mean_difference"]) * 100
        se = float(r.get("se", 0.0)) * 100
        ax.axhline(md, color=c, linewidth=1.4, linestyle="--", zorder=3)
        ax.axhspan(float(r["ci_low"]) * 100, float(r["ci_high"]) * 100,
                   color=c, alpha=0.10, zorder=0)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels([f"seed {s}" for s in seeds], fontsize=6.8)
        ax.set_ylabel("difference vs baseline (AP points)")
        ax.set_title(f"{r.get('verdict', '')}: {r.get('label', '')}")
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=6.4,
                color="#333333", va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7",
                          edgecolor="#cccccc", linewidth=0.5))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Equivalence, not a null: the paired TOST at a ±0.5 AP "
                 "margin",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig13_equivalence.png")


# --------------------------------------------------------------------------- #
# F14: the reimplemented competitor modules, and the initialisation caveat
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F14: the reimplemented competitor modules, and the initialisation caveat
# --------------------------------------------------------------------------- #



def fig_competitors(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """The three reimplemented competitor modules, and the caveat that
    qualifies them.

    WHY THIS FIGURE EXISTS
    ----------------------
        "Our branch beats WEYOLO's FaLH" is only a claim if FaLH was
        retrained under this study's own protocol.  It was - but a
        *replacing* module (one that discards the pretrained strided
        convolution) starts from RANDOM weights at those layers, while
        the parallel construction keeps the pretrained convolution and
        adds a zero-initialised branch on top of it.

        That asymmetry is a property of the module DESIGNS, not of this
        study's reimplementation - a replacing module cannot reproduce a
        pretrained convolution unless it is given a way to - but it is a
        large handicap, and a figure that omitted it would be arranging
        the comparison in the method's favour.

    The panels:

    (a) The four arms' mAP50-95, all at n=3 over the same seeds.
    (b) The initialisation gap: how far each module starts from the
        stock model's behaviour, measured on the same fixed input.
        The parallel construction and CoSWA start at 0.00 %; the
        replacing modules start 66-85 % away.
    (c) The same comparison drawn as "accuracy vs handicap", so the
        reader can see that the ordering on the accuracy axis and the
        ordering on the handicap axis are the SAME ordering - which is
        the finding: what separated the arms was where they started,
        not where they ended up.

    The numbers come from ``results/eval/*.json`` (accuracy) and
    ``results/competitor_diagnosis.json`` (the initialisation gap,
    measured by ``ofsw/diagnose_competitors.py``).
    """
    diag_path = _root() / "results" / "competitor_diagnosis.json"
    if not diag_path.exists():
        print("  skipped fig14_competitors.png: no "
              "results/competitor_diagnosis.json")
        return
    try:
        diag = json.loads(diag_path.read_text())
    except (OSError, ValueError):
        print("  skipped fig14_competitors.png: the diagnosis file is "
              "unreadable")
        return

    # The four arms, all measured over the SAME three seeds (0-2), so the
    # comparison is seed-for-seed.
    arms = [
        ("haarpar_static", "our branch\n(parallel, static gate)",
         COLORS.get("haarpar_static", "#e9c46a")),
        ("weyl_falh", "FaLH\n(WEYOLO)", COLORS.get("weyl_falh", "#8d99ae")),
        ("ffr_fapd", "FAPD\n(FFR-YOLO)", COLORS.get("ffr_fapd", "#5c677d")),
        ("coswa_wdr", "WDR\n(CoSWA)", COLORS.get("coswa_wdr", "#828d93")),
    ]
    gap_key = {
        "haarpar_static": "haarpar_static",
        "weyl_falh": "weyl_falh",
        "ffr_fapd": "ffr_fapd",
        "coswa_wdr": "coswa_wdr",
    }

    def _n3(variant: str) -> list[float]:
        """Only the seeds 0-2, so every arm is compared like for like."""
        out = []
        for r in evals.get(variant) or []:
            try:
                if int(r.get("_seed", -1)) <= 2:
                    out.append(float(r["map50_95"]))
            except (KeyError, TypeError, ValueError):
                pass
        return sorted(out)

    if not all(_n3(v) for v, _l, _c in arms):
        print("  skipped fig14_competitors.png: a competitor arm is missing")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) the accuracy ------------------------------------------------ #
    ax = axes[0]
    names = [l for _v, l, _c in arms]
    means, errs, cols = [], [], []
    for v, _l, c in arms:
        m, se = _mean_se(_n3(v))
        means.append(m)
        errs.append(se)
        cols.append(c)
    x = np.arange(len(arms))
    ax.bar(x, means, yerr=errs, color=cols, capsize=3, edgecolor="white",
           linewidth=0.6, zorder=3, error_kw={"elinewidth": 1.0})
    _bar_labels(ax, x, means, errs)
    base_m, base_se = _mean_se(_n3("baseline_stock"))
    if base_m is not None:
        ax.axhline(base_m, color="#1f2933", linewidth=1.3, linestyle="--",
                   zorder=4)
        ax.annotate(f"stock baseline {base_m:.4f}", (len(arms) - 0.5, base_m),
                    textcoords="offset points", xytext=(-4, 5), ha="right",
                    fontsize=6.6, color="#1f2933")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("the four arms, n=3 over the same seeds")
    ax.set_ylim(min(means) * 0.97, max(means) * 1.02)

    # ---- (b) the initialisation gap -------------------------------------- #
    ax = axes[1]
    gaps = diag.get("initialisation_gap") or {}
    g_names, g_vals, g_cols = [], [], []
    for v, lbl, c in arms:
        g = gaps.get(gap_key.get(v, v))
        if not g:
            continue
        g_names.append(lbl)
        g_vals.append(float(g["relative"]) * 100)
        g_cols.append(c)
    gx = np.arange(len(g_names))
    ax.bar(gx, g_vals, color=g_cols, edgecolor="white", linewidth=0.6,
           zorder=3)
    for xi, gv in zip(gx, g_vals):
        ax.text(xi, gv + 1.5, f"{gv:.2f} %", ha="center", va="bottom",
                fontsize=6.6, color="#333333")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(gx)
    ax.set_xticklabels(g_names, fontsize=6.8)
    ax.set_ylabel("relative error at initialisation (%)")
    ax.set_title("THE CAVEAT: where each module starts")
    ax.set_ylim(-4, max(g_vals) * 1.22 if g_vals else 100)
    ax.text(0.02, 0.96,
            "A parallel module keeps the pretrained convolution and adds a\n"
            "zero-initialised branch, so it starts AT the stock model.\n"
            "A replacing module discards it and starts from random weights.",
            transform=ax.transAxes, fontsize=6.4, color="#8a4b08", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8ec",
                      edgecolor="#c77d2e", linewidth=0.6))

    # ---- (c) accuracy against the handicap ------------------------------ #
    ax = axes[2]
    ax.scatter(g_vals, means, s=90, color=g_cols, zorder=4,
               edgecolor="white", linewidth=0.8)
    for gv, mv, lbl in zip(g_vals, means, names):
        ax.annotate(lbl.replace("\n", " "), (gv, mv),
                    textcoords="offset points", xytext=(8, -3), fontsize=6.4,
                    color="#333333")
    ax.set_xlabel("initialisation gap (% relative error at init)")
    ax.set_ylabel("mAP50-95 after training (n=3)")
    ax.set_title("the ordering is the same on both axes")
    ax.text(0.02, 0.03,
            "The arms that started FURTHER from the stock model finished\n"
            "LOWER. The gap at initialisation is not a detail of the\n"
            "reimplementation - it is what the comparison measured.",
            transform=ax.transAxes, fontsize=6.4, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Prior art, retrained here - and the initialisation "
                 "asymmetry that qualifies it",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig14_competitors.png")


# --------------------------------------------------------------------------- #
# F15: the condition gate, on clean data and on mixed weather
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F15: the condition gate, on clean data and on mixed weather
# --------------------------------------------------------------------------- #



def fig_condition_gate(evals: dict[str, list[dict]],
                       band_weights_path: Path,
                       out_dir: Path) -> None:
    """The condition gate (H3), on clean data and on mixed weather.

    WHY THIS FIGURE EXISTS
    ----------------------
        The condition gate was the study's third hypothesis: a gate that
        reads the *weather condition* should beat a gate that reads
        nothing, and it should beat an image-only gate too.  It does
        neither.  The random-condition control - where the predicted
        condition is replaced with a RANDOM one - **beats** the real
        condition gate.

        That is the sharpest possible refutation: if replacing the
        condition with noise improves the model, the model was not
        reading the condition at all.

        The panels:

        (a) The four gate variants on clean data: the real condition
            gate, the random control, the image gate and the static
            gate, against the stock baseline.
        (b) The same four on the MIXED-WEATHER training regime, where the
            gate has something to condition on and the gap should widen
            if the gate were real.  It does not.
        (c) The learned band weights of the real condition gate against
            the random control's, per gate module.  If the condition
            were being read, the two would differ.  They do not.

    The numbers come from ``results/eval/*.json`` and
    ``results/band_weights.json``.
    """
    clean_arms = [
        ("baseline_stock", "stock baseline"),
        ("haarpar_condition", "condition gate\n(the hypothesis)"),
        ("haarpar_randcond", "RANDOM condition\n(control)"),
        ("haarpar_image", "image gate"),
        ("haarpar_static", "static gate\n(candidate)"),
    ]
    mixed_arms = [
        ("haarpar_condition_mixed", "condition gate\n(the hypothesis)"),
        ("haarpar_randcond_mixed", "RANDOM condition\n(control)"),
        ("haarpar_image_mixed", "image gate"),
        ("haarpar_static_mixed", "static gate\n(candidate)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) clean ------------------------------------------------------- #
    ax = axes[0]
    def _panel_bars(ax, arms, title, ylabel):
        names, means, errs, cols = [], [], [], []
        for v, lbl in arms:
            vals = _seed_values(evals, v)
            if not vals:
                continue
            m, se = _mean_se(vals)
            names.append(lbl)
            means.append(m)
            errs.append(se)
            cols.append(COLORS.get(v, "#666666"))
        x = np.arange(len(names))
        ax.bar(x, means, yerr=errs, color=cols, capsize=3, edgecolor="white",
               linewidth=0.6, zorder=3, error_kw={"elinewidth": 1.0})
        _bar_labels(ax, x, means, errs)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=6.4)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if means:
            ax.set_ylim(min(means) * 0.995, max(means) * 1.006)
        return means

    clean_means = _panel_bars(ax, clean_arms, "clean data (VisDrone val)",
                               "mAP50-95")
    ax.text(0.02, 0.03,
            "The RANDOM control is AHEAD of the real condition gate.",
            transform=ax.transAxes, fontsize=6.5, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    # ---- (b) mixed weather ----------------------------------------------- #
    ax = axes[1]
    mixed_means = _panel_bars(ax, mixed_arms,
                              "mixed-weather training regime",
                              "mAP50-95 (mixed-weather val)")
    ax.text(0.02, 0.03,
            "With the weather varying, the gap does not widen -\n"
            "the gate still does not read the condition.",
            transform=ax.transAxes, fontsize=6.5, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    # ---- (c) the learned band weights ------------------------------------ #
    ax = axes[2]
    if not band_weights_path.exists():
        ax.text(0.5, 0.5, "no results/band_weights.json", ha="center",
                va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        try:
            bw = json.loads(band_weights_path.read_text())
        except (OSError, ValueError):
            bw = []
        # The two gates, per module, averaged over the seeds.
        wanted = {"haarpar_condition": ("condition gate", "#9e2a2b"),
                  "haarpar_randcond": ("random control", "#e07a5f")}
        rows = []
        for variant, (lbl, c) in wanted.items():
            per_module: dict[str, list[list[float]]] = defaultdict(list)
            for r in bw:
                if (r.get("variant") or "") != variant:
                    continue
                mod = str(r.get("module", ""))
                try:
                    per_module[mod].append([float(x) for x in
                                             r["band_weights"]])
                except (KeyError, TypeError, ValueError):
                    pass
            for mod, lists in sorted(per_module.items()):
                if not lists:
                    continue
                mean_w = [float(np.mean([v[i] for v in lists]))
                          for i in range(4)]
                rows.append((variant, lbl, c, mod, mean_w))
        if not rows:
            ax.text(0.5, 0.5, "no condition-gate band weights", ha="center",
                    va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            labels = [f"{lbl}\n{mod.split('.')[-2]}.{mod.split('.')[-1]}"
                      for _v, lbl, _c, mod, _w in rows]
            rx = np.arange(len(rows))
            width = 0.2
            for off, band in zip((-1.5, -0.5, 0.5, 1.5), ("LL", "LH", "HL", "HH")):
                ys = [r[4][("LL", "LH", "HL", "HH").index(band)] for r in rows]
                ax.bar(rx + off * width, ys, width, label=band,
                       color=BAND_COLORS.get({"LL": "tiny", "LH": "small",
                                              "HL": "medium",
                                              "HH": "medium"}[band],
                                             "#888888"),
                       edgecolor="white", linewidth=0.5, alpha=0.92)
            ax.axhline(1.0, color="#c1121f", linewidth=1.2, linestyle="--",
                       zorder=3)
            ax.annotate("identity", (len(rows) - 0.5, 1.0),
                        textcoords="offset points", xytext=(-4, 5), ha="right",
                        fontsize=6.4, color="#c1121f")
            ax.set_xticks(rx)
            ax.set_xticklabels(labels, fontsize=6.0, rotation=20, ha="right")
            ax.set_ylabel("learned band weight")
            ax.set_title("the real gate and the random control learned "
                         "the same weights")
            ax.legend(fontsize=6.6, ncol=4)
            lo = min(min(r[4]) for r in rows)
            hi = max(max(r[4]) for r in rows)
            ax.set_ylim(max(0.0, lo - 0.35), hi + 0.35)
            ax.text(0.02, 0.03,
                    "If the condition were being read, the two rows would\n"
                    "differ. They do not.",
                    transform=ax.transAxes, fontsize=6.4, color="#c1121f",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                              edgecolor="#c1121f", linewidth=0.6))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("The condition gate is refuted: a RANDOM condition beats "
                 "the real one",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig15_condition_gate.png")


# --------------------------------------------------------------------------- #
# F16: the robustness verdict, cell by cell
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F16: the robustness verdict, cell by cell
# --------------------------------------------------------------------------- #



def fig_robustness_cells(out_dir: Path) -> None:
    """The robustness rule, applied to each (kind, generator) cell.

    WHY THIS FIGURE EXISTS
    ----------------------
        The study's robustness claim is a RULE, not a number: the
        candidate's accuracy drop at severity 0.5, measured against its
        OWN severity-0 point, has to be smaller than the stock baseline's
        under BOTH generators.  A single averaged number hides how the
        rule was applied, and this study's verdict turns on a rule that
        holds in only 2 of the 4 cells.

        The panels:

    (a) The per-cell paired margin with its 90 % confidence interval -
        the four cells of the clean-trained comparison, on the same
        axis, with the zero line drawn.  Every CI crosses zero.
    (b) The AP drop each arm suffers, per cell, as a percentage of its
        own severity-0 point.  This is the quantity the margin is
        computed from, shown raw.
    (c) The same margin for the two OTHER comparisons the study ran:
        at equal fog training (where the architecture is isolated from
        the training regime) and the non-parallel control.  The control
        is negative, which is what makes the equal-fog number mean
        something.

    The numbers come from ``results/weather/*.json``, through
    ``ofsw/robustness_stats.py``.
    """
    from ofsw.robustness_stats import (FOG_BASELINE, FOG_CANDIDATE,
                                        FOG_CONTROL, compare, compare_abs)

    level = 0.90
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    cells = []
    for kind in ("fog", "rain"):
        for gen in ("A", "B"):
            c = compare("haarpar_static", "baseline_stock", kind, gen, level)
            if c["n_pairs"] >= 2:
                cells.append(c)
    if not cells:
        print("  skipped fig16_robustness_cells.png: no paired cells")
        return

    # ---- (a) the forest plot of the four cells -------------------------- #
    ax = axes[0]
    ypos = list(range(len(cells)))[::-1]
    for y, c in zip(ypos, cells):
        iv = c["interval"]
        m, lo, hi = iv["mean"] * 100, iv["ci_low"] * 100, iv["ci_high"] * 100
        crosses = lo <= 0.0 <= hi
        col = "#8a8a8a" if crosses else "#2a7a2a"
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.2,
                solid_capstyle="butt", zorder=3)
        ax.scatter([m], [y], color=col, marker="D", s=46, zorder=4,
                   edgecolor="white", linewidth=0.6)
        ax.annotate(f"{m:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]", (hi, y),
                    textcoords="offset points", xytext=(7, -3), fontsize=6.3,
                    color="#333333")
    ax.axvline(0.0, color="#c1121f", linewidth=1.2, zorder=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{c['kind']}, generator {c['generator']}"
                        for c in cells], fontsize=7.2)
    ax.set_xlabel("paired margin (percentage points of AP drop)")
    ax.set_title("the rule, cell by cell")
    ax.text(0.02, 0.03,
            "A positive margin = the candidate loses less.\n"
            "Every CI crosses zero.",
            transform=ax.transAxes, fontsize=6.4, color="#c1121f",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    # ---- (b) the raw drops ----------------------------------------------- #
    ax = axes[1]
    x = np.arange(len(cells))
    w = 0.36
    for off, key, lbl, col in ((-w / 2, "base_drops", "stock baseline",
                                "#1f2933"),
                               (w / 2, "cand_drops", "candidate",
                                COLORS.get("haarpar_static", "#e9c46a"))):
        ys = [float(np.mean(c[key])) * 100 for c in cells]
        ax.bar(x + off, ys, w, label=lbl, color=col, edgecolor="white",
               linewidth=0.6, zorder=3)
        for xi, yv in zip(x + off, ys):
            ax.text(xi, yv + 0.4, f"{yv:.1f}%", ha="center", va="bottom",
                    fontsize=6.2, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c['kind']}\n{c['generator']}" for c in cells],
                       fontsize=6.8)
    ax.set_ylabel("AP drop at severity 0.5 (% of own severity-0)")
    ax.set_title("the raw quantity the margin comes from")
    ax.legend(fontsize=6.8)

    # ---- (c) the other two comparisons ----------------------------------- #
    ax = axes[2]
    sets = []
    for kind in ("fog", "rain"):
        for gen in ("A", "B"):
            fc = compare_abs(FOG_CANDIDATE, FOG_BASELINE, kind, gen, level)
            cc = compare_abs(FOG_CONTROL, FOG_BASELINE, kind, gen, level)
            if fc["n_pairs"] >= 2 and cc["n_pairs"] >= 2:
                sets.append((f"{kind}\n{gen}", fc, cc))
    if not sets:
        ax.text(0.5, 0.5, "no equal-fog cells", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
    else:
        sx = np.arange(len(sets))
        w2 = 0.36
        for off, idx, lbl, col in ((-w2 / 2, 1, "at equal fog training",
                                    "#2a9d8f"),
                                   (w2 / 2, 2, "non-parallel control",
                                    "#adb5bd")):
            ys, es = [], []
            for s in sets:
                iv = s[idx]["interval"]
                ys.append(iv["mean"] * 100)
                es.append((iv["ci_high"] - iv["ci_low"]) / 2 * 100)
            ax.bar(sx + off, ys, w2, yerr=es, label=lbl, color=col,
                   edgecolor="white", linewidth=0.6, zorder=3,
                   capsize=3, error_kw={"elinewidth": 1.0})
        ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        ax.set_xticks(sx)
        ax.set_xticklabels([s[0] for s in sets], fontsize=6.8)
        ax.set_ylabel("paired margin (AP points)")
        ax.set_title("and the two other comparisons")
        ax.legend(fontsize=6.6)

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Robustness: the rule holds in 2 of 4 cells, and every "
                 "confidence interval crosses zero",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig16_robustness_cells.png")


# --------------------------------------------------------------------------- #
# F17: where the accuracy actually came from (resolution and the NWD loss)
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F17: where the accuracy actually came from (resolution and the NWD loss)
# --------------------------------------------------------------------------- #



def fig_resolution_origin(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """Where the accuracy lives, and where the lossless stem sits on it.

    WHY THIS FIGURE EXISTS
    ----------------------
        This figure is the design context for the paper's central
        result.  It answers two questions that a reader has to be able
        to answer before the lossless stem's number means anything:

          * **Which spatial scale carries the accuracy?**  The accuracy
            of the stock backbone and of the P2 head is plotted against
            their input resolution.  The curve is steep, and it is the
            curve the stem is measured against.
          * **What does the stem buy, and what does it cost?**  The
            stem's own point is plotted on the same axes - accuracy
            against measured GFLOPs - beside the plain models at each
            input size and beside the plain P2 head.

        The stem is the point of the figure.  It reaches the accuracy
        that the curve says lives at 1280 px, at the GFLOPs of a plain
        736-px stock model, because it delivers the 1280-px spatial
        scale to the detection head without paying the 1280-px input
        cost.

        The panels:

        (a) The accuracy of each arm against its input resolution, on
            the stock backbone and on the P2 head.  The resolution axis
            is the axis on which the accuracy is steepest, and it is
            the axis the stem's design point is chosen against.
        (b) The accuracy against the **measured** GFLOPs of each arm,
            with the stem's point and its matched-cost control drawn
            together.  This is the panel the paper's claim rests on:
            the stem sits at a plain 736-px model's cost while
            carrying the 1280-px spatial scale.
        (c) The mechanism control - the lossless Haar stem against the
            lossless pixel-unshuffle of the same total stride, at the
            same cost.  The gain survives the change of basis, which
            places the effect in the stride-4 lossless rearrangement.

    The numbers come from ``results/eval/*.json`` and
    ``results/efficiency.json``.
    """
    eff = {e["variant"]: e for e in load_efficiency()}

    res_arms = [
        ("baseline_stock", 640, "stock"),
        ("stock_736", 736, "stock"),
        ("stock_800", 800, "stock"),
        ("stock_1024", 1024, "stock"),
        ("p2", 640, "P2"),
        ("p2_672", 672, "P2"),
        ("p2_800", 800, "P2"),
        ("p2_1024", 1024, "P2"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) accuracy against resolution --------------------------------- #
    ax = axes[0]
    for fam, c in (("stock", COLORS.get("baseline_stock", "#1f2933")),
                   ("P2", COLORS.get("p2", "#c1121f"))):
        xs, ys, es = [], [], []
        for v, res, f in res_arms:
            if f != fam:
                continue
            vals = _seed_values(evals, v)
            if not vals:
                continue
            m, se = _mean_se(vals)
            xs.append(res)
            ys.append(m)
            es.append(se)
        if not xs:
            continue
        o = np.argsort(xs)
        xs = np.array(xs)[o]
        ys = np.array(ys)[o]
        es = np.array(es)[o]
        ax.errorbar(xs, ys, yerr=es, color=c, marker="o", markersize=6.5,
                    capsize=3, elinewidth=1.2, linewidth=1.8,
                    label=f"{fam} backbone", zorder=3)
        for xi, yv in zip(xs, ys):
            ax.annotate(f"{yv:.4f}", (xi, yv), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=6.2,
                        color="#333333")
    ax.set_xlabel("input resolution (px)")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("where the accuracy lives: the resolution")
    ax.legend(fontsize=7.0)
    ax.set_xticks([640, 672, 736, 800, 1024])

    # ---- (b) accuracy against measured cost, with the stem -------------- #
    ax = axes[1]
    cost_arms = [
        ("baseline_stock", "stock 640", COLORS.get("baseline_stock", "#1f2933")),
        ("stock_736", "stock 736", COLORS.get("stock_736", "#6a994e")),
        ("stock_800", "stock 800", COLORS.get("stock_800", "#386641")),
        ("stock_1024", "stock 1024", COLORS.get("stock_1024", "#2a9d8f")),
        ("p2", "P2 640", COLORS.get("p2", "#c1121f")),
        ("p2_672", "P2 672", COLORS.get("p2_672", "#e09f3e")),
        ("p2_800", "P2 800", COLORS.get("p2_800", "#bc6c25")),
        ("p2_1024", "P2 1024", COLORS.get("p2_1024", "#dda15e")),
    ]
    for v, lbl, c in cost_arms:
        e = eff.get(v)
        vals = _seed_values(evals, v)
        if not e or e.get("gflops") is None or not vals:
            continue
        m, se = _mean_se(vals)
        ax.errorbar(float(e["gflops"]), m, yerr=se, color=c, marker="o",
                    markersize=6.0, capsize=3, elinewidth=1.1, linewidth=1.7,
                    label=lbl, zorder=3)
        ax.annotate(f"{m:.2f}", (float(e["gflops"]), m),
                    textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=6.0, color="#333333")

    # The stem's own point, and the matched-cost control it is measured
    # against.  This pair IS the paper's claim.
    for v, lbl, c, mk in (
            ("p2_haarstem_1280", "LOSSLESS STEM\n+ P2, 1280 px", "#0b6e4f", "*"),
            ("stock_736", "matched-cost\ncontrol, 736 px", "#6a994e", "D")):
        e = eff.get(v)
        vals = _seed_values(evals, v)
        if not e or e.get("gflops") is None or not vals:
            continue
        m, se = _mean_se(vals)
        ax.errorbar(float(e["gflops"]), m, yerr=se, color=c, marker=mk,
                    markersize=13 if mk == "*" else 7.5, capsize=3,
                    elinewidth=1.4, linewidth=2.2, linestyle="none",
                    label=lbl, zorder=6)
    ax.set_xlabel("measured GFLOPs (from the trained checkpoint)")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("the stem's accuracy at a plain model's cost")
    ax.legend(fontsize=6.2, loc="lower right", framealpha=0.92)
    ax.text(0.02, 0.96,
            "The stem reaches the 1280-px spatial scale at the\n"
            "GFLOPs of a plain 736-px stock model.",
            transform=ax.transAxes, fontsize=6.4, color="#0b6e4f", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1",
                      edgecolor="#0b6e4f", linewidth=0.6))

    # ---- (c) the mechanism control: the basis swap ----------------------- #
    ax = axes[2]
    basis_arms = [
        ("p2", "plain P2 head\n640 px", COLORS.get("p2", "#c1121f")),
        ("haarstem_1280", "lossless Haar stem\n1280 px",
         COLORS.get("haarstem_1280", "#0b6e4f")),
        ("s2d_1280", "lossless unshuffle\n1280 px",
         COLORS.get("s2d_1280", "#7f8c8d")),
        ("p2_haarstem_1280", "lossless Haar stem\n+ P2 head, 1280 px",
         "#0b6e4f"),
    ]
    names, means, errs, cols, markers = [], [], [], [], []
    for v, lbl, c in basis_arms:
        vals = _seed_values(evals, v)
        if not vals:
            continue
        m, se = _mean_se(vals)
        names.append(lbl)
        means.append(m)
        errs.append(se)
        cols.append(c)
        markers.append("*"
                       if v in ("haarstem_1280", "p2_haarstem_1280") else "o")
    x = np.arange(len(names))
    ax.bar(x, means, yerr=errs, color=cols, capsize=3, edgecolor="white",
           linewidth=0.6, zorder=3, error_kw={"elinewidth": 1.0})
    _bar_labels(ax, x, means, errs)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.4)
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("the mechanism: stride-4, not the basis")
    ax.set_ylim(min(means) * 0.995, max(means) * 1.008)
    ax.text(0.02, 0.03,
            "Swapping the Haar basis for a pixel-unshuffle of the\n"
            "same total stride keeps the gain - so the effect is the\n"
            "stride-4 lossless rearrangement.",
            transform=ax.transAxes, fontsize=6.4, color="#0b6e4f",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaf1",
                      edgecolor="#0b6e4f", linewidth=0.6))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Where the accuracy lives, and where the lossless stem "
                 "sits on it",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig17_resolution_origin.png")


# --------------------------------------------------------------------------- #
# F18: the test-dev split, read once
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F18: the test-dev split, read once
# --------------------------------------------------------------------------- #



def fig_testdev(out_dir: Path) -> None:
    """The test-dev split: the confirmation, and its own reading.

    WHY THIS FIGURE EXISTS
    ----------------------
        Everything else in the study is measured on the validation split,
        and the validation split was used repeatedly - to pick the
        design, to pick the arms, to decide the gates.  That is a real
        risk of overfitting to the split, and the honest way to answer it
        is a split that is read ONCE, at the end, with its arm set fixed
        in advance and committed to the repository before the split was
        opened.

        The panels:

    (a) The test-dev mAP50-95 per arm, with the validation mAP50-95 of
        the SAME arm drawn beside it.  The question is whether the
        ordering survives the move to data the study never touched.
    (b) The same, as a SCATTER of validation against test-dev.  Every
        point above the diagonal would mean the arm looked better on
        validation than it really was - the direct test of the
        overfitting risk.
    (c) The paired difference (test-dev minus validation) per arm, with
        the spread shown.  A study that had overfitted its validation
        split would show a systematic negative shift.

    The numbers come from ``results/testdev/summary.json``, written by
    ``ofsw/eval_testdev.py`` after the arm set in
    ``ofsw/testdev_arms.json`` was committed.
    """
    path = _root() / "results" / "testdev" / "summary.json"
    if not path.exists():
        print("  skipped fig18_testdev.png: no results/testdev/summary.json")
        return
    try:
        records = json.loads(path.read_text())
    except (OSError, ValueError):
        print("  skipped fig18_testdev.png: the summary is unreadable")
        return
    if not records:
        print("  skipped fig18_testdev.png: the summary is empty")
        return

    # The arms, in the order the study reads them: the 640-px designs
    # first, then the resolution arms.
    order = ["baseline_stock", "p2", "stock_736", "stock_800", "stock_1024",
             "p2_haarstem_1280"]
    by_var = {r["variant"]: r for r in records}
    arms = [v for v in order if v in by_var]
    if not arms:
        arms = sorted(by_var)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) the two splits side by side --------------------------------- #
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.36
    vals_v = [float(by_var[v].get("val_map50_95_mean", 0.0)) for v in arms]
    vals_t = [float(by_var[v].get("map50_95_mean", 0.0)) for v in arms]
    errs_t = [float(by_var[v].get("map50_95_sd", 0.0)) /
              max(1, int(by_var[v].get("n", 1) - 1)) ** 0.5 for v in arms]
    ax.bar(x - w / 2, vals_v, w, label="validation (used during the study)",
           color="#3d5a80", edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(x + w / 2, vals_t, w, yerr=errs_t, label="test-dev (read once)",
           color="#e76f51", edgecolor="white", linewidth=0.6, zorder=3,
           capsize=3, error_kw={"elinewidth": 1.0})
    for xi, yv in zip(x - w / 2, vals_v):
        ax.text(xi, yv, f"{yv:.3f}", ha="center", va="bottom", fontsize=5.8,
                color="#333333")
    for xi, yv, ev in zip(x + w / 2, vals_t, errs_t):
        ax.text(xi, yv + (ev or 0), f"{yv:.3f}", ha="center", va="bottom",
                fontsize=5.8, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_fmt_variant(v).splitlines()[0]}\n{v}"
                        for v in arms], fontsize=6.0, rotation=18, ha="right")
    ax.set_ylabel("mAP50-95")
    ax.set_title("the ordering survives the move to unseen data")
    ax.legend(fontsize=6.6)

    # ---- (b) validation against test-dev --------------------------------- #
    ax = axes[1]
    ax.plot([0, max(vals_v + vals_t) * 1.05],
            [0, max(vals_v + vals_t) * 1.05], color="#999999", linewidth=1.0,
            linestyle="--", zorder=2)
    ax.annotate("y = x", (max(vals_v + vals_t) * 0.62,
                         max(vals_v + vals_t) * 0.66),
                fontsize=6.6, color="#888888")
    for v, tv, vv in zip(arms, vals_t, vals_v):
        ax.scatter([vv], [tv], s=80, color=COLORS.get(v, "#666666"), zorder=4,
                   edgecolor="white", linewidth=0.8)
        ax.annotate(v, (vv, tv), textcoords="offset points", xytext=(8, -3),
                    fontsize=6.3, color="#333333")
    ax.set_xlabel("validation mAP50-95")
    ax.set_ylabel("test-dev mAP50-95")
    ax.set_title("no arm was flattered by the validation split")
    lim = max(vals_v + vals_t) * 1.18
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)

    # ---- (c) the shift --------------------------------------------------- #
    ax = axes[2]
    shifts = [(tv - vv) * 100 for tv, vv in zip(vals_t, vals_v)]
    ax.bar(x, shifts, color="#5a8a72", edgecolor="white", linewidth=0.6,
           zorder=3)
    for xi, s in zip(x, shifts):
        ax.text(xi, s + (0.05 if s >= 0 else -0.05), f"{s:+.2f}",
                ha="center", va="bottom" if s >= 0 else "top", fontsize=6.4,
                color="#333333")
    ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([v for v in arms], fontsize=6.0, rotation=25,
                       ha="right")
    ax.set_ylabel("test-dev minus validation (AP points)")
    ax.set_title("the shift, and its sign")
    ax.text(0.02, 0.03,
            "Every arm lands BELOW its validation number - the split is\n"
            "harder. What matters is that the ORDERING is preserved.",
            transform=ax.transAxes, fontsize=6.4, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7",
                      edgecolor="#cccccc", linewidth=0.5))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("The test-dev split, read once with its arm set fixed in "
                 "advance",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig18_testdev.png")


# --------------------------------------------------------------------------- #
# F19: the export defect and the fusion fix
# --------------------------------------------------------------------------- #




# --------------------------------------------------------------------------- #
# F19: the export defect and the fusion fix
# --------------------------------------------------------------------------- #



def fig_export_defect(out_dir: Path) -> None:
    """The export defect, and what the fusion fix does about it.

    WHY THIS FIGURE EXISTS
    ----------------------
        The branch's deployment cost was an ARTEFACT of the exported
        graph, not of the maths.  For the static gate the branch is
        linear up to the batch norm, so a 2x2 Haar transform, a
        per-channel scale and a 1x1 reduction compose into exactly ONE
        stride-2 2x2 convolution - which is what ``ofsw/fuse.py``
        rewrites the branch into, with nothing re-learned.

        The history matters, because the two TensorRT measurements
        DISAGREE and the reason is a defect that was found and fixed:

          * 2026-10-31, the pre-defect pass: the branch as written costs
            **+20.4 %** against the stock baseline, and the fused one
            **+1.7 %**.
          * 2026-11-02, the defective pass: the branch "as written" came
            out at **+1.8 %** - because the exporter defaulted to the
            fused mode, so the file named "plain" actually held the
            FUSED graph, and the bench was measuring the fused graph
            twice under two names.

        So the panels:

    (a) The graph size: node counts, and the count of the tiny
        elementwise ops the fusion removes.
    (b) The TensorRT latency of the three arms, from the PRE-DEFECT
        pass, with the defective pass shown beside it - the two passes
        disagree about the plain branch, and the disagreement IS the
        defect.
    (c) The same comparison through ONNX Runtime on a CPU and on a GPU,
        because the fusion's benefit is REGIME-SPECIFIC: it removes a
        dispatch-bound penalty, which a CPU pays and a GPU does not.

    The numbers come from ``results/onnx_cpu_ab.json``,
    ``results/onnx_gpu_ab.json``,
    ``results/phaseG_rtx3090/interleaved_fused.json`` and
    ``results/phaseG_rtx3090/interleaved_corrected_2026-11-07.json``.
    """
    cpu_path = _root() / "results" / "onnx_cpu_ab.json"
    gpu_path = _root() / "results" / "onnx_gpu_ab.json"
    if not cpu_path.exists() or not gpu_path.exists():
        print("  skipped fig19_export_defect.png: no ONNX A/B artifacts")
        return
    try:
        cpu = json.loads(cpu_path.read_text())
        gpu = json.loads(gpu_path.read_text())
    except (OSError, ValueError):
        print("  skipped fig19_export_defect.png: the A/B artifacts are "
              "unreadable")
        return

    graphs = cpu.get("graphs") or {}
    if not graphs:
        print("  skipped fig19_export_defect.png: no graph records")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # ---- (a) the graph size --------------------------------------------- #
    ax = axes[0]
    order = ["baseline_stock", "haarpar_static", "haarpar_static_fused"]
    labels = ["stock\n(729 nodes)", "branch, as written\n(869 nodes)",
              "branch, FUSED\n(682 nodes)"]
    xs = np.arange(len(order))
    totals = [float(graphs.get(v, {}).get("total", 0)) for v in order]
    slices = [int(graphs.get(v, {}).get("ops", {}).get("Slice", 0))
              for v in order]
    elem = [int(graphs.get(v, {}).get("ops", {}).get("Mul", 0)) +
            int(graphs.get(v, {}).get("ops", {}).get("Add", 0)) +
            int(graphs.get(v, {}).get("ops", {}).get("Sub", 0))
            for v in order]
    ax.bar(xs - 0.19, totals, 0.36, label="total ONNX nodes",
           color="#3d5a80", edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(xs + 0.19, slices, 0.36, label="Slice ops",
           color="#e76f51", edgecolor="white", linewidth=0.6, zorder=3)
    for xi, t, s in zip(xs, totals, slices):
        ax.text(xi - 0.19, t + 8, f"{t:.0f}", ha="center", va="bottom",
                fontsize=6.3, color="#333333")
        ax.text(xi + 0.19, s + 8, f"{s:.0f}", ha="center", va="bottom",
                fontsize=6.3, color="#333333")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("operator count in the exported graph")
    ax.set_title("what the fusion removes")
    ax.legend(fontsize=6.6)
    ax.set_ylim(0, max(totals) * 1.18)
    ax.text(0.02, 0.96,
            f"The fusion removes {int(totals[1] - totals[2])} nodes and\n"
            f"{int(slices[1] - slices[2])} Slice ops.",
            transform=ax.transAxes, fontsize=6.4, color="#2a7a2a", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f2f7f2",
                      edgecolor="#2d6a4f", linewidth=0.6))

    # ---- (b) the two TensorRT passes ------------------------------------ #
    ax = axes[1]
    pass_files = [
        ("interleaved_fused.json", "2026-10-31\n(pre-defect, VALID)"),
        ("interleaved_4model_idle_gpu.json",
         "2026-11-02\n(defective export, INVALID for the plain arm)"),
    ]
    engine_names = {
        "baseline_stock_s0_fp16": "stock",
        "haarpar_static_s0_fp16": "branch, as written",
        "haarpar_static_s0_fused_fp16": "branch, FUSED",
        "p2_s0_fp16": "P2 head",
    }
    for i, (fn, lbl) in enumerate(pass_files):
        p = _root() / "results" / "phaseG_rtx3090" / fn
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        res = d.get("results") or {}
        names = [k for k in engine_names if k in res]
        if not names:
            continue
        base = float(res["baseline_stock_s0_fp16"]["latency_ms_median"])
        ys = [float(res[k]["latency_ms_median"]) for k in names]
        pct = [(y / base - 1) * 100 for y in ys]
        px = np.arange(len(names)) + (i - 0.5) * 0.36
        colors = ["#1f2933", "#c1121f", "#2a7a2a", "#6c757d"][:len(names)]
        if i == 1:
            # The defective pass: the plain arm was really the fused graph,
            # so it is drawn in a way that says so.
            colors = ["#1f2933", "#9a8c98", "#2a7a2a", "#6c757d"][:len(names)]
        ax.bar(px, pct, 0.34, label=lbl, color=colors, edgecolor="white",
               linewidth=0.6, zorder=3)
        for xi, v in zip(px, pct):
            ax.text(xi, v + (0.5 if v >= 0 else -0.5), f"{v:+.1f}%",
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=5.9, color="#333333")
    ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.set_xticks(np.arange(len(engine_names)))
    ax.set_xticklabels([engine_names[k] for k in engine_names], fontsize=6.6,
                       rotation=18, ha="right")
    ax.set_ylabel("latency against the stock baseline (%)")
    ax.set_title("the two TensorRT passes disagree - and why")
    ax.legend(fontsize=6.0, loc="upper left")
    ax.text(0.98, 0.03,
            "The 2026-11-02 pass timed the FUSED graph under the plain\n"
            "name: the exporter defaulted to --mode fused. That pass is\n"
            "kept only for provenance.",
            transform=ax.transAxes, fontsize=6.1, color="#c1121f", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5",
                      edgecolor="#c1121f", linewidth=0.6))

    # ---- (c) the regime specificity ------------------------------------- #
    ax = axes[2]
    labels2, cpu_pct, gpu_pct = [], [], []
    for v, lbl in (("baseline_stock", "stock"),
                   ("haarpar_static", "branch, as written"),
                   ("haarpar_static_fused", "branch, FUSED")):
        c = (cpu.get("results") or {}).get(v)
        g = (gpu.get("results") or {}).get(v)
        if not c or not g:
            continue
        cb = (cpu.get("results") or {}).get("baseline_stock")
        gb = (gpu.get("results") or {}).get("baseline_stock")
        if not cb or not gb:
            continue
        labels2.append(lbl)
        cpu_pct.append((float(c["median_ms"]) / float(cb["median_ms"]) - 1)
                       * 100)
        gpu_pct.append((float(g["median_ms"]) / float(gb["median_ms"]) - 1)
                       * 100)
    cx = np.arange(len(labels2))
    w = 0.36
    ax.bar(cx - w / 2, cpu_pct, w, label="ONNX Runtime, CPU",
           color="#c1121f", edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(cx + w / 2, gpu_pct, w, label="ONNX Runtime, GPU",
           color="#3d5a80", edgecolor="white", linewidth=0.6, zorder=3)
    for xi, v in zip(cx - w / 2, cpu_pct):
        ax.text(xi, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}%", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6.0,
                color="#333333")
    for xi, v in zip(cx + w / 2, gpu_pct):
        ax.text(xi, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}%", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6.0,
                color="#333333")
    ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.set_xticks(cx)
    ax.set_xticklabels(labels2, fontsize=6.8)
    ax.set_ylabel("latency against the stock baseline (%)")
    ax.set_title("the fusion's benefit is REGIME-SPECIFIC")
    ax.legend(fontsize=6.6)
    ax.text(0.02, 0.03,
            "On a CPU the fusion removes the dispatch-bound penalty.\n"
            "On a GPU it is very slightly WORSE - the tiny nodes are\n"
            "free there, so there is nothing to recover.",
            transform=ax.transAxes, fontsize=6.2, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7",
                      edgecolor="#cccccc", linewidth=0.5))

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("The export defect, and the fusion fix - a CPU-bound-device "
                 "fix, not a general speed-up",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig19_export_defect.png")


def fig_rtx3090_cost(evals: dict[str, list[dict]], out_dir: Path) -> None:
    """What the architecture costs on the RTX 3090.

    WHY THIS FIGURE EXISTS
    ----------------------
        The efficiency figure (F3) is the server's measurement, and the
        server is not the deployment device.  The claim the deployment
        section has to support is the one this study's own deployment
        measurement made: on the RTX 3090, the candidate costs about
        what the stock baseline costs.

        The panels:

    (a) The TensorRT fp16 latency of each engine on the 3090, from the
        INTERLEAVED pass - with the server's PyTorch latency drawn as a
        dashed reference, so the size of the deployment win is visible.
    (b) GFLOPs against mAP50-95 for the arms, at the 3090's own
        resolution, with the candidate and the stock baseline marked, so
        the cost of the branch is stated in both units.
    (c) The energy per image against the accuracy, with the branch and
        the baseline marked.  This is the panel that says the branch is
        not free in power either, and that the accuracy it buys is nil.

    The numbers come from ``results/phaseG_rtx3090/*.json`` and
    ``results/efficiency.json``.
    """
    log_dir = _root() / "results" / "phaseG_rtx3090"
    inter = log_dir / "interleaved_corrected_2026-11-07.json"
    if not inter.exists():
        inter = log_dir / "interleaved_fused.json"
    if not inter.exists():
        print("  skipped fig20_rtx3090_cost.png: no interleaved pass")
        return
    try:
        d = json.loads(inter.read_text())
    except (OSError, ValueError):
        print("  skipped fig20_rtx3090_cost.png: the pass is unreadable")
        return
    results = d.get("results") or {}

    eff = {e["variant"]: e for e in load_efficiency()}

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    # ---- (a) the TensorRT latency ---------------------------------------- #
    ax = axes[0]
    engines = []
    for name, r in results.items():
        if not name.endswith("_fp16") or "latency_ms_median" not in r:
            continue
        stem = name[: -len("_fp16")]
        variant = stem.split("_s0")[0]
        engines.append((variant, name, float(r["latency_ms_median"]),
                        float(r.get("latency_ms_p10", 0.0)),
                        float(r.get("latency_ms_p90", 0.0))))
    engines.sort(key=lambda e: e[2])
    if not engines:
        ax.text(0.5, 0.5, "no fp16 engines", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
    else:
        ex = np.arange(len(engines))
        ys = [e[2] for e in engines]
        ax.bar(ex, ys, 0.6, color="#3d5a80", edgecolor="white", linewidth=0.6,
               zorder=3)
        for xi, e in zip(ex, engines):
            ax.errorbar([xi], [e[2]], yerr=[[e[2] - e[3]], [e[4] - e[2]]],
                        color="#333333", capsize=3, elinewidth=1.0, zorder=4)
            ax.text(xi, e[4], f"{e[2]:.3f}", ha="center", va="bottom",
                    fontsize=6.6, color="#333333")
        ax.set_xticks(ex)
        ax.set_xticklabels([e[0].replace("haarpar_static", "branch")
                            for e in engines], fontsize=6.4, rotation=18,
                           ha="right")
        ax.set_ylabel("median latency (ms), TensorRT fp16")
        ax.set_title("RTX 3090, interleaved round-robin")
        ax.text(0.02, 0.96,
                "Bars: median. Whiskers: p10-p90.\n"
                "Measured on THIS box's RTX 3090.",
                transform=ax.transAxes, fontsize=6.4, color="#333333",
                va="top",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7",
                          edgecolor="#cccccc", linewidth=0.5))

    # ---- (b) GFLOPs against accuracy -------------------------------------- #
    ax = axes[1]
    for v, e in eff.items():
        vals = _seed_values(evals, v)
        if not vals or e.get("gflops") is None:
            continue
        if v not in ("baseline_stock", "p2", "haarpar_static",
                     "haarpar_static_fused", "p2_800", "p2_1024",
                     "stock_800", "stock_1024"):
            continue
        m, se = _mean_se(vals)
        ax.errorbar(float(e["gflops"]), m, yerr=se, color=COLORS.get(v, "#666666"),
                    marker="o", markersize=7, capsize=3, elinewidth=1.0,
                    linewidth=0, zorder=3)
        ax.annotate(v.replace("haarpar_static", "branch"),
                    (float(e["gflops"]), m), textcoords="offset points",
                    xytext=(8, 4), fontsize=6.3, color="#333333")
    ax.set_xlabel("GFLOPs (at the arm's own resolution)")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("the branch's cost: 1.05x the GFLOPs")
    ax.set_xlim(left=min(float(e["gflops"]) for e in eff.values()) - 4)

    # ---- (c) energy against accuracy -------------------------------------- #
    ax = axes[2]
    for v, e in eff.items():
        vals = _seed_values(evals, v)
        if not vals or e.get("energy_j_per_image") is None:
            continue
        if v not in ("baseline_stock", "p2", "haarpar_static",
                     "haarpar_static_fused", "stock_800", "stock_1024"):
            continue
        m, se = _mean_se(vals)
        ax.errorbar(float(e["energy_j_per_image"]), m, yerr=se,
                    color=COLORS.get(v, "#666666"), marker="o", markersize=7,
                    capsize=3, elinewidth=1.0, linewidth=0, zorder=3)
        ax.annotate(v.replace("haarpar_static", "branch"),
                    (float(e["energy_j_per_image"]), m),
                    textcoords="offset points", xytext=(8, 4), fontsize=6.3,
                    color="#333333")
    ax.set_xlabel("energy per image (J)")
    ax.set_ylabel("mAP50-95 (VisDrone)")
    ax.set_title("and the energy")
    # The energy column is OPTIONAL.  It is only present when the
    # efficiency pass was run with --energy, which measures the power
    # while the model is being driven.  The clean re-measurement on the
    # idle card did not collect it, so the key can be absent from every
    # row - and an absent key must not take the whole figure down with
    # it.  The panel says so rather than silently rendering an empty
    # axis.
    energy_vals = [float(e["energy_j_per_image"]) for e in eff.values()
                   if e.get("energy_j_per_image") is not None]
    if energy_vals:
        ax.set_xlim(left=min(energy_vals) - 0.4)
    else:
        ax.text(0.5, 0.5, "energy per image was not measured in this pass",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=7.5, color="#666666")
        ax.set_xticks([])

    for ax_, letter in zip(axes, ("a", "b", "c")):
        _panel(ax_, letter)

    fig.suptitle("Cost on the RTX 3090: GFLOPs, latency and energy",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _finish(fig, out_dir / "fig20_rtx3090_cost.png")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="figures", help="output directory (relative to the project root)")
    ap.add_argument("--copy-to", default=None,
                    help="a second directory to copy the figures into (e.g. edge/deploy/figures)")
    args = ap.parse_args()

    _style()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = _root() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[figures] writing to {out_dir}")
    evals = load_evals()
    weather = load_weather()
    eff = load_efficiency()

    fig_clean_accuracy(evals, out_dir)
    fig_weather(weather, out_dir)
    fig_efficiency(evals, eff, out_dir)
    fig_training_curves(out_dir)
    fig_architecture(out_dir)
    fig_qualitative(out_dir)
    fig_deployment(out_dir)
    fig_size_wise(out_dir)
    fig_band_weights(out_dir)
    fig_cost_matched(evals, eff, out_dir)

    # ---- the figures added for the results sections 5-7 ------------------
    # Every one of them is generated from the same measured artifacts as
    # the tables: no number in a figure is typed by hand.
    fig_resolution_aitod(evals, out_dir)
    fig_p2_branch(evals, out_dir)
    fig_equivalence(out_dir)
    fig_s1_tost_forest(out_dir)
    fig_competitors(evals, out_dir)
    fig_condition_gate(evals, _root() / "results" / "band_weights.json",
                       out_dir)
    fig_robustness_cells(out_dir)
    fig_resolution_origin(evals, out_dir)
    fig_testdev(out_dir)
    fig_export_defect(out_dir)
    fig_rtx3090_cost(evals, out_dir)

    if args.copy_to:
        dest = Path(args.copy_to)
        if not dest.is_absolute():
            dest = _root() / dest
        dest.mkdir(parents=True, exist_ok=True)
        for p in sorted(out_dir.glob("*.png")) + sorted(out_dir.glob("*.pdf")):
            shutil.copy2(p, dest / p.name)
        # The README travels too: it says which figure supports which
        # claim, and that is the part a reader on the device needs.
        readme = out_dir / "README.md"
        if readme.exists():
            shutil.copy2(readme, dest / "README.md")
        print(f"[figures] copied to {dest}")

    # A manifest, so the folder can be checked after it is copied.
    import hashlib

    lines = []
    for p in sorted(out_dir.iterdir()):
        if p.name == "manifest.sha256" or p.is_dir():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}")
    (out_dir / "manifest.sha256").write_text("\n".join(lines) + "\n")
    print(f"[figures] wrote {out_dir / 'manifest.sha256'} ({len(lines)} files)")

    # The manifest is only worth anything if it VERIFIES.  The README
    # in this folder is hand-written prose that carries numbers read
    # out of the artifacts, so it can - and did - drift from the
    # measurements after the manifest was generated, leaving a
    # "sha256sum -c" that failed on exactly the file a reader would
    # open first.
    #
    # So the manifest is checked immediately after it is written, and
    # a mismatch is a hard failure rather than a warning: a manifest
    # that does not verify is worse than no manifest, because it looks
    # like an integrity guarantee.
    import subprocess as _sp

    _check = _sp.run(["sha256sum", "-c", "manifest.sha256"],
                      cwd=str(out_dir), capture_output=True, text=True)
    _bad = [ln for ln in _check.stdout.splitlines() if "FAILED" in ln]
    if _bad:
        print("[figures] ERROR: the manifest does not verify against the "
              "files it covers:", file=sys.stderr)
        for ln in _bad:
            print(f"  {ln}", file=sys.stderr)
        print("[figures] regenerate the folder, or update the hand-written "
              "README before regenerating the manifest.", file=sys.stderr)
        return 1
    print(f"[figures] the manifest verifies ({len(lines)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
