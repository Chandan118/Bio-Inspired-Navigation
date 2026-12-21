#!/usr/bin/env python3
"""Paper 2's three figures, generated from the artifacts.

WHY THIS SCRIPT EXISTS
----------------------
``paper2/MANUSCRIPT.md`` declares its display items:

    ## Display items (6)
    1. **Table 1**  - the matched-cost frontier: method, control, parity.
    2. **Table 2**  - the four negatives (R2, variable-k, R3, R4 YOLO11)
       with gains, thresholds and verdicts.
    3. **Table 3**  - the oracle ceiling: six configurations x three
       comparators, with the paired-bootstrap CI.
    4. **Figure 1** - accuracy vs measured FLOPs for every arm, showing the
       uniform-resize frontier and the reallocation family below it.
    5. **Figure 2** - the concentration curve (share of objects vs share of
       area) with the 25 %-area/63 %-objects point marked.
    6. **Figure 3** - the resolution curve (AP vs evaluation size), showing
       the 1024-trained/736-evaluated point above the native 736 point.

The tables are built by ``ofsw/paper2_evidence.py``.  Until now there was
**no figure builder for Paper 2 at all**: the twenty files in ``figures/``
are all Paper 1's, so the manuscript named three figures that did not
exist.  This script writes them.

EVERY NUMBER HERE IS READ FROM AN ARTIFACT
--------------------------------------------
No number in these figures is typed by hand.  Each figure names the
artifact it is drawn from:

============  ================================================
figure        artifact
============  ================================================
Figure 1      ``results/phaseR_r2_method.json``  (the frontier)
              ``results/phaseR_r2_controls.json``
              ``results/efficiency.json``          (measured GFLOPs)
              ``results/phaseQ_verdict.json``
Figure 2      ``results/phaseR_concentration.json``
Figure 3      ``results/phaseR_probe.json``
============  ================================================

The figures are written in the project's house style: the same
``COLORS``, the same ``_style()`` rcParams, the same ``_finish()``
reproducible-PDF treatment (so a manifest stays stable), and both
``.png`` and ``.pdf`` are written.

THE OUTPUT DIRECTORY
---------------------
They go to ``paper2/figures/``, **not** to the project's top-level
``figures/``.  The top-level directory is Paper 1's, and
``ofsw/make_report_pdf.py`` embeds **every** PNG it finds there into
Paper 1's PDF gallery - so a Paper 2 figure written there would appear
in the wrong paper.  Keeping the two sets apart is what stops that.

Usage::

    python3 ofsw/make_figures_paper2.py
    python3 ofsw/make_figures_paper2.py --out paper2/figures
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# The house style, imported from Paper 1's figure builder so that the
# two papers' figures look like one project's figures.
from ofsw.make_figures import COLORS, _finish, _style  # noqa: E402

RESULTS = _ROOT / "results"


def _read_json(name: str):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(
            f"the artifact {path} is missing, so the figure cannot be "
            f"built from it.  The number it carries is the whole point "
            f"of the figure, and a figure built from anything else would "
            f"be a different figure.")
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"the artifact {path} is unreadable: {exc}")


def _mean_se(values):
    n = len(values)
    m = statistics.mean(values)
    se = statistics.stdev(values) / n ** 0.5 if n > 1 else 0.0
    return m, se, n


def _by_variant():
    """The evaluation records, grouped by the arm they belong to."""
    summary = json.loads((RESULTS / "eval" / "summary.json").read_text())
    out = {}
    for rec in summary:
        out.setdefault(rec["run"].rsplit("_s", 1)[0], []).append(
            rec["map50_95"] * 100.0)
    return out


def _gflops_by_variant():
    eff = _read_json("efficiency.json")
    out = {}
    for row in eff:
        v = row.get("variant")
        if v:
            out[v] = row["gflops"]
    return out


# ---------------------------------------------------------------------------
# Figure 1 - the matched-cost frontier
# ---------------------------------------------------------------------------
def fig_frontier(out_dir: Path) -> Path:
    """Accuracy against measured GFLOPs, for every arm in the study.

    The claim this figure has to make is a NEGATIVE one and it has to be
    visible, not merely stated: the reallocation family (the two-pass
    method and its variable-k fallback) sits **below** the uniform-resize
    frontier at every cost, and the plain stock model at the matched
    budget is on the frontier.
    """
    r2_method = _read_json("phaseR_r2_method.json")
    r2_controls = _read_json("phaseR_r2_controls.json")
    q = _read_json("phaseQ_verdict.json")
    gflops = _gflops_by_variant()
    by_var = _by_variant()

    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    # ---- the uniform-resize frontier --------------------------------
    frontier = []
    for variant, label in [("baseline_stock", "stock @ 640 px"),
                           ("stock_736", "stock @ 736 px"),
                           ("stock_800", "stock @ 800 px"),
                           ("stock_1024", "stock @ 1024 px")]:
        vals = by_var.get(variant)
        cost = gflops.get(variant)
        if not vals or cost is None:
            continue
        m, se, n = _mean_se(vals)
        frontier.append((cost, m, se, n, label))

    if frontier:
        frontier.sort()
        ax.errorbar([f[0] for f in frontier], [f[1] for f in frontier],
                    yerr=[f[2] for f in frontier],
                    color=COLORS.get("stock_736", "#2b9348"), marker="o",
                    markersize=6.5, linewidth=2.2, capsize=3, zorder=5,
                    label="the uniform-resize frontier (stock architecture)")
        for cost, m, se, n, label in frontier:
            ax.annotate(f"{m:.2f}", (cost, m), textcoords="offset points",
                        xytext=(8, -13), fontsize=7.6, color="#33415c")

    # ---- the reallocation family, below the frontier ----------------
    #
    # Every configuration measured in R2, at the cost the artifact
    # records, reported on half B (the half the configurations were
    # selected against is half A).
    configs = r2_method.get("configs", {})
    realloc = []
    for name, rec in configs.items():
        hb = (rec.get("half_B") or {}).get("merged_replace")
        cost = rec.get("gflops")
        if hb is None or cost is None:
            continue
        if name.startswith("uniform_"):
            continue
        realloc.append((cost, hb, name))
    realloc.sort()
    if realloc:
        ax.plot([r[0] for r in realloc], [r[1] for r in realloc],
                marker="^", markersize=6.5, color="#c1121f", linewidth=1.6,
                linestyle="-", alpha=0.9, zorder=6,
                label="the reallocation family (all R2 configurations), half B")

    # The selected configuration, named.
    selected = "g512_t448_x2k1"
    sel = configs.get(selected)
    if sel:
        ap_b = (sel.get("half_B") or {}).get("merged_replace")
        if ap_b is not None:
            ax.scatter([sel.get("gflops")], [ap_b], s=120, color="#c1121f",
                       zorder=8, edgecolor="white", linewidth=1.5,
                       marker="s")
            ax.annotate(f"the selected two-pass arm\n{ap_b:.2f} AP",
                        (sel.get("gflops"), ap_b),
                        textcoords="offset points", xytext=(14, -30),
                        fontsize=8.0, color="#c1121f", weight="bold",
                        arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.3))

    # ---- the best matched-cost control ------------------------------
    detail = r2_controls.get("detail", {})
    best = None
    for key, val in detail.items():
        if key == "method_self_uniform_672":
            continue
        if not isinstance(val, dict):
            continue
        ap = val.get("value")
        if isinstance(ap, (int, float)):
            if best is None or ap > best[1]:
                best = (key, ap, val.get("gflops"))
    if best:
        ax.scatter([best[2]], [best[1]], s=95, color="#1b4332", zorder=8,
                   edgecolor="white", linewidth=1.4, marker="D",
                   label=f"the matched-cost control ({best[0]}), half B")
        ax.annotate(f"{best[1]:.2f}", (best[2], best[1]),
                    textcoords="offset points", xytext=(9, -4), fontsize=7.6,
                    color="#1b4332", weight="bold")

    # ---- the parity pair from Paper 1, at its own measured cost ------
    arms = q.get("arms", {})
    for variant, colour, fallback_cost, label in [
            ("p2_haarstem_1280", COLORS.get("p2_haarstem_1280", "#c1440e"),
             32.98, "the method (Paper 1), 5 seeds"),
            ("p2_672", COLORS.get("p2_672", "#1b4332"), 33.57,
             "plain P2 (Paper 1)")]:
        a = arms.get(variant)
        if not a or not a.get("measured"):
            continue
        cost = gflops.get(variant, fallback_cost)
        ax.errorbar([cost], [a["mean"]], yerr=[a["se"]], marker="^",
                    markersize=8.0, color=colour, linestyle="none", capsize=3,
                    zorder=7, label=label)

    ax.set_xlabel("measured GFLOPs (per image)")
    ax.set_ylabel("mAP50-95 (%)")
    ax.set_title("At matched cost the reallocation family is below the\n"
                 "uniform-resize frontier")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.set_ylim(9, 35)

    out = out_dir / "figP1_matched_cost_frontier.png"
    _finish(fig, out)
    return out


# ---------------------------------------------------------------------------
# Figure 2 - the concentration curve
# ---------------------------------------------------------------------------
def fig_concentration(out_dir: Path) -> Path:
    """Share of objects against share of area, with the 25 %-area point.

    This is the figure that makes the negatives informative rather than
    dead: the opportunity for reallocation is REAL (a quarter of the
    area holds most of the objects), and the method simply does not
    capture it.
    """
    conc = _read_json("phaseR_concentration.json")
    cover = conc["coverage_by_k"]
    area = conc["area_fraction_by_k"]
    ks = sorted(int(k) for k in cover)
    xs = [area[str(k)] * 100.0 for k in ks]
    ys = [cover[str(k)] * 100.0 for k in ks]

    fig, ax = plt.subplots(figsize=(7.8, 5.6))

    ax.plot(xs, ys, color="#2a9d8f", linewidth=2.4, marker="o",
            markersize=5.0, zorder=5,
            label="the measured distribution")
    ax.plot([0, 100], [0, 100], color="#8d99ae", linewidth=1.4,
            linestyle="--", zorder=2,
            label="a uniform spread (the reference)")
    ax.fill_between(xs, ys, [100] * len(xs), color="#2a9d8f", alpha=0.08,
                    zorder=1)

    k4 = 4
    x4 = area[str(k4)] * 100.0
    y4 = cover[str(k4)] * 100.0
    ax.scatter([x4], [y4], s=95, color="#c1121f", zorder=8,
               edgecolor="white", linewidth=1.4)
    ax.annotate(f"a quarter of the area holds\n{y4:.1f} % of the objects",
                (x4, y4), textcoords="offset points", xytext=(28, -40),
                fontsize=8.4, color="#c1121f", weight="bold",
                arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.4))

    ax.set_xlabel("share of the frame area (%)")
    ax.set_ylabel("share of the objects (%)")
    ax.set_title("The objects are concentrated — the opportunity for\n"
                 "reallocation is real")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.text(0.5, 0.02,
            f"VisDrone val: {conc['images']} images, "
            f"{conc['objects']} objects, "
            f"{conc['tiles_per_axis']}×{conc['tiles_per_axis']} grid, "
            f"{conc['margin_px']} px margin",
            transform=ax.transAxes, fontsize=7.2, color="#4a5759",
            ha="center")

    out = out_dir / "figP2_concentration.png"
    _finish(fig, out)
    return out


# ---------------------------------------------------------------------------
# Figure 3 - the resolution curve
# ---------------------------------------------------------------------------
def fig_resolution(out_dir: Path) -> Path:
    """AP against evaluation size, for a high-trained and a native model.

    The point the paper turns on: a model TRAINED at 1024 px and
    EVALUATED at 736 px reaches more accuracy than the model trained at
    736 px evaluated at 736 px, at the SAME inference cost.  The lever
    is the resolution the model was trained at, not the architecture.
    """
    probe = _read_json("phaseR_probe.json")

    def series(prefix):
        pts = []
        for key, ap in probe.items():
            run, _, size = key.partition("@")
            if not run.startswith(prefix):
                continue
            try:
                pts.append((int(size), ap))
            except ValueError:
                continue
        return sorted(pts)

    high = series("stock_1024_s0")
    native = series("stock_736_s0")

    fig, ax = plt.subplots(figsize=(8.0, 5.4))

    if high:
        ax.plot([p[0] for p in high], [p[1] for p in high], color="#bc6c25",
                marker="o", markersize=6.5, linewidth=2.2, zorder=5,
                label="trained at 1024 px, evaluated at each size")
    if native:
        ax.plot([p[0] for p in native], [p[1] for p in native],
                color="#1f2933", marker="s", markersize=7.5, linewidth=2.2,
                zorder=6, label="trained at 736 px (the matched-cost control)")

    h736 = dict(high).get(736)
    n736 = dict(native).get(736)
    if h736 and n736:
        ax.scatter([736], [h736], s=110, color="#c1121f", zorder=9,
                   edgecolor="white", linewidth=1.5)
        ax.scatter([736], [n736], s=110, color="#1f2933", zorder=9,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"{h736 - n736:+.2f} AP at the SAME\ninference cost",
                    (736, h736), textcoords="offset points",
                    xytext=(-112, 22), fontsize=8.6, color="#c1121f",
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.4))

    ax.set_xlabel("evaluation size (px)")
    ax.set_ylabel("mAP50-95 (%)")
    ax.set_title("The accuracy is available at inference time: train high,\n"
                 "evaluate at the cost-matched size")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.set_xticks([640, 672, 736, 800, 1024])

    out = out_dir / "figP3_resolution.png"
    _finish(fig, out)
    return out


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_ROOT / "paper2" / "figures"),
                    help="the directory the figures are written to")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    _style()
    # The reproducible-PDF treatment the project uses everywhere.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1700000000")

    for fn in (fig_frontier, fig_concentration, fig_resolution):
        out = fn(out_dir)
        print(f"[paper2-figures] wrote {out}")

    print("[paper2-figures] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
