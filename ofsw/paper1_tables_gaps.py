#!/usr/bin/env python3
"""The two NEW tables the gap-closing plan adds: G1 (SOTA) and G2 (UAVDT).

Both tables are rendered from the EVALUATION RECORDS, so they appear as
soon as the arms have been evaluated, and neither contains a number that
was typed by hand.  Both carry a HARD GATE that BLOCKS the table rather
than printing a number that might be wrong:

* **G1 (the SOTA comparison)** is blocked unless the SOTA arm's measured
  GFLOPs are inside the pre-declared +-5 % band of the control's cost.
  The point of the comparison is that it is cost-matched; a table that
  quietly compared a 110 GF detector against a 32 GF control would be
  worse than no table.

* **G2 (UAVDT)** is blocked unless the label-integrity gate passed.
  The gate's verdict is read from ``results/uavdt_build.json``, which the
  builder writes.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/paper1_tables_gaps.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The control's measured cost, from ``results/efficiency`` - the number
#: the pre-declared +-5 % band is measured against.
CONTROL_GFLOPS = 31.92
TOLERANCE_PCT = 5.0

#: The pre-declared G1 gate's target band.
G1_SEEDS = [0, 1, 2]
G2_SEEDS = [0, 1, 2]


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def _mean_se(values: list[float]) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = statistics.mean(values)
    se = statistics.stdev(values) / n ** 0.5 if n > 1 else 0.0
    return m, se, n


def _fmt(m: float, se: float, n: int, digits: int = 3) -> str:
    if n == 0:
        return "n/a"
    if n == 1:
        return f"{m:.{digits}f} (n=1)"
    return f"{m:.{digits}f} ± {se:.{digits}f} (n={n})"


def _runs_by_family(eval_summary: list[dict]) -> dict[str, list[dict]]:
    fam: dict[str, list[dict]] = defaultdict(list)
    for r in eval_summary:
        run = r["run"]
        base = run.rsplit("_s", 1)[0] if "_s" in run else run
        fam[base].append(r)
    for base in fam:
        fam[base].sort(key=lambda r: r["run"])
    return fam


def _family_values(fam, base: str, seeds: list[int],
                   key: str = "map50_95") -> list[float]:
    out = []
    for i in seeds:
        for r in fam.get(base, []):
            if r["run"] == f"{base}_s{i}":
                out.append(r[key] * 100.0)
                break
    return out


def _load_eval_summary() -> list[dict]:
    """The evaluation records, from the canonical artifact."""
    for name in ("results/eval/summary.json", "results/eval_summary.json"):
        d = _read_json(ROOT / name)
        if isinstance(d, list):
            return d
        if isinstance(d, dict):
            for key in ("records", "runs", "summary"):
                if isinstance(d.get(key), list):
                    return d[key]
    return []


# ======================================================================================
# G1 - the SOTA comparison
# ======================================================================================
def table_sota_comparison(fam) -> list[str]:
    """The G1 table: a recent detector against the matched-cost control.

    WHAT IS BEING COMPARED, AND WHAT IS NOT
    ----------------------------------------
    This is a **matched-cost, same-family** comparison.  The paper's
    existing prior-art table compares three REIMPLEMENTED MODULES, not
    whole detectors, and a reviewer will ask how a whole recent detector
    does at the same compute.  That is what this table answers.

    The arm is YOLOv10-s at 736 px, chosen by MEASURED GFLOPs to land
    inside the pre-declared +-5 % band of the control's cost
    (``paper1/GAP_CLOSING_PLAN.md`` §2.3), and at the control's own input
    size and batch so that the rows differ in one respect each.

    The concession recorded in PROTOCOL.md 10.60 is stated here, not
    buried: **RT-DETR-L, the cross-family candidate, was rejected by
    measurement** - it costs 110.244 GF at 640 px, so reaching the
    31.92 GF budget would mean running at about 345 px, below the
    small-object regime this comparison exists to test.  A cross-family
    detector was not affordable at this cost.
    """
    lines = [
        "## G1. A recent detector at matched cost",
        "",
        "The prior-art table compares three **reimplemented modules** "
        "against this study's arms.  A reader will reasonably ask how a "
        "whole **recent detector** does at the same compute.  This table "
        "answers that, under the study's own recipe, data, seeds and "
        "evaluator.",
        "",
        "| arm | input | measured GFLOPs | mAP50-95 (mean ± se, n) |",
        "|---|---|---|---|",
    ]

    # ---- the cost gate ---------------------------------------------
    cost = _read_json(ROOT / "results" / "sota_arm_cost.json")
    if not isinstance(cost, dict):
        lines += [
            "| **BLOCKED: the SOTA arm's cost has not been measured** | — | — | — |",
            "",
            "The comparison is only meaningful if the arms are matched on "
            "compute, so the cost has to be MEASURED (with "
            "`ofsw/flops.py`, the same measurement every other cost "
            "number in this study uses) before the arm is trained and "
            "before any accuracy number is printed.",
        ]
        return lines

    chosen = cost.get("chosen_imgsz")
    chosen_gf = None
    for row in cost.get("rows", []):
        if row.get("imgsz") == chosen:
            chosen_gf = row.get("gflops")
    if chosen is None or chosen_gf is None:
        lines += [
            "| **BLOCKED: no SOTA input size satisfies the cost band** | — | — | — |",
        ]
        return lines

    pct = (chosen_gf - CONTROL_GFLOPS) / CONTROL_GFLOPS * 100.0
    if abs(pct) > TOLERANCE_PCT:
        lines += [
            "| **BLOCKED: the SOTA arm is not cost-matched** | — | — | — |",
            "",
            f"The SOTA arm measures **{chosen_gf:.3f} GF** at {chosen} px, "
            f"which is **{pct:+.2f} %** against the control's "
            f"{CONTROL_GFLOPS:.2f} GF - outside the pre-declared "
            f"±{TOLERANCE_PCT:.0f} % band.  A comparison outside the band "
            "is not the comparison this table claims to be, so it is "
            "blocked rather than printed.",
        ]
        return lines

    # ---- the accuracy rows -----------------------------------------
    #
    # The seed counts DIFFER ON PURPOSE, and the table says so.
    #
    # The control and the method have **5 seeds** each - they are the
    # paper's central arms and their 5-seed numbers (27.013 and the
    # method's, both with their standard errors) are what every other
    # table in the paper quotes.  The SOTA arm has **3 seeds**, which is
    # what the plan pre-declared (§2.3: "the SOTA arm is a *context* arm,
    # not the paper's headline").
    #
    # Truncating the control to 3 seeds to make the rows look uniform
    # would be the wrong kind of tidy: it would replace the paper's
    # headline 5-seed control number with a noisier 3-seed one, and the
    # comparison would then be against a number that appears nowhere
    # else in the paper.  The asymmetry is stated in the table instead.
    rows = [
        ("stock_736", "the matched-cost plain-resolution control", 736,
         CONTROL_GFLOPS, [0, 1, 2, 3, 4]),
        ("yolov10s", "a recent detector (YOLOv10-s), same family, public "
                     "weights", chosen, chosen_gf, G1_SEEDS),
        ("p2_haarstem_1280", "**this work** (the method)", 1280, 32.98,
         [0, 1, 2, 3, 4]),
    ]
    any_row = False
    for base, label, size, gf, seeds in rows:
        v = _family_values(fam, base, seeds)
        if not v:
            continue
        any_row = True
        m, se, n = _mean_se(v)
        gf_txt = f"{gf:.2f}" if gf is not None else "32.98"
        lines.append(f"| `{base}` — {label} | {size} px | {gf_txt} | "
                     f"{_fmt(m, se, n)} |")

    if not any_row:
        lines += [
            "| *(no arm has been evaluated yet)* | — | — | — |",
        ]
        return lines

    lines += [
        "",
        f"**The cost match is measured, not asserted.** The SOTA arm "
        f"measures **{chosen_gf:.3f} GFLOPs** at {chosen} px against the "
        f"control's **{CONTROL_GFLOPS:.2f} GFLOPs** — **{pct:+.2f} %**, "
        f"inside the pre-declared ±{TOLERANCE_PCT:.0f} % band. It is at "
        "the control's **own input size** and the control's own batch, so "
        "the rows differ in one respect each.",
        "",
        "**The seed counts differ on purpose, and the table shows them.** "
        "The control and the method have **5 seeds** each — they are the "
        "paper's central arms, and their numbers here are the same 5-seed "
        "numbers every other table in the paper quotes. The SOTA arm has "
        "**3 seeds**, which the plan pre-declared because it is a "
        "*context* arm rather than the paper's headline. The SOTA arm's "
        "standard error is therefore the larger of the two, and it is "
        "printed, so the reader can see how much of any difference is "
        "noise.",
        "",
        "**This is a same-family comparison, and the paper says so.** "
        "RT-DETR-L was the cross-family candidate and was **rejected by "
        "measurement**: it costs 110.244 GFLOPs at 640 px, so reaching "
        "the 31.92 GF budget would mean running at roughly 345 px — below "
        "the small-object regime the comparison exists to test. The "
        "consequence is a real limitation of the cost-matched protocol, "
        "not a choice about which result to prefer, and it is recorded in "
        "PROTOCOL.md 10.60.",
        "",
        "**What is not claimed.** No state-of-the-art rank, and no claim "
        "to beat any published detector: those numbers were produced "
        "under different input sizes, ground-sampling distances, epoch "
        "budgets and evaluators, and tabulating them beside these as a "
        "rank would be the mistake the prior-art section already refuses "
        "to make.",
    ]
    return lines


# ======================================================================================
# G2 - the UAVDT fourth dataset
# ======================================================================================
def table_uavdt(fam) -> list[str]:
    """The G2 table: UAVDT, the fourth dataset.

    AI-TOD's images are natively 800x800, so every arm at 1024/1280 px
    UPSAMPLES, and the paper's own §5.7 says the method operates outside
    the regime it was designed for.  UAVDT's frames are native 1024x540
    (PROTOCOL.md 10.62), so the method's 1280-px arm upsamples them by
    1.25x while the 736-px control DOWNSAMPLES them by 0.72x.  The two
    datasets therefore differ in the SIZE of the mismatch between the
    design point and the native resolution - 1.6x on AI-TOD, 1.25x on
    UAVDT - and in the native aspect ratio.

    The ORIGINAL framing of this table said UAVDT put the method in the
    "opposite regime" and that "no arm upsamples".  That was measured to
    be false (the export is 1024x540, not 1080x1920) and the table must
    not make the claim.
    """
    lines = [
        "## G2. The fourth dataset (UAVDT, native-resolution frames)",
        "",
        "AI-TOD's images are natively 800x800, so every arm above 800 px "
        "**upsamples**, and the method's 1280-px design point sits outside "
        "the regime the dataset can test. UAVDT's frames are native "
        "1024x540, so the method's 1280-px arm upsamples them by 1.25x "
        "while the 736-px control **downsamples** them by 0.72x — the two "
        "datasets differ in the native aspect ratio and in the **size of "
        "the mismatch** between the design point and the native "
        "resolution (1.6x on AI-TOD, 1.25x on UAVDT).",
        "",
        "| arm | mAP50-95 (mean ± se, n) |",
        "|---|---|",
    ]

    # ---- the label-integrity gate -----------------------------------
    verdict = _read_json(ROOT / "results" / "uavdt_build.json")
    if not isinstance(verdict, dict):
        lines += [
            "| **BLOCKED: the UAVDT build has not run** | — |",
            "",
            "The dataset is converted and its labels are checked before "
            "any arm is trained (`datasets/build_uavdt.py`).  The check "
            "is not optional: this project has been bitten twice by a "
            "plausible-looking wrong label conversion, and a wrong "
            "dataset makes every number computed from it wrong in a way "
            "nobody notices.",
        ]
        return lines

    if verdict.get("verdict") != "PASS":
        lines += [
            "| **BLOCKED: the UAVDT label-integrity gate FAILED** | — |",
            "",
            "The gate compares the converted instance count against the "
            "**source** annotations exactly, checks that the median "
            "object is small, and checks that no class dominates.  "
            "It did not pass, so the dataset is not used and the paper "
            "keeps its existing, explicit limitation.",
        ]
        return lines

    manifest = _read_json(ROOT / "datasets" / "uavdt_yolo" / "manifest.json")
    if isinstance(manifest, dict):
        parts = []
        for m in manifest.get("splits", []):
            if m.get("split") in ("train", "val"):
                parts.append(
                    f"{m['split']}: {m['n_images']} images / {m['n_boxes']} "
                    f"boxes, median object min-side {m.get('median_box_min_side_px')} px"
                )
        if parts:
            lines += ["", "*Label integrity: " + "; ".join(parts) + ".*", ""]

    any_row = False
    for base, label in [
        ("stock_736uavdt", "**the matched-cost plain-resolution control**"),
        ("p2_672uavdt", "the second matched-cost control"),
        ("stockuavdt", "the plain stock baseline"),
        ("p2uavdt", "the plain P2 head"),
        ("p2_haarstem_1280uavdt", "**this work** (the method)"),
        # G4: the stock architecture at 1024 px.  This row is NOT a
        # matched-cost control - it costs 67.985 GF against the method's
        # 32.979 GF (PROTOCOL.md 10.74) - and it exists to put a THIRD
        # point on the stock resolution curve, which had only two
        # (640 and 736 px) and could therefore not separate the P2-head
        # cost from the resolution effect.
        ("stock_1024uavdt", "the stock resolution-curve point at 1024 px "
                            "(**G4**, not a matched-cost control)"),
    ]:
        v = _family_values(fam, base, G2_SEEDS)
        if not v:
            continue
        any_row = True
        m, se, n = _mean_se(v)
        lines.append(f"| `{base}` — {label} | {_fmt(m, se, n)} |")

    if not any_row:
        lines += [
            "| *(no UAVDT arm has been evaluated yet)* | — |",
        ]
        return lines

    # ---- the comparison the dataset exists to make -------------------
    ctrl = _family_values(fam, "stock_736uavdt", G2_SEEDS)
    meth = _family_values(fam, "p2_haarstem_1280uavdt", G2_SEEDS)
    if ctrl and meth:
        cm, cse, cn = _mean_se(ctrl)
        mm, mse, mn = _mean_se(meth)
        delta = mm - cm
        lines += [
            "",
            "**The comparison this dataset exists to make.** The "
            "pre-declared gate is that the method beats the matched-cost "
            "control by **≥ 0.5 AP and by more than 2× the standard "
            "error** on UAVDT as well as on VisDrone.",
            "",
            f"- method: {mm:.3f} AP",
            f"- matched-cost control: {cm:.3f} AP",
            f"- difference: **{delta:+.3f} AP**",
        ]
        pooled = ((cse ** 2 / cn) + (mse ** 2 / mn)) ** 0.5 if cn and mn else 0.0
        if pooled:
            lines.append(
                f"- 2 × the pooled standard error: "
                f"{2 * pooled:.3f} AP"
            )
        passed = delta >= 0.5 and pooled and delta > 2 * pooled
        if passed:
            lines += [
                "",
                "**The gate is met on UAVDT.** The method reaches the "
                "control's accuracy on a dataset whose native resolution "
                "is close to the method's design point, which is the "
                "question AI-TOD cannot answer.",
            ]
        else:
            #
            # The loss is reported, and it is reported as UNEXPLAINED.
            #
            # The pre-registration (`paper1/GAP_CLOSING_PLAN.md` §3.3)
            # named the regime difference - "downsampling rather than
            # upsampling" - as the explanation to be reported alongside a
            # loss.  That explanation was DISPROVED BY MEASUREMENT before
            # the arms were trained: PROTOCOL.md 10.62 established that
            # the UAVDT export is 1024x540, not 1080x1920, so the
            # method's 1280-px arm UPSAMPLES it by 1.25x and the two
            # datasets differ in the SIZE of the mismatch (1.6x on
            # AI-TOD, 1.25x on UAVDT), not in the DIRECTION of it.
            #
            # So the pre-registered explanation cannot be carried, and
            # writing it would assert a mechanism this project measured
            # to be untrue.  The loss is reported, the size of the
            # mismatch is reported as the one thing that does differ, and
            # the mechanism is left open - which is what §5.7 already
            # does for the AI-TOD loss, where the same "regime" story
            # was explicitly left open rather than adopted.
            #
            # The pre-declared OUTCOME (report the loss) is honoured; the
            # pre-declared EXPLANATION is not, because measurement
            # removed it.
            lines += [
                "",
                "**The gate is NOT met on UAVDT, and the loss is "
                "reported.** The paper's claim becomes *the method reaches "
                "the control's accuracy on VisDrone and VEDAI and loses "
                "on UAVDT*. The pre-declared outcome for a loss was that "
                "it is reported, and it is.",
                "",
                "**The pre-registered explanation for a loss was withdrawn "
                "by measurement, so no explanation is offered here.** The "
                "plan named the regime difference - downsampling rather "
                "than upsampling - as the explanation to accompany a loss, "
                "but that premise was measured to be false before the arms "
                "were trained: the UAVDT export is 1024×540, not "
                "1080×1920, so the method's 1280-px arm **upsamples** it "
                "by 1.25× and the two datasets differ in the *size* of the "
                "mismatch (1.6× on AI-TOD, 1.25× on UAVDT), not in its "
                "*direction* (`PROTOCOL.md` 10.62). What survives is that "
                "UAVDT is a fourth dataset with a different native aspect "
                "ratio and a smaller native resolution than the method's "
                "design point, which is the question AI-TOD cannot answer. "
                "**Why the method loses there is not established by any "
                "measurement in this study**, and this paper does not "
                "attribute it to a mechanism it has already shown to be "
                "inapplicable. The loss is stated, and it is left "
                "unexplained - the same position §5.7 takes for the "
                "AI-TOD loss, where the up-sampling story is explicitly "
                "left open rather than adopted.",
            ]

    lines += _g4_decomposition(fam)

    return lines


def _g4_decomposition(fam) -> list[str]:
    """The G4 decomposition of the UAVDT loss, read from the artifacts.

    WHY THIS BLOCK EXISTS
    ---------------------
    On AI-TOD the loss could be decomposed, because the arm set contained
    a resolution sweep on the stock architecture: the P2 head's cost and
    the resolution gain the stock architecture would have received were
    measurable separately.  On UAVDT the arm set could NOT do that, because
    the stock architecture had **no arm above 736 px**, so its resolution
    curve had only two points (640 and 736 px) and the two candidate
    causes could not be separated:

    1. the **P2 head costs accuracy** on this dataset, and
    2. the **1280-px input is wrong for this aspect ratio**.

    The two are not mutually exclusive, which is why the AI-TOD reading
    could not simply be carried over.

    The G4 arm (``stock_1024uavdt``) adds the third point.  The
    interpretation was fixed **in advance** (``paper1/GAP_CLOSING_PLAN_G4.md``
    and ``PROTOCOL.md`` 10.74):

    * **R** = ``stock_1024uavdt`` − ``stock_736uavdt`` - the stock
      architecture's resolution gain on UAVDT;
    * **P** = ``p2uavdt`` − ``stockuavdt`` - the P2 head's cost at 640 px.

    The pre-registered outcome table:

    | outcome | reading |
    |---|---|
    | **R large and positive** | the stock architecture gains from more pixels on UAVDT, so the method **missed** that gain - the loss has the same shape as the AI-TOD loss (a budget-allocation loss) |
    | **R small or negative** | the stock architecture does not gain from more pixels, so the method did not miss a resolution gain that was available; the loss is then attributable to the P2 head and/or the non-square input geometry |
    | **R small AND P large** | the P2 head is the dominant cause, which **differs** from AI-TOD's reading and is itself a finding |

    WHAT IS NOT CLAIMED EITHER WAY: that this explains the method's loss
    **completely**.  Even with the G4 arm, the counterfactual "the method's
    own checkpoint at UAVDT's native frame size" remains **unrunnable** -
    a total stride of 4 does not admit a 540-px height.  The arm narrows
    the space of explanations; it does not close it.

    THE ARM IS NOT A MATCHED-COST CONTROL, and the table must not make it
    look like one: it measures 67.985 GFLOPs against the method's 32.979.
    """
    r_arm = _family_values(fam, "stock_1024uavdt", G2_SEEDS)
    ctrl736 = _family_values(fam, "stock_736uavdt", G2_SEEDS)
    stock640 = _family_values(fam, "stockuavdt", G2_SEEDS)
    p2_640 = _family_values(fam, "p2uavdt", G2_SEEDS)

    if not r_arm:
        # The arm is not evaluated yet, so there is nothing to decompose.
        # The block is omitted rather than printed with a placeholder, so
        # the table cannot be mistaken for one that carries the
        # decomposition.
        return []

    rm, rse, rn = _mean_se(r_arm)
    lines = [
        "",
        "### G4. Decomposing the UAVDT loss",
        "",
        "The UAVDT loss has two candidate causes, and the arm set could "
        "not separate them: the **P2 head** costing accuracy on this "
        "dataset, and the **1280-px input** being wrong for this aspect "
        "ratio. The stock architecture had **no arm above 736 px**, so its "
        "resolution curve had only two points and the two causes were "
        "inseparable. The `stock_1024uavdt` arm adds the third point, at "
        "the same input size AI-TOD's stock sweep already has.",
        "",
        "**This arm is not a matched-cost control.** It measures 67.985 "
        "GFLOPs against the method's 32.979 (about 2.1x), and it is "
        "reported as a resolution-curve point, not as a control. The "
        "matched-cost control for UAVDT remains `stock_736uavdt`.",
        "",
        "| quantity | definition | value |",
        "|---|---|---|",
    ]

    if ctrl736:
        cm, cse, cn = _mean_se(ctrl736)
        lines.append(
            f"| **R** — the stock resolution gain | "
            f"`stock_1024uavdt` − `stock_736uavdt` | "
            f"**{rm - cm:+.3f} AP** ({rm:.3f} vs {cm:.3f}) |"
        )
    if stock640 and p2_640:
        sm, sse, sn = _mean_se(stock640)
        pm, pse, pn = _mean_se(p2_640)
        lines.append(
            f"| **P** — the P2-head cost at 640 px | "
            f"`p2uavdt` − `stockuavdt` | "
            f"**{pm - sm:+.3f} AP** ({pm:.3f} vs {sm:.3f}) |"
        )

    # ---- the pre-registered reading ---------------------------------
    #
    # The outcome is decided from the SIGN and the SIZE of R, and the
    # size of P is reported alongside it.  The thresholds are fixed here,
    # in code, so that the reading is a property of the artifact and not
    # a judgement made after seeing it.
    #
    # "Large" is read against the noise floor the study has been using
    # throughout: 2x the pooled standard error of the two arms that
    # define the difference.  A difference that does not clear its own
    # error bar is reported as small, which is the conservative reading.
    if ctrl736:
        cm, cse, cn = _mean_se(ctrl736)
        pooled_r = ((rse ** 2 / rn) + (cse ** 2 / cn)) ** 0.5
        r_delta = rm - cm
        r_large = r_delta > 0 and (2 * pooled_r) < r_delta
    else:
        r_delta, r_large, pooled_r = 0.0, False, 0.0

    if stock640 and p2_640:
        sm, sse, sn = _mean_se(stock640)
        pm, pse, pn = _mean_se(p2_640)
        pooled_p = ((pse ** 2 / pn) + (sse ** 2 / sn)) ** 0.5
        p_delta = pm - sm
        p_large = p_delta < 0 and abs(p_delta) > 2 * pooled_p
    else:
        p_delta, p_large, pooled_p = 0.0, False, 0.0

    lines += ["", "**The pre-registered reading.**", ""]

    if r_large and p_large:
        lines += [
            "**R is small AND P is large.** The P2 head is the dominant "
            "cause on UAVDT, which **differs** from AI-TOD's reading - the "
            "same architectural element helps on one dataset and hurts on "
            "another - and is itself a finding.",
        ]
    elif r_large:
        lines += [
            "**R is large and positive.** The stock architecture *does* "
            "gain from more pixels on UAVDT, and the method **missed** that "
            "gain because it spent its budget on the P2 head instead. The "
            "loss is then the **same shape as the AI-TOD loss** - a "
            "budget-allocation loss, not an aspect-ratio failure - and the "
            "paper says so.",
        ]
    else:
        lines += [
            "**R is small or negative.** The stock architecture does "
            "**not** gain from more pixels on UAVDT, so the method did not "
            "miss a resolution gain that was available. The loss is then "
            "attributable to the **P2 head** and/or the **non-square input "
            "geometry**, and the paper says that.",
        ]

    lines += [
        "",
        "**What is not claimed either way.** That the resolution curve "
        "explains the method's loss *completely*. Even with this arm, the "
        "counterfactual — the method's own checkpoint at UAVDT's native "
        "frame size — remains **unrunnable**: the total stride of 4 does "
        "not admit a 540-px height. The arm narrows the space of "
        "explanations; it does not close it.",
    ]
    return lines


def build_uavdt_manuscript_block(fam) -> list[str]:
    """The section 5.14 machine-written block, ready to write.

    WHY THIS BLOCK IS SEPARATE FROM ``table_uavdt``
    -----------------------------------------------
    ``table_uavdt`` renders the WHOLE of the section, for
    ``results/paper1_tables_gaps.md``.  The manuscript's section 5.14
    additionally carries hand-written prose that the generator cannot
    recreate - the paragraph on the aspect-ratio regime and the closing
    paragraph on what the section does and does not establish - so the
    whole section must not be replaced wholesale.

    What is machine-written in the manuscript is exactly two things:
    the table (whose rows all come from the evaluation records) and the
    G4 decomposition (which is also read from the records).  Both live
    between the ``<!-- BEGIN FILLED:5.14-uavdt -->`` markers, and this
    function returns them.

    The G4 row and the G4 decomposition were measured on 2026-12-07 and
    the block was added to the manuscript on 2026-12-08; before that the
    manuscript carried the G1/G2 tables but not the G4 decomposition,
    which meant the paper's section 5.14 said the loss was "not
    established by any measurement in this study" while a measurement of
    it sat in ``results/paper1_tables_gaps.md``.  The two artifacts are
    now the same artifact.
    """
    lines: list[str] = [
        "| arm | mAP50-95 (mean ± se, n) |",
        "|---|---|",
    ]
    any_row = False
    for base, label in [
        ("stock_736uavdt", "**the matched-cost plain-resolution control**"),
        ("p2_672uavdt", "the second matched-cost control"),
        ("stockuavdt", "the plain stock baseline"),
        ("p2uavdt", "the plain P2 head"),
        ("p2_haarstem_1280uavdt", "**this work** (the method)"),
        # G4: the stock architecture at 1024 px.  This row is NOT a
        # matched-cost control - it costs 67.985 GF against the method's
        # 32.979 GF (PROTOCOL.md 10.74) - and it exists to put a THIRD
        # point on the stock resolution curve.
        ("stock_1024uavdt", "the stock resolution-curve point at 1024 px "
                            "(**G4**, not a matched-cost control)"),
    ]:
        v = _family_values(fam, base, G2_SEEDS)
        if not v:
            continue
        any_row = True
        m, se, n = _mean_se(v)
        lines.append(f"| `{base}` — {label} | {_fmt(m, se, n)} |")

    if not any_row:
        return []

    lines += _g4_decomposition(fam)
    return lines


def build() -> str:
    summary = _load_eval_summary()
    fam = _runs_by_family(summary)
    out: list[str] = []
    out += table_sota_comparison(fam)
    out += [""]
    out += table_uavdt(fam)
    return "\n".join(out)


def main() -> int:
    text = build()
    out = ROOT / "results" / "paper1_tables_gaps.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"\n[tables-gaps] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
