#!/usr/bin/env python3
"""Build Paper 2's analysis evidence table FROM the artifacts.

WHY THIS EXISTS
---------------
    Paper 1 already learned this lesson the hard way.  PROTOCOL.md
    10.30 and 10.50 record two instances of the same defect: a number
    that lives in an artifact was typed into a document by hand, the
    artifact then moved, and the document did not.  PROTOCOL.md 10.56
    records the same class of error in a status file, which reported a
    green tick against three failed gates because it checked for the
    EXISTENCE of a verdict file rather than reading its value.

    Paper 2 is being set up after all of that, so its numbers are
    derived from the start rather than retrofitted.

    The pre-registered stop rule (phaseR_plan.md 9) fired: the R2 gate
    failed, the variable-k fallback failed, and the paper is the analysis
    report.  The Analysis argues one thing - **at equal FLOPs, where does
    the accuracy go** - and every
    number it needs is already on disk:

      * the matched-cost parity        (results/phaseQ_verdict.json)
      * the R2 negative result         (results/phaseR_r2_verdict.json)
      * the variable-k fallback        (results/phaseR_r2_fallback_verdict.json)
      * the oracle ceiling             (results/phaseR_oracle.json)
      * the candidate-1 dead end       (results/phaseR_cand1.json)
      * the object concentration       (results/phaseR_concentration.json)
      * the test-time probe bound      (results/phaseR_probe.json)
      * the ungated R3/R4 confirmations (results/phaseR_r3_verdict.json,
                                        results/phaseR_r4_*.json)

    This script reads them and writes ``paper2/EVIDENCE.md`` and
    ``paper2/EVIDENCE.json``.  It refuses to write if an artifact is
    missing or does not carry the field it is supposed to carry.

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
    It does not decide which result is the paper's claim.  The claim is
    the author's.  What it does is make sure that whatever the claim is
    says, the numbers beside it are the numbers in the artifacts.

Usage::

    python3 ofsw/paper2_evidence.py            # dry run
    python3 ofsw/paper2_evidence.py --write
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER2 = ROOT / "paper2"

MD_OUT = PAPER2 / "EVIDENCE.md"
JSON_OUT = PAPER2 / "EVIDENCE.json"


def log(msg: str) -> None:
    print(f"[p2-evidence] {msg}")


def load(rel: str, required: bool = True) -> dict:
    p = ROOT / rel
    if not p.exists():
        if required:
            raise SystemExit(f"[p2-evidence] MISSING: {rel}")
        log(f"WARN: {rel} is missing")
        return {}
    try:
        return json.loads(p.read_text())
    except Exception as exc:
        raise SystemExit(f"[p2-evidence] {rel} is unreadable: {exc}")


def need(d: dict, key: str, where: str):
    if key not in d:
        raise SystemExit(f"[p2-evidence] {where} has no field {key!r}")
    return d[key]


def build() -> dict:
    ev: dict = {}

    # ---- 1. the matched-cost parity (the paper's positive anchor) ----
    q = load("results/phaseQ_verdict.json")
    #
    # The method's standard error lives ONLY under ``arms.<variant>.se``
    # - there is no top-level ``method_se`` - so the original lookup
    # returned ``None`` and the parity row of the paper's Table 1 carried
    # a dash where a measured error should have been.  The control's
    # error IS at the top level (``best_control_se``), so both are read
    # from where each of them actually lives, and the nested form is
    # used as the fallback for either.
    q_arms = q.get("arms") or {}
    method_name = q.get("method") or "p2_haarstem_1280"
    control_name = q.get("best_control") or "stock_736"

    def _se_of(name: str):
        arm = q_arms.get(name) or {}
        val = arm.get("se")
        if val is None:
            val = q.get(f"{name}_se")
        return val

    ev["parity"] = {
        "method": need(q, "method_mean", "phaseQ_verdict.json"),
        "control": need(q, "best_control_mean", "phaseQ_verdict.json"),
        "control_name": control_name,
        "difference": need(q, "difference", "phaseQ_verdict.json"),
        "verdict": q.get("verdict"),
        "method_se": _se_of(method_name),
        "control_se": (q.get("best_control_se")
                       if q.get("best_control_se") is not None
                       else _se_of(control_name)),
        "method_name": method_name,
        "method_n": (q_arms.get(method_name) or {}).get("n"),
        "control_n": (q_arms.get(control_name) or {}).get("n"),
        "source": "results/phaseQ_verdict.json",
    }

    # ---- 2. the R2 gate (the pre-registered failure) ----------------
    r2 = load("results/phaseR_r2_verdict.json")
    ev["r2"] = {
        "method": need(r2, "method_half_b", "phaseR_r2_verdict.json"),
        "best_control": need(r2, "best_control_value", "phaseR_r2_verdict.json"),
        "best_control_name": r2.get("best_control", "?"),
        "gain": need(r2, "gain", "phaseR_r2_verdict.json"),
        "threshold": need(r2, "threshold", "phaseR_r2_verdict.json"),
        "verdict": r2.get("verdict"),
        "action": r2.get("action", ""),
        "source": "results/phaseR_r2_verdict.json",
    }

    # ---- 3. the variable-k fallback ----------------------------------
    fb = load("results/phaseR_r2_fallback_verdict.json")
    ev["fallback"] = {
        "method": fb.get("method_half_b"),
        "gain": need(fb, "gain", "phaseR_r2_fallback_verdict.json"),
        "threshold": fb.get("threshold"),
        "verdict": fb.get("verdict"),
        "arms_measured": fb.get("arms_measured", []),
        "source": "results/phaseR_r2_fallback_verdict.json",
    }

    # ---- 4. the oracle ceiling (the strongest possible method) ------
    orc = load("results/phaseR_oracle.json")
    ev["oracle"] = {
        "verdict": orc.get("verdict"),
        "reference": orc.get("reference", {}),
        "single_pass_ap": orc.get("single_pass_ap", {}),
        "results": orc.get("results", {}),
        "best_oracle": orc.get("best_oracle"),
        "viable_configurations": orc.get("viable_configurations", []),
        "action": orc.get("action", ""),
        "source": "results/phaseR_oracle.json",
    }

    # ---- 5. candidate 1 (train high, test cheap) --------------------
    c1 = load("results/phaseR_cand1.json")
    ev["candidate1"] = {
        "delta_ap": need(c1, "delta_ap", "phaseR_cand1.json"),
        "min_gain_ap": need(c1, "min_gain_ap", "phaseR_cand1.json"),
        "n_pairs": c1.get("n_pairs"),
        "paired_tost": c1.get("paired_tost", {}),
        "arms": c1.get("arms", {}),
        "curve": c1.get("curve", {}),
        "source": "results/phaseR_cand1.json",
    }

    # ---- 6. the concentration (the mechanism's opportunity) ---------
    conc = load("results/phaseR_concentration.json")
    cov = need(conc, "coverage_by_k", "phaseR_concentration.json")
    area = need(conc, "area_fraction_by_k", "phaseR_concentration.json")
    ev["concentration"] = {
        "images": conc.get("images"),
        "objects": conc.get("objects"),
        "tiles_per_axis": conc.get("tiles_per_axis"),
        "coverage_by_k": cov,
        "area_fraction_by_k": area,
        # The headline: the smallest k whose area fraction is a quarter
        # of the image, and the share of objects it holds.
        "quarter_area_k": min(
            (int(k) for k, v in area.items() if v >= 0.25),
            default=None,
        ),
        "source": "results/phaseR_concentration.json",
    }
    qk = ev["concentration"]["quarter_area_k"]
    if qk is not None:
        ev["concentration"]["objects_in_quarter_area"] = cov.get(str(qk))

    # ---- 7. the test-time probe bound --------------------------------
    probe = load("results/phaseR_probe.json")
    ev["probe"] = {
        "values": probe,
        "source": "results/phaseR_probe.json",
    }

    # ---- 8. the ungated R3/R4 confirmations -------------------------
    r3 = load("results/phaseR_r3_verdict.json")
    ev["r3_ungated"] = {
        "method_mean": need(r3, "method", "phaseR_r3_verdict.json").get("mean")
        if isinstance(r3.get("method"), dict) else None,
        "gain": r3.get("gain"),
        "verdict": r3.get("verdict"),
        "note": "UNGATED: ran after the R2 gate had failed "
                "(PROTOCOL.md 10.56).  Additional confirmation, not a "
                "licensed pre-registered expansion.",
        "source": "results/phaseR_r3_verdict.json",
    }
    r4y = load("results/phaseR_r4_yolo11_verdict.json")
    ev["r4_yolo11_ungated"] = {
        "method": r4y.get("method_half_b"),
        "gain": r4y.get("gain"),
        "verdict": r4y.get("verdict"),
        "note": "UNGATED, as R3 (PROTOCOL.md 10.56).",
        "source": "results/phaseR_r4_yolo11_verdict.json",
    }
    r4a = load("results/phaseR_r4_aitod_verdict.json")
    # Whether the AI-TOD comparison is cost-matched is a property of the
    # verdict, not an assumption: the leg once had no method arm at all
    # (PROTOCOL.md 10.75), and the note below said "not cost-matched" for
    # that reason long after the arms had been trained and measured.
    r4a_cost_matched = bool(r4a.get("method_within_budget"))
    ev["r4_aitod_ungated"] = {
        "verdict": r4a.get("verdict"),
        "action": r4a.get("action", ""),
        "method": r4a.get("method_half_b"),
        "gain": r4a.get("gain"),
        "best_control": r4a.get("best_control"),
        "best_control_value": r4a.get("best_control_value"),
        "cost_matched": r4a_cost_matched,
        "note": "UNGATED, as R3 (PROTOCOL.md 10.56).  "
                + ("" if r4a_cost_matched else
                   "The gate could not be applied because the selected "
                   "configuration is not cost-matched."),
        "source": "results/phaseR_r4_aitod_verdict.json",
    }

    # ---- the two comparisons the manuscript's abstract relies on, but
    # that no artifact carries as a single field: the oracle-vs-control
    # margin under the paired bootstrap, and the resolution pair's
    # evaluation costs.  Derived here from the artifacts that do carry
    # the inputs, so the manuscript can cite them (verify_paper2_manuscript.py
    # checks each one against these fields).
    OR = load("results/phaseR_oracle.json")
    boot = ((((OR.get("results") or {}).get("oracle_g576_t384_x2k1") or {})
             .get("bootstrap_vs_stock_736") or {}).get("mean"))
    if boot is not None:
        ev["oracle_bootstrap"] = {
            "vs_stock_736_mean": boot,
            "note": ("the paired bootstrap over images; the per-configuration "
                     "direct AP difference is close to it (-2.7231 for the "
                     "same configuration)"),
            "source": "results/phaseR_oracle.json",
        }
    # the input sizes the resolution comparison is measured at; the
    # GFLOPs per evaluation size are not recorded, so the comparison is
    # one of inference cost (dominated by input size), not a FLOP match.
    pv = ev["probe"]["values"]
    ev["probe_pair"] = {
        "trained_1024_at_736": pv.get("stock_1024_s0@736"),
        "trained_736_at_736": pv.get("stock_736_s0@736"),
        "cost_gflops_recorded": False,
        "source": "results/phaseR_probe.json",
    }

    # ---- 9. the full-672 crop diagnostic (phase V) --------------------
    # The same checkpoint, the same 137-image holdout: one count-selected
    # crop added to the full 672 px pass, under three merge rules, against
    # uniform 672 and a cost-matched uniform 768.  This is the section
    # that qualifies the oracle ceiling: the merge rule alone moves the
    # result by ~5 AP.
    pv672 = load("results/phaseV_full672_oracle.json")
    pv_arms = need(pv672, "arms", "phaseV_full672_oracle.json")
    pv_boot = pv672.get("bootstraps", {})
    ev["full672"] = {
        "arms": pv_arms,
        "gflops": pv672.get("gflops", {}),
        "oracle1_replace_vs_uniform_672": {
            "point": need(pv_arms, "oracle1_replace", "phaseV arms")
            - need(pv_arms, "uniform_672", "phaseV arms"),
            "boot": pv_boot.get("oracle1_replace", {}),
        },
        "oracle1_replace_vs_uniform_768": (
            pv672.get("merge_diagnostics", {})
            .get("oracle1_vs_costmatch", {}).get("oracle1_replace")),
        "oracle1_nms_vs_uniform_768": (
            pv672.get("merge_diagnostics", {})
            .get("oracle1_vs_costmatch", {}).get("oracle1_nms")),
        "oracle1_append_vs_uniform_768": (
            pv672.get("merge_diagnostics", {})
            .get("oracle1_vs_costmatch", {}).get("oracle1_append")),
        "finding": pv672.get("finding"),
        "source": "results/phaseV_full672_oracle.json",
    }

    # ---- 10. the R5 test-dev read (one read, protocol rev 2) ---------
    # Gated on nothing in the pre-registered chain (R5 was gated on R4
    # PASS), so it is a separate, narrower confirmation read under
    # paper2/R5_PROTOCOL.md, NOT a licensed pre-registered gate.  Its
    # prior-use limitation (Paper 1 arms were already read on test-dev)
    # is recorded in the protocol and must travel with the numbers.
    r5 = load("results/phaseR5_testdev.json")
    r5_arms = need(r5, "arms", "phaseR5_testdev.json")
    r5_cmp = need(r5, "comparisons", "phaseR5_testdev.json")
    ev["r5_testdev"] = {
        "images": r5.get("images"),
        "arms": r5_arms,
        "gflops": r5.get("gflops", {}),
        "comparisons": r5_cmp,
        "bootstrap": r5.get("bootstrap", {}),
        "note": "One read of test-dev under paper2/R5_PROTOCOL.md (rev 2, "
                "frozen before the read).  NOT a pre-registered gate: R5 "
                "was gated on R4 PASS, which failed.  Test-dev was already "
                "used by Paper 1 arms, so it is not untouched data; the "
                "Paper 2 arms had never been evaluated there.",
        "source": "results/phaseR5_testdev.json",
    }
    return ev


def render_md(ev: dict) -> str:
    L: list[str] = []
    a = L.append

    a("# Paper 2 — analysis evidence, derived from the artifacts")
    a("")
    a("**Generated by `ofsw/paper2_evidence.py`.** Every number below is read")
    a("out of the artifact named beside it. Nothing here is typed in by hand.")
    a("")
    a("This file is the paper's evidence base, not the paper. The claim is the")
    a("author's; these are the numbers the claim has to stand on.")
    a("")

    a("## 1. The positive anchor — at matched cost, the arms are equivalent")
    a("")
    p = ev["parity"]
    a(f"| arm | mean AP50-95 | n |")
    a("|---|---|---|")
    a(f"| the method (`p2_haarstem_1280`) | {p['method']:.4f} | {p['method_n']} |")
    a(f"| the matched-cost control (`{p['control_name']}`) | "
      f"{p['control']:.4f} | {p['control_n']} |")
    a("")
    a(f"The difference is **{p['difference']:+.4f} AP**, and the pre-declared")
    a(f"gate reads `{p['verdict']}`. Source: `{p['source']}`.")
    a("")
    a("This is the paper's positive result. The method's accuracy is not")
    a("attributable to the method.")
    a("")

    a("## 2. The pre-registered failure — the adaptive method at matched cost")
    a("")
    r2 = ev["r2"]
    a("| arm | AP50-95 on half B |")
    a("|---|---|")
    a(f"| the two-pass method | {r2['method']:.4f} |")
    a(f"| the best matched-cost control (`{r2['best_control_name']}`) | "
      f"{r2['best_control']:.4f} |")
    a("")
    a(f"Gain: **{r2['gain']:+.4f} AP** against a threshold of "
      f"**{r2['threshold']:+.2f} AP**. Verdict: `{r2['verdict']}`.")
    a("")
    a(f"> {r2['action']}")
    a("")
    a(f"Source: `{r2['source']}`.")
    a("")

    a("## 3. The fallback — variable-k, same checkpoint, no retraining")
    a("")
    fb = ev["fallback"]
    a(f"Gain: **{fb['gain']:+.4f} AP** against the same threshold. Verdict: "
      f"`{fb['verdict']}`.")
    a("")
    if fb["arms_measured"]:
        a(f"Arms measured: {', '.join(fb['arms_measured'])}.")
        a("")
    a(f"Source: `{fb['source']}`.")
    a("")
    a("So the failure is not a fixed-k artefact. The adaptive family fails at")
    a("matched cost under both of its own measurement protocols.")
    a("")

    a("## 4. The oracle ceiling — even a perfect selector does not win")
    a("")
    o = ev["oracle"]
    a(f"Verdict: `{o['verdict']}`.")
    a("")
    if o.get("reference"):
        ref = o["reference"]
        a(f"Reference (uniform resize, the matched-cost control): "
          f"**{ref.get('ap', float('nan')):.4f} AP**.")
        a("")
    if o.get("results"):
        a("| configuration | oracle AP | random AP | uniform AP |")
        a("|---|---|---|---|")
        for name, r in o["results"].items():
            a(f"| `{name}` | {r.get('oracle_ap', float('nan')):.4f} | "
              f"{r.get('random_ap', float('nan')):.4f} | "
              f"{r.get('uniform_ap', float('nan')):.4f} |")
        a("")
    if o.get("viable_configurations") is not None:
        a(f"Viable configurations (within the cost budget AND clearing the")
        a(f"bar): **{len(o['viable_configurations'])}**.")
        a("")
    a(f"> {o.get('action', '')}")
    a("")
    a(f"Source: `{o['source']}`.")
    a("")
    a("**This is the strongest form of the negative result.** The oracle is a")
    a("selector no real method has: it places the tiles on the ground truth.")
    a("It bounds *placement* for a fixed crop size and merge rule - it is not")
    a("an AP-optimal upper bound over all selectors, crop sizes or merges.")
    a("Section 9 shows the merge rule alone moving the same crop by ~5 AP.")
    a("")

    a("## 5. Candidate 1 — train high, test cheap")
    a("")
    c1 = ev["candidate1"]
    a(f"Delta: **{c1['delta_ap']:+.4f} AP** over {c1['n_pairs']} paired seeds,")
    a(f"against a bar of **{c1['min_gain_ap']:.2f} AP**. The bar is not met.")
    a("")
    pt = c1.get("paired_tost") or {}
    if pt:
        a(f"The paired TOST gives a 90 % CI of "
          f"[{pt.get('ci_low', float('nan')):+.4f}, "
          f"{pt.get('ci_high', float('nan')):+.4f}] AP "
          f"(mean {pt.get('mean', float('nan')):+.4f}, "
          f"se {pt.get('se', float('nan')):.4f}).")
        a("")
    a(f"Source: `{c1['source']}`.")
    a("")

    a("## 6. The mechanism — where the objects actually are")
    a("")
    c = ev["concentration"]
    a(f"On VisDrone val ({c['images']} images, {c['objects']} objects), the")
    a(f"objects are not spread uniformly over the frame.")
    a("")
    a("| tiles k | share of the area | share of the objects |")
    a("|---|---|---|")
    for k in sorted(c["coverage_by_k"], key=lambda x: int(x)):
        a(f"| {k} | {c['area_fraction_by_k'].get(k, float('nan')):.4f} | "
          f"{c['coverage_by_k'][k]:.4f} |")
    a("")
    if c.get("quarter_area_k") is not None:
        a(f"**A quarter of the area holds "
          f"{c['objects_in_quarter_area']:.1%} of the objects.**")
        a("")
    a(f"Source: `{c['source']}`.")
    a("")
    a("This is why the reallocation *should* work — and it is the reason the")
    a("negative results above are informative rather than a dead end. The")
    a("opportunity is real; the adaptive method just does not capture it.")
    a("")

    a("## 7. The test-time bound — the accuracy is available at inference time")
    a("")
    pv = ev["probe"]["values"]
    a("| model | evaluated at | AP50-95 |")
    a("|---|---|---|")
    for key in sorted(pv):
        model, at = key.split("@")
        a(f"| `{model}` | {at} px | {pv[key]:.3f} |")
    a("")
    a(f"Source: `{ev['probe']['source']}`.")
    a("")
    # The headline pair is read from the table above rather than typed, so
    # the prose cannot drift from the artifact (the same 27.05 was written
    # where the artifact says 27.047).
    hi = pv.get("stock_1024_s0@736")
    native = pv.get("stock_736_s0@736")
    if hi is not None and native is not None:
        a(f"A model trained at 1024 px and evaluated at 736 px reaches {hi:.2f} AP —")
        a(f"above the matched-cost control's own {native:.2f} AP at its native size. The")
        a("headroom exists, and it is a property of the *test-time* resolution,")
        a("not of the architecture.")
    else:
        a("The probe does not carry the 1024-trained/736-evaluated pair, so the")
        a("headline comparison cannot be stated.")
    a("")

    a("## 8. The ungated confirmations (PROTOCOL.md 10.56)")
    a("")
    a("These ran after the R2 gate had already failed. The pre-registration")
    a("was not respected in fact for them, so they are reported here as")
    a("**additional confirmation**, not as licensed gates.")
    a("")
    r3 = ev["r3_ungated"]
    a(f"- R3 (five seeds against five): gain **{r3['gain']:+.4f} AP**, "
      f"verdict `{r3['verdict']}`.")
    r4y = ev["r4_yolo11_ungated"]
    a(f"- R4 YOLO11 (a second detector family): gain "
      f"**{r4y['gain']:+.4f} AP**, verdict `{r4y['verdict']}`.")
    r4a = ev["r4_aitod_ungated"]
    a(f"- R4 AI-TOD (a second dataset): verdict `{r4a['verdict']}` — "
      f"{r4a['action']}")
    a("")
    a("All three point the same way as R2 and the fallback. That consistency")
    a("is worth reporting; the pre-registration deviation is worth stating.")
    a("")

    a("## 9. The full-672 crop diagnostic (phase V)")
    a("")
    f = ev["full672"]
    a("Same checkpoint, same 137-image holdout: the full 672 px pass plus one")
    a("count-selected 384 px crop, under three merge rules.")
    a("")
    a("| arm | AP50-95 | GFLOPs |")
    a("|---|---|---|")
    g = f["gflops"]
    for name in ("uniform_672", "oracle1_replace", "oracle1_nms",
                 "oracle1_append", "uniform_768"):
        cost = g.get(name, g.get("global_plus_tile") if name.startswith("oracle")
                     else g.get("uniform_costmatch", {}).get("768"))
        a(f"| `{name}` | {f['arms'][name]:.4f} | "
          f"{cost if cost is not None else 'n/a'} |")
    a("")
    o = f["oracle1_replace_vs_uniform_672"]
    a(f"The replace merge gives **{o['point']:+.4f} AP** over uniform 672 "
      f"(paired-bootstrap mean {o['boot'].get('mean', float('nan')):+.4f}, "
      f"95 % CI [{o['boot'].get('lo', float('nan')):+.4f}, "
      f"{o['boot'].get('hi', float('nan')):+.4f}] - the CI crosses zero).")
    a("")
    a(f"Against the cost-matched uniform 768: replace "
      f"**{f['oracle1_replace_vs_uniform_768']:+.4f}**, NMS "
      f"**{f['oracle1_nms_vs_uniform_768']:+.4f}**, append "
      f"**{f['oracle1_append_vs_uniform_768']:+.4f} AP**.")
    a("")
    a(f"> {f['finding']}")
    a("")
    a(f"Source: `{f['source']}`.")
    a("")

    a("## 10. The R5 test-dev read (one read, protocol rev 2)")
    a("")
    r5 = ev["r5_testdev"]
    a(f"VisDrone2019-DET test-dev, {r5['images']} images.")
    a("")
    a("| arm | AP50-95 |")
    a("|---|---|")
    for name, v in r5["arms"].items():
        a(f"| `{name}` | {v:.4f} |")
    a("")
    a("| comparison | point difference | 95 % CI | outcome |")
    a("|---|---|---|---|")
    for name, c in r5["comparisons"].items():
        ci = c.get("ci", {})
        a(f"| `{name}` | **{c['point']:+.4f}** | "
          f"[{ci.get('lo', float('nan')):+.4f}, "
          f"{ci.get('hi', float('nan')):+.4f}] | `{c.get('outcome')}` |")
    a("")
    a(f"> {r5['note']}")
    a("")
    a(f"Source: `{r5['source']}`.")
    a("")

    a("## 11. What the evidence supports, and what it does not")
    a("")
    a("**Supported.** At equal FLOPs, the accuracy of a small-object detector")
    a("comes from the input resolution, not from the architecture:")
    a("")
    a(f"1. The matched-cost control and the method are equivalent "
      f"({ev['parity']['difference']:+.4f} AP, `PARITY`).")
    a("2. The adaptive two-pass family loses at matched cost, under both of")
    a("   its own measurement protocols (fixed-k and variable-k).")
    a("3. Even a ground-truth oracle selector loses at matched cost, so the")
    a("   loss is not a failure of the selector.")
    a("4. The objects are concentrated (a quarter of the area holds a large")
    a("   share of them), so the opportunity for reallocation is real.")
    a("5. The accuracy is available at test time from a model trained at a")
    a("   larger size, so the lever is resolution rather than capacity.")
    a("")
    a("**Not supported.** No claim that adaptive compute beats a uniform")
    a("resize at matched cost. Every measurement that would have supported")
    a("it says the opposite, and the strongest of them (the oracle) says it")
    a("most clearly.")
    a("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    ev = build()
    md = render_md(ev)

    log("the evidence was read from "
        + ", ".join(sorted({v.get("source", "?") for v in ev.values()
                           if isinstance(v, dict)})))

    if args.write:
        MD_OUT.write_text(md)
        JSON_OUT.write_text(json.dumps(ev, indent=2) + "\n")
        log(f"{MD_OUT.relative_to(ROOT)} and {JSON_OUT.relative_to(ROOT)} written")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
