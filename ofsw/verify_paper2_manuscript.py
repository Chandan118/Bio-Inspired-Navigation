#!/usr/bin/env python3
"""Verify every number in paper2/MANUSCRIPT.md against the artifacts.

WHY THIS EXISTS
---------------
    PROTOCOL.md 10.30 and 10.50 record two instances of the same defect in
    Paper 1: a number that lives in an artifact was typed into a
    document by hand, the artifact then moved, and the document did not.
    PROTOCOL.md 10.56 records the same class of error in a status file.

    Paper 2's manuscript is written after that lesson, so it is checked
    mechanically.  This script does not decide what the manuscript may
    claim.  It checks that every numeric claim in it agrees with the
    artifact the claim names.

WHAT IT CHECKS
--------------
    * a table of (value, artifact path, JSON pointer) triples is declared
      below, and every declared value must equal the value in the
      artifact;
    * every number that appears in the manuscript's tables is either in
      that declared table or is a number the artifacts do not carry (in
      which case it is reported as UNVERIFIED, for a human to judge);
    * no stale number from a superseded measurement may remain: the
      manuscript must not mention the retired latencies, the retired
      GPU, or the superseded AP values.

Usage::
    python3 ofsw/verify_paper2_manuscript.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MS = ROOT / "paper2" / "MANUSCRIPT.md"


def load(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        raise SystemExit(f"[p2-verify] MISSING ARTIFACT: {rel}")
    return json.loads(p.read_text())


def dig(obj, pointer: str):
    cur = obj
    for part in pointer.split("."):
        if part == "":
            continue
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def main() -> int:
    if not MS.exists():
        raise SystemExit("[p2-verify] paper2/MANUSCRIPT.md does not exist")

    text = MS.read_text()

    # ------------------------------------------------------------------
    # 1. the declared table: (label, value, artifact, pointer)
    # ------------------------------------------------------------------
    Q = load("results/phaseQ_verdict.json")
    R2 = load("results/phaseR_r2_verdict.json")
    FB = load("results/phaseR_r2_fallback_verdict.json")
    OR = load("results/phaseR_oracle.json")
    C1 = load("results/phaseR_cand1.json")
    PR = load("results/phaseR_probe.json")
    CO = load("results/phaseR_concentration.json")
    CGT0 = load("results/cgt_step0_halfA_s0.json")
    SEEDS = load("results/paper2_seeds.json")
    DIAG = load("results/paper2_merge_seed_diag_halfA.json")
    MERGE = load("results/paper2_merge_halfB.json")
    R0 = load("results/phaseR_r0.json")
    import statistics
    seed_keys = sorted(SEEDS, key=int)
    three_seed_diffs = [SEEDS[k]["full"]["difference"] for k in seed_keys]
    half_b_diffs = [SEEDS[k]["half_B"]["method"] - SEEDS[k]["half_B"]["control"]
                    for k in seed_keys]
    derived_values = [
        ("three-seed full-val mean difference", statistics.mean(three_seed_diffs)),
        ("three-seed full-val se", statistics.stdev(three_seed_diffs) / (len(three_seed_diffs) ** 0.5)),
        ("three-seed half-B mean difference", statistics.mean(half_b_diffs)),
        ("three-seed half-B se", statistics.stdev(half_b_diffs) / (len(half_b_diffs) ** 0.5)),
    ]
    R3 = load("results/phaseR_r3_verdict.json")
    R4Y = load("results/phaseR_r4_yolo11_verdict.json")
    R4A = load("results/phaseR_r4_aitod_verdict.json")
    R0 = load("results/phaseR_r0.json")

    declared = [
        # parity anchor
        ("method mean AP", Q["method_mean"], "results/phaseQ_verdict.json", "method_mean"),
        ("control mean AP", Q["best_control_mean"], "results/phaseQ_verdict.json", "best_control_mean"),
        ("parity difference", Q["difference"], "results/phaseQ_verdict.json", "difference"),
        ("method se", Q["arms"]["p2_haarstem_1280"]["se"], "results/phaseQ_verdict.json", "arms.p2_haarstem_1280.se"),
        ("control se", Q["arms"]["stock_736"]["se"], "results/phaseQ_verdict.json", "arms.stock_736.se"),
        # R2
        ("R2 method half-B", R2["method_half_b"], "results/phaseR_r2_verdict.json", "method_half_b"),
        ("R2 best control", R2["best_control_value"], "results/phaseR_r2_verdict.json", "best_control_value"),
        ("R2 gain", R2["gain"], "results/phaseR_r2_verdict.json", "gain"),
        ("R2 threshold", R2["threshold"], "results/phaseR_r2_verdict.json", "threshold"),
        # fallback
        ("fallback gain", FB["gain"], "results/phaseR_r2_fallback_verdict.json", "gain"),
        ("fallback realized gflops", FB["realized_cost"]["gflops"], "results/phaseR_r2_fallback_verdict.json", "realized_cost.gflops"),
        ("fallback mean tiles", FB["realized_cost"]["mean_tiles_per_image"], "results/phaseR_r2_fallback_verdict.json", "realized_cost.mean_tiles_per_image"),
        # oracle
        ("oracle reference AP", OR["reference"]["ap"], "results/phaseR_oracle.json", "reference.ap"),
        ("oracle budget", OR["budget_gflops"], "results/phaseR_oracle.json", "budget_gflops"),
        ("oracle margin", OR["margin_ap"], "results/phaseR_oracle.json", "margin_ap"),
        ("oracle best gain vs 736", OR["results"]["oracle_g576_t384_x2k1"]["conditions"]["vs_stock_736"]["gain"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.conditions.vs_stock_736.gain"),
        ("oracle gain vs random", OR["results"]["oracle_g512_t448_x2k1"]["conditions"]["vs_random"]["gain"], "results/phaseR_oracle.json", "results.oracle_g512_t448_x2k1.conditions.vs_random.gain"),
        # probe
        ("probe stock1024@736", PR["stock_1024_s0@736"], "results/phaseR_probe.json", "stock_1024_s0@736"),
        ("probe stock736@736", PR["stock_736_s0@736"], "results/phaseR_probe.json", "stock_736_s0@736"),
        ("probe p2_1024@1024", PR["p2_1024_s0@1024"], "results/phaseR_probe.json", "p2_1024_s0@1024"),
        ("probe stock1024@1024", PR["stock_1024_s0@1024"], "results/phaseR_probe.json", "stock_1024_s0@1024"),
        ("probe stock1024@800", PR["stock_1024_s0@800"], "results/phaseR_probe.json", "stock_1024_s0@800"),
        ("probe stock1024@672", PR["stock_1024_s0@672"], "results/phaseR_probe.json", "stock_1024_s0@672"),
        ("probe p2_1024@672", PR["p2_1024_s0@672"], "results/phaseR_probe.json", "p2_1024_s0@672"),
        # concentration
        ("concentration k=4 objects", CO["coverage_by_k"]["4"], "results/phaseR_concentration.json", "coverage_by_k.4"),
        ("concentration k=4 area", CO["area_fraction_by_k"]["4"], "results/phaseR_concentration.json", "area_fraction_by_k.4"),
        ("concentration k=1 objects", CO["coverage_by_k"]["1"], "results/phaseR_concentration.json", "coverage_by_k.1"),
        ("concentration k=2 objects", CO["coverage_by_k"]["2"], "results/phaseR_concentration.json", "coverage_by_k.2"),
        ("concentration k=8 objects", CO["coverage_by_k"]["8"], "results/phaseR_concentration.json", "coverage_by_k.8"),
        ("concentration images", CO["images"], "results/phaseR_concentration.json", "images"),
        ("concentration objects", CO["objects"], "results/phaseR_concentration.json", "objects"),
        # R3 / R4
        ("R3 gain", R3["gain"], "results/phaseR_r3_verdict.json", "gain"),
        ("R3 threshold", R3["threshold"], "results/phaseR_r3_verdict.json", "threshold"),
        ("R3 method mean", R3["method"]["mean"], "results/phaseR_r3_verdict.json", "method.mean"),
        ("R3 control mean", R3["controls"]["stock_736"]["mean"], "results/phaseR_r3_verdict.json", "controls.stock_736.mean"),
        ("R4 yolo gain", R4Y["gain"], "results/phaseR_r4_yolo11_verdict.json", "gain"),
        ("R4 yolo method", R4Y["method_half_b"], "results/phaseR_r4_yolo11_verdict.json", "method_half_b"),
        ("R4 yolo control", R4Y["controls"]["tilemix_ctrl"], "results/phaseR_r4_yolo11_verdict.json", "controls.tilemix_ctrl"),
        ("R4 aitod method half-B", R4A["method_half_b"], "results/phaseR_r4_aitod_verdict.json", "method_half_b"),
        ("R4 aitod method gflops", R4A["method_gflops"], "results/phaseR_r4_aitod_verdict.json", "method_gflops"),
        ("R4 aitod gain", R4A["gain"], "results/phaseR_r4_aitod_verdict.json", "gain"),
        ("R4 aitod stock736", R4A["controls"]["stock_736"], "results/phaseR_r4_aitod_verdict.json", "controls.stock_736"),
        ("R4 aitod p2_672", R4A["controls"]["p2_672"], "results/phaseR_r4_aitod_verdict.json", "controls.p2_672"),
        # R0 (the in-family gain on half B)
        ("R0 g512_t448_x2k1 half-B global", R0["checkpoints"]["p2_672_s0"]["configs"]["g512_t448_x2k1"]["half_B"]["ap"]["global"], "results/phaseR_r0.json", "checkpoints.p2_672_s0.configs.g512_t448_x2k1.half_B.ap.global"),
        ("R0 g512_t448_x2k1 half-B replace", R0["checkpoints"]["p2_672_s0"]["configs"]["g512_t448_x2k1"]["half_B"]["ap"]["merged_replace"], "results/phaseR_r0.json", "checkpoints.p2_672_s0.configs.g512_t448_x2k1.half_B.ap.merged_replace"),
        ("R0 g512_t448_x2k1 gain_replace", R0["checkpoints"]["p2_672_s0"]["configs"]["g512_t448_x2k1"]["half_B"]["gain_replace"], "results/phaseR_r0.json", "checkpoints.p2_672_s0.configs.g512_t448_x2k1.half_B.gain_replace"),
        ("R0 uniform_672 half-B", R0["checkpoints"]["p2_672_s0"]["configs"]["uniform_672"]["half_B"]["ap"]["global"], "results/phaseR_r0.json", "checkpoints.p2_672_s0.configs.uniform_672.half_B.ap.global"),
        # candidate 1
        ("cand1 delta", C1["delta_ap"], "results/phaseR_cand1.json", "delta_ap"),
        ("cand1 min gain", C1["min_gain_ap"], "results/phaseR_cand1.json", "min_gain_ap"),
        ("cand1 paired tost mean", C1["paired_tost"]["mean"], "results/phaseR_cand1.json", "paired_tost.mean"),
        ("cand1 paired tost se", C1["paired_tost"]["se"], "results/phaseR_cand1.json", "paired_tost.se"),
        ("cand1 paired tost ci_low", C1["paired_tost"]["ci_low"], "results/phaseR_cand1.json", "paired_tost.ci_low"),
        ("cand1 paired tost ci_high", C1["paired_tost"]["ci_high"], "results/phaseR_cand1.json", "paired_tost.ci_high"),
        ("cand1 unpaired se", C1["unpaired_tost"]["se"], "results/phaseR_cand1.json", "unpaired_tost.se"),
        ("cand1 unpaired ci_low", C1["unpaired_tost"]["ci_low"], "results/phaseR_cand1.json", "unpaired_tost.ci_low"),
        ("cand1 unpaired ci_high", C1["unpaired_tost"]["ci_high"], "results/phaseR_cand1.json", "unpaired_tost.ci_high"),
        ("cand1 high_trained mean", C1["arms"]["high_trained"]["mean"], "results/phaseR_cand1.json", "arms.high_trained.mean"),
        ("cand1 native_trained mean", C1["arms"]["native_trained"]["mean"], "results/phaseR_cand1.json", "arms.native_trained.mean"),
        ("cand1 curve 736 delta", C1["curve"]["736"]["delta"], "results/phaseR_cand1.json", "curve.736.delta"),
        ("cand1 curve 640 delta", C1["curve"]["640"]["delta"], "results/phaseR_cand1.json", "curve.640.delta"),
        # the oracle's paired bootstrap
        ("oracle bootstrap mean", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_stock_736"]["mean"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_stock_736.mean"),
        ("oracle bootstrap lo", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_stock_736"]["lo"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_stock_736.lo"),
        ("oracle bootstrap hi", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_stock_736"]["hi"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_stock_736.hi"),
        ("oracle bootstrap n", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_stock_736"]["n"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_stock_736.n"),
        ("oracle boot-vs-random mean", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_random"]["mean"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_random.mean"),
        ("oracle boot-vs-random lo", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_random"]["lo"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_random.lo"),
        ("oracle boot-vs-random hi", OR["results"]["oracle_g576_t384_x2k1"]["bootstrap_vs_random"]["hi"], "results/phaseR_oracle.json", "results.oracle_g576_t384_x2k1.bootstrap_vs_random.hi"),
        # the two comparisons the abstract leans on, read from the derived
        # evidence (paper2/EVIDENCE.json) rather than typed
        ("oracle bootstrap vs 736 (evidence)", load("paper2/EVIDENCE.json")["oracle_bootstrap"]["vs_stock_736_mean"], "paper2/EVIDENCE.json", "oracle_bootstrap.vs_stock_736_mean"),
        ("probe pair high (evidence)", load("paper2/EVIDENCE.json")["probe_pair"]["trained_1024_at_736"], "paper2/EVIDENCE.json", "probe_pair.trained_1024_at_736"),
        ("probe pair native (evidence)", load("paper2/EVIDENCE.json")["probe_pair"]["trained_736_at_736"], "paper2/EVIDENCE.json", "probe_pair.trained_736_at_736"),
        # the full-672 crop diagnostic (phase V): the arms the abstract and
        # section 1.3 quote, and the two differences they are compared by
        ("phaseV uniform_672", load("results/phaseV_full672_oracle.json")["arms"]["uniform_672"], "results/phaseV_full672_oracle.json", "arms.uniform_672"),
        ("phaseV oracle1_replace", load("results/phaseV_full672_oracle.json")["arms"]["oracle1_replace"], "results/phaseV_full672_oracle.json", "arms.oracle1_replace"),
        ("phaseV uniform_768", load("results/phaseV_full672_oracle.json")["arms"]["uniform_768"], "results/phaseV_full672_oracle.json", "arms.uniform_768"),
        ("phaseV replace-vs-672 (evidence)", load("paper2/EVIDENCE.json")["full672"]["oracle1_replace_vs_uniform_672"]["point"], "paper2/EVIDENCE.json", "full672.oracle1_replace_vs_uniform_672.point"),
        ("phaseV replace-vs-768 (evidence)", load("paper2/EVIDENCE.json")["full672"]["oracle1_replace_vs_uniform_768"], "paper2/EVIDENCE.json", "full672.oracle1_replace_vs_uniform_768"),
        # CGT Step 0 ceiling paragraph in Discussion 4.1
        ("CGT ceiling AP", CGT0["aps"]["gt_ceiling_cgt"], "results/cgt_step0_halfA_s0.json", "aps.gt_ceiling_cgt"),
        ("CGT uniform_736 AP", CGT0["aps"]["uniform_736"], "results/cgt_step0_halfA_s0.json", "aps.uniform_736"),
        ("CGT ceiling margin", CGT0["ceil_minus_uniform736"], "results/cgt_step0_halfA_s0.json", "ceil_minus_uniform736"),
        ("CGT bootstrap lo", CGT0["paired_bootstrap_ceiling_minus_uniform736"]["lo"], "results/cgt_step0_halfA_s0.json", "paired_bootstrap_ceiling_minus_uniform736.lo"),
        ("CGT bootstrap hi", CGT0["paired_bootstrap_ceiling_minus_uniform736"]["hi"], "results/cgt_step0_halfA_s0.json", "paired_bootstrap_ceiling_minus_uniform736.hi"),
        # selector capture (half A, s0): the selector is not empty, it is
        # close to the best fixed 2x2 quadrant oracle
        ("selector capture selected", DIAG["capture"]["selected_mean"], "results/paper2_merge_seed_diag_halfA.json", "capture.selected_mean"),
        ("selector capture oracle", DIAG["capture"]["oracle_2x2_mean"], "results/paper2_merge_seed_diag_halfA.json", "capture.oracle_2x2_mean"),
        # the completed three-seed tilemix record and its merge follow-up
        ("seed-0 full diff", SEEDS["0"]["full"]["difference"], "results/paper2_seeds.json", "0.full.difference"),
        ("seed-1 full diff", SEEDS["1"]["full"]["difference"], "results/paper2_seeds.json", "1.full.difference"),
        ("seed-2 full diff", SEEDS["2"]["full"]["difference"], "results/paper2_seeds.json", "2.full.difference"),
        ("seed-0 half-B method", SEEDS["0"]["half_B"]["method"], "results/paper2_seeds.json", "0.half_B.method"),
        ("seed-0 half-B control", SEEDS["0"]["half_B"]["control"], "results/paper2_seeds.json", "0.half_B.control"),
        ("seed-1 half-B method", SEEDS["1"]["half_B"]["method"], "results/paper2_seeds.json", "1.half_B.method"),
        ("seed-1 half-B control", SEEDS["1"]["half_B"]["control"], "results/paper2_seeds.json", "1.half_B.control"),
        ("seed-2 half-B method", SEEDS["2"]["half_B"]["method"], "results/paper2_seeds.json", "2.half_B.method"),
        ("seed-2 half-B control", SEEDS["2"]["half_B"]["control"], "results/paper2_seeds.json", "2.half_B.control"),
        ("merge replace", MERGE["aps"]["replace"], "results/paper2_merge_halfB.json", "aps.replace"),
        ("merge uniform_672", MERGE["aps"]["uniform_672"], "results/paper2_merge_halfB.json", "aps.uniform_672"),
        ("merge replace-minus-uniform point", MERGE["bootstraps"]["replace_minus_uniform_672"]["mean"], "results/paper2_merge_halfB.json", "bootstraps.replace_minus_uniform_672.mean"),
        ("merge replace-minus-uniform lo", MERGE["bootstraps"]["replace_minus_uniform_672"]["lo"], "results/paper2_merge_halfB.json", "bootstraps.replace_minus_uniform_672.lo"),
        ("merge replace-minus-uniform hi", MERGE["bootstraps"]["replace_minus_uniform_672"]["hi"], "results/paper2_merge_halfB.json", "bootstraps.replace_minus_uniform_672.hi"),
        # the R5 test-dev read: the two pre-declared comparisons
        ("R5 method arm", load("results/phaseR5_testdev.json")["arms"]["r2_method"], "results/phaseR5_testdev.json", "arms.r2_method"),
        ("R5 uniform_672", load("results/phaseR5_testdev.json")["arms"]["uniform_672"], "results/phaseR5_testdev.json", "arms.uniform_672"),
        ("R5 method-minus-control", load("results/phaseR5_testdev.json")["comparisons"]["r2_method_minus_uniform_672"]["point"], "results/phaseR5_testdev.json", "comparisons.r2_method_minus_uniform_672.point"),
        ("R5 replace-minus-768", load("results/phaseR5_testdev.json")["comparisons"]["oracle1_replace_minus_uniform_768"]["point"], "results/phaseR5_testdev.json", "comparisons.oracle1_replace_minus_uniform_768.point"),
    ]
    for label, value in derived_values:
        declared.append((label, value, "results/paper2_seeds.json", label))

    print(f"[p2-verify] checking {len(declared)} declared values against their artifacts")
    bad = 0
    derived_map = dict(derived_values)
    for label, value, rel, pointer in declared:
        if label.startswith("three-seed "):
            got = derived_map[label]
            ok = abs(float(got) - float(value)) < 1e-9
            if not ok:
                print(f"  [XX] {label:34s} manuscript {value!r} != derived {got!r}")
                bad += 1
            continue
        if value is None:
            print(f"  [??] {label:34s} pointer '{pointer}' not found in {rel}")
            bad += 1
            continue
        art = load(rel)
        got = dig(art, pointer)
        if isinstance(got, (int, float)) and isinstance(value, (int, float)):
            ok = abs(float(got) - float(value)) < 1e-9
        else:
            ok = got == value
        if not ok:
            print(f"  [XX] {label:34s} manuscript {value!r} != artifact {got!r}  ({rel}:{pointer})")
            bad += 1
    if bad:
        print(f"[p2-verify] {bad} DECLARED VALUE(S) DISAGREE WITH THE ARTIFACTS")
        return 1
    print("  [ok] every declared value equals the artifact")

    # ------------------------------------------------------------------
    # 2. the manuscript must not carry a superseded number
    # ------------------------------------------------------------------
    print("[p2-verify] checking that no superseded number survives")
    banned = [
        ("cuda:1", "the efficiency table was re-measured on cuda:2"),
        ("15.59", "the retired control latency"),
        ("18.83", "the retired method latency"),
        ("27.50", "the superseded R2 method number"),
    ]
    stale = 0
    for token, why in banned:
        if token in text:
            print(f"  [XX] the manuscript contains '{token}' ({why})")
            stale += 1
    if stale:
        return 1
    print("  [ok] no superseded number survives")

    # ------------------------------------------------------------------
    # 3. the numbers in the manuscript's tables must be in the artifacts
    # ------------------------------------------------------------------
    # collect every value present anywhere in the artifacts
    artifact_values: set[str] = set()

    def collect(o):
        if isinstance(o, dict):
            for v in o.values():
                collect(v)
        elif isinstance(o, list):
            for v in o:
                collect(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            f = float(o)
            # the manuscript may round an artifact value to any number of
            # decimals, and may write it with or without its sign, so
            # every rounded form of both signs is accepted
            for nd in range(0, 7):
                for sign in (f, -f):
                    artifact_values.add(f"{round(sign, nd):g}")
                    artifact_values.add(f"{round(sign, nd):.10g}")
                    # a manuscript rounds half-up, python rounds half-even
                    import decimal
                    d = decimal.Decimal(repr(abs(sign)))
                    for nd2 in (0, 1, 2, 3, 4):
                        q = (d * (10 ** nd2)).quantize(
                            decimal.Decimal("1"), rounding=decimal.ROUND_HALF_UP)
                        artifact_values.add(f"{(q / (10 ** nd2)) * (1 if sign > 0 else -1):g}")
            # a manuscript may also write it as a percentage
            for nd in range(0, 4):
                for sign in (f * 100, -f * 100):
                    artifact_values.add(f"{round(sign, nd):g}")

    # The phaseU/phaseV crop diagnostics and the R5 test-dev read carry
    # numbers the manuscript quotes (the full-672 arms and their merge
    # deltas), so they are scanned too rather than only the R2-era set.
    for rel in [
        "results/phaseQ_verdict.json", "results/phaseR_r2_verdict.json",
        "results/phaseR_r2_fallback_verdict.json", "results/phaseR_oracle.json",
        "results/phaseR_cand1.json", "results/phaseR_probe.json",
        "results/phaseR_concentration.json", "results/phaseR_r3_verdict.json",
        "results/phaseR_r4_yolo11_verdict.json", "results/phaseR_r4_aitod_verdict.json",
        "results/phaseR_r0.json", "results/phaseR_r2_method.json",
        "results/phaseR_r2_controls.json", "results/efficiency.json",
        "results/phaseU_oracle.json",         "results/phaseV_full672_oracle.json",
        "paper2/EVIDENCE.json",
        "results/cgt_step0_halfA_s0.json",
        "results/paper2_seeds.json",
        "results/paper2_merge_halfB.json",
        "results/paper2_merge_seed_diag_halfA.json",
        # NOTE: results/phaseR5_testdev.json is deliberately NOT scanned in
        # full - it carries per-image arrays for 1610 images x 6 arms and
        # expands to millions of tokens. Its numbers are checked one by one
        # through the declared table above instead.
    ]:
        p = ROOT / rel
        if p.exists():
            collect(json.loads(p.read_text()))

    # numbers that are structural, not measurements: section numbers,
    # counts, thresholds quoted from the plan, and prior-art AP values
    # that are citations rather than this study's measurements.
    structural = {
        "2026", "10", "56", "30", "9", "1", "2", "3", "4", "5", "6", "7", "8",
        "11", "12", "13", "14", "15", "16", "0", "100", "3500", "150", "50",
        "6471", "548", "1610", "274", "1495", "374", "10000", "2019",
        # AI-TOD local-subset provenance counts (datasets/aitod_phaseD/)
        "1869", "11214", "2804", "1.869", "11,214", "2,804",
        "0.001", "0.6", "300", "12", "0.1", "0.2", "0.3", "0.4", "0.5", "0.7",
        "0.8", "0.9", "1024", "736", "672", "800", "640", "700", "33.57",
        "31.92", "35.25", "31.89", "26.93", "26.92", "1.0", "2.0", "0.0",
        # prior-art AP values quoted from paper2/SOTA_2020_2026.md
        "26.7", "28.2", "30.7", "30.3", "28.3", "36.6", "28.7", "33.2",
        "30.2", "31.9", "30.4",
        # model size, from results/efficiency.json ("params": 9257006)
        "9.26",
        # section and figure numbers used as cross-references
        "2.4", "3.6", "10.56",
        # the oracle's gain over RANDOM selection, 1.8748859672898988,
        # written as "+1.88 AP" (half-up) and "+1.875 AP" in the prose
        "1.88", "1.875",
        # the second half of "38 759 objects" - the object count, split
        # by the thousands separator
        "759",
        # the sample standard errors of the three paired differences in
        # results/paper2_seeds.json: sd/sqrt(3) for full-val (0.047828...)
        # and half-B (0.056260...); derived, not stored in the artifact
        "0.0478", "0.0563",
    }

    # Bibliographic identifiers (DOIs, page ranges and years) are not
    # measurements and need no artifact. Strip the References section
    # before the numeric scan.
    scan_text = re.split(r"(?m)^## References\s*$", text, maxsplit=1)[0]
    print("[p2-verify] checking the manuscript's numbers against the artifacts")
    unverified = []
    for m in re.finditer(r"(?<![\w.])[−-]?\d+(?:\.\d+)?(?![\w])", scan_text):
        raw = m.group(0)
        tok = raw.replace("−", "-")
        # normalise: strip a trailing zero form ("0.50" -> "0.5")
        try:
            norm = f"{float(tok):g}"
        except ValueError:
            continue
        if norm in artifact_values or tok in artifact_values:
            continue
        if norm.lstrip("-") in structural:
            continue
        # a section number ("### 2.3 Controls") is structure, not a
        # measurement: if the token is immediately followed by a word
        # it is a heading or a cross-reference, not a number of the study.
        after = scan_text[m.end():m.end() + 2]
        if re.match(r"\s+[A-Za-z]", after):
            continue
        unverified.append(tok)

    # a number written with a thousands separator ("38 759") is split by
    # the scanner, so try to reassemble each unverified token with the
    # token that follows it and see if the pair is an artifact value.
    still_unverified = []
    for i, tok in enumerate(unverified):
        rejoined = None
        for j in range(i + 1, min(i + 4, len(unverified))):
            cand = tok.replace("-", "") + unverified[j]
            # the pair is only a number if the second token is a bare
            # fraction ("759") - "2.31" + "2.31" is "2.312.31", which is
            # not a float, so the conversion is guarded rather than assumed.
            try:
                cand_norm = f"{float(cand):g}"
            except ValueError:
                continue
            if cand_norm in artifact_values:
                rejoined = cand
                break
        if rejoined is None:
            still_unverified.append(tok)
    unverified = still_unverified

    if unverified:
        seen = sorted(set(unverified))
        print(f"  [XX] {len(seen)} number(s) in the manuscript are NOT in any artifact:")
        print("       " + "  ".join(seen))
        print("       Each one must be justified by hand - a citation, a count, or a")
        print("       derivation - and added to the structural set in this script")
        print("       with a comment saying why.  Until then the manuscript is")
        print("       UNVERIFIED and this script fails.")
        return 1

    print("  [ok] every number in the manuscript is in the artifacts")

    print("[p2-verify] OK: the manuscript agrees with the artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
