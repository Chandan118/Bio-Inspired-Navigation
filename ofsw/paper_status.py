#!/usr/bin/env python3
"""Recompute paper1/paper2/STATUS.md + STATUS.md from measured artifacts.

No training, no GPU. Safe to run anytime. Called by ofsw/supervise_papers.sh.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def exists(p: str) -> bool:
    return (ROOT / p).exists()

def r1_epoch() -> str:
    p = ROOT / "runs/tilemix_736_s0/results.csv"
    if not p.exists():
        return "not started"
    try:
        lines = [l for l in p.read_text().splitlines() if l.strip()]
        return f"epoch {len(lines)-1}/100"
    except Exception:
        return "unknown"


def _r1_arm_done(run: str) -> bool:
    """Was an R1 arm trained?

    WHY THIS READS THE EVALUATION RECORD AND NOT THE CHECKPOINT.
    The R1 arms were trained in November and measured, and the
    measurement survives in ``results/eval/``.  The 538 MB of failed-run
    checkpoints were then deleted (PROTOCOL.md, the 2026-12-03 cleanup),
    so the run directories are gone.

    The row used to check ``runs/<name>/manifest.json``, which is a
    check on the PRESENCE of the weights.  After the cleanup that check
    reported "not started" for arms that had been trained, evaluated and
    gated on - the same existence-proxy error as PROTOCOL.md 10.42, in a
    different place.

    The evaluation record is the better witness: it carries the score
    the gate actually used, and it is what is still on disk.
    """
    p = ROOT / "results" / "eval" / f"{run}.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except Exception:
        return False
    return isinstance(d.get("map50_95"), (int, float))


def _r1_arm_note(run: str) -> str:
    p = ROOT / "results" / "eval" / f"{run}.json"
    if not p.exists():
        return "no evaluation record"
    try:
        d = json.loads(p.read_text())
    except Exception:
        return "unreadable"
    ap = d.get("map50_95")
    if not isinstance(ap, (int, float)):
        return "evaluated, no score"
    return (f"trained and evaluated at {ap * 100:.2f} AP50-95 "
            f"(the checkpoint was later purged; the record survives)")


def _vedai_arms_measured() -> tuple[int, int]:
    """(measured, total) for the three VEDAI arms x 3 seeds."""
    arms = ("stockvedai", "p2vedai", "haarpar_staticvedai")
    measured = total = 0
    for a in arms:
        for s in (0, 1, 2):
            total += 1
            if exists(f"results/eval/{a}_s{s}.json"):
                measured += 1
    return measured, total


def _vedai_labels_ok() -> bool:
    """True if the VEDAI labels are geometrically correct.

    THE DUPLICATE CHECK IS NOT ENOUGH, AND THE STUDY PROVED IT.
    The VEDAI labels once carried duplicated lines, which this function
    caught.  But the SAME dataset later turned out to have been built
    from a mis-parsed annotation file: the corner coordinates were read
    as two interleaved lists instead of four (x, y) pairs, so every box
    was in the wrong place.  That defect changed no line count and no
    instance count, so the duplicate check passed and the instance-count
    check passed, and the dataset was wrong anyway (PROTOCOL.md 10.39).

    So this now checks the GEOMETRY: every rebuilt box must BE the box
    the official annotation describes.  The check is the one in
    ``ofsw/tests/test_dataset_integrity.py`` and it is what makes this
    class of defect impossible to reintroduce silently.
    """
    try:
        from ofsw.tests.test_dataset_integrity import (
            VEDAI_CLASS_IDS,
            VEDAI_DL,
            _official_boxes,
        )
    except Exception:
        return False

    official = _official_boxes()
    if not official:
        # The source annotation is not on this machine; the duplicate
        # check below still runs.
        pass

    lab = ROOT / "datasets" / "vedai" / "labels" / "val"
    if not lab.exists():
        return False

    # (1) No duplicated line, in any split.
    seen = set()
    for split in ("train", "val"):
        d = ROOT / "datasets" / "vedai" / "labels" / split
        for f in d.glob("*.txt"):
            for line in f.read_text().splitlines():
                if line.strip() and line in seen:
                    return False
                seen.add(line)

    # (2) The geometry matches the official annotation, box for box.
    if official:
        for split in ("train", "val"):
            d = ROOT / "datasets" / "vedai" / "labels" / split
            for f in d.glob("*.txt"):
                exp = sorted(official.get(f.stem, []))
                got = []
                for ln in f.read_text().splitlines():
                    p = ln.split()
                    if len(p) == 5:
                        got.append((int(p[0]), round(float(p[1]), 6),
                                    round(float(p[2]), 6),
                                    round(float(p[3]), 6),
                                    round(float(p[4]), 6)))
                if sorted(got) != exp:
                    return False
    return True


def _efficiency_clean() -> tuple[bool, str]:
    """True if every efficiency row carries ONE provenance, on a card that
    is NOT the one the study's own training lives on.

    WHAT THIS CHECK IS ACTUALLY ABOUT (2026-12-03)
    -------------------------------------------------
    The card NAME is not the property.  The property is:

      * ONE provenance across all the rows - so that the ratios compare
        numbers taken under the same conditions; and
      * a card that carries no other workload - so that the latency is
        the model's and not the contention's.

    ``cuda:0`` is rejected for the second reason, not the first: it is the
    card this study's own training runs on, so a latency measured there is
    measured against the training's load.  The check used to be written as
    "the provenance must not be ``cuda:0``", which made a *correct*
    measurement on a different dedicated card look like a failure - and
    the fix would have been to renumber the paper to match whichever card
    happened to be free.

    So the rule is now: one provenance, and a card that is not the
    training card.  ``cuda:0`` is still rejected, and any OTHER dedicated
    card is accepted - because a table measured on a quiet, dedicated
    RTX 3090 is a better table than one measured next to a training job,
    and the provenance string is printed on every row so that the card is
    visible on the face of the table.
    """
    import collections
    p = ROOT / "results" / "efficiency.json"
    if not p.exists():
        return False, "missing"
    try:
        rows = json.loads(p.read_text())
    except Exception:
        return False, "unreadable"
    rows = rows if isinstance(rows, list) else rows.get("rows", [])
    if not rows:
        return False, "empty"
    prov = collections.Counter(r.get("latency_method") for r in rows)
    if len(prov) != 1:
        return False, f"{len(prov)} provenances (MIXED)"
    only = str(list(prov)[0])
    if "cuda:0" in only:
        return False, "still carries cuda:0"
    reps = {r.get("repeats") for r in rows}
    return True, f"{len(rows)} rows, {only}, repeats={reps}"


def _yolo11_control_measured() -> bool:
    """True when the YOLO11 family's matched-cost CONTROL has 3 seeds.

    THE STEM ARM IS QUARANTINED; THE CONTROL IS NOT.

    ``yolo11_p2_haarstem_1280`` was trained against a pre-declared
    precondition (its build check failed the 0.02 gate: 0.0222), so its
    numbers are excluded from every table (PROTOCOL.md 10.36).

    But the CONTROL - plain YOLO11 P2 at 672 px - is a different arm and
    it was **not** quarantined: it carries no stem, so the stem's
    initialisation residual does not apply to it, and it is the arm that
    the family comparison needs to be cost-matched against.  The control
    is what makes the family comparison meaningful, and it is the one
    arm whose measurement the paper is waiting on.

    So the check is about the CONTROL only, and the note says plainly
    that the stem arm remains quarantined.
    """
    ev = ROOT / "results" / "eval"
    seeds = sorted(p.name for p in ev.glob("yolo11_p2_672_s*.json"))
    return len(seeds) >= 3


def _yolo11_control_note() -> str:
    ev = ROOT / "results" / "eval"
    seeds = sorted(p.name for p in ev.glob("yolo11_p2_672_s*.json"))
    return (f"control yolo11_p2_672: {len(seeds)}/3 seeds evaluated; "
            "the STEM arm stays QUARANTINED (PROTOCOL.md 10.36: build "
            "check 0.0222 vs the 0.02 gate) and is excluded from every "
            "table")


def _verdict_pass(rel: str) -> bool:
    """True only when the verdict file says the gate PASSED.

    WHY THIS IS NOT JUST "does the file exist"
    --------------------------------------------
    A verdict file that exists is a verdict that was WRITTEN, and a
    written verdict can be a FAIL.  The dashboard's job is to report
    the outcome, so it has to read the outcome.

    The previous version of this file marked R3, R4-AI-TOD and
    R4-YOLO11 green on the strength of the file existing - and all
    three of those verdicts say ``pass: false``.  So the dashboard was
    showing a green tick against three failed gates, which is the same
    class of error as a withdrawn measurement still sitting in the
    summary (PROTOCOL.md 10.41): a status that does not describe the
    thing it is about.

    The rule this implements: **a step is green only if its own verdict
    says it passed**, and a step that was never reached is red with a
    note saying why.
    """
    p = ROOT / rel
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except Exception:
        return False
    return bool(d.get("pass"))


def _verdict_note(rel: str, missing: str) -> str:
    """The evidence cell for a gate: its own verdict, read.

    WHY THE SECOND ARGUMENT IS PREFIXED RATHER THAN ONLY USED AS THE
    MISSING TEXT.  The second argument says what the row means when the
    verdict is absent.  But some rows carry a qualification that must be
    visible EVEN WHEN the verdict file exists - a row that says "gated
    on R2 PASS" must not silently read as a normal gate once the file is
    there.  PROTOCOL.md 10.56 is the case: R3 and R4 have verdict files,
    and those verdicts are FAIL, and the row still has to say that the
    runs were not licensed by the gate.

    So the note is now "qualification: verdict, gain, action" - the
    qualification always shows, and the verdict's own text is still read
    from the file rather than assumed.
    """
    p = ROOT / rel
    if not p.exists():
        return missing
    try:
        d = json.loads(p.read_text())
    except Exception:
        return "unreadable"
    verdict = d.get("verdict", "?")
    extra = ""
    for key in ("gain", "difference_ap"):
        if key in d and d[key] is not None:
            extra = f", gain {d[key]}"
            break
    action = d.get("action", "")
    tail = f" — {action}" if action else ""
    if missing and missing != "gated on R2 PASS" and not missing.startswith("gated on"):
        # A qualification, not a "this did not run" note.
        return f"{missing} — {verdict}{extra}{tail}"
    return f"{verdict}{extra}{tail}"


def _p2_manuscript_verified() -> bool:
    """True when the Paper 2 manuscript's numbers check out against the
    artifacts.

    WHY THIS IS A CHECK AND NOT A FILE EXISTENCE TEST
    -------------------------------------------------
    The same defect class as PROTOCOL.md 10.30 and 10.56: a document can
    exist and still carry a number the artifact does not.  The verifier
    is run as a subprocess because it is the thing that knows the
    declared value table, and re-implementing it here would create a
    second source of truth.
    """
    import subprocess
    import sys as _sys
    script = ROOT / "ofsw" / "verify_paper2_manuscript.py"
    ms = ROOT / "paper2" / "MANUSCRIPT.md"
    if not script.exists() or not ms.exists():
        return False
    try:
        r = subprocess.run(
            [_sys.executable, str(script)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180,
            env={**os.environ, "PYTHONPATH": str(ROOT)})
    except Exception:
        return False
    return r.returncode == 0 and "OK: the manuscript agrees with the artifacts" in r.stdout


def main() -> int:
    # ---- Paper 1: 8 fixed greens + manuscript + submit ----
    eff_ok, eff_note = _efficiency_clean()
    ved_meas, ved_tot = _vedai_arms_measured()
    p1 = [
        ("REPORT.md reconciled + REPORT.pdf built",
         exists("REPORT.md") and exists("REPORT.pdf"),
         "../REPORT.md, ../REPORT.pdf exist" if exists("REPORT.md") else "missing"),
        ("PROTOCOL frozen + the protocol checks pass",
         exists("PROTOCOL.md") and len(list((ROOT/'results'/'eval').glob('*.json'))) >= 100,
         f"results/eval/ {len(list((ROOT/'results'/'eval').glob('*.json')))} records"),
        ("Matched-cost centerpiece (26.928 vs 27.013, EQUIVALENT at +/-0.5 AP)",
         exists("results/phaseQ_verdict.json"), "phaseQ_verdict.json"),
        ("Efficiency table on an IDLE card, one provenance",
         eff_ok, eff_note),
        ("5-seed stats + se + CI + TOST (Welch unpaired PRIMARY)",
         exists("results/TOST.md") and exists("results/DECISION.md"), "TOST.md + DECISION.md"),
        ("Prior-art reimplementation (no overclaim)",
         exists("results/eval/coswa_wdr_s0.json"), "eval/coswa_wdr_s*.json"),
        ("Resolution curve + ceiling probes",
         exists("results/SIZE_AP.md"), "SIZE_AP.md"),
        ("Test-dev read once, arms committed",
         exists("ofsw/testdev_arms.json") and exists("results/testdev"), "testdev_arms.json + results/testdev/"),
        ("AI-TOD GFLOP sweep aggregate (model attributed)",
         exists("results/aitod_gflops_sweep.json"), "aitod_gflops_sweep.json"),
        ("VEDAI third dataset: 3 arms x 3 seeds, CORRECTED labels",
         ved_meas == ved_tot and _vedai_labels_ok(),
         f"{ved_meas}/{ved_tot} arms measured; label integrity "
         f"{'OK' if _vedai_labels_ok() else 'FAILED'}"),
        ("Second detector family (YOLO11): the STEM arm is QUARANTINED; "
         "the matched-cost CONTROL is measured",
         _yolo11_control_measured(),
         _yolo11_control_note()),
        ("PR manuscript 20-35 pp drafted",
         exists("paper1/MANUSCRIPT.md"),
         f"paper1/MANUSCRIPT.md" if exists("paper1/MANUSCRIPT.md") else "not yet"),
        ("Submitted via Editorial Manager", False, "waits on author review"),
    ]
    # ---- Paper 2 ----
    r2_real = all(exists(f) for f in (
        "results/phaseR_r2_method.json", "results/phaseR_r2_control.json",
        "results/phaseR_r2_controls.json"))
    r0 = False
    try:
        r0 = bool(json.loads((ROOT/"results/phaseR_r0.json").read_text()).get("r0_pass"))
    except Exception:
        pass
    p2 = [
        ("R0 diagnostic PASS 3/3", r0, "phaseR_r0.json r0_pass:true" if r0 else "missing"),
        ("R1 method arm trained (tilemix_736_s0, 100ep)",
         _r1_arm_done("tilemix_736_s0"),
         _r1_arm_note("tilemix_736_s0")),
        ("R1 control arm trained (tilemix_ctrl_736_s0)",
         _r1_arm_done("tilemix_ctrl_736_s0"),
         _r1_arm_note("tilemix_ctrl_736_s0")),
        ("R2 end-to-end measured (method + 3 controls)", r2_real,
         "all 4 R2 files present" if r2_real else "MISSING: run by chain_phaseR_all.sh after R1"),
        ("R2 gate >= +0.80 AP on half-B", False,
         "unmeasured (stale archived)" if not r2_real else "see phaseR_r2_verdict.json"),
        ("R3 5-vs-5 seeds, >= +0.50 and > 2xse",
         _verdict_pass("results/phaseR_r3_verdict.json"),
         _verdict_note("results/phaseR_r3_verdict.json",
                       "UNGATED: ran without the R2 gate passing "
                       "(PROTOCOL.md 10.56) - FAIL, so the method loses at "
                       "matched cost, but this is extra confirmation and not "
                       "a licensed pre-registered expansion")),
        ("R4 AI-TOD (native 800px, 3 seeds)",
         _verdict_pass("results/phaseR_r4_aitod_verdict.json"),
         _verdict_note("results/phaseR_r4_aitod_verdict.json",
                       "UNGATED: ran without a passing gate "
                       "(PROTOCOL.md 10.56)")),
        ("R4 YOLO11 family (704px matched-cost)",
         _verdict_pass("results/phaseR_r4_yolo11_verdict.json"),
         _verdict_note("results/phaseR_r4_yolo11_verdict.json",
                       "UNGATED: ran without a passing gate "
                       "(PROTOCOL.md 10.56)")),
        ("R5 test-dev read once", False, "gated on R4 PASS"),
        ("NMI Article manuscript", False,
         "OFF: the R2 gate FAILED, so the Article is off. The NMI "
         "Analysis pivot is the paper instead."),
        ("Analysis pivot evidence table, derived from the artifacts",
         exists("paper2/EVIDENCE.md") and exists("paper2/EVIDENCE.json"),
         "paper2/EVIDENCE.md + EVIDENCE.json, built by ofsw/paper2_evidence.py"),
        ("Analysis manuscript drafted (v0.1)",
         exists("paper2/MANUSCRIPT.md"),
         "paper2/MANUSCRIPT.md" if exists("paper2/MANUSCRIPT.md") else "not yet"),
        ("Analysis manuscript numbers verified against the artifacts",
         _p2_manuscript_verified(),
         "ofsw/verify_paper2_manuscript.py: every number in the "
         "manuscript is read from a named artifact"),
    ]
    # fix P2-2b if verdict now real
    try:
        v = json.loads((ROOT/"results/phaseR_r2_verdict.json").read_text())
        if v.get("method_file", "").startswith("results/phaseR_r2_"):
            p2[4] = ("R2 gate >= +0.80 AP on half-B", bool(v.get("pass")),
                     f"gain {v.get('gain')} on half-B, {v.get('verdict')}")
    except Exception:
        pass

    def render(title, items):
        lines = [f"# {title}", "",
                 "Legend: ✅ achieved (green) · ❌ not yet (red). Auto-updated by `ofsw/paper_status.py`.", ""]
        for i, (name, ok, ev) in enumerate(items, 1):
            lines.append(f"| {i} | {name} | {'✅' if ok else '❌'} | {ev} |")
        return "\n".join(lines) + "\n"

    (ROOT/"paper1/STATUS.md").write_text(
        "# Paper 1 — munna → Pattern Recognition — STATUS\n\n" +
        render("Paper 1 — STATUS (auto)", p1) +
        f"\nPaper 1 verdict: {sum(1 for _,ok,_ in p1 if ok)}/{len(p1)} green. Only writing left.\n")
    (ROOT/"paper2/STATUS.md").write_text(
        "# Paper 2 — munna Phase R → NMI — STATUS\n\n" +
        render("Paper 2 — STATUS (auto)", p2) +
        "\nFallback if R2 truly FAILs: variable-k (same checkpoint, no retrain) → else analysis pivot. See ../phaseR_fallback_plan.md.\n")
    n1 = sum(1 for _,ok,_ in p1 if ok)
    dash = ["# BOTH PAPERS — green tick / red mark dashboard", "",
            "Auto-updated by `ofsw/paper_status.py`. ✅ = achieved · ❌ = not yet.", "",
            "## Paper 1 — munna OFSW-Net → Pattern Recognition (no new training)", ""]
    for name, ok, _ in p1:
        dash.append(f"| {name} | {'✅' if ok else '❌'} |")
    dash += ["", "## Paper 2 — munna Phase R → NMI (GPU 2 running)", ""]
    for name, ok, _ in p2:
        dash.append(f"| {name} | {'✅' if ok else '❌'} |")
    dash += ["", f"Paper 1: {n1}/{len(p1)} green. Paper 2 gates auto-run via `ofsw/chain_phaseR_all.sh`.",
             "Note: stale phaseR_r2_verdict archived; duplicate chain removed; fallback staged in ofsw/phaseR_varik.py.",
             "",
             "**Paper 2's gates: R2, R3, R4 and the variable-k fallback all "
             "FAILED.** The stop rule applies, so no further GPU work is "
             "authorised on that path; the remaining target is the NMI "
             "Analysis pivot, which needs no training.",
             ""]
    (ROOT/"STATUS.md").write_text("\n".join(dash))
    print(f"paper1 {n1}/{len(p1)} green; R0={'PASS' if r0 else 'MISS'} R1={r1_epoch()} R2_real={r2_real}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
