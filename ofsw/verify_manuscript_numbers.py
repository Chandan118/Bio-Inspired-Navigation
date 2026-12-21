#!/usr/bin/env python3
"""Cross-check the manuscript's headline numbers against the artifacts.

WHY THIS EXISTS
---------------
The manuscript's own rule is that *"nothing in this document is typed by
hand from memory; where a number appears, it is quoted from the generated
table or from a named artifact, and the artifact is named."*  That rule
is only worth something if it is checked, because a number that was
typed once and never re-checked is exactly how the stale values got in
(the cuda:0 efficiency rows, the 704-px YOLO11 control, the +0.008 AP
gate delta).

So this script takes the small set of numbers that the manuscript's
*conclusions* rest on, recomputes each one from the artifact it claims
to come from, and fails if any of them disagrees.

It is deliberately narrow.  It is not a general markdown linter; it
checks the claims that would change a conclusion if they were wrong.

Usage::

    python3 ofsw/verify_manuscript_numbers.py
    python3 ofsw/verify_manuscript_numbers.py --verbose
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"


def _records() -> list[dict]:
    p = ROOT / "results" / "eval" / "summary.json"
    if not p.exists():
        return []
    return json.loads(p.read_text())


def _arm(recs: list[dict], arm: str, seeds: range = range(5)) -> dict | None:
    """The mean, se and n of one arm over the seeds that exist."""
    vals = []
    for s in seeds:
        for r in recs:
            if r["run"] == f"{arm}_s{s}":
                vals.append(r["map50_95"] * 100)
                break
    if not vals:
        return None
    return {
        "mean": statistics.mean(vals),
        "se": statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0,
        "n": len(vals),
        "values": vals,
    }


def _require(ms: str, needle: str, label: str, problems: list[str]) -> None:
    if needle not in ms:
        problems.append(f"{label}: the manuscript does NOT contain {needle!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not MANUSCRIPT.exists():
        print(f"[verify] FAIL: {MANUSCRIPT} is missing")
        return 1
    ms = MANUSCRIPT.read_text()
    recs = _records()
    if not recs:
        print("[verify] FAIL: results/eval/summary.json is missing or empty")
        return 1

    problems: list[str] = []
    checked: list[str] = []

    # ---- 1. the headline matched-cost pair ----------------------------
    m = _arm(recs, "p2_haarstem_1280")
    c = _arm(recs, "stock_736")
    if m and c:
        d = m["mean"] - c["mean"]
        checked.append(f"the matched-cost difference is {d:+.3f} AP "
                       f"({m['n']} vs {c['n']} seeds)")
        if abs(d - (-0.085)) > 0.002:
            problems.append(
                f"the headline difference is {d:+.3f} AP, but the manuscript "
                f"reports -0.085 AP")
        _require(ms, "−0.085 AP", "the headline difference", problems)
        _require(ms, "26.93 AP", "the method's headline AP", problems)
        _require(ms, "27.01 AP", "the control's headline AP", problems)
    else:
        problems.append("the headline matched-cost pair is not measured")

    # ---- 2. the AI-TOD loss -------------------------------------------
    m_aitod = _arm(recs, "p2_haarstem_1280aitod", range(3))
    c_aitod = _arm(recs, "stock_736aitod", range(3))
    if m_aitod and c_aitod:
        d = c_aitod["mean"] - m_aitod["mean"]
        checked.append(f"the AI-TOD loss is {d:.2f} AP")
        if abs(d - 2.704) > 0.01:
            problems.append(
                f"the AI-TOD loss is {d:.2f} AP, but the manuscript reports "
                f"2.70 AP")
        _require(ms, "2.70 AP", "the AI-TOD loss", problems)

    # ---- 3. the efficiency table's provenance --------------------------
    eff = ROOT / "results" / "efficiency.json"
    if eff.exists():
        rows = json.loads(eff.read_text())
        rows = rows if isinstance(rows, list) else rows.get("rows", [])
        prov = {r.get("latency_method") for r in rows}
        reps = {r.get("repeats") for r in rows}
        checked.append(f"the efficiency table has {len(rows)} rows, "
                       f"provenance={prov}, repeats={reps}")
        if len(prov) != 1:
            problems.append(f"the efficiency table has {len(prov)} "
                            f"provenances: {prov}")
        elif "cuda:0" in str(list(prov)[0]):
            problems.append("the efficiency table still carries cuda:0 "
                            "measurements")
        if reps != {100}:
            problems.append(f"the efficiency rows carry repeats={reps}, "
                            f"not 100")
        if "cuda:0 |" in ms:
            problems.append("the manuscript's Table 9 still contains a "
                            "cuda:0 row")
        # The manuscript's Table 9 must name the SAME card the artifact
        # was measured on.  It used to hard-code "cuda:2", which made a
        # correct measurement on any other dedicated card look like a
        # failure - and the fix would have been to renumber the paper to
        # match whichever card happened to be free, which is the wrong
        # direction.  What matters is that the manuscript and the
        # artifact AGREE, and that the card is not the training card.
        #
        # The card is read out of the artifact's own provenance string.
        prov_card = ""
        if len(prov) == 1:
            prov_card = str(list(prov)[0]).split("cuda:")[-1].strip()
        if prov_card:
            if f"cuda:{prov_card} |" not in ms:
                problems.append(
                    f"the manuscript's Table 9 does not name the card the "
                    f"artifact was measured on (cuda:{prov_card})")
            else:
                checked.append("the manuscript's Table 9 names the same "
                               f"card the artifact was measured on "
                               f"(cuda:{prov_card})")
        # the latency of the method vs the control
        def _lat(variant):
            for r in rows:
                if r.get("variant") == variant:
                    return r.get("latency_ms_median")
            return None
        lm, lc = _lat("p2_haarstem_1280"), _lat("stock_736")
        if lm and lc:
            checked.append(f"the method's median latency is {lm:.2f} ms and "
                           f"the control's is {lc:.2f} ms")
            if lm <= lc:
                problems.append(
                    "the manuscript claims the method is dominated on "
                    f"latency, but its median latency ({lm:.2f}) is not "
                    f"above the control's ({lc:.2f})")
    else:
        problems.append("results/efficiency.json is missing")

    # ---- 4. the AI-TOD sweep's model attribution ----------------------
    sweep = ROOT / "results" / "aitod_gflops_sweep.json"
    if sweep.exists():
        d = json.loads(sweep.read_text())
        runs = {r.get("model_run") for r in d.get("rows", [])}
        checked.append(f"the AI-TOD sweep's rows all name {runs}")
        if len(runs) != 1:
            problems.append(f"the AI-TOD sweep names {len(runs)} different "
                            f"models: {runs}")
        missing = [r.get("source_artifact") for r in d.get("rows", [])
                   if not (ROOT / str(r.get("source_artifact"))).exists()]
        if missing:
            problems.append(f"the AI-TOD sweep cites artifacts that do not "
                            f"exist: {missing}")
    else:
        problems.append("results/aitod_gflops_sweep.json is missing")

    # ---- 5. the equivalence test's primary is unpaired ----------------
    #
    # THE MARGIN IS IN AP POINTS, SO THE VALUES MUST BE TOO.  The
    # evaluator records mAP50-95 as a FRACTION, and the protocol's
    # margin is +/-0.5 AP *points*.  Mixing the two makes every arm
    # look trivially equivalent, which is a bug this script exists to
    # catch rather than to commit.
    from ofsw.tost import _t_cdf, _t_ppf, _t_sf
    import numpy as np
    a = np.asarray([r["map50_95"] * 100 for r in recs
                    if re.fullmatch(r"p2_haarstem_1280_s\d", r["run"])])
    b = np.asarray([r["map50_95"] * 100 for r in recs
                    if re.fullmatch(r"stock_736_s\d", r["run"])])
    if len(a) >= 2 and len(b) >= 2:
        margin = 0.5
        n1, n2 = len(a), len(b)
        dd = a.mean() - b.mean()
        v1, v2 = a.var(ddof=1), b.var(ddof=1)
        se = float(np.sqrt(v1 / n1 + v2 / n2))
        df = float((v1 / n1 + v2 / n2) ** 2 /
                   ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)))
        p_lo = float(_t_sf((dd + margin) / se, df))
        p_hi = float(_t_cdf((dd - margin) / se, df))
        p_tost = max(p_lo, p_hi)
        checked.append(f"the unpaired Welch TOST gives p = {p_tost:.4f} "
                       f"on {df:.2f} df")
        if not (0.0005 < p_tost < 0.005):
            problems.append(f"the unpaired Welch TOST is p = {p_tost:.4f}; "
                            f"the manuscript reports 0.0013")
        if "**Welch (unpaired)** | **PRIMARY**" not in ms:
            problems.append("the manuscript's Table 2 does not mark the "
                            "unpaired Welch test as PRIMARY")

    # ---- 6. no PENDING markers left -----------------------------------
    n_pending = ms.count("[PENDING")
    checked.append(f"the manuscript carries {n_pending} [PENDING] markers")
    if n_pending:
        problems.append(f"the manuscript still carries {n_pending} "
                        f"[PENDING] markers")

    # ---- 6b. the record count in the preamble is derived, not typed ----
    #
    # The preamble says "N evaluation records".  When the VEDAI and YOLO11
    # arms were added, that number went stale (197 -> 215) and nothing
    # complained: the count is a claim about the artifact, so it is
    # checked against the artifact exactly like the other numbers are.
    m_recs = re.search(r"\*\*Status of the arms\.\*\*\s*(\d+)\s+evaluation"
                        r"\s+records", ms)
    if m_recs:
        said = int(m_recs.group(1))
        actual = len(recs)
        checked.append(f"the preamble says {said} evaluation records and the "
                       f"summary carries {actual}")
        if said != actual:
            problems.append(
                f"the preamble says {said} evaluation records but "
                f"results/eval/summary.json carries {actual}")
    else:
        problems.append("the preamble does not state the number of "
                        "evaluation records, so it cannot be checked")

    # ---- 7. the Highlights obey Elsevier's 85-character limit -----------
    try:
        from ofsw.make_highlights import bullets_from, check
        bullets = bullets_from(ms)
        hp = check(bullets)
        if hp:
            problems.extend(f"the Highlights: {p}" for p in hp)
        else:
            checked.append(f"the Highlights: {len(bullets)} bullets, all "
                           f"within 85 characters")
    except Exception as e:  # pragma: no cover
        problems.append(f"the Highlights could not be checked: {e}")

    # ---- 8. the abstract fits the 250-word limit -----------------------
    m = re.search(r"##\s*Abstract\s*\n(.*?)\n##", ms, re.S)
    if m:
        words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\u2019\-\.]*",
                               m.group(1)))
        checked.append(f"the abstract is {words} words")
        if words > 250:
            problems.append(f"the abstract is {words} words; the limit is 250")
    else:
        problems.append("the manuscript has no Abstract section")

    # ---- 9. the VEDAI labels are geometrically correct -----------------
    try:
        from ofsw.paper_status import _vedai_labels_ok
        ok = _vedai_labels_ok()
        checked.append("the VEDAI labels are geometrically correct"
                       if ok else "the VEDAI labels are WRONG")
        if not ok:
            problems.append("the VEDAI labels are not geometrically correct")
    except Exception as e:
        problems.append(f"the VEDAI labels could not be checked: {e}")

    # ---- 9b. every citation resolves to a reference ------------------
    #
    # A citation that points at nothing is invisible to a reader and
    # fatal to a copy-editor, and a reference that is never cited is
    # dead weight.  Both are mechanical to check, so they are checked.
    #
    # The TENSOR SHAPE is excluded explicitly: the manuscript quotes a
    # RuntimeError message, ``shape '[4, 132, 384]' is invalid``, and
    # that is a shape, not a citation.  The exclusion is narrow - only
    # the three-number form, which no citation uses.
    ref_section = ms.split("## References", 1)
    if len(ref_section) == 2:
        tail = ref_section[1]
        # The reference LIST is the numbered lines; everything after the
        # list (the figures/tables indexes, the data statement) is still
        # body text and may cite references.  So the body is the whole
        # manuscript with the reference LIST removed, not the text before
        # the References heading - the data-availability statement sits
        # after it and cites the dataset papers.
        list_end = re.search(r"^##\s", tail, re.M)
        ref_list = tail[:list_end.start()] if list_end else tail
        body = ref_section[0] + (tail[list_end.start():] if list_end else "")
        defined = set(int(x) for x in re.findall(r"^\[(\d+)\]", ref_list, re.M))
        cited = set()
        for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", body):
            for one in grp.split(","):
                cited.add(int(one.strip()))
        # drop the tensor-shape false positive
        cited = {c for c in cited if not (c in (132, 384) and
                                          "[4, 132, 384]" in body)}
        dangling = sorted(cited - defined)
        uncited = sorted(defined - cited)
        checked.append(f"{len(defined)} references defined, "
                       f"{len(cited)} cited, {len(dangling)} dangling")
        if dangling:
            problems.append(f"the manuscript cites reference(s) that are not "
                            f"defined: {dangling}")
        if uncited:
            problems.append(f"reference(s) defined but never cited: {uncited}")
    else:
        problems.append("the manuscript has no References section")

    # ---- 9c. the table index matches the in-text labels ----------------
    #
    # The manuscript numbers its tables twice: once at the point of use
    # ("**Table 7** (generated)") and once in the index at the end.  A
    # table that was added, moved or renumbered leaves one of the two
    # stale, and a reader who follows the index lands on the wrong
    # table.  Both lists are mechanical, so they are compared.
    in_text = [int(m.group(1))
               for m in re.finditer(r"\*\*Table (\d+)\*\*", ms)]
    if "## Tables" in ms:
        idx = ms.split("## Tables", 1)[1]
        # the index's own rows, before the next heading
        nxt = re.search(r"^##\s", idx, re.M)
        if nxt:
            idx = idx[:nxt.start()]
        indexed = [int(m.group(1))
                   for m in re.finditer(r"^\|\s*(\d+)\s*\|", idx, re.M)]
    else:
        indexed = []
        problems.append("the manuscript has no '## Tables' index")

    if in_text != sorted(in_text):
        problems.append(f"the in-text table labels are not in ascending "
                        f"order: {in_text}")
    if indexed and indexed != list(range(1, len(indexed) + 1)):
        problems.append(f"the table index does not number consecutively "
                        f"from 1: {indexed}")
    missing_from_index = sorted(set(in_text) - set(indexed))
    if missing_from_index:
        problems.append(f"table(s) used in the text but absent from the "
                        f"index: {missing_from_index}")
    checked.append(f"{len(in_text)} tables labelled in the text, "
                   f"{len(indexed)} in the index")
    if in_text == indexed:
        checked.append("the table index and the in-text labels agree")

    # ---- 9d. the figure index is complete and real ----------------------
    #
    # The manuscript indexes its figures, and the index is generated
    # into figures/ by the same script that draws them.  A figure that
    # exists but is not indexed will never be found by a reader; an
    # index that names a figure that does not exist sends them to a
    # broken reference.  Both are checked here, and the index is
    # compared against figures/README.md, which is the authoritative
    # description and is itself generated.
    fig_dir = ROOT / "figures"
    if fig_dir.is_dir():
        on_disk = {p.name for p in fig_dir.glob("fig*.png")}
        indexed_files = set(re.findall(r"`figures/(fig[0-9a-z_]+\.png)`", ms))
        missing_on_disk = sorted(indexed_files - on_disk)
        not_indexed = sorted(on_disk - indexed_files)
        if missing_on_disk:
            problems.append(f"the figure index names file(s) that do not "
                            f"exist: {missing_on_disk}")
        if not_indexed:
            problems.append(f"figure file(s) exist but are not indexed in "
                            f"the manuscript: {not_indexed}")
        checked.append(f"{len(indexed_files)} figures indexed, "
                       f"{len(on_disk)} figure files on disk")

        readme = fig_dir / "README.md"
        if readme.exists():
            readme_files = set(re.findall(r"^\| `(fig[0-9a-z_]+\.png)`",
                                          readme.read_text(), re.M))
            if readme_files != on_disk:
                problems.append(
                    f"figures/README.md and the figures directory disagree: "
                    f"README-only={sorted(readme_files - on_disk)}, "
                    f"disk-only={sorted(on_disk - readme_files)}")
            else:
                checked.append("figures/README.md indexes every figure file")
    else:
        problems.append("the figures directory does not exist")

    # ---- 9e. the pre-registration table is real -----------------------
    #
    # §3.7 tells the reader that the +-0.5 AP margin was declared before
    # the measurement, and backs it with a table of dated commits.  A
    # reviewer is entitled to run those hashes, so the table is checked
    # here: every commit it names must EXIST, and every file it names
    # must have been present in that commit with the claimed content.
    #
    # A pre-registration table that cites a hash which does not resolve
    # is worse than no table at all, because it looks like evidence.
    import subprocess
    pr_rows = re.findall(
        r"^\|\s*([^|]*?)\s*\|\s*`([^`]+?)`[^|]*\|\s*(\d{4}-\d{2}-\d{2})\s*"
        r"\(`([0-9a-f]{7,})`\)\s*\|",
        ms, re.M)
    if pr_rows:
        bad = []
        for what, where, date, hsh in pr_rows:
            try:
                show = subprocess.run(
                    ["git", "show", f"{hsh}:{where}"],
                    capture_output=True, text=True, timeout=30)
            except Exception:
                bad.append(f"{hsh} ({what}): git show failed")
                continue
            if show.returncode != 0:
                bad.append(f"{hsh} ({what}): {where} does not exist in "
                           f"that commit")
                continue
            try:
                got = subprocess.run(
                    ["git", "show", "-s", "--format=%ad", "--date=short",
                     hsh], capture_output=True, text=True, timeout=30).stdout.strip()
            except Exception:
                got = ""
            if got and got != date:
                bad.append(f"{hsh} ({what}): the table says {date}, "
                           f"the commit says {got}")
        checked.append(f"{len(pr_rows)} pre-registration commits verified")
        if bad:
            problems.append("the pre-registration table does not hold up: "
                            + "; ".join(bad))
    else:
        checked.append("no pre-registration table found to verify")

    # ---- 9f. the cost-ratio claims have the right sign -----------------
    #
    # The manuscript says the method is slower and more energy-hungry
    # than its matched control.  That sentence was once written with the
    # two reversed - the control is the cheaper one, so a sentence that
    # attributes the advantage to the control must say "the control is
    # faster", and a sentence that attributes the disadvantage to the
    # method must say "the method uses MORE energy".
    #
    # The sign of a ratio claim is the kind of thing that survives
    # proofreading, so it is checked against the artifact instead.
    try:
        eff = json.loads((ROOT / "results" / "efficiency.json").read_text())
        erows = eff if isinstance(eff, list) else eff.get("rows", [])
        em = {r.get("variant"): r for r in erows if isinstance(r, dict)}
        meth, ctrl = em.get("p2_haarstem_1280"), em.get("stock_736")
        if meth and ctrl:
            mlat = float(meth["latency_ms_median"])
            clat = float(ctrl["latency_ms_median"])
            # the method must be the SLOWER one, by roughly 19 %
            slower_pct = (mlat - clat) / clat * 100
            if not (10 < slower_pct < 30):
                problems.append(
                    f"the method's batch-1 latency is {mlat:.2f} ms against "
                    f"the control's {clat:.2f} ms, i.e. {slower_pct:.1f} % "
                    f"slower; the manuscript claims 19 %")
            checked.append(
                f"the method is {slower_pct:.1f} % slower at batch 1 than "
                f"the control ({mlat:.2f} vs {clat:.2f} ms)")

            # the energy claim, when the artifact carries energy at all
            #
            # **A MISSING ENERGY ROW IS A FAILURE, NOT A SKIP**
            # (2026-12-02, PROTOCOL.md 10.46).  This used to be a soft
            # skip: "no energy rows in the artifact, so the energy claim
            # is not checked here".  And that is exactly how the
            # manuscript kept a claim with no backing: the
            # re-measurement script dropped the energy rows (it did not
            # pass --energy), and from then on the checker was silent
            # about the claim it could no longer check.
            #
            # A claim that cannot be checked is a claim that must not be
            # made.  So if the manuscript asserts an energy comparison
            # and the artifact does not carry the energy, this FAILS.
            #
            # **AND THE OTHER DIRECTION MATTERS TOO** (2026-12-02,
            # PROTOCOL.md 10.51).  The artifact carrying energy is not
            # itself a claim: the energy rows can exist for the table
            # and the figures without the manuscript quoting a ratio.
            # So the check is now driven by the MANUSCRIPT, not by the
            # artifact:
            #
            #   * the manuscript makes an energy comparison and the
            #     artifact carries the energy -> the ratio is checked;
            #   * the manuscript makes an energy comparison and the
            #     artifact does NOT -> FAILURE (unchanged);
            #   * the manuscript makes NO energy comparison -> there is
            #     nothing to check, whatever the artifact carries.
            #
            # The third case used to be unreachable in a way that
            # mattered: the check ran the ratio comparison whenever the
            # artifact had energy, so a clean re-measurement with
            # --energy would have made the checker FAIL on a
            # manuscript that had deliberately stopped claiming energy.
            men = meth.get("energy_j_per_image")
            cen = ctrl.get("energy_j_per_image")
            claims_energy = bool(re.search(
                r"(?:uses?|consumes?)\s*\**\s*(?:\d+\s*%\s*\**\s*)?"
                r"(?:less|more)\s*\**\s*energy", ms, re.I))
            if claims_energy and men is not None and cen is not None:
                more_pct = (men - cen) / cen * 100
                if more_pct <= 0:
                    problems.append(
                        f"the method's energy is {men:.3f} J/img against the "
                        f"control's {cen:.3f} J/img, i.e. {more_pct:.1f} %; "
                        f"the manuscript claims the method uses MORE energy")
                checked.append(
                    f"the method uses {more_pct:.1f} % more energy per image "
                    f"than the control")
            elif claims_energy:
                problems.append(
                    "the manuscript makes an energy comparison, but "
                    "results/efficiency.json carries no energy measurement, "
                    "so the claim has no backing. Re-measure the efficiency "
                    "table with --energy, or remove the claim.")
            elif men is not None and cen is not None:
                # The artifact carries energy and the manuscript does not
                # quote a ratio.  That is allowed - the energy column is
                # in the generated table and in the figures - and it is
                # REPORTED, so that the reader of the log can see the
                # measurement exists and was deliberately not quoted.
                checked.append(
                    f"the efficiency artifact carries an energy measurement "
                    f"({men:.3f} J/img for the method, {cen:.3f} for the "
                    f"control) and the manuscript makes no energy "
                    f"comparison, so there is no ratio to check")
            else:
                checked.append("no energy rows in the efficiency artifact, "
                               "and the manuscript makes no energy claim")

            # and the prose must not claim the opposite.
            #
            # The check resolves the SUBJECT of each cost claim rather
            # than matching a fixed phrase.  The subtlety is that a
            # comparison has two arms in it, and the wrong one is easy
            # to pick: in "the method is 19 % slower THAN THE CONTROL,
            # and it uses 17 % more energy", the arm nearest before the
            # claim is the control, but the arm nearest before the
            # VERB is the method.  So a "than the <arm>" clause is
            # stripped out before the subject is resolved - that clause
            # names the comparison TARGET, not the subject.
            def _subject(text: str, verb_at: int) -> str | None:
                """The arm that the claim is about, or None."""
                before = text[max(0, verb_at - 220):verb_at]
                # drop the comparison TARGET: "than the control"
                before = re.sub(r"than\s+(?:the\s+)?"
                                r"(?:method|candidate|control|matched|stock)\w*",
                                "", before, flags=re.I)
                mref = before.rfind("method")
                cref = max(before.rfind("control"), before.rfind("matched"),
                           before.rfind("stock"))
                if mref < 0 and cref < 0:
                    return None
                return "method" if mref > cref else "control"

            for m in re.finditer(
                    r"(?:uses?|consumes?)\s*\**\s*(?:\d+\s*%\s*\**\s*)?"
                    r"(?P<dir>less|more)\s*\**\s*energy",
                    ms, re.I):
                subject = _subject(ms, m.start())
                if subject is None:
                    continue
                less = m.group("dir").lower() == "less"
                if subject == "method" and less:
                    problems.append(
                        "the manuscript says the METHOD uses less energy "
                        "than the control, but the method is the "
                        "energy-hungrier one")
                if subject == "control" and not less:
                    problems.append(
                        "the manuscript says the CONTROL uses more energy "
                        "than the method, but the control is the cheaper one")

            for m in re.finditer(
                    r"\*\*?\s*(?:\d+\s*%\s*)?(?P<dir>faster|slower)\*\*",
                    ms, re.I):
                if "batch 1" not in ms[max(0, m.start() - 280):m.start()]:
                    continue
                subject = _subject(ms, m.start())
                if subject is None:
                    continue
                faster = m.group("dir").lower() == "faster"
                # the control is the faster one
                if subject == "method" and faster:
                    problems.append(
                        "the manuscript says the METHOD is faster than the "
                        "control at batch 1, but the control is the faster one")
                if subject == "control" and not faster:
                    problems.append(
                        "the manuscript says the CONTROL is slower than the "
                        "method at batch 1, but the control is the faster one")
    except Exception as e:
        problems.append(f"the cost-ratio claims could not be checked: {e}")

    # ---- 9f2. the matched arms' TensorRT latency ------------------------
    #
    # The manuscript quotes the matched arms' TensorRT fp16 latency, and
    # the artifact that carries it was RE-MEASURED on 2026-12-04 because
    # the previous one carried no provenance at all - no card, no idle
    # check, no method (PROTOCOL.md 10.59).  Every arm in the old file
    # was 18-32 % faster than its re-measurement, which is the signature
    # of a less-loaded card, and the method-to-control RATIO moved from
    # 1.701x to 1.828x.
    #
    # So the quoted numbers must come from the artifact that has a
    # provenance, and the OLD numbers must not survive anywhere in the
    # manuscript.  Both are checked here, because a number that was
    # correct last week and is not correct today is exactly the defect
    # class this whole apparatus exists to catch (PROTOCOL.md 10.30).
    try:
        # The re-measurement's artifact is kept under a name that says
        # what its status is: it was taken on an idle card attached to a
        # LOADED host, so it is rejected for absolute latency and only
        # its RATIO is quotable (PROTOCOL.md 10.59).
        _candidates = [
            ROOT / "results" / "matched_trt_latency.json",
            ROOT / "results" / "matched_trt_latency.loadedhost.rejected.json",
        ]
        _trt_path = next((c for c in _candidates if c.is_file()), None)
        if _trt_path is None:
            problems.append("no matched-arms TensorRT artifact is present, so "
                            "the TensorRT latency claims cannot be checked")
        else:
            _trt = json.loads(_trt_path.read_text())
            _tm = _trt.get("measurements", {})
            _meth_t = _tm.get("p2_haarstem_1280_s0_fp16", {})
            _ctrl_t = _tm.get("stock_736_s0_fp16", {})
            if _meth_t and _ctrl_t:
                _ml = float(_meth_t["latency_ms_median"])
                _cl = float(_ctrl_t["latency_ms_median"])
                _ratio = _ml / _cl
                # the method must be the slower one
                if _ratio <= 1.0:
                    problems.append(
                        f"the TensorRT latencies give the method {_ml:.2f} ms "
                        f"against the control's {_cl:.2f} ms, i.e. a ratio of "
                        f"{_ratio:.3f}x; the manuscript claims the method is "
                        f"SLOWER than the control")
                # **THE RATIO IS THE QUOTABLE QUANTITY** (PROTOCOL.md
                # 10.59).  Neither TensorRT artifact is a clean absolute
                # measurement - the November one carries no provenance at
                # all, and the re-measurement was taken on an idle card
                # attached to a loaded host - so the paper quotes the
                # method-to-control RATIO, which is stable across two
                # cards and two host-load conditions.
                #
                # So the check is on the RATIO, and the manuscript must
                # NOT quote the absolute milliseconds as if they were
                # settled: they are the thing the investigation found
                # unquotable.
                _ratios = re.findall(r"1\.\d{3}\s*[x×]", ms)
                if not _ratios:
                    problems.append(
                        "the manuscript makes the TensorRT cost claim but "
                        "quotes no method-to-control latency RATIO; the "
                        "absolute milliseconds are not quotable "
                        "(PROTOCOL.md 10.59), so the ratio is what must "
                        "appear")
                else:
                    for _r in set(_ratios):
                        _rv = float(_r[:5].replace("x", "").replace("×", ""))
                        if not (1.5 <= _rv <= 2.1):
                            problems.append(
                                f"the manuscript quotes a TensorRT ratio of "
                                f"{_r}; the artifacts give 1.701x (November) "
                                f"and {_ratio:.3f}x (idle-verified), so the "
                                f"quoted ratio is not one of them")
                    checked.append(
                        f"the TensorRT claim is made as a RATIO "
                        f"({'/'.join(sorted(set(_ratios)))}), against "
                        f"1.701x and {_ratio:.3f}x in the two artifacts, "
                        f"and no absolute millisecond is quoted as settled")
                # the SUPERSEDED November numbers must not be quoted as
                # the paper's own measurement
                for _stale in ("7.123 ms", "4.189 ms", "4.473 ms",
                               "4.702 ms"):
                    if _stale in ms:
                        problems.append(
                            f"the manuscript quotes '{_stale}' as a settled "
                            f"number, but the November TensorRT artifact "
                            f"carries no provenance and its absolute "
                            f"milliseconds are not quotable "
                            f"(PROTOCOL.md 10.59)")
    except Exception as e:
        problems.append(f"the TensorRT latency claims could not be checked: {e}")

    # ---- 9g. the qualitative "the tiny band is unchanged" claims -------
    #
    # The manuscript says the tiny band is unchanged in THREE places: the
    # highlights, the introduction and the conclusion.  Those are
    # QUALITATIVE claims - they do not carry a number, so the number
    # checks cannot see them - but they are claims about a DIFFERENCE
    # between two arms, and the difference is measured.
    #
    # So the claim is checked against the artifact: if the manuscript
    # says the tiny band is unchanged, the difference between the
    # baseline's tiny band and the method's must be inside the
    # seed-to-seed spread.  If it is not, the manuscript is asserting
    # something the measurement does not support (PROTOCOL.md 10.50).
    try:
        import statistics as _st

        _sz = ROOT / "results" / "size_ap.json"
        if not _sz.is_file():
            problems.append("results/size_ap.json is missing, so the "
                            "size-band claims cannot be checked")
        else:
            _srecs = json.loads(_sz.read_text())
            _srecs = _srecs if isinstance(_srecs, list) else \
                _srecs.get("records", [])
            _tiny: dict[str, list[float]] = {}
            for _r in _srecs:
                _arm_name = re.sub(r"_s\d+$", "", _r.get("run", ""))
                try:
                    _tiny.setdefault(_arm_name, []).append(
                        float(_r["bands"]["tiny"]["ap"]) * 100.0)
                except (KeyError, TypeError, ValueError):
                    continue

            _b = _tiny.get("baseline_stock", [])
            _m = _tiny.get("haarpar_static", [])
            if not (_b and _m):
                problems.append("the size-wise artifact carries no tiny-band "
                                "measurement for the baseline and the method")
            else:
                _d = _st.mean(_m) - _st.mean(_b)
                _sb = _st.stdev(_b) if len(_b) > 1 else 0.0
                _sm = _st.stdev(_m) if len(_m) > 1 else 0.0
                _se = (_sb ** 2 + _sm ** 2) ** 0.5
                _claims_unchanged = bool(re.search(
                    r"tiny[- ](?:object )?band is unchanged", ms, re.I))
                if _claims_unchanged:
                    if _se > 0 and abs(_d) > _se:
                        problems.append(
                            f"the manuscript says the tiny band is "
                            f"unchanged, but the method's tiny band differs "
                            f"from the baseline's by {_d:+.2f} AP against a "
                            f"seed-to-seed spread of {_se:.2f}")
                    checked.append(
                        f"the manuscript's 'the tiny band is unchanged' claim "
                        f"is supported: {_d:+.2f} AP against a spread of "
                        f"{_se:.2f}")
    except Exception as e:
        problems.append(f"the size-band claims could not be checked: {e}")

    # ---- 10. every running training is declared ------------------------
    try:
        from ofsw.check_running_provenance import check as prov_check
        pr = prov_check()
        checked.append(f"{len(pr['running'])} running training(s), "
                       f"{len(pr['unaccounted'])} undeclared")
        if pr["unaccounted"]:
            problems.append(
                "a running training is not declared in a queue file: "
                + ", ".join(f"pid {r['pid']} {r['variant']}"
                            for r in pr["unaccounted"]))
    except Exception as e:
        problems.append(f"the provenance check could not run: {e}")

    # ---- report --------------------------------------------------------
    for c in checked:
        print(f"[verify] OK   {c}")
    if problems:
        print("[verify] FAIL:")
        for p in problems:
            print(f"[verify]   - {p}")
        return 1
    print("[verify] OK: every checked number agrees with its artifact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
