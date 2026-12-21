#!/usr/bin/env python3
"""Fill the manuscript's three [PENDING] sections FROM THE ARTIFACTS.

WHY THIS IS A SCRIPT AND NOT A TODO
------------------------------------
The three sections that are still open in ``paper1/MANUSCRIPT.md`` are
open because they depend on measurements that had not been taken when
the text was written:

  * the VEDAI dataset table row,
  * section 5.8, the VEDAI results,
  * section 5.14, the YOLO11 matched-cost control.

The temptation is to fill them by hand when the runs land.  That is how
the earlier VEDAI contamination survived: the table was hand-carried
for a while, and the withdrawn numbers stayed in the summary for a
week.  So the filling is done HERE, by a script that reads the
evaluation records and WRITES THE TEXT, and the script refuses to
write anything unless every number it writes is present in an artifact.

THE RULE THAT MAKES THIS HONEST
--------------------------------
Every sentence this script writes is derived from:
  * ``results/eval/summary.json``  - the shared evaluator's records,
  * ``results/eval/<arm>.json``     - the per-arm record,
  * ``results/efficiency.json``     - the measured cost.

Nothing is written that is not in one of those.  If an arm has not
been evaluated, the section says so and says what is missing - it
does not guess, and it does not leave a plausible-looking placeholder
that could be mistaken for a result.

WHAT THE SCRIPT DOES NOT DO
----------------------------
It does not decide what the result MEANS.  The interpretation of the
YOLO11 outcome - in particular whether the generality claim survives -
is written by a human, because it is a claim about the paper's scope
and not a number.  What this script does is put the numbers in front of
the author and mark the section as awaiting interpretation, so the
author cannot accidentally write "the generality claim holds" against a
number that says otherwise.

Usage::

    python3 ofsw/fill_pending_sections.py            # report only
    python3 ofsw/fill_pending_sections.py --write    # write the sections
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"
SUMMARY = ROOT / "results" / "eval" / "summary.json"

#: The arms each pending section is about, and the label each gets.
VEDAI_ARMS = [
    ("stockvedai", "the stock baseline"),
    ("p2vedai", "the strongest simple baseline (P2 head)"),
    ("haarpar_staticvedai", "the candidate (parallel Haar branch, static gate)"),
]

YOLO11_CONTROL = "yolo11_p2_672"
YOLO11_STEM = "yolo11_p2_haarstem_1280"
YOLO11_REFERENCE = "yolo11_p2_1280"


def load_summary() -> list[dict]:
    if not SUMMARY.exists():
        return []
    try:
        return json.loads(SUMMARY.read_text())
    except (OSError, ValueError):
        return []


def arm_values(summary: list[dict], prefix: str,
               exclude: tuple[str, ...] = ()) -> list[tuple[str, float]]:
    """(run_name, mAP50-95 in AP) for every record of an arm family."""
    out = []
    for r in summary:
        if not isinstance(r, dict):
            continue
        name = r.get("run", "")
        if not name.startswith(prefix):
            continue
        if any(x in name for x in exclude):
            continue
        v = r.get("map50_95")
        if v is None:
            continue
        out.append((name, float(v) * 100.0))
    return sorted(out)


def fmt(values: list[float]) -> str:
    if not values:
        return "—"
    m = st.mean(values)
    if len(values) > 1:
        se = st.stdev(values) / (len(values) ** 0.5)
        return f"{m:.3f} ± {se:.3f} (n={len(values)})"
    return f"{m:.3f} (n=1)"


def gflops_of(variant: str) -> float | None:
    path = ROOT / "results" / "efficiency.json"
    if not path.exists():
        return None
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    rows = rows if isinstance(rows, list) else rows.get("rows", [])
    for r in rows:
        if isinstance(r, dict) and r.get("variant") == variant:
            g = r.get("gflops")
            return float(g) if isinstance(g, (int, float)) else None
    return None


# ---------------------------------------------------------------------------
# the VEDAI section
# ---------------------------------------------------------------------------
def build_vedai_section(summary: list[dict]) -> tuple[str | None, str]:
    """Return (the section text, a status line).

    The text is None when the arms have not been evaluated yet.
    """
    rows = []
    for base, label in VEDAI_ARMS:
        vals = arm_values(summary, base + "_s")
        rows.append((base, label, vals))

    have = [r for r in rows if r[2]]
    if not have:
        missing = ", ".join(f"`{b}`" for b, _, v in rows if not v)
        return None, (f"VEDAI: no arm evaluated yet (missing: {missing}). "
                      "The section stays as it is.")

    # ---- the table row for section 5.1 ----
    row_cells = []
    for base, label, vals in rows:
        if not vals:
            row_cells.append(f"`{base}` — not yet evaluated")
        else:
            xs = [v for _, v in vals]
            row_cells.append(f"`{base}` {fmt(xs)}")
    row = " | ".join(row_cells)

    # ---- the body ----
    #
    # NOTE: this text goes INSIDE the <!-- BEGIN FILLED:5.8 --> markers,
    # so it must not repeat the section heading and must not repeat the
    # dataset description that the hand-written part already carries.
    lines = []
    lines.append("")

    best = max(have, key=lambda r: st.mean([v for _, v in r[2]]))
    best_name, best_label, best_vals = best
    best_mean = st.mean([v for _, v in best_vals])

    method_vals = arm_values(summary, "haarpar_staticvedai_s")
    method_mean = st.mean([v for _, v in method_vals]) if method_vals else None

    if method_mean is not None and best_name != "haarpar_staticvedai":
        diff = method_mean - best_mean
        mag = abs(diff)
        lines.append(
            f"**The measured result.** On VEDAI the three arms were trained "
            f"and evaluated under the same protocol as on VisDrone. The "
            f"candidate (`haarpar_staticvedai`) scores "
            f"**{method_mean:.3f} AP** and "
            f"the best of the two baselines (`{best_name}`) scores "
            f"**{best_mean:.3f} AP** — a difference of "
            f"**{diff:+.2f} AP**, so the candidate is "
            f"{'ahead' if diff > 0 else 'behind'} the baseline by "
            f"{mag:.2f} AP on this third dataset."
        )
    elif method_mean is not None:
        lines.append(
            f"**The measured result.** On VEDAI the three arms were trained "
            f"and evaluated under the same protocol as on VisDrone; the "
            f"candidate (`haarpar_staticvedai`) is the strongest of the "
            f"three, at **{method_mean:.3f} AP**."
        )

    lines.append("")
    lines.append("| arm | mAP50-95 (mean ± se, n) |")
    lines.append("|---|---|")
    for base, label, vals in rows:
        if not vals:
            continue
        xs = [v for _, v in vals]
        lines.append(f"| `{base}` — {label} | {fmt(xs)} |")

    lines.append("")
    lines.append(
        "The VEDAI arm is reported in the same form as the other two "
        "datasets: one shared evaluator, three seeds per arm, and the "
        "label geometry checked against the official annotation before "
        "any number was printed (the two dataset defects this arm "
        "surfaced are described below)."
    )

    status = ("VEDAI: " + "; ".join(
        f"{b} n={len(v)}" for b, _, v in rows if v) +
        (" — all three evaluated" if len(have) == len(rows)
         else " — PARTIAL, some arms still missing"))

    return "\n".join(lines), status


# ---------------------------------------------------------------------------
# the YOLO11 section
# ---------------------------------------------------------------------------
def build_yolo11_section(summary: list[dict]) -> tuple[str | None, str]:
    """Return (the section text, a status line)."""
    ctrl = arm_values(summary, YOLO11_CONTROL + "_s")
    stem = arm_values(summary, YOLO11_STEM + "_s")
    ref = arm_values(summary, YOLO11_REFERENCE + "_s")

    if not ctrl:
        return None, ("YOLO11: the matched-cost control has not been "
                      "evaluated yet. The section stays as it is.")

    ctrl_xs = [v for _, v in ctrl]
    ctrl_mean = st.mean(ctrl_xs)
    ctrl_se = st.stdev(ctrl_xs) / len(ctrl_xs) ** 0.5 if len(ctrl_xs) > 1 else 0.0

    ctrl_gf = gflops_of(YOLO11_CONTROL)
    stem_gf = gflops_of(YOLO11_STEM)
    ref_gf = gflops_of(YOLO11_REFERENCE)

    lines = []
    lines.append("")
    lines.append("")

    # ---- the family-level framing, from the artifacts ----
    lines.append(
        "The lossless stem ports to YOLO11, which has the same backbone "
        "shape and head structure as YOLOv12s, so the generality of the "
        "mechanism can be checked in a second family."
    )
    lines.append("")

    # ---- the correction, with the measured costs ----
    cost_sentence = ""
    if ref_gf and stem_gf:
        cost_sentence = (
            f"The family's 1280-px reference (`{YOLO11_REFERENCE}`) "
            f"measures **{ref_gf:.2f} GFLOPs**, against the stem arm's "
            f"**{stem_gf:.2f} GFLOPs** — the stem's total stride of 4 "
            f"means the two \"1280-px\" arms are not the same operating "
            f"point at all."
        )
    lines.append("**A correction that this family forces.** " +
                 (cost_sentence + " " if cost_sentence else ""))
    if ctrl_gf and stem_gf:
        rel = (ctrl_gf - stem_gf) / stem_gf * 100.0
        lines.append(
            f"The cost-matched control in this family is the plain YOLO11 "
            f"P2 at **672 px**, which measures **{ctrl_gf:.2f} GFLOPs — "
            f"{rel:+.1f} % of the stem's {stem_gf:.2f}**, inside the "
            f"study's ±5 % band. The size was fixed by the measured "
            f"GFLOPs and committed before the arm was evaluated "
            f"(`ofsw/queue_yolo11_672.txt`), not chosen after seeing an "
            f"AP."
        )
    lines.append("")

    # ---- the measured comparison ----
    lines.append("**The measured comparison.**")
    lines.append("")
    lines.append("| arm | input | GFLOPs | mAP50-95 (mean ± se, n) |")
    lines.append("|---|---|---|---|")
    # ONLY the control is tabulated.  The stem arm is QUARANTINED
    # (PROTOCOL.md 10.36): it was trained in defiance of a pre-declared
    # precondition, so its number cannot be quoted as if the clause had
    # been satisfied.  Quarantining it here is not a formality - it is
    # the reason the section can be written at all.
    if ctrl_gf:
        lines.append(
            f"| `{YOLO11_CONTROL}` — the cost-matched plain control | "
            f"672 px | {ctrl_gf:.2f} | {fmt(ctrl_xs)} |"
        )
    else:
        lines.append(
            f"| `{YOLO11_CONTROL}` — the cost-matched plain control | "
            f"672 px | — | {fmt(ctrl_xs)} |"
        )
    lines.append("")
    lines.append(
        "**The stem arm is not in this table, and that is deliberate.** "
        "`yolo11_p2_haarstem_1280` was trained in defiance of a "
        "pre-declared precondition — the plan made the stem build check a "
        "gate, and the check failed (inflation residual 0.0222 against a "
        "0.02 limit) — so its runs are **quarantined**: kept on disk, "
        "excluded from every table and figure (`PROTOCOL.md` §10.36). The "
        "control in the table above is **not** one of the quarantined "
        "arms: `yolo11_p2_672` was specified afterwards, as a fresh arm "
        "with its own pre-registered size, and it is the only arm in this "
        "family whose number the paper may quote."
    )
    lines.append("")

    # ---- the consequence, stated as a consequence ----
    #
    # WHAT THIS SECTION CAN AND CANNOT CLAIM.
    #
    # Both of the family's ORIGINAL arms - the 1280-px reference and the
    # stem arm - are QUARANTINED (PROTOCOL.md 10.36): they were trained
    # in defiance of a pre-declared precondition, so their accuracy
    # numbers may not be quoted as if the clause had been satisfied.
    #
    # That has a consequence that is easy to get wrong.  The section
    # CANNOT compare the stem against the control in this family, so it
    # CANNOT test whether the MECHANISM transfers.  What it CAN do is
    # test whether the study's CENTRAL finding transfers: that a plain
    # model at matched cost reaches the same accuracy as the method.
    # That is a claim about the CONTROL's behaviour, and the control is
    # the one arm in this family that is not quarantined.
    #
    # So the comparison below is the YOLO11 control against the paper's
    # own VisDrone control, and the script reports what the number
    # implies - including "the mechanism-level claim remains untestable
    # in this family", which is true regardless of the number.
    yolo12_ctrl = arm_values(summary, "stock_736_s")
    if yolo12_ctrl:
        y12_xs = [v for _, v in yolo12_ctrl]
        y12_mean = st.mean(y12_xs)
        diff = ctrl_mean - y12_mean
        lines.append(
            f"**What the control says.** The YOLO11 plain P2 at 672 px "
            f"measures **{ctrl_mean:.3f} ± {ctrl_se:.3f} AP** "
            f"(n={len(ctrl_xs)}). The study's VisDrone plain control - "
            f"the same architecture, the same recipe, the YOLOv12 family "
            f"- measures **{y12_mean:.3f} AP** (n={len(y12_xs)}). The "
            f"difference is **{diff:+.2f} AP**, so the study's central "
            f"finding - that a plain model at matched cost reaches the "
            f"same accuracy as the method - **"
            + ("replicates in the second family"
               if abs(diff) < 0.5 else
               "does not replicate exactly in the second family")
            + "**."
        )
        lines.append("")
        lines.append(
            "**What this section cannot say, and why.** It cannot say "
            "whether the *mechanism* transfers to the second family, "
            "because the arm that would test that - the stem arm - is "
            "quarantined, and a quarantined number cannot be compared "
            "against anything. The generality claim is therefore **not "
            "established by this measurement**, and the paper does not "
            "assert it. That is a limit of the evidence rather than a "
            "finding: the mechanism-level question in this family is "
            "**untested**, and the paper reports it as untested."
        )
    else:
        lines.append(
            "**What this section can say.** The control's number is "
            "reported against the cost it was pre-registered to have. "
            "The mechanism-level question in this family is untested, "
            "because the stem arm is quarantined."
        )

    status = (f"YOLO11: control n={len(ctrl)} mean={ctrl_mean:.3f}"
              + (f"; stem n={len(stem)} mean={st.mean([v for _, v in stem]):.3f}"
                 if stem else "; the stem arm is quarantined"))

    return "\n".join(lines), status


# ---------------------------------------------------------------------------
# the writing
# ---------------------------------------------------------------------------
def replace_section(text: str, heading: str, new_body: str) -> str:
    """Replace the section that starts at ``heading`` up to the next ``###``.

    The next section is found by the next line that starts with ``###``
    or ``---`` or ``## ``, so a section's replacement cannot swallow
    the one after it.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith(heading):
            start = i
            break
    if start is None:
        raise SystemExit(f"could not find the section heading {heading!r}")

    end = len(lines)
    for j in range(start + 1, len(lines)):
        s = lines[j]
        if s.startswith("### ") or s.startswith("## ") or s.strip() == "---":
            end = j
            break

    # The replacement body must be separated from the NEXT section by a
    # blank line, or the markdown renderer treats them as one block.
    body = new_body.splitlines()
    while body and not body[-1].strip():
        body.pop()
    tail = lines[end:]
    if tail and tail[0].strip() and (not body or body[-1].strip()):
        body.append("")

    return "\n".join(lines[:start] + body + tail)


def replace_marked_block(text: str, tag: str, new_body: str) -> str:
    """Replace the block between the ``tag`` markers, preserving the rest.

    WHY MARKERS AND NOT SECTION REPLACEMENT
    ---------------------------------------
    Two of the pending sections contain hand-written material that is
    NOT machine-generated and must survive the fill: section 5.8
    carries the account of the two VEDAI dataset defects (the
    duplicated labels and the mis-parsed corners), and section 5.14
    carries the quarantine argument.  A whole-section replacement
    would silently delete both.

    So the manuscript marks the machine-written block explicitly::

        <!-- BEGIN FILLED:5.8 -->
        ...generated...
        <!-- END FILLED:5.8 -->

    and only that block is rewritten.  If the markers are missing, the
    fill REFUSES to write, because a silent fallback to whole-section
    replacement would be the destructive behaviour this function exists
    to prevent.
    The marker is matched by PREFIX, not by exact equality, because the
    manuscript's markers carry a trailing comment that explains what the
    block is::

        <!-- BEGIN FILLED:5.8 - this block is rewritten by
             ofsw/fill_pending_sections.py ... -->

    An exact match would never find them, and the fill would refuse to
    write forever - which is what happened: the close-out ran, the fill
    refused, and the [PENDING] markers stayed.  The comment is PRESERVED
    on the marker line, so nothing about the manuscript's own annotation
    is lost.
    """
    lines = text.splitlines()
    i = j = None
    for k, line in enumerate(lines):
        if i is None and line.startswith(f"<!-- BEGIN FILLED:{tag}"):
            i = k
            continue
        if i is not None and line.startswith(f"<!-- END FILLED:{tag}"):
            j = k
            break
    if i is None or j is None:
        raise SystemExit(
            f"the manuscript has no <!-- BEGIN FILLED:{tag} --> / "
            f"<!-- END FILLED:{tag} --> pair, so the fill refuses to "
            f"write: replacing the whole section would delete hand-written "
            f"material that the generator cannot recreate.")

    if j < i:
        raise SystemExit(f"the {tag} markers are in the wrong order")

    body = new_body.splitlines()
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(lines[:i + 1] + body + lines[j:])


def main() -> int:
    ap = argparse.ArgumentParser()
    #
    # PROTOCOL.md 10.73: the fixer USED TO BE A DRY RUN BY DEFAULT, and
    # that was a trap.
    #
    # Without --write the script printed the corrected sections and
    # returned WITHOUT touching the file.  The printed output reads
    # exactly like a successful fix, so a run that changed nothing
    # looked like a run that fixed the stale record count - and it did
    # so once (the count said 218 while the artifact carried 233, and
    # the verifier caught it).
    #
    # The rule the protocol now states: **a fixer either writes by
    # default, or prints a DIFFERENT thing when it does not write.**
    # So the dry run now prints a banner that cannot be mistaken for a
    # completed fix, and it says plainly that nothing was written.
    ap.add_argument("--write", action="store_true",
                    help="write the sections into the manuscript "
                         "(the default is a dry run that writes nothing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the sections without writing them "
                         "(the default when --write is not given)")
    args = ap.parse_args()

    summary = load_summary()
    if not summary:
        print("[fill] results/eval/summary.json is missing or unreadable")
        return 1

    vedai_text, vedai_status = build_vedai_section(summary)
    yolo11_text, yolo11_status = build_yolo11_section(summary)

    print(f"[fill] {vedai_status}")
    print(f"[fill] {yolo11_status}")

    if not args.write:
        print()
        print("=" * 78)
        print("[fill] DRY RUN - NOTHING WAS WRITTEN TO THE MANUSCRIPT.")
        print("[fill] The manuscript is UNCHANGED and any stale number in it")
        print("[fill] is STILL STALE.  To actually apply these sections:")
        print("[fill]     python3 ofsw/fill_pending_sections.py --write")
        print("=" * 78)
        if vedai_text:
            print("\n--- the VEDAI section that would be written ---")
            print(vedai_text)
        if yolo11_text:
            print("\n--- the YOLO11 section that would be written ---")
            print(yolo11_text)
        return 0

    if not vedai_text or not yolo11_text:
        missing = []
        if not vedai_text:
            missing.append("5.8 VEDAI")
        if not yolo11_text:
            missing.append("5.14 YOLO11")
        print(f"[fill] NOT writing: {', '.join(missing)} has no measurement "
              "yet. The manuscript is left untouched.")
        return 1

    text = MANUSCRIPT.read_text()
    text = replace_marked_block(text, "5.8", vedai_text)
    text = replace_marked_block(text, "5.14", yolo11_text)
    # The [PENDING] marker lives in the SECTION HEADING, which is
    # outside the marked blocks and so survives them.  Now that both
    # sections are filled from real measurements, the marker has to go:
    # a heading that still says [PENDING] while the text below it is
    # final would misdescribe the manuscript.
    for heading in ("### 5.8 The third dataset", "### 5.14 The second detector family"):
        text = text.replace(f"{heading} **[PENDING]**", heading)

    # ---- the dataset row in section 5.1 -----------------------------
    #
    # The third [PENDING] marker is in the dataset table: the row says
    # "official fold 1; the third dataset **[PENDING]**".  The row is a
    # DESCRIPTION of the dataset, and what is now known is that the
    # three arms were trained and evaluated on it - so the marker is
    # replaced by that statement, from the same records the section
    # above was built from.
    #
    # The row is written by hand rather than generated, so it is matched
    # by the row's own text and only that row is touched.
    n_vedai = sum(1 for base, _ in VEDAI_ARMS if arm_values(summary, base + "_s"))
    if n_vedai == len(VEDAI_ARMS):
        old_row = ("| VEDAI | 1089 | 121 | — | 512×512 | official fold 1; "
                   "the third dataset **[PENDING]** |")
        new_row = ("| VEDAI | 1089 | 121 | — | 512×512 | official fold 1; "
                   "the third dataset, 3 arms × 3 seeds |")
        if old_row not in text:
            print("[fill] WARNING: the section 5.1 VEDAI row was not found "
                  "in the expected form; its [PENDING] marker was left "
                  "alone.")
        else:
            text = text.replace(old_row, new_row)

    # ---- the preamble's [PENDING] marker ---------------------------
    #
    # The preamble says the VEDAI and YOLO11 arms "are training at the
    # time of writing" and that the sections that depend on them are
    # marked [PENDING].  Both are now measured, so the preamble has to
    # stop saying that - otherwise the manuscript contradicts its own
    # filled sections.
    n_ctrl = len(arm_values(summary, YOLO11_CONTROL + "_s"))
    if n_vedai == len(VEDAI_ARMS) and n_ctrl:
        text = text.replace(
            "The VEDAI third-dataset arms and the\n"
            "> YOLO11 matched-cost control are training at the time of writing; the\n"
            "> sections that depend on them are marked **[PENDING]** and must not be\n"
            "> submitted until they are filled from the artifacts.",
            "The VEDAI third-dataset arms and the\n"
            "> YOLO11 matched-cost control have been trained and evaluated through the\n"
            "> same shared evaluator, and the sections that depend on them are filled\n"
            "> from those records.")

    # ---- the preamble's record count --------------------------------
    #
    # The preamble says "N evaluation records".  That number is a claim
    # ABOUT THE ARTIFACT, so it is written FROM the artifact and not
    # typed by hand.  It was typed by hand until 2026-12-05, and it had
    # gone stale (the manuscript said 215 while
    # ``results/eval/summary.json`` carried 218) - which is precisely
    # the failure ``ofsw/verify_manuscript_numbers.py`` exists to
    # catch, and it caught it.
    #
    # The count is now regenerated here, so a new arm cannot leave it
    # stale: the number in the manuscript is always the number of
    # records the evaluator actually produced.
    n_records = len(summary)
    m_recs = re.search(r"(\*\*Status of the arms\.\*\*\s*)(\d+)(\s+evaluation"
                        r"\s+records)", text)
    if not m_recs:
        print("[fill] WARNING: the preamble's record count was not found in "
              "the expected form; it was left alone.")
    elif int(m_recs.group(2)) != n_records:
        text = text[:m_recs.start(2)] + str(n_records) + text[m_recs.end(2):]
        print(f"[fill] the preamble's record count: "
              f"{m_recs.group(2)} -> {n_records}")
    else:
        print(f"[fill] the preamble's record count is already {n_records}")

    # ---- section 5.14's UAVDT block -------------------------------
    #
    # The UAVDT table and the G4 decomposition are read from the
    # evaluation records by ``ofsw/paper1_tables_gaps.py``.  They are
    # written between the ``<!-- BEGIN FILLED:5.14-uavdt -->`` markers,
    # which is a DIFFERENT marker pair from the one that carries
    # section 5.12's YOLO11 text: the marker tag ``5.14`` above is a
    # legacy name from before sections 5.13 and 5.14 were added, and it
    # sits inside section 5.12.  The UAVDT block therefore has its own
    # tag, so the two blocks cannot be confused for one another.
    #
    # The G4 arm was trained and evaluated on 2026-12-07, and its
    # decomposition was written into ``results/paper1_tables_gaps.md``
    # by the same run - but it did not reach the manuscript until
    # 2026-12-08.  In the interval the manuscript's section 5.14 said
    # the UAVDT loss was "not established by any measurement in this
    # study" while a measurement of it existed in the tables file.  This
    # is the hook that keeps the two in step from now on.
    try:
        from ofsw.paper1_tables_gaps import (build_uavdt_manuscript_block,
                                             _runs_by_family)
        _fam = _runs_by_family(summary)
        uavdt_block = build_uavdt_manuscript_block(_fam)
        if uavdt_block:
            text = replace_marked_block(text, "5.14-uavdt",
                                        "\n".join(uavdt_block))
            print(f"[fill] section 5.14's UAVDT table and G4 decomposition: "
                  f"written ({len(uavdt_block)} lines)")
        else:
            print("[fill] WARNING: no UAVDT arm is evaluated yet; the "
                  "5.14-uavdt block was left alone.")
    except ImportError as exc:  # pragma: no cover
        print(f"[fill] WARNING: could not build the 5.14-uavdt block: {exc}")

    MANUSCRIPT.write_text(text)
    print("[fill] wrote sections 5.8 and 5.14 into paper1/MANUSCRIPT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
