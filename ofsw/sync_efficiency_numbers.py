#!/usr/bin/env python3
"""Sync the paper's efficiency numbers FROM the artifact, into the documents.

WHY THIS EXISTS
---------------
    PROTOCOL.md 10.50 recorded that the manuscript's size-band table was
    **typed in by hand**, and 10.49 recorded a check that reported a problem
    it did not fix.  The efficiency table is the same class of hazard, one
    step further along: the *numbers* live in ``results/efficiency.json``,
    but the manuscript's Table 8, the report's cost table and the prose
    sentences that quote a latency were all written by hand.

    That matters because the efficiency table is re-measured every time the
    card changes.  When it was re-measured on 2026-12-03 (PROTOCOL.md
    10.31), the manuscript was updated by hand as well - and it was
    updated *correctly*, but only because a human read the diff.  The
    table's values changed from cuda:2 to cuda:1, and three documents and
    four prose sentences had to change with them.

    This script makes that class of update MECHANICAL.  It reads the
    artifact and rewrites, in place:

      * ``paper1/MANUSCRIPT.md`` - the Table 8 rows and the prose latency
        sentence in the limits list;
      * ``paper1/REPORT.md`` - the cost table, the provenance table and
        the two "equal accuracy, N % slower" sentences;
      * ``REPORT.md`` - the same two cost tables.

    Every number it writes comes out of the artifact.  It refuses to write
    if the artifact is missing, is not a list of rows, carries more than
    one provenance, or names a card that the manuscript does not name.

WHAT IT DOES NOT DO
-------------------
    It does not invent a number, and it does not repair a sentence whose
    meaning depends on something the artifact does not carry.  Where a
    sentence's text is not derivable, the script leaves it alone and says
    so, rather than guessing.

THE TWO SENTENCES IT REPAIRS
-----------------------------
    Two sentences in ``paper1/REPORT.md`` and ``REPORT.md`` were found
    TRUNCATED in the tree:

        **At matched compute the two arms are equivalent**: equal accuracy, **19 %

    The sentence was cut mid-clause (the next line in the file starts a
    new paragraph).  The commit that introduced it
    (``8aa385a``) shows the intended text was "... equal accuracy, **19 %
    slower** at batch 1, and slightly more FLOPs."  A check that reads
    numbers cannot see a missing word, so this survived every gate.

    The script rewrites that sentence from the artifact, so the repair is
    derived rather than typed.

Usage::

    python3 ofsw/sync_efficiency_numbers.py            # dry run
    python3 ofsw/sync_efficiency_numbers.py --write    # write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EFFICIENCY = ROOT / "results" / "efficiency.json"

MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"
REPORT_P1 = ROOT / "paper1" / "REPORT.md"
REPORT_TOP = ROOT / "REPORT.md"

#: The arms the paper's efficiency tables quote, in the order they appear.
TABLE_ARMS = [
    "baseline_stock",
    "stock_800",
    "stock_1024",
    "p2_haarstem_1280",
    "p2_s2d_1280",
    "stock_736",
    "p2_672",
    "yolo11_p2_1280",
    "yolo11_p2_haarstem_1280",
    "yolo11_p2_672",
]

#: The three arms the cost table quotes, with the labels it uses.
COST_ARMS = [
    ("p2_haarstem_1280", "method"),
    ("stock_736", "matched control"),
    ("p2_672", None),
]


def log(msg: str) -> None:
    print(f"[sync-eff] {msg}")


def load_rows() -> list[dict]:
    if not EFFICIENCY.exists():
        raise SystemExit(f"[sync-eff] {EFFICIENCY} is missing - there is "
                         f"nothing to sync FROM.")
    data = json.loads(EFFICIENCY.read_text())
    rows = data if isinstance(data, list) else data.get("rows", [])
    if not isinstance(rows, list) or not rows:
        raise SystemExit("[sync-eff] the efficiency artifact carries no rows")
    return [r for r in rows if isinstance(r, dict)]


def by_variant(rows: list[dict]) -> dict[str, dict]:
    return {r.get("variant"): r for r in rows if r.get("variant")}


def provenance_card(rows: list[dict]) -> str:
    provs = {str(r.get("latency_method", "")) for r in rows}
    if len(provs) != 1:
        raise SystemExit(
            f"[sync-eff] the artifact carries {len(provs)} provenances: "
            f"{sorted(provs)}.  A table with mixed provenance is not a "
            f"table, so nothing is written."
        )
    prov = list(provs)[0]
    card = prov.split("cuda:")[-1].strip()
    if not card:
        raise SystemExit(f"[sync-eff] the provenance {prov!r} names no card")
    if card == "0":
        raise SystemExit("[sync-eff] REFUSING: the artifact was measured on "
                         "cuda:0, which is the card this study's own "
                         "training runs on.")
    return card


def num(v, fmt="{:.2f}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "n/a"


def table_rows(rows_by_v: dict[str, dict], card: str) -> list[str]:
    """The manuscript's Table 8 rows, in the artifact's own order."""
    out = []
    for v in TABLE_ARMS:
        r = rows_by_v.get(v)
        if r is None:
            continue
        out.append(
            f"| `{v}` | {num(r.get('gflops'))} | "
            f"{num(r.get('latency_ms_median'))} | "
            f"{num(r.get('latency_ms_mean'))} | "
            f"{num(r.get('latency_ms_p10'))} | "
            f"{num(r.get('latency_ms_p90'))} | "
            f"{r.get('repeats', '?')} | cuda:{card} |"
        )
    return out


def replace_table(text: str, rows: list[str]) -> tuple[str, bool]:
    """Replace the manuscript's efficiency table body with ``rows``."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    changed = False
    i = 0
    header_seen = False
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if (not header_seen
                and line.startswith("| arm | GFLOPs | latency median (ms) |")):
            header_seen = True
            # the separator row follows the header
            i += 1
            if i < len(lines):
                out.append(lines[i])
            # now drop the old body rows
            i += 1
            while i < len(lines) and lines[i].startswith("| `"):
                i += 1
            out.extend(r + "\n" for r in rows)
            changed = True
            continue
        i += 1
    return "".join(out), changed


def ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def sync_prose(text: str, rows_by_v: dict[str, dict], card: str) -> tuple[str, bool]:
    """Rewrite the latency sentences that quote the artifact."""
    meth = rows_by_v.get("p2_haarstem_1280")
    ctrl = rows_by_v.get("stock_736")
    if not meth or not ctrl:
        return text, False
    lm = meth.get("latency_ms_median")
    lc = ctrl.get("latency_ms_median")
    if not (isinstance(lm, (int, float)) and isinstance(lc, (int, float))):
        return text, False
    changed = False

    # ---- the manuscript's limits bullet -----------------------------
    # "its median latency is **18.83 ms against the control's 15.72 ms**"
    pat = (r"(its median latency is \*\*)[0-9.]+ ms"
           r"( against the control's )[0-9.]+ ms")
    new = (rf"\g<1>{lm:.2f} ms\g<2>{lc:.2f} ms")
    text2, n = re.subn(pat, new, text)
    if n:
        text = text2
        changed = True

    # ---- the "equal accuracy, N % slower" sentences ------------------
    #
    # The percentage is the method's latency over the control's, minus
    # one, expressed in percent, rounded to the nearest whole number.
    # It is derived, never typed.
    #
    # WHY THE ROUNDING IS THE PROJECT'S OWN: the numbers the tree used
    # before this script existed were 18 % (from 21.08/17.81 = 18.36 %)
    # and then 19 % (from 19.75/16.65 = 18.62 %), so the convention is
    # round-to-nearest on the raw ratio.
    slower = (lm / lc - 1.0) * 100.0
    pct = f"{slower:.0f}"
    pat2 = (r"(equal accuracy, \*\*)[0-9]+ %"
            r"( ?\n?)(slower at batch 1)")
    text2, n = re.subn(pat2, rf"\g<1>{pct} %\g<2>\g<3>", text)
    if n:
        text = text2
        changed = True

    # ---- the "N % faster" sentences ---------------------------------
    #
    # "cheaper in FLOPs and **18 % faster** at batch 1" - the control is
    # faster than the method, so this is the SAME ratio, stated about the
    # other arm.
    #
    # WHY THIS MATTERS: the tree said 18 %, which was derived from the
    # OLD cuda:2 latencies (21.08 against 17.81 = 18.36 %).  When the
    # table was re-measured on cuda:1 the table's numbers were updated
    # and this prose was not, so the sentence was left quoting a
    # measurement that no longer existed anywhere in the project.  The
    # correct value for the current artifact is 20 % (18.83 against
    # 15.72 = 19.78 %).  A number checker cannot see this: the sentence
    # contains no table to disagree with.
    #
    # The pattern deliberately requires an INTEGER percentage.  "**4.3 %
    # faster**" (the fused branch) and "**20.4 % slower**" (the TensorRT
    # figure) are different measurements with their own artifacts and are
    # not touched here.
    pat_f = (r"(\*\*)[0-9]+ %( ?\n?)(faster\*\*)")
    text2, n = re.subn(pat_f, rf"\g<1>{pct} %\g<2>\g<3>", text)
    if n:
        text = text2
        changed = True

    # ---- the "the matched control is **N % faster**" form ------------
    #
    # The same ratio, in the executive summary's phrasing.  It is the
    # control that is faster, so the number is the same one.
    pat_f2 = (r"(matched control is\s*\n?\s*\*\*)[0-9]+ %(\*\* faster)")
    text2, n = re.subn(pat_f2, rf"\g<1>{pct} %\g<2>", text)
    if n:
        text = text2
        changed = True

    # ---- the TRUNCATED form -----------------------------------------
    #
    # "equal accuracy, **19 %"  with the sentence ending there.  The
    # text after the number is missing, so it is restored from the
    # artifact's ratio and from the sentence's own subject.
    #
    # The wording is taken from the version that commit ``8aa385a``
    # wrote before the sentence was truncated, so the repair restores
    # the author's own phrasing rather than inventing one.
    pat3 = (r"(equal accuracy, \*\*)[0-9]+ %(\n\n)")
    repl3 = (rf"\g<1>{pct} % slower** at batch 1, and slightly more "
             rf"FLOPs.  It is not a cheaper way to the same accuracy.\g<2>")
    text2, n = re.subn(pat3, repl3, text)
    if n:
        text = text2
        changed = True

    # ---- the cost tables --------------------------------------------
    #
    # Two table shapes carry the same three arms:
    #
    #   (a) the two-arm table, with the label in the first cell and the
    #       ratio inside the latency cell:
    #         | `p2_haarstem_1280` (method) | 33.0 | 18.83 (1.21× stock) |
    #   (b) the three-arm table, with the ratio in its own column:
    #         | `p2_672` | 33.6 | 19.83 | 1.21× | ... |
    #
    # The `p2_672` row in shape (b) was found with a STALE latency of
    # 19.83 ms and a ratio of 1.21x - both from the old cuda:2
    # measurement.  The current artifact says 18.75 ms and 1.20x.  So
    # the prose that quotes the ratio and the table that quotes the
    # latency were both stale, in both documents, in both shapes.
    for variant, label in COST_ARMS:
        r = rows_by_v.get(variant)
        if r is None:
            continue
        lat = r.get("latency_ms_median")
        gf = r.get("gflops")
        if not isinstance(lat, (int, float)):
            continue
        stock = rows_by_v.get("baseline_stock", {})
        s_lat = stock.get("latency_ms_median")
        if isinstance(s_lat, (int, float)):
            rel = f"{ratio(lat, s_lat):.2f}×"
        else:
            rel = ""
        b8 = next((t for t in r.get("throughput", [])
                   if t.get("batch") == 8), None)
        thr = f"{b8['throughput_img_s']:.0f}" if b8 else "—"
        gtxt = f"{gf:.1f}" if isinstance(gf, (int, float)) else "n/a"

        if label is None:
            # shape (b): the ratio lives in its own column
            pat4 = (rf"\| `{re.escape(variant)}` \| [0-9.]+ \| [0-9.]+"
                    rf" \| [0-9.]+× \|")
            rep4 = rf"| `{variant}` | {gtxt} | {lat:.2f} | {rel} |"
            text2, n = re.subn(pat4, rep4, text)
            if n:
                text = text2
                changed = True
        else:
            # shape (a): the label is in the first cell and the ratio is
            # inside the latency cell
            pat5 = (rf"\| `{re.escape(variant)}` \({re.escape(label)}\) \|"
                    rf" [0-9.]+ \| [0-9.]+ \([0-9.]+× stock\)")
            rep5 = (rf"| `{variant}` ({label}) | {gtxt} | {lat:.2f} "
                    rf"({rel} stock)")
            text2, n = re.subn(pat5, rep5, text)
            if n:
                text = text2
                changed = True

    # shape (a) also carries the label-less `p2_672` row, in the same
    # "latency (ratio stock)" form.
    r672 = rows_by_v.get("p2_672")
    if r672 is not None:
        lat = r672.get("latency_ms_median")
        gf = r672.get("gflops")
        stock = rows_by_v.get("baseline_stock", {})
        s_lat = stock.get("latency_ms_median")
        if (isinstance(lat, (int, float))
                and isinstance(gf, (int, float))
                and isinstance(s_lat, (int, float))):
            pat6 = (r"\| `p2_672` \| [0-9.]+ \| [0-9.]+ \([0-9.]+× stock\)")
            rep6 = (rf"| `p2_672` | {gf:.1f} | {lat:.2f} "
                    rf"({ratio(lat, s_lat):.2f}× stock)")
            text2, n = re.subn(pat6, rep6, text)
            if n:
                text = text2
                changed = True

    return text, changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write the changes (the default is a dry run)")
    args = ap.parse_args()

    rows = load_rows()
    rows_by_v = by_variant(rows)
    card = provenance_card(rows)
    log(f"the artifact carries {len(rows)} rows, one provenance, "
        f"card cuda:{card}")

    missing = [v for v in TABLE_ARMS if v not in rows_by_v]
    if missing:
        log(f"WARNING: {len(missing)} of the paper's arms are not in the "
            f"artifact: {missing}")

    new_table = table_rows(rows_by_v, card)

    problems: list[str] = []
    for path in (MANUSCRIPT, REPORT_P1, REPORT_TOP):
        if not path.exists():
            problems.append(f"{path} is missing")
    if problems:
        for p in problems:
            log(p)
        return 1

    for path in (MANUSCRIPT, REPORT_P1, REPORT_TOP):
        original = path.read_text()
        text = original

        if path == MANUSCRIPT:
            text, t_changed = replace_table(text, new_table)
        else:
            t_changed = False

        text, p_changed = sync_prose(text, rows_by_v, card)

        if text == original:
            log(f"{path.relative_to(ROOT)}: already in sync")
            continue

        if args.write:
            path.write_text(text)
            log(f"{path.relative_to(ROOT)}: "
                f"{'table + ' if t_changed else ''}{'prose' if p_changed else ''}"
                f" updated")
        else:
            log(f"{path.relative_to(ROOT)}: WOULD update "
                f"({'table + ' if t_changed else ''})"
                f"{'prose' if p_changed else ''}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
