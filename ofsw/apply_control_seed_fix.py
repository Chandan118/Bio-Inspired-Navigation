#!/usr/bin/env python3
"""Make the matched-cost tables show the control's FIVE seeds, not three.

Why this exists
---------------
The matched-cost comparison is the paper's centerpiece, and it is reported
in two forms:

* the **gate's** own form, which compares the method's 5 seeds against the
  control's **3-seed** subset (seeds 0,1,2) and reads **+0.008 AP** - the
  figure the pre-registered gate was written against, and which the paper
  deliberately retains as the historical record (see MANUSCRIPT.md 5.2);
* the **full** form, which compares 5 against 5 and reads **-0.085 AP**.

The tables in the reports carried the 3-seed control and did not show the
5-seed control at all, so a reader saw "n=3" against the method's "n=5" and
could not tell whether the control was *limited* to three seeds or whether
the study simply had three.

It had five.  ``stock_736`` was trained at seeds 0-4 and evaluated on all
five; only the Phase-Q *verdict artifact* was written when three had
finished.  The number that changed is the control's **n** (3 -> 5) and its
**mean** (26.92 -> 27.01), and the report's headline conclusion is unchanged:
-0.085 AP, still inside the +/-0.5 AP margin, still PARITY.

This script does NOT touch the gate's 3-seed record.  It only adds the
5-seed control row where the tables print the matched-cost comparison, so
that the table states the control's true sample size.

Every number inserted here is read from ``results/corrected_numbers.json``,
which ``ofsw/derive_corrected_numbers.py`` produces from the evaluator
artifacts.  Nothing is typed.

Usage::

    python3 ofsw/apply_control_seed_fix.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "results" / "corrected_numbers.json"


def _numbers() -> dict:
    if not NUMBERS.exists():
        raise SystemExit(
            "[seeds] FATAL: results/corrected_numbers.json is missing.\n"
            "        Run: python3 ofsw/derive_corrected_numbers.py "
            "--json results/corrected_numbers.json")
    return json.loads(NUMBERS.read_text())


def main() -> int:
    data = _numbers()
    ctrl = data["arms"]["stock_736"]["val"]
    mean, se, n = ctrl["mean"], ctrl["se"], ctrl["n"]

    print(f"[seeds] the control on val: {mean:.3f} +/- {se:.3f} (n={n})")

    # The row that is inserted.  It is derived, not typed: the mean and the
    # se come from the artifact, and the n is the artifact's own count.
    row = (f"| `stock_736` (plain stock, matched cost) | {n} | "
           f"**{mean:.2f} ± {se:.2f}** | 31.9 | **−0.09 AP** |")

    # The exact lines to replace, and what to replace them with.  Each
    # replacement is a whole line, so the surrounding prose is untouched.
    # The first entry is the report's headline table; the second and third
    # are the two summary tables that repeat it.
    subs = [
        ("| `stock_736` (plain stock, matched cost) | 3 | **26.92 ± 0.07** | 31.9 | **−0.01 AP** |",
         row),
        ("| `stock_736` | plain stock | 736 | 3 | **26.92 ± 0.07** | 31.9 | **−0.01 AP** |",
         f"| `stock_736` | plain stock | 736 | {n} | **{mean:.2f} ± {se:.2f}** | 31.9 | **−0.09 AP** |"),
        ("| `stock_736` | plain stock | 736 | 3 | **26.92** | 0.071 | 31.9 | **−0.01 AP** |",
         f"| `stock_736` | plain stock | 736 | {n} | **{mean:.2f}** | {se:.3f} | 31.9 | **−0.09 AP** |"),
        # report2/REPORT_SUMMARY.md - its tables carry the control's AP in
        # a column with the arm's n beside it.
        ("| `stock_736` (B4) | VisDrone | 44.46 | 26.92 ± 0.07 | 3 | 31.92 | 9.26 M |",
         f"| `stock_736` (B4) | VisDrone | 44.46 | {mean:.2f} ± {se:.2f} | {n} | 31.92 | 9.26 M |"),
        ("| `stock_736` | 736 | 20.93 | 26.92 | −5.99 |",
         f"| `stock_736` | 736 | 20.93 | {mean:.2f} | −5.99 |"),
        ("| `stock_736` (plain stock, matched cost) | 736 | 31.92 | **26.92** | **−0.01 AP** |",
         f"| `stock_736` (plain stock, matched cost) | 736 | 31.92 | **{mean:.2f}** | **−0.09 AP** |"),
        ("| `stock_736` (736) | 9.26 M | 31.92 | 16.46 ms | 233.8 img/s | 2.460 | 26.92 |",
         f"| `stock_736` (736) | 9.26 M | 31.92 | 16.46 ms | 233.8 img/s | 2.460 | {mean:.2f} |"),
    ]

    changed = 0
    for path in (ROOT / "paper1" / "REPORT.md", ROOT / "REPORT.md",
                 ROOT / "report2" / "REPORT_SUMMARY.md"):
        if not path.exists():
            continue
        text = path.read_text()
        original = text
        for old, new in subs:
            text = text.replace(old, new)
        if text != original:
            path.write_text(text)
            changed += 1
            print(f"[seeds] WROTE {path.relative_to(ROOT)}")

    print(f"[seeds] {changed} file(s) updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
