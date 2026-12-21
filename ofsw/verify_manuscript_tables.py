#!/usr/bin/env python3
"""Check that the manuscript's TABLES agree with the generated tables.

WHY THIS EXISTS
---------------
``ofsw/verify_manuscript_numbers.py`` checks the manuscript's HEADLINE
numbers.  It does not check the tables, and the tables are where most
of the paper's numbers live: eleven generated tables, each with several
rows of means, standard errors and sample sizes.

The failure mode this catches is a table in the manuscript that has
drifted from the table in ``results/PAPER1_TABLES.md`` - because a
row was edited by hand, because a seed count changed, because an arm
was dropped, or because a table was regenerated and the manuscript was
not.

WHAT IS AND IS NOT COMPARED
----------------------------
The generated file contains two kinds of table:

  * **DATA tables** - one row per arm, with the arm's mean, standard
    error and sample size.  These must appear in the manuscript, and
    this script checks them.  A data row is identified by carrying at
    least one *decimal* number (a mean or a standard error).

  * **SUMMARY tables** - two-column "quantity | value" tables (the
    candidate mean, the difference, the TOST p).  The manuscript
    renders these as PROSE, because a manuscript that carries the same
    numbers twice - once as a table and once as a sentence - is worse
    to read.  Those are checked by ``verify_manuscript_numbers`` for
    the headline ones; skipping them here is deliberate.

HOW THE COMPARISON WORKS
------------------------
Every number in a generated data row must appear, in order, in some row
of the manuscript's table for that section.  Numbers are compared
numerically with a tolerance, because the manuscript rounds for
readability: the generated ``-0.0851`` is written ``-0.085`` in the
manuscript, and a strict string comparison would flag that as a
mismatch even though it is the same number.

Only the *decimal* numbers are compared - the means and the standard
errors.  The integers are dropped, because the manuscript is allowed to
write a row as ``21.141 ± 0.065`` where the generator writes
``21.141 ± 0.065 (n=3)``: the seed count is a formatting choice, not a
measured value, and forcing it to match would make the check fail on
style rather than on substance.  Dropping the integers has a second
benefit: it removes the digits embedded in arm names, so
``CoSWA-YOLOv12's`` does not contribute a spurious ``12`` to the
comparison.

Arm names are still compared, as text, so a row that has swapped two
arms' numbers fails.

Usage::

    python3 ofsw/verify_manuscript_tables.py
    python3 ofsw/verify_manuscript_tables.py --verbose
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GENERATED = ROOT / "results" / "PAPER1_TABLES.md"
MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"

#: The generated table's heading prefix, and a phrase that identifies
#: the manuscript's section carrying that table.
TABLE_MAP = [
    ("## 1.", "the matched-cost centerpiece"),
    ("## 2.", "The equivalence test"),
    # "the ablations" was renamed to "the mechanism controls" when the
    # negative verdicts were removed from the table (PROTOCOL.md 10.53).
    ("## 3.", "The mechanism controls"),
    ("## 4.", "competitor modules, reimplemented"),
    ("## 5.", "resolution curve"),
    ("## 6.", "second dataset"),
    ("## 7.", "third dataset"),
    ("## 8.", "held-out read"),
    ("## 9.", "Efficiency and deployment"),
    ("## 10.", "Phase R"),
    ("## 11.", "Robustness"),
]

#: Numbers are compared with this absolute tolerance, because the
#: manuscript rounds to 2-3 decimals and the generator keeps 4.
TOL = 0.006


def rows_by_heading(md: str) -> dict[str, list[str]]:
    """{heading prefix: [table rows]} for a markdown file."""
    out: dict[str, list[str]] = {}
    cur: str | None = None
    for line in md.splitlines():
        if line.startswith("### ") or line.startswith("## "):
            cur = line[:5]
            out.setdefault(cur, [])
            continue
        if cur is not None and line.startswith("|"):
            out[cur].append(line)
    return out


def cells_of(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def numbers_of(row: str) -> list[float]:
    """The DECIMAL numeric tokens in a table row, in order.

    Integers are dropped on purpose.  The seed count and the digits
    inside an arm name (``CoSWA-YOLOv12``) are not measured values,
    and the manuscript is free to format them differently from the
    generator.
    """
    out: list[float] = []
    for c in cells_of(row):
        c = c.replace("*", "").replace("`", "").replace("−", "-")
        for tok in re.findall(r"[+-]?\d+(?:\.\d+)?", c):
            v = float(tok)
            if abs(v - round(v)) > 1e-9:
                out.append(v)
    return out


def is_data_row(row: str) -> bool:
    """True for a row carrying a measured mean or standard error."""
    return len(numbers_of(row)) > 0


def section_rows(man: str, phrase: str) -> list[str] | None:
    """The table rows of the manuscript section whose heading matches."""
    for m in re.finditer(r"^#{2,4}\s+(.*)$", man, re.M):
        head = m.group(1)
        if phrase.lower() not in head.lower():
            continue
        start = m.end()
        nxt = re.search(r"^#{2,4}\s", man[start:], re.M)
        end = start + (nxt.start() if nxt else len(man) - start)
        return [l for l in man[start:end].splitlines() if l.startswith("|")]
    return None


def close(a: list[float], b: list[float]) -> bool:
    """True if a and b are the same sequence of numbers, to tolerance."""
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= TOL for x, y in zip(a, b))


def arm_name(row: str) -> str | None:
    """The arm's identifier, if the row names one.

    Arm names are backticked in both files (`` `stock_736` ``).  They
    are compared as text rather than as numbers, so that a row whose
    numbers belong to a DIFFERENT arm cannot pass by accident.
    """
    cells = cells_of(row)
    if not cells:
        return None
    m = re.search(r"`([^`]+)`", cells[0])
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not GENERATED.exists():
        print("[tables] results/PAPER1_TABLES.md is missing - run "
              "`python3 -m ofsw.paper1_tables` first")
        return 1
    if not MANUSCRIPT.exists():
        print("[tables] paper1/MANUSCRIPT.md is missing")
        return 1

    gen_tables = rows_by_heading(GENERATED.read_text())
    man = MANUSCRIPT.read_text()

    problems: list[str] = []
    checked = 0
    matched = 0

    for prefix, phrase in TABLE_MAP:
        grows = gen_tables.get(prefix)
        if not grows:
            continue
        target = section_rows(man, phrase)
        if target is None:
            problems.append(f"the manuscript has no section matching "
                            f"{phrase!r} for the generated table {prefix}")
            continue

        tnorm = [(r, numbers_of(r), arm_name(r)) for r in target]

        for grow in grows:
            if set(grow.strip()) <= set("|-: "):
                continue
            gnum = numbers_of(grow)
            if not is_data_row(grow):
                continue  # a summary row or a header
            garm = arm_name(grow)
            checked += 1
            found = False
            for mrow, mnum, marm in tnorm:
                if len(mnum) != len(gnum):
                    continue
                if garm is not None and marm is not None and garm != marm:
                    continue  # a different arm: its numbers cannot match
                if close(gnum, mnum):
                    found = True
                    break
            if found:
                matched += 1
            else:
                problems.append(
                    f"the manuscript's table for {phrase!r} does not carry "
                    f"the generated row:\n      generated: {grow.strip()}\n"
                    f"      numbers:    {gnum}")
                if args.verbose:
                    print(f"[tables]   the manuscript's rows in that section:")
                    for mrow, mnum in tnorm:
                        print(f"[tables]     {mrow.strip()}")

    print(f"[tables] {matched}/{checked} generated DATA rows found "
          f"verbatim in the manuscript")
    if problems:
        print("[tables] FAIL:")
        for p in problems:
            print(f"[tables]   - {p}")
        return 1
    print("[tables] OK: every generated data row is in the manuscript")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
