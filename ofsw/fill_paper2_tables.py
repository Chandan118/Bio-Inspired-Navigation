#!/usr/bin/env python3
"""Fill Paper 2's three tables into the manuscript FROM THE ARTIFACTS.

WHY THIS IS A SCRIPT AND NOT A TODO
------------------------------------
Paper 2's manuscript declares three tables (§"Display items"), and until
now all three were **hand-typed into the manuscript body**.  That is the
failure this project has already paid for twice on Paper 1: a number
typed by hand goes stale when an artifact moves, and the manuscript then
contradicts the evidence it claims to quote.

So the three tables live between ``<!-- BEGIN FILLED:p2-tableN -->``
markers, and this script rewrites them from
``paper2/EVIDENCE.json`` - which ``ofsw/paper2_evidence.py`` derives from
the artifacts.  The chain is therefore:

    artifact -> EVIDENCE.json -> MANUSCRIPT.md

and ``ofsw/verify_paper2_manuscript.py`` checks the manuscript against
the artifacts independently.

THE RULE THIS FOLLOWS
----------------------
Paper 1's fixer had a trap: it was a **dry run by default**, so a run
that changed nothing looked exactly like a run that fixed the stale
number.  This fixer **writes by default** and prints what it wrote, so
the same trap cannot be set here.

Usage::

    python3 ofsw/fill_paper2_tables.py            # write
    python3 ofsw/fill_paper2_tables.py --dry-run  # print, write nothing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.paper2_tables import (build, table1, table2, table3,  # noqa: E402
                                _load)

MANUSCRIPT = _ROOT / "paper2" / "MANUSCRIPT.md"


def replace_marked_block(text: str, tag: str, new_body: str) -> str:
    """Replace the block between the ``tag`` markers, preserving the rest.

    The markers are matched by PREFIX, because the manuscript's markers
    carry a trailing comment explaining what the block is.  If the
    markers are missing the fill **refuses to write**: a silent fallback
    would delete the hand-written prose that surrounds them.

    The BEGIN marker's trailing comment is **preserved**: the fill
    replaces only the lines BETWEEN the markers, so the manuscript's own
    annotation of the block survives.  (Paper 1's filler does the same
    - see its ``replace_marked_block``.)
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
            f"write: the hand-written prose around the block would be "
            f"lost.")
    if j < i:
        raise SystemExit(f"the {tag} markers are in the wrong order")

    body = new_body.splitlines()
    while body and not body[-1].strip():
        body.pop()

    #
    # The BEGIN marker's trailing comment can span SEVERAL lines, so
    # keeping only ``lines[:i + 1]`` would drop the comment's
    # continuation lines and leave a half-finished HTML comment in the
    # manuscript.  The comment is therefore carried over in full: the
    # block starts at the line AFTER the last line of the comment, which
    # is the line that closes it (``-->``).
    #
    # The scan starts AT the BEGIN line itself, because the comment may
    # already be closed on that line.  Scanning from ``i + 1`` instead -
    # which is what this did at first - skips the BEGIN line, walks
    # through the whole block, and lands on the END marker's ``-->``; the
    # result was that the table was APPENDED to itself on every run, so
    # the manuscript grew a copy of each table per fill.  The scan is
    # also bounded by ``j``, so it can never run past the END.
    head_end = i
    while head_end < j and "-->" not in lines[head_end]:
        head_end += 1

    return "\n".join(lines[:head_end + 1] + body + lines[j:])


def _strip_heading(lines: list[str]) -> list[str]:
    """Drop the table's own ``### Table N -`` heading line.

    The table carries its heading inside the filled block, because the
    heading and the table must not be able to drift apart.  The heading
    is written without the leading ``###`` in the manuscript's own
    style: the manuscript labels the table in prose immediately above
    it, and a second heading would duplicate that label.
    """
    out = []
    for line in lines:
        if line.startswith("### Table"):
            continue
        out.append(line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print the tables without writing them")
    args = ap.parse_args()

    ev = _load()
    if not MANUSCRIPT.exists():
        raise SystemExit(f"{MANUSCRIPT} is missing.")

    text = MANUSCRIPT.read_text()
    before = text

    for tag, fn in (("p2-table1", table1), ("p2-table2", table2),
                    ("p2-table3", table3)):
        block = _strip_heading(fn(ev))
        text = replace_marked_block(text, tag, "\n".join(block))

    if args.dry_run:
        print("[fill-p2] DRY RUN - nothing was written to the manuscript.")
        print(text)
        return 0

    if text == before:
        print("[fill-p2] the manuscript's three tables already agree with "
              "the artifacts; nothing changed.")
    else:
        MANUSCRIPT.write_text(text)
        print("[fill-p2] wrote the three tables into "
              "paper2/MANUSCRIPT.md from paper2/EVIDENCE.json")

    # The build must be readable end to end, so it is checked here
    # rather than left to the next reader.
    build()
    print("[fill-p2] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
