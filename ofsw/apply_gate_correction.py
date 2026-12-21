#!/usr/bin/env python3
"""Replace the stale Phase-R gate block in BOTH reports with the corrected one.

Why this exists
---------------
``paper1/REPORT.md`` and ``REPORT.md`` are two copies of the same report, and
they drifted: one of them had the corrected control number and the other did
not.  A report that exists in two places and disagrees with itself is a
reviewer's first objection, and it is a defect this project has already paid
for once (§10.47, §10.48 - a measurement that moved and a document that did
not).

So the two copies are now **generated from one source**, and this script
replaces the block in both.  It is idempotent: running it twice leaves the
files byte-identical.

The block is delimited by its own headings, so the replacement does not
depend on line numbers, which move every time the report is edited.

Usage::

    python3 ofsw/apply_gate_correction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = ROOT / "paper1" / "gate_block_phaseR.md"

#: The two reports that carry this section.
TARGETS = [ROOT / "paper1" / "REPORT.md", ROOT / "REPORT.md"]

#: The block's opening and closing markers.  The block runs from the gate's
#: heading up to (but not including) the next candidate's heading.
START = "### The Gate for Phase R"
END = "#### Candidate 2: Compute Reallocation"


def replace_block(text: str, block: str) -> tuple[str, bool]:
    """Replace the delimited block.  Returns (new_text, changed)."""
    i = text.find(START)
    if i < 0:
        return text, False
    j = text.find(END, i)
    if j < 0:
        raise SystemExit(f"[gate] FATAL: {START!r} found but {END!r} is missing")
    # The block ends with the blank lines that separate it from the next
    # heading, so the replacement reproduces that spacing exactly.
    new = text[:i] + block.rstrip("\n") + "\n\n\n" + text[j:]
    return new, new != text


def main() -> int:
    if not BLOCK.exists():
        raise SystemExit(f"[gate] FATAL: the replacement block is missing: {BLOCK}")
    block = BLOCK.read_text()

    changed = 0
    for path in TARGETS:
        if not path.exists():
            print(f"[gate] SKIP  {path} does not exist")
            continue
        text = path.read_text()
        new, did = replace_block(text, block)
        if did:
            path.write_text(new)
            changed += 1
            print(f"[gate] WROTE {path.relative_to(ROOT)}")
        else:
            print(f"[gate] same  {path.relative_to(ROOT)}")

    print(f"[gate] {changed} file(s) updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
