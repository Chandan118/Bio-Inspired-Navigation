#!/usr/bin/env python3
"""Add the 5-seed control to the executive summaries, without touching the gate record.

Why this exists
---------------
The reports' executive summaries state the matched-cost comparison as
"the method's 26.93 against the best control's 26.92 is a difference of
+0.008 AP".  That is the **gate's own 3-seed** figure, and the paper keeps
it deliberately as the pre-registered record (MANUSCRIPT.md 5.2 explains
this in full).  But the summaries do not say, next to it, that the control
now has **five** seeds and that the 5-vs-5 difference is **-0.085 AP**.

A reader who stops at the summary sees "+0.008 AP, the method is ahead".
The honest summary is that the two are **indistinguishable**, and that the
sign depends on the seed count.  The manuscript already says this; the
reports do not, and the reports are what a reviewer reads first.

So this script inserts one note into each summary, immediately after the
gate's sentence, that states the 5-seed result.  It does not change the
gate's sentence and does not change the verdict.

**How the insertion point is found.**  Five earlier versions of this script
tried to find the insertion point by scanning the source text for a
sentence boundary, and every one of them broke the paragraph: two split a
sentence across lines, one landed the note in a later revision block sixty
lines down, one landed it in the middle of the gate's own sentence, and one
was fooled by the "§1.8" section reference, which looks like the end of a
sentence because a digit follows the period.

The rule that works avoids text analysis altogether: the note is inserted
after a WHOLE LINE that is matched **literally**.  The line is the last
line of the gate's sentence in the source, and the literal is long enough
that it cannot match anything else.  A literal match either succeeds or
fails; it never lands in the wrong place by half a sentence.

Every number is read from ``results/corrected_numbers.json``.

Usage::

    python3 ofsw/apply_summary_seed_note.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "results" / "corrected_numbers.json"

#: The literal lines that close the executive summary's revision paragraph.
#: The note goes after the paragraph's last complete sentence, so it can
#: never split a sentence: the anchor ends a sentence, and the note starts
#: a new blockquote paragraph.
#:
#: Five earlier versions of this script tried to place the note
#: immediately after the gate's own sentence, and every one of them split
#: a sentence somewhere, because the paragraph is hard-wrapped at 78
#: columns and the gate's sentence is followed by three more in the same
#: blockquote.  Placing the note at the END of the paragraph is the only
#: placement that cannot break a sentence, and it is also the right one
#: for a reader: the note is a caveat on the whole revision block.
ANCHOR = ("> (+0.21 AP). The Phase-N test-dev records are archived, not deleted\n"
          "> (`results/testdev_phaseN_20261107/`).\n")


def main() -> int:
    if not NUMBERS.exists():
        raise SystemExit(
            "[summary] FATAL: results/corrected_numbers.json is missing.\n"
            "        Run: python3 ofsw/derive_corrected_numbers.py "
            "--json results/corrected_numbers.json")
    data = json.loads(NUMBERS.read_text())
    ctrl = data["arms"]["stock_736"]["val"]
    method = data["arms"]["p2_haarstem_1280"]["val"]
    mean, se, n = ctrl["mean"], ctrl["se"], ctrl["n"]
    diff = method["mean"] - mean

    note = (
        ">\n"
        "> **The control has five seeds, and the sign of the difference depends on\n"
        "> the seed count.** The +0.008 AP above is the **gate's own 3-seed** figure,\n"
        "> written when only three control seeds had finished, and deliberately kept\n"
        f"> as the pre-registered record. With all **{n}** control seeds available,\n"
        f"> the method's {method['mean']:.3f} against the control's **{mean:.3f}** is a\n"
        f"> difference of **{diff:+.3f} AP** - still far inside the ±0.5 AP margin, so the\n"
        "> verdict is unchanged. **The honest summary is that the method and its\n"
        "> matched-cost plain control are indistinguishable**, not that the method is\n"
        "> ahead. (Derived by `ofsw/derive_corrected_numbers.py` from the evaluator\n"
        "> artifacts; see `paper1/GAP_CLOSING_PLAN.md` §1.)\n"
    )

    changed = 0
    for path in (ROOT / "paper1" / "REPORT.md", ROOT / "REPORT.md"):
        if not path.exists():
            continue
        text = path.read_text()
        if "the sign of the difference depends on" in text:
            print(f"[summary] same  {path.relative_to(ROOT)}")
            continue

        if ANCHOR not in text:
            print(f"[summary] MISS  {path.relative_to(ROOT)}: the anchor is gone")
            continue

        # Insert the note AFTER the anchor line, so the gate's sentence
        # ends first and the note follows it.
        text = text.replace(ANCHOR, ANCHOR + note, 1)
        path.write_text(text)
        changed += 1
        print(f"[summary] WROTE {path.relative_to(ROOT)}")

    print(f"[summary] {changed} file(s) updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
