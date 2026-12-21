#!/usr/bin/env python3
"""Tests for the Markdown renderer the results site is built from.

Why this exists
---------------
    The site renders the project's own reports.  A renderer that leaves
    Markdown markers on the page is not a cosmetic problem: a reader
    sees ``**The real condition gate is WORSE than the RANDOM
    control.**`` and has to guess what the emphasis was, and a ``*``
    that is read as emphasis where it was a multiplication sign changes
    what the text says.

    These are the exact cases that actually occurred in the reports:

    * a **bold** span that wraps across a line break;
    * a **bold** span that contains a nested *italic*;
    * a list item whose bold span wraps across its continuation lines;
    * a code span containing an asterisk, which must not become
      emphasis;
    * ``a * b * c``, a multiplication, which must not become emphasis.

Usage::

    python3 ofsw/test_mdrender.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.mdrender import render  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Record one check."""
    if condition:
        print(f"  [ok] {message}")
    else:
        print(f"  [FAIL] {message}")
        FAILURES.append(message)


def main() -> int:
    print("1. bold")
    check("<strong>plain</strong>" in render("**plain**"),
          "a simple bold span is rendered")
    check("**" not in render("**plain**"),
          "no bold markers are left behind")

    print("2. bold across a line break")
    out = render("**it is statistically *worse* than the P2\nhead by 1.14 AP**")
    check("<strong>" in out and "</strong>" in out,
          "a bold span that wraps is rendered")
    check("**" not in out, "no bold markers are left behind")

    print("3. nested italic inside bold")
    out = render("**it is statistically *worse* than the P2 head**")
    check("<strong>" in out and "<em>worse</em>" in out,
          "an italic span inside a bold span is rendered")
    check("**" not in out and "*worse*" not in out,
          "no markers are left behind")

    print("4. a list item whose bold wraps across its continuation")
    out = render("2. **The gate is WORSE than the control.** -0.31 AP, against a\n"
                 "   threshold of 0.30 AP. **Replacing it IMPROVES the model.**")
    check(out.count("<strong>") == 2,
          f"both bold spans in the item are rendered (got {out.count('<strong>')})")
    check("**" not in out, "no bold markers are left behind")

    print("5. code spans protect their contents")
    out = render("run `ofsw/*.py` first")
    check("<code>ofsw/*.py</code>" in out, "a code span is rendered")
    check("<em>" not in out, "a '*' inside a code span is not emphasis")

    print("5b. a double-backtick code span")
    out = render("**transfer-safe**: ``gamma = 0`` at init")
    check("<code>gamma = 0</code>" in out,
          "a span written with two backticks is rendered as one code span")
    check("``" not in out, "no stray backticks are left behind")

    print("6. a multiplication is not emphasis")
    out = render("a * b * c")
    check("<em>" not in out, "'a * b * c' is not turned into emphasis")
    check("* b *" in out, "the multiplication signs are left as they are")

    print("7. tables")
    out = render("| a | b |\n|---|---|\n| 1 | 2 |")
    check("<table>" in out and "<th>a</th>" in out,
          "a pipe table is rendered")
    check(out.count("<tr>") == 2, "the table has a header row and a body row")

    print("8. links and images")
    check('<a href="x.html">text</a>' in render("[text](x.html)"),
          "a link is rendered")
    check('<img src="a.png"' in render("![alt](a.png)"),
          "an image is rendered")

    print("9. HTML in the source is escaped")
    check("&lt;script&gt;" in render("<script>alert(1)</script>"),
          "a script tag in the source is escaped, not executed")

    print("10. headings and code blocks")
    check("<h3>Title</h3>" in render("### Title"),
          "a heading is rendered at its own level")
    check("<pre><code" in render("```bash\nls -la\n```"),
          "a fenced code block is rendered")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("PASSED: the renderer leaves no Markdown behind.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
