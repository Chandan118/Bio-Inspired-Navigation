#!/usr/bin/env python3
"""Write the submission-ready ``Highlights`` file for Paper 1.

Elsevier's rule for *Pattern Recognition* is that the Highlights are
**mandatory**, that there are **3 to 5** of them, and that each bullet is
**at most 85 characters including spaces**.

This script extracts the bullets from the manuscript's own ``## Highlights``
section, checks them against those three rules, and writes them to a
plain-text file.  Nothing is typed here: the bullets live in the
manuscript, and the file is a copy of them, so the two cannot drift.

Usage::

    python3 ofsw/make_highlights.py                 # writes paper1/Highlights.txt
    python3 ofsw/make_highlights.py --check         # check only, no write
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"
OUT = ROOT / "paper1" / "Highlights.txt"

#: Elsevier's limits for Pattern Recognition.
MAX_BULLETS = 5
MIN_BULLETS = 3
MAX_CHARS = 85


def bullets_from(md: str) -> list[str]:
    """The bullets of the manuscript's ``## Highlights`` section."""
    lines = md.split("\n")
    try:
        start = lines.index("## Highlights")
    except ValueError:
        return []
    out = []
    for ln in lines[start + 1:]:
        s = ln.strip()
        if s.startswith("## "):
            break
        if s.startswith("- "):
            out.append(s[2:].strip())
    return out


def check(bullets: list[str]) -> list[str]:
    """The problems with this set of bullets, as human-readable lines."""
    problems = []
    if not (MIN_BULLETS <= len(bullets) <= MAX_BULLETS):
        problems.append(
            f"there are {len(bullets)} bullets; the journal requires "
            f"{MIN_BULLETS}-{MAX_BULLETS}")
    for b in bullets:
        if len(b) > MAX_CHARS:
            problems.append(
                f"a bullet is {len(b)} characters (limit {MAX_CHARS}): {b!r}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if not MANUSCRIPT.exists():
        print(f"[highlights] FAIL: {MANUSCRIPT} is missing")
        return 1
    bullets = bullets_from(MANUSCRIPT.read_text())
    problems = check(bullets)

    for b in bullets:
        print(f"[highlights] {len(b):3d} chars  {'OK' if len(b) <= MAX_CHARS else 'TOO LONG'}  {b}")

    if problems:
        print("[highlights] FAIL:")
        for p in problems:
            print(f"[highlights]   - {p}")
        return 1

    print(f"[highlights] OK: {len(bullets)} bullets, every one within "
          f"{MAX_CHARS} characters")
    if args.check:
        return 0

    out = Path(args.out)
    out.write_text("\n".join(bullets) + "\n")
    print(f"[highlights] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
