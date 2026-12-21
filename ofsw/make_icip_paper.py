#!/usr/bin/env python3
"""Build a 5+1 page ICIP 2027 draft from the verified Paper 2 manuscript.

The ICIP 2027 call for papers allows up to five pages of technical content
plus one optional page containing only references.  This editor selects
passages verbatim from ``paper2/MANUSCRIPT.md``; it does not retype any
measurement and does not introduce a new claim.  The numbered bibliography
entries are parsed from the source so the references-only page is generated
from the same file the verifier checks.

Usage::

    python3 ofsw/make_icip_paper.py
    python3 ofsw/make_icip_paper.py --out paper2/ICIP_2027.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def split_sections(text: str) -> dict[str, str]:
    """Return the manuscript's level-3 sections keyed by their headings."""
    out: dict[str, str] = {}
    chunks = re.split(r"(?m)^### ", text, maxsplit=1)
    if len(chunks) < 2:
        return out
    for piece in re.split(r"(?m)^### ", chunks[1]):
        lines = piece.splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        body: list[str] = []
        for line in lines[1:]:
            if line.startswith("## "):
                break
            body.append(line)
        out[heading] = "\n".join(body).strip()
    return out


def get(sections: dict[str, str], prefix: str) -> str:
    for heading, body in sections.items():
        if heading.startswith(prefix):
            return body
    raise SystemExit(f"[icip-build] missing manuscript section: {prefix}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="paper2/MANUSCRIPT.md")
    ap.add_argument("--out", default="paper2/ICIP_2027.md")
    args = ap.parse_args()

    src = (ROOT / args.source).resolve()
    out = (ROOT / args.out).resolve()
    if not src.exists():
        raise SystemExit(f"[icip-build] source not found: {src}")
    text = src.read_text()

    refs: dict[int, str] = {}
    for m in re.finditer(r"(?m)^(\d{1,2})\.\s+(.+?)\s*$", text):
        refs[int(m.group(1))] = m.group(2).strip()
    body = re.split(r"(?m)^## References\s*$", text, maxsplit=1)[0]
    sections = split_sections(body)

    # 5 technical pages: one intro/related-work page, one method page,
    # two results pages and one discussion page.  All prose is copied
    # verbatim from the vetted manuscript; only headings are structural.
    introduction = f"""{get(sections, '1.1 The comparison')}

{get(sections, '1.2 What we did')}

{get(sections, '1.3 The finding')}

{get(sections, '1.4 Relation to prior work')}"""

    method = f"""{get(sections, '2.1 Cost accounting')}

{get(sections, '2.2 The reallocation family')}

{get(sections, '2.3 Controls')}

{get(sections, '2.4 The oracle')}

{get(sections, '2.5 Statistics')}"""

    results_i = f"""{get(sections, '3.2 The adaptive method loses')}

{get(sections, '3.3 The failure is not an artefact')}

{get(sections, '3.3b Three-seed replication')}

{get(sections, '3.7 Ungated confirmations')}"""

    results_ii = f"""{get(sections, '3.4 Even a perfect selector')}

{get(sections, '3.5 The opportunity is real')}"""

    discussion = f"""{get(sections, '4.1 What the negatives establish')}

{get(sections, '4.1b Scope of the ceiling check')}

{get(sections, '4.2 A deviation')}

{get(sections, '4.3 Why this is useful')}

{get(sections, '4.5 The rule that comes out of it')}"""

    ref_lines = "\n".join(f"{i}. {refs[i]}" for i in sorted(refs))
    document = f"""# When Measured Compute Is Fixed: A Matched-Cost Replication of Adaptive Allocation on VisDrone

**ICIP 2027 submission draft — 5 pages of technical content + 1 page of references only.**

> Double-anonymous: no author names, affiliations or acknowledgements appear in this draft.
> Every measurement is copied verbatim from `paper2/MANUSCRIPT.md`; the
> manuscript verifier checks those values against the artifacts.

## Page 1 — Introduction and related work

{introduction}

## Page 2 — Method

{method}

## Page 3 — Results I

{results_i}

## Page 4 — Results II

{results_ii}

## Page 5 — Discussion and conclusion

{discussion}

## Page 6 — References only

{ref_lines}
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document)
    print(f"[icip-build] wrote {out.relative_to(ROOT)} "
          f"({len(document.split())} words, {len(refs)} references)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
