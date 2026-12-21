#!/usr/bin/env python3
"""Convert the verified ICIP 2027 Markdown draft to the IEEE SPS spconf template.

Only presentation markup changes: the body prose and every number remain the
strings produced by ``ofsw/make_icip_paper.py`` from ``paper2/MANUSCRIPT.md``.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "paper2/ICIP_2027.md"
AUX = ROOT / "paper2/icip_template"
OUT_TEX = ROOT / "paper2/ICIP_2027.tex"
OUT_BIB = ROOT / "paper2/ICIP_2027.bib"
OUT_PDF = ROOT / "paper2/ICIP_2027.pdf"


def inline(text: str) -> str:
    """Escape LaTeX specials while preserving verified Markdown emphasis/code."""
    text = text.strip()
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: "\\textbf{" + inline(m.group(1)) + "}", text)
    text = re.sub(r"\*(.+?)\*", lambda m: "\\emph{" + inline(m.group(1)) + "}", text)
    parts = []
    for i, chunk in enumerate(text.split("`")):
        if i % 2:
            parts.append(r"\texttt{" + html.escape(chunk).replace("#", r"\#") + "}")
        else:
            chunk = chunk.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
            chunk = chunk.replace("_", r"\_").replace("{", r"\{").replace("}", r"\}")
            chunk = chunk.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
            chunk = chunk.replace("–", "--").replace("—", "---")
            chunk = chunk.replace("−", "-").replace("±", r"$\pm$")
            chunk = chunk.replace("≤", r"$\leq$").replace("≥", r"$\geq$")
            chunk = chunk.replace("§", r"\S{}")
            parts.append(chunk)
    return "".join(parts)


def table(lines: list[str]) -> str:
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines if not re.match(r"^\|[-: |]+\|$", line)]
    if not rows:
        return ""
    n = len(rows[0])
    align = "".join("r" if re.fullmatch(r":?-+:", rows[1][i]) else "l" for i in range(n))
    out = [r"\begin{table}[t]", r"\centering", r"\small", "{" + f"\\begin{{tabular}}{{{align}}}"]
    for i, row in enumerate(rows):
        out.append(" & ".join(inline(c) for c in row) + r" \\")
        if i == 0:
            out.append(r"\hline")
    out += [r"\end{tabular}}", r"\end{table}"]
    return "\n".join(out)


def parse_reference(line: str) -> tuple[str, str]:
    m = re.match(r"^(\d+)\.\s+(.+)$", line)
    assert m, line
    key, raw = f"ref{m.group(1)}", m.group(2)
    doi = re.search(r"doi:(\S+)", raw)
    url = re.search(r"(https?://\S+)", raw)
    fields = []
    if doi:
        fields.append(f"  doi = {{{doi.group(1)}}}")
    if url:
        fields.append(f"  url = {{{url.group(1)}}}")
    # The IEEE style only needs a usable title and author field for these
    # arXiv/software references; retain the full verified citation in note.
    note = re.sub(r"\s*doi:\S+|\s*https?://\S+", "", raw).strip()
    title = re.search(r"\*(.+?)\*", note)
    if title:
        label = title.group(1)
        author = note.replace(title.group(0), "").strip().rstrip(".,")
    else:
        parts = [p.strip() for p in note.split(".")]
        label = parts[0] if len(parts) > 1 else note
        author = "" if len(parts) > 1 else ""
    fields = [f"  author = {{{html.escape(author or 'Unknown')}}}", f"  title = {{{{{html.escape(label)}}}}}"] + fields
    fields.append(f"  note = {{{{{html.escape(note)}}}}}")
    return key, "@misc{" + key + ",\n" + ",\n".join(fields) + "\n}"


def main() -> None:
    text = SRC.read_text()
    blocks = re.split(r"(?m)^## Page \d+ .*?$", text)
    intro, method, results_i, results_ii, discussion, refs = blocks[1:]
    title = re.search(r"(?m)^# (.+)$", text).group(1)

    sections = []
    for name, block in [("INTRODUCTION", intro), ("METHOD", method),
                        ("RESULTS I", results_i), ("RESULTS II", results_ii),
                        ("DISCUSSION AND CONCLUSION", discussion)]:
        body, lines = [], []
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("|"):
                lines.append(line)
                continue
            if lines:
                body.append(table(lines))
                lines = []
            if not line or line == "---" or line.startswith("**ICIP 2027 submission draft") or line.startswith(">"):
                continue
            if line.startswith("**Table ") and line.endswith("**") or line.startswith("**Gain "):
                body.append("\\noindent\\textbf{" + inline(line.strip("*")) + "}\\par")
            else:
                body.append(inline(line) + "\n")
        if lines:
            body.append(table(lines))
        sections.append(f"\\section{{{name}}}\n" + "\n".join(body))

    entries = [parse_reference(x) for x in refs.splitlines() if re.match(r"^\d+\.\s", x)]
    OUT_BIB.write_text("\n\n".join(bib for _, bib in entries) + "\n")
    citations = ",".join(key for key, _ in entries)

    body_tex = "\n".join(sections)
    abstract = inline(" ".join(line.strip("> ") for line in intro.splitlines()[1:3]))
    citations = ",".join(key for key, _ in entries)
    tex = """% ICIP 2027 provisional double-anonymous submission.
% Converted from paper2/ICIP_2027.md; no measurements or claims edited.
\\documentclass{article}
\\usepackage{spconf}
\\usepackage{booktabs,amsmath,amsfonts,graphicx,cite}
\\begin{document}
\\ninept
\\title{""" + inline(title) + """}
\\name{Anonymous Author(s)}
\\address{Anonymous Affiliation(s)}
\\maketitle
\\begin{abstract}
""" + abstract + """
\\end{abstract}
""" + body_tex + """
\\clearpage
\\bibliographystyle{IEEEbib}
\\bibliography{ICIP_2027}
\\end{document}
"""
    OUT_TEX.write_text(tex)
    print(f"wrote {OUT_TEX.relative_to(ROOT)}, {OUT_BIB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
