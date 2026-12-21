#!/usr/bin/env python3
"""Convert a markdown document to a styled PDF (markdown -> HTML -> headless Chrome).

WHY THIS SCRIPT IS GENERAL
---------------------------
The project grew several documents - the decision report, the manuscript,
the results summary - and each one had been exported by a different
ad-hoc path, at a different time.  That is how a PDF built on 2026-11-25
sat next to a report edited on 2026-11-30: both claimed to be "the
report", and only one of them was current.

So the builder takes the source and the output as arguments, and every
document is built by the same code with the same stylesheet.  A PDF is
never hand-made and never left behind by an edit.

Usage::

    python3 make_report_pdf.py                       # REPORT.md -> REPORT.pdf
    python3 make_report_pdf.py --src paper1/MANUSCRIPT.md \\
                               --out paper1/MANUSCRIPT.pdf \\
                               --title "OFSW-Net — Manuscript"
"""
import argparse
import html
import os
import re
import subprocess
import sys

import markdown

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.join(ROOT, "REPORT.md")
DEFAULT_OUT = os.path.join(ROOT, "REPORT.pdf")
HTML_TMP = os.path.join(ROOT, ".report_build", "REPORT.html")

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "DejaVu Sans", "Noto Sans", "Liberation Sans", Arial, sans-serif;
  font-size: 9.6pt; line-height: 1.5; color: #16191d; max-width: none; margin: 0;
}
h1 { font-size: 20pt; margin: 0 0 10pt; border-bottom: 2px solid #222; padding-bottom: 5pt; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; border-bottom: 1px solid #bbb; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
h4 { font-size: 10.2pt; margin: 10pt 0 3pt; }
p { margin: 0 0 6pt; text-align: justify; }
ul, ol { margin: 0 0 7pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt;
  background: #f3f4f6; padding: 0.5pt 2.5pt; border-radius: 2px; }
pre { background: #f6f7f9; border: 1px solid #e1e4e8; border-radius: 3px;
  padding: 6pt 8pt; overflow-x: hidden; white-space: pre-wrap; word-wrap: break-word; }
figure { margin: 10pt 0 14pt; page-break-inside: avoid; text-align: center; }
figcaption { font-size: 8.4pt; color: #555b63; margin-top: 4pt; text-align: center; }
pre code { background: none; padding: 0; font-size: 8.2pt; }
blockquote { border-left: 3px solid #b9c0c8; background: #fafbfc;
  margin: 0 0 8pt; padding: 5pt 9pt; color: #2a2f36; }
blockquote p { margin: 0 0 4pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt;
  font-size: 8.3pt; page-break-inside: avoid; }
th, td { border: 1px solid #ccd1d6; padding: 2.6pt 4pt; text-align: left;
  vertical-align: top; }
th { background: #eceff3; font-weight: 600; }
tbody tr:nth-child(even) { background: #fafbfc; }
img { max-width: 100%; height: auto; display: block; margin: 6pt 0; }
a { color: #1a5fb4; text-decoration: none; }
hr { border: none; border-top: 1px solid #ddd; margin: 10pt 0; }
strong { font-weight: 700; }
h2, h3, h4 { page-break-after: avoid; }
ol.toc { list-style: none; padding-left: 0; }
ol.toc li { margin: 2pt 0; padding-left: 14pt; text-indent: -14pt; }
ol.toc li a { color: #16191d; }
#toc-heading { page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
"""


def md_to_html(text: str) -> str:
    text = text.replace("\r\n", "\n")
    md = markdown.Markdown(
        extensions=["extra", "tables", "fenced_code", "sane_lists", "toc",
                    "admonition", "attr_list"],
        output_format="html5",
    )
    return md.convert(text)


def inject_figures(body_html: str, src: str) -> str:
    """Turn the figures table into real embedded images."""
    import html as _h

    figdir = os.path.join(ROOT, "figures")
    names = sorted(
        f for f in os.listdir(figdir)
        if f.lower().endswith(".png") and f != "fig10_cost_matched.png"
    )
    names.append("fig10_cost_matched.png")

    captions = {}
    for line in open(src, encoding="utf-8"):
        m = re.match(r"^\|\s*`figures/([^`]+)`\s*\|\s*(.*?)\s*\|\s*$", line)
        if m:
            captions[m.group(1)] = m.group(2)

    blocks = []
    for n in names:
        path = os.path.join(figdir, n)
        if not os.path.exists(path):
            continue
        cap = captions.get(n, "")
        uri = "file://" + os.path.join(figdir, n)
        blocks.append(
            f'<figure><img src="{uri}" alt="{_h.escape(cap)}">'
            f'<figcaption>{_h.escape(n)} — {cap}</figcaption></figure>'
        )
    if not blocks:
        return body_html

    gallery = (
        '<h2>Figure gallery</h2>\n'
        + "\n".join(blocks)
        + "\n"
    )
    marker = '<h2 id="figures">Figures</h2>'
    if marker in body_html:
        return body_html.replace(marker, gallery + marker, 1)
    return body_html + gallery


def build_toc(body_html: str) -> str:
    """A static table of contents from the h2 headings."""
    items = re.findall(
        r'<h2 id="([^"]+)">(.*?)</h2>', body_html, flags=re.S
    )
    if not items:
        return ""
    lis = []
    for hid, text in items:
        label = re.sub(r"<[^>]+>", "", text).strip()
        lis.append(f'<li><a href="#{hid}">{html.escape(label)}</a></li>')
    return (
        '<h2 id="toc-heading">Contents</h2>\n<ol class="toc">\n'
        + "\n".join(lis)
        + "\n</ol>\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--title", default="OFSW-Net — Final Report")
    ap.add_argument("--no-figures", action="store_true",
                    help="skip the figure gallery (documents with no "
                         "figure table, e.g. the manuscript)")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    html_tmp = os.path.join(ROOT, ".report_build",
                            os.path.splitext(os.path.basename(out))[0] + ".html")

    with open(src, encoding="utf-8") as fh:
        raw = fh.read()

    body = md_to_html(raw)
    if not args.no_figures:
        body = inject_figures(body, src)

    toc = build_toc(body)
    first_h2 = re.search(r'<h2 ', body)
    if first_h2 and toc:
        body = body[: first_h2.start()] + toc + body[first_h2.start() :]

    title = args.title
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style></head>
<body>{body}</body></html>"""

    os.makedirs(os.path.dirname(html_tmp), exist_ok=True)
    with open(html_tmp, "w", encoding="utf-8") as fh:
        fh.write(doc)

    cmd = [
        "google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=20000",
        f"--print-to-pdf={out}", f"file://{html_tmp}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout[-2000:])
    if res.returncode != 0:
        print(res.stderr[-4000:], file=sys.stderr)
    if os.path.exists(out):
        print(f"OK -> {out} ({os.path.getsize(out)} bytes)")
        return 0
    print("PDF not produced", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
