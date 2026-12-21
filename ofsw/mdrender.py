#!/usr/bin/env python3
"""A small, dependency-free Markdown renderer.

Why this exists
---------------
    The site's pages are the project's own reports - ``REPORT.md``,
    ``results/RESULTS.md``, ``results/DECISION.md`` and the rest.  They
    are already written in Markdown, so the site should render them
    rather than paraphrase them: a paraphrase is a second copy of the
    numbers, and a second copy is a second chance to be wrong.

    There is no ``markdown`` package in the pinned environment, and
    installing one would add a dependency to a project whose whole
    point is that it runs from a checked-in environment.  So this
    renders the subset of Markdown the reports actually use:

    * ATX headings (``#`` .. ``######``)
    * pipe tables, with the ``|---|`` alignment row
    * fenced code blocks (``` ```)
    * block quotes (``>``)
    * unordered and ordered lists
    * horizontal rules (``---``)
    * inline ``code``, ``**bold**`` and ``*italic*``
    * links ``[text](url)`` and images ``![alt](url)``

    Everything is HTML-escaped before the inline markup is applied, so a
    stray ``<`` in a report cannot inject markup into the page.

Usage::

    from ofsw.mdrender import render
    html = render(Path("REPORT.md").read_text())
"""

from __future__ import annotations

import html as _html
import re

#: The inline patterns applied to a paragraph's text, in order.
_INLINE = [
    # Images before links: the syntax differs only by the leading '!'.
    (re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+&quot;[^&]*&quot;)?\)"),
     r'<img src="\2" alt="\1" loading="lazy">'),
    (re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+&quot;[^&]*&quot;)?\)"),
     r'<a href="\2">\1</a>'),
]

#: ``**bold**``.  The content may contain SINGLE asterisks (so that
#: ``**bold with *italic* inside**`` is matched as one bold span), but
#: not a ``**`` of its own.
_BOLD = re.compile(r"\*\*((?:(?!\*\*).)+?)\*\*", re.S)

#: ``*italic*``.  Neither side may be part of a ``**`` span, the content
#: may not contain an asterisk at all, and it may not start or end with
#: whitespace - which is what stops ``a * b * c`` (a multiplication) from
#: being read as emphasis.
_ITALIC = re.compile(r"(?<![\*\w])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?!\*)")

#: A code span.  CommonMark allows the opening and closing backtick
#: runs to be LONGER than one character, and the reports use that: a
#: span whose content contains a backtick is written with two
#: backticks (`` ``gamma = 0`` ``).  A one-backtick pattern matches
#: only the first and last backtick of such a run and leaves the rest
#: as literal text.
_CODE = re.compile(r"(?P<ticks>`+)(?P<body>.+?)(?P=ticks)", re.S)


def _strip_code(text: str, codes: list[str]) -> str:
    """Replace the code spans in ``text`` with placeholders.

    The spans are taken out FIRST and put back LAST, so that a ``*`` or
    a backtick inside a code span is never read as emphasis or as
    another code span.  That is the one thing that would corrupt a
    report full of shell commands and file paths.

    The placeholder is a character that cannot appear in the escaped
    text (``\\x00``), so it cannot collide with the content.
    """
    def _hold(m: re.Match) -> str:
        body = m.group("body")
        # CommonMark strips one leading and one trailing space from a
        # code span's content, if both are present.
        if len(body) > 2 and body.startswith(" ") and body.endswith(" "):
            body = body[1:-1]
        codes.append(f"<code>{body}</code>")
        return f"\x00CODE{len(codes) - 1}\x00"

    return _CODE.sub(_hold, text)

#: A table row that is only a separator, e.g. ``|---|---|``.
_ROW_SEP = re.compile(r"^\|[\s:\-\|]+\|$")


def _inline(text: str, depth: int = 0) -> str:
    """Apply the inline markup to an already-escaped string.

    The rules are applied recursively to the *content* of a bold or
    italic span, so nested markup (``**bold with *italic* inside**``) is
    rendered rather than left half-applied.

    Code spans are extracted FIRST and put back last, so that a ``*``
    inside a code span is never read as emphasis - which is the one
    thing that would corrupt a report full of shell commands.
    """
    if depth > 3:
        # A guard against pathological nesting; nothing in the reports
        # comes close to it.
        return text

    # ---- code spans, held aside ------------------------------------
    codes: list[str] = []
    text = _strip_code(text, codes)

    # ---- links and images -------------------------------------------
    for pattern, repl in _INLINE:
        text = pattern.sub(repl, text)

    # ---- bold, with the content rendered recursively ----------------
    text = _BOLD.sub(
        lambda m: f"<strong>{_inline(m.group(1), depth + 1)}</strong>",
        text)

    # ---- italic ------------------------------------------------------
    text = _ITALIC.sub(
        lambda m: f"<em>{_inline(m.group(1), depth + 1)}</em>",
        text)

    # ---- the code spans go back --------------------------------------
    for idx, code in enumerate(codes):
        text = text.replace(f"\x00CODE{idx}\x00", code)
    return text


def _split_row(line: str) -> list[str]:
    """Split a pipe-table row into its cells."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    # Split on the pipe that is not inside a code span.
    cells, buf, in_code = [], [], False
    for ch in line:
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def _alignments(sep_line: str) -> list[str]:
    """Read the alignment markers out of a table's separator row."""
    out = []
    for cell in _split_row(sep_line):
        cell = cell.strip()
        if cell.startswith(":") and cell.endswith(":"):
            out.append("center")
        elif cell.endswith(":"):
            out.append("right")
        else:
            out.append("left")
    return out


def render(text: str) -> str:
    """Render a Markdown document to an HTML fragment.

    The fragment is meant to be dropped into the page template; it has
    no ``<html>``/``<body>`` wrapper of its own.
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # ---- fenced code block -------------------------------------
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            block: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1  # the closing fence
            cls = f' class="lang-{_html.escape(lang)}"' if lang else ""
            body = _html.escape("\n".join(block))
            out.append(f"<pre><code{cls}>{body}\n</code></pre>")
            continue

        # ---- blank line ---------------------------------------------
        if not stripped:
            i += 1
            continue

        # ---- horizontal rule ----------------------------------------
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            out.append("<hr>")
            i += 1
            continue

        # ---- heading ------------------------------------------------
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{_inline(_html.escape(m.group(2)))}</h{level}>")
            i += 1
            continue

        # ---- block quote ---------------------------------------------
        if stripped.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            inner = render("\n".join(quote))
            out.append(f"<blockquote>{inner}</blockquote>")
            continue

        # ---- table ----------------------------------------------------
        if ("|" in stripped and i + 1 < n
                and _ROW_SEP.match(lines[i + 1].strip())
                and "|" in lines[i + 1]):
            header = _split_row(lines[i])
            aligns = _alignments(lines[i + 1])
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                body_rows.append(_split_row(lines[i]))
                i += 1
            out.append(_table_html(header, aligns, body_rows))
            continue

        # ---- list ------------------------------------------------------
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            out.append(_list_html(lines, i))
            i = _list_end(lines, i)
            continue

        # ---- paragraph ---------------------------------------------------
        para: list[str] = []
        while i < n and lines[i].strip() and not re.match(
                r"^\s*(#{1,6}\s|>|```|\|)", lines[i]) and not re.fullmatch(
                    r"-{3,}|\*{3,}|_{3,}", lines[i].strip()) and not re.match(
                    r"^\s*([-*+]|\d+\.)\s+", lines[i]):
            para.append(lines[i].strip())
            i += 1
        if para:
            # The lines are joined with a space, but a bold span that
            # runs across a line break must keep the break: the '**' is
            # still open at the end of the first line, and joining with
            # a space is what makes the span matchable at all.
            joined = " ".join(para)
            out.append(f"<p>{_inline(_html.escape(joined))}</p>")
        else:
            i += 1

    return "\n".join(out)


def _table_html(header: list[str], aligns: list[str],
                rows: list[list[str]]) -> str:
    """Render one pipe table."""
    def cell_html(text: str, align: str, tag: str) -> str:
        cls = f' class="a-{align}"' if align != "left" else ""
        return f"<{tag}{cls}>{_inline(_html.escape(text))}</{tag}>"

    parts = ["<div class='tw'><table>", "<thead><tr>"]
    for idx, h in enumerate(header):
        parts.append(cell_html(h, aligns[idx] if idx < len(aligns) else "left",
                               "th"))
    parts.append("</tr></thead>")
    parts.append("<tbody>")
    for row in rows:
        parts.append("<tr>")
        for idx, c in enumerate(row):
            align = aligns[idx] if idx < len(aligns) else "left"
            parts.append(cell_html(c, align, "td"))
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _list_end(lines: list[str], start: int) -> int:
    """Return the index just past the list that starts at ``start``."""
    i = start
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            # A blank line ends the list unless the next line continues it.
            if i + 1 < n and re.match(r"^\s*([-*+]|\d+\.)\s+", lines[i + 1]):
                i += 1
                continue
            break
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            i += 1
            continue
        # A continuation line (indented text under an item).
        if line.startswith(("  ", "\t")) and i > start:
            i += 1
            continue
        break
    return i


def _list_html(lines: list[str], start: int) -> str:
    """Render the list that starts at ``start``.

    An item's text is collected ACROSS its continuation lines before
    it is rendered.  That matters because the reports wrap a list item
    across lines *inside* a bold span::

        2. **The real condition gate is WORSE than the random control.** -0.31 AP
           against a threshold of 0.30 AP threshold. **Replacing the predicted
           condition with a random one IMPROVES the model.**

    Rendering the first line on its own would leave its '**' unclosed,
    so the literal asterisks would end up on the page.
    """
    first = lines[start]
    ordered = bool(re.match(r"^\s*\d+\.\s+", first))
    tag = "ol" if ordered else "ul"
    parts = [f"<{tag}>"]
    i = start
    n = len(lines)

    def _continues(idx: int) -> bool:
        """Is ``idx`` a continuation of the item that started before it?"""
        if idx >= n:
            return False
        line = lines[idx]
        if not line.strip():
            # A blank line ends the item unless the next line continues.
            return idx + 1 < n and re.match(
                r"^\s*([-*+]|\d+\.)\s+", lines[idx + 1]) is not None
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            return False
        return line.startswith(("  ", "\t"))

    while i < n:
        line = lines[i]
        if not line.strip():
            if i + 1 < n and re.match(r"^\s*([-*+]|\d+\.)\s+", lines[i + 1]):
                i += 1
                continue
            break
        m = re.match(r"^\s*([-*+]|\d+\.)\s+(.*)$", line)
        if m:
            # Collect the item's whole text, across its continuation
            # lines, before rendering it.
            item_lines = [m.group(2)]
            i += 1
            while _continues(i):
                item_lines.append(lines[i].strip())
                i += 1
            text = " ".join(item_lines)
            parts.append(f"<li>{_inline(_html.escape(text))}</li>")
            continue
        break
    parts.append(f"</{tag}>")
    return "".join(parts)
