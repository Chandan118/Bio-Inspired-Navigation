#!/usr/bin/env python3
"""Fill the manuscript's size-band section (5.5) from the artifact.

WHY THIS IS A SEPARATE SCRIPT
-----------------------------
The manuscript's rule is that no number in it is typed by hand.  The
size-band table was the one place where that rule was broken: the table
and the prose that reads it (``11.98 -> 12.00``, ``13.69``, ``20.14``)
were typed in by hand from a measurement that was then RE-MEASURED with
the correct preprocessing (PROTOCOL.md 10.47).  The table was still
showing the old numbers, and the checker could not see it, because the
check compares the manuscript's table against ``results/PAPER1_TABLES.md``
- and that file is regenerated from the artifact, so it moved, while the
manuscript did not.

So this script regenerates BOTH the table and the sentence that reads
it, from ``results/size_ap.json``, and the prose is computed rather than
phrased: the numbers it quotes are the same numbers the table carries,
read out of the same dictionary.

The prose it writes is deliberately conditional.  The claim "the tiny
band is unchanged" is a claim about a DIFFERENCE between two arms, and
whether that difference is "unchanged" depends on how big it is relative
to the seed-to-seed spread.  So the sentence compares the difference
against the spread and says "unchanged" only when the difference is
inside it - otherwise it says what the difference actually is.  A
sentence that asserts "unchanged" no matter what the numbers say would be
a claim with no measurement behind it, which is the exact failure this
script exists to prevent.

Usage::

    python3 ofsw/fill_size_band_section.py            # write the section
    python3 ofsw/fill_size_band_section.py --check    # check only
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"
SIZE_AP = ROOT / "results" / "size_ap.json"

#: The heading of the section this script owns.  The section's BODY is
#: written between the ``BEGIN FILLED:size-band`` / ``END FILLED:size-band``
#: markers, so the heading itself is owned by the reframe script and only
#: the generated table and the prose that reads it are owned here.
HEADING = "### Size-band decomposition"

#: The markers the generated body lives between.
BEGIN_MARK = "<!-- BEGIN FILLED:size-band"
END_MARK = "<!-- END FILLED:size-band -->"

#: The conclusion's sentence that quotes the band numbers.  It is
#: rewritten by this script too, because it quoted the same hand-typed
#: numbers and would have gone stale the same way (PROTOCOL.md 10.50).
#:
#: The sentence is identified by a stable prefix and the part that
#: follows it up to the end of the paragraph is replaced, so the
#: surrounding prose is untouched.
CONCLUSION_PREFIX = (
    "**A method's stated purpose should be checked against the "
    "measurement it implies.**")
CONCLUSION_TAIL = (
    "The size-band decomposition costs one evaluation pass and no training "
    "at all, and it is the fastest diagnostic we found in this study — "
    "considerably faster than training the ablation that would have "
    "revealed the same thing.")

#: The arms the table carries, in the order it carries them.  These are
#: the arms the section argues from: the baseline, the branch, the
#: branch's image-gated variant, the P2 head, the lossless stem and the
#: resolution arm.
ARMS = [
    ("baseline_stock", "baseline_stock"),
    ("haarpar_static", "haarpar_static"),
    ("haarpar_image", "haarpar_image"),
    ("p2", "p2"),
    ("p2_haarstem_1280", "p2_haarstem_1280"),
    ("stock_1024", "stock_1024"),
]

BANDS = ("tiny", "small", "medium")

#: The size-wise section is preceded by the table marker.  Everything
#: between the heading and the next ``###`` is replaced.
NEXT_HEADING = re.compile(r"^### ", re.M)


def _band_means() -> dict[str, dict[str, list[float]]]:
    """{arm: {band: [AP per seed]}} from ``results/size_ap.json``."""
    if not SIZE_AP.is_file():
        return {}
    records = json.loads(SIZE_AP.read_text())
    records = records if isinstance(records, list) else records.get("records", [])
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        run = r.get("run", "")
        # ``baseline_stock_s0`` -> ``baseline_stock``; the arm name is the
        # run name without its seed suffix.
        arm = re.sub(r"_s\d+$", "", run)
        for band, v in (r.get("bands") or {}).items():
            try:
                out[arm][band].append(float(v["ap"]) * 100.0)
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _fmt(vals: list[float]) -> str:
    """The cell for one arm and band: the mean over the seeds."""
    if not vals:
        return "—"
    return f"{statistics.mean(vals):.2f}"


def _diff(base: list[float], other: list[float]) -> tuple[float, float]:
    """(the mean difference in AP, the standard error of that difference).

    The standard error of the DIFFERENCE is the pooled spread of the two
    arms, which is the right yardstick for "is this difference real?".
    """
    if not base or not other:
        return 0.0, 0.0
    d = statistics.mean(other) - statistics.mean(base)
    s_b = statistics.stdev(base) if len(base) > 1 else 0.0
    s_o = statistics.stdev(other) if len(other) > 1 else 0.0
    se = (s_b ** 2 + s_o ** 2) ** 0.5
    return d, se


def build_section() -> str | None:
    """The section's markdown, or None if the artifact is not there."""
    bands = _band_means()
    if not bands:
        return None

    rows = []
    table: dict[str, dict[str, str]] = {}
    for label, arm in ARMS:
        if arm not in bands:
            continue
        cells = {b: _fmt(bands[arm].get(b, [])) for b in BANDS}
        table[arm] = cells
        rows.append(f"| `{label}` | " + " | ".join(cells[b] for b in BANDS) + " |")
    if not rows:
        return None

    lines = [
        "**Table 4** (generated): AP by object-size band.",
        "",
        "| arm | tiny | small | medium |",
        "|---|---|---|---|",
        *rows,
        "",
    ]

    # ---- the sentence that reads the table --------------------------
    #
    # Every number quoted below is read out of the same dictionary the
    # table was built from, so the sentence cannot disagree with the
    # table above it.
    base = bands.get("baseline_stock", {}).get("tiny", [])
    meth = bands.get("haarpar_static", {}).get("tiny", [])
    p2 = bands.get("p2", {}).get("tiny", [])
    stem = bands.get("p2_haarstem_1280", {}).get("tiny", [])
    res = bands.get("stock_1024", {}).get("tiny", [])

    if not (base and meth):
        return "\n".join(lines)

    d, se = _diff(base, meth)
    base_mean = statistics.mean(base)
    meth_mean = statistics.mean(meth)

    if se == 0.0 or abs(d) <= se:
        verdict = (f"at **parity** ({base_mean:.2f} → "
                   f"{meth_mean:.2f}, a difference of {d:+.2f} AP against a "
                   f"seed-to-seed spread of {se:.2f})")
    else:
        verdict = (f"**+{d:+.2f} AP** higher ({base_mean:.2f} → "
                   f"{meth_mean:.2f}), against a "
                   f"seed-to-seed spread of {se:.2f}")

    parts = [f"The size-band decomposition says **where** the accuracy "
             f"comes from. The parallel Haar branch is a "
             f"wavelet-style downsampler on a small-object benchmark, and "
             f"in the tiny band it is {verdict}."]
    if p2:
        parts.append(f"The **P2 head** is what moves the tiny band "
                     f"({statistics.mean(p2):.2f} against the stock "
                     f"baseline's {base_mean:.2f})")
        if stem:
            parts[-1] += (f", and the **lossless Haar stem behind it** "
                          f"moves it further ({statistics.mean(stem):.2f})")
        if res:
            parts[-1] += (f", while **input resolution** moves it decisively "
                          f"({statistics.mean(res):.2f} at 1024 px)")
        parts[-1] += (" - the finest-scale detection head and the finest "
                      "spatial scale are the two things that matter, and the "
                      "lossless stem is the architectural way to get the "
                      "second one without buying the pixels.")
    lines.append(" ".join(parts))
    lines.append("")
    return "\n".join(lines)


def build_conclusion(bands: dict[str, dict[str, list[float]]]) -> str | None:
    """The conclusion's sentence, with the band numbers filled in.

    It quotes the SAME numbers as the section, read out of the SAME
    dictionary, so the two cannot disagree.  The wording of the verdict
    is shared with the section for the same reason: "unchanged" is
    asserted only when the difference is inside the seed-to-seed spread.
    """
    base = bands.get("baseline_stock", {}).get("tiny", [])
    meth = bands.get("haarpar_static", {}).get("tiny", [])
    p2 = bands.get("p2", {}).get("tiny", [])
    stem = bands.get("p2_haarstem_1280", {}).get("tiny", [])
    res = bands.get("stock_1024", {}).get("tiny", [])
    if not (base and meth and p2 and res):
        return None

    d, se = _diff(base, meth)
    base_mean = statistics.mean(base)
    meth_mean = statistics.mean(meth)
    p2_mean = statistics.mean(p2)
    res_mean = statistics.mean(res)
    stem_mean = statistics.mean(stem) if stem else None

    if se == 0.0 or abs(d) <= se:
        verdict = (f"the tiny band is at parity ({base_mean:.2f} → "
                   f"{meth_mean:.2f} AP)")
    else:
        verdict = (f"the tiny band moves by {d:+.2f} AP "
                   f"({base_mean:.2f} → {meth_mean:.2f} AP)")

    stem_clause = ""
    if stem_mean is not None:
        stem_clause = (f", and the lossless Haar stem behind it reaches "
                       f"{stem_mean:.2f}")

    return (f"{CONCLUSION_PREFIX} The size-band decomposition is a direct "
            f"test of where the accuracy comes from, and it says "
            f"{verdict} for the parallel branch, while the **P2 head** "
            f"moves the tiny band to {p2_mean:.2f}{stem_clause}, and input "
            f"resolution moves it to {res_mean:.2f}. The finest-scale "
            f"detection head and the finest spatial scale are the two things "
            f"that matter. {CONCLUSION_TAIL}")


def replace_section(text: str, new_body: str) -> str:
    """Write the generated body between the section's fill markers.

    The heading is owned by the reframe script and only the generated
    table and the prose that reads it are owned here, so the replacement
    happens between the markers rather than over a whole section.  The
    body is the table and the sentence - the heading is NOT repeated
    inside it, because the heading is already in the manuscript above
    the markers.
    """
    if BEGIN_MARK not in text or END_MARK not in text:
        raise SystemExit(f"[fill-size] the markers {BEGIN_MARK!r} / "
                         f"{END_MARK!r} are not in the manuscript")
    start = text.index(BEGIN_MARK)
    end = text.index(END_MARK, start)
    # The body is written directly after the BEGIN marker's line, so the
    # block reads as: opening marker, blank line, body, blank line,
    # closing marker.
    body = new_body.strip()
    if body.startswith(HEADING):
        body = body[len(HEADING):].strip()
    return (text[:start] + BEGIN_MARK + "\n\n" + body + "\n\n"
            + text[end:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="check that the manuscript carries the current "
                         "numbers, without writing")
    args = ap.parse_args()

    body = build_section()
    if body is None:
        print("[fill-size] FAIL: results/size_ap.json is missing or empty")
        return 1

    if not MANUSCRIPT.is_file():
        print(f"[fill-size] FAIL: {MANUSCRIPT} is missing")
        return 1

    current = MANUSCRIPT.read_text()
    if HEADING not in current:
        print(f"[fill-size] FAIL: the heading {HEADING!r} is not in the "
              f"manuscript")
        return 1
    if BEGIN_MARK not in current or END_MARK not in current:
        print(f"[fill-size] FAIL: the markers {BEGIN_MARK!r} / "
              f"{END_MARK!r} are not in the manuscript")
        return 1

    bands = _band_means()
    conclusion = build_conclusion(bands)

    if args.check:
        ok = body.strip() in current
        if ok and conclusion is not None:
            # The conclusion's prefix is matched whitespace-tolerantly,
            # for the same reason the write path matches it that way.
            pat = re.compile(r"\s+".join(re.escape(w)
                                         for w in CONCLUSION_PREFIX.split()))
            ok = bool(pat.search(current)) and conclusion.strip() in current
        if ok:
            print("[fill-size] OK: the manuscript carries the current "
                  "size-band numbers")
            return 0
        print("[fill-size] FAIL: the manuscript's size-band section does "
              "not match the artifact")
        return 1

    text = replace_section(current, body)
    if conclusion is not None:
        # The prefix is matched with a whitespace-tolerant regex, because
        # the manuscript wraps its lines and the prefix is split across
        # two of them.  A literal ``str.find`` on the unwrapped prefix
        # would silently miss it, and the conclusion would keep quoting
        # numbers that the artifact had moved on from.
        pat = re.compile(r"\s+".join(re.escape(w)
                                     for w in CONCLUSION_PREFIX.split()))
        m = pat.search(text)
        if m is None:
            print(f"[fill-size] WARNING: the conclusion's sentence starting "
                  f"{CONCLUSION_PREFIX!r} was not found; only the section "
                  f"was written.")
        else:
            # The paragraph runs from the prefix to the next blank line.
            start = m.start()
            end = text.find("\n\n", start)
            end = len(text) if end < 0 else end
            text = text[:start] + conclusion + text[end:]
    MANUSCRIPT.write_text(text)
    print(f"[fill-size] wrote the size-band section into {MANUSCRIPT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
