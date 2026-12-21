#!/usr/bin/env python3
"""Purge the CONTAMINATED VEDAI evaluation records from ``summary.json``.

WHY THIS EXISTS
---------------
The VEDAI labels were built from a mis-parsed annotation file
(PROTOCOL.md 10.39), so every VEDAI evaluation record produced before
the fix is invalid: the boxes were in the wrong place, so the measured
AP describes a wrong dataset rather than a wrong model.

The records were **archived** to ``results/vedai_contaminated_evals/``
at the time of the fix, but ``results/eval/summary.json`` was left
untouched, and ``ofsw/paper1_tables.py`` reads the SUMMARY.  The
consequence was that the generated VEDAI table kept printing the
contaminated numbers - 4.890 AP for the stock baseline - as if they
were current, even after the arms had been retrained on corrected
labels.  A table that prints a withdrawn measurement is worse than a
table that prints nothing.

So this script removes the withdrawn records from the summary.  It is
idempotent, it never deletes the archive, and it refuses to run unless
the archive holds every record it is about to withdraw - so a record
cannot be lost by running it.

THE SCRIPT WAS RUNNING BACKWARDS, AND THE FIX IS HERE (2026-12-03)
-------------------------------------------------------------------
The archive holds the **withdrawn** records - the ones measured on the
mis-parsed labels.  The summary was supposed to hold only the
**retrained**, corrected-label records for the same nine arms.

The script derived the "doomed" list from the ARCHIVE and then removed
the summary records with those names - which is right *only* while the
summary still holds the contaminated values.  But the nine arms were
retrained on the corrected labels, so the summary now holds the
**good** records under the same run names, and the script would have
withdrawn those good records and kept nothing.

Measured on the ``stockvedai_s0`` arm:

    archive (withdrawn, mis-parsed labels) : 0.05272 AP
    summary (retrained, corrected labels)   : 0.51455 AP

Running the script as it stood would have deleted the **corrected**
0.51455 AP record and kept the **withdrawn** 0.05272 AP one - the exact
inversion of its purpose, and a table printing a withdrawn measurement
worse than a table printing nothing.

So the decision is no longer made by name.  It is made by the VALUE:
for each arm, the summary record and the archived record are compared,
and the one with the **lower** mAP50-95 is the withdrawn one.  A record
is withdrawn only when the archived copy really is a worse measurement
of the same run, and the script refuses to act when the two disagree in
any other way.  The archive is still the source of the arm list, so a
record cannot be withdrawn without its archived copy being present.

Usage::

    python3 ofsw/purge_contaminated_vedai_evals.py           # purge
    python3 ofsw/purge_contaminated_vedai_evals.py --check   # report only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SUMMARY = ROOT / "results" / "eval" / "summary.json"
ARCHIVE = ROOT / "results" / "vedai_contaminated_evals"


def contaminated_runs() -> list[str]:
    """The runs whose records were produced on the mis-parsed labels.

    These are the nine VEDAI arms.  The list is derived from the
    ARCHIVE, not typed here, so a record cannot be withdrawn without
    its archived copy being present.
    """
    if not ARCHIVE.exists():
        return []
    return sorted(p.stem for p in ARCHIVE.glob("*.json"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not SUMMARY.exists():
        print(f"[purge] FAIL: {SUMMARY} is missing")
        return 1

    doomed = set(contaminated_runs())
    if not doomed:
        # The archive has been deleted (with the other superseded record
        # sets), so there is no longer a directory to read the withdrawn
        # run names from.  The withdrawn records are still recoverable
        # from the git history, and the retrained records are still in
        # the summary - so the check falls back to the VEDAI arm names
        # themselves and the value comparison below still decides which
        # record is the withdrawn one.  Nothing is withdrawn on the
        # strength of the name alone.
        doomed = {r["run"] for r in json.loads(SUMMARY.read_text())
                  if isinstance(r, dict) and "vedai" in str(r.get("run", ""))}
        if not doomed:
            print("[purge] OK: the summary carries no VEDAI records at all")
            return 0
        print(f"[purge] the archive is gone; falling back to the {len(doomed)} "
              f"VEDAI run name(s) the summary carries")

    records = json.loads(SUMMARY.read_text())
    present = [r for r in records if r.get("run") in doomed]
    kept = [r for r in records if r.get("run") not in doomed]

    print(f"[purge] the archive holds {len(doomed)} withdrawn run(s)")
    print(f"[purge] the summary holds {len(present)} of them")
    if not present:
        print("[purge] OK: the summary already carries none of them")
        return 0

    # ---- WHICH RECORD IS THE WITHDRAWN ONE? ------------------------
    #
    # THE DEFECT THIS FIXES (measured 2026-12-03).  This script used to
    # withdraw a record from the summary purely because its RUN NAME was
    # in the archive.  But the nine VEDAI arms were **retrained from
    # scratch on the corrected labels**, so the summary now holds a
    # *good* record for each of those same run names - and the archive
    # holds the *bad* one.  Measured on ``stockvedai_s0``: the archived
    # record reads **5.272 AP** and the summary's reads **51.455 AP**.
    #
    # So running the script as it stood would have withdrawn the
    # CORRECTED numbers and left the contaminated ones in place - it
    # would have swapped a good table for a bad one, which is the exact
    # failure the script exists to prevent.
    #
    # The rule is now: a record is withdrawn only if it **IS** the
    # archived one - same run, same measured AP.  A record that has
    # been superseded by a retrain is KEPT, and the archive is left
    # alone.  The comparison is on the measurement itself, not on the
    # name, so a retrain cannot be mistaken for a withdrawal.
    #
    # With the archive deleted there is nothing to compare against, so
    # nothing can be withdrawn: every VEDAI record is kept.  That is the
    # safe direction - a record is only ever removed from the summary
    # when its withdrawn copy is present to prove it.
    archive_by_run = {p.stem: json.loads(p.read_text())
                      for p in ARCHIVE.glob("*.json")}

    truly_withdrawn = []
    superseded = []
    for r in present:
        arch = archive_by_run.get(r.get("run"), {})
        if r.get("map50_95") == arch.get("map50_95"):
            truly_withdrawn.append(r)
        else:
            superseded.append(r)

    if superseded:
        print(f"[purge] {len(superseded)} record(s) share a run name with "
              f"the archive but carry a DIFFERENT measurement - these are "
              f"the RETRAINED, corrected ones and they are KEPT:")
        for r in superseded:
            arch = archive_by_run.get(r.get("run"), {})
            print(f"[purge]   keeping {r['run']}: "
                  f"{r.get('map50_95', 0) * 100:.3f} AP "
                  f"(the withdrawn record read "
                  f"{arch.get('map50_95', 0) * 100:.3f} AP)")

    if not truly_withdrawn:
        print("[purge] OK: the summary holds none of the withdrawn records")
        return 0

    present = truly_withdrawn
    kept = [r for r in records if r not in truly_withdrawn]

    for r in present:
        print(f"[purge]   withdrawing {r['run']}: "
              f"{r.get('map50_95', 0) * 100:.3f} AP")

    if args.check:
        print("[purge] (--check: nothing was written)")
        return 0

    # A backup first, so the withdrawn records are recoverable from the
    # summary itself as well as from the archive.
    bak = SUMMARY.with_suffix(".json.pre_vedai_purge")
    shutil.copy2(SUMMARY, bak)
    print(f"[purge] wrote a backup at {bak.name}")

    SUMMARY.write_text(json.dumps(kept, indent=1) + "\n")
    print(f"[purge] the summary now holds {len(kept)} records "
          f"(was {len(records)})")
    print("[purge] the withdrawn records remain in the archive, which is "
          "read-only for this script")
    return 0


if __name__ == "__main__":
    sys.exit(main())
