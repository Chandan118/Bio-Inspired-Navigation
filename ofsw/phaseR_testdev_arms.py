#!/usr/bin/env python3
"""Write the Phase R test-dev arm set - BEFORE the split is read.

WHY THIS EXISTS
---------------
    The protocol (PROTOCOL.md section 2) says the test split is touched
    ONCE, at the very end, with the arm set fixed in advance.  The
    existing ``ofsw/testdev_arms.json`` is the Phase-N set, and it
    does not contain any of the Phase R arms - so reading test-dev now
    would report the OLD study's arms and say nothing about Phase R.

    So this script writes the Phase R arm set into that file, and it
    does so BEFORE ``ofsw/eval_testdev.py`` runs.  The file is then
    committed to git, so the arm set is on the record before the
    measurement - which is the whole point.

WHAT IT DOES NOT DO
-------------------
    It does not read the split, and it does not look at any number.  It
    is a list of arms and seeds, and nothing else.

THE ARMS
--------
    The method and its single-pass control, plus the matched-cost
    controls, at the seeds they have.

    ``tilemix_736``       the method, 5 seeds (0-4) after the R3
                          expansion.
    ``tilemix_ctrl_736``  the single-pass control, 5 seeds (0-4).
    ``stock_736``         the matched-cost stock control, 5 seeds (0-4).
    ``p2_672``            the matched-cost P2 control, 3 seeds (0-2).

    The seeds are only written for the runs that EXIST and are FINISHED,
    so the arm set cannot name a run that was never trained.  A run that
    is missing is a fact about the study, and it is recorded in the
    file's own note.

Usage::

    python3 -m ofsw.phaseR_testdev_arms --write
    python3 -m ofsw.phaseR_testdev_arms --show
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ofsw.paths import ROOT

#: The file that holds the arm set.  It is the SAME file
#: ``ofsw/eval_testdev.py`` reads - there is one arm set, and the
#: script reads it and nothing else.
ARMS_FILE = ROOT / "ofsw" / "testdev_arms.json"

#: The arms Phase R adds, and the seeds they may have.
#:
#: The seed list is the MAXIMUM; only the seeds whose runs exist and are
#: finished are written.
PHASE_R_ARMS = {
    "tilemix_736": (0, 1, 2, 3, 4),
    "tilemix_ctrl_736": (0, 1, 2, 3, 4),
    "stock_736": (0, 1, 2, 3, 4),
    "p2_672": (0, 1, 2),
}

#: The arms the earlier phases already measured, kept in the file so the
#: held-out table can show the whole study and not only Phase R.
#:
#: They are already in ``results/testdev/``, from the Phase-N read of
#: 2026-11-21, so they are NOT re-measured - they are carried over.
CARRIED_OVER_ARMS = {
    "baseline_stock": (0, 1, 2),
    "p2": (0, 1, 2),
    "p2_haarstem_1280": (0, 1, 2),
    "stock_800": (0, 1, 2),
    "stock_1024": (0, 1, 2),
}

SPLIT_NAME = "test-dev"


def run_is_finished(variant: str, seed: int) -> bool:
    """True if the run exists and is a FINISHED run.

    An unfinished run's ``best.pt`` is a mid-training checkpoint, and
    measuring it would put a half-trained model in the held-out table.
    """
    d = ROOT / "runs" / f"{variant}_s{seed}"
    if not (d / "weights" / "best.pt").exists():
        return False
    if (d / "manifest.json").exists():
        return True
    # A run without a manifest is a legacy run: it is finished when its
    # results.csv reached the protocol's epoch count.
    import csv

    csv_path = d / "results.csv"
    if not csv_path.exists():
        return False
    try:
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        return bool(rows) and int(float(rows[-1]["epoch"])) >= 100
    except Exception:
        return False


def build() -> dict:
    """The arm set, as it will be written."""
    arms: dict[str, list[int]] = {}
    missing: list[str] = []

    for variant, seeds in PHASE_R_ARMS.items():
        have = [s for s in seeds if run_is_finished(variant, s)]
        if have:
            arms[variant] = have
        else:
            missing.append(variant)
        for s in seeds:
            if s not in have:
                missing.append(f"{variant}_s{s}")

    for variant, seeds in CARRIED_OVER_ARMS.items():
        have = [s for s in seeds if run_is_finished(variant, s)]
        if have:
            arms[variant] = have

    return {
        "_comment": [
            "The test-dev arm set, fixed BEFORE the split is read.",
            "",
            "This file is the single source of truth for which arms are",
            "measured on VisDrone test-dev.  It is committed to git before",
            "the read, so the decision of what is measured cannot be made",
            "after seeing the numbers.",
            "",
            "ofsw/eval_testdev.py reads THIS FILE and nothing else.",
            "",
            "The Phase R arms were added by ofsw/phaseR_testdev_arms.py",
            "immediately before the Phase R read of the split.  The arms",
            "from the earlier phases are carried over from the Phase-N",
            "read of 2026-11-21 and are NOT re-measured.",
            "",
            "Rules, unchanged from Phase N:",
            "  * split = test-dev, and NOTHING else changes (same shared",
            "    evaluator, same conf/iou/max_det, same code path as every",
            "    val number);",
            "  * no tuning and no model selection - whatever comes out is",
            "    reported;",
            "  * every arm is measured at the resolution it was TRAINED at.",
        ],
        "split": SPLIT_NAME,
        "arms": arms,
        "_phase_r_missing": sorted(set(missing)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    data = build()
    if args.write:
        ARMS_FILE.write_text(json.dumps(data, indent=2) + "\n")
        print(f"[phaseR-testdev-arms] wrote {ARMS_FILE}")
        print(f"[phaseR-testdev-arms] arms: "
              f"{ {k: len(v) for k, v in data['arms'].items()} }")
        if data["_phase_r_missing"]:
            print("[phaseR-testdev-arms] NOT finished (so NOT in the arm "
                  f"set): {', '.join(data['_phase_r_missing'])}")
        print("[phaseR-testdev-arms] COMMIT THIS FILE BEFORE READING THE "
              "SPLIT.")
        return 0

    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
