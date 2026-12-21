#!/usr/bin/env python3
"""Derive Paper 1's corrected control / target numbers FROM THE ARTIFACTS.

Why this exists
---------------
Three numbers in the documents are wrong, and they are wrong in a way that
a reader would notice if they checked: the matched-cost control is quoted as
"26.92 AP on 3 seeds" when the artifacts hold **27.013 AP on 5 seeds**, and
``stock_1024`` is quoted as "25.36 AP" when 25.36 is the **test-dev**
number and the val number is **32.911 AP**.

The failure mode is the same one this project has hit repeatedly (PROTOCOL
sections 10.19, 10.31, 10.47, 10.48): a number was copied from one context
into another and nobody re-derived it.  The fix is not "be careful"; the fix
is that **the corrected numbers are computed from the artifacts by a
script**, and the documents quote this script's output.

What this script does
---------------------
It reads ``results/eval/summary.json`` and the split-tagged evaluator
records, computes:

* the matched-cost control ``stock_736`` on **val**, as a 5-seed mean and
  as the 3-seed subset mean (seeds 0,1,2) - so the report can state which
  one it is quoting;
* the same control on **test-dev**, so the 3-seed subset can be checked
  against the artifact that produced the stale "26.92";
* ``stock_1024`` on **val** and on **test-dev**, which is what separates
  the two numbers that were being confused;
* the Phase-R **target** as the control plus the pre-declared 0.5 AP gate.

Every output value is printed with the artifact and the split it came from,
so the number in the report can be traced in one hop.

Usage::

    python3 ofsw/derive_corrected_numbers.py            # print the table
    python3 ofsw/derive_corrected_numbers.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "results" / "eval"
SUMMARY = EVAL_DIR / "summary.json"

#: The held-out split's records live in their own directory, NOT in
#: ``results/eval/``.  They used to be found by globbing every eval file
#: and trusting the ``split`` field; they are now read from where they
#: actually are, so the two can never be confused for one another.
TESTDEV_DIR = ROOT / "results" / "testdev"

#: The pre-declared Phase-Q margin: a method must beat the control by at
#: least this many AP points to be called an improvement (PROTOCOL).
MIN_GAIN_AP = 0.5

#: The arms this script derives numbers for.
ARMS = {
    "stock_736": "the matched-cost plain control",
    "stock_1024": "the 1024-px plain arm",
    "p2_haarstem_1280": "the method",
}


def _records() -> list[dict]:
    """Every evaluator record, from the summary and from the per-arm files.

    The summary holds the **val** records.  The **test-dev** records live in
    ``results/testdev/``, under the same run names, so a run name alone
    cannot identify a split - which is the whole problem this script exists
    to solve.  Each directory is read with its own split label, and the
    label is **not** taken from the record, so a mislabelled file cannot
    silently move a number into the wrong split.
    """
    out: list[dict] = []

    def _read(directory: Path, split: str) -> None:
        if not directory.exists():
            return
        for path in sorted(directory.glob("*.json")):
            if path.name == "summary.json":
                continue
            try:
                rec = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            for item in (rec if isinstance(rec, list) else [rec]):
                if isinstance(item, dict) and "map50_95" in item:
                    out.append({**item, "_split": split,
                                "_source": f"{directory.name}/{path.name}"})

    if SUMMARY.exists():
        data = json.loads(SUMMARY.read_text())
        if isinstance(data, list):
            for rec in data:
                if isinstance(rec, dict):
                    out.append({**rec, "_split": rec.get("split", "val"),
                                "_source": "eval/summary.json"})

    _read(EVAL_DIR, "val")
    _read(TESTDEV_DIR, "test-dev")

    return out


def _select(records: list[dict], arm: str, split: str) -> list[tuple[int, float]]:
    """The (seed, AP) pairs for one arm on one split.

    ``arm`` is the arm's **stem** (``stock_736``); the records are named
    ``stock_736_s<SEED>``.  The stem is matched with a boundary check, so
    ``stock_736`` never captures ``stock_7360`` and the AI-TOD arm
    ``stock_736aitod`` is not silently folded into the VisDrone arm - the
    suffix is part of the arm's identity, not a decoration.

    A run name encodes its seed as a ``_s<N>`` suffix.  Records without one
    are skipped, because a mean over an unidentifiable seed is not a seed
    statistic.
    """
    picked: list[tuple[int, float]] = []
    for rec in records:
        name = str(rec.get("run", ""))
        if not (name == arm or name.startswith(arm + "_s")):
            continue
        if rec.get("_split") != split:
            continue
        if "_s" not in name:
            continue
        try:
            seed = int(name.rsplit("_s", 1)[1])
        except ValueError:
            continue
        picked.append((seed, float(rec["map50_95"]) * 100.0))
    # One record per seed; the summary and the per-arm file can both carry
    # the same run, and they agree, so a duplicate is harmless but a
    # double-count would not be.
    seen: dict[int, float] = {}
    for seed, ap in picked:
        seen[seed] = ap
    return sorted(seen.items())


def _stats(pairs: list[tuple[int, float]]) -> dict:
    values = [v for _, v in pairs]
    if not values:
        return {"n": 0}
    out = {
        "n": len(values),
        "mean": st.mean(values),
        "values": values,
        "seeds": [s for s, _ in pairs],
    }
    if len(values) > 1:
        out["sd"] = st.stdev(values)
        out["se"] = st.stdev(values) / (len(values) ** 0.5)
    else:
        out["sd"] = 0.0
        out["se"] = 0.0
    return out


def derive() -> dict:
    records = _records()

    out: dict = {
        "_source_files": sorted({r["_source"] for r in records}),
        "_min_gain_ap": MIN_GAIN_AP,
        "arms": {},
    }

    for arm, role in ARMS.items():
        entry: dict = {"role": role}
        for split in ("val", "test-dev"):
            stats = _stats(_select(records, arm, split))
            if stats.get("n"):
                entry[split] = stats
        out["arms"][arm] = entry

    # The 3-seed subset of the val control: seeds 0, 1, 2.  This is the
    # number the Phase-Q verdict artifact was written from, and it is the
    # number the documents quote as "26.92".
    ctrl_val = out["arms"]["stock_736"].get("val", {})
    subset = [(s, v) for s, v in zip(ctrl_val.get("seeds", []),
                                     ctrl_val.get("values", []))
              if s in (0, 1, 2)]
    out["control_3seed_subset_val"] = _stats(subset)

    # The Phase-R target: the control plus the pre-declared margin.  Which
    # control? The full 5-seed mean, because the control now HAS five seeds
    # and quoting a 3-seed subset as the bar would be quoting a bar built
    # from a subset.
    ctrl_mean = ctrl_val.get("mean")
    if ctrl_mean is not None:
        out["phaseR_target_ap"] = ctrl_mean + MIN_GAIN_AP
        out["phaseR_target_source"] = (
            "stock_736 val 5-seed mean "
            f"{ctrl_mean:.3f} + {MIN_GAIN_AP} AP")

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    data = derive()
    text = json.dumps(data, indent=2)

    if args.json:
        Path(args.json).write_text(text + "\n")
        print(f"[corrected] wrote {args.json}")
    else:
        print(text)

    # A short human-readable summary, because this file exists to be read
    # by a person as well as by a machine.
    arms = data["arms"]
    ctrl = arms["stock_736"]
    print()
    print("=== Paper 1: the corrected numbers ===")
    for split in ("val", "test-dev"):
        s = ctrl.get(split)
        if s:
            print(f"stock_736  {split:10s} {s['mean']:7.3f} +/- {s['se']:.3f} "
                  f"(n={s['n']})  seeds={s['seeds']}")
    sub = data["control_3seed_subset_val"]
    if sub.get("n"):
        print(f"stock_736  val 3-seed  {sub['mean']:7.3f} +/- {sub['se']:.3f} "
              f"(n={sub['n']})  seeds={sub['seeds']}")
    for arm in ("stock_1024", "p2_haarstem_1280"):
        for split in ("val", "test-dev"):
            s = arms[arm].get(split)
            if s:
                print(f"{arm:17s} {split:10s} {s['mean']:7.3f} +/- {s['se']:.3f} "
                      f"(n={s['n']})")
    if "phaseR_target_ap" in data:
        print(f"Phase-R target: {data['phaseR_target_ap']:.3f} AP "
              f"({data['phaseR_target_source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
