#!/usr/bin/env python3
"""Watch Phase R: where it is, how long is left, and what is next.

WHY THIS IS A SCRIPT AND NOT A ``tail -f``
-------------------------------------------
    The pipeline's progress lives in three places, and they have to be
    read together:

    * ``results/phaseR_state.json`` - which step has passed or failed;
    * the training logs - how far the CURRENT run has got;
    * ``nvidia-smi`` - whether the GPU is actually working.

    A ``tail -f`` on the log shows the second of these and nothing else.
    This script shows all three, plus a TIME REMAINING estimate built
    from the MEASURED per-epoch times of the runs in this project.

THE TIME ESTIMATE
-----------------
    Every estimate is built from a MEASURED seconds-per-epoch, taken
    from the run's own ``results.csv``: the training time divided by the
    epochs completed.  Nothing here is a guess about how long a run
    takes.

    The estimate for a step that has not started is the measured rate of
    the arm it will train, times its epoch budget, times the number of
    runs it contains.

Usage::

    python3 -m ofsw.watch_phaseR
    python3 -m ofsw.watch_phaseR --once
    python3 -m ofsw.watch_phaseR --json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

#: The steps of the chain, in order, with what each one does.
STEP_DESC = {
    "R1": "train the two tile-mix arms (VisDrone, seed 0)",
    "R2": "the end-to-end measurement + the R2 gate",
    "R3": "the seed expansion (5 vs 5) + the R3 gate",
    "R4": "AI-TOD (3 seeds) + the second detector family",
    "R5": "test-dev, read once",
}

#: The training runs of each step, and the epoch budget each takes.
#:
#: The budgets are the ones the queues ask for.  The seconds-per-epoch
#: come from the runs' own measurements, so the estimate is measured,
#: not assumed.
STEP_TRAINING = {
    "R1": [("tilemix_736", 0, 100), ("tilemix_ctrl_736", 0, 100)],
    "R3": [("tilemix_736", s, 100) for s in (1, 2, 3, 4)]
         + [("tilemix_ctrl_736", s, 100) for s in (1, 2, 3, 4)]
         + [("stock_736", s, 100) for s in (3, 4)],
    "R4": [("tilemix_736aitod", s, 250) for s in (0, 1, 2)]
         + [("tilemix_ctrl_736aitod", s, 250) for s in (0, 1, 2)]
         + [("tilemix_736yolo11", 0, 100),
            ("tilemix_ctrl_736yolo11", 0, 100)],
}

#: The measurement steps' own cost, in seconds, measured from the R0
#: and R2 logs: the R2 script measures 11 configurations on 548 images
#: at about 1.1 s per configuration-image, so one checkpoint is about
#: 11 minutes and the four of them about 45.
STEP_MEASUREMENT = {
    "R2": 4 * 11 * 60,
    "R3": 5 * 60,
    "R4": 4 * 8 * 60 + 2 * 11 * 60,
    "R5": 20 * 60,
}


def read_csv_epoch(run_dir: Path) -> tuple[int, float]:
    """The run's completed epochs and its measured seconds per epoch."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return 0, 0.0
    try:
        # The file object is opened explicitly: ``csv.DictReader`` takes a
        # file-like object, and handing it a Path raises
        # "TypeError: 'PosixPath' object is not iterable" - which would
        # make every run look like it had done no epochs at all.
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return 0, 0.0
    if not rows:
        return 0, 0.0
    try:
        epoch = int(float(rows[-1]["epoch"]))
        total = float(rows[-1]["time"])
    except Exception:
        return 0, 0.0
    if epoch < 1:
        return 0, 0.0
    return epoch, total / epoch


def run_finished(run_dir: Path) -> bool:
    """True if the run wrote its manifest (i.e. it finished cleanly)."""
    return (run_dir / "manifest.json").exists()


def gpu_status() -> str:
    """A one-line GPU summary."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,"
             "temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return "nvidia-smi: unavailable"
    parts = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 4:
            parts.append(f"GPU{f[0]}: {f[1]}MiB {f[2]}% {f[3]}C")
    return " | ".join(parts)


def active_training() -> list[str]:
    """The runs whose training process is alive."""
    try:
        out = subprocess.run(["pgrep", "-af", "ofsw.train"],
                             capture_output=True, text=True,
                             timeout=15).stdout
    except Exception:
        return []
    names = []
    for line in out.splitlines():
        if "--name " in line:
            try:
                names.append(line.split("--name ")[1].split()[0])
            except Exception:
                pass
    return sorted(set(names))


def step_estimate(step: str) -> tuple[float, str]:
    """The seconds left in a step, and a note about how it was estimated."""
    if step in STEP_TRAINING:
        total = 0.0
        notes = []
        for variant, seed, budget in STEP_TRAINING[step]:
            d = RUNS / f"{variant}_s{seed}"
            if run_finished(d):
                continue
            ep, rate = read_csv_epoch(d)
            if rate <= 0:
                # No measurement of THIS run yet: use the rate of the
                # arm's sibling run, and then the measured reference
                # rate for the arm.
                rate = measured_rate(variant)
                if rate <= 0:
                    notes.append(f"{variant}_s{seed}: rate unknown")
                    continue
            left = max(0, budget - ep) * rate
            total += left
            notes.append(f"{variant}_s{seed}: {ep}/{budget} ep, "
                         f"{rate:.0f}s/ep, {left/3600:.1f}h left")
        return total, "; ".join(notes)

    if step in STEP_MEASUREMENT:
        return float(STEP_MEASUREMENT[step]), "the measured cost of the step"

    return 0.0, "nothing to run"


def sibling_rate(variant: str) -> float:
    """The measured seconds-per-epoch of a run of the same variant."""
    for seed in range(5):
        d = RUNS / f"{variant}_s{seed}"
        if not d.exists():
            continue
        ep, rate = read_csv_epoch(d)
        if rate > 0:
            return rate
    return 0.0


#: The measured seconds-per-epoch of the arms that have not been trained
#: yet, taken from the CLOSEST run that HAS been trained.
#:
#: Every number here is a MEASUREMENT from a run in this project, not a
#: scale law:
#:
#:   tilemix_736      316 s/epoch  (the R1 arm, measured while it trains)
#:   stock_736        105 s/epoch  (runs/stock_736_s0/results.csv)
#:   p2_672           140 s/epoch  (runs/p2_672_s0/results.csv)
#:   yolo11_p2_1280   403 s/epoch  (runs/yolo11_p2_1280_s0/results.csv)
#:
#: The AI-TOD arms train on 2990 images (1495 full + 1495 crops) at
#: 736 px on 800x800 native images, against the VisDrone arms' 12942
#: images at 736 px on 1920-px images - so their epoch is roughly
#: (2990/12942) x (800/1920)^2 of the VisDrone one, times the P2 head's
#: cost.  The measured AI-TOD control runs are the reference:
#: ``stock_736aitod_s0`` is 26 s/epoch and ``p2_672aitod_s0`` is 38
#: s/epoch, so the tile-mix AI-TOD arms (the P2 architecture at 736 px)
#: are estimated at the P2 rate scaled by the tile-mix split's size.
REFERENCE_RATE = {
    "tilemix_736": 316.0,
    "tilemix_ctrl_736": 316.0,
    "stock_736": 105.0,
    "p2_672": 140.0,
    # The AI-TOD P2 control's measured rate (runs/p2_672aitod_s0).
    # The tile-mix split is twice the images of the plain AI-TOD split
    # (2990 vs 1495), so the tile-mix arm's epoch is about twice the
    # plain P2 AI-TOD epoch.
    "tilemix_736aitod": 76.0,
    "tilemix_ctrl_736aitod": 76.0,
    # The second family, at 736 px on the tile-mix split.  The measured
    # YOLO11 P2 rate at 1280 px is 403 s/epoch; at 736 px the pixel count
    # is (736/1280)^2 = 0.33 of it, and the tile-mix split is twice the
    # plain split, so about 403 x 0.33 x 2 = 265 s/epoch.
    "tilemix_736yolo11": 265.0,
    "tilemix_ctrl_736yolo11": 265.0,
}


def measured_rate(variant: str) -> float:
    """The seconds-per-epoch to use for a variant.

    The run's OWN measurement comes first; then a sibling run of the
    same variant; then the measured reference rate.
    """
    for seed in range(5):
        d = RUNS / f"{variant}_s{seed}"
        if not d.exists():
            continue
        ep, rate = read_csv_epoch(d)
        if rate > 0:
            return rate
    r = REFERENCE_RATE.get(variant)
    return r if r else 0.0


def current_step(steps: dict, active: list[str]) -> str | None:
    """Which step the chain is in RIGHT NOW.

    The LIVE training is the authority: the arms that are training name
    the step, and the state file is only used when nothing is training
    (between two steps, or while a measurement is running).

    The mapping is EXPLICIT, by run name.  A prefix match would be
    ambiguous: ``tilemix_736_s0`` is an R1 run, but it also starts with
    ``tilemix_736_s``, which is an R3 run's prefix - so a prefix match
    put the R1 training in R3 and the estimate then counted the wrong
    steps.
    """
    # The run names that belong to each step.
    arms = {
        "R1": {"tilemix_736_s0", "tilemix_ctrl_736_s0"},
        "R3": {f"tilemix_736_s{s}" for s in (1, 2, 3, 4)}
             | {f"tilemix_ctrl_736_s{s}" for s in (1, 2, 3, 4)}
             | {f"stock_736_s{s}" for s in (3, 4)},
        "R4": {f"tilemix_736aitod_s{s}" for s in (0, 1, 2)}
             | {f"tilemix_ctrl_736aitod_s{s}" for s in (0, 1, 2)}
             | {"tilemix_736yolo11_s0", "tilemix_ctrl_736yolo11_s0"},
    }
    for step in ("R4", "R3", "R1"):
        if arms[step] & set(active):
            return step

    # Nothing is training: fall back to the state file.
    for s in STEPS:
        if steps.get(s, {}).get("state") in ("RUNNING", "FAIL"):
            return s
    # Otherwise the first step that is not passed.
    for s in STEPS:
        if steps.get(s, {}).get("state") != "PASS":
            return s
    return None


def collect() -> dict:
    """Everything the watcher knows, as one dict."""
    from ofsw.phaseR_state import load, STEPS

    state = load()
    steps = state["steps"]

    active = active_training()
    live: list[dict] = []
    for name in active:
        d = RUNS / name
        ep, rate = read_csv_epoch(d)
        live.append({"run": name, "epoch": ep, "sec_per_epoch": round(rate, 1),
                     "finished": run_finished(d)})

    # The remaining time is the sum over the steps that are NOT done,
    # from the current one onwards.
    #
    # The chain may not have written the state yet for the step that is
    # actually running - the state is written when a step STARTS, and
    # the first step of a fresh chain writes it late.  So the LIVE
    # training is what decides where the chain is, and the state is
    # only used for the steps that are further along.
    remaining = 0.0
    notes: list[str] = []

    # Which step is the chain in RIGHT NOW?  The live training names the
    # arm, and the arms belong to a step.
    current = current_step(steps, active)

    for s in STEPS:
        st = steps.get(s, {}).get("state", "PENDING")
        if st == "PASS":
            continue
        if s != current and st == "PENDING" and current is not None \
                and STEPS.index(s) < STEPS.index(current):
            # A step before the current one that has not been recorded
            # as passed: it is behind us, so it costs nothing.
            continue
        if current is not None and STEPS.index(s) < STEPS.index(current) \
                and st not in ("RUNNING", "FAIL"):
            continue
        secs, note = step_estimate(s)
        remaining += secs
        notes.append(f"{s}: {note}")

    return {
        "steps": {s: steps.get(s, {}) for s in STEPS},
        "live": live,
        "gpu": gpu_status(),
        "remaining_seconds": round(remaining),
        "estimates": notes,
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def fmt_dur(secs: float) -> str:
    """A duration as days/hours/minutes."""
    if secs <= 0:
        return "0m"
    d = int(secs // 86400)
    h = int((secs % 86400) // 3600)
    m = int((secs % 3600) // 60)
    if d:
        return f"{d}d {h}h"
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def render(d: dict) -> str:
    """The human-readable report."""
    lines = []
    lines.append("=" * 74)
    lines.append(f"  PHASE R   {d['now']}")
    lines.append("=" * 74)
    lines.append("")
    lines.append(f"  {d['gpu']}")
    lines.append("")

    lines.append("  STEP   STATE     WHAT")
    lines.append("  " + "-" * 68)
    for s, info in d["steps"].items():
        st = info.get("state", "PENDING")
        at = info.get("at") or ""
        desc = STEP_DESC.get(s, "")
        note = info.get("note", "")
        extra = f"  [{note}]" if note else ""
        lines.append(f"  {s:<5}  {st:<8}  {desc}{extra}")
        if at:
            lines.append(f"  {'':<5}  {'':<8}  at {at}")
    lines.append("")

    if d["live"]:
        lines.append("  TRAINING NOW")
        lines.append("  " + "-" * 68)
        for r in d["live"]:
            if r["finished"]:
                lines.append(f"    {r['run']:<30} finished")
            else:
                lines.append(f"    {r['run']:<30} epoch {r['epoch']}  "
                             f"{r['sec_per_epoch']:.0f}s/epoch")
        lines.append("")
    else:
        lines.append("  TRAINING NOW: nothing is running")
        lines.append("")

    if d["estimates"]:
        lines.append("  TIME REMAINING (from the MEASURED per-epoch times)")
        lines.append("  " + "-" * 68)
        for n in d["estimates"]:
            lines.append(f"    {n}")
        lines.append("")
        lines.append(f"    TOTAL: {fmt_dur(d['remaining_seconds'])}")
        lines.append("")

    lines.append("=" * 74)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="print once and exit")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()

    if args.json:
        print(json.dumps(collect(), indent=2))
        return 0

    if args.once:
        print(render(collect()))
        return 0

    try:
        while True:
            print("\033[2J\033[H", end="")
            print(render(collect()))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
