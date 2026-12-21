#!/usr/bin/env python3
"""Wait for the R4a AI-TOD queue to finish, then run the measurement.

WHY A WATCHER AND NOT A MANUAL STEP
-----------------------------------
    The six AI-TOD tile-mix arms take roughly six hours each, so the
    queue runs for the best part of a day and a half.  The measurement
    that turns them into a result (the two-pass method on AI-TOD, then
    the R4 gate) is a few minutes of GPU work.  Leaving that step to be
    remembered is how a training run ends up with a checkpoint and no
    number - which is EXACTLY the state the AI-TOD leg was found in
    (PROTOCOL.md 10.75).

    So this watcher waits for the queue to drain and then runs
    ``ofsw/finish_r4a_aitod.sh``, which does the measurement and writes
    the verdict.

WHAT IT WAITS FOR
-----------------
    All six arms having a COMPLETE ``results.csv`` (250 epochs), not
    merely a file.  A partial file means a crash or a kill, and
    measuring a half-trained checkpoint would produce a number that
    looks like a result and is not one.

    It also refuses to run if the queue itself reported a failure, so a
    broken arm is reported as broken rather than measured.

Usage::

    python3 ofsw/wait_for_r4a.py            # wait, then measure
    python3 ofsw/wait_for_r4a.py --status   # print the state, exit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARMS = [
    ("tilemix_736aitod", 0),
    ("tilemix_ctrl_736aitod", 0),
    ("tilemix_736aitod", 1),
    ("tilemix_ctrl_736aitod", 1),
    ("tilemix_736aitod", 2),
    ("tilemix_ctrl_736aitod", 2),
]
EPOCHS = 250

QUEUE_LOG = ROOT / "logs" / "queue_phaseR_r4_aitod.log"


def _epochs_done(variant: str, seed: int) -> int:
    """The number of completed epochs for one arm, or 0."""
    csv = ROOT / "runs" / f"{variant}_s{seed}" / "results.csv"
    if not csv.exists():
        return 0
    try:
        with csv.open() as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return 0


def status() -> tuple[int, list[str]]:
    """Return (how many arms are complete, the list of problems)."""
    done = 0
    problems = []
    for variant, seed in ARMS:
        n = _epochs_done(variant, seed)
        if n >= EPOCHS:
            done += 1
        else:
            problems.append(f"{variant}_s{seed}: {n}/{EPOCHS} epochs")
    return done, problems


def _queue_reported_failure() -> bool:
    if not QUEUE_LOG.exists():
        return False
    tail = QUEUE_LOG.read_text(errors="replace")[-4000:]
    return "FAILED:" in tail or "FAIL(stalled)" in tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true",
                    help="print the state and exit")
    ap.add_argument("--poll", type=int, default=120,
                    help="seconds between checks (default 120)")
    args = ap.parse_args()

    done, problems = status()
    if args.status:
        print(f"[r4a-wait] {done}/{len(ARMS)} arms complete")
        for p in problems:
            print(f"    {p}")
        return 0

    print(f"[r4a-wait] waiting for {len(ARMS)} arms to reach {EPOCHS} "
          f"epochs...")
    while True:
        done, problems = status()
        stamp = time.strftime("%H:%M:%S")
        print(f"[r4a-wait {stamp}] {done}/{len(ARMS)} arms complete; "
              f"next: {problems[0] if problems else 'none'}",
              flush=True)
        if done == len(ARMS):
            break
        if _queue_reported_failure():
            print("[r4a-wait] the queue reported a FAILURE.  Not measuring: "
                  "a broken arm must be fixed and retrained first, not "
                  "measured.", flush=True)
            return 3
        time.sleep(args.poll)

    print("[r4a-wait] all six arms are complete - running the measurement.")
    rc = subprocess.call(["bash", str(ROOT / "ofsw" / "finish_r4a_aitod.sh")])
    if rc != 0:
        print(f"[r4a-wait] the measurement failed with rc={rc}")
        return rc

    verdict = ROOT / "results" / "phaseR_r4_aitod_verdict.json"
    if verdict.exists():
        v = json.loads(verdict.read_text())
        print(f"[r4a-wait] the AI-TOD verdict is {v.get('verdict')} "
              f"(method {v.get('method_half_b')}, "
              f"controls {v.get('controls')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
