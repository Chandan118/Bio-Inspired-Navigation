#!/usr/bin/env python3
"""The Phase R state file - the single place the pipeline's progress lives.

WHY A STATE FILE
----------------
    Phase R is a chain of gates.  Each gate's verdict decides whether the
    NEXT step is allowed to run, and the whole chain has to survive a
    reboot, a crash and a human interrupting it.  So the state is
    written to disk after every step, and every step reads it before it
    starts.

    The state file is the ONLY thing the monitoring script reads, so
    "how far along is it" has one answer that cannot disagree with
    itself.

WHAT IT IS NOT
--------------
    It is not a lock and not a scheduler.  The GPU ownership is handled
    by the advisory locks on the queue files (``ofsw/queue_phaseR*.txt
    .lock``), and the ordering by the chain scripts.  This file records
    what HAPPENED, so a restarted chain knows where it is.

THE STEPS, IN ORDER
-------------------
    R0  the diagnostic          (already done - it passed 3/3)
    R1  the two training arms  (running now)
    R2  the end-to-end measurement + the R2 gate
    R3  the seed expansion      (only if R2 passed)
    R4  AI-TOD + the second detector family (only if R3 passed)
    R5  test-dev, read once     (only if R4 passed)

Usage::

    python3 -m ofsw.phaseR_state --show
    python3 -m ofsw.phaseR_state --set R2 PASS --note "..."
"""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Where the state lives.
STATE_PATH = ROOT / "results" / "phaseR_state.json"

#: The steps, in the order they run.
STEPS = ["R0", "R1", "R2", "R3", "R4", "R5"]

#: The states a step can be in.
PENDING = "PENDING"
RUNNING = "RUNNING"
PASS = "PASS"
FAIL = "FAIL"
SKIPPED = "SKIPPED"


def empty() -> dict:
    """A fresh state: every step pending."""
    return {
        "steps": {s: {"state": PENDING, "note": "", "at": None} for s in STEPS},
        "history": [],
    }


def load() -> dict:
    """The current state, or a fresh one."""
    try:
        data = json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return empty()
    if not isinstance(data, dict) or "steps" not in data:
        return empty()
    for s in STEPS:
        data["steps"].setdefault(s, {"state": PENDING, "note": "", "at": None})
    data.setdefault("history", [])
    return data


def save(state: dict) -> None:
    """Write the state."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def set_step(step: str, state: str, note: str = "") -> dict:
    """Record a step's outcome, and return the new state."""
    data = load()
    if step not in data["steps"]:
        raise SystemExit(f"unknown step {step!r}; known: {STEPS}")
    data["steps"][step] = {"state": state, "note": note,
                           "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    data["history"].append({
        "step": step, "state": state, "note": note,
        "at": data["steps"][step]["at"]})
    save(data)
    return data


def step_state(step: str) -> str:
    """One step's state."""
    return load()["steps"].get(step, {}).get("state", PENDING)


def passed(step: str) -> bool:
    """True if the step is recorded as PASSED."""
    return step_state(step) == PASS


def render() -> str:
    """A human-readable summary."""
    data = load()
    lines = ["Phase R state", ""]
    for s in STEPS:
        d = data["steps"].get(s, {})
        note = d.get("note", "")
        at = d.get("at") or ""
        lines.append(f"  {s:<4} {d.get('state', PENDING):<8} {at:<20} {note}")
    return "\n".join(lines)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--set", nargs="+", metavar="STEP STATE [NOTE]",
                    help="record a step's outcome (PASS/FAIL/RUNNING/...). "
                         "The optional third argument is the note.")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if args.set:
        step, state = args.set[0], args.set[1]
        note = args.set[2] if len(args.set) > 2 else args.note
        data = set_step(step, state, note)
        print(f"[phaseR-state] {step} -> {state}"
              + (f"  ({note})" if note else ""))
        print(render())
        return 0

    print(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
