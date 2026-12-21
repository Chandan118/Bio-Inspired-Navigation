#!/usr/bin/env python3
"""Re-measure every weather row so each one carries the evaluator settings.

The weather rows recorded only ``map50`` and ``map``, so the whole
robustness arm of the paper-claim rule could not be verified against the
protocol's single evaluator (PROTOCOL.md section 9.32's defect class, in
a place the section 9.32 fix did not reach).

This re-measures every (variant, kind) pair with the shared evaluator.
It is EVALUATION ONLY - no training, and no checkpoint is modified.

The measurement is bit-exact reproducible (verified on ``stock_fog_s0``
before this script was written), so the numbers in the study do not
change; only the provenance does.

The work is spread over the three GPUs.  Each worker takes the next job
from a shared list, so the devices stay busy and no two evaluations
share a device - which is what ``eval_weather.py``'s ``--device`` flag
is for.

Usage::

    python3 ofsw/remeasure_weather.py              # re-measure everything
    python3 ofsw/remeasure_weather.py --dry-run    # list the work
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEATHER = ROOT / "results" / "weather"
RUNS = ROOT / "runs"
EVAL = ROOT / "ofsw" / "eval_weather.py"

DEVICES = ["0", "1", "2"]


def jobs() -> list[tuple[str, str, str]]:
    """(variant, kind, weights path) for every weather measurement."""
    out: list[tuple[str, str, str]] = []
    seen = set()
    for path in sorted(WEATHER.glob("*.json")):
        try:
            rows = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list) or not rows:
            continue
        for variant in sorted({r["variant"] for r in rows
                               if isinstance(r, dict) and "variant" in r}):
            for kind in sorted({r["kind"] for r in rows
                                if isinstance(r, dict) and "kind" in r}):
                key = (variant, kind)
                if key in seen:
                    continue
                weights = RUNS / variant / "weights" / "best.pt"
                if not weights.exists():
                    weights = RUNS / f"{variant}_s0" / "weights" / "best.pt"
                if not weights.exists():
                    print(f"[skip] no weights for {variant}", flush=True)
                    continue
                seen.add(key)
                out.append((variant, kind, str(weights)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    todo = jobs()
    print(f"[weather] {len(todo)} (variant, kind) pair(s) to re-measure",
          flush=True)
    if args.dry_run:
        for variant, kind, weights in todo:
            print(f"  {variant:30s} {kind:5s} {weights}")
        return 0

    todo_q = list(todo)
    lock = threading.Lock()
    failures: list[str] = []
    done = [0]

    def worker(device: str) -> None:
        while True:
            with lock:
                if not todo_q:
                    return
                variant, kind, weights = todo_q.pop(0)
            cmd = [sys.executable, str(EVAL),
                   "--weights", weights,
                   "--variant", variant,
                   "--kind", kind,
                   "--device", device]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            with lock:
                done[0] += 1
                n = done[0]
                if proc.returncode != 0:
                    failures.append(f"{variant} {kind}: {proc.stderr[-400:]}")
                    print(f"[{n}/{len(todo)}] FAIL {variant} {kind}",
                          flush=True)
                else:
                    print(f"[{n}/{len(todo)}] ok   {variant} {kind}",
                          flush=True)

    threads = [threading.Thread(target=worker, args=(d,))
               for d in DEVICES]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if failures:
        print(f"\n[weather] {len(failures)} FAILURE(S):")
        for f in failures:
            print("  " + f.replace("\n", "\n    "))
        return 1
    print(f"\n[weather] all {len(todo)} measurements re-measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
