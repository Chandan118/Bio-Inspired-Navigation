"""Watch the Phase O queue and report only on meaningful transitions.

The polling wrappers used earlier produced a completion notification every
few minutes for no new information.  This monitor prints one line per
milestone - an arm reaching a new epoch decade, an arm finishing, a GPU
freeing for the queued control - and nothing at all in between.
"""
import csv
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"
ARMS = ["haarstem_1280_s0", "haarstem_1024_s0", "s2d_1280_s0",
        "stock_boxdown_1280_s0"]
LOG = Path(__file__).resolve().parent.parent / "logs" / "monitor_phaseO.log"


def rows(arm):
    p = RUNS / arm / "results.csv"
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def best(arm):
    r = rows(arm)
    if not r:
        return None, 0
    vals = [float(x["metrics/mAP50-95(B)"]) for x in r
            if x.get("metrics/mAP50-95(B)")]
    return (max(vals) if vals else None), len(r)


def main():
    seen = {a: 0 for a in ARMS}
    done = set()
    last = 0
    while True:
        changed = False
        for arm in ARMS:
            b, n = best(arm)
            if n == 0:
                continue
            if arm in done:
                continue
            # Report every 10 epochs, and the finish.
            if n >= 100 or n // 10 > seen[arm] // 10:
                seen[arm] = n
                msg = (f"[monitor] {arm}: epoch {n}"
                       + (f"  best mAP50-95 {b:.4f}" if b is not None else ""))
                print(msg, flush=True)
                with LOG.open("a") as f:
                    f.write(msg + "\n")
                changed = True
            if n >= 100:
                done.add(arm)
        if done and len(done) == len(ARMS):
            msg = "[monitor] all four arms finished"
            print(msg, flush=True)
            with LOG.open("a") as f:
                f.write(msg + "\n")
            return
        if not changed:
            time.sleep(60)


if __name__ == "__main__":
    main()
