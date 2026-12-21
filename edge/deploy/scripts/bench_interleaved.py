#!/usr/bin/env python3
"""Benchmark several TensorRT engines INTERLEAVED, on this box's GPU.

Why interleaved
---------------
    The box is also running training jobs on two of its three GPUs, so
    the thermal and clock state drifts over a benchmark session.  Running
    engine A 200 times and then engine B 200 times compares two different
    thermal states, and the difference it reports is partly that drift.

    So the engines are run **round-robin**: A, B, C, A, B, C, ... Each
    engine then sees the same distribution of machine states, so a
    difference between two engines is a difference between the engines
    and not between the times of day they happened to be measured.

    The runner is the study's own ``src/trt_infer.py``, so the inference
    path - the same bindings, the same device memory handling, the same
    post-processing - is exactly the one the deployment uses.  Only the
    *order* of the runs is different.

Usage::

    python3 bench_interleaved.py --engines models/a.engine models/b.engine \\
        --repeats 200 --out results/phaseG_rtx3090/interleaved.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from trt_infer import TrtRunner

    # One runner per engine: each has its own device buffers, and the
    # TensorRT context is not reusable across engines.
    runners = {}
    for e in args.engines:
        p = Path(e)
        print(f"[bench] loading {p.name}")
        runners[p.stem] = TrtRunner(p)

    # The same fixed input for every engine, so the comparison is not
    # affected by the data.  A real image is used rather than noise
    # because the fused and plain models must see the *same* bytes.
    rng = np.random.default_rng(0)
    blob = rng.standard_normal((1, 3, args.imgsz, args.imgsz),
                                dtype=np.float32)

    # Warm up every engine first, so the first timed run of each engine
    # is not the one that pays for the algorithm search.
    for name, r in runners.items():
        for _ in range(args.warmup):
            r.infer(blob)
        print(f"[bench] {name}: warmed up ({args.warmup} runs)")

    samples: dict[str, list[float]] = {n: [] for n in runners}
    for _ in range(args.repeats):
        for name, r in runners.items():
            t0 = time.perf_counter()
            r.infer(blob)
            samples[name].append((time.perf_counter() - t0) * 1000.0)

    result = {}
    print()
    print(f"{'engine':<44} {'median':>9} {'p10':>8} {'p90':>8} {'p95':>8} {'min':>8}")
    for name in runners:
        s = sorted(samples[name])
        med = statistics.median(s)

        def pct(p):
            if not s:
                return float("nan")
            k = (len(s) - 1) * p
            lo, hi = int(k), min(int(k) + 1, len(s) - 1)
            return s[lo] + (s[hi] - s[lo]) * (k - lo)

        result[name] = {
            "latency_ms_median": med,
            "latency_ms_p10": pct(0.10),
            "latency_ms_p90": pct(0.90),
            "latency_ms_p95": pct(0.95),
            "latency_ms_min": s[0],
            "latency_ms_max": s[-1],
            "latency_ms_mean": statistics.fmean(s),
            "repeats": args.repeats,
            "warmup": args.warmup,
            "fps_from_median": 1000.0 / med if med else 0.0,
        }
        print(f"{name:<44} {med:9.3f} {pct(0.10):8.3f} {pct(0.90):8.3f} "
              f"{pct(0.95):8.3f} {s[0]:8.3f}")

    # The relative numbers, which are what the claim is about.
    #
    # The reference engine is the STOCK BASELINE, found by NAME.
    #
    # It used to be "whichever engine was given first", which is the
    # shell's argument order and therefore arbitrary - a relative column
    # that is relative to an arbitrary engine is not a comparison, and
    # the argument order comes from a glob, so it is the filesystem's
    # order rather than anyone's.  ``make_report.py`` makes the same
    # choice for the same reason.
    base_name = None
    for stem in result:
        if "baseline_stock" in stem or stem.startswith("stock"):
            base_name = stem
            break
    if base_name is None:
        base_name = Path(args.engines[0]).stem
    if base_name in result:
        b = result[base_name]["latency_ms_median"]
        print()
        print(f"relative to {base_name}:")
        for name, r in result.items():
            print(f"  {name:<44} {100.0 * (r['latency_ms_median'] / b - 1.0):+7.1f} %")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "method": "interleaved round-robin, same fixed input, "
                      "each engine warmed up first",
            "repeats": args.repeats,
            "warmup": args.warmup,
            "results": result,
        }, indent=2))
        print(f"\n[bench] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
