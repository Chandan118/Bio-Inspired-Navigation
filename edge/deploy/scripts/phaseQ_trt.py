#!/usr/bin/env python3
"""The Phase Q TensorRT latency measurement - the MATCHED-COST arms.

Why this exists
---------------
The study's existing deployment bench (``edge/deploy/scripts/bench_interleaved.py``)
builds ONE input blob at a fixed ``--imgsz`` and feeds it to every engine.
That is correct for the Phase G pack, where every engine is 640 px, and it
is the reason the measurement is fair: every engine sees the same bytes.

Phase Q breaks that assumption.  Its whole point is a **matched-cost**
comparison between models at **different input sizes**:

    p2_haarstem_1280   1280 px   32.98 GFLOPs   (the method)
    stock_736           736 px   32.12 GFLOPs   (the control)
    p2_672              672 px   33.57 GFLOPs   (the control)
    stock_800           800 px   38.49 GFLOPs   (the measured point above)

A single blob cannot be fed to all four: an engine built with a static
1280-px input cannot be given a 672-px blob.  So each engine is fed a blob
of **its own** input size, and the fairness property that matters is
preserved:

* the **interleaved round-robin** is kept - every engine sees the same
  distribution of clock and thermal states, which is the whole reason the
  sequential numbers were rejected in Phase G (PROTOCOL section 10.19),
* every engine is measured with the **same number of warm-ups and the same
  number of timed repeats**,
* the **per-model sequential** medians are recorded as well, so the
  interleaved/sequential difference can be inspected rather than assumed.

What is NOT comparable here is the *accuracy* of these numbers: a 736-px
engine and a 1280-px engine are doing different work, and the whole claim
under test is whether they are doing the SAME amount of work for the same
accuracy.  The latency table is therefore read next to the GFLOPs table, not
instead of it.

Usage::

    python3 phaseQ_trt.py --engines a_fp16.engine b_fp16.engine --out out.json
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
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from trt_infer import TrtRunner

    runners = {}
    for e in args.engines:
        p = Path(e)
        print(f"[bench] loading {p.name}")
        runners[p.stem] = TrtRunner(p)

    # Each engine is fed a blob of ITS OWN input size.  The shape comes
    # from the ENGINE, not from a guess, so a mismatch between the
    # declared size and the built graph shows up here as a shape
    # mismatch rather than as a silently wrong measurement.
    blobs = {}
    for name, r in runners.items():
        shape = tuple(r.input_shape)
        if len(shape) != 4:
            raise SystemExit(f"[bench] {name}: input shape {shape} is not NCHW")
        # The same fixed seed for every engine, so the input CONTENT is
        # the same random field at every size - the engines see
        # statistically identical noise, not different data.
        rng = np.random.default_rng(0)
        blobs[name] = rng.standard_normal(shape, dtype=np.float32)
        print(f"[bench] {name}: input shape {shape}")

    for name, r in runners.items():
        for _ in range(args.warmup):
            r.infer(blobs[name])
        print(f"[bench] {name}: warmed up ({args.warmup} runs)")

    samples: dict[str, list[float]] = {n: [] for n in runners}
    for _ in range(args.repeats):
        for name, r in runners.items():
            t0 = time.perf_counter()
            r.infer(blobs[name])
            samples[name].append((time.perf_counter() - t0) * 1000.0)

    # The SEQUENTIAL medians as well, so the interleaved/sequential
    # difference is a measurement and not an assumption.
    seq: dict[str, float] = {}
    for name, r in runners.items():
        s = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            r.infer(blobs[name])
            s.append((time.perf_counter() - t0) * 1000.0)
        seq[name] = statistics.median(s)

    result = {}
    print()
    hdr = f"{'engine':<44} {'median':>9} {'p10':>8} {'p90':>8} {'p95':>8} {'seq':>8}"
    print(hdr)
    for name in runners:
        s = sorted(samples[name])
        med = statistics.median(s)

        def pct(p):
            if not s:
                return float("nan")
            k = (len(s) - 1) * p
            lo = int(k)
            hi = min(lo + 1, len(s) - 1)
            return s[lo] + (s[hi] - s[lo]) * (k - lo)

        result[name] = {
            "latency_ms_median": med,
            "latency_ms_p10": pct(0.10),
            "latency_ms_p90": pct(0.90),
            "latency_ms_p95": pct(0.95),
            "latency_ms_min": s[0],
            "latency_ms_max": s[-1],
            "latency_ms_mean": statistics.fmean(s),
            "latency_ms_median_sequential": seq[name],
            "input_shape": list(runners[name].input_shape),
            "repeats": args.repeats,
            "warmup": args.warmup,
            "fps_from_median": 1000.0 / med if med else 0.0,
        }
        print(f"{name:<44} {med:9.3f} {pct(0.10):8.3f} {pct(0.90):8.3f} "
              f"{pct(0.95):8.3f} {seq[name]:8.3f}")

    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"[bench] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
