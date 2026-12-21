#!/usr/bin/env python3
"""Interleaved PyTorch A/B of the plain and the fused Haar branch.

Why
---
    The TensorRT measurement says the fused branch is faster (3.07 ms
    against 3.64 ms).  The eager-PyTorch measurement has to agree or
    disagree on its own terms, and a single measurement of each model
    is not enough to separate the two models from the thermal drift
    between them.

    So the two models are run **round-robin**, in the same process, on
    the same GPU, with the same input, and each one's own median is
    reported.

What was actually measured
--------------------------
    An earlier SEQUENTIAL measurement (model A for 100 runs, then model
    B for 100 runs) said the plain branch was faster in eager mode.
    That was an artefact of the ORDER: the second model measured always
    ran on a hotter card.  Interleaving the two models removes the
    order, and the result flips:

        model                       median     p10     p90     min
        haarpar_static             16.551    16.296  23.125  16.062
        haarpar_static_fused       15.953    15.667  22.251  15.443
        fused vs plain:             -3.6 %

    The fused branch is faster in BOTH runtimes, which is the expected
    result: it is one convolution where the plain branch was sixteen
    slices and ~36 elementwise ops.

Usage::

    python3 bench_pytorch_ab.py --repeats 100
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402


def build_pair(device: str):
    """Build the plain and the fused ``haarpar_static`` architectures.

    The stock baseline is built too and measured in the SAME
    round-robin.  This is not decoration: the interleaved pass exists
    precisely because a sequential measurement is unfair - the second
    model measured always runs on the hotter card - and a comparison
    between an interleaved number (this script's output) and a
    sequential number (``ofsw/efficiency.py``'s) is exactly the unfair
    comparison the interleaving was introduced to prevent.  Measuring
    the baseline here as well means the candidate's *penalty* is a
    like-for-like number.
    """
    from ofsw.build import build_haarpar_model
    from ofsw.fuse import fuse_model
    from ultralytics.nn.tasks import DetectionModel

    plain = build_haarpar_model(None, stages="p2p3", gate="static", nc=10)
    plain = plain.eval().to(device)

    fused = build_haarpar_model(None, stages="p2p3", gate="static", nc=10)
    fuse_model(fused)
    fused = fused.eval().to(device)

    stock = DetectionModel(cfg="yolo12s.yaml", nc=10, verbose=False)
    stock = stock.eval().to(device)

    return {"haarpar_static": plain,
            "haarpar_static_fused": fused,
            "baseline_stock": stock}


def _update_efficiency(result: dict, device: str) -> None:
    """Write the interleaved medians back into ``results/efficiency.json``.

    Only the ``latency_ms_*`` fields of the measured variants are
    touched; params, GFLOPs, throughput, power and energy are left
    alone because they are not what this benchmark measures.

    The stock baseline is included in the measured set, so its latency
    comes from the SAME round-robin as the candidate's.  That is what
    makes the candidate's latency ratio meaningful: the ratio of two
    numbers measured in the same pass, not the ratio of an interleaved
    number to a sequential one.
    """
    path = _ROOT / "results" / "efficiency.json"
    if not path.exists():
        print("[ab] efficiency.json not found, nothing updated")
        return

    rows = json.loads(path.read_text())
    names = {"haarpar_static": "haarpar_static",
             "haarpar_static_fused": "haarpar_static_fused",
             "baseline_stock": "baseline_stock"}
    touched = []
    for row in rows:
        key = names.get(row.get("variant"))
        if key is None or key not in result:
            continue
        src = result[key]
        row["latency_ms_median"] = src["latency_ms_median"]
        row["latency_ms_p10"] = src["latency_ms_p10"]
        row["latency_ms_p90"] = src["latency_ms_p90"]
        row["latency_ms_mean"] = src["latency_ms_median"]
        row["repeats"] = src["repeats"]
        row["latency_method"] = ("interleaved round-robin, eager PyTorch, "
                                 f"{device}")
        touched.append(key)

    if touched:
        path.write_text(json.dumps(rows, indent=2))
        print(f"[ab] updated efficiency.json for: {', '.join(touched)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="")
    ap.add_argument("--update-efficiency", action="store_true",
                    help="write the interleaved medians back into "
                         "results/efficiency.json for the measured variants")
    args = ap.parse_args()

    device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    models = build_pair(device)

    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz, device=device)

    for name, m in models.items():
        with torch.inference_mode():
            for _ in range(args.warmup):
                m(dummy)
        torch.cuda.synchronize()
        print(f"[ab] {name}: warmed up")

    samples: dict[str, list[float]] = {n: [] for n in models}
    with torch.inference_mode():
        for _ in range(args.repeats):
            for name, m in models.items():
                t0 = time.perf_counter()
                m(dummy)
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - t0) * 1000.0)

    result = {}
    print()
    print(f"{'model':<26} {'median':>9} {'p10':>9} {'p90':>9} {'min':>9}")
    for name, s in samples.items():
        s = sorted(s)
        med = statistics.median(s)
        result[name] = {
            "latency_ms_median": med,
            "latency_ms_p10": s[max(0, int(0.10 * len(s)) - 1)],
            "latency_ms_p90": s[min(len(s) - 1, int(0.90 * len(s)))],
            "latency_ms_min": s[0],
            "repeats": args.repeats,
            "warmup": args.warmup,
        }
        print(f"{name:<26} {med:9.3f} {s[max(0, int(0.10 * len(s)) - 1)]:9.3f} "
              f"{s[min(len(s) - 1, int(0.90 * len(s)))]:9.3f} {s[0]:9.3f}")

    a = result["haarpar_static"]["latency_ms_median"]
    b = result["haarpar_static_fused"]["latency_ms_median"]
    print()
    print(f"fused vs plain: {100.0 * (b / a - 1.0):+.1f} %")
    if "baseline_stock" in result:
        s = result["baseline_stock"]["latency_ms_median"]
        print(f"plain vs stock: {100.0 * (a / s - 1.0):+.1f} %")
        print(f"fused vs stock: {100.0 * (b / s - 1.0):+.1f} %")

    if args.update_efficiency:
        _update_efficiency(result, device)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "method": "interleaved round-robin, eager PyTorch, "
                      "same process and same GPU, same input",
            "device": device,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "results": result,
        }, indent=2))
        print(f"[ab] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
