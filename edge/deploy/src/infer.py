#!/usr/bin/env python3
"""Run the exported ONNX model on the device and measure it.

This is the **Phase G** measurement: what the chosen checkpoint costs on
the edge device, against the same numbers measured on the server.

What is measured
----------------
    * **Latency** - batch-size-1 end-to-end time per frame.  The median
      is the headline (it is robust to the odd scheduling hiccup), and
      the p10 is reported next to it so a bimodal distribution is
      visible rather than hidden behind an average.
    * **Accuracy** - mAP50-95 on a fixed image set, using the SAME
      evaluator settings the server-side numbers came from
      (``conf=0.001, iou=0.6, max_det=300``).

Why the warm-up matters
------------------------
    The first inference pays for the CUDA context, the cuDNN algorithm
    search and the lazy allocator, and can be several times slower than
    a steady-state pass.  Measuring it would add a constant to every
    model and distort the comparison, so it is measured separately and
    reported as ``first_call_ms`` instead of being mixed into the
    latency distribution.

Note on the TensorRT engine
---------------------------
    For the fastest measurement, use ``src/trt_infer.py`` instead.  It
    runs the engine through TensorRT's own Python API, which is what
    ships with the CUDA toolkit, and it does not need ONNX Runtime at
    all.  This
    script is for the ONNX model, and it can also load an engine through
    ONNX Runtime's TensorRT provider if that is available.

Usage::

    python3 infer.py --onnx models/haarpar_static_s0.onnx --bench --repeats 200
    python3 infer.py --onnx models/haarpar_static_s0.onnx --bench \
        --images /data/visdrone/val/images --labels /data/visdrone/val/labels
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# The shared decode / NMS / mAP implementation.  It lives in
# ``trt_infer.py`` so that the ONNX path and the TensorRT path cannot
# drift apart: they are the same measurement code, pointed at
# different backends.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trt_infer import (  # noqa: E402
    CONF,
    IOU,
    IMGSZ,
    MAX_DET,
    VISDRONE_CLASSES,
    compute_map,
    device_name,
    letterbox,
)


# ------------------------------------------------------------------ #
# ONNX runtime
# ------------------------------------------------------------------ #
def make_session(model_path: Path, provider: str):
    """Create an ONNX Runtime session for an ONNX model or a TensorRT engine.

    A ``.engine`` file is a serialized TensorRT plan, and ONNX Runtime
    loads it through the TensorRT execution provider.  The provider
    chain matters: the plan is fed to TensorRT, and the fallback
    provider only runs if TensorRT cannot take it.
    """
    import onnxruntime as ort

    available = ort.get_available_providers()
    is_engine = model_path.suffix == ".engine"

    if is_engine:
        if "TensorrtExecutionProvider" not in available:
            raise SystemExit(
                "[infer] the model is a TensorRT engine but this "
                "onnxruntime has no TensorrtExecutionProvider.\n"
                "  Use src/trt_infer.py instead - it runs the engine "
                "through TensorRT directly and needs no ONNX Runtime.")
        providers = [
            ("TensorrtExecutionProvider", {
                "trt_engine_cache_enable": False,
                "trt_fp16_enable": True,
            }),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        print("[infer] using a TensorRT engine")
    else:
        wanted = provider
        if wanted not in available:
            print(f"[infer] provider {wanted} not available; available: {available}")
            wanted = available[0]
        print(f"[infer] using ONNX Runtime provider: {wanted}")
        providers = [wanted]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(str(model_path), sess_options=opts,
                                providers=providers)


def run_once(session, blob) -> np.ndarray:
    """Run one inference and return the raw output array."""
    name = session.get_inputs()[0].name
    return session.run(None, {name: blob})[0]


def bench(session, blob, repeats: int, warmup: int) -> dict:
    """Measure the latency distribution."""
    # The first call is timed on its own.
    t0 = time.perf_counter()
    run_once(session, blob)
    first_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup):
        run_once(session, blob)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_once(session, blob)
        times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    med = statistics.median(times)
    return {
        "first_call_ms": first_ms,
        "latency_ms_median": med,
        "latency_ms_mean": statistics.mean(times),
        "latency_ms_p10": times[max(0, int(0.10 * len(times)) - 1)],
        "latency_ms_p90": times[min(len(times) - 1, int(0.90 * len(times)))],
        "latency_ms_min": times[0],
        "latency_ms_max": times[-1],
        "repeats": repeats,
        "warmup": warmup,
        "fps_from_median": 1000.0 / med if med else 0.0,
    }


# ------------------------------------------------------------------ #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True,
                    help="path to the .onnx model OR the .engine TensorRT plan")
    ap.add_argument("--bench", action="store_true", help="measure the latency")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--images", default="", help="directory of images for the accuracy pass")
    ap.add_argument("--labels", default="", help="directory of YOLO label files")
    ap.add_argument("--limit", type=int, default=0, help="max images to score (0 = all)")
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument("--out", default="", help="write the results as JSON here")
    args = ap.parse_args()

    model_path = Path(args.onnx)
    if not model_path.exists():
        raise SystemExit(f"[infer] model not found: {model_path}")

    session = make_session(model_path, args.provider)

    # A real image is used for the benchmark when one is available,
    # because a zero image can take a different (faster) path through
    # some kernels.  A zero image is the fallback.
    blob, _, _, _ = letterbox(np.zeros((args.imgsz, args.imgsz, 3), np.uint8),
                              args.imgsz)
    result = {
        "model": str(model_path),
        "imgsz": args.imgsz,
        # The hardware is DETECTED, not assumed.  The value used to be
        # the literal string "jetson", so a measurement taken on any
        # other machine was labelled as a Jetson one - a false
        # provenance claim in the artifact the rest of the deployment is
        # checked against.
        "device": device_name(),
        # The settings the measurement ACTUALLY used, read back from the
        # arguments rather than from the module constants.  The record
        # used to say "the protocol's settings" no matter what the
        # command line asked for, because the flags were accepted and
        # then ignored.
        "evaluator": {"conf": args.conf, "iou": args.iou,
                      "max_det": MAX_DET},
    }

    if args.images:
        import cv2
        from pathlib import Path as P

        first = sorted(p for p in P(args.images).rglob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if first:
            img = cv2.imread(str(first[0]))
            if img is not None:
                blob, _, _, _ = letterbox(img, args.imgsz)

    if args.bench:
        result["bench"] = bench(session, blob, args.repeats, args.warmup)
        b = result["bench"]
        print(f"[infer] median {b['latency_ms_median']:.2f} ms  "
              f"p10 {b['latency_ms_p10']:.2f} ms  "
              f"p90 {b['latency_ms_p90']:.2f} ms  "
              f"({b['fps_from_median']:.1f} FPS)  "
              f"first call {b['first_call_ms']:.1f} ms")

    if args.images and args.labels:
        # The shared implementation, so the ONNX path and the TensorRT
        # path produce the same number for the same images.
        class _Runner:
            def infer(self, b):
                return run_once(session, b)

        acc = compute_map(_Runner(), Path(args.images), Path(args.labels),
                          args.limit, conf=args.conf, iou=args.iou,
                          max_det=MAX_DET, imgsz=args.imgsz)
        result["accuracy"] = acc
        print(f"[infer] accuracy: {acc}")

    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"[infer] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
