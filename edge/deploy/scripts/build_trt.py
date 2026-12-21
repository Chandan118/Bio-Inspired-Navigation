#!/usr/bin/env python3
"""Build a TensorRT engine from an exported ONNX model.

Why the engine is built on the machine that runs it
-------------------------------------------------
    A TensorRT engine is tied to the exact GPU architecture, the TensorRT
    version and the driver version that built it.  An engine built on a
    different card - or on the same architecture with a different
    TensorRT or driver version - fails to load.

    So the ONNX file is the portable artifact and the engine is built from
    it here, on the device that will run it.  This script is the step
    that turns the ONNX into the thing that actually runs fast.

The engine is built with two profiles:

    * **fp32** - the reference.  Every number in the paper is an fp32
      number, so this is the profile the accuracy comparison uses.
    * **fp16** - the deployment profile.  This is the one that is worth
      having, and it is also the one that needs its own accuracy check,
      because fp16 changes the numbers slightly.

Both are built, and the accuracy of each is measured, so the report can
say exactly what the precision change cost instead of assuming it was
free.

Usage::

    python3 build_trt.py --onnx models/haarpar_static_s0.onnx --out models/haarpar_static_s0_fp32.engine
    python3 build_trt.py --onnx models/haarpar_static_s0.onnx --out models/haarpar_static_s0_fp16.engine --fp16
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def build(onnx_path: Path, out: Path, fp16: bool, imgsz: int, workspace_gib: int):
    """Build one engine and return the build time."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # A generous workspace, because a small workspace makes the builder
    # fall back to slow tactics.
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                 workspace_gib * (1 << 30))

    # FP16 is opt-in and OFF by default, so the reference engine is
    # always the fp32 one unless it is explicitly asked for.
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise SystemExit("[trt] failed to parse the ONNX model:\n  "
                             + "\n  ".join(errors))

    # Static shape, batch 1, 640x640 - the deployment case.
    #
    # The ONNX exported by Ultralytics is ALREADY static, so an
    # optimization profile is not needed - and on TensorRT 10 setting a
    # profile on a network whose input shape is already fixed is an
    # error ("could not set the input shape").  The profile is therefore
    # only added when the network's input is genuinely dynamic, which is
    # what the check below does.
    inp = network.get_input(0)
    shape = tuple(inp.shape)
    is_static = all(d >= 0 for d in shape)

    if is_static:
        print(f"[trt] input '{inp.name}' is already static {shape} "
              f"- no optimization profile needed")
    else:
        profile = builder.create_optimization_profile()
        opt = profile.set_shape(inp.name, (1, 3, imgsz, imgsz),
                                (1, 3, imgsz, imgsz),
                                (1, 3, imgsz, imgsz))
        if not opt:
            raise SystemExit("[trt] could not set the input shape")
        config.add_optimization_profile(profile)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    build_s = time.perf_counter() - t0
    if plan is None:
        raise SystemExit("[trt] engine build failed")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(plan)
    print(f"[trt] wrote {out}  ({out.stat().st_size / 1e6:.1f} MB, "
          f"built in {build_s:.1f}s, fp16={fp16})")
    return build_s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workspace-gib", type=int, default=4)
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise SystemExit(f"[trt] ONNX not found: {onnx_path}")

    import tensorrt as trt
    print(f"[trt] TensorRT {trt.__version__}")

    build_s = build(onnx_path, Path(args.out), args.fp16, args.imgsz,
                    args.workspace_gib)

    meta = {
        "onnx": str(onnx_path),
        "engine": str(args.out),
        "fp16": args.fp16,
        "imgsz": args.imgsz,
        "build_seconds": build_s,
        "tensorrt_version": trt.__version__,
    }
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
