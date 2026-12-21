#!/usr/bin/env python3
"""Evaluate the FUSED rewrite of a trained run with the shared evaluator.

Why this exists
---------------
    The fusion rewrite (``ofsw/fuse.py``) is exact - it is verified
    against the original model to a relative error of ~2e-7.  But "the
    rewrite is exact" is a claim about a single random tensor, and the
    study's accuracy numbers are measured on a dataset.

    So the fused model is evaluated on the same data, with the same
    evaluator, and the result is written as its own record next to the
    original's.  That is what lets the device report compare the fused
    candidate against a server reference without the reference being a
    hand-written assumption.

The record is written as ``results/eval/<variant>_fused_s0.json`` where
``<variant>`` is the source run's variant, so the run name still says
which checkpoint it came from.

Usage::

    python3 ofsw/eval_fused.py --run haarpar_static_s0 --device 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

from ofsw.paths import ROOT, ensure_runs_dir  # noqa: E402

RESULTS = ROOT / "results"
RUNS = ensure_runs_dir()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the run directory to fuse and evaluate")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(RESULTS / "eval"))
    args = ap.parse_args()

    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.eval_all import EVAL_KWARGS, _dataset_of, _nc_of, _variant_of
    from ofsw.fuse import fuse_model

    run_dir = RUNS / args.run
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"[eval_fused] no weights at {weights}")

    data = _dataset_of(run_dir)
    nc = _nc_of(run_dir, data)
    arch, gate = _variant_of(run_dir)

    print(f"[eval_fused] run={args.run} arch={arch} gate={gate} data={data}")

    model, _ = attempt_load_one_weight(str(weights))
    model = model.eval().float()

    # The rewrite, and the check that it changed nothing.
    fuse_model(model)
    model.eval()

    args_dict = {
        "data": str(data),
        **EVAL_KWARGS,
        "plots": False,
        "save_json": False,
        "project": str(RUNS),
        "name": "_eval_fused",
        "exist_ok": True,
        "verbose": False,
        "device": args.device,
        "half": False,
        "save_txt": False,
        "save_hybrid": False,
        "rect": False,
        "single_cls": False,
        "classes": None,
        "agnostic_nms": False,
        "augment": False,
        "task": "detect",
        "mode": "val",
        "model": str(weights),
        "dnn": False,
        "nms": False,
        "stream_buffer": False,
        "save_conf": False,
        "save_crop": False,
        "show": False,
        "show_labels": False,
        "show_conf": False,
        "show_boxes": False,
        "line_width": None,
        "format": "torchscript",
        "keras": False,
        "optimize": False,
        "int8": False,
        "dynamic": False,
        "simplify": True,
        "opset": None,
        "workspace": None,
        "seed": 0,
    }
    validator = DetectionValidator(args=args_dict)
    metrics = validator(model=model)
    box = getattr(metrics, "box", None)
    if box is None:
        box = validator.metrics.box

    # The record's name: the source run's variant, plus "_fused", plus
    # the seed, so ``make_server_reference.py`` can find it by the same
    # ``<variant>_s0.json`` convention every other record uses.
    base = args.run
    seed = ""
    if "_s" in base:
        base, _, tail = base.rpartition("_s")
        if tail.isdigit():
            seed = f"_s{tail}"
    name = f"{base}_fused{seed}"

    record = {
        "run": name,
        "architecture": f"{arch}_fused",
        "gate": gate,
        "nc": nc,
        "data": str(data),
        "weights": str(weights),
        "fused_from": args.run,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "evaluator": "shared",
        "conf": EVAL_KWARGS.get("conf"),
        "iou": EVAL_KWARGS.get("iou"),
        "max_det": EVAL_KWARGS.get("max_det"),
        "imgsz": EVAL_KWARGS.get("imgsz"),
        "split": EVAL_KWARGS.get("split"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"
    out_path.write_text(json.dumps(record, indent=2))
    print(f"[eval_fused] wrote {out_path}")
    print(f"[eval_fused] mAP50-95 {record['map50_95']:.5f}  "
          f"mAP50 {record['map50']:.5f}")

    # The original's number, side by side, so the difference is visible.
    original = out_dir / f"{args.run}.json"
    if original.exists():
        o = json.loads(original.read_text())
        d = (record["map50_95"] - float(o["map50_95"])) * 100.0
        print(f"[eval_fused] original {args.run}: "
              f"mAP50-95 {float(o['map50_95']):.5f}  "
              f"(difference {d:+.4f} AP)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
