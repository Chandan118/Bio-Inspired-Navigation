#!/usr/bin/env python3
"""Evaluate a checkpoint on synthetic fog and rain (plan, Phase E).

For each severity level and each weather generator the validation set is
rendered with the weather effect, the model is evaluated on it with the
official Ultralytics evaluator, and the AP is recorded.

The point of having two generators is that the fog-trained model must still
hold up under a generator it never saw.  A result that only holds under
generator A is an artefact of the generator, not a robustness property.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 ofsw/eval_weather.py \
        --weights runs/haar_static_s0/weights/best.pt \
        --variant haar_static --kind fog --generators A B
"""

from __future__ import annotations

import argparse
import os
import json
import re
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/eval_weather.py`` puts ``<root>/ofsw`` on ``sys.path`` and
# NOT ``<root>``, so the ``ofsw.*`` imports below failed with
# ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
# The run registry.  ``ofsw.paths`` decides between the offload target and
# the local disk, and repairs a stale symlink.
from ofsw.paths import resolve_runs_dir  # noqa: E402

# The evaluator settings, defined once in ``ofsw.evaluator``.
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402

RUNS = resolve_runs_dir(verbose=False)
OUT = ROOT / "results" / "weather"

SEVERITIES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def build_weather_dataset(kind: str, severity: float, generator: str,
                          split: str = "val") -> Path:
    """Render a weather-affected copy of the validation set.

    The rendered images go into a sibling directory of the original dataset
    and the labels are symlinked, so the standard Ultralytics dataset yaml
    can be pointed at them unchanged.
    """
    from PIL import Image

    from ofsw.weather import apply_weather

    src_root = ROOT / "datasets" / "visdrone_yolo12"
    img_root = src_root / "images" / split
    lbl_root = src_root / "labels" / split
    out_root = src_root / f"{split}_{kind}{generator}_{int(severity * 100):02d}"

    out_img = out_root / "images"
    out_lbl = out_root / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    for lp in sorted(lbl_root.glob("*.txt")):
        img = img_root / (lp.stem + ".jpg")
        if not img.exists():
            continue
        dst = out_img / img.name
        if not dst.exists():
            arr = np.asarray(Image.open(img).convert("RGB")).astype(np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
            t = apply_weather(t, kind, severity, generator)
            out = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(out).save(dst, quality=95)
        link = out_lbl / lp.name
        if not link.exists():
            link.symlink_to(lp.resolve())

    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(
        f"path: {out_root}\n"
        f"train: {out_img}\n"
        f"val: {out_img}\n"
        f"nc: 10\n"
        "names: {0: pedestrian, 1: person, 2: bicycle, 3: car, 4: van,\n"
        "       5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}\n"
    )
    return yaml_path


def _architecture_and_gate(variant: str) -> tuple[str, str | None]:
    """Return the ``(architecture, gate)`` pair for a variant name.

    The variant name carries the dataset suffix as well as the architecture
    (``haar_static_fog`` is the ``haar_static`` *architecture* trained on fog).
    Stripping the suffix matters: taking the gate straight from the name
    would give ``static_fog``, which is not a gate, so ``HaarDown`` would
    build the model with **no gate at all** and the checkpoint's gate
    tensors would be silently dropped on load.

    The name may ALSO carry a SEED: ``haarpar_static_fog_s3`` is the
    third seed of the fog-trained parallel variant, and the weather rows
    are per model, so each seed has to be measured and kept apart.

    The seed suffix has to be stripped FIRST.  The suffixes are applied
    in the wrong order otherwise: ``haarpar_static_fog_s3`` does not end
    with ``_fog``, so the ``_fog`` is not stripped, the base becomes
    ``haarpar_static_fog_s3``, and the gate is taken as
    ``static_fog_s3`` - a gate that does not exist.  The model is then
    built with a **different shape** than the checkpoint, the gate
    tensors are silently dropped on load, and the measurement is of the
    wrong model.  Nothing errors; the number is just wrong.

    So the order is: strip the seed, then the dataset suffix, then read
    the architecture and the gate.
    """
    base = variant
    # The seed suffix, if any.  ``_s<digits>`` at the very end.
    m = re.search(r"_s\d+$", base)
    if m:
        base = base[: m.start()]
    for suffix in ("aitod", "_fog", "_mixed"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base == "p2":
        return "p2", None
    if base in ("stock", "baseline_stock"):
        # ``baseline_stock`` is the run name of the clean-trained stock
        # baseline; ``stock`` is the same architecture.
        return "stock", None
    if base.startswith("p2haarpar_p2p3p4_"):
        return "p2haarpar_p2p3p4", base[len("p2haarpar_p2p3p4_"):]
    if base.startswith("p2haarpar_all_"):
        return "p2haarpar_all", base[len("p2haarpar_all_"):]
    if base.startswith("p2haarpar_"):
        return "p2haarpar", base[len("p2haarpar_"):]
    if base == "p2haarpar":
        return "p2haarpar", "static"
    if base.startswith("haarpar_"):
        # The parallel construction: the conv is kept and a zero-initialised
        # Haar branch is added next to it.
        return "haarpar", base[len("haarpar_"):]
    if base.startswith("haar_"):
        return "haar", base[len("haar_"):]
    raise SystemExit(f"unknown variant {variant!r}")


def evaluate(weights: Path, data_yaml: Path, variant: str,
             device: str = "0") -> dict:
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.build import (build_haar_model, build_haarpar_model,
                             build_p2_model, build_p2haarpar_model)

    arch, gate = _architecture_and_gate(variant)
    if arch == "p2":
        model = build_p2_model(None, nc=10)
    elif arch == "p2haarpar":
        model = build_p2haarpar_model(None, stages="p2p3", gate=gate, nc=10)
    elif arch == "p2haarpar_p2p3p4":
        model = build_p2haarpar_model(None, stages="p2p3p4", gate=gate, nc=10)
    elif arch == "p2haarpar_all":
        model = build_p2haarpar_model(None, stages="all", gate=gate, nc=10)
    elif arch == "haar":
        model = build_haar_model(None, gate=gate, nc=10)
    elif arch == "haarpar":
        model = build_haarpar_model(None, gate=gate, nc=10)
    else:
        # A stock yolo12s checkpoint: load it directly.
        model = attempt_load_one_weight(str(weights))[0].float()

    if arch in ("haar", "haarpar", "p2", "p2haarpar", "p2haarpar_p2p3p4",
                "p2haarpar_all"):
        ckpt = attempt_load_one_weight(str(weights))[0]
        model.load(ckpt, verbose=False)

    args = {
        "data": str(data_yaml),
        # The evaluator settings come from the single source of truth in
        # ``ofsw.evaluator``.  They used to be hardcoded here, which meant
        # they could silently drift away from the ones the training runs
        # used - and they did: the weather table was measured with
        # iou=0.6 while the training runs used iou=0.7.
        **EVAL_KWARGS,
        "plots": False,
        "save_json": False,
        "project": str(RUNS),
        "name": "_weather_val",
        "exist_ok": True,
        "verbose": False,
        "device": device,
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
    validator = DetectionValidator(args=args)
    metrics = validator(model=model)
    # The validator returns a plain dict of results; the box metrics live in
    # validator.metrics when the run is not verbose.
    box = getattr(metrics, "box", None)
    if box is None:
        box = validator.metrics.box
    # The evaluator settings are RECORDED with the measurement.
    #
    # The protocol's single-evaluator authority (section 2) is a claim
    # about every number in the study, and PROTOCOL.md section 9.32
    # ("the evaluator authority could not be checked from the data")
    # records what happens when a measurement does not carry its own
    # settings: it cannot be checked, it can only be assumed.
    #
    # The weather rows carried only ``map50`` and ``map``, so the Phase E
    # table - the whole robustness arm of the paper-claim rule - was
    # outside the one check the project had built.  The settings are
    # written from the SAME source of truth the measurement used
    # (``ofsw.evaluator``), so the record cannot drift from the run.
    return {
        "map50": float(box.map50),
        "map": float(box.map),
        "evaluator": "shared",
        "conf": EVAL_KWARGS.get("conf"),
        "iou": EVAL_KWARGS.get("iou"),
        "max_det": EVAL_KWARGS.get("max_det"),
        "imgsz": EVAL_KWARGS.get("imgsz"),
        "split": EVAL_KWARGS.get("split"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--kind", default="fog", choices=["fog", "rain"])
    ap.add_argument("--generators", nargs="+", default=["A", "B"])
    ap.add_argument("--severities", nargs="+", type=float, default=list(SEVERITIES))
    ap.add_argument("--append", action="store_true",
                    help="merge into the existing json instead of replacing it")
    ap.add_argument("--only-missing", action="store_true",
                    help="skip (generator, severity) pairs already present in "
                         "the output file; use it to fill a gap without "
                         "re-measuring the rows that already exist")
    ap.add_argument("--device", default="0",
                    help="CUDA device to evaluate on. It was hardcoded to "
                         "'0' before, so two evaluations could not run "
                         "concurrently on two different GPUs, and the "
                         "weather measurement had to be serialised.")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{args.variant}_{args.kind}.json"
    out_path = OUT / name

    # The rows that are ALREADY measured.  With --only-missing they are
    # skipped, which is how the missing generator-A rain rows are filled
    # in without re-measuring the generator-B rows that are already there.
    measured: set[tuple[str, float]] = set()
    if args.only_missing and out_path.exists():
        try:
            for old in json.loads(out_path.read_text()):
                measured.add((old["generator"], float(old["severity"])))
        except (OSError, ValueError, KeyError, TypeError):
            measured = set()

    rows = []
    for gen in args.generators:
        for sev in args.severities:
            if (gen, float(sev)) in measured:
                print(f"[weather] {args.kind} gen={gen} sev={sev:.1f}  "
                      "already measured, skipping", flush=True)
                continue
            yaml_path = build_weather_dataset(args.kind, sev, gen)
            r = evaluate(Path(args.weights), yaml_path, args.variant,
                         device=args.device)
            rows.append({"variant": args.variant, "kind": args.kind,
                         "generator": gen, "severity": sev, **r})
            print(f"[weather] {args.kind} gen={gen} sev={sev:.1f}  "
                  f"mAP50={r['map50']:.4f}  mAP50-95={r['map']:.4f}", flush=True)

    # One file per (variant, kind).  The rows are MERGED, keyed by generator
    # and severity, so evaluating generator A and then generator B does not
    # throw away A's numbers.  The original code wrote the file wholesale, so
    # a second run with the other generator silently replaced the first - and
    # the cross-generator check (the whole point of Phase E) would then only
    # ever have had one generator's data in it.
    merged: dict[tuple[str, float], dict] = {}
    if out_path.exists():
        try:
            for old in json.loads(out_path.read_text()):
                merged[(old["generator"], float(old["severity"]))] = old
        except (OSError, ValueError, KeyError):
            merged = {}
    for r in rows:
        merged[(r["generator"], float(r["severity"]))] = r
    out_rows = [merged[k] for k in sorted(merged, key=lambda k: (k[0], k[1]))]
    out_path.write_text(json.dumps(out_rows, indent=2))
    print(f"[weather] wrote {out_path} ({len(out_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
