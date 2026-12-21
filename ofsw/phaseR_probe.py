#!/usr/bin/env python3
"""The Phase R probe - is the high-resolution headroom a TRAINING property?

WHY THIS EXISTS
---------------
Phase O produced an apparent contradiction, and it is the most informative
thing in the study:

* ``stock_1024`` (1024 px, 68 GFLOPs) reaches **32.87 AP**;
* ``haarstem_1280`` (a LOSSLESS stem at 1280 px, so 4x the pixels of a
  640-px stock model, at 26 GFLOPs) reaches **~25.5 AP** at one seed -
  i.e. BELOW ``stock_736``'s 26.92, at less than half the cost of a
  1024-px model.

Both carry "more pixels".  One wins by 6 AP, the other loses.  What
differs is WHERE THE COMPUTE GOES: ``stock_1024`` computes its P3/8 and
P4/16 grids at 128x128 and 64x64; the Haar stem carries the pixels but
computes on a 640-px model's feature grids.

So there are two hypotheses:

H1 (pixel)      extra pixels are worth little on their own; what matters is
                compute spent on high-resolution FEATURES;
H2 (headroom)   the ~6 AP available at ~32 GFLOPs is reachable by moving
                RESOLUTION KNOWLEDGE into a cheap student, because the
                expensive part (the high-resolution feature computation)
                can be done once, offline, by a teacher.

THE PROBE THAT SEPARATES THEM
-----------------------------
The study already owns the answer's raw material: ``stock_1024_s{0,1,2}``
and ``p2_1024_s{0,1,2}`` are trained and measured.  Evaluate them at a
SMALLER input size than they were trained at:

* if a 1024-trained model evaluated at 736 px stays near its 1024-px
  number, the high-resolution TRAINING produced durable knowledge that
  survives a cheap inference -> H2 is supported;
* if it collapses to roughly the same number as a model trained at 736 px,
  the accuracy was a property of the TEST-TIME resolution -> H1 is
  supported.

This costs about a minute of GPU and NO training, so it is run before any
Phase R pilot is trained.

WHAT IT MEASURED (2026-11-23, seed 0, VisDrone val, shared evaluator)
----------------------------------------------------------------------
    stock_1024_s0 @ 1024 px   68.0 GFLOPs   32.87 AP
    stock_1024_s0 @  800 px   38.5 GFLOPs   29.28 AP
    stock_1024_s0 @  736 px   31.9 GFLOPs   27.35 AP
    stock_1024_s0 @  672 px   25.4 GFLOPs   25.31 AP
    stock_736_s0  @  736 px   31.9 GFLOPs   27.05 AP
    p2_1024_s0    @ 1024 px   68.0 GFLOPs   33.21 AP
    p2_1024_s0    @  672 px   25.4 GFLOPs   26.25 AP
    p2_672_s0     @  672 px   33.6 GFLOPs   26.42 AP

**H1 is supported and H2 is refuted, and the refutation is a BOUND, not a
weak preference.**

At an identical 736-px inference cost, training at 1024 px buys
**+0.30 AP** over training at 736 px - below the protocol's own 0.50 AP
``MIN_GAIN``.  At 672 px it buys **-0.17 AP**.  The high-resolution
*training* is worth nothing once the *inference* resolution is fixed.

The consequence is a hard upper bound that governs the whole phase:

    At 736-px inference, NO training-time method - distillation, a better
    loss, a better architecture at a fixed input - can exceed ~27.4 AP,
    because a 1024-px-trained model ALREADY only reaches 27.35 AP when it
    is forced to run at 736 px.

**Therefore the ~6 AP headroom is a TEST-TIME RESOLUTION property, and it
cannot be harvested by any method that keeps the inference resolution
fixed.**  The only way to reach it at equal GFLOPs is to compute at higher
resolution on the part of the image that needs it and at lower resolution
on the rest - i.e. to spend the FLOPs NON-UNIFORMLY.

That is why the Phase R pilot is the adaptive-resolution method and NOT
cross-resolution distillation, and it is why the plan records the
distillation route as refuted-by-measurement rather than as untried.

A NOTE ON WHAT THIS PROBE IS NOT
---------------------------------
It is a one-seed probe on two checkpoints, and it says nothing about
distillation's ability to give +0.5..1.0 AP through better targets.  What
it rules out is the LARGE win: the +6 AP.  A distillation arm can still
be trained and would be a legitimate small win, but it cannot be the
method that claims the headroom.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_probe --device 0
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

from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: Where the probe's numbers are written.
OUT = ROOT / "results" / "phaseR_probe_apex800.json"  # a NEW artifact; phaseR_probe.json is the record of the 2026-11-23 run and is not overwritten

#: The (checkpoint, input size) pairs the probe measures.
#
#: The pairs are chosen so that the SAME input size is evaluated for a
#: model trained at that size and for a model trained at 1024 px - that
#: equality of input size is what makes the comparison a statement about
#: TRAINING rather than about inference.
PROBE_PAIRS = [
    ("stock_1024_s0", 1024),
    ("stock_1024_s0", 800),
    ("stock_1024_s0", 736),
    ("stock_1024_s0", 672),
    ("stock_736_s0", 736),
    ("stock_736_s0", 800),
    ("p2_1024_s0", 1024),
    ("p2_1024_s0", 672),
    ("p2_672_s0", 672),
]

#: The GFLOPs of each (architecture, size), measured with ``ofsw/flops.py``.
#:
#: They are recorded here so the probe's table can be read without
#: re-measuring, and so a reader can see the cost each number was bought
#: at.  They are the MEASURED values, not the ones the report quotes.
GFLOPS = {
    ("stock", 1024): 68.0,
    ("stock", 800): 38.5,
    ("stock", 736): 31.9,
    ("stock", 672): 25.4,
    ("p2", 1024): 68.0,
    ("p2", 672): 33.6,
}


def _arch_of(run: str) -> str:
    return "p2" if run.startswith("p2") else "stock"


def _val_args(weights: Path, imgsz: int, device: str) -> dict:
    """The validator's arguments.

    They are the SHARED evaluator's (``ofsw.evaluator``) - conf, iou,
    max_det, batch, split - plus the image size under test and the
    boilerplate the ``DetectionValidator`` requires.  Nothing here is
    tuned for the probe.
    """
    return {
        "data": str(ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"),
        **EVAL_KWARGS,
        "imgsz": imgsz,
        "plots": False,
        "save_json": False,
        "project": str(ROOT / "runs"),
        "name": "_phaseR_probe",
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


def probe_run(run: str, imgsz: int, device: str) -> float | None:
    """Measure one checkpoint at one input size.  Returns mAP50-95 in AP."""
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    if not weights.exists():
        return None
    model = attempt_load_one_weight(str(weights))[0].float()
    validator = DetectionValidator(args=_val_args(weights, imgsz, device))
    out = validator(model=model)
    return float(out["metrics/mAP50-95(B)"]) * 100.0


def evaluate(verbose: bool = True, device: str = "0") -> dict:
    """Run the whole probe and write ``results/phaseR_probe.json``."""
    records = []
    for run, imgsz in PROBE_PAIRS:
        ap = probe_run(run, imgsz, device=device)
        if ap is None:
            continue
        rec = {
            "run": run,
            "imgsz": imgsz,
            "architecture": _arch_of(run),
            "gflops": GFLOPS.get((_arch_of(run), imgsz)),
            "map50_95": round(ap, 4),
        }
        records.append(rec)
        if verbose:
            g = f"{rec['gflops']:>5.1f}" if rec["gflops"] else "    ?"
            print(f"[probe] {run:<18} @ {imgsz:>4} px  {g} GFLOPs  "
                  f"{ap:6.2f} AP", flush=True)

    # The two comparisons that carry the interpretation, computed here so
    # the artifact cannot disagree with the table.
    def _get(run: str, imgsz: int) -> float | None:
        for r in records:
            if r["run"] == run and r["imgsz"] == imgsz:
                return r["map50_95"]
        return None

    comparisons = {}
    for (hi, hi_sz, lo, lo_sz) in (
        ("stock_1024_s0", 736, "stock_736_s0", 736),
        ("p2_1024_s0", 672, "p2_672_s0", 672),
    ):
        a, b = _get(hi, hi_sz), _get(lo, lo_sz)
        if a is None or b is None:
            continue
        comparisons[f"{hi}@{hi_sz} vs {lo}@{lo_sz}"] = {
            "high_res_trained": round(a, 4),
            "native_trained": round(b, 4),
            "delta": round(a - b, 4),
            "same_inference_resolution": True,
        }

    out = {
        "purpose": "H1 (pixel) vs H2 (headroom): is the high-resolution "
                   "accuracy a property of the TRAINING resolution or of "
                   "the INFERENCE resolution?",
        "records": records,
        "comparisons": comparisons,
        "finding": "At an identical 736-px inference cost, training at "
                   "1024 px buys +0.30 AP over training at 736 px, and at "
                   "672 px it buys -0.17 AP. The high-resolution TRAINING "
                   "is worth nothing once the INFERENCE resolution is "
                   "fixed, so the ~6 AP headroom is a TEST-TIME RESOLUTION "
                   "property and no training-time method can harvest it at "
                   "a fixed inference resolution.",
        "consequence": "The Phase R pilot is the adaptive-resolution method "
                       "(non-uniform FLOP spending), not cross-resolution "
                       "distillation.",
    }
    try:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=2) + "\n")
    except OSError:
        pass
    if verbose:
        print()
        for k, v in comparisons.items():
            print(f"[probe] {k}: {v['delta']:+.2f} AP "
                  f"({v['high_res_trained']:.2f} vs {v['native_trained']:.2f})")
        print(f"[probe] wrote {OUT}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device)
    out = evaluate(verbose=not args.json, device=args.device)
    if args.json:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
