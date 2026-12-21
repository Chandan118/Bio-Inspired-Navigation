#!/usr/bin/env python3
"""
Evaluator check (Execution Plan, Phase A step 3).

Feed the ground-truth boxes back into the Ultralytics evaluator as if they were
the model's predictions.  A correct evaluator must return mAP ~= 1.0.  If it
does not, the evaluator (or the label format) is wrong, and no training number
can be trusted.

This uses exactly the code path the validation loop uses:
``ultralytics.utils.metrics.DetMetrics.process`` -> ``ap_per_class``.

Usage:
    PYTHONPATH=/dev/shm/pylibs python3 evaluator_check.py [split]
"""
from __future__ import annotations

import sys
from pathlib import Path

# The pinned environment (torch + ultralytics) must be on ``sys.path``.
# It used to live in ``/dev/shm/pylibs``, which is a tmpfs, and it now
# lives in ``~/.ofsw/pylibs``.  ``ofsw.env`` is the single place that
# knows where it is, so the import below is the portable way to find it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "datasets" / "visdrone_yolo12" / "labels"
IMAGES = ROOT / "datasets" / "visdrone" / "images"
CLASS_NAMES = ["pedestrian", "person", "bicycle", "car", "van",
               "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def load_gt(split: str):
    """Return per-class (confidence, box) prediction lists and target lists."""
    from PIL import Image

    preds, targets = {}, {}
    boxes = []
    files = sorted((LABELS / split).glob("*.txt"))
    for lf in files:
        img = IMAGES / split / (lf.stem + ".jpg")
        with Image.open(img) as im:
            W, H = im.size
        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *(float(v) for v in parts[1:])
            w, h = w * W, h * H
            box = [cx * W - w / 2, cy * H - h / 2, w, h]
            boxes.append((c, box))
            preds.setdefault(c, []).append((1.0, box))
            targets.setdefault(c, []).append(box)
    return preds, targets, len(files), len(boxes)


def main() -> int:
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    from ultralytics.utils.metrics import DetMetrics

    preds, targets, n_files, n_boxes = load_gt(split)
    print(f"split={split}  images={n_files}  boxes={n_boxes}")
    print(f"classes present: {sorted(preds)}")
    print(f"class id range: {min(preds)}..{max(preds)}  "
          f"(must be 0..9, ignored/others classes must be absent)")

    # One "prediction" per ground-truth box, at confidence 1.0.
    conf = np.array([1.0] * n_boxes, dtype=np.float32)
    pred_cls = np.array([c for c, _ in boxes_iter(preds)], dtype=np.float32)
    target_cls = pred_cls.copy()
    # tp[i, t] = 1 for every IoU threshold: a perfect box has IoU 1.0 with itself.
    tp = np.ones((n_boxes, 10), dtype=np.float32)

    m = DetMetrics(names={i: n for i, n in enumerate(CLASS_NAMES)})
    m.process(tp, conf, pred_cls, target_cls)

    print()
    print(f"mAP50    = {m.box.map50:.4f}")
    print(f"mAP50-95 = {m.box.map:.4f}")
    print(f"precision = {m.box.mp:.4f}   recall = {m.box.mr:.4f}")

    ok = m.box.map50 > 0.99 and m.box.map > 0.99
    print(f"\nEVALUATOR CHECK {'PASSED' if ok else 'FAILED'} "
          f"(need mAP ~= 1.0 from ground truth)")
    return 0 if ok else 1


def boxes_iter(preds):
    for c in sorted(preds):
        for _, box in preds[c]:
            yield c, box


if __name__ == "__main__":
    raise SystemExit(main())
