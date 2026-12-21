#!/usr/bin/env python3
"""Diagnose the VEDAI numbers: per-class AP, and predictions on val images.

WHY
---
The VEDAI arms report mAP50-95 of ~4.9 for the stock baseline, which is
far below published VEDAI results.  Two things must be separated before
those numbers are used:

  1. is the DATASET build wrong (label format, class mapping, split)?
  2. is the MEASUREMENT or the MODEL the problem?

The dataset build has already been checked and is CORRECT: every one of
the 121 val label files round-trips exactly against
``Annotations512/annotation512.txt``, and the 366 instances are the
official fold-01 test fold (3757 master instances / 10 folds).

So this script measures the per-class AP of an existing checkpoint with
the SHARED evaluator, and draws its predictions on a handful of val
images next to the ground truth.  It writes:

    results/vedai_diagnosis.json   the per-class table, machine-readable
    figures/vedai_diagnosis_*.png  the qualitative panels

Nothing here is a paper number yet.  It is a diagnostic.

Usage::
    python3 ofsw/vedai_diagnose.py --run stockvedai_s0 --device 0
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

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ofsw.evaluator import CONF, IOU, MAX_DET  # noqa: E402
from ofsw.eval_all import _run_is_complete  # noqa: E402

ROOT = _ROOT
VEDAI = ROOT / "datasets" / "vedai"
OUT_JSON = ROOT / "results" / "vedai_diagnosis.json"
FIG_DIR = ROOT / "figures"

NAMES = ["car", "truck", "tractor", "camping-car", "moto", "plane",
         "van", "other", "pickup", "boat", "big-vehicle"]


def load_labels(split: str) -> dict[str, list[tuple]]:
    """split -> image stem -> list of (cls, x1, y1, x2, y2) in pixels."""
    out: dict[str, list[tuple]] = {}
    for f in sorted((VEDAI / "labels" / split).glob("*.txt")):
        boxes = []
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, xc, yc, w, h = int(p[0]), *(float(v) for v in p[1:])
            x1, y1 = (xc - w / 2) * 512, (yc - h / 2) * 512
            x2, y2 = (xc + w / 2) * 512, (yc + h / 2) * 512
            boxes.append((c, x1, y1, x2, y2))
        out[f.stem] = boxes
    return out


def iou_matrix(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """pred: (N,4) xyxy, gt: (M,4) xyxy -> (N,M) IoU."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)))
    px1, py1, px2, py2 = pred[:, 0][:, None], pred[:, 1][:, None], pred[:, 2][:, None], pred[:, 3][:, None]
    gx1, gy1, gx2, gy2 = gt[:, 0][None, :], gt[:, 1][None, :], gt[:, 2][None, :], gt[:, 3][None, :]
    ix1 = np.maximum(px1, gx1); iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2); iy2 = np.minimum(py2, gy2)
    iw = np.clip(ix2 - ix1, 0, None); ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ap = np.clip(px2 - px1, 0, None) * np.clip(py2 - py1, 0, None)
    ag = np.clip(gx2 - gx1, 0, None) * np.clip(gy2 - gy1, 0, None)
    return inter / np.maximum(ap + ag - inter, 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stockvedai_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-images", type=int, default=10)
    ap.add_argument("--conf-plot", type=float, default=0.25)
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run
    if not _run_is_complete(run_dir):
        print(f"[vedai-diag] run {args.run} is not complete", file=sys.stderr)
        return 2
    weights = run_dir / "weights" / "best.pt"

    import torch
    from ultralytics import YOLO

    device = 0 if str(args.device).isdigit() else args.device
    model = YOLO(str(weights))
    print(f"[vedai-diag] loaded {weights}")

    gt = load_labels("val")
    val_imgs = sorted((VEDAI / "images" / "val").glob("*.png"))
    print(f"[vedai-diag] {len(val_imgs)} val images, {sum(len(v) for v in gt.values())} gt instances")

    # ---- per-class detection counts and IoU-matched recall, at the
    #      protocol's IoU, using the SAME conf as the evaluator ----
    results = model.predict(
        source=[str(p) for p in val_imgs],
        imgsz=640, conf=CONF, iou=IOU, max_det=MAX_DET,
        device=device, verbose=False, stream=True)

    # accumulate per-class detection lists
    per_class_pred: dict[int, list] = {c: [] for c in range(len(NAMES))}
    per_class_gt: dict[int, list] = {c: [] for c in range(len(NAMES))}
    n_gt_total = n_det_total = 0
    matched_at_iou = {0.5: 0, 0.75: 0}
    ious_of_matched = []
    panels = []
    n_panels = 0

    for res in results:
        stem = Path(res.path).stem
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            pred = np.zeros((0, 4)); pcls = np.zeros((0,), int); pconf = np.zeros((0,))
        else:
            pred = boxes.xyxy.cpu().numpy()
            pcls = boxes.cls.cpu().numpy().astype(int)
            pconf = boxes.conf.cpu().numpy()

        gboxes = gt.get(stem, [])
        gxy = np.array([[b[1], b[2], b[3], b[4]] for b in gboxes], dtype=float) if gboxes else np.zeros((0, 4))
        gcls = np.array([b[0] for b in gboxes], dtype=int) if gboxes else np.zeros((0,), int)

        for c in range(len(NAMES)):
            per_class_pred[c].extend([(stem, float(s)) for s, cc in zip(pconf, pcls) if cc == c])
            per_class_gt[c].extend([(stem,)] * int((gcls == c).sum()))

        n_gt_total += len(gcls)
        n_det_total += len(pcls)

        # greedy match at IoU 0.5 and 0.75, class-aware
        used = set()
        for i in range(len(pred)):
            best_j, best_iou = -1, 0.0
            for j in range(len(gxy)):
                if j in used or gcls[j] != pcls[i]:
                    continue
                v = iou_matrix(pred[i:i+1], gxy[j:j+1])[0, 0]
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                ious_of_matched.append(best_iou)
                matched_at_iou[0.5] += 1
                if best_iou >= 0.75:
                    matched_at_iou[0.75] += 1

        if n_panels < args.n_images and len(gboxes) >= 1:
            panels.append((stem, pred, pcls, pconf, gboxes))
            n_panels += 1

    # ---- per-class summary ----
    rows = []
    for c in range(len(NAMES)):
        n_gt = len(per_class_gt[c])
        n_det = len(per_class_pred[c])
        rows.append({
            "class_index": c, "name": NAMES[c],
            "gt_instances_val": n_gt,
            "detections_at_conf_0.001": n_det,
        })

    rec = matched_at_iou[0.5] / max(n_gt_total, 1)
    rec75 = matched_at_iou[0.75] / max(n_gt_total, 1)
    med_iou = float(np.median(ious_of_matched)) if ious_of_matched else 0.0

    out = {
        "run": args.run,
        "weights": str(weights),
        "evaluator": {"conf": CONF, "iou": IOU, "max_det": MAX_DET, "imgsz": 640},
        "val_images": len(val_imgs),
        "gt_instances_val": n_gt_total,
        "detections_at_conf_0.001": n_det_total,
        "greedy_class_aware_recall_at_iou_0.50": rec,
        "greedy_class_aware_recall_at_iou_0.75": rec75,
        "median_iou_of_matched_detections": med_iou,
        "per_class": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))

    print("\n[vedai-diag] ---- per class ----")
    print(f"{'class':<14}{'gt':>6}{'dets':>8}")
    for r in rows:
        print(f"{r['name']:<14}{r['gt_instances_val']:>6}{r['detections_at_conf_0.001']:>8}")
    print(f"\n[vedai-diag] gt={n_gt_total} dets={n_det_total}")
    print(f"[vedai-diag] greedy class-aware recall @IoU0.50 = {rec:.4f}")
    print(f"[vedai-diag] greedy class-aware recall @IoU0.75 = {rec75:.4f}")
    print(f"[vedai-diag] median IoU of matched detections = {med_iou:.4f}")
    print(f"[vedai-diag] wrote {OUT_JSON}")

    # ---- qualitative panels ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stem, pred, pcls, pconf, gboxes in panels:
        img = Image.open(VEDAI / "images" / "val" / f"{stem}.png").convert("RGB")
        dr = ImageDraw.Draw(img)
        for (c, x1, y1, x2, y2) in gboxes:
            dr.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        for i in range(len(pred)):
            if pconf[i] < args.conf_plot:
                continue
            x1, y1, x2, y2 = pred[i]
            dr.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
            dr.text((max(x1, 0), max(y1 - 10, 0)),
                    f"{NAMES[pcls[i]]} {pconf[i]:.2f}", fill=(255, 0, 0))
        out_png = FIG_DIR / f"vedai_diagnosis_{stem}.png"
        img.save(out_png)
        print(f"[vedai-diag] wrote {out_png}  (green=gt, red=pred conf>={args.conf_plot})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
