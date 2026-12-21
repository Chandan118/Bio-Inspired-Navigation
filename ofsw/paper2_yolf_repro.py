#!/usr/bin/env python3
"""YOLF single-number reproduction gate (Paper 2, STAGE0_FREEZE section 8).

Target: YOLF paper benchmark page, VisDrone-val (548 images), frozen COCO
YOLOv8x, YOLF preset "paper", AP@500 = 26.00.

Protocol is FROZEN here, before the number is read:

- Detector: frozen COCO YOLOv8x (weights/yolov8x.pt, hash printed).
- Method: `yolf predict --preset paper`, all defaults from that preset,
  device GPU 2. No hyperparameter is tuned against AP.
- Eval instrument: the study's own `compute_map` (Ultralytics ap_per_class),
  conf 0.001, match IoU 0.6, max_det 500 per image (YOLF's baseline
  convention, `--max-det 500`).
- GT: the converted VisDrone YOLO labels (ignore regions already dropped).
- Classes: PRIMARY = the set of classes present by name in both taxonomies
  (VisDrone -> COCO): pedestrian/person -> person, bicycle -> bicycle,
  car -> car, van -> car, truck -> truck, bus -> bus, motor -> motorcycle.
  FALLBACK (pre-declared, reported either way) = all 10 VisDrone classes,
  with tricycle -> bicycle and awning-tricycle -> truck, the nearest COCO
  names.
- Pass rule: |AP - published| <= the paper's reported uncertainty. The page
  gives a 1,000-draw bootstrap CI for its own rows; if the CI half-width is
  not extractable for YOLF/VisDrone we use +/-1.0 AP absolute and say so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path('/home/chandan/munna')
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ofsw.phaseR_adaptive_eval import compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_r2 import box_iou  # noqa: E402

DATA = _ROOT / 'datasets' / 'visdrone_yolo12'
MODEL = _ROOT / 'weights' / 'yolov8x.pt'
PUBLISHED = 26.00

# VisDrone class id -> COCO class id (0-based COCO ids used by yolov8x).
VIS_TO_COCO = {
    0: 0,    # pedestrian -> person
    1: 0,    # person     -> person
    2: 1,    # bicycle    -> bicycle
    3: 2,    # car        -> car
    4: 2,    # van        -> car
    5: 7,    # truck      -> truck
    6: 1,    # tricycle   -> bicycle  (fallback only)
    7: 7,    # awning-tricycle -> truck (fallback only)
    8: 5,    # bus        -> bus
    9: 3,    # motor      -> motorcycle
}
PRIMARY_CLASSES = {0, 1, 2, 3, 4, 5, 8, 9}   # every class with a same-name COCO match


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_gt(lab: Path, w: int, h: int, keep: set[int]):
    cls, boxes = [], []
    if lab.exists():
        for line in lab.read_text(errors='ignore').splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            if c not in keep:
                continue
            cx, cy, bw, bh = (float(x) for x in p[1:5])
            x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            if x2 <= x1 or y2 <= y1:
                continue
            cls.append(VIS_TO_COCO[c])
            boxes.append([x1, y1, x2, y2])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def predict(img: Path, device: str) -> np.ndarray:
    r = subprocess.run(
        ['yolf', 'predict', '--model', str(MODEL), '--device', device,
         '--json', '--confidence', '0.001', '--iou-threshold', '0.6',
         '--max-det', '500', '--preset', 'paper', str(img)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'yolf failed on {img}: {r.stderr[-800:]}')
    d = json.loads(r.stdout)
    rows = [[*det['box'], det['score'], det['class_id']] for det in d['detections']]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


def ap_arrays(pred: np.ndarray, gt_cls: np.ndarray, gt_box: np.ndarray, img_i: int,
              keep_coco: set[int]):
    if len(pred):
        pred = pred[np.isin(pred[:, 5].astype(np.int64), list(keep_coco))]
    pb = pred[:, :4].astype(np.float32)
    pc = pred[:, 5].astype(np.int64)
    pf = pred[:, 4].astype(np.float32)
    order = np.lexsort((np.arange(len(pf)), np.full(len(pf), img_i), -pf))
    pb, pc, pf = pb[order], pc[order], pf[order]
    tp = (match_predictions(pc, gt_cls, box_iou(gt_box, pb))
          if len(pb) and len(gt_cls) else np.zeros((0, 10), dtype=bool))
    return {'tp': tp, 'conf': pf, 'pred_cls': pc, 'target_cls': gt_cls}


def pooled(arrays) -> float:
    tp = np.concatenate([np.array(a['tp'], copy=True) for a in arrays], 0)
    cf = np.concatenate([np.array(a['conf'], copy=True) for a in arrays], 0)
    pc = np.concatenate([np.array(a['pred_cls'], copy=True) for a in arrays], 0)
    tc = np.concatenate([np.array(a['target_cls'], copy=True) for a in arrays], 0)
    if tp.shape[0] == 0 or tc.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)['map50_95']) * 100.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--max-images', type=int, default=None)
    ap.add_argument('--out', default=str(_ROOT / 'paper2' / 'results' / 'yolf_repro.json'))
    args = ap.parse_args()

    images = sorted((DATA / 'images' / 'val').glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    t0 = time.time()
    per_primary, per_all = [], []
    for i, ip in enumerate(images):
        img_bgr = cv2.imread(str(ip))
        h, w = img_bgr.shape[:2]
        gt_p_cls, gt_p_box = load_gt(DATA / 'labels' / 'val' / (ip.stem + '.txt'), w, h,
                                    PRIMARY_CLASSES)
        gt_a_cls, gt_a_box = load_gt(DATA / 'labels' / 'val' / (ip.stem + '.txt'), w, h,
                                    set(VIS_TO_COCO))
        pred = predict(ip, args.device)
        keep_coco = {VIS_TO_COCO[c] for c in PRIMARY_CLASSES}
        per_primary.append(ap_arrays(pred, gt_p_cls, gt_p_box, i, keep_coco))
        per_all.append(ap_arrays(pred, gt_a_cls, gt_a_box, i,
                                 {VIS_TO_COCO[c] for c in VIS_TO_COCO}))
        if (i + 1) % 25 == 0:
            print(f'[yolf-repro] {i+1}/{len(images)} ({time.time()-t0:.0f}s)', flush=True)

    ap_primary = pooled(per_primary)
    ap_all = pooled(per_all)
    out = {
        'gate': 'YOLF single-number reproduction (STAGE0_FREEZE section 8)',
        'published': {'dataset': 'VisDrone-val', 'detector': 'frozen COCO YOLOv8x',
                      'method': 'YOLF preset paper', 'ap500': PUBLISHED,
                      'source': 'https://auraflaa.github.io/yolf/benchmarks/'},
        'model_sha256': sha256(MODEL),
        'images': len(images),
        'protocol': {'conf': 0.001, 'match_iou': 0.6, 'max_det': 500,
                     'metric': 'AP50-95 (COCO-style AP@500), no ignore filtering'},
        'ap_primary_8class_intersection': round(ap_primary, 4),
        'ap_fallback_10class': round(ap_all, 4),
        'delta_primary': round(ap_primary - PUBLISHED, 4),
        'delta_fallback': round(ap_all - PUBLISHED, 4),
        'tolerance': 1.0,
        'reproduces_primary': bool(abs(ap_primary - PUBLISHED) <= 1.0),
        'reproduces_fallback': bool(abs(ap_all - PUBLISHED) <= 1.0),
        'seconds': round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
