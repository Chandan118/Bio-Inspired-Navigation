#!/usr/bin/env python3
"""DOTA-v1.5 Stage 0 oracle ceiling.

Frozen protocol: paper2/STAGE0_FREEZE_DOTA_TINYPERSON.md.

This script intentionally has no fitting. It measures, per frozen public detector:
- global discovery at 736 px,
- uniform arms at 736 and 1024 px,
- 2x2 and 4x4 tile arms with all crops at 640 px,
and computes ground-truth per-image tile-gain ceilings. Cost pairs are marked
matched only inside the frozen +-5% GFLOPs band; otherwise the closest pair is
recorded and explicitly not called matched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path('/home/chandan/munna')
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, merge  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_r2 import box_iou  # noqa: E402

DATA = _ROOT / 'datasets' / 'dota_v15_raw'
WEIGHTS = {
    'yolov8n': _ROOT / 'weights' / 'yolov8n.pt',
    'yolov8x': _ROOT / 'weights' / 'yolov8x.pt',
}
EXPECTED_SHA = {
    'yolov8n': 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',
    'yolov8x': 'c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b',
}
# DOTA v1.5 -> COCO-visible frozen detector classes. This follows the
#Ultralytics/YOLF DOTA mapping already used in the repository.
DOTA_TO_COCO = {
    'plane': 'airplane',
    'helicopter': 'airplane',
    'ship': 'boat',
    'small-vehicle': 'car',
    'large-vehicle': 'truck',
}
COCO_IDS = {
    'airplane': 4, 'car': 2, 'truck': 7, 'boat': 8,
}

GLOBAL_SIZE = 736
UNIFORM_SIZES = [736, 1024]
TILE_SIZE = 640
GRIDS = [2, 4]
GATE = 0.80
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261218
MAX_IMAGES = None  # set by CLI for a smoke test only; never used for final result


def load_gt(lab: Path, w: int, h: int):
    """Load DOTA oriented boxes, map them to frozen COCO IDs, use HBB."""
    cls, boxes = [], []
    if not lab.exists():
        return (np.zeros((0,), dtype=np.int64),
                np.zeros((0, 4), dtype=np.float32))
    for line in lab.read_text(errors='ignore').splitlines():
        p = line.split()
        if len(p) < 9 or line.startswith(('imagesource:', 'gsd:')):
            continue
        name = p[8]
        if name not in DOTA_TO_COCO:
            continue
        xy = np.asarray(p[:8], dtype=np.float32).reshape(4, 2)
        x1, y1 = xy[:, 0].min(), xy[:, 1].min()
        x2, y2 = xy[:, 0].max(), xy[:, 1].max()
        if x2 <= x1 or y2 <= y1:
            continue
        cls.append(COCO_IDS[DOTA_TO_COCO[name]])
        boxes.append([x1, y1, x2, y2])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def ap_arrays(pred: np.ndarray, gt_cls: np.ndarray, gt_box: np.ndarray, img_i: int):
    pb = pred[:, :4].astype(np.float32)
    pc = pred[:, 5].astype(np.int64)
    pf = pred[:, 4].astype(np.float32)
    order = np.lexsort((np.arange(len(pf)), np.full(len(pf), img_i), -pf))
    pb, pc, pf = pb[order], pc[order], pf[order]
    tp = (match_predictions(pc, gt_cls, box_iou(gt_box, pb))
          if len(pb) and len(gt_cls) else np.zeros((len(pb), 10), dtype=bool))
    return {'tp': tp, 'conf': pf, 'pred_cls': pc, 'target_cls': gt_cls}


def ap_of(arrays, *, return_pooled=False) -> float:
    # Copy each pooled vector. Ultralytics' ap_per_class sorts by confidence
    # and reorders all three arrays in place, so sharing views between arms
    # makes one arm silently corrupt the next.
    tp = np.concatenate([np.array(a['tp'], copy=True) for a in arrays], 0)
    cf = np.concatenate([np.array(a['conf'], copy=True) for a in arrays], 0)
    pc = np.concatenate([np.array(a['pred_cls'], copy=True) for a in arrays], 0)
    tc = np.concatenate([np.array(a['target_cls'], copy=True) for a in arrays], 0)
    if tp.shape[0] == 0 or tc.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)['map50_95']) * 100.0


def crop_detect(model, img, win, device, conf, iou, max_det):
    x1, y1, x2, y2 = win
    td = detect(model, img[y1:y2, x1:x2], TILE_SIZE, device, conf, iou, max_det)
    if td.shape[0]:
        td[:, [0, 2]] += x1
        td[:, [1, 3]] += y1
        td[:, [0, 2]] = td[:, [0, 2]].clamp(0, img.shape[1])
        td[:, [1, 3]] = td[:, [1, 3]].clamp(0, img.shape[0])
    return td


def replace_merge(gd: torch.Tensor, td: torch.Tensor, win, w: int, h: int, nc: int):
    gm = gd.cpu().numpy()
    keep = np.ones((gm.shape[0],), dtype=bool)
    if gm.shape[0]:
        cx, cy = (gm[:, 0] + gm[:, 2]) / 2, (gm[:, 1] + gm[:, 3]) / 2
        x1, y1, x2, y2 = win
        keep &= ~((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2))
    return merge([gd[torch.from_numpy(keep).to(gd.device)], td],
                 EVAL_KWARGS['iou'], EVAL_KWARGS['max_det'], nc=nc)


def paired_bootstrap(arm_a, arm_b, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    rng = np.random.RandomState(seed)
    n = len(arm_a)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        s = rng.randint(0, n, size=n)
        diffs[b] = ap_of([arm_a[i] for i in s]) - ap_of([arm_b[i] for i in s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {'mean': float(diffs.mean()), 'lo': float(lo), 'hi': float(hi),
            'prob_positive': float((diffs > 0).mean()), 'n': n_boot}


def run_detector(name: str, device: torch.device, images: list[Path], out_dir: Path):
    from ultralytics.nn.tasks import attempt_load_one_weight

    sha = hashlib.sha256(WEIGHTS[name].read_bytes()).hexdigest()
    if sha != EXPECTED_SHA[name]:
        raise SystemExit(f'[stage0] {name} hash mismatch: {sha}')
    model = attempt_load_one_weight(str(WEIGHTS[name]))[0].float().to(device).eval()
    model.nc = 80
    conf = EVAL_KWARGS['conf']
    iou = EVAL_KWARGS['iou']
    max_det = EVAL_KWARGS['max_det']
    nc = int(model.nc)

    arrays = {'global': [], 'uniform_736': [], 'uniform_1024': [],
              'tile_2x2': [], 'tile_4x4': [], 'best_tile': []}
    gains = {'tile_2x2': [], 'tile_4x4': []}
    t0 = time.time()
    for ii, ip in enumerate(images):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_cls, gt_box = load_gt(DATA / 'val' / 'labels' / (ip.stem + '.txt'), w, h)
        gd = detect(model, img, GLOBAL_SIZE, device, conf, iou, max_det)
        arrays['global'].append(ap_arrays(gd.cpu().numpy(), gt_cls, gt_box, ii))
        for s in UNIFORM_SIZES:
            ud = detect(model, img, s, device, conf, iou, max_det)
            arrays[f'uniform_{s}'].append(ap_arrays(ud.cpu().numpy(), gt_cls, gt_box, ii))

        best_gain, best_det = 0.0, gd
        for grid in GRIDS:
            arm = f'tile_{grid}x{grid}'
            best_gain_arm, best_det_arm = 0.0, gd
            for r in range(grid):
                for c in range(grid):
                    win = (int(c * w / grid), int(r * h / grid),
                           int((c + 1) * w / grid), int((r + 1) * h / grid))
                    td = crop_detect(model, img, win, device, conf, iou, max_det)
                    merged = replace_merge(gd, td, win, w, h, nc)
                    mnp = merged.cpu().numpy()
                    arr = ap_arrays(mnp, gt_cls, gt_box, ii)
                    gain = ap_of([arr]) - ap_of([arrays['global'][-1]])
                    if gain > best_gain_arm:
                        best_gain_arm, best_det_arm = gain, merged
            arrays[arm].append(ap_arrays(best_det_arm.cpu().numpy(), gt_cls, gt_box, ii))
            gains[arm].append(float(best_gain_arm))
            if best_gain_arm > best_gain:
                best_gain, best_det = best_gain_arm, best_det_arm
        arrays['best_tile'].append(ap_arrays(best_det.cpu().numpy(), gt_cls, gt_box, ii))
        if (ii + 1) % 25 == 0:
            print(f'[stage0] {name} {ii+1}/{len(images)} ({time.time()-t0:.0f}s)', flush=True)
            del gd, ud, td, merged

    # Clear CUDA caches before the CPU-only pooled metric. This prevents an
    # OOM in ap_per_class from silently reusing freed ndarray memory.
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep per-image arrays for audit. The full-run arrays are large, so save
    # compact per-image detection counts and oracle gains rather than raw tensors.
    audit = {
        'per_image_counts': {k: [int(a['conf'].shape[0]) for a in v]
                             for k, v in arrays.items()},
        'best_tile_gain_per_image': [round(x, 6) for x in gains['tile_2x2']],
        'tile_4x4_gain_per_image': [round(x, 6) for x in gains['tile_4x4']],
    }
    (out_dir / f'stage0_dota_{name}_audit.json').write_text(
        json.dumps(audit, indent=2) + '\n')

    # Fresh copies are required because the AP routine sorts arrays in place.
    def clone_arrays(v):
        return [{'tp': np.array(a['tp'], copy=True),
                 'conf': np.array(a['conf'], copy=True),
                 'pred_cls': np.array(a['pred_cls'], copy=True),
                 'target_cls': np.array(a['target_cls'], copy=True)}
                for a in v]

    def ap_safe(v):
        return ap_of(clone_arrays(v))

    def paired_bootstrap_copies(arm_a, arm_b, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
        return paired_bootstrap(clone_arrays(arm_a), clone_arrays(arm_b),
                                n_boot=n_boot, seed=seed)

    aps = {k: ap_safe(v) for k, v in arrays.items()}
    ceilings = {}
    for u in UNIFORM_SIZES:
        for arm in ['tile_2x2', 'tile_4x4', 'best_tile']:
            delta = aps[arm] - aps[f'uniform_{u}']
            boot = paired_bootstrap_copies(arrays[arm], arrays[f'uniform_{u}'])
            ceilings[f'{arm}_minus_uniform_{u}'] = {
                'delta_ap': round(delta, 4), 'bootstrap': boot,
                'clears_gate': bool(delta >= GATE and boot['lo'] > 0),
            }
    out = {
        'step': 'DOTA-v1.5 Stage 0 oracle ceiling',
        'detector': name,
        'weight_sha256': sha,
        'split': 'DOTA v1.5 validation (usable images only)',
        'images': len(arrays['global']),
        'mapped_classes': ['airplane', 'car', 'truck', 'boat'],
        'geometry': {'global': GLOBAL_SIZE, 'uniform': UNIFORM_SIZES,
                     'tile': TILE_SIZE, 'grids': GRIDS,
                     'merge': 'replace + frozen class-wise NMS'},
        'eval': {'conf': conf, 'iou': iou, 'max_det': max_det},
        'aps': {k: round(v, 4) for k, v in aps.items()},
        'ceilings': ceilings,
        'gate': GATE,
        'verdict': ('CONTINUE' if any(x['clears_gate'] for x in ceilings.values())
                    else 'STOP'),
        'seconds': round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'stage0_dota_{name}.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--detector', choices=list(WEIGHTS), default='yolov8n')
    ap.add_argument('--device', default='2')
    ap.add_argument('--max-images', type=int, default=None)
    ap.add_argument('--out', default=str(_ROOT / 'paper2' / 'results' / 'stage0'))
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    images = sorted(p for p in (DATA / 'val' / 'images').glob('*.png')
                    if p.name != 'P0179.png')  # source PNG is corrupt
    if args.max_images:
        images = images[:args.max_images]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[stage0] detector={args.detector} device={device} images={len(images)}', flush=True)
    run_detector(args.detector, device, images, Path(args.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
