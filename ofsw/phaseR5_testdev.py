#!/usr/bin/env python3
"""R5: the one test-dev confirmation read, and its reproduction check.

The protocol is ``paper2/R5_PROTOCOL.md``.  This script is committed
BEFORE the split is read, and it is first run on the already-used
137-image val holdout to check that it reproduces the recorded
phaseU/phaseV numbers.

Two modes::

    # reproduction (holdout; must match the recorded numbers)
    python3 -m ofsw.phaseR5_testdev --mode reproduce --device 2

    # the single test-dev read (only after approval)
    python3 -m ofsw.phaseR5_testdev --mode testdev --device 2

Every arm's arrays are kept per image, so the paired bootstrap (images
resampled, dataset-level mAP recomputed on each resample) is reproducible
without running the detector again.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, merge  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

HOLDOUT_SEED = 20261214
HOLDOUT_FRAC = 0.25
HOLDOUT_SHA = "7c78141ffa371eea1555feb3df53c5dce5a81b34357f499eabc8e6deaa120aa8"
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261215

METHOD = "tilemix_736_s0"
METHOD_CFG = {"global_size": 576, "tile_size": 384, "grid": 2,
              "k_max": 1, "concentrated_at": 0.60, "spread_below": 0.35}


# ------------------------------------------------------------------ #
# ground truth
# ------------------------------------------------------------------ #
def load_gt_yolo(lab_file: Path, w: int, h: int):
    """YOLO-format labels (train/val)."""
    cls, boxes = [], []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls.append(int(float(p[0])))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def load_gt_testdev(lab_file: Path, w: int, h: int):
    """VisDrone test-dev annotations: x,y,w,h,score,class,-1,-1.

    score 0 rows are IGNORE regions and are dropped from BOTH ground
    truth and matching (R5_PROTOCOL.md section 2).  class is 1-indexed.
    """
    cls, boxes = [], []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split(",")
            if len(p) < 6:
                continue
            try:
                x, y, bw, bh = (float(v) for v in p[:4])
                score = float(p[4])
                c = int(float(p[5])) - 1
            except ValueError:
                continue
            if score == 0 or c < 0:
                continue
            cls.append(c)
            boxes.append([x, y, x + bw, y + bh])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


# ------------------------------------------------------------------ #
# metric
# ------------------------------------------------------------------ #
def box_iou(gt, pred):
    from ultralytics.utils.metrics import box_iou
    if gt.shape[0] == 0 or pred.shape[0] == 0:
        return torch.zeros((gt.shape[0], pred.shape[0]))
    return box_iou(torch.from_numpy(gt), torch.from_numpy(pred)).cpu()


def arm_arrays(dets, gt_cls, gt_boxes):
    d = dets.cpu().numpy()
    if d.shape[0] == 0:
        return {"tp": np.zeros((0, len(IOUV)), dtype=bool),
                "conf": np.zeros((0,), dtype=np.float32),
                "pred_cls": np.zeros((0,), dtype=np.int64),
                "target_cls": gt_cls}
    pc = d[:, 5].astype(np.int64)
    return {"tp": match_predictions(pc, gt_cls, box_iou(gt_boxes, d[:, :4])),
            "conf": d[:, 4].astype(np.float32), "pred_cls": pc,
            "target_cls": gt_cls}


def _pool(recs, arm, idx):
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = recs[i]["arms"][arm]
        tps.append(a["tp"]); cfs.append(a["conf"])
        pcs.append(a["pred_cls"]); tcs.append(a["target_cls"])
    return (np.concatenate(tps, 0), np.concatenate(cfs, 0),
            np.concatenate(pcs, 0), np.concatenate(tcs, 0))


def map_on(recs, arm, idx):
    """Dataset-level mAP50-95 pooled over the images in ``idx``."""
    tp, cf, pc, tc = _pool(recs, arm, idx)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def bootstrap_all(recs, arms: list[str], n_boot=BOOTSTRAP_N,
                  seed=BOOTSTRAP_SEED):
    """Paired image bootstrap for every arm in one pass.

    Images are resampled with replacement; on each resample the
    DATASET-LEVEL mAP is recomputed for every arm from the pooled
    per-image arrays, using the SAME resample for all arms (so every
    pairwise difference is paired by construction).  Returns the full
    (n_boot, n_arms) matrix of mAP values.
    """
    rng = np.random.RandomState(seed)
    n = len(recs)
    out = np.zeros((n_boot, len(arms)), dtype=np.float32)
    for b in range(n_boot):
        s = rng.randint(0, n, size=n).tolist()
        for j, arm in enumerate(arms):
            out[b, j] = map_on(recs, arm, s)
        if (b + 1) % 200 == 0:
            print(f"[r5] bootstrap {b+1}/{n_boot}", flush=True)
    return out


def summarise(matrix, arms, a, b):
    j, k = arms.index(a), arms.index(b)
    diffs = matrix[:, j].astype(np.float64) - matrix[:, k].astype(np.float64)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ci = {"mean": round(float(diffs.mean()), 4), "lo": round(float(lo), 4),
          "hi": round(float(hi), 4), "n_resamples": matrix.shape[0],
          "seed": BOOTSTRAP_SEED}
    return ci, outcome(ci)


def outcome(ci: dict) -> str:
    if ci["hi"] < 0:
        return "method_worse"
    if ci["lo"] > 0:
        return "claim_contradicted"
    return "no_gain_detected"


# ------------------------------------------------------------------ #
# arm construction
# ------------------------------------------------------------------ #
def variable_k(gd, w, h, grid, k_max, conc, spread):
    scores = np.zeros((grid, grid))
    d = gd.cpu().numpy()
    tw, th = w / grid, h / grid
    for x1, y1, x2, y2, cf, _c in d:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        r = int(np.clip(cy // th, 0, grid - 1))
        c = int(np.clip(cx // tw, 0, grid - 1))
        scores[r, c] += float(cf)
    total = float(scores.sum())
    if total <= 0:
        return 0
    mass = float(scores.max()) / total
    if mass > conc:
        return int(k_max)
    if mass < spread:
        return 0
    return min(1, int(k_max))


def top_tiles(scores, k):
    order = np.dstack(np.unravel_index(np.argsort(-scores, axis=None),
                                      scores.shape))[0]
    return [(int(r), int(c)) for r, c in order[:k]]


def r2_method_arm(model, img, device, conf, iou, max_det, cfg):
    h, w = img.shape[:2]
    gd = detect(model, img, cfg["global_size"], device, conf, iou, max_det)
    grid = cfg["grid"]
    scores = np.zeros((grid, grid))
    d = gd.cpu().numpy()
    for x1, y1, x2, y2, cf, _c in d:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        r = int(np.clip(cy / h * grid, 0, grid - 1))
        c = int(np.clip(cx / w * grid, 0, grid - 1))
        scores[r, c] += float(cf)
    k = variable_k(gd, w, h, grid, cfg["k_max"], cfg["concentrated_at"],
                   cfg["spread_below"])
    tiles = top_tiles(scores, k) if k else []
    td = []
    th, tw = h / grid, w / grid
    for (r, c) in tiles:
        y1, y2 = int(r * th), int((r + 1) * th)
        x1, x2 = int(c * tw), int((c + 1) * tw)
        dd = detect(model, img[y1:y2, x1:x2], cfg["tile_size"], device,
                    conf, iou, max_det)
        if dd.shape[0]:
            dd[:, [0, 2]] += x1
            dd[:, [1, 3]] += y1
            dd[:, [0, 2]] = dd[:, [0, 2]].clamp(0, w)
            dd[:, [1, 3]] = dd[:, [1, 3]].clamp(0, h)
            td.append(dd)
    gt = torch.cat(td, 0) if td else torch.zeros((0, 6), device=device)
    keep = np.ones((gd.shape[0],), dtype=bool)
    gm = gd.cpu().numpy()
    if gm.shape[0]:
        ccx, ccy = (gm[:, 0] + gm[:, 2]) / 2, (gm[:, 1] + gm[:, 3]) / 2
        for (r, c) in tiles:
            keep &= ~((ccx >= c * tw) & (ccx < (c + 1) * tw)
                      & (ccy >= r * th) & (ccy < (r + 1) * th))
    return merge([gd[torch.from_numpy(keep).to(device)], gt], iou, max_det,
                 model.nc)


def oracle_crop_arm(model, img, gt_boxes, device, conf, iou, max_det,
                    tile_size, merge_rule):
    h, w = img.shape[:2]
    windows = []
    step = max(1, int(tile_size * 0.5))
    for y in range(0, max(1, h - tile_size + 1), step):
        for x in range(0, max(1, w - tile_size + 1), step):
            windows.append((x, y, min(w, x + tile_size),
                            min(h, y + tile_size)))
    if not windows:
        windows = [(0, 0, w, h)]
    if gt_boxes.shape[0]:
        cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
        cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
        counts = [int(((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)).sum())
                  for (x1, y1, x2, y2) in windows]
        win = windows[int(np.argmax(counts))]
    else:
        win = windows[0]
    x1, y1, x2, y2 = win
    gd = detect(model, img, 672, device, conf, iou, max_det)
    td = detect(model, img[y1:y2, x1:x2], tile_size, device, conf, iou,
                max_det)
    if td.shape[0]:
        td[:, [0, 2]] += x1
        td[:, [1, 3]] += y1
        td[:, [0, 2]] = td[:, [0, 2]].clamp(0, w)
        td[:, [1, 3]] = td[:, [1, 3]].clamp(0, h)
    if merge_rule == "append":
        return torch.cat([gd, td], 0)
    if merge_rule == "nms":
        return merge([gd, td], iou, max_det, model.nc)
    gm = gd.cpu().numpy()
    keep = np.ones((gm.shape[0],), dtype=bool)
    if gm.shape[0]:
        ccx, ccy = (gm[:, 0] + gm[:, 2]) / 2, (gm[:, 1] + gm[:, 3]) / 2
        keep &= ~((ccx >= x1) & (ccx < x2) & (ccy >= y1) & (ccy < y2))
    return merge([gd[torch.from_numpy(keep).to(device)], td], iou, max_det,
                 model.nc)


# ------------------------------------------------------------------ #
# driver
# ------------------------------------------------------------------ #
def run(args):
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ofsw.flops import gflops_or_raise

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    weights = ROOT / "runs" / METHOD / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    cpu_model = copy.deepcopy(model).cpu()

    gflops = {
        "r2_method_nominal": 34.63,
        "r2_method_realized_mean_over_holdout": 33.55,
        "uniform_672": round(gflops_or_raise(cpu_model, 672), 2),
        "uniform_768": round(gflops_or_raise(cpu_model, 768), 2),
        "oracle1_672_plus_384": round(gflops_or_raise(cpu_model, 672)
                                     + gflops_or_raise(cpu_model, 384), 2),
    }

    if args.mode == "reproduce":
        dataset = get_dataset("visdrone")
        imgs = sorted(dataset.images("val"))
        r = random.Random(HOLDOUT_SEED)
        idx = sorted(r.sample(range(len(imgs)),
                              max(1, int(len(imgs) * HOLDOUT_FRAC))))
        imgs = [imgs[i] for i in idx]
        sha = hashlib.sha256(",".join(p.stem for p in imgs).encode()).hexdigest()
        if sha != HOLDOUT_SHA:
            raise SystemExit(f"holdout sha mismatch: {sha}")
        lab_dir = dataset.label_dir("val")
        load_gt = load_gt_yolo
        out_path = ROOT / "results" / "phaseR5_reproduce_holdout.json"
    else:
        root = ROOT / "datasets" / "VisDrone2019-DET-test-dev"
        imgs = sorted((ROOT / "datasets" / "visdrone" / "images"
                       / "test-dev").glob("*.jpg"))
        lab_dir = root / "annotations"
        load_gt = load_gt_testdev
        out_path = ROOT / "results" / "phaseR5_testdev.json"

    if args.limit:
        imgs = imgs[: args.limit]
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                          EVAL_KWARGS["max_det"])
    records = []
    t0 = time.time()
    for i, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_cls, gt_boxes = load_gt(lab_dir / (ip.stem + ".txt"), w, h)
        arms = {
            "r2_method": r2_method_arm(model, img, device, conf, iou,
                                       max_det, METHOD_CFG),
            "uniform_672": detect(model, img, 672, device, conf, iou, max_det),
            "uniform_768": detect(model, img, 768, device, conf, iou, max_det),
            "oracle1_replace": oracle_crop_arm(model, img, gt_boxes, device,
                                               conf, iou, max_det, 384,
                                               "replace"),
            "oracle1_nms": oracle_crop_arm(model, img, gt_boxes, device,
                                           conf, iou, max_det, 384, "nms"),
            "oracle1_append": oracle_crop_arm(model, img, gt_boxes, device,
                                              conf, iou, max_det, 384,
                                              "append"),
        }
        rec = {"arms": {}}
        for name, det in arms.items():
            rec["arms"][name] = arm_arrays(det, gt_cls, gt_boxes)
        records.append(rec)
        if (i + 1) % 100 == 0:
            print(f"[r5] {i+1}/{len(imgs)} ({time.time()-t0:.0f}s)", flush=True)

    idx = list(range(len(records)))
    out = {"mode": args.mode, "images": len(records), "gflops": gflops,
           "method_cfg": METHOD_CFG, "method_cfg_note":
           "tile selection uses the global pass's own detections, never GT",
           "bootstrap": {"n_resamples": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
                          "unit": "images, dataset-level mAP recomputed on "
                                   "each resample, same resample for both arms"},
           "arms": {}, "comparisons": {}}
    arm_names = list(records[0]["arms"])
    for name in arm_names:
        out["arms"][name] = round(map_on(records, name, idx), 4)
    matrix = bootstrap_all(records, arm_names, args.bootstrap)
    np.save(out_path.with_suffix(".bootstrap.npy"), matrix)
    for a, b in (("r2_method", "uniform_672"),
                 ("oracle1_replace", "uniform_768"),
                 ("oracle1_nms", "uniform_768"),
                 ("oracle1_append", "uniform_768")):
        ci, oc = summarise(matrix, arm_names, a, b)
        out["comparisons"][f"{a}_minus_{b}"] = {
            "point": round(out["arms"][a] - out["arms"][b], 4),
            "ci": ci, "outcome": oc}
    # persist the per-image arrays (as compact lists) for reproducibility
    out["per_image"] = [
        {k: {"tp": v["tp"].astype(np.uint8).tolist(),
             "conf": v["conf"].round(6).tolist(),
             "pred_cls": v["pred_cls"].tolist(),
             "target_cls": v["target_cls"].tolist()}
         for k, v in r["arms"].items()} for r in records]
    out_path.write_text(json.dumps(out) + "\n")
    print(json.dumps({k: out[k] for k in ("mode", "images", "arms",
                                         "comparisons")}, indent=2))
    print(f"[r5] wrote {out_path}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reproduce", "testdev"], required=True)
    ap.add_argument("--device", default="2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_N)
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
