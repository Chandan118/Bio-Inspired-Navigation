#!/usr/bin/env python3
"""CGT Step 0: per-image tile-gain ceiling on VisDrone val half A.

No training and no gate fitting. With the existing s0 checkpoint, detect each
half-A image with:

* global_672 -- full 672 px pass;
* uniform_736 -- cost-matched uniform resolution for the CGT operating point;
* tile_384 -- a 384 px crop from each 2x2 quadrant, chosen with GROUND TRUTH
  by AP gain against that image's global_672 predictions.

For every image the oracle tile is the quadrant that maximises per-image
AP50-95 of the replace merge, minus the global-only AP. The ceiling keeps the
best 69.6% of images (274 * 0.696 = 191 images), which matches the 40.84 GF
cost of uniform_736. No tile is added to the other images. The ceiling is
then scored with the study's pooled mAP50-95 instrument.

If ceiling - uniform_736 < +0.80 AP, no real gate can clear the planned bar
at this cost and the branch should stop.

Usage::

    CUDA_VISIBLE_DEVICES=2 python3 -m ofsw.cgt_step0 --device 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402
from ofsw.phaseR_adaptive_eval import compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseR_r2 import box_iou, split_halves  # noqa: E402
from ofsw.phaseU_oracle import load_gt  # noqa: E402

RUN = "tilemix_736_s0"
WEIGHT_SHA = "c3c85a6e4f930078f10117c473cf24a2744a65ac71a2993e56945b4973c8eb6d"
GLOBAL, TILE, UNIFORM, GRID = 672, 384, 736, 2
F_TILE = 0.696
GATE = 0.80
BOOTSTRAP_N, BOOTSTRAP_SEED = 2000, 20261215


def ap_arrays(pred: np.ndarray, gt_cls: np.ndarray, gt_box: np.ndarray,
              img_i: int):
    """Per-image arrays for the study's pooled mAP50-95 instrument."""
    pb = pred[:, :4].astype(np.float32)
    pc = pred[:, 5].astype(np.int64)
    pf = pred[:, 4].astype(np.float32)
    order = np.lexsort((np.arange(len(pf)), np.full(len(pf), img_i), -pf))
    pb, pc, pf = pb[order], pc[order], pf[order]
    tp = (match_predictions(pc, gt_cls, box_iou(gt_box, pb))
          if len(pb) and len(gt_cls) else np.zeros((0, 10), dtype=bool))
    return {"tp": tp, "conf": pf, "pred_cls": pc, "target_cls": gt_cls}


def ap_of(arrays) -> float:
    tp = np.concatenate([a["tp"] for a in arrays], 0)
    cf = np.concatenate([a["conf"] for a in arrays], 0)
    pc = np.concatenate([a["pred_cls"] for a in arrays], 0)
    tc = np.concatenate([a["target_cls"] for a in arrays], 0)
    if tp.shape[0] == 0 or tc.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def replace_merge(gd: torch.Tensor, td: torch.Tensor, win, w: int, h: int):
    gm = gd.cpu().numpy()
    keep = np.ones((gm.shape[0],), dtype=bool)
    if gm.shape[0]:
        cx, cy = (gm[:, 0] + gm[:, 2]) / 2, (gm[:, 1] + gm[:, 3]) / 2
        x1, y1, x2, y2 = win
        keep &= ~((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2))
    from ofsw.adaptive import merge
    return merge([gd[torch.from_numpy(keep).to(gd.device)], td],
                 EVAL_KWARGS["iou"], EVAL_KWARGS["max_det"], nc=_NC)


def crop_detect(model, img, win, device, conf, iou, max_det):
    x1, y1, x2, y2 = win
    td = detect(model, img[y1:y2, x1:x2], TILE, device, conf, iou, max_det)
    if td.shape[0]:
        td[:, [0, 2]] += x1
        td[:, [1, 3]] += y1
        td[:, [0, 2]] = td[:, [0, 2]].clamp(0, img.shape[1])
        td[:, [1, 3]] = td[:, [1, 3]].clamp(0, img.shape[0])
    return td


def paired_bootstrap(arm_a, arm_b, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    rng = np.random.RandomState(seed)
    n = len(arm_a)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        s = rng.randint(0, n, size=n)
        diffs[b] = ap_of([arm_a[i] for i in s]) - ap_of([arm_b[i] for i in s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(diffs.mean()), "lo": float(lo), "hi": float(hi),
            "prob_positive": float((diffs > 0).mean()), "n": n_boot}


def main() -> int:
    global _NC
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(_ROOT / "results" /
                                         "cgt_step0_halfA_s0.json"))
    args = ap.parse_args()

    weights = ROOT / "runs" / RUN / "weights" / "best.pt"
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != WEIGHT_SHA:
        raise SystemExit(f"[cgt0] checkpoint hash mismatch: {sha}")
    from ultralytics.nn.tasks import attempt_load_one_weight
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    _NC = model.nc
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                          EVAL_KWARGS["max_det"])

    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    a_idx, _b_idx = split_halves(len(imgs))
    half_a = [imgs[i] for i in a_idx]
    print(f"[cgt0] checkpoint {RUN} sha256={sha}", flush=True)
    print(f"[cgt0] half A n={len(half_a)}", flush=True)

    g_arr, u_arr, c_arr = [], [], []
    gains = []
    t0 = time.time()
    for ii, ip in enumerate(half_a):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt_cls, gt_box = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"),
                                w, h)
        gd = detect(model, img, GLOBAL, device, conf, iou, max_det)
        ud = detect(model, img, UNIFORM, device, conf, iou, max_det)
        g_arr.append(ap_arrays(gd.cpu().numpy(), gt_cls, gt_box, ii))
        u_arr.append(ap_arrays(ud.cpu().numpy(), gt_cls, gt_box, ii))

        best_gain, best_det = 0.0, None
        for r in range(GRID):
            for c in range(GRID):
                win = (int(c * w / GRID), int(r * h / GRID),
                       int((c + 1) * w / GRID), int((r + 1) * h / GRID))
                td = crop_detect(model, img, win, device, conf, iou, max_det)
                merged = replace_merge(gd, td, win, w, h)
                det_np = merged.cpu().numpy()
                arr = ap_arrays(det_np, gt_cls, gt_box, ii)
                gain = ap_of([arr]) - ap_of([g_arr[-1]])
                if gain > best_gain:
                    best_gain, best_det = gain, det_np
        gains.append(best_gain)
        # The oracle keeps the best tile for this image; the top-f_tile
        # images are selected later from these gains.
        c_arr.append(ap_arrays(best_det if best_det is not None
                               else gd.cpu().numpy(), gt_cls, gt_box, ii))
        if (ii + 1) % 25 == 0:
            print(f"[cgt0] {ii + 1}/{len(half_a)} ({time.time()-t0:.0f}s)",
                  flush=True)

    n_tile = int(round(len(half_a) * F_TILE))
    chosen = set(np.argsort(-np.asarray(gains))[:n_tile].tolist())
    ceiling = [c_arr[i] if i in chosen else g_arr[i]
               for i in range(len(half_a))]
    ap_global = ap_of(g_arr)
    ap_uniform = ap_of(u_arr)
    ap_ceiling = ap_of(ceiling)
    delta = ap_ceiling - ap_uniform
    boot = paired_bootstrap(ceiling, u_arr)
    verdict = "CONTINUE" if delta >= GATE and boot["lo"] > 0 else "STOP"
    out = {
        "step": "CGT Step 0 - ground-truth per-image tile-gain ceiling",
        "run": RUN, "checkpoint_sha256": sha, "split": "visdrone val half A",
        "images": len(half_a), "tile_fraction": F_TILE,
        "ceil_tile_images": n_tile, "global_size": GLOBAL, "tile_size": TILE,
        "uniform_size": UNIFORM, "merge": "replace",
        "gate": GATE, "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
        "aps": {"global_672": round(ap_global, 4),
                "uniform_736": round(ap_uniform, 4),
                "gt_ceiling_cgt": round(ap_ceiling, 4)},
        "ceil_minus_uniform736": round(delta, 4),
        "paired_bootstrap_ceiling_minus_uniform736": boot,
        "per_image_tile_gain": [round(float(g), 4) for g in gains],
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("\n[cgt0] === AP50-95 (half A, s0) ===", flush=True)
    print(f"[cgt0] global_672      {ap_global:.4f}")
    print(f"[cgt0] uniform_736     {ap_uniform:.4f}")
    print(f"[cgt0] GT ceiling CGT  {ap_ceiling:.4f} "
          f"({n_tile}/{len(half_a)} images tiled)")
    print(f"[cgt0] ceiling - uniform_736: {delta:+.4f} "
          f"CI [{boot['lo']:+.4f}, {boot['hi']:+.4f}]")
    print(f"[cgt0] VERDICT: {verdict}", flush=True)
    print(f"[cgt0] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
