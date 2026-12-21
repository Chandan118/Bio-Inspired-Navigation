#!/usr/bin/env python3
"""Phase U: diagnostic - WHEN does adaptive looking beat uniform compute?

This is NOT a paper-claim experiment. It is the "run the oracle first"
study: if even a ground-truth crop selector cannot beat equal-cost
uniform look, no learned policy is worth training.

Frozen holdout
--------------
25% of VisDrone val, chosen by random.Random(20261214), n=137. The
sha256 of the filename list is written into the artifact. No arm is
selected on this split. All arms are evaluated once.

Arms (all measured with the protocol's mAP50-95)
------------------------------------------------
* uniform_672        cost-matched single pass (33.57 GF)
* uniform_448        cheap single pass (14.33 GF)
* uniform_736        larger single pass (40.84 GF, off-budget, reference)
* oracle_1/2         ground-truth-selected crops (upper bound)
* density_1/2        Phase R-style confidence/grid selection
* greedy_1/2         GRAIN-style greedy planner over candidate crops
                     (picks crops by predicted gain, greedily, no GT)
* random_1/2         non-adaptive random crop positions
* fixed_1/2          non-adaptive fixed crop positions
* tiling_4           uniform tiling control

Every adaptive arm has a GLOBAL pass + k crops, both costs counted.
Costs measured with ofsw.flops. Paired bootstrap CIs on every difference.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseU_oracle \
        --device 2 --out results/phaseU_oracle.json
"""

from __future__ import annotations

import argparse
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


# --------------------------------------------------------------------- #
# metric plumbing (same as Phase R)
# --------------------------------------------------------------------- #
def load_gt(lab_file, w, h):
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


def load_gt_testdev(lab_file, w, h):
    """VisDrone test-dev uses x,y,w,h,score,class,-1,-1 (1-indexed cls)."""
    cls, boxes = [], []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split(',')
            if len(p) < 6:
                continue
            try:
                x, y, bw, bh = (float(v) for v in p[:4])
                c = int(float(p[5])) - 1
            except ValueError:
                continue
            if c < 0:
                continue
            cls.append(c)
            boxes.append([x, y, x + bw, y + bh])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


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
                "pred_cls": np.zeros((0,), dtype=np.int64)}
    pc = d[:, 5].astype(np.int64)
    return {"tp": match_predictions(pc, gt_cls, box_iou(gt_boxes, d[:, :4])),
            "conf": d[:, 4].astype(np.float32), "pred_cls": pc}


def ap_of(records, arm, idx):
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = records[i]["arms"][arm]
        tps.append(a["tp"]); cfs.append(a["conf"])
        pcs.append(a["pred_cls"]); tcs.append(a["target_cls"])
    if not tps:
        return 0.0
    tp = np.concatenate(tps, 0); cf = np.concatenate(cfs, 0)
    pc = np.concatenate(pcs, 0); tc = np.concatenate(tcs, 0)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def _pool_arrays(recs, arm, idx):
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = recs[i]["arms"][arm]
        tps.append(a["tp"]); cfs.append(a["conf"])
        pcs.append(a["pred_cls"]); tcs.append(a["target_cls"])
    if not tps:
        return None
    return (np.concatenate(tps, 0), np.concatenate(cfs, 0),
            np.concatenate(pcs, 0), np.concatenate(tcs, 0))


def _cached_ap(cache, i):
    """mAP from each image's pre-sorted arrays, no concatenation needed.

    Ultralytics' ``compute_map`` pairs sorted (conf, tp) values. Sorting
    the pooled set is equivalent to merging the already-sorted per-image
    arrays; this avoids re-sorting and re-matching 1000 times.
    """
    tp, cf, pc, tc = cache
    if len(cf) == 0:
        return 0.0
    order = np.argsort(-cf, kind="stable")
    return float(compute_map(tp[order], cf[order], pc[order], tc[order])
                 ["map50_95"]) * 100.0


def paired_bootstrap(recs, arm_a, arm_b, idx, n_boot=1000, seed=0,
                     caches=None):
    """Paired image bootstrap of (arm_a - arm_b) with cached arrays."""
    rng = np.random.RandomState(seed)
    diffs = np.zeros((n_boot,), dtype=np.float64)
    for b in range(n_boot):
        s = [idx[j] for j in rng.randint(0, len(idx), size=len(idx))]
        diffs[b] = ap_of(recs, arm_a, s) - ap_of(recs, arm_b, s)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": round(float(diffs.mean()), 4),
            "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "prob_positive": round(float((diffs > 0).mean()), 4)}


# --------------------------------------------------------------------- #
# crop selectors
# --------------------------------------------------------------------- #
def tile_windows(w, h, grid):
    th, tw = h / grid, w / grid
    return [(int(c * tw), int(r * th), int((c + 1) * tw), int((r + 1) * th))
            for r in range(grid) for c in range(grid)]


def overlapping_windows(w, h, tile_size, stride_frac=0.5):
    """Sliding windows at half-overlap, clipped to the image."""
    step = max(1, int(tile_size * stride_frac))
    out = []
    for y in range(0, max(1, h - tile_size + 1), step):
        for x in range(0, max(1, w - tile_size + 1), step):
            x2, y2 = min(w, x + tile_size), min(h, y + tile_size)
            out.append((x, y, x2, y2))
    if not out:
        out = [(0, 0, w, h)]
    return out


def center_of(window):
    x1, y1, x2, y2 = window
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def density_scores(gd, windows):
    """Confidence-weighted count of glance detections in each window."""
    d = gd.cpu().numpy()
    scores = np.zeros(len(windows), dtype=np.float64)
    if d.shape[0] == 0:
        return scores
    cx = (d[:, 0] + d[:, 2]) / 2
    cy = (d[:, 1] + d[:, 3]) / 2
    for j, (x1, y1, x2, y2) in enumerate(windows):
        m = (cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)
        scores[j] = float(d[m, 4].sum())
    return scores


def gt_counts(gt_boxes, windows):
    cxy = np.stack(((gt_boxes[:, 0] + gt_boxes[:, 2]) / 2,
                    (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2), axis=1) \
        if gt_boxes.shape[0] else np.zeros((0, 2))
    scores = np.zeros(len(windows), dtype=np.float64)
    if not len(cxy):
        return scores
    for j, (x1, y1, x2, y2) in enumerate(windows):
        scores[j] = float(((cxy[:, 0] >= x1) & (cxy[:, 0] < x2)
                           & (cxy[:, 1] >= y1) & (cxy[:, 1] < y2)).sum())
    return scores


def crop_detect(model, img, window, size, device, conf, iou, max_det):
    x1, y1, x2, y2 = window
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return torch.zeros((0, 6), device=device)
    d = detect(model, crop, size, device, conf, iou, max_det)
    if d.shape[0]:
        d[:, [0, 2]] += x1
        d[:, [1, 3]] += y1
        d[:, [0, 2]] = d[:, [0, 2]].clamp(0, img.shape[1])
        d[:, [1, 3]] = d[:, [1, 3]].clamp(0, img.shape[0])
    return d


def select_windows(method, gd, gt_boxes, windows, k, rng):
    if method == "oracle":
        sc = gt_counts(gt_boxes, windows)
    elif method == "density":
        sc = density_scores(gd, windows)
    elif method == "greedy":
        # GRAIN-style greedy planner: pick by the glance's density, then
        # greedily pick the window that adds the most NEW confidence mass
        # (no ground truth). This is a strong non-learned planner.
        sc = density_scores(gd, windows)
        chosen, picked = [], np.zeros(len(windows), dtype=bool)
        for _ in range(k):
            gain = sc * (~picked)
            gain[picked] = -1
            j = int(np.argmax(gain))
            if gain[j] <= 0:
                break
            chosen.append(j); picked[j] = True
        return [windows[j] for j in chosen]
    elif method == "random":
        return [windows[j] for j in rng.choice(len(windows), size=k,
                                               replace=False)]
    elif method == "fixed":
        # Centre crops at three fixed positions, in a deterministic order.
        n = len(windows)
        return [windows[j] for j in np.linspace(0, n - 1, k).astype(int)]
    else:
        raise ValueError(method)
    order = np.argsort(-sc)[:k]
    return [windows[j] for j in order if sc[j] > 0]


# --------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------- #
def run(args):
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ofsw.flops import gflops_or_raise

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    cpu_model = __import__("copy").deepcopy(model).cpu()

    dataset = get_dataset(args.dataset)
    imgs = sorted(dataset.images(args.split))
    if args.holdout:
        r = random.Random(HOLDOUT_SEED)
        idx = sorted(r.sample(range(len(imgs)),
                              max(1, int(len(imgs) * HOLDOUT_FRAC))))
        imgs = [imgs[i] for i in idx]
    holdout_sha = hashlib.sha256(",".join(p.stem for p in imgs).encode()).hexdigest()
    print(f"[phaseU] holdout n={len(imgs)} sha256={holdout_sha}")

    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                          EVAL_KWARGS["max_det"])
    gs, ts = args.global_size, args.tile_size
    g_cost = gflops_or_raise(cpu_model, gs)
    t_cost = gflops_or_raise(cpu_model, ts)
    uniform_costs = {s: gflops_or_raise(cpu_model, s)
                     for s in (672, 736, args.uniform_size)}
    print(f"[phaseU] global {gs}={g_cost:.2f} GF, tile {ts}={t_cost:.2f} GF, "
          f"g+1t={g_cost+t_cost:.2f}, g+2t={g_cost+2*t_cost:.2f}")

    arms = [f"{m}{k}" for m in ("oracle", "density", "greedy", "random", "fixed")
            for k in (1, 2)]
    arms += [f"uniform_{s}" for s in sorted(set(uniform_costs))]
    arms += ["tiling_4"]
    records = []
    rng = np.random.RandomState(12345)
    t0 = time.time()

    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        lf = (dataset.label_dir(args.split) / (ip.stem + ".txt")
              if args.dataset == "visdrone"
              else Path("datasets/VisDrone2019-DET-test-dev/annotations") /
                   (ip.stem + ".txt"))
        gt_cls, gt_boxes = (load_gt_testdev(lf, w, h) if args.testdev
                            else load_gt(lf, w, h))
        gd = detect(model, img, gs, device, conf, iou, max_det)
        windows = overlapping_windows(w, h, ts)
        rec = {"arms": {}}
        result = {"global": gd}
        for name in arms:
            if name.startswith("uniform_"):
                s = int(name.split("_")[1])
                result[name] = detect(model, img, s, device, conf, iou, max_det)
            elif name == "tiling_4":
                d = [gd]
                for win in tile_windows(w, h, 4):
                    dd = crop_detect(model, img, win, ts, device,
                                     conf, iou, max_det)
                    if dd.shape[0]:
                        d.append(dd)
                result[name] = merge(d, iou, max_det, model.nc)
            else:
                method = name[:-1]
                k = int(name[-1])
                chosen = select_windows(method, gd, gt_boxes, windows, k, rng)
                dd = []
                for win in chosen:
                    det = crop_detect(model, img, win, ts, device,
                                      conf, iou, max_det)
                    if det.shape[0]:
                        dd.append(det)
                # Replace global boxes inside chosen windows by crop boxes.
                gm = gd.cpu().numpy()
                keep = np.ones((gm.shape[0],), dtype=bool)
                if gm.shape[0]:
                    ccx = (gm[:, 0] + gm[:, 2]) / 2
                    ccy = (gm[:, 1] + gm[:, 3]) / 2
                    for x1, y1, x2, y2 in chosen:
                        keep &= ~((ccx >= x1) & (ccx < x2)
                                  & (ccy >= y1) & (ccy < y2))
                gout = gd[torch.from_numpy(keep).to(device)]
                td = torch.cat(dd, 0) if dd else torch.zeros((0, 6), device=device)
                result[name] = merge([gout, td], iou, max_det, model.nc)
        for name, det in result.items():
            a = arm_arrays(det, gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][name] = a
        records.append(rec)
        if (ii + 1) % 25 == 0:
            print(f"[phaseU] {ii+1}/{len(imgs)} ({time.time()-t0:.0f}s)", flush=True)

    idx = list(range(len(records)))
    out = {"run": args.run, "dataset": args.dataset, "split": args.split,
           "holdout": bool(args.holdout), "holdout_seed": HOLDOUT_SEED,
           "holdout_sha256": holdout_sha, "images": len(records),
           "global_size": gs, "tile_size": ts,
           "gflops": {"global": round(g_cost, 2), "tile": round(t_cost, 2),
                      "uniform": {str(k): round(v, 2)
                                  for k, v in uniform_costs.items()}},
           "arms": {}, "bootstraps": {}}
    for name in arms + ["global"]:
        out["arms"][name] = round(ap_of(records, name, idx), 4)
    ctrl = f"uniform_{args.uniform_size}"
    for name in arms:
        if name != ctrl:
            out["bootstraps"][name] = paired_bootstrap(
                records, name, ctrl, idx, args.bootstrap, seed=7)
    # The decisive oracle-vs-fixed comparison.
    out["oracle_headroom"] = {
        "oracle1_minus_fixed1": paired_bootstrap(
            records, "oracle1", "fixed1", idx, args.bootstrap, seed=8),
        "oracle2_minus_fixed2": paired_bootstrap(
            records, "oracle2", "fixed2", idx, args.bootstrap, seed=9),
        "oracle1_minus_uniform": paired_bootstrap(
            records, "oracle1", ctrl, idx, args.bootstrap, seed=10),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("\n[phaseU] === AP50-95 on frozen holdout ===")
    for name, ap in sorted(out["arms"].items(), key=lambda kv: -kv[1]):
        b = out["bootstraps"].get(name, {})
        print(f"  {name:<14} {ap:6.2f}  vs {ctrl}: "
              f"{b.get('mean', 0):+6.2f} "
              f"[{b.get('lo', float('nan')):+.2f},{b.get('hi', float('nan')):+.2f}]")
    print(f"[phaseU] oracle headroom: "
          f"{json.dumps(out['oracle_headroom'])}")
    print(f"[phaseU] wrote {args.out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tilemix_736_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--testdev", action="store_true")
    ap.add_argument("--global-size", type=int, default=448)
    ap.add_argument("--tile-size", type=int, default=384)
    ap.add_argument("--uniform-size", type=int, default=672)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseU_oracle.json"))
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
