#!/usr/bin/env python3
"""Phase V: the decisive full-global-pass + one-oracle-crop check.

This does NOT train a policy. It tests whether a high-resolution crop
adds anything when the FULL 672 px pass is kept, so the global pass has
not been shrunk to pay for the crop.

Arms (same frozen 137-image VisDrone val holdout as phaseU)
-----------------------------------------------------------
* uniform_672    the matched-cost single-pass control (33.57 GF).
* global672      the same 672 px pass, reported alone (for edge loss).
* oracle1_672    the 672 px pass + one ground-truth-selected 384 px crop
                 (44.01 GF, OVER the 33.57 GF budget; deliberately so,
                 to ask whether a crop helps at all when it is free).
* oracle1_672_replace / _nms / _append: three merge rules, so a bad merge
                 cannot be mistaken for "crops do not help".
* costmatch:     uniform single pass at the size whose measured GFLOPs
                 equals the 672+crop arm (searched over runnable sizes);
                 this is the fair equal-cost opponent for oracle1_672.

The oracle picks the window containing the most GROUND-TRUTH OBJECT
CENTRES. That is an upper bound on where to look, not on the AP-optimal
crop: it does not try every crop and choose the best resulting AP.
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

from ofsw.adaptive import detect  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseU_oracle import (arm_arrays, ap_of, crop_detect,  # noqa: E402
                                gt_counts, load_gt, overlapping_windows,
                                paired_bootstrap)


def nms_merge(dets, iou_ths, max_det, nc):
    from ultralytics.utils.ops import non_max_suppression
    allc = torch.cat(dets, 0)
    if allc.shape[0] == 0:
        return allc
    out = non_max_suppression(allc.unsqueeze(0), conf_thres=0.001,
                              iou_thres=iou_ths, max_det=max_det, nc=nc)
    return out[0] if out and len(out[0]) else torch.zeros((0, 6))


def replaced_merge(gd, td, win, w, h):
    gm = gd.cpu().numpy()
    keep = np.ones((gm.shape[0],), dtype=bool)
    if gm.shape[0]:
        ccx = (gm[:, 0] + gm[:, 2]) / 2
        ccy = (gm[:, 1] + gm[:, 3]) / 2
        x1, y1, x2, y2 = win
        keep &= ~((ccx >= x1) & (ccx < x2) & (ccy >= y1) & (ccy < y2))
    return gd[torch.from_numpy(keep).to(gd.device)], td


def run(args):
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ofsw.flops import gflops_or_raise
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    weights = Path.home() / "munna" / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    cpu_model = __import__("copy").deepcopy(model).cpu()
    gs, ts = args.global_size, args.tile_size
    gc, tc = gflops_or_raise(cpu_model, gs), gflops_or_raise(cpu_model, ts)
    total = gc + tc

    # Find the single-pass size with the closest measured GFLOPs.
    candidates = list(range(672, 1409, 32))
    table = {s: gflops_or_raise(cpu_model, s) for s in candidates}
    costmatch = min(candidates, key=lambda s: abs(table[s] - total))
    print(f"[phaseV] global {gs}={gc:.2f} GF + tile {ts}={tc:.2f} GF "
          f"= {total:.2f} GF; closest uniform={costmatch} "
          f"({table[costmatch]:.2f} GF, "
          f"{100*(table[costmatch]-total)/total:+.1f}%)", flush=True)

    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    r = random.Random(20261214)
    hold = sorted(r.sample(range(len(imgs)), max(1, int(len(imgs) * 0.25))))
    imgs = [imgs[i] for i in hold]
    sha = hashlib.sha256(",".join(p.stem for p in imgs).encode()).hexdigest()
    assert sha == "7c78141ffa371eea1555feb3df53c5dce5a81b34357f499eabc8e6deaa120aa8"
    print(f"[phaseV] frozen holdout n={len(imgs)} sha={sha}", flush=True)

    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                          EVAL_KWARGS["max_det"])
    arm_names = ["uniform_672", f"uniform_{costmatch}",
                 "global672", "oracle1_replace", "oracle1_nms", "oracle1_append"]
    records = []
    t0 = time.time()
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_cls, gt_boxes = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"), w, h)
        gd = detect(model, img, gs, device, conf, iou, max_det)
        windows = overlapping_windows(w, h, ts)
        counts = gt_counts(gt_boxes, windows)
        j = int(np.argmax(counts)) if counts.size and counts.max() > 0 else 0
        win = windows[j]
        td = crop_detect(model, img, win, ts, device, conf, iou, max_det)

        go, tcrop = replaced_merge(gd, td, win, w, h)
        outs = {
            "uniform_672": detect(model, img, 672, device, conf, iou, max_det),
            f"uniform_{costmatch}": detect(model, img, costmatch, device,
                                           conf, iou, max_det),
            "global672": gd,
            "oracle1_replace": nms_merge([go, tcrop], iou, max_det, model.nc),
            "oracle1_nms": nms_merge([gd, td], iou, max_det, model.nc),
            "oracle1_append": torch.cat([gd, td], 0),
        }
        rec = {"arms": {}}
        for name, det in outs.items():
            a = arm_arrays(det, gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][name] = a
        rec["oracle_window"] = [int(v) for v in win]
        rec["oracle_gt_boxes_in_window"] = int(counts[j])
        records.append(rec)
        if (ii + 1) % 25 == 0:
            print(f"[phaseV] {ii+1}/{len(imgs)} ({time.time()-t0:.0f}s)", flush=True)

    idx = list(range(len(records)))
    out = {"run": args.run, "dataset": "visdrone", "split": "val",
           "holdout_sha256": sha, "images": len(records),
           "global_size": gs, "tile_size": ts,
           "oracle_rule": "window with the most ground-truth object centres",
           "gflops": {"global": round(gc, 2), "tile": round(tc, 2),
                      "global_plus_tile": round(total, 2),
                      "uniform_672": round(gflops_or_raise(cpu_model, 672), 2),
                      "uniform_costmatch": {str(costmatch): round(table[costmatch], 2)}},
           "arms": {}, "bootstraps": {}}
    for name in arm_names:
        out["arms"][name] = round(ap_of(records, name, idx), 4)
    for name in arm_names:
        if name != "uniform_672":
            out["bootstraps"][name] = paired_bootstrap(
                records, name, "uniform_672", idx, args.bootstrap, seed=7)
    out["merge_diagnostics"] = {
        "oracle1_vs_costmatch": {
            name: round(out["arms"][name] - out["arms"][f"uniform_{costmatch}"], 4)
            for name in ("oracle1_replace", "oracle1_nms", "oracle1_append")
        },
        "mean_gt_boxes_in_oracle_window": round(float(np.mean(
            [r["oracle_gt_boxes_in_window"] for r in records])), 3),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("\n[phaseV] === AP50-95 ===")
    for name in arm_names:
        b = out["bootstraps"].get(name, {})
        print(f"  {name:<18} {out['arms'][name]:6.2f}  "
              f"vs uniform_672 {b.get('mean', 0):+6.2f} "
              f"[{b.get('lo', float('nan')):+.2f},{b.get('hi', float('nan')):+.2f}]")
    print(f"[phaseV] merge diagnostics: "
          f"{json.dumps(out['merge_diagnostics'])}")
    print(f"[phaseV] wrote {args.out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tilemix_736_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--global-size", type=int, default=672)
    ap.add_argument("--tile-size", type=int, default=384)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--out", default=str(Path.home() / "munna" / "results" /
                                         "phaseV_full672_oracle.json"))
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
