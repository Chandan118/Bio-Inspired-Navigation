#!/usr/bin/env python3
"""Per-image resolution selection: does spending 800 px only where it pays beat a uniform 736 px?

WHY THIS EXISTS
---------------
Every region-reallocation idea in this project lost at matched cost (PROTOCOL
10.56 and the oracle), and the loss was traced to the crop/tile path: the
method's own detections had to be merged across a global pass and tile
passes, and the merge cost more AP than the tiles bought.  This test removes
the merge entirely.  It asks a different question:

    if ONE image is run at 800 px instead of 736 px, is the whole-image AP
    better, and is the gain large enough that a CHEAP predictor could pick
    which images get the extra pixels?

The first half (the oracle) is a kill-test.  It needs no training: the
checkpoints already exist and the evaluator is the study's own.

THE ORACLE
----------
For every image we measure each arm (736, 800) and pool the per-image
statistics.  The oracle arm takes, for each image, whichever resolution
scored higher ON THAT IMAGE.  Its average cost is the fraction of images
that chose 800 px, times the 800-px cost, plus the rest at 736 px.  The
selection is reported at several BUDGETS so the cost-matched point is
visible: a selection that only wins by spending more is not a win.

WHY IT IS NOT CIRCULAR
----------------------
The oracle sees the per-image AP, which no real method can see.  That is
the point: it is an UPPER BOUND.  If the upper bound does not clear the
uniform arm at matched cost, no predictor can, and the family is dead for
the same reason the tile mix is dead.  If it does clear, the remaining
question - can density predict the oracle's choice? - is a separate,
cheaper test that this script also reports (the density-ranked curve).

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_res_select \\
        --run stock_1024_s0 --device 2 --out results/phaseR_res_select.json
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402
from ofsw.phaseR_adaptive_eval import compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseR_r2 import box_iou, load_gt  # noqa: E402

#: Measured GFLOPs for the stock architecture, from ofsw/flops.py.
GFLOPS = {736: 31.919, 800: 38.451}


def measure_at(model, img, lab_file, size: int, device, conf, iou,
               max_det) -> dict:
    """One image at one resolution: the per-image TP/conf/cls arrays."""
    h, w = img.shape[:2]
    gt_cls, gt_boxes = load_gt(lab_file, w, h)
    dets = detect(model, img, size, device, conf, iou, max_det).cpu().numpy()
    if dets.shape[0] == 0:
        tp = np.zeros((0, 10), dtype=bool)
        confs = np.zeros((0,), dtype=np.float32)
        pred_cls = np.zeros((0,), dtype=np.int64)
    else:
        pred_cls = dets[:, 5].astype(np.int64)
        tp = match_predictions(pred_cls, gt_cls, box_iou(gt_boxes, dets[:, :4]))
        confs = dets[:, 4].astype(np.float32)
    return {"tp": tp, "conf": confs, "pred_cls": pred_cls,
            "target_cls": gt_cls, "n_gt": int(gt_boxes.shape[0])}


def ap_of(arms: list[dict], idx: list[int]) -> float:
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = arms[i]
        tps.append(a["tp"])
        cfs.append(a["conf"])
        pcs.append(a["pred_cls"])
        tcs.append(a["target_cls"])
    tp, cf, pc, tc = (np.concatenate(tps), np.concatenate(cfs),
                     np.concatenate(pcs), np.concatenate(tcs))
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def run(run_name: str, device: str, split: str, dataset_name: str,
        budget: float, out_path: Path) -> dict:
    from ultralytics.nn.tasks import attempt_load_one_weight

    # ``detect`` needs a torch.device, not the CLI's string (the R2 script
    # converts it the same way).  The CLI string is kept so the command
    # line reads ``--device 2`` like every other Phase R script.
    device = torch.device(f"cuda:{device}"
                          if torch.cuda.is_available() else "cpu")
    weights = ROOT / "runs" / run_name / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    dataset = get_dataset(dataset_name)
    imgs = dataset.images(split)
    lab_dir = dataset.label_dir(split)
    conf, iou = EVAL_KWARGS["conf"], EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    recs = {736: [], 800: []}
    n_gt = []
    for i, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        lf = lab_dir / (ip.stem + ".txt")
        for size in (736, 800):
            recs[size].append(measure_at(model, img, lf, size, device,
                                         conf, iou, max_det))
        n_gt.append(recs[736][-1]["n_gt"])
        if (i + 1) % 50 == 0:
            print(f"[res-select] {i+1}/{len(imgs)} images", flush=True)

    all_idx = list(range(len(n_gt)))
    cnt = np.asarray(n_gt)

    # The oracle's choice: the resolution with the better AP on the image.
    # A one-image AP is noisy, so the choice is also offered ranked by the
    # image's own gain (the honest version of "which images benefit") and
    # by the GT count (the cheap predictor).
    def gain(i: int) -> float:
        return ap_of(recs[800], [i]) - ap_of(recs[736], [i])

    gains = np.asarray([gain(i) for i in all_idx])
    oracle_order = np.argsort(-gains)
    density_order = np.argsort(-cnt)

    base736 = ap_of(recs[736], all_idx)
    base800 = ap_of(recs[800], all_idx)

    def curve(order: np.ndarray) -> list[dict]:
        rows = []
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            n_800 = int(round(frac * len(all_idx)))
            chosen = set(order[:n_800].tolist())
            mixed = [recs[800][i] if i in chosen else recs[736][i]
                     for i in all_idx]
            ap = ap_of(mixed, all_idx)
            cost = ((n_800 * GFLOPS[800]
                     + (len(all_idx) - n_800) * GFLOPS[736]) / len(all_idx))
            rows.append({"frac_800": frac, "n_800": n_800, "ap": round(ap, 4),
                         "avg_gflops": round(cost, 2),
                         "within_budget": cost <= budget * 1.05})
        return rows

    # The cost-matched fraction: how many images can run at 800 px so the
    # average cost stays at the budget?
    frac_budget = float(np.clip((budget - GFLOPS[736])
                                / (GFLOPS[800] - GFLOPS[736]), 0, 1))
    n_budget = int(round(frac_budget * len(all_idx)))
    chosen = set(oracle_order[:n_budget].tolist())
    mixed = [recs[800][i] if i in chosen else recs[736][i] for i in all_idx]
    ap_oracle_budget = ap_of(mixed, all_idx)

    dens_chosen = set(density_order[:n_budget].tolist())
    dens_mixed = [recs[800][i] if i in dens_chosen else recs[736][i]
                  for i in all_idx]
    ap_density_budget = ap_of(dens_mixed, all_idx)

    out = {
        "run": run_name,
        "dataset": dataset_name,
        "split": split,
        "images": len(all_idx),
        "budget_gflops": budget,
        "gflops": {"736": GFLOPS[736], "800": GFLOPS[800]},
        "uniform_736": round(base736, 4),
        "uniform_800": round(base800, 4),
        "cost_matched_fraction_800px": round(frac_budget, 4),
        "cost_matched": {
            "n_800": n_budget,
            "oracle_ap": round(ap_oracle_budget, 4),
            "oracle_gain_vs_736": round(ap_oracle_budget - base736, 4),
            "density_ap": round(ap_density_budget, 4),
            "density_gain_vs_736": round(ap_density_budget - base736, 4),
        },
        "oracle_curve": curve(oracle_order),
        "density_curve": curve(density_order),
        "per_image_gain_800_vs_736": {
            "mean": round(float(gains.mean()), 4),
            "positive_fraction": round(float((gains > 0).mean()), 4),
        },
        "note": ("The oracle sees each image's own AP, which no method can; "
                 "it is an upper bound.  A density-ranked curve is the "
                 "cheap predictor.  If the oracle does not beat 736 at "
                 "matched cost, no predictor can."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in
                      ("uniform_736", "uniform_800",
                       "cost_matched_fraction_800px",
                       "cost_matched", "per_image_gain_800_vs_736")},
                     indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stock_1024_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--budget", type=float, default=33.57)
    ap.add_argument("--out", default="results/phaseR_res_select.json")
    args = ap.parse_args()
    run(args.run, args.device, args.split, args.dataset, args.budget,
        ROOT / args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
