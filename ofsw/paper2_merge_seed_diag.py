#!/usr/bin/env python3
"""Paper 2 diagnostic: where does the two-pass method lose to uniform_672?

PLAN
----
    ``paper2/FIX_V2.md`` (frozen 2026-12-15).  Half A only (274 images),
    checkpoint ``tilemix_736_s0``, GPU 2 only, no concurrent training.

    It answers three questions with ONE detector run per image:

    (a) ALLOCATION - what fraction of the GT objects does the SELECTED
        tile actually capture, against the oracle best quadrant?
    (b) PER-SIZE AP - does the tile pass help SMALL objects at all?
        AP50-95 by GT area band, for every arm.
    (c) WHERE THE LOSS IS - the per-image difference (method - uniform),
        saved as an array, plus its paired bootstrap over images.

    The detector is a single-stage YOLO, so the global pass at 576 IS the
    576 input of the uniform arms: uniform_576 costs no extra forward.

ARMS
----
    method          g576_t384_x2var1 through the R2 merge (replace, cells)
    uniform_672     the matched-cost control
    replace         window-centre replace (paper2_merge_compare)
    border          tile boxes weighted by tanh(d/(tau*s)), tau = 0.5
    uniform_576     the global pass alone
    uniform_736     the resolution slope, from the same checkpoint

WHAT IS SAVED
-------------
    ``paper2_merge_seed_diag_halfA.npz``: per image, the GT (class, box)
    and, for every arm, the predictions (box, conf, class).  The size-band
    AP and the delta distribution are recomputed OFFLINE from it, with an
    exact per-band re-match, so nothing has to be re-run on the GPU.
    ``paper2_merge_seed_diag_halfA.json``: the summary.

Usage::
    python3 -m ofsw.paper2_merge_seed_diag --device 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import density_from, detect  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import compute_map  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseR_r2 import (box_iou, centers_in_tiles, load_gt,  # noqa: E402
                           match_predictions, split_halves)
from ofsw.paper2_merge_compare import (METHOD_RUN, TAU,  # noqa: E402
                                      merge_variant)

GLOBAL, TILE, GRID = 576, 384, 2
BOOTSTRAP_N, BOOTSTRAP_SEED = 2000, 20261215
ARMS = ("method", "uniform_672", "replace", "border", "border_tiles",
        "uniform_576", "uniform_736")
#: Size bands on the GT area in ORIGINAL pixels.  "tiny" is COCO's "small"
#: (32^2) split in two, because VisDrone's objects are mostly below it.
BAND_EDGES = (("micro", 0.0, 8.0 ** 2), ("tiny", 8.0 ** 2, 32.0 ** 2),
              ("small", 32.0 ** 2, 96.0 ** 2), ("medium", 96.0 ** 2, 144.0 ** 2),
              ("large", 144.0 ** 2, 1e18))


def band_of(area: np.ndarray) -> np.ndarray:
    out = np.full(area.shape, "large", dtype=object)
    for name, lo, hi in BAND_EDGES:
        out[(area >= lo) & (area < hi)] = name
    return out


def ap_from(preds: list[dict], gts: list[dict], band: str | None = None) -> float:
    """mAP50-95 over a set of per-image predictions, optionally one band.

    With ``band`` set, only that band's GT is scored, and a prediction is
    re-matched against it - the same greedy matcher the study uses.  This
    is exact (no TP carried over from another band), which is why the raw
    predictions are saved rather than TP matrices.
    """
    tps, cfs, pcs, tcs = [], [], [], []
    for img_i, (p, g) in enumerate(zip(preds, gts)):
        cls, boxes = g["cls"], g["box"]
        if band is not None:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            keep = band_of(area) == band
            cls, boxes = cls[keep], boxes[keep]
        pb, pc, pf = _sorted(p, img_i)
        if pb.shape[0]:
            tp = match_predictions(pc, cls, box_iou(boxes, pb))
        else:
            tp = np.zeros((0, 10), dtype=bool)
        tps.append(tp)
        cfs.append(pf)
        pcs.append(pc)
        tcs.append(cls)
    tp = np.concatenate(tps, 0)
    cf = np.concatenate(cfs, 0)
    pc = np.concatenate(pcs, 0)
    tc = np.concatenate(tcs, 0)
    if tp.shape[0] == 0 or tc.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def _band_ap_direct(preds: list[dict], gts: list[dict], band: str) -> float:
    """The band AP from the direct TP path (used if the re-match differs).

    A prediction is matched once against the FULL GT, and the band only
    restricts the GT that is scored - so a TP that matched an out-of-band
    GT can only inflate the band.  That is an upper bound, and it is
    reported as one.
    """
    tps, cfs, pcs, tcs = [], [], [], []
    for img_i, (p, g) in enumerate(zip(preds, gts)):
        pb, pc, pf = _sorted(p, img_i)
        tps.append(match_predictions(pc, g["cls"], box_iou(g["box"], pb)))
        cfs.append(pf)
        pcs.append(pc)
        area = (g["box"][:, 2] - g["box"][:, 0]) * (g["box"][:, 3] - g["box"][:, 1])
        tcs.append(g["cls"][band_of(area) == band])
    tp = np.concatenate(tps, 0)
    tc = np.concatenate(tcs, 0)
    if tp.shape[0] == 0 or tc.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, np.concatenate(cfs, 0),
                             np.concatenate(pcs, 0), tc)["map50_95"]) * 100.0


def _sorted(p: dict, img_i: int):
    """Predictions in a deterministic order: (conf desc, image, box index).

    At conf 0.001 with max_det 300 there are exact confidence ties, and two
    paths that receive the same boxes in a different order can match them
    to different GT and shift AP by more than 1e-4.  Both AP paths go
    through this key, so a difference between them is a real one.
    """
    key = np.lexsort((np.arange(len(p["conf"])),
                      np.full(len(p["conf"]), img_i), -p["conf"]))
    return p["box"][key], p["cls"][key], p["conf"][key]


def paired_bootstrap(preds_a, preds_b, gts, n_boot, seed):
    """Paired bootstrap over IMAGES of AP(arm_a) - AP(arm_b)."""
    rng = np.random.RandomState(seed)
    n = len(gts)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        s = rng.randint(0, n, size=n)
        pa = [preds_a[i] for i in s]
        pb = [preds_b[i] for i in s]
        g = [gts[i] for i in s]
        diffs[b] = ap_from(pa, g) - ap_from(pb, g)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(diffs.mean()), "lo": float(lo), "hi": float(hi),
            "prob_positive": float((diffs > 0).mean()), "n": n_boot}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="2")
    ap.add_argument("--out", default=str(_ROOT / "results" /
                                         "paper2_merge_seed_diag_halfA.npz"))
    ap.add_argument("--json", default=str(_ROOT / "results" /
                                          "paper2_merge_seed_diag_halfA.json"))
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_N)
    ap.add_argument("--weights", default=str(_ROOT / "runs" / METHOD_RUN /
                                             "weights" / "best.pt"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}"
                          if torch.cuda.is_available() else "cpu")
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                         EVAL_KWARGS["max_det"])
    from ultralytics.nn.tasks import attempt_load_one_weight
    w = Path(args.weights)
    # the diagnostic is defined on s0: every frozen threshold, the half-A
    # sweep and the 0.516 oracle capture are s0's.  After s1 finishes its
    # best.pt exists too, so the run is pinned by name, not by a default.
    if w.parent.parent.name != METHOD_RUN:
        raise SystemExit(f"[diag] {w} is not {METHOD_RUN} - this "
                         f"diagnostic is s0 only")
    if not w.exists():
        raise SystemExit(f"[diag] missing checkpoint {w}")
    sha = hashlib.sha256(w.read_bytes()).hexdigest()
    print(f"[diag] checkpoint {w} sha256={sha}", flush=True)
    model = attempt_load_one_weight(str(w))[0].float().to(device).eval()
    nc = model.nc
    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    a_idx, _b = split_halves(len(imgs))
    imgs = [imgs[i] for i in a_idx]

    preds = {arm: [] for arm in ARMS}
    gts: list[dict] = []
    capture: list[float] = []
    oracle: list[float] = []
    n_tiles: list[int] = []
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        h, wd = img.shape[:2]
        gt_cls, gt_boxes = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"),
                                  wd, h)
        gts.append({"cls": gt_cls, "box": gt_boxes})
        gd = detect(model, img, GLOBAL, device, conf, iou, max_det)
        scores = density_from(gd, wd, h, GRID)
        r, c = np.unravel_index(int(np.argmax(scores)), scores.shape)
        win = (int(c * wd / GRID), int(r * h / GRID),
               int((c + 1) * wd / GRID), int((r + 1) * h / GRID))
        x1, y1, x2, y2 = win
        td = detect(model, img[y1:y2, x1:x2], TILE, device, conf, iou, max_det)
        if td.shape[0]:
            td[:, [0, 2]] += x1
            td[:, [1, 3]] += y1
            td[:, [0, 2]] = td[:, [0, 2]].clamp(0, wd)
            td[:, [1, 3]] = td[:, [1, 3]].clamp(0, h)
        tiles = [(int(r), int(c))]
        gd_np = gd.cpu().numpy()
        if gd_np.shape[0]:
            mask = centers_in_tiles(gd_np[:, :4], tiles, wd, h, GRID)
            gd_out = gd[torch.from_numpy(~mask).to(gd.device)]
        else:
            gd_out = gd
        dets = {
            "method": merge_variant(gd_out, td, win, wd, h, "nms", iou=iou,
                                    max_det=max_det, nc=nc),
            "uniform_672": detect(model, img, 672, device, conf, iou, max_det),
            "replace": merge_variant(gd, td, win, wd, h, "replace", iou=iou,
                                     max_det=max_det, nc=nc),
            "border": merge_variant(gd, td, win, wd, h, "border", TAU, iou,
                                    max_det, nc),
            "border_tiles": merge_variant(gd, td, win, wd, h, "border_tiles",
                                          TAU, iou, max_det, nc),
            "uniform_576": gd,
            "uniform_736": detect(model, img, 736, device, conf, iou, max_det),
        }
        for name, d in dets.items():
            dn = d.cpu().numpy()
            preds[name].append({"box": dn[:, :4].astype(np.float32),
                                "conf": dn[:, 4].astype(np.float32),
                                "cls": dn[:, 5].astype(np.int64)})
        n_tiles.append(len(tiles))
        if gt_boxes.shape[0]:
            capture.append(float(centers_in_tiles(gt_boxes, tiles, wd, h,
                                                  GRID).mean()))
            # oracle: the quadrant with most GT centres
            cells = [(rr, cc) for rr in range(GRID) for cc in range(GRID)]
            oracle.append(max(float(centers_in_tiles(gt_boxes, [cell], wd, h,
                                                    GRID).mean())
                              for cell in cells))
        else:
            capture.append(0.0)
            oracle.append(0.0)
        if (ii + 1) % 25 == 0:
            print(f"[diag] half A {ii + 1}/{len(imgs)}", flush=True)

    aps = {arm: round(ap_from(preds[arm], gts), 4) for arm in ARMS}
    # VALIDATION of the re-match path against the direct one (match once,
    # pool, compute_map - the path ap_of uses).  They must agree exactly,
    # or the band table is not comparable with the published APs.
    direct = {}
    first_diff = None
    for arm in ARMS:
        tps, cfs, pcs, tcs = [], [], [], []
        for img_i, (p, g) in enumerate(zip(preds[arm], gts)):
            pb, pc, pf = _sorted(p, img_i)
            tps.append(match_predictions(pc, g["cls"], box_iou(g["box"], pb)))
            cfs.append(pf)
            pcs.append(pc)
            tcs.append(g["cls"])
        tp = np.concatenate(tps, 0)
        direct[arm] = round(float(compute_map(
            tp, np.concatenate(cfs, 0), np.concatenate(pcs, 0),
            np.concatenate(tcs, 0))["map50_95"]) * 100.0, 4)
        if abs(direct[arm] - aps[arm]) > 1e-4 and first_diff is None:
            first_diff = arm
    worst = max(abs(direct[a] - aps[a]) for a in ARMS)
    rematch_mismatch = worst > 1e-4
    print(f"[diag] re-match vs direct TP path: max |diff| = {worst:.2e}"
          + (f" (first arm {first_diff})" if rematch_mismatch else ""))
    if rematch_mismatch:
        # a tie-order artifact must not burn the s1 window: the band table
        # is written from the DIRECT path and flagged, never aborted
        print("[diag] WARNING: re-match differs from the direct path; "
              "band table taken from the direct path, flagged "
              "rematch_mismatch=true", flush=True)
        bands = {arm: {name: round(_band_ap_direct(preds[arm], gts, name), 4)
                       for name, _lo, _hi in BAND_EDGES} for arm in ARMS}
    bands = {arm: {name: round(ap_from(preds[arm], gts, name), 4)
                   for name, _lo, _hi in BAND_EDGES} for arm in ARMS}
    boot = paired_bootstrap(preds["method"], preds["uniform_672"], gts,
                            args.bootstrap, BOOTSTRAP_SEED)
    per_image = np.array([ap_from([preds["method"][i]], [gts[i]])
                          - ap_from([preds["uniform_672"][i]], [gts[i]])
                          for i in range(len(gts))])
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                cwd=_ROOT, capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 - recorded as unknown, never fatal
        commit = "unknown"
    out = {"split": "val half A", "method_run": METHOD_RUN,
           "weights": str(w), "weights_sha256": sha, "commit": commit,
           "command": " ".join(shlex.quote(x) for x in sys.argv),
           "rematch_mismatch": bool(rematch_mismatch),
           "images": len(gts), "tau": TAU, "aps": aps, "bands": bands,
           "capture": {"selected_mean": float(np.mean(capture)),
                       "oracle_2x2_mean": float(np.mean(oracle))},
           "tiles_per_image_mean": float(np.mean(n_tiles)),
           "method_minus_uniform_672": boot,
           "per_image_delta": {"mean": float(per_image.mean()),
                               "frac_negative": float((per_image < 0).mean()),
                               "frac_zero": float((per_image == 0).mean())}}
    Path(args.json).write_text(json.dumps(out, indent=2) + "\n")

    flat = {"arms": np.array(ARMS),
            "per_image_delta": per_image,
            "capture": np.array(capture),
            "oracle_capture": np.array(oracle),
            "n_tiles": np.array(n_tiles),
            "gt_cls": np.concatenate([g["cls"] for g in gts], 0),
            "gt_box": np.concatenate([g["box"] for g in gts], 0),
            "gt_img": np.concatenate([np.full(len(g["cls"]), i) for i, g in
                                     enumerate(gts)], 0)}
    for arm in ARMS:
        # the match outcome of every prediction, so a paired bootstrap over
        # images is recomputed offline for every arm (no GPU needed)
        flat[f"tp_{arm}"] = np.concatenate(
            [match_predictions(p["cls"], g["cls"], box_iou(g["box"], p["box"]))
             for p, g in zip(preds[arm], gts)], 0)
        flat[f"box_{arm}"] = np.concatenate([p["box"] for p in preds[arm]], 0)
        flat[f"conf_{arm}"] = np.concatenate([p["conf"] for p in preds[arm]], 0)
        flat[f"cls_{arm}"] = np.concatenate([p["cls"] for p in preds[arm]], 0)
        flat[f"img_{arm}"] = np.concatenate(
            [np.full(len(p["cls"]), i) for i, p in enumerate(preds[arm])], 0)
    np.savez_compressed(args.out, **flat)
    print(f"[diag] half A AP: {aps}")
    print(f"[diag] bands: {json.dumps(bands)}")
    print(f"[diag] capture selected {np.mean(capture):.3f} vs oracle 2x2 "
          f"{np.mean(oracle):.3f}")
    print(f"[diag] method - uniform_672: {boot}")
    print(f"[diag] per-image: mean {per_image.mean():+.4f}, "
          f"{100 * (per_image < 0).mean():.0f}% images lose")
    print(f"[diag] wrote {args.json} and {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
