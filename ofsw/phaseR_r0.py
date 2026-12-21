#!/usr/bin/env python3
"""Phase R, step R0: does a high-resolution TILE pass beat the GLOBAL pass
on the tile's OWN objects?

WHY THIS FILE EXISTS (and why the earlier probe was not enough)
---------------------------------------------------------------
``ofsw/phaseR_tile_probe.py`` measured a whole-image proxy with a greedy
AP50/F1 matcher, costed only the tile pass, and used a fixed native width
of 1920 px.  Three defects, each of which can produce a gain that is not
there:

1. **A tile at the TRAINING scale adds no information.**  The checkpoint
   was trained at 672 px, so the global pass serves an object at
   ``672 / w`` of its natural size (0.35 for a 1920-px image).  A tile
   rendered at the SAME scale shows the same pixels as the global pass, so
   a "gain" there is arithmetically impossible - it can only measure
   noise.  The only informative configurations are those whose tile scale
   is **strictly above** the training scale, and those test the
   checkpoint's robustness to a scale it never saw.

2. **Tuning and scoring on the same images.**  The configuration is
   chosen on the same 548 images it is scored on.  Here the validation
   set is split in half: the configuration is chosen on **half A** and
   reported on **half B**.

3. **Cost was only the tile pass.**  A two-pass method costs
   ``global + k x tile``.  Every configuration here is costed with
   ``ofsw.flops.gflops_or_raise`` on the real checkpoint and must land
   within +-5 % of the budget (33.57 GFLOPs, the cost of ``p2_672``).

In addition, this file adds the instrument the plan requires and the
earlier probe lacked: a **paired bootstrap over images**, so that every
reported difference comes with a 95 % confidence interval.

THE MEASUREMENT
---------------
For each image and each configuration:

* the global pass runs at ``global_size`` on the whole image;
* the ``k`` densest tiles (by the global pass's OWN detections) are cut
  and run at ``tile_size``;
* the three arms are compared **on the objects that lie inside the
  selected tiles only**:

  ``global``       the global pass's detections, restricted to the tiles;
  ``merged_nms``   global + tile, merged with class-wise NMS;
  ``merged_replace`` global + tile, with the global boxes inside the tiles
                   REPLACED by the tile's boxes - the method's intent, the
                   tile pass is authoritative where it ran.

The arms see exactly the same ground-truth subset, so the difference is
attributable to the tile pass and to nothing else.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_r0 \
        --device 2 --out results/phaseR_r0.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, density_from, merge, select_tiles  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: The budget every configuration has to land in: the cost of the
#: matched-cost control ``p2_672``.
BUDGET_GFLOPS = 33.57

#: The cost tolerance: a configuration is admissible only if its TOTAL
#: cost (global pass + every tile pass) is within this fraction of the
#: budget.
COST_TOLERANCE = 0.05

#: The training scale of the checkpoints: 672 px, on 1920-px-wide images.
#: A tile pass is only informative if it serves the objects at MORE than
#: this fraction of their natural size, so the tile's scale factor
#: ``tile_size * grid / w / (672 / 1920)`` must exceed this.
#:
#: The factor is computed PER IMAGE, with that image's OWN width - VisDrone
#: is not 1920 px wide everywhere, and a fixed native width mis-states the
#: scale of every image that is not 1920 px wide.
TRAIN_SCALE = 672.0 / 1920.0

#: The width the checkpoints were trained on (the reference for the
#: training scale).  The TRAINING scale is a property of the recipe, so
#: this constant is legitimate; the per-image width is not.
TRAIN_NATIVE_W = 1920.0
TRAIN_PIXEL_SCALE = 672.0 / TRAIN_NATIVE_W

#: The input size the checkpoints were trained at.  Used to compute, for
#: THIS image, the natural-size scale the checkpoint was trained at.
TRAIN_SIZE = 672

#: The absolute natural-scale floor for an informative tile pass: the tile
#: must serve the objects at >= 0.40 of their natural size (the
#: checkpoints' own training scale is 672/1920 = 0.35).
MIN_ABS_SCALE = 0.40

#: The pre-registered R0 gate.
GAIN_A = 3.0
GAIN_B = 2.0

#: The bootstrap.
BOOTSTRAP_DEFAULT = 600
BOOTSTRAP_FINAL = 2000

#: The checkpoints the R0 gate is applied to.
CHECKPOINTS = ("p2_672_s0", "p2_672_s1", "p2_672_s2")

#: The configurations.  ``global_size``/``tile_size``/``grid``/``k``.
#: Every one of them is admissible only if its measured cost lands within
#: +-5 % of the budget AND its tile factor exceeds ``MIN_TILE_FACTOR``;
#: the script checks both and records the verdict.
CONFIGS: dict[str, dict] = {
    # The matched-cost CONTROL: the whole image at 672 px, no tiles.
    "uniform_672": {"global_size": 672, "tile_size": None, "grid": 0, "k": 0},
    # Global 512 + one tile at 448 over a 2x2 grid.
    # Cost 18.90 + 14.33 = 33.23 GFLOPs (-1.0 %).
    # Tile factor 448*2/672 = 1.333 -> the tile serves objects at
    # 0.35/0.5 = 0.70 of their natural size.
    "g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2, "k": 1},
    # The same cost, a finer grid: the tile covers a quarter of the image
    # and is blown up further (factor 2.667 -> natural scale 0.93).
    "g512_t448_x4k1": {"global_size": 512, "tile_size": 448, "grid": 4, "k": 1},
    # Global 384 + three tiles at 320 over a 4x4 grid.
    # Cost 10.44 + 3*7.19 = 32.01 GFLOPs (-4.7 %).
    # Tile factor 320*4/672 = 1.905 -> natural scale 0.67.
    "g384_t320_x4k3": {"global_size": 384, "tile_size": 320, "grid": 4, "k": 3},
    # Global 448 + two tiles at 384 over a 2x2 grid.
    # Cost 14.33 + 2*10.44 = 35.21 GFLOPs (+4.9 %).
    "g448_t384_x2k2": {"global_size": 448, "tile_size": 384, "grid": 2, "k": 2},
    # Global 576 + two tiles at 256 over a 4x4 grid.
    # Cost 24.20 + 2*4.58 = 33.36 GFLOPs (-0.6 %).
    # Tile factor 256*4/672 = 1.524 -> natural scale 0.53.
    "g576_t256_x4k2": {"global_size": 576, "tile_size": 256, "grid": 4, "k": 2},
}

#: The arms that are compared, per image.
ARMS = ("global", "merged_nms", "merged_replace")


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #
def load_gt(lab_file: Path, w: int, h: int):
    """Ground-truth classes and boxes in ORIGINAL pixels."""
    cls: list[int] = []
    boxes: list[list[float]] = []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            cls.append(c)
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def centers_in_tiles(boxes: np.ndarray, tiles, w: int, h: int,
                     grid: int) -> np.ndarray:
    """Mask: is each box's CENTRE inside one of the selected tiles?

    The centre is used for the same reason the density map uses it: a box
    that straddles a tile boundary belongs to every tile it touches, which
    would make every tile look dense.
    """
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    th, tw = h / grid, w / grid
    out = np.zeros((cx.shape[0],), dtype=bool)
    for (r, c) in tiles:
        out |= ((cx >= c * tw) & (cx < (c + 1) * tw)
                & (cy >= r * th) & (cy < (r + 1) * th))
    return out


def letterbox_scale(size: int, w: int, h: int) -> float:
    """The scale factor a letterbox to ``size`` applies to THIS image.

    Ultralytics' letterbox scales by ``min(size/h, size/w)`` and pads, so
    the factor is ``size / max(w, h)``.  It is a property of the image's
    OWN dimensions - a fixed native width mis-states it for every image
    that is not that width, and VisDrone's images are not all the same
    width.
    """
    return size / float(max(w, h))


def scales_for(w: int, h: int, cfg: dict) -> dict:
    """The scales at which one configuration serves the objects.

    * ``global`` - the natural-size factor of the global pass's pixels;
    * ``tile``   - the natural-size factor of the tile pass's pixels
      (the tile is ``1/grid`` of the image, blown up to ``tile_size``);
    * ``train``  - the natural-size factor the checkpoint was TRAINED at,
      i.e. the 672-px letterbox of THIS image.

    The comparison that decides whether a tile pass can add anything is
    ``tile`` vs ``global``: if the tile serves the objects at the same
    scale as the global pass, it shows the same pixels and a gain is
    arithmetically impossible.  The comparison against ``train`` says
    whether the tile pass is in a regime the checkpoint knows.
    """
    g = letterbox_scale(cfg["global_size"], w, h) if cfg.get("global_size") \
        else 0.0
    t = 0.0
    if cfg.get("tile_size") and cfg.get("grid"):
        # The tile is 1/grid of the image in each dimension, so it is
        # resized to ``tile_size`` by a factor ``tile_size * grid`` of its
        # own size - applied to the whole image, that is
        # ``tile_size * grid / max(w, h)``.
        t = cfg["tile_size"] * cfg["grid"] / float(max(w, h))
    tr = letterbox_scale(TRAIN_SIZE, w, h)
    return {"global": g, "tile": t, "train": tr,
            "tile_over_global": (t / g) if g > 0 else 0.0,
            "tile_over_train": (t / tr) if tr > 0 else 0.0}


# ------------------------------------------------------------------ #
# the per-image measurement
# ------------------------------------------------------------------ #
def measure_image(model, img, lab_file, cfg, device, conf, iou, max_det):
    """Run every arm of one configuration on one image.

    Returns a dict with, for each arm, the arrays the metric needs
    (``tp``, ``conf``, ``pred_cls``, ``target_cls``) restricted to the
    objects that lie inside the selected tiles, plus the tiles and the
    cost bookkeeping.
    """
    import cv2

    h, w = img.shape[:2]
    grid = cfg.get("grid", 0) or 0
    gt_cls, gt_boxes = load_gt(lab_file, w, h)

    gd = detect(model, img, cfg["global_size"], device, conf, iou, max_det)

    tile_dets: list[torch.Tensor] = []
    tiles: list[tuple[int, int]] = []
    if cfg.get("tile_size") and grid:
        scores = density_from(gd, w, h, grid)
        tiles = select_tiles("density", scores, grid, cfg.get("k", 1), w, h)
        th, tw = h / grid, w / grid
        for (r, c) in tiles:
            y1, y2 = int(r * th), int((r + 1) * th)
            x1, x2 = int(c * tw), int((c + 1) * tw)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            d = detect(model, crop, cfg["tile_size"], device, conf, iou,
                       max_det)
            if d.shape[0]:
                d[:, [0, 2]] += x1
                d[:, [1, 3]] += y1
                d[:, [0, 2]] = d[:, [0, 2]].clamp(0, w)
                d[:, [1, 3]] = d[:, [1, 3]].clamp(0, h)
                tile_dets.append(d)

    td = (torch.cat(tile_dets, 0) if tile_dets
          else torch.zeros((0, 6), device=device))

    # The global boxes whose centre is inside a selected tile.
    gd_np = gd.cpu().numpy()
    gd_mask = centers_in_tiles(gd_np[:, :4], tiles, w, h, grid) if grid \
        else np.zeros((gd_np.shape[0],), dtype=bool)
    gd_out = gd[torch.from_numpy(~gd_mask).to(gd.device)] if gd.shape[0] \
        else gd

    merged_nms = merge([gd, td], iou, max_det, model.nc)
    merged_replace = merge([gd_out, td], iou, max_det, model.nc)

    # The ground truth restricted to the selected tiles.
    if grid:
        gt_mask = centers_in_tiles(gt_boxes, tiles, w, h, grid)
    else:
        gt_mask = np.ones((gt_boxes.shape[0],), dtype=bool)
    gt_cls_t = gt_cls[gt_mask]
    gt_boxes_t = gt_boxes[gt_mask]

    out: dict = {"tiles": tiles, "scales": scales_for(w, h, cfg),
                 "arms": {}}
    for arm, dets in (("global", gd), ("merged_nms", merged_nms),
                      ("merged_replace", merged_replace)):
        d = dets.cpu().numpy()
        if grid and d.shape[0]:
            keep = centers_in_tiles(d[:, :4], tiles, w, h, grid)
            d = d[keep]
        if d.shape[0] == 0:
            out["arms"][arm] = {
                "tp": np.zeros((0, len(IOUV)), dtype=bool),
                "conf": np.zeros((0,), dtype=np.float32),
                "pred_cls": np.zeros((0,), dtype=np.int64),
            }
        else:
            pred_cls = d[:, 5].astype(np.int64)
            iou_m = _box_iou(gt_boxes_t, d[:, :4])
            out["arms"][arm] = {
                "tp": match_predictions(pred_cls, gt_cls_t, iou_m),
                "conf": d[:, 4].astype(np.float32),
                "pred_cls": pred_cls,
            }
        out["arms"][arm]["target_cls"] = gt_cls_t
    return out


def _box_iou(gt: np.ndarray, pred: np.ndarray) -> torch.Tensor:
    """Class-agnostic IoU matrix between ground-truth and predicted boxes."""
    from ultralytics.utils.metrics import box_iou

    if gt.shape[0] == 0 or pred.shape[0] == 0:
        return torch.zeros((gt.shape[0], pred.shape[0]), dtype=torch.float32)
    return box_iou(torch.from_numpy(gt), torch.from_numpy(pred)).cpu()


# ------------------------------------------------------------------ #
# pooling, the metric, the bootstrap
# ------------------------------------------------------------------ #
def pool(records: list[dict], arm: str, idx: list[int]) -> tuple:
    """Concatenate the per-image arrays of one arm over a set of images."""
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = records[i]["arms"][arm]
        tps.append(a["tp"])
        cfs.append(a["conf"])
        pcs.append(a["pred_cls"])
        tcs.append(a["target_cls"])
    if not tps:
        return (np.zeros((0, len(IOUV)), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64))
    return (np.concatenate(tps, 0), np.concatenate(cfs, 0),
            np.concatenate(pcs, 0), np.concatenate(tcs, 0))


def ap_of(records: list[dict], arm: str, idx: list[int]) -> float:
    """mAP50-95 of one arm over a set of images, in AP."""
    tp, cf, pc, tc = pool(records, arm, idx)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def bootstrap_diff(records: list[dict], arm: str, idx: list[int],
                   n_boot: int, seed: int = 0) -> dict:
    """Paired bootstrap over IMAGES of (arm - global).

    The images are resampled with replacement, both arms are recomputed on
    the SAME resample, and the difference is recorded - so the interval
    accounts for the correlation between the arms, which an unpaired
    interval would not.
    """
    if len(idx) < 5:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.RandomState(seed)
    idx = list(idx)
    diffs = np.zeros((n_boot,), dtype=np.float64)
    n = len(idx)
    for b in range(n_boot):
        sample = [idx[j] for j in rng.randint(0, n, size=n)]
        a = ap_of(records, arm, sample)
        g = ap_of(records, "global", sample)
        diffs[b] = a - g
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi),
            "mean": float(diffs.mean()), "n": n_boot}


# ------------------------------------------------------------------ #
# the driver
# ------------------------------------------------------------------ #
def split_halves(names: list[str]) -> tuple[list[int], list[int]]:
    """Deterministic A/B split of the validation images.

    The split is by the sorted image order, alternating - so it is
    reproducible, independent of the file system's order, and balanced.
    """
    a = [i for i in range(len(names)) if i % 2 == 0]
    b = [i for i in range(len(names)) if i % 2 == 1]
    return a, b


def cost_of(cpu_model, cfg: dict) -> float:
    """The TOTAL cost of a configuration: global pass + every tile pass."""
    from ofsw.flops import gflops_or_raise

    g = 0.0
    if cfg.get("global_size"):
        g += gflops_or_raise(cpu_model, cfg["global_size"])
    if cfg.get("tile_size") and cfg.get("k"):
        g += cfg["k"] * gflops_or_raise(cpu_model, cfg["tile_size"])
    return round(g, 2)


def run_checkpoint(run: str, device, img_dir: Path, lab_dir: Path,
                   args) -> dict:
    """Run every configuration of one checkpoint and evaluate the gate."""
    from ultralytics.nn.tasks import attempt_load_one_weight

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    cpu_model = copy.deepcopy(model).cpu()

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    imgs = sorted(img_dir.glob("*.jpg"))
    if args.limit:
        imgs = imgs[: args.limit]
    names = [p.stem for p in imgs]
    idx_a, idx_b = split_halves(names)

    # The cost of every configuration.  The SCALE admissibility is NOT
    # decided here: it depends on each image's own dimensions, so it is
    # settled from the measured per-image scales after the run.
    costs: dict[str, float] = {}
    admiss: dict[str, dict] = {}
    for name, cfg in CONFIGS.items():
        c = cost_of(cpu_model, cfg)
        costs[name] = c
        admiss[name] = {
            "gflops": c,
            "relative_cost": round(c / BUDGET_GFLOPS, 4),
            "within_budget": abs(c - BUDGET_GFLOPS) / BUDGET_GFLOPS
            <= COST_TOLERANCE,
        }

    # The per-image records, per configuration.
    records: dict[str, list[dict]] = {n: [] for n in CONFIGS}
    t0 = time.time()
    for i, ip in enumerate(imgs):
        import cv2

        img = cv2.imread(str(ip))
        if img is None:
            continue
        lf = lab_dir / (ip.stem + ".txt")
        for name, cfg in CONFIGS.items():
            records[name].append(measure_image(model, img, lf, cfg, device,
                                               conf, iou, max_det))
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"[r0] {run}: {i+1}/{len(imgs)} images "
                  f"({el:.0f}s, {el/(i+1):.2f}s/img)", flush=True)

    # The per-configuration results.
    out: dict = {"run": run, "images": len(imgs), "half_a": len(idx_a),
                 "half_b": len(idx_b), "configs": {}}
    for name in CONFIGS:
        recs = records[name]
        if not recs:
            continue
        # The scale summary, from the images' OWN dimensions.  A
        # configuration is INFORMATIVE when the tile pass serves the
        # objects at a strictly larger natural-size scale than the global
        # pass does - otherwise the tile shows the same pixels and a gain
        # is arithmetically impossible.  The fraction of images that
        # satisfy this is reported, because a configuration can be
        # informative on some images and not on others.
        ts = [r["scales"]["tile"] for r in recs if r["scales"]["tile"] > 0]
        gs = [r["scales"]["global"] for r in recs if r["scales"]["global"] > 0]
        trs = [r["scales"]["train"] for r in recs if r["scales"]["train"] > 0]
        ratio = [r["scales"]["tile_over_global"] for r in recs
                 if r["scales"]["global"] > 0 and r["scales"]["tile"] > 0]
        if ts:
            # A configuration is informative when the tile pass serves
            # the objects at a strictly larger natural-size scale than
            # the global pass - otherwise the tile shows the same pixels
            # and a gain is arithmetically impossible.  It must ALSO be
            # above the absolute floor (0.40 of the natural size), which
            # is the scale the checkpoints were trained at (0.35) plus a
            # margin: below that the tile pass is not merely equal to the
            # global pass but strictly worse than the training scale.
            frac_above = float(np.mean([1.0 if x > 1.0 else 0.0
                                         for x in ratio]))
            frac_floor = float(np.mean([1.0 if x >= MIN_ABS_SCALE else 0.0
                                        for x in ts]))
            admiss[name].update({
                "tile_scale_mean": round(float(np.mean(ts)), 4),
                "tile_scale_min": round(float(np.min(ts)), 4),
                "tile_scale_max": round(float(np.max(ts)), 4),
                "global_scale_mean": round(float(np.mean(gs)), 4),
                "train_scale_mean": round(float(np.mean(trs)), 4),
                "tile_over_global_mean": round(float(np.mean(ratio)), 4),
                "fraction_above_global": round(frac_above, 4),
                "fraction_above_abs_floor": round(frac_floor, 4),
                "informative": bool(frac_above > 0.5 and frac_floor > 0.5),
            })
        else:
            admiss[name].update({"informative": False,
                                 "tile_over_global_mean": 1.0,
                                 "fraction_above_global": 0.0})
        res: dict = {"cost": admiss[name]}
        for half, idx in (("A", idx_a), ("B", idx_b)):
            aps = {arm: ap_of(recs, arm, idx) for arm in ARMS}
            res[f"half_{half}"] = {
                "ap": {arm: round(v, 4) for arm, v in aps.items()},
                "gain_nms": round(aps["merged_nms"] - aps["global"], 4),
                "gain_replace": round(aps["merged_replace"] - aps["global"], 4),
            }
        out["configs"][name] = res

    # The selection: the admissible configuration with the best gain on
    # HALF A, by the primary merge (``merged_replace`` - the tile pass is
    # authoritative where it ran).
    eligible = [n for n in CONFIGS
                if admiss[n]["within_budget"] and admiss[n]["informative"]]
    selected = None
    if eligible:
        selected = max(eligible,
                       key=lambda n: out["configs"][n]["half_A"]["gain_replace"])

    # The bootstrap on the selected configuration, on both halves.
    if selected:
        recs = records[selected]
        ci_a = bootstrap_diff(recs, "merged_replace", idx_a,
                              args.bootstrap, seed=1)
        ci_b = bootstrap_diff(recs, "merged_replace", idx_b,
                              args.bootstrap, seed=2)
        out["selected"] = selected
        out["bootstrap"] = {"half_A": ci_a, "half_B": ci_b}
        ga = out["configs"][selected]["half_A"]["gain_replace"]
        gb = out["configs"][selected]["half_B"]["gain_replace"]
        out["gate"] = {
            "gain_a": ga,
            "gain_b": gb,
            "gain_a_ok": ga >= GAIN_A,
            "gain_b_ok": gb >= GAIN_B,
            "ci_b_above_zero": bool(ci_b["lo"] > 0),
            "ci_a_above_zero": bool(ci_a["lo"] > 0),
            "pass": bool(ga >= GAIN_A and gb >= GAIN_B and ci_b["lo"] > 0),
        }
        # A second, final bootstrap with more resamples on half B, which
        # is the number the gate is read from.
        if args.final_bootstrap > args.bootstrap:
            out["bootstrap_final_B"] = bootstrap_diff(
                recs, "merged_replace", idx_b, args.final_bootstrap, seed=3)

    print(f"[r0] {run}: selected={out.get('selected')} "
          f"gainA={out.get('gate', {}).get('gain_a')} "
          f"gainB={out.get('gate', {}).get('gain_b')} "
          f"pass={out.get('gate', {}).get('pass')}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=list(CHECKPOINTS))
    ap.add_argument("--device", default="2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    ap.add_argument("--final-bootstrap", type=int, default=BOOTSTRAP_FINAL)
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_r0.json"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    base = ROOT / "datasets" / "visdrone_yolo12"
    img_dir = base / "images" / "val"
    lab_dir = base / "labels" / "val"

    out: dict = {"budget_gflops": BUDGET_GFLOPS,
                 "cost_tolerance": COST_TOLERANCE,
                 "min_abs_scale": MIN_ABS_SCALE,
                 "gate": {"gain_a": GAIN_A, "gain_b": GAIN_B,
                          "ci_above_zero": True},
                 "checkpoints": {}}
    for run in args.runs:
        print(f"[r0] === {run} ===", flush=True)
        out["checkpoints"][run] = run_checkpoint(run, device, img_dir,
                                                 lab_dir, args)

    # The R0 gate is applied across the checkpoints: it passes when at
    # least two of the three checkpoints pass it.
    passed = [r for r, v in out["checkpoints"].items()
              if v.get("gate", {}).get("pass")]
    out["checkpoints_passing"] = passed
    out["r0_pass"] = len(passed) >= 2

    try:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[r0] wrote {args.out}")
    except OSError as e:
        print(f"[r0] could not write {args.out}: {e}")

    print()
    print("[r0] === R0 summary ===")
    for run, v in out["checkpoints"].items():
        g = v.get("gate", {})
        print(f"  {run:<16} sel={str(v.get('selected')):<18} "
              f"gainA={g.get('gain_a')} gainB={g.get('gain_b')} "
              f"pass={g.get('pass')}")
    print(f"  R0 PASS = {out['r0_pass']} "
          f"({len(passed)}/{len(out['checkpoints'])} checkpoints)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
