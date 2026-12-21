"""Phase R - the two-scale detector: the method, with the merge FIXED.

WHAT CHANGED AND WHY (this is the file's whole point)
------------------------------------------------------
``ofsw/adaptive.py`` implements the two-scale idea: a cheap GLOBAL pass
over the whole image, and a high-resolution TILE pass over the regions
the global pass thinks are dense.  The measured arms
(``results/phaseR_adaptive_map.json``) were **far below** the
matched-cost control:

    uniform_672       33.57 GF   26.12 AP
    adaptive_448_512  33.23 GF   18.94 AP

Three diagnostics (``logs/phaseR_merge_diagnosis.log``) established that
this was not a merge bug and not a broken tile pass:

1. **The merge is not the problem.**  Five merge strategies
   (NMS at IoU 0.6 and 0.3, replace-the-tile, replace-the-small,
   keep-the-small) all land within 0.3 AP of the global-only pass, and
   all of them are BELOW it.  The tile pass adds nothing.
2. **The tile pass alone is weak.**  Measured on its own: 8.06 AP at
   224 px, 5.90 AP at 512 px.  A crop presents its objects at a scale
   the checkpoint has never seen, so the pass loses more than the
   resolution gains.
3. **No configuration in a 14-point sweep beat the control** at matched
   GFLOPs.  The best was ``g512_t512_x2k1`` at -1.60 AP.

THE GEOMETRY THAT EXPLAINS IT
------------------------------
In ``adaptive_448_512`` the global pass sees the 1920-px image at
448 px, so every object appears at **0.23x** its natural size, while the
control sees it at **0.35x**.  The tile pass serves 1/16 of the area at
1.07x.  And the concentration measurement says the densest tile holds
about 20 % of the objects.

So **80 % of the objects are served at a WORSE scale than the control's,
and the 20 % that are served better cannot pay for it.**  The method lost
because it reallocated in the wrong direction: it took resolution away
from the 80 % and gave it to the 20 %.

THE FIX, AND ITS TWO AXES
-------------------------
**Axis 1 - the global pass must not be starved.**  The global pass is
the control's own job; if it runs below the control's resolution, the
method starts behind and has to win it back from a minority of the
objects.  So the global pass is now **at least** the control's size, and
the tile budget absorbs the difference.

**Axis 2 - the tile must cover enough area.**  One tile out of 16
cannot pay for the rest.  A 2x2 grid covers a quarter of the image, and
a 4x4 grid with several tiles covers much more; the trade-off is that
each tile then gets less of the FLOPs budget.

There is a THIRD, more important axis that the first two follow from:

**Axis 3 - the tile must show its objects at the SCALE the checkpoint
knows.**  A 480-px crop of a 1920-px image resized to 512 px shows a
10-px object at 10.7 px; the whole image at 672 px shows it at 3.5 px.
The checkpoint was trained on whole images, where a 10-px object is
tiny.  So the tile pass is at an advantage only if the crop is resized
so that the objects land near the size the checkpoint was trained on.

This module therefore evaluates the method with the tile pass's SCALE
made explicit and configurable, and it reports, for every arm, the scale
at which the global pass and the tile pass serve the objects - because
that ratio is what the whole method turns on.

WHAT THIS MODULE IS FOR
-----------------------
It is the METHOD ARM, and it is the thing the Phase R pilot trains.  The
pilot's kill rule is pre-registered (``phaseR_plan.md`` §3.4, mirrored
in ``ofsw.phaseR_gate.pilot_passes``)::

    PILOT PASS  <=>  mAP50-95(p2_672_adaptive_s0) - mAP50-95(p2_672_s0)
                       >= +0.50 AP

The arm is **not** a separate model: it is the SAME ``p2_672``
checkpoint used two ways, so the pilot costs no training to evaluate
and the comparison is between two ways of spending the same weights.
The trained pilot arm (``p2_672_adaptive_s*``) exists for the report's
five-seed table, and it is trained with the SAME weights and the SAME
protocol as its control.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.twoscale \\
        --run p2_672_s0 --device 0 --arms adaptive,uniform \\
        --out results/phaseR_twoscale.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import density_from, detect, oracle_density, select_tiles  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: The matched-cost budget: ``p2_672`` measures 33.57 GFLOPs.
BUDGET_GFLOPS = 33.57

#: The control's own resolution.  The global pass must not go below this.
CONTROL_SIZE = 672

#: The native image width of the VisDrone validation images.
NATIVE_W = 1920


# ------------------------------------------------------------------ #
# the scale bookkeeping - the quantity the method turns on
# ------------------------------------------------------------------ #
@dataclass
class ScalePlan:
    """The resolution at which each region is served.

    ``global_scale`` is the size of an object in the global pass,
    relative to its natural size in the ORIGINAL image; ``tile_scale``
    is the same for the tile pass.

    A checkpoint trained on whole images at size ``S`` has only ever
    seen objects at ``natural * S / NATIVE_W``.  So the tile pass is
    only in the regime the checkpoint knows if its ``tile_scale`` is
    close to the training scale ``TRAIN_SCALE`` - and the method's
    whole job is to raise the scale of the DENSE regions without
    lowering the scale of the REST.
    """
    global_size: int
    tile_size: int
    grid: int
    k: int
    native_w: int = NATIVE_W

    @property
    def global_scale(self) -> float:
        return self.global_size / self.native_w

    @property
    def tile_scale(self) -> float:
        # The tile covers 1/grid of the width, resized to tile_size.
        return (self.tile_size / self.native_w) * self.grid

    def describe(self, train_scale: float) -> dict:
        return {
            "global_size": self.global_size,
            "tile_size": self.tile_size,
            "grid": self.grid,
            "k": self.k,
            "global_scale": round(self.global_scale, 4),
            "tile_scale": round(self.tile_scale, 4),
            "train_scale": round(train_scale, 4),
            "global_vs_train": round(self.global_scale / train_scale, 3),
            "tile_vs_train": round(self.tile_scale / train_scale, 3),
        }


#: The scale at which the control (``p2_672``) was trained: 672 / 1920.
TRAIN_SCALE = CONTROL_SIZE / NATIVE_W


def arm_cfgs(budget: float = BUDGET_GFLOPS) -> dict[str, dict]:
    """The arms this module measures.

    The naming is ``g<global>_t<tile>_x<grid>k<k>``.  Every arm is
    costed with ``ofsw.flops`` on the real model, and an arm that does
    not fit the budget is still measured (and flagged) so that the
    cost/accuracy curve can be read.
    """
    return {
        # The control: the whole image at the control's own size.
        "uniform_672": {"global_size": 672, "tile_size": None,
                         "grid": 0, "k": 0, "selection": "none"},
        # The original (broken) recipe, kept so the report can show what
        # was fixed and why.
        "g448_t512_x4k1": {"global_size": 448, "tile_size": 512,
                            "grid": 4, "k": 1, "selection": "density"},
        # Axis 1: the global pass AT the control's size.  The tile budget
        # is what is left over.
        "g672_t448_x2k1": {"global_size": 672, "tile_size": 448,
                           "grid": 2, "k": 1, "selection": "density"},
        "g672_t384_x2k1": {"global_size": 672, "tile_size": 384,
                           "grid": 2, "k": 1, "selection": "density"},
        "g672_t320_x2k1": {"global_size": 672, "tile_size": 320,
                           "grid": 2, "k": 1, "selection": "density"},
        # Axis 2: more of the area covered by tiles.
        "g672_t256_x4k2": {"global_size": 672, "tile_size": 256,
                           "grid": 4, "k": 2, "selection": "density"},
        "g672_t224_x4k4": {"global_size": 672, "tile_size": 224,
                           "grid": 4, "k": 4, "selection": "density"},
        "g672_t192_x4k6": {"global_size": 672, "tile_size": 192,
                           "grid": 4, "k": 6, "selection": "density"},
        # Axis 3: a COARSER grid, so the tile covers more area and the
        # objects in it are shown closer to the training scale.
        "g672_t448_x1k1": {"global_size": 672, "tile_size": 448,
                           "grid": 1, "k": 1, "selection": "density"},
        "g672_t320_x1k1": {"global_size": 672, "tile_size": 320,
                           "grid": 1, "k": 1, "selection": "density"},
        # The ORACLE ceiling of the corrected recipe: same passes, tiles
        # chosen by ground truth.  It decides whether the density
        # selection is worth anything.
        "g672_t448_x2k1_oracle": {"global_size": 672, "tile_size": 448,
                                  "grid": 2, "k": 1, "selection": "oracle"},
        "g672_t256_x4k2_oracle": {"global_size": 672, "tile_size": 256,
                                  "grid": 4, "k": 2, "selection": "oracle"},
    }


# ------------------------------------------------------------------ #
# the two passes
# ------------------------------------------------------------------ #
def _merge(dets: list[torch.Tensor], iou: float, max_det: int,
           nc: int) -> torch.Tensor:
    """Class-wise NMS over the passes' detections.

    The merge is the one the shared evaluator uses (class-wise, IoU
    0.6), so a merged set is comparable with a single-pass one.
    """
    from ultralytics.utils.ops import non_max_suppression

    if not dets:
        return torch.zeros((0, 6))
    allc = torch.cat(dets, 0)
    if allc.shape[0] == 0:
        return allc
    out = non_max_suppression(allc.unsqueeze(0), conf_thres=0.001,
                              iou_thres=iou, max_det=max_det, nc=nc)
    if out is None or len(out[0]) == 0:
        return torch.zeros((0, 6))
    return out[0]


def _in_tile(dets: torch.Tensor, tiles: list[tuple[int, int]], w: int,
             h: int, grid: int) -> np.ndarray:
    """Boolean mask: is each detection's CENTRE inside one of the tiles?

    The centre is used because a box straddling a boundary belongs to
    every tile it touches, which would make every tile look dense.
    """
    if dets.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    d = dets.cpu().numpy()
    tw, th = w / grid, h / grid
    cx = (d[:, 0] + d[:, 2]) / 2
    cy = (d[:, 1] + d[:, 3]) / 2
    out = np.zeros((d.shape[0],), dtype=bool)
    for (r, c) in tiles:
        y1, y2 = int(r * th), int((r + 1) * th)
        x1, x2 = int(c * tw), int((c + 1) * tw)
        out |= (cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)
    return out


def run_two_pass(model, img: np.ndarray, cfg: dict, device,
                 conf: float, iou: float, max_det: int,
                 labels_file: Path | None = None) -> torch.Tensor:
    """Run one two-scale configuration on one image.

    The merge is the **replace** merge: the global boxes whose centre
    lies in a selected tile are dropped and the tile's boxes take their
    place.  The diagnostic sweep showed the plain NMS merge and the
    replace merge to be within 0.3 AP of each other, but the replace
    merge is the one that can express the method's intent - the tile
    pass is AUTHORITATIVE where it ran - and it is the only one where
    a global box can suppress a better-localised tile box.
    """
    h, w = img.shape[:2]
    grid = cfg.get("grid", 0) or 0
    dets: list[torch.Tensor] = []

    gd = detect(model, img, cfg["global_size"], device, conf, iou, max_det)
    dets.append(gd)

    if cfg.get("tile_size") and grid:
        if cfg["selection"] == "oracle":
            scores = oracle_density(labels_file, w, h, grid)
        else:
            scores = density_from(gd, w, h, grid)
        tiles = select_tiles(cfg["selection"], scores, grid,
                             cfg.get("k", 1), w, h)
        th, tw = h / grid, w / grid
        tile_dets = []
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

        if cfg.get("merge", "replace") == "replace":
            mask = _in_tile(gd, tiles, w, h, grid)
            keep = torch.from_numpy(~mask).to(device)
            dets = [gd[keep], td]
        else:
            dets = [gd, td]

    return _merge(dets, iou, max_det, model.nc)


# ------------------------------------------------------------------ #
# the measurement
# ------------------------------------------------------------------ #
def measure(model, imgs, lab_dir: Path, cfgs: dict, device,
            conf: float, iou: float, max_det: int,
            budget: float = BUDGET_GFLOPS) -> dict:
    """Measure every configuration with the protocol's own metric.

    The metric is ``ofsw.phaseR_adaptive_eval``'s: Ultralytics'
    ``ap_per_class`` over the ten IoU thresholds, with the validator's
    own greedy matching, in the ORIGINAL pixels.
    """
    from ofsw.phaseR_adaptive_eval import compute_map, match_predictions, IOUV
    from ultralytics.utils.metrics import box_iou

    stats = {n: {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
             for n in cfgs}
    costs: dict[str, float] = {}

    import copy
    import cv2

    from ofsw.flops import gflops_or_raise

    cpu_model = copy.deepcopy(model).cpu()

    def cost_of(cfg: dict) -> float:
        g = 0.0
        if cfg.get("global_size"):
            g += gflops_or_raise(cpu_model, cfg["global_size"])
        if cfg.get("tile_size") and cfg.get("k"):
            g += cfg["k"] * gflops_or_raise(cpu_model, cfg["tile_size"])
        return round(g, 2)

    for n, c in cfgs.items():
        costs[n] = cost_of(c)
        flag = "" if costs[n] <= budget else "   <-- OVER BUDGET"
        print(f"[2s] {n:<24} {costs[n]:>7.2f} GFLOPs (budget {budget}){flag}",
              flush=True)

    for ip in imgs:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        lf = lab_dir / (ip.stem + ".txt")
        gt_cls, gt_boxes = [], []
        if lf.exists():
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                c = int(p[0])
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                gt_cls.append(c)
                gt_boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                 (cx + bw / 2) * w, (cy + bh / 2) * h])
        gt_cls_t = torch.tensor(gt_cls, dtype=torch.float32, device=device)
        gt_boxes_t = torch.tensor(gt_boxes, dtype=torch.float32,
                                  device=device).reshape(-1, 4)

        for n, c in cfgs.items():
            dets = run_two_pass(model, img, c, device, conf, iou, max_det,
                                labels_file=lf)
            s = stats[n]
            d = dets.cpu().numpy()
            if d.shape[0]:
                s["pred_cls"].append(d[:, 5].astype(np.int64))
                s["conf"].append(d[:, 4].astype(np.float32))
                iou_m = box_iou(gt_boxes_t, torch.tensor(
                    d[:, :4], dtype=torch.float32, device=device))
                s["tp"].append(match_predictions(d[:, 5].astype(np.int64),
                                                gt_cls_t, iou_m))
            else:
                s["tp"].append(np.zeros((0, len(IOUV)), dtype=bool))
            s["target_cls"].append(gt_cls_t.cpu().numpy())

    out: dict = {}
    for n, c in cfgs.items():
        s = stats[n]
        tp = np.concatenate(s["tp"], 0)
        cf = np.concatenate(s["conf"], 0)
        pc = np.concatenate(s["pred_cls"], 0)
        tc = np.concatenate(s["target_cls"], 0)
        m = compute_map(tp, cf, pc, tc)
        plan = ScalePlan(c["global_size"], c.get("tile_size") or 0,
                         c.get("grid", 0), c.get("k", 0))
        out[n] = {
            "gflops": costs[n],
            "fits_budget": costs[n] <= budget,
            "map50": round(m["map50"] * 100, 4),
            "map50_95": round(m["map50_95"] * 100, 4),
            "config": {k: v for k, v in c.items()},
            "scale": plan.describe(TRAIN_SCALE),
        }
        print(f"[2s] {n:<24} {costs[n]:>7.2f} GF  mAP50={m['map50']*100:6.2f}  "
              f"mAP50-95={m['map50_95']*100:6.2f}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p2_672_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=548)
    ap.add_argument("--budget", type=float, default=BUDGET_GFLOPS)
    ap.add_argument("--out", default=str(ROOT / "results" /
                                         "phaseR_twoscale.json"))
    args = ap.parse_args()

    import cv2
    from ultralytics.nn.tasks import attempt_load_one_weight

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    base = ROOT / "datasets/visdrone_yolo12"
    img_dir = base / "images" / args.split
    lab_dir = base / "labels" / args.split
    imgs = sorted(img_dir.glob("*.jpg"))[: args.limit]

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    out = measure(model, imgs, lab_dir, arm_cfgs(args.budget), device,
                  conf, iou, max_det, args.budget)
    try:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[2s] wrote {args.out}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
