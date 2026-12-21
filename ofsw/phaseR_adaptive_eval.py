"""The Phase R adaptive arms, measured with the protocol's OWN metric.

WHY THIS FILE EXISTS (and why ``ofsw/adaptive.py`` was not enough)
------------------------------------------------------------------
``ofsw/adaptive.py`` measured the arms with a **greedy AP50 / F1 proxy**
it computed itself: a single-IoU-threshold greedy match.  That is NOT the
metric the protocol uses.  The protocol's metric is **mAP50-95**,
computed by Ultralytics' ``ap_per_class`` over ten IoU thresholds
(0.50:0.05:0.95) from a full precision-recall curve.

That difference is not cosmetic.  The whole hypothesis behind the
adaptive route is that the high-resolution pass buys **localisation
precision** on tiny objects - which is exactly what the extra IoU
thresholds measure and what a single-threshold F1 cannot see.  A proxy
that cannot see the effect the method is designed to produce is not a
valid instrument for the kill rule, so the arms are re-measured here with
the real metric before any decision is taken.

WHAT IS REUSED AND WHAT IS NOT
-------------------------------
* The DETECTION path is reused unchanged from ``ofsw.adaptive``
  (``run_arm``, ``detect``, ``merge``, ``letterbox``, ``density_from``,
  ``select_tiles``, ``oracle_density``) - so the arms measured here are
  the same arms, with the same NMS settings (conf 0.001, iou 0.6,
  max_det 300), and the same letterbox.
* The METRIC is recomputed here, using Ultralytics' own
  ``ap_per_class`` and the validator's own greedy matching
  (``BaseValidator.match_predictions``), so the number is the same
  number the study's evaluator produces.

WHY MATCHING IS DONE IN ORIGINAL PIXELS
----------------------------------------
Ultralytics' validator letterboxes the image and matches in the
letterboxed frame.  Here the boxes are mapped back to the original
frame and matched there.  A letterbox is a UNIFORM scale plus padding,
and IoU is invariant to a uniform scale, so the two frames give the
same IoUs and therefore the same AP.  What does change is the
DETECTION side: the detector sees the letterboxed image, exactly as it
does in the validator.

THE ARMS
--------
``uniform_*``  the whole image at one resolution - the matched-cost
               control at 672 px is ``uniform_672``.
``adaptive``   a global pass plus the k densest tiles, chosen by the
               global pass's OWN detections.
``oracle``     the same, with the tiles chosen by GROUND TRUTH - the
               ceiling no real method can reach.
``fixed_*``    the non-adaptive controls: the same two passes, with the
               tiles chosen by a fixed rule.
``tiling``     the uniform-slicing control: EVERY tile at the tile
               size, at the cost the theorem in
               ``phaseR_measurements.md`` section 3 predicts.

Usage::

    python3 -m ofsw.phaseR_adaptive_eval --run p2_672_s0 --device 0 \
        --out results/phaseR_adaptive_map.json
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import (ARMS, DEFAULT_CONFIG, detect, density_from,  # noqa: E402
                           merge, oracle_density, select_tiles)
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: The IoU thresholds the protocol's metric uses: 0.50 to 0.95 in steps
#: of 0.05.  These are Ultralytics' ``self.iouv``, and they are the
#: definition of mAP50-95 - a metric with a different threshold set is
#: a different metric.
IOUV = np.linspace(0.5, 0.95, 10)

#: The class names of the VisDrone dataset, for the per-class AP table.
VISDRONE_NAMES = {
    0: "pedestrian", 1: "people", 2: "bicycle", 3: "car", 4: "van",
    5: "truck", 6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor",
}


# ------------------------------------------------------------------ #
# the metric
# ------------------------------------------------------------------ #
def match_predictions(pred_classes: np.ndarray, true_classes: np.ndarray,
                      iou, iouv: np.ndarray = IOUV) -> np.ndarray:
    """Greedy IoU matching, identical to ``BaseValidator.match_predictions``.

    Copied rather than imported because the validator's copy is a
    method that needs a validator instance, and because the copy is the
    thing being audited: if the protocol's matcher ever changes, this
    function has to change with it, and a copy that is visibly next to
    the metric it feeds is easier to keep in step than a call through
    two layers of the library.
    """
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0])).astype(bool)
    if pred_classes.shape[0] == 0 or true_classes.shape[0] == 0:
        return correct
    iou = iou.cpu().numpy() if torch.is_tensor(iou) else np.asarray(iou)
    true_classes = (true_classes.cpu().numpy() if torch.is_tensor(true_classes)
                    else np.asarray(true_classes))
    pred_classes = (pred_classes.cpu().numpy() if torch.is_tensor(pred_classes)
                    else np.asarray(pred_classes))
    correct_class = (true_classes[:, None] == pred_classes[None, :])
    iou = iou * correct_class
    for i, threshold in enumerate(iouv.tolist()):
        matches = np.nonzero(iou >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def compute_map(tp: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray,
                target_cls: np.ndarray, names: dict | None = None):
    """mAP50-95 and mAP50 from the accumulated per-image statistics.

    ``ap_per_class`` is Ultralytics' own function - the same one the
    study's evaluator calls - so the number produced here is the same
    kind of number ``results/eval/*.json`` holds.
    """
    from ultralytics.utils.metrics import ap_per_class

    if names is None:
        names = VISDRONE_NAMES
    if tp.shape[0] == 0 or len(target_cls) == 0:
        return {"map50": 0.0, "map50_95": 0.0, "per_class": []}
    # ``ap_per_class`` in the pinned Ultralytics 8.3.100 build reuses ``i``
    # for both the confidence-sort permutation and the per-class mask. That
    # only aliases safely when class IDs are 0..nc-1. DOTA's COCO-derived
    # IDs (2,4,7,8) have masks longer than some detection arrays and can
    # trigger an IndexError. Remap the class IDs bijectively to 0..nc-1 for
    # the metric call, then map the reported classes back to the caller's
    # namespace. The AP computation itself is unchanged.
    unique_in = np.unique(np.asarray(target_cls))
    remap = {int(c): j for j, c in enumerate(unique_in)}
    inverse = {j: int(c) for c, j in remap.items()}
    pc_m = np.full(np.asarray(pred_cls).shape, len(unique_in), dtype=np.int64)
    for c, j in remap.items():
        pc_m[np.asarray(pred_cls) == c] = j
    tc_m = np.asarray([remap[int(c)] for c in target_cls], dtype=np.int64)
    names_m = {j: names.get(inverse[j], str(inverse[j])) for j in inverse}

    res = ap_per_class(tp, conf, pc_m, tc_m, plot=False, names=names_m)
    ap = res[5]                      # (nc, 10)
    unique_classes = res[6]
    per_class = []
    for ci, c in enumerate(unique_classes):
        orig = inverse[int(c)]
        per_class.append({
            "class": names.get(orig, str(orig)),
            "ap50": float(ap[ci, 0]),
            "ap50_95": float(ap[ci].mean()),
        })
    return {
        "map50": float(ap[:, 0].mean()),
        "map50_95": float(ap.mean()),
        "per_class": per_class,
    }


# ------------------------------------------------------------------ #
# the arms
# ------------------------------------------------------------------ #
def build_arms(model, budget: float, names: list[str] | None = None):
    """Build every configuration to be measured, with its MEASURED cost.

    The cost model is ``ofsw.flops.gflops_or_raise`` on a CPU copy of
    the model - the same instrument the matched-cost controls were
    measured with, so the GFLOPs in this file and the GFLOPs in the
    report come from the same place.
    """
    import copy

    from ofsw.flops import gflops_or_raise

    cpu_model = copy.deepcopy(model).cpu()

    def cost(cfg: dict) -> float:
        g = 0.0
        if cfg.get("global_size"):
            g += gflops_or_raise(cpu_model, cfg["global_size"])
        if cfg.get("tile_size"):
            g += cfg.get("k", 1) * gflops_or_raise(cpu_model, cfg["tile_size"])
        return round(g, 2)

    cfgs: dict[str, dict] = {}

    def add(name: str, cfg: dict):
        cfg = dict(cfg)
        cfg["gflops"] = cost(cfg)
        cfg["fits_budget"] = cfg["gflops"] <= budget
        cfgs[name] = cfg

    # The UNIFORM arms: the whole image at one resolution.  ``uniform_672``
    # IS the matched-cost control ``p2_672``, measured through exactly
    # the same code path as every other arm, so the comparison is not
    # between two different measurement systems.
    for sz in (448, 512, 576, 672):
        add(f"uniform_{sz}", {"global_size": sz, "tile_size": None,
                               "grid": 0, "k": 0, "selection": "none"})

    # The ADAPTIVE arm and its two companions: the same two passes, with
    # the tiles chosen by the global pass's own detections (the method),
    # by the GROUND TRUTH (the ceiling), and by a fixed rule (the
    # non-adaptive control).
    add("adaptive_448_512", {"global_size": 448, "tile_size": 512,
                              "grid": 4, "k": 1, "selection": "density"})
    add("oracle_448_512", {"global_size": 448, "tile_size": 512,
                           "grid": 4, "k": 1, "selection": "oracle"})
    add("fixed_center_448_512", {"global_size": 448, "tile_size": 512,
                                 "grid": 4, "k": 1, "selection": "center"})
    add("fixed_grid_448_512", {"global_size": 448, "tile_size": 512,
                               "grid": 4, "k": 1, "selection": "fixed"})

    # The other two points of the global/tile trade-off at the SAME cost.
    add("adaptive_512_448", {"global_size": 512, "tile_size": 448,
                              "grid": 4, "k": 1, "selection": "density"})
    add("adaptive_576_384", {"global_size": 576, "tile_size": 384,
                              "grid": 4, "k": 1, "selection": "density"})

    # The UNIFORM-SLICING control at the cost the theorem predicts.
    #
    # ``phaseR_measurements.md`` section 3: a T x T grid of tiles at size
    # S costs T^2 * C(S), and at a fixed budget the pixels an object
    # receives are invariant to the tiling - so uniform slicing is the
    # SAME operating point as a uniform resize, rearranged.
    #
    # The matched point therefore has T*S = 672 (the uniform arm's
    # width), and there is exactly one way to hit that with a tile size
    # the network can actually run: 672 = 3 x 224, and 224 is a multiple
    # of the backbone's stride 32.  (The arithmetically obvious 4 x 168
    # cannot be used - 168 is not a multiple of 32, so the network
    # cannot consume it, which is why the tiling arm is 3 x 224 and not
    # 4 x 168.)
    add("tiling_3x224", {"global_size": None, "tile_size": 224, "grid": 3,
                          "k": 9, "selection": "none"})
    # The next tiling point up, at a cost ABOVE the budget, so the
    # cost/accuracy curve of the family can be read rather than a
    # single point on it.
    add("tiling_4x192", {"global_size": None, "tile_size": 192, "grid": 4,
                          "k": 16, "selection": "none"})

    return cfgs


def run_arm(model, img: np.ndarray, cfg: dict, device, conf: float,
            iou: float, max_det: int,
            labels_file: Path | None = None) -> torch.Tensor:
    """Run one configuration on one image.

    This is ``ofsw.adaptive.run_arm``, re-implemented here only so that
    the letterbox's padding is ALSO returned: the detections have to be
    clipped to the real image bounds, and the original implementation
    relies on the per-pass clipping, which is not enough for the tile
    pass (a tile crop can have detections that stick out past the
    crop).  The detection settings are otherwise identical.
    """
    h, w = img.shape[:2]
    grid = cfg.get("grid", 0) or 0
    dets = []
    global_dets = None

    if cfg.get("global_size"):
        global_dets = detect(model, img, cfg["global_size"], device,
                             conf, iou, max_det)
        dets.append(global_dets)

    if cfg.get("tile_size") and grid:
        if cfg["selection"] == "density":
            scores = density_from(global_dets, w, h, grid)
        elif cfg["selection"] == "oracle":
            scores = oracle_density(labels_file, w, h, grid)
        else:
            scores = np.zeros((grid, grid))
        tiles = select_tiles(cfg["selection"], scores, grid,
                             cfg.get("k", 1), w, h)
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
                dets.append(d)

    return merge(dets, iou, max_det, model.nc)


# ------------------------------------------------------------------ #
# main
# ------------------------------------------------------------------ #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p2_672_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=548)
    ap.add_argument("--budget", type=float,
                    default=DEFAULT_CONFIG["budget_gflops"])
    ap.add_argument("--out", default=str(ROOT / "results" /
                                         "phaseR_adaptive_map.json"))
    args = ap.parse_args()

    from ultralytics.nn.tasks import attempt_load_one_weight

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    import cv2
    from ultralytics.utils.metrics import box_iou

    base = ROOT / "datasets" / "visdrone_yolo12"
    img_dir = base / "images" / args.split
    lab_dir = base / "labels" / args.split

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    cfgs = build_arms(model, args.budget)
    names = list(cfgs)
    for n in names:
        c = cfgs[n]
        flag = "" if c["fits_budget"] else "   <-- OVER BUDGET"
        print(f"[amap] {n:<22} {c['gflops']:>7.2f} GFLOPs "
              f"(budget {args.budget}){flag}", flush=True)

    imgs = sorted(img_dir.glob("*.jpg"))[: args.limit]

    # The accumulated statistics, one array per arm.
    stats = {n: {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
             for n in names}

    for n_i, ip in enumerate(imgs):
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

        for n in names:
            dets = run_arm(model, img, cfgs[n], device, conf, iou, max_det,
                           labels_file=lf)
            d = dets.cpu().numpy()
            s = stats[n]
            if d.shape[0]:
                pc = d[:, 5].astype(np.int64)
                s["pred_cls"].append(pc)
                s["conf"].append(d[:, 4].astype(np.float32))
                iou_m = box_iou(gt_boxes_t,
                                torch.tensor(d[:, :4], dtype=torch.float32,
                                             device=device))
                s["tp"].append(match_predictions(pc, gt_cls_t, iou_m))
            else:
                s["tp"].append(np.zeros((0, len(IOUV)), dtype=bool))
            s["target_cls"].append(gt_cls_t.cpu().numpy())

        if (n_i + 1) % 25 == 0:
            print(f"[amap] {n_i+1}/{len(imgs)}", flush=True)

    print()
    print("[amap] === mAP50-95 (the protocol's metric) ===")
    out = {}
    for n in names:
        s = stats[n]
        tp = np.concatenate(s["tp"], 0) if s["tp"] else np.zeros((0, 10))
        conf_a = np.concatenate(s["conf"], 0) if s["conf"] else np.zeros((0,))
        pc_a = np.concatenate(s["pred_cls"], 0) if s["pred_cls"] else np.zeros((0,))
        tc_a = np.concatenate(s["target_cls"], 0) if s["target_cls"] else np.zeros((0,))
        m = compute_map(tp, conf_a, pc_a, tc_a)
        out[n] = {"gflops": cfgs[n]["gflops"],
                  "fits_budget": cfgs[n]["fits_budget"],
                  "map50": round(m["map50"] * 100, 4),
                  "map50_95": round(m["map50_95"] * 100, 4),
                  "per_class": [{"class": c["class"],
                                 "ap50": round(c["ap50"] * 100, 3),
                                 "ap50_95": round(c["ap50_95"] * 100, 3)}
                                for c in m["per_class"]],
                  "config": {k: v for k, v in cfgs[n].items()
                             if k not in ("gflops", "fits_budget")}}
        print(f"[amap] {n:<22} {cfgs[n]['gflops']:>7.2f} GFLOPs  "
              f"mAP50={m['map50']*100:.2f}  mAP50-95={m['map50_95']*100:.2f}")

    try:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[amap] wrote {args.out}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
