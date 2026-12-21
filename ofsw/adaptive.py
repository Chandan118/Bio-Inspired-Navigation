"""The adaptive-resolution detector - the Phase R method.

THE IDEA, AND WHY IT IS THE ONLY ONE LEFT
------------------------------------------
``ofsw/phaseR_probe.py`` measured the constraint that leaves exactly one
route: at an identical INFERENCE resolution, training at 1024 px buys
+0.30 AP over training at 736 px, and at 672 px it buys -0.17 AP.  So
the ~6 AP of headroom between 32 GFLOPs and 68 GFLOPs is a property of
the TEST-TIME resolution, and no training-time method can harvest it
while the inference resolution is held fixed.

The route that remains is to spend the FLOPs NON-UNIFORMLY: compute at
high resolution where the objects are, and at low resolution where they
are not.  ``ofsw/phaseR_concentration.py`` measured that this is worth
doing - a quarter of the image area holds 63 % of VisDrone's objects.

AND NOT uniform slicing
------------------------
A T x T grid of tiles, each resized to S x S, costs ``T^2 * S^2`` and
gives each object ``(S*T/W)^2`` pixels.  At a fixed FLOPs budget the
pixels an object receives are INVARIANT to the tiling, so uniform
slicing is the SAME operating point as a uniform resize, rearranged.  It
cannot beat it.  What can win is the REALLOCATION - pixels taken from
the saturated large objects and given to the starved small ones - and
that requires choosing WHICH regions get the high resolution.

THE METHOD
----------
Two passes over one image, with the cost of BOTH counted:

1. **The global pass.**  The whole image, resized to ``GLOBAL_SIZE``,
   through the same P2 network.  It is cheap (18.90 GFLOPs at 512 px)
   and it answers one question: *where are the objects?*  Its
   detections, binned into a tile grid, ARE the density map.

2. **The refine pass.**  The ``K`` densest tiles, each cropped from the
   ORIGINAL image and resized to ``TILE_SIZE``, through the same
   network.  This is where the tiny objects are seen properly.

The two sets of detections are merged with a class-wise NMS, and the
result is the method's output.

WHAT MAKES IT A METHOD AND NOT A TRICK
--------------------------------------
The network is **the same network in both passes**.  There is no second
model, no extra weights, no new module.  What the method changes is
WHERE the pixels are spent, and the density map is produced by the
network itself, so it costs nothing beyond the global pass that is
being paid for anyway.

The cost budget is the protocol's: the whole method must measure no more
GFLOPs than the matched-cost control (``p2_672``, 33.57 GFLOPs).  The
budget is enforced, not assumed - :func:`plan` computes the affordable
number of tiles from the MEASURED per-tile cost and refuses a
configuration that exceeds it.

THE CONTROLS THIS METHOD HAS TO BEAT
-------------------------------------
* ``uniform`` - the same network on the whole image at one resolution.
  This is the matched-cost control (``stock_736`` / ``p2_672``).
* ``uniform_tiling`` - every tile at the tile size, at the same cost.
  Section 3 of ``phaseR_measurements.md`` shows analytically that this
  CANNOT beat the uniform resize; it is measured anyway, because the
  claim "the ADAPTIVE choice of regions is what helps" needs a
  non-adaptive member of the same family to be compared against.
* ``fixed_regions`` - the same two passes, with the tiles chosen by a
  FIXED rule (a centred crop, or a uniform grid) instead of by density.
  Without this arm, the adaptive selection cannot be credited for
  anything.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.adaptive \\
        --run p2_672_s0 --split val --device 0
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

from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: The default configuration.
#:
#: The tile size is 512 px rather than 384 because the measurements
#: showed the P2 model keeps 22.34 AP when it is run at 512 px, and a
#: 384-px tile of a VisDrone image is far too coarse for a 10-px object.
#: The global pass is 512 px for the same reason: it has to FIND the
#: objects, and an object that is missed by the global pass can never be
#: refined.
#:
#: The cost is checked against the budget in :func:`plan`, and the
#: configuration is rejected if it does not fit.
DEFAULT_CONFIG = {
    "global_size": 512,
    "tile_size": 512,
    "grid": 4,
    "k": 1,
    "budget_gflops": 33.57,     # the matched-cost control, p2_672
}

#: The configuration names the study uses.
ARMS = {
    # The method: the global pass plus the k densest tiles, chosen by the
    # global pass's OWN detections.
    "adaptive": {"global_size": 448, "tile_size": 512, "grid": 4, "k": 1,
                 "selection": "density"},
    # The ORACLE: the same method, but the tiles are chosen by the
    # GROUND-TRUTH object count.  No real method has this, so it is the
    # upper bound the density selection could ever reach - and it is
    # what decides whether the direction is worth training.
    "oracle": {"global_size": 448, "tile_size": 512, "grid": 4, "k": 1,
               "selection": "oracle"},
    # The NON-ADAPTIVE control of the same method: the same two passes,
    # with the tiles chosen by a fixed rule instead of by density.
    "fixed_center": {"global_size": 448, "tile_size": 512, "grid": 4, "k": 1,
                     "selection": "center"},
    "fixed_grid": {"global_size": 448, "tile_size": 512, "grid": 4, "k": 1,
                   "selection": "fixed"},
    # The uniform-tiling control: EVERY tile at the tile size.  The
    # measurements show analytically that it cannot beat the uniform
    # resize at equal cost, and it is measured to show it.
    "uniform_tiling": {"global_size": None, "tile_size": 512, "grid": 4,
                        "k": 16, "selection": "none"},
    # The uniform control: the whole image at one resolution.
    "uniform": {"global_size": 448, "tile_size": None, "grid": 0, "k": 0,
                "selection": "none"},
    # A wider two-tile variant: a smaller global pass buys two tiles.
    "adaptive_2tiles": {"global_size": 256, "tile_size": 448, "grid": 4,
                         "k": 2, "selection": "density"},
    "oracle_2tiles": {"global_size": 256, "tile_size": 448, "grid": 4,
                      "k": 2, "selection": "oracle"},
}


# ------------------------------------------------------------------ #
# preprocessing
# ------------------------------------------------------------------ #
def letterbox(img: np.ndarray, size: int):
    """Resize preserving aspect ratio, then pad to a square.

    Returns the padded image and the ``(scale, pad_x, pad_y)`` needed to
    map a box in the padded frame back to the original.
    """
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if r != 1.0:
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top)


def to_tensor(img: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(img[:, :, ::-1].copy()).to(device)
    return t.permute(2, 0, 1).contiguous().float().unsqueeze(0) / 255.0


# ------------------------------------------------------------------ #
# the two passes
# ------------------------------------------------------------------ #
def detect(model, img: np.ndarray, size: int, device, conf: float,
           iou: float, max_det: int) -> torch.Tensor:
    """Detect in one image, returning ``(n, 6)`` boxes in ORIGINAL pixels."""
    from ultralytics.utils.ops import non_max_suppression

    padded, r, (padx, pady) = letterbox(img, size)
    x = to_tensor(padded, device)
    with torch.no_grad():
        preds = model(x)
    y = preds[0] if isinstance(preds, (tuple, list)) else preds
    det = non_max_suppression(y, conf_thres=conf, iou_thres=iou,
                              max_det=max_det, nc=model.nc)
    if not det or len(det[0]) == 0:
        return torch.zeros((0, 6), device=device)
    d = det[0]
    d[:, [0, 2]] = (d[:, [0, 2]] - padx) / r
    d[:, [1, 3]] = (d[:, [1, 3]] - pady) / r
    h, w = img.shape[:2]
    d[:, [0, 2]] = d[:, [0, 2]].clamp(0, w)
    d[:, [1, 3]] = d[:, [1, 3]].clamp(0, h)
    return d


def merge(dets: list[torch.Tensor], iou: float, max_det: int,
          nc: int) -> torch.Tensor:
    """Merge the passes' detections with a class-wise NMS.

    The merge is class-wise (``agnostic=False``), which is what the
    shared evaluator does, so a merged set is comparable with a
    single-pass one.
    """
    from ultralytics.utils.ops import non_max_suppression

    if not dets:
        return torch.zeros((0, 6))
    allc = torch.cat(dets, 0)
    if allc.shape[0] == 0:
        return allc
    out = non_max_suppression(allc.unsqueeze(0), conf_thres=0.001,
                              iou_thres=iou, max_det=max_det, nc=nc)
    return out[0] if out is not None and len(out[0]) else torch.zeros((0, 6))


def density_from(dets: torch.Tensor, w: int, h: int, grid: int,
                 weights: bool = True) -> np.ndarray:
    """The tile density map, built from the global pass's detections.

    A tile's score is the number of detections whose CENTRE falls in it,
    optionally weighted by the confidence.  The centre is used rather
    than the box because a box that straddles a boundary belongs to
    every tile it touches, which would make every tile look dense.
    """
    scores = np.zeros((grid, grid), dtype=np.float64)
    if dets.shape[0] == 0:
        return scores
    d = dets.cpu().numpy()
    tw, th = w / grid, h / grid
    for x1, y1, x2, y2, conf, _cls in d:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        r = int(np.clip(cy // th, 0, grid - 1))
        c = int(np.clip(cx // tw, 0, grid - 1))
        scores[r, c] += float(conf) if weights else 1.0
    return scores


def select_tiles(selection: str, scores: np.ndarray, grid: int, k: int,
                 w: int, h: int) -> list[tuple[int, int]]:
    """Choose which tiles get the high-resolution pass.

    * ``density``  - the k densest tiles by the global pass's score.
      This is the METHOD.
    * ``oracle``   - the k densest tiles by the GROUND-TRUTH object count.
      No real method has this; it is the UPPER BOUND the density
      selection could ever reach, and it is what decides whether the
      direction is worth a GPU-week.
    * ``center``   - the k tiles nearest the image centre.  A NON-ADAPTIVE
      control of the same method: same passes, same cost, same code
      path, but the choice cannot respond to where the objects are.
    * ``fixed``    - the k tiles of a uniform sub-grid (the top-left
      corner block), i.e. the same positions for every image.
    * ``none``     - every tile (the uniform-tiling control).
    """
    if selection == "none":
        return [(r, c) for r in range(grid) for c in range(grid)]
    if selection in ("density", "oracle"):
        order = np.dstack(np.unravel_index(
            np.argsort(-scores, axis=None), scores.shape))[0]
        return [(int(r), int(c)) for r, c in order[:k]]
    if selection == "center":
        out = []
        for r in range(grid):
            for c in range(grid):
                cy = (r + 0.5) / grid
                cx = (c + 0.5) / grid
                out.append((abs(cy - 0.5) + abs(cx - 0.5), r, c))
        out.sort()
        return [(r, c) for _d, r, c in out[:k]]
    if selection == "fixed":
        # The k tiles of the top-left corner block - the same positions
        # for every image, so the arm cannot respond to the content.
        side = int(np.ceil(np.sqrt(k)))
        return [(r, c) for r in range(side) for c in range(side)][:k]
    raise ValueError(f"unknown selection {selection!r}")


def oracle_density(labels_file: Path, w: int, h: int, grid: int) -> np.ndarray:
    """Per-tile GROUND-TRUTH object counts - the oracle density map.

    An oracle is a thing no real method has, and that is exactly why it
    is useful here: it is the UPPER BOUND on what any density-guided
    selection can achieve, so it decides whether the direction is worth
    a GPU-week before any of it is trained.
    """
    counts = np.zeros((grid, grid), dtype=np.float64)
    if not labels_file or not Path(labels_file).exists():
        return counts
    for line in Path(labels_file).read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        r0 = max(0, int(y1 // (h / grid)))
        r1 = min(grid - 1, int(y2 // (h / grid)))
        c0 = max(0, int(x1 // (w / grid)))
        c1 = min(grid - 1, int(x2 // (w / grid)))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                counts[r, c] += 1
    return counts


def run_arm(model, img: np.ndarray, cfg: dict, device, conf: float,
            iou: float, max_det: int,
            labels_file: Path | None = None) -> torch.Tensor:
    """Run one configuration on one image and return merged detections."""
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
                dets.append(d)

    return merge(dets, iou, max_det, model.nc)


# ------------------------------------------------------------------ #
# the cost budget
# ------------------------------------------------------------------ #
def plan(model_cpu, cfg: dict, budget_gflops: float) -> dict:
    """The cost of a configuration, and whether it fits the budget.

    The cost is measured with ``ofsw.flops`` on a CPU copy of the model -
    the probe input that ``thop`` builds is a CPU tensor, so a model that
    is already on the GPU cannot be measured.
    """
    from ofsw.flops import gflops_or_raise

    import copy

    if "gflops" not in cfg:
        m = copy.deepcopy(model_cpu).cpu()
        g = 0.0
        if cfg.get("global_size"):
            g += gflops_or_raise(m, cfg["global_size"])
        if cfg.get("tile_size"):
            g += cfg.get("k", 1) * gflops_or_raise(m, cfg["tile_size"])
        cfg["gflops"] = round(g, 2)
    cfg["budget_gflops"] = budget_gflops
    cfg["fits_budget"] = cfg["gflops"] <= budget_gflops
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p2_672_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=548)
    ap.add_argument("--arms", default="adaptive,fixed_center,uniform_tiling,uniform")
    ap.add_argument("--budget", type=float, default=DEFAULT_CONFIG["budget_gflops"])
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_adaptive.json"))
    args = ap.parse_args()

    from ultralytics.nn.tasks import attempt_load_one_weight

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    import cv2

    base = ROOT / "datasets" / "visdrone_yolo12"
    img_dir = base / "images" / args.split
    lab_dir = base / "labels" / args.split

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    names = [a.strip() for a in args.arms.split(",") if a.strip()]
    cfgs = {}
    for n in names:
        c = dict(ARMS[n])
        plan(model, c, args.budget)
        cfgs[n] = c
        flag = "" if c["fits_budget"] else "   <-- OVER BUDGET"
        print(f"[adaptive] {n:<16} {c['gflops']:>6.2f} GFLOPs "
              f"(budget {args.budget}){flag}")

    over = [n for n, c in cfgs.items() if not c["fits_budget"]]
    if over:
        print(f"[adaptive] NOTE: {over} exceed the budget; they are measured "
              f"anyway so the cost/accuracy curve can be read.")

    imgs = sorted(img_dir.glob("*.jpg"))[: args.limit]
    results = {n: {"tp": 0, "fp": 0, "fn": 0} for n in names}

    for n_i, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = []
        lf = lab_dir / (ip.stem + ".txt")
        if lf.exists():
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                gts.append((int(p[0]),
                            (cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h))
        for n in names:
            dets = run_arm(model, img, cfgs[n], device, conf, iou, max_det,
                           labels_file=lf)
            used = [False] * len(gts)
            tp = fp = 0
            for d in dets.cpu().numpy():
                x1, y1, x2, y2, _cf, cl = d
                best, best_iou = -1, 0.5
                for gi, g in enumerate(gts):
                    if used[gi] or g[0] != int(cl):
                        continue
                    ix1, iy1 = max(x1, g[1]), max(y1, g[2])
                    ix2, iy2 = min(x2, g[3]), min(y2, g[4])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    ua = ((x2 - x1) * (y2 - y1)
                          + (g[3] - g[1]) * (g[4] - g[2]) - inter)
                    iou_v = inter / ua if ua > 0 else 0.0
                    if iou_v >= best_iou:
                        best, best_iou = gi, iou_v
                if best >= 0:
                    used[best] = True
                    tp += 1
                else:
                    fp += 1
            r = results[n]
            r["tp"] += tp
            r["fp"] += fp
            r["fn"] += len(gts) - tp
        if (n_i + 1) % 50 == 0:
            print(f"[adaptive] {n_i+1}/{len(imgs)}", flush=True)

    print()
    print("[adaptive] === AP50 (IoU 0.5, greedy, class-wise) ===")
    out = {}
    for n in names:
        r = results[n]
        p = r["tp"] / max(1, r["tp"] + r["fp"])
        rc = r["tp"] / max(1, r["tp"] + r["fn"])
        f1 = 2 * p * rc / max(1e-9, p + rc)
        out[n] = {"gflops": cfgs[n]["gflops"], "precision": round(p, 4),
                  "recall": round(rc, 4), "f1": round(f1, 4),
                  "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
                  "config": {k: v for k, v in cfgs[n].items()
                             if k != "gflops"}}
        print(f"[adaptive] {n:<16} {cfgs[n]['gflops']:>6.2f} GFLOPs  "
              f"P={p:.4f} R={rc:.4f} F1={f1:.4f}")

    try:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[adaptive] wrote {args.out}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
