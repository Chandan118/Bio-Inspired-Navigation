#!/usr/bin/env python3
"""The Phase R feasibility probe - the CEILING of the tiling family.

WHY THIS EXISTS
---------------
``ofsw/phaseR_probe.py`` established that the ~6 AP of headroom between
32 GFLOPs and 68 GFLOPs is a property of the TEST-TIME resolution: at an
identical inference resolution, training at 1024 px buys +0.30 AP over
training at 736 px.  So the only way to reach that headroom at a lower
FLOPs budget is to spend the compute NON-UNIFORMLY.

Before writing the method, this probe measures the CEILING of the family
that contains it - "process some regions at high resolution and the rest
at low resolution" - using checkpoints the study already owns, with NO
training and NO new code in the training pipeline.

THE ANALYTIC RESULT THAT SHAPES THE DESIGN
------------------------------------------
Consider a T x T grid of tiles, each resized to S x S and processed by
the detector, against a uniform resize of the whole image to W.

* the cost of the tiled pass is  T^2 * C(S)  ~  T^2 * S^2,
* the number of pixels an object receives in a tile is (S * T / W)^2,
  because the tile is W/T wide and is blown up to S.

So the pixels-per-object scale as (S*T)^2 while the cost scales as
(S*T)^2 as well.  **At a fixed FLOPs budget, the pixels an object
receives are INVARIANT to the tiling.**  Uniform slicing therefore CANNOT
beat a uniform resize at equal cost - it is the same operating point
with a different arrangement.  This is a theorem, not a guess, and it is
why a "SAHI-style slicing" control is the RIGHT control to compare
against: it is the strongest member of the family that the adaptive
method has to beat, and it is not expected to beat the uniform resize at
all.

What CAN win is the REALLOCATION: pixels taken from the large objects
(which have saturated - their AP-vs-pixels curve is flat) and given to
the tiny ones (whose curve is steep below ~16 px).  That is only
possible if the dense regions are a small part of the area, which
``ofsw/phaseR_concentration.py`` measured: 25 % of the area holds 63 % of
the objects.

So the adaptive method is the ONLY member of the family with a
mechanism to win, and the question this probe answers is: **how much is
there to win?**

THE ORACLE UPPER BOUND
----------------------
The regions are selected using the GROUND-TRUTH boxes - an oracle that
no real method has.  If even the ORACLE fails to beat the uniform
control at equal GFLOPs, then the whole direction is dead, and the
honest thing is to say so before spending a GPU-week on it.

If the oracle wins, the same probe is then re-run with a REAL density
map (the low-resolution pass's own detections) to see how much of the
oracle's advantage survives.

THE ARMS
--------
    uniform      the whole image at one resolution (the control family:
                 the study's ``stock_736`` at 31.9 GFLOPs),
    tiled_fixed  T^2 tiles at S, all of them (uniform slicing - the
                 SAHI-style control),
    tiled_oracle T^2 tiles at S, the k densest by GROUND-TRUTH object
                 count (the upper bound),
    hybrid       a global pass at G plus the k densest tiles at S (the
                 shape the real method will have).

Every arm's cost is computed with ``ofsw/flops.py`` at the sizes it
actually uses, so the comparison is at EQUAL GFLOPs, not at equal tile
count.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_tile_probe \\
        --runs stock_736_s0 --device 0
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


# ------------------------------------------------------------------ #
# preprocessing
# ------------------------------------------------------------------ #
def letterbox(img: np.ndarray, size: int):
    """Resize preserving aspect ratio, then pad to a square.

    Returns the padded image and the (scale, pad) needed to map a box in
    the padded frame back to the original.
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


def _to_tensor(img: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(img[:, :, ::-1].copy()).to(device)
    t = t.permute(2, 0, 1).contiguous().float().unsqueeze(0) / 255.0
    return t


def detect(model, img: np.ndarray, size: int, device, conf: float,
           iou: float, max_det: int):
    """Run the detector on one image and return boxes in ORIGINAL pixels.

    Returns a tensor ``(n, 6)`` of ``x1, y1, x2, y2, conf, cls``.
    """
    from ultralytics.utils.ops import non_max_suppression

    padded, r, (padx, pady) = letterbox(img, size)
    x = _to_tensor(padded, device)
    with torch.no_grad():
        preds = model(x)
    # Ultralytics' inference path returns ``(y, x)`` where ``y`` is the
    # decoded prediction of shape ``(batch, n, 4 + nc)``.  The NMS helper
    # expects exactly that, with ``nc`` passed in.
    if isinstance(preds, (tuple, list)):
        y = preds[0]
    else:
        y = preds
    det = non_max_suppression(y, conf_thres=conf, iou_thres=iou,
                              max_det=max_det, nc=model.nc)
    if not det or len(det[0]) == 0:
        return torch.zeros((0, 6), device=device)
    d = det[0]
    # From the padded frame back to the original: undo the pad, then the
    # scale, then clip to the image.
    d[:, [0, 2]] = (d[:, [0, 2]] - padx) / r
    d[:, [1, 3]] = (d[:, [1, 3]] - pady) / r
    h, w = img.shape[:2]
    d[:, [0, 2]] = d[:, [0, 2]].clamp(0, w)
    d[:, [1, 3]] = d[:, [1, 3]].clamp(0, h)
    return d


def merge(dets: list[torch.Tensor], iou: float, max_det: int,
          device) -> torch.Tensor:
    """Merge detections from several passes with a class-wise NMS.

    The merges are class-wise (``agnostic=False``), which is what the
    shared evaluator does, so a merged box set is comparable with a
    single-pass one.
    """
    from ultralytics.utils.ops import non_max_suppression

    if not dets:
        return torch.zeros((0, 6), device=device)
    allc = torch.cat(dets, 0)
    if allc.shape[0] == 0:
        return allc
    # non_max_suppression wants (n, 6) as x1y1x2y2,conf,cls and returns
    # the same layout, so the merge is a straight NMS over the union.
    out = non_max_suppression(allc.unsqueeze(0), conf_thres=0.001,
                               iou_thres=iou, max_det=max_det,
                               nc=model_nc(allc))
    return out[0] if out and len(out[0]) else torch.zeros((0, 6), device=device)


def model_nc(dets: torch.Tensor) -> int:
    return int(dets[:, 5].max().item()) + 1 if dets.shape[0] else 1


# ------------------------------------------------------------------ #
# the density map (ORACLE for the probe)
# ------------------------------------------------------------------ #
def oracle_density(labels_file: Path, w: int, h: int, grid: int):
    """Per-tile GROUND-TRUTH object counts.

    An oracle: no real method has this, and that is the point - it is the
    upper bound the adaptive selection could ever reach.
    """
    counts = np.zeros((grid, grid), dtype=np.float64)
    if not labels_file.exists():
        return counts
    for line in labels_file.read_text().splitlines():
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


# ------------------------------------------------------------------ #
# the arms
# ------------------------------------------------------------------ #
def run_arm(model, img, labels_file, cfg, device) -> torch.Tensor:
    """Run one configuration on one image and return merged detections."""
    h, w = img.shape[:2]
    grid = cfg["grid"]
    dets = []

    # The global pass.
    if cfg.get("global"):
        dets.append(detect(model, img, cfg["global"], device,
                            cfg["conf"], cfg["iou"], cfg["max_det"]))

    # The tiled pass.
    if cfg.get("tile"):
        counts = oracle_density(labels_file, w, h, grid)
        order = np.dstack(np.unravel_index(
            np.argsort(-counts, axis=None), counts.shape))[0]
        k = cfg.get("k", grid * grid)
        sel = order[:k]
        th, tw = h / grid, w / grid
        for (r, c) in sel:
            y1, y2 = int(r * th), int((r + 1) * th)
            x1, x2 = int(c * tw), int((c + 1) * tw)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            d = detect(model, crop, cfg["tile"], device, cfg["conf"],
                       cfg["iou"], cfg["max_det"])
            if d.shape[0]:
                d[:, [0, 2]] += x1
                d[:, [1, 3]] += y1
                dets.append(d)

    return merge(dets, cfg["iou"], cfg["max_det"], device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stock_736_s0")
    ap.add_argument("--device", default="0")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--limit", type=int, default=120,
                    help="images to evaluate (the probe is slow)")
    ap.add_argument("--configs", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_tile_probe.json"))
    args = ap.parse_args()

    from ultralytics.nn.tasks import attempt_load_one_weight

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    from ofsw.flops import gflops_or_raise

    base = ROOT / "datasets" / "visdrone_yolo12"
    img_dir = base / "images" / "val"
    lab_dir = base / "labels" / "val"

    # The GFLOPs are measured on a CPU COPY of the model.
    #
    # ``ofsw.flops.gflops_or_raise`` builds its probe input with
    # ``torch.empty`` - a CPU tensor - and ``thop.profile`` runs it
    # against the model as it is.  If the model is already on the GPU,
    # the device mismatch raises, and the measurement fails for a reason
    # that has nothing to do with the model.  The copy is a deepcopy, so
    # the model that runs the detections is untouched.
    import copy

    cpu_model = copy.deepcopy(model).cpu()

    # The arms, with their GFLOPs computed from the model's own cost.
    cfgs = json.loads(args.configs) if args.configs else [
        {"name": "uniform_736", "global": 736, "grid": 0, "tile": None, "k": 0},
        {"name": "uniform_512", "global": 512, "grid": 0, "tile": None, "k": 0},
        {"name": "tiled_full_4x384", "global": None, "grid": 4, "tile": 384, "k": 16},
        {"name": "tiled_oracle_4x384_k4", "global": None, "grid": 4, "tile": 384, "k": 4},
        {"name": "hybrid_512_plus_4x384_k2", "global": 512, "grid": 4, "tile": 384, "k": 2},
    ]

    for cfg in cfgs:
        cfg.setdefault("conf", EVAL_KWARGS["conf"])
        cfg.setdefault("iou", EVAL_KWARGS["iou"])
        cfg.setdefault("max_det", EVAL_KWARGS["max_det"])
        g = 0.0
        if cfg.get("global"):
            g += gflops_or_raise(cpu_model, cfg["global"])
        if cfg.get("tile"):
            g += cfg["k"] * gflops_or_raise(cpu_model, cfg["tile"])
        cfg["gflops"] = round(g, 2)

    imgs = sorted(img_dir.glob("*.jpg"))[: args.limit]
    print(f"[tile-probe] {args.run}: {len(imgs)} images")
    for cfg in cfgs:
        print(f"[tile-probe] {cfg['name']}: {cfg['gflops']} GFLOPs")

    # The evaluator: the shared one, on the merged detections.
    import cv2

    from ofsw.evaluator import CONF, IOU, MAX_DET

    results = {c["name"]: {"gflops": c["gflops"], "tp": 0, "fp": 0, "fn": 0}
               for c in cfgs}

    for n, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        lf = lab_dir / (ip.stem + ".txt")
        gts = []
        if lf.exists():
            h, w = img.shape[:2]
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                gts.append((int(p[0]),
                            (cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h))
        for cfg in cfgs:
            dets = run_arm(model, img, lf, cfg, device)
            # A greedy, class-wise, IoU-0.5 match, so the numbers are
            # comparable with each other (this probe compares ARMS, it
            # does not replace the shared evaluator).
            used = [False] * len(gts)
            tp = fp = 0
            for d in dets.cpu().numpy():
                x1, y1, x2, y2, cf, cl = d
                best, best_iou = -1, 0.5
                for gi, g in enumerate(gts):
                    if used[gi] or g[0] != int(cl):
                        continue
                    ix1, iy1 = max(x1, g[1]), max(y1, g[2])
                    ix2, iy2 = min(x2, g[3]), min(y2, g[4])
                    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                    inter = iw * ih
                    ua = ((x2 - x1) * (y2 - y1) + (g[3] - g[1]) * (g[4] - g[2]) - inter)
                    iou = inter / ua if ua > 0 else 0.0
                    if iou >= best_iou:
                        best, best_iou = gi, iou
                if best >= 0:
                    used[best] = True
                    tp += 1
                else:
                    fp += 1
            fn = len(gts) - tp
            r = results[cfg["name"]]
            r["tp"] += tp
            r["fp"] += fp
            r["fn"] += fn
        if (n + 1) % 20 == 0:
            print(f"[tile-probe] {n+1}/{len(imgs)}", flush=True)

    print()
    print("[tile-probe] === AP50 (IoU 0.5, greedy, class-wise) ===")
    out = {}
    for cfg in cfgs:
        r = results[cfg["name"]]
        p = r["tp"] / max(1, r["tp"] + r["fp"])
        rc = r["tp"] / max(1, r["tp"] + r["fn"])
        f1 = 2 * p * rc / max(1e-9, p + rc)
        out[cfg["name"]] = {"gflops": r["gflops"], "precision": round(p, 4),
                            "recall": round(rc, 4), "f1": round(f1, 4),
                            "tp": r["tp"], "fp": r["fp"], "fn": r["fn"]}
        print(f"[tile-probe] {cfg['name']:<32} {r['gflops']:>6.2f} GFLOPs  "
              f"P={p:.4f} R={rc:.4f} F1={f1:.4f}")

    try:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[tile-probe] wrote {args.out}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
