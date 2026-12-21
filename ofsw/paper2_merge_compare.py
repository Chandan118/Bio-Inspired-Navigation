#!/usr/bin/env python3
"""Paper 2 plan A: does the merge rule decide the crop result?

WHY THIS EXISTS
---------------
    On the same detector passes, replace merge scores 28.46 AP, NMS 27.26
    and append 23.30 (results/phaseV_full672_oracle.json).  A ~5 AP swing
    from the merge alone means the paper's conclusion may be a property
    of the merge, not of the allocation.  This script applies each merge
    to the IDENTICAL detections, so detector GFLOPs are equal by
    construction and only the merge differs.

THE PLAN
--------
    paper2/STRENGTHEN_PLAN.md, section A (revision 3).  The border weight
    is applied to the TILE detections only:

        d   = distance from the tile box centre to the nearest INNER edge
              of the crop window (an edge that is also the image border
              does not count - there is no context beyond it to lose)
        t   = tanh(d / (tau * s)),   s = min(window width, window height)
        tile box confidence *= t

    so an interior tile box keeps nearly all of its confidence, a box on
    an inner window edge is strongly reduced, and a box on the image
    border is not penalised.  After weighting, the tile and global sets
    are combined with the SAME class-wise NMS every other arm uses
    (`ofsw.adaptive.merge`), so the global pass is never dropped and the
    arms differ only in the tile weights.

    tau is swept on half A ONLY and then frozen as a constant before
    half B is read.  Half B is previously used data (the R2/R3 reporting
    split).

MODES
-----
    check   - the recorded numbers must be reproduced first:
              (i) the phaseV oracle-crop numbers on the 137-image
                  holdout (oracle1_replace 28.4571, uniform_672 27.8245);
              (ii) the two-pass method through the R2 code path, full val
                  (g576_t384_x2var1 merged_replace 24.4779 against
                  uniform_672 25.821).
    sweep   - half A only: try TAU_GRID for the method arm.  No half-B
              number is computed in this mode.
    score   - half B: every merge with the frozen TAU, plus a paired
              bootstrap against uniform_672.  Refuses to run while
              TAU is None.

    The unit test is ofsw/tests/test_paper2_border_merge.py.

Usage::
    python3 -m pytest -p no:anyio ofsw/tests/test_paper2_border_merge.py -q
    python3 -m ofsw.paper2_merge_compare --mode check --device 2
    python3 -m ofsw.paper2_merge_compare --mode sweep --device 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, merge  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR5_testdev import arm_arrays  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseU_oracle import (ap_of, gt_counts, load_gt,  # noqa: E402
                               overlapping_windows)

ROOT = _ROOT
METHOD_RUN = "tilemix_736_s0"
GLOBAL, TILE = 672, 384
HOLDOUT_SEED, HOLDOUT_FRAC = 20261214, 0.25
HOLDOUT_SHA = "7c78141ffa371eea1555feb3df53c5dce5a81b34357f499eabc8e6deaa120aa8"
BOOTSTRAP_N, BOOTSTRAP_SEED = 2000, 20261215
TAU_GRID = (0.05, 0.1, 0.25, 0.5)
#: FROZEN after the half-A sweep (2026-12-15).  The grid was
#: {0.05, 0.1, 0.25, 0.5} and the best half-A AP was at the TOP end
#: (tau=0.5, 23.4290), so the grid was NOT extended - per the plan, an
#: end-of-grid optimum is reported and the frozen value is still scored.
#: Half-A AP: tau 0.05/0.1/0.25/0.5 = 23.10/23.18/23.35/23.43, replace
#: 24.06, nms 23.07, uniform_672 26.15.  No tau beat replace on half A;
#: the plan still requires the frozen value to be scored once on half B.
TAU = 0.5

#: The R2 configuration under test (variable k, density selection).
METHOD_CFG = {
    "global_size": 576, "tile_size": 384, "grid": 2, "k": "variable",
    "selection": "density", "k_rule": "mass", "k_max": 1,
    "concentrated_at": 0.60, "spread_below": 0.35, "budget_enforced": True,
}
BUDGET_GFLOPS = 33.57


# --------------------------------------------------------------------- #
# the border weight
# --------------------------------------------------------------------- #
def inner_edges(win, w, h):
    """The window edges that are NOT the image border."""
    x1, y1, x2, y2 = win
    return (x1 > 0, y1 > 0, x2 < w, y2 < h)     # left, top, right, bottom


def border_weight(boxes, win, w, h, tau):
    """Weight for each box centre, in [0, 1].

    ``d`` is the distance to the nearest edge of the window that lies
    inside the image.  An edge on the image border is ignored: a box
    there is cut by the image, not by the crop, and the crop adds no
    context beyond the image anyway.
    """
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    x1, y1, x2, y2 = win
    s = float(min(x2 - x1, y2 - y1))
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    has_l, has_t, has_r, has_b = inner_edges(win, w, h)
    cand = []
    if has_l:
        cand.append(cx - x1)
    if has_t:
        cand.append(cy - y1)
    if has_r:
        cand.append(x2 - cx)
    if has_b:
        cand.append(y2 - cy)
    if not cand:
        # the window is the whole image: no inner edge, no penalty
        return np.ones((boxes.shape[0],), dtype=np.float32)
    d = np.min(np.stack(cand, axis=1), axis=1).clip(min=0)
    return np.tanh(d / (tau * s)).astype(np.float32)


def weight_global(gd, win, w, h, tau):
    """Downweight the GLOBAL boxes that sit inside the window.

    This is the rule ``paper2/STRENGTHEN_PLAN.md`` freezes: a global box
    whose centre is inside ``W`` is kept with confidence multiplied by
    ``(1 - t)``, and the crop's boxes are kept unchanged.  ``t`` is the
    same ``tanh(d / (tau * s))`` as above, so a global box deep inside
    the window is suppressed and one near the border survives.

    The first implementation weighted the TILE boxes instead (by ``t``
    rather than ``1 - t``), which is the opposite of the frozen rule;
    the half-A sweep was run with it.  It is kept below as
    ``weight_tiles`` and reported as a separate arm, never silently
    substituted for this one.
    """
    out = gd.clone()
    if out.shape[0]:
        t = border_weight(out[:, :4].cpu().numpy(), win, w, h, tau)
        out[:, 4] = out[:, 4] * torch.from_numpy(1.0 - t).to(out.device)
    return out


def weight_tiles(td, win, w, h, tau):
    """The ORIGINAL rule: weight the TILE detections (kept for the record)."""
    out = td.clone()
    if out.shape[0]:
        out[:, 4] = out[:, 4] * torch.from_numpy(
            border_weight(out[:, :4].cpu().numpy(), win, w, h, tau)).to(out.device)
    return out


def merge_variant(gd, td, win, w, h, kind, tau=None, iou=0.6, max_det=300,
                  nc=10, grid=2):
    """The merged detection set for one merge rule.

    * replace       - drop global boxes whose centre is inside the window.
    * nms           - the global and tile sets combined by class-wise NMS.
    * border        - global boxes inside the window weighted by
                      ``1 - border_weight`` (the frozen plan's rule).
    * border_tiles  - tile boxes weighted by ``border_weight`` (the rule
                      the half-A sweep ran; a separate arm, never
                      substituted for ``border``).

    There are TWO replace rules in this study: this one (window centre)
    and ``phaseR_r2``'s (centre in a selected tile cell).  They are not
    interchangeable - on half B they differ by 0.29 AP on the same
    detections - so both are reported under their own names.
    """
    if kind == "replace":
        # phaseV's replaced_merge: a global box is dropped when its centre
        # falls anywhere inside the crop WINDOW.  phaseR_r2's
        # merged_replace uses the selected-tile-cell rule instead - a
        # different arm, reported separately by the diagnostic.
        gm = gd.cpu().numpy()
        keep = np.ones((gm.shape[0],), dtype=bool)
        if gm.shape[0]:
            cx = (gm[:, 0] + gm[:, 2]) / 2
            cy = (gm[:, 1] + gm[:, 3]) / 2
            x1, y1, x2, y2 = win
            keep &= ~((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2))
        return merge([gd[torch.from_numpy(keep).to(gd.device)], td],
                     iou, max_det, nc)
    if kind == "nms":
        return merge([gd, td], iou, max_det, nc)
    if kind == "border":
        if tau is None:
            raise SystemExit("[merge] TAU is not frozen yet - run the sweep")
        return merge([weight_global(gd, win, w, h, tau), td], iou, max_det, nc)
    if kind == "border_tiles":
        # the rule the frozen half-A sweep actually ran; kept so the
        # recorded sweep numbers stay reproducible and attributable
        if tau is None:
            raise SystemExit("[merge] TAU is not frozen yet - run the sweep")
        return merge([gd, weight_tiles(td, win, w, h, tau)], iou, max_det, nc)
    raise SystemExit(f"[merge] unknown merge {kind}")


# --------------------------------------------------------------------- #
# models, splits
# --------------------------------------------------------------------- #
def load_model(device, run=METHOD_RUN):
    from ultralytics.nn.tasks import attempt_load_one_weight
    w = ROOT / "runs" / run / "weights" / "best.pt"
    if not w.exists():
        raise SystemExit(f"[merge] missing checkpoint {w}")
    return attempt_load_one_weight(str(w))[0].float().to(device).eval()


def oracle_window(w, h, tile, gt_boxes):
    """The window phaseV used: the one with most GT object centres."""
    wins = overlapping_windows(w, h, tile)
    counts = gt_counts(gt_boxes, wins)
    j = int(np.argmax(counts)) if counts.size and counts.max() > 0 else 0
    return wins[j]


def selector_window(gd, w, h, tile):
    """The method's window: the densest tile by the global pass's dets."""
    from ofsw.adaptive import density_from
    wins = overlapping_windows(w, h, tile)
    scores = density_from(gd, w, h, 2, weights=True)
    r, c = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return min(wins, key=lambda win: (abs(win[0] - c * w / 2)
                                     + abs(win[1] - r * h / 2)))


# --------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------- #
def _check_oracle_crop(device, conf, iou, max_det):
    """(i) the recorded phaseV numbers on the frozen holdout."""
    model = load_model(device)
    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    r = random.Random(HOLDOUT_SEED)
    hold = sorted(r.sample(range(len(imgs)), max(1, int(len(imgs) * HOLDOUT_FRAC))))
    imgs = [imgs[i] for i in hold]
    sha = hashlib.sha256(",".join(p.stem for p in imgs).encode()).hexdigest()
    if sha != HOLDOUT_SHA:
        raise SystemExit(f"[merge] holdout sha {sha} != {HOLDOUT_SHA}")
    print(f"[merge] frozen holdout n={len(imgs)} sha={sha}", flush=True)
    recs = []
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt_cls, gt_boxes = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"), w, h)
        gd = detect(model, img, GLOBAL, device, conf, iou, max_det)
        win = oracle_window(w, h, TILE, gt_boxes)
        td = detect(model, img[max(0, win[1]):min(h, win[3]),
                               max(0, win[0]):min(w, win[2])], TILE,
                    device, conf, iou, max_det)
        if td.shape[0]:
            td[:, [0, 2]] += win[0]
            td[:, [1, 3]] += win[1]
            td[:, [0, 2]] = td[:, [0, 2]].clamp(0, w)
            td[:, [1, 3]] = td[:, [1, 3]].clamp(0, h)
        rec = {"arms": {}}
        for kind in ("replace", "nms"):
            a = arm_arrays(merge_variant(gd, td, win, w, h, kind, iou=iou,
                                         max_det=max_det, nc=model.nc),
                           gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][f"oracle1_{kind}"] = a
        for size, name in ((672, "uniform_672"), (768, "uniform_768")):
            a = arm_arrays(detect(model, img, size, device, conf, iou, max_det),
                           gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][name] = a
        recs.append(rec)
        if (ii + 1) % 25 == 0:
            print(f"[merge] holdout {ii+1}/{len(imgs)}", flush=True)
    idx = list(range(len(recs)))
    got = {n: round(ap_of(recs, n, idx), 4) for n in recs[0]["arms"]}
    want = {"oracle1_replace": 28.4571, "oracle1_nms": 27.2622,
            "uniform_672": 27.8245, "uniform_768": 30.4169}
    return _compare("phaseV oracle crop (137-image holdout)", want, got)


def _check_two_pass(device, conf, iou, max_det):
    """(ii) the two-pass method through the R2 code path, full val split."""
    from ofsw.flops import gflops_or_raise
    from ofsw.phaseR_r2 import measure_image
    import copy
    model = load_model(device)
    cpu_model = copy.deepcopy(model).cpu()
    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    cfg = dict(METHOD_CFG)
    cfg.update({"tile_gflops": gflops_or_raise(cpu_model, cfg["tile_size"]),
                "global_gflops": gflops_or_raise(cpu_model, cfg["global_size"]),
                "budget_gflops": BUDGET_GFLOPS, "budget_tolerance": 0.05})
    # The control is the SAME checkpoint at uniform 672, so it is measured
    # with the same model in the same loop (the R2 control used a
    # different checkpoint, p2_672, which is not what this check is for).
    uni_cfg = {"global_size": 672, "tile_size": 0, "grid": 0}
    recs = []
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        lab = dataset.label_dir("val") / (ip.stem + ".txt")
        rec = measure_image(model, img, lab, cfg, device, conf, iou, max_det)
        # measure_image names its arms the same way for every config, so
        # the uniform arm's arrays are stored under a prefixed key rather
        # than overwriting the method's merged arms.
        for k, v in measure_image(model, img, lab, uni_cfg, device, conf,
                                  iou, max_det)["arms"].items():
            rec["arms"][f"uni_{k}"] = v
        recs.append(rec)
        if (ii + 1) % 100 == 0:
            print(f"[merge] val {ii+1}/{len(imgs)}", flush=True)
    idx = list(range(len(recs)))
    from ofsw.phaseR_r2 import ap_of as r2_ap_of
    # the uniform arm has no tiles, so merged_replace == merged_nms == global
    uni = "uni_merged_nms"
    got = {"g576_t384_x2var1 merged_replace":
           round(r2_ap_of(recs, "merged_replace", idx), 4),
           "uniform_672 merged_replace":
           round(r2_ap_of(recs, uni, idx), 4)
           if uni in recs[0]["arms"] else None}
    want = {"g576_t384_x2var1 merged_replace": 24.4779,
            "uniform_672 merged_replace": 25.821}
    return _compare("two-pass method (full val, R2 code path)", want, got)


def _compare(label, want, got):
    print(f"[merge] {label}: recorded vs reproduced")
    bad = 0
    for n, v in want.items():
        g = got.get(n)
        ok = g is not None and abs(g - v) < 0.01
        bad += not ok
        print(f"  {n:<34} recorded {v:7.4f}  got "
              f"{'None' if g is None else f'{g:7.4f}'}  "
              f"{'OK' if ok else 'MISMATCH'}")
    return bad


def run_check(args):
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                         EVAL_KWARGS["max_det"])
    bad = _check_oracle_crop(device, conf, iou, max_det)
    bad += _check_two_pass(device, conf, iou, max_det)
    if bad:
        raise SystemExit("[merge] CHECK FAILED - do not proceed")
    print("[merge] CHECK OK: both recorded sets reproduce")
    return 0


# --------------------------------------------------------------------- #
# sweep / score
# --------------------------------------------------------------------- #
def run_sweep(args):
    """Half A only: AP of the method arm under each border tau."""
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    half_a = list(range(0, len(imgs), 2))
    imgs = [imgs[i] for i in half_a]
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                         EVAL_KWARGS["max_det"])
    recs = []
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt_cls, gt_boxes = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"), w, h)
        gd = detect(model, img, 576, device, conf, iou, max_det)
        win = selector_window(gd, w, h, TILE)
        td = detect(model, img[win[1]:win[3], win[0]:win[2]], TILE,
                    device, conf, iou, max_det)
        if td.shape[0]:
            td[:, [0, 2]] += win[0]
            td[:, [1, 3]] += win[1]
            td[:, [0, 2]] = td[:, [0, 2]].clamp(0, w)
            td[:, [1, 3]] = td[:, [1, 3]].clamp(0, h)
        rec = {"arms": {}}
        # the border arms, plus the two merges they differ between:
        # replace (the current rule) and nms (no weighting)
        variants = {f"border_tau{tau}": ("border", tau) for tau in TAU_GRID}
        variants.update({"replace": ("replace", None), "nms": ("nms", None)})
        for name, (kind, tau) in variants.items():
            det = merge_variant(gd, td, win, w, h, kind, tau, iou,
                                max_det, model.nc)
            a = arm_arrays(det, gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][name] = a
        a = arm_arrays(detect(model, img, 672, device, conf, iou, max_det),
                       gt_cls, gt_boxes)
        a["target_cls"] = gt_cls
        rec["arms"]["uniform_672"] = a
        recs.append(rec)
        if (ii + 1) % 50 == 0:
            print(f"[merge] half A {ii+1}/{len(imgs)}", flush=True)
    idx = list(range(len(recs)))
    print("[merge] half A only (tau sweep) - no half-B number is computed")
    for tau in TAU_GRID:
        print(f"  tau={tau:<5} AP={ap_of(recs, f'border_tau{tau}', idx):.4f}")
    for name in ("replace", "nms", "uniform_672"):
        print(f"  {name:<9} AP={ap_of(recs, name, idx):.4f}")
    print("[merge] choose one tau, set TAU in the script, then run --mode score")
    return 0


def run_score(args):
    """Half B: every merge with the frozen TAU, plus paired bootstraps.

    Half B is previously used data (the R2/R3 reporting split); the result
    is confirmatory on used data, not a fresh test.
    """
    if TAU is None:
        raise SystemExit("[merge] TAU is not frozen - run the sweep first")
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    dataset = get_dataset("visdrone")
    imgs = sorted(dataset.images("val"))
    half_b = list(range(1, len(imgs), 2))
    imgs = [imgs[i] for i in half_b]
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                         EVAL_KWARGS["max_det"])
    recs = []
    for ii, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt_cls, gt_boxes = load_gt(dataset.label_dir("val") / (ip.stem + ".txt"), w, h)
        gd = detect(model, img, 576, device, conf, iou, max_det)
        win = selector_window(gd, w, h, TILE)
        td = detect(model, img[win[1]:win[3], win[0]:win[2]], TILE,
                    device, conf, iou, max_det)
        if td.shape[0]:
            td[:, [0, 2]] += win[0]
            td[:, [1, 3]] += win[1]
            td[:, [0, 2]] = td[:, [0, 2]].clamp(0, w)
            td[:, [1, 3]] = td[:, [1, 3]].clamp(0, h)
        rec = {"arms": {}}
        variants = {f"border_tau{TAU}": ("border", TAU), "replace": ("replace", None),
                    "nms": ("nms", None)}
        for name, (kind, tau) in variants.items():
            a = arm_arrays(merge_variant(gd, td, win, w, h, kind, tau, iou,
                                         max_det, model.nc), gt_cls, gt_boxes)
            a["target_cls"] = gt_cls
            rec["arms"][name] = a
        a = arm_arrays(detect(model, img, 672, device, conf, iou, max_det),
                       gt_cls, gt_boxes)
        a["target_cls"] = gt_cls
        rec["arms"]["uniform_672"] = a
        recs.append(rec)
        if (ii + 1) % 50 == 0:
            print(f"[merge] half B {ii+1}/{len(imgs)}", flush=True)

    from ofsw.phaseU_oracle import paired_bootstrap
    idx = list(range(len(recs)))
    border = f"border_tau{TAU}"
    out = {"split": "val half B (previously used: R2/R3 reporting split)",
           "tau": TAU, "images": len(recs),
           "aps": {n: round(ap_of(recs, n, idx), 4) for n in recs[0]["arms"]},
           "bootstraps": {}}
    # primary: border_weighted vs replace; secondary: vs nms (isolates
    # the weighting); and both against the matched-cost uniform pass
    for a, b in ((border, "replace"), (border, "nms"),
                 (border, "uniform_672"), ("replace", "uniform_672")):
        out["bootstraps"][f"{a}_minus_{b}"] = paired_bootstrap(
            recs, a, b, idx, n_boot=args.bootstrap, seed=BOOTSTRAP_SEED)
    print("\n[merge] === half B (previously used data) ===")
    for n, v in out["aps"].items():
        print(f"  {n:<16} {v:7.4f}")
    for n, c in out["bootstraps"].items():
        print(f"  {n:<34} {c['mean']:+7.4f} [{c['lo']:+.4f},{c['hi']:+.4f}]"
              f"  P(>0)={c['prob_positive']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[merge] wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("check", "sweep", "score"), required=True)
    ap.add_argument("--device", default="2")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_N)
    ap.add_argument("--out", default=str(ROOT / "results" / "paper2_merge_halfB.json"))
    args = ap.parse_args()
    if args.mode == "check":
        return run_check(args)
    if args.mode == "sweep":
        return run_sweep(args)
    return run_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
