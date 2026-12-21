#!/usr/bin/env python3
"""Validate the size-wise AP implementation against Ultralytics' validator.

Why this exists
---------------
    ``ofsw/eval_size.py`` implements its own detection matching so the
    size bands can be applied.  A second implementation is only
    trustworthy if it agrees with the reference on the case where they
    must agree: the OVERALL AP, with no size restriction.

    So this script runs the size-wise matcher with the band filter
    DISABLED and compares the result with the mAP50-95 that
    Ultralytics' own ``DetectionValidator`` computes for the same
    checkpoint.  If the two agree to within the tolerance of the
    101-point integration, the band restriction is the only thing the
    size-wise script adds, and the band numbers can be trusted.

    The check is run for each of the study's key checkpoints.

Usage::

    python3 ofsw/validate_size_ap.py --runs baseline_stock_s0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ofsw.eval_size as es  # noqa: E402


def overall_ap(model, data_yaml: Path, gt: dict, device: str) -> dict:
    """The AP of the size-wise matcher with NO band restriction.

    Every ground-truth box is put into a single band called ``all`` and
    the band list is reduced to that one, so the size-wise matcher
    evaluates the plain detection AP - the same quantity Ultralytics
    reports as mAP50-95.

    The ground truth is copied, not modified in place, so the caller's
    copy still carries the real size bands.
    """
    gt_all = dict(gt)
    gt_all["bands"] = {stem: ["all"] * len(bands)
                       for stem, bands in gt["bands"].items()}
    saved = es.BAND_NAMES
    try:
        es.BAND_NAMES = ("all",)
        res = es.evaluate_size_wise(model, data_yaml, gt_all, device, None)
    finally:
        es.BAND_NAMES = saved
    return res["all"]


def ultralytics_map(run_dir: Path, device: str) -> float:
    """The mAP50-95 Ultralytics' own validator reports.

    The reference is taken through ``ofsw.eval_all.evaluate_run``, so
    it is EXACTLY the same code path that produced every number in
    ``results/eval/`` - the same evaluator settings, the same
    validator, the same way of building the model.  Re-implementing
    the validator call here would risk comparing against a slightly
    different measurement, which is precisely the kind of drift this
    check exists to catch.
    """
    from ofsw.eval_all import evaluate_run

    rec = evaluate_run(run_dir, device)
    return float(rec["map50_95"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*",
                    default=["baseline_stock_s0", "haarpar_static_s0", "p2_s0"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--tolerance", type=float, default=0.01)
    args = ap.parse_args()

    device = (f"cuda:{args.device}" if str(args.device).isdigit()
              else str(args.device))

    from ofsw.build import build_haar_model, build_haarpar_model, build_p2_model
    from ofsw.eval_all import _nc_of, _variant_of
    from ultralytics.nn.tasks import attempt_load_one_weight

    data_yaml = _ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"
    labels_dir = _ROOT / "datasets" / "visdrone_yolo12" / "labels" / "val"
    images_dir = _ROOT / "datasets" / "visdrone_yolo12" / "images" / "val"

    print("[check] reading the ground truth")
    gt = es._load_gt(labels_dir, images_dir)

    worst = 0.0
    failures = []
    for name in args.runs:
        run_dir = _ROOT / "runs" / name
        weights = run_dir / "weights" / "best.pt"
        if not weights.exists():
            print(f"[check] {name}: no best.pt, skipped")
            continue
        arch, gate = _variant_of(run_dir)
        nc = _nc_of(run_dir, data_yaml)
        if arch == "p2":
            model = build_p2_model(None, nc=nc)
        elif arch == "haar":
            model = build_haar_model(None, gate=gate, nc=nc)
        elif arch == "haarpar":
            model = build_haarpar_model(None, gate=gate, nc=nc)
        else:
            model = attempt_load_one_weight(str(weights))[0].float()
        if arch in ("haar", "haarpar", "p2"):
            model.load(attempt_load_one_weight(str(weights))[0], verbose=False)

        mine = overall_ap(model, data_yaml, gt, device)["ap"]
        theirs = ultralytics_map(run_dir, device)
        diff = abs(mine - theirs)
        worst = max(worst, diff)
        verdict = "OK" if diff <= args.tolerance else "MISMATCH"
        print(f"[check] {name:<26} size_ap={mine:.4f}  ultralytics={theirs:.4f}  "
              f"diff={diff:.4f}  {verdict}", flush=True)
        if diff > args.tolerance:
            failures.append(name)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    print(f"[check] the largest difference was {worst:.4f} "
          f"(tolerance {args.tolerance})")
    if failures:
        print(f"[check] FAILED for: {', '.join(failures)}")
        return 1
    print("[check] the size-wise implementation agrees with the reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
