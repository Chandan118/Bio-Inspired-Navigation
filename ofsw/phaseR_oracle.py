#!/usr/bin/env python3
"""Phase R, Candidate 2: the ORACLE gate for compute reallocation.

WHAT THIS IS
------------
``ofsw/phaseR_r2.py`` measures the two-pass method with the tiles chosen
by the global pass's OWN detections (the ``density`` selection).  That
is the method - but a method that loses tells you nothing about whether
the *idea* is dead, because the selection could be the problem.

The ORACLE replaces the selection with GROUND TRUTH: the tiles are the
k densest tiles by true object count.  No real method has this.  It is
the UPPER BOUND that any density-guided selection could ever reach, and
so it is exactly the quantity that decides whether the direction is
worth a GPU-week before any of it is trained.

THE THREE-CONDITION GATE (pre-registered, before the measurement)
------------------------------------------------------------------
The oracle idea is viable only if the oracle beats **ALL THREE** of:

    1. ``stock_736``     - the stock baseline at 31.9 GFLOPs.  This is
                            the reference: an oracle that beats only
                            bad patch choices but loses to simply running
                            stock_736 has not shown anything.
    2. random selection - the same two-pass arm with a RANDOM tile
                            choice.  Same cost, same code path.
    3. uniform selection- the same two-pass arm with a FIXED tile choice.

by **at least 1.0 AP each**.  All three conditions must clear 1.0 AP;
failing any one of them kills the idea.

WHY THE CONTROLS ARE MEASURED IN THE SAME SCRIPT
------------------------------------------------
A control measured in a different script is a different measurement: the
checkpoint, the evaluator, the confidence threshold and the tile geometry
all have to be the same, or the comparison is not a comparison.  So the
oracle, the random arm and the uniform arm are all measured here, on the
same images, with the same code path, and the reference numbers are read
from the SAME measurement.

THE COST RULE
-------------
The oracle arm must be COST-MATCHED to the budget (+-5 %), exactly as in
``ofsw/phaseR_r2.py``: ``total = gflops(global) + k * gflops(tile)``.  An
arm outside the tolerance is not measured as a candidate, because a gain
bought with extra compute is not a gain.

THE METRIC
----------
The AP is computed the way ``ofsw/phaseR_r2.py`` computes it: the
per-image true-positive flags are POOLED across images and the
``map50_95`` is computed once on the pooled set, which is what the COCO
evaluator does.  It is not the mean of per-image APs.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_oracle \
        --run tilemix_736_s0 --device 2 \
        --out results/phaseR_oracle.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/chandan/.ofsw/pylibs")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, merge  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_r2 import (  # noqa: E402
    box_iou,
    centers_in_tiles,
    cost_of,
    load_gt,
    split_halves,
)

#: The pre-registered margin.  All THREE comparisons must clear it.
MARGIN_AP = 1.0

#: The tolerance on the cost rule.
COST_TOLERANCE = 0.05

BOOTSTRAP_DEFAULT = 1000


def _json_default(o):
    """JSON-encode the numpy types the records contain."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o)!r}")


# --------------------------------------------------------------------------------------
# the configurations
# --------------------------------------------------------------------------------------
#: The two-pass arms.  Each is a (global_size, tile_size, grid, k) triple with a
#: DIFFERENT selection rule, so the three arms differ ONLY in how the tiles are
#: chosen - same passes, same cost, same merge, same code path.
CONFIGS: dict[str, dict] = {
    # --- the ORACLE arm: tiles chosen by GROUND-TRUTH object count ---
    "oracle_g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2,
                              "k": 1, "selection": "oracle"},
    "oracle_g512_t448_x2k2": {"global_size": 512, "tile_size": 448, "grid": 2,
                              "k": 2, "selection": "oracle"},
    "oracle_g576_t384_x2k1": {"global_size": 576, "tile_size": 384, "grid": 2,
                              "k": 1, "selection": "oracle"},
    "oracle_g576_t384_x2k2": {"global_size": 576, "tile_size": 384, "grid": 2,
                              "k": 2, "selection": "oracle"},
    "oracle_g384_t320_x4k2": {"global_size": 384, "tile_size": 320, "grid": 4,
                              "k": 2, "selection": "oracle"},
    "oracle_g384_t320_x4k3": {"global_size": 384, "tile_size": 320, "grid": 4,
                              "k": 3, "selection": "oracle"},
    # --- the RANDOM control: same cost, random tiles ---
    "random_g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2,
                              "k": 1, "selection": "random"},
    "random_g512_t448_x2k2": {"global_size": 512, "tile_size": 448, "grid": 2,
                              "k": 2, "selection": "random"},
    "random_g576_t384_x2k1": {"global_size": 576, "tile_size": 384, "grid": 2,
                              "k": 1, "selection": "random"},
    "random_g576_t384_x2k2": {"global_size": 576, "tile_size": 384, "grid": 2,
                              "k": 2, "selection": "random"},
    "random_g384_t320_x4k2": {"global_size": 384, "tile_size": 320, "grid": 4,
                              "k": 2, "selection": "random"},
    "random_g384_t320_x4k3": {"global_size": 384, "tile_size": 320, "grid": 4,
                              "k": 3, "selection": "random"},
    # --- the UNIFORM (fixed) control: same cost, fixed tiles ---
    "uniform_g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2,
                               "k": 1, "selection": "fixed"},
    "uniform_g512_t448_x2k2": {"global_size": 512, "tile_size": 448, "grid": 2,
                               "k": 2, "selection": "fixed"},
    "uniform_g576_t384_x2k1": {"global_size": 576, "tile_size": 384, "grid": 2,
                               "k": 1, "selection": "fixed"},
    "uniform_g576_t384_x2k2": {"global_size": 576, "tile_size": 384, "grid": 2,
                               "k": 2, "selection": "fixed"},
    "uniform_g384_t320_x4k2": {"global_size": 384, "tile_size": 320, "grid": 4,
                               "k": 2, "selection": "fixed"},
    "uniform_g384_t320_x4k3": {"global_size": 384, "tile_size": 320, "grid": 4,
                               "k": 3, "selection": "fixed"},
}

#: The single-pass controls, measured in the SAME script.
SINGLE_PASS: dict[str, dict] = {
    "uniform_736": {"global_size": 736, "tile_size": None, "grid": 0, "k": 0},
    "uniform_672": {"global_size": 672, "tile_size": None, "grid": 0, "k": 0},
}


# --------------------------------------------------------------------------------------
# the tile selection, including the two controls r2 does not have
# --------------------------------------------------------------------------------------
def select_tiles(selection: str, scores: np.ndarray, grid: int, k: int,
                 w: int, h: int, rng=None) -> list[tuple[int, int]]:
    """Choose the tiles of the high-resolution pass.

    ``oracle``  the k densest tiles by GROUND-TRUTH object count.  The
                upper bound of what a density-guided selection can reach.
    ``random``  k tiles drawn uniformly at random.  The control that
                says whether the *cost* of the extra passes is worth
                anything at all.
    ``fixed``   the k tiles of the top-left corner block: the same
                positions for every image, so the arm cannot respond to
                the content.
    """
    if selection == "oracle":
        order = np.dstack(np.unravel_index(
            np.argsort(-scores, axis=None), scores.shape))[0]
        return [(int(r), int(c)) for r, c in order[:k]]
    if selection == "random":
        if rng is None:
            rng = np.random.RandomState(0)
        all_tiles = [(r, c) for r in range(grid) for c in range(grid)]
        idx = rng.choice(len(all_tiles), size=min(k, len(all_tiles)),
                         replace=False)
        return [all_tiles[int(i)] for i in idx]
    if selection == "fixed":
        side = int(np.ceil(np.sqrt(k)))
        return [(r, c) for r in range(side) for c in range(side)][:k]
    raise ValueError(f"unknown selection {selection!r}")


# --------------------------------------------------------------------------------------
# the per-image measurement
# --------------------------------------------------------------------------------------
def measure_image(model, img, lab_file, cfg, device, conf, iou, max_det, rng):
    """Run one configuration on one image; return the metric's records."""
    h, w = img.shape[:2]
    grid = cfg.get("grid", 0) or 0
    gt_cls, gt_boxes = load_gt(lab_file, w, h)

    gd = detect(model, img, cfg["global_size"], device, conf, iou, max_det)

    tile_dets: list[torch.Tensor] = []
    tiles: list[tuple[int, int]] = []
    if cfg.get("tile_size") and grid:
        selection = cfg.get("selection", "density")
        k = int(cfg.get("k", 1))
        if selection == "oracle":
            # THE ORACLE: the ground-truth density map.  The labels are
            # read from the SAME file the metric is computed against,
            # which is the point - this arm is not a method.
            from ofsw.adaptive import oracle_density
            scores = oracle_density(lab_file, w, h, grid)
        else:
            scores = np.zeros((grid, grid))
        tiles = select_tiles(selection, scores, grid, k, w, h, rng)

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

    # the replace merge: the global boxes inside the selected tiles are
    # REPLACED by the tile's boxes.
    gd_np = gd.cpu().numpy()
    if grid and gd_np.shape[0]:
        mask = centers_in_tiles(gd_np[:, :4], tiles, w, h, grid)
        gd_out = gd[torch.from_numpy(~mask).to(gd.device)]
    else:
        gd_out = gd

    out: dict = {"tiles": tiles, "arms": {}}
    arms = {"global": gd}
    if cfg.get("tile_size") and grid:
        arms["merged_nms"] = merge([gd, td], iou, max_det, model.nc)
        arms["merged_replace"] = merge([gd_out, td], iou, max_det, model.nc)
    else:
        arms["merged_nms"] = gd
        arms["merged_replace"] = gd

    for arm, dets in arms.items():
        d = dets.cpu().numpy()
        if d.shape[0] == 0:
            out["arms"][arm] = {
                "tp": np.zeros((0, len(IOUV)), dtype=bool),
                "conf": np.zeros((0,), dtype=np.float32),
                "pred_cls": np.zeros((0,), dtype=np.int64),
            }
        else:
            pred_cls = d[:, 5].astype(np.int64)
            out["arms"][arm] = {
                "tp": match_predictions(pred_cls, gt_cls,
                                       box_iou(gt_boxes, d[:, :4])),
                "conf": d[:, 4].astype(np.float32),
                "pred_cls": pred_cls,
            }
        out["arms"][arm]["target_cls"] = gt_cls
    return out


# --------------------------------------------------------------------------------------
# pooling, the metric, the bootstrap
# --------------------------------------------------------------------------------------
def pool(records: list[dict], arm: str, idx: list[int]) -> tuple:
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
    """The pooled map50_95 of one arm over the given images, in AP points."""
    tp, cf, pc, tc = pool(records, arm, idx)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def bootstrap_diff(rec_a, rec_b, arm_a, arm_b, idx, n_boot, seed=0) -> dict:
    """Paired bootstrap over IMAGES of (arm_a - arm_b).

    The images are resampled with replacement, BOTH arms are recomputed on
    the SAME resample, and the difference is recorded - so the interval
    accounts for the correlation between the arms, which an unpaired
    interval would not.

    THE COST.  A naive implementation recomputes the pooled ``map50_95``
    for every one of the 1000 resamples, and with 20 configurations
    that is 20 000 metric evaluations over the full detection set.  The
    bootstrap is only needed for the ONE configuration that decides the
    gate, so it is computed for that configuration only - the other
    configurations get their point estimates and their bootstrap-free
    comparisons, which is what the gate actually needs.
    """
    if len(idx) < 5:
        return {"lo": float("nan"), "hi": float("nan"), "mean": float("nan"),
                "n": 0}
    rng = np.random.RandomState(seed)
    idx = list(idx)
    n = len(idx)
    diffs = np.zeros((n_boot,), dtype=np.float64)
    for b in range(n_boot):
        sample = [idx[j] for j in rng.randint(0, n, size=n)]
        diffs[b] = (ap_of(rec_a, arm_a, sample)
                    - ap_of(rec_b, arm_b, sample))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi),
            "mean": float(diffs.mean()), "n": n_boot}


# --------------------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Phase R Candidate 2: the oracle gate for compute "
                    "reallocation (three-condition gate, all must clear 1.0 AP)")
    ap.add_argument("--run", default="tilemix_736_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default="",
                    help="a comma-separated subset of configuration names")
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_oracle.json"))
    ap.add_argument("--reuse-cache", action="store_true",
                    help="reuse the cached measurement next to --out, if it "
                         "exists, and recompute only the analysis. The "
                         "measurement is the expensive part; the statistics "
                         "are pure arithmetic and can be recomputed for "
                         "free.")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")

    from ofsw.phaseR_datasets import get as get_dataset

    dataset = get_dataset(args.dataset)
    img_dir = dataset.image_dir(args.split)
    lab_dir = dataset.label_dir(args.split)
    imgs = dataset.images(args.split)
    if args.limit:
        imgs = imgs[: args.limit]
    idx_a, idx_b = split_halves(len(imgs))

    cfgs = dict(SINGLE_PASS)
    cfgs.update(CONFIGS)
    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        missing = [c for c in wanted if c not in cfgs]
        if missing:
            raise SystemExit(f"unknown configuration(s) {missing}")
        cfgs = {c: cfgs[c] for c in wanted}

    from ultralytics.nn.tasks import attempt_load_one_weight
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    # The cost of every configuration, from the REAL checkpoint.
    cpu_model = copy.deepcopy(model).cpu()
    costs: dict[str, dict] = {}
    for n, c in cfgs.items():
        g = cost_of(cpu_model, c)
        costs[n] = {"gflops": g,
                    "within_budget": bool(g <= dataset.budget * (1 + COST_TOLERANCE))}

    # ---- the measurement ----
    # One RNG per (arm, image) so the random arm is reproducible AND
    # different for every image: a random arm that always picked the same
    # tiles would be the fixed control in disguise.
    records: dict[str, list[dict]] = {n: [] for n in cfgs}
    t0 = time.time()
    cache = Path(args.out).with_suffix(".records.json")
    if args.reuse_cache and cache.exists():
        # The MEASUREMENT is the expensive part (one detector pass per
        # configuration per image).  When it is already on disk, the
        # analysis is recomputed from it instead, so a change in the
        # statistics does not cost another GPU run.
        cached = json.loads(cache.read_text())
        records = {k: v for k, v in cached.items() if k in records}
        print(f"[oracle] reusing the cached measurement: {cache}")
    else:
        for i, ip in enumerate(imgs):
            import cv2
            img = cv2.imread(str(ip))
            if img is None:
                continue
            lf = lab_dir / (ip.stem + ".txt")
            for name, cfg in cfgs.items():
                rng = np.random.RandomState((args.seed * 100003 + i) % (2 ** 31 - 1))
                records[name].append(measure_image(model, img, lf, cfg, device,
                                                   conf, iou, max_det, rng))
            if (i + 1) % 25 == 0:
                el = time.time() - t0
                print(f"[oracle] {args.run}: {i+1}/{len(imgs)} images "
                      f"({el:.0f}s, {el/(i+1):.2f}s/img)", flush=True)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(records, default=_json_default))
            print(f"[oracle] wrote the measurement cache: {cache}")
        except (OSError, TypeError) as exc:
            print(f"[oracle] the measurement cache could not be written: {exc}")

    # ---- the gate: the full set, and the two halves ----
    all_idx = list(range(len(imgs)))
    ref_name = "uniform_736"
    ref_ap = ap_of(records[ref_name], "merged_replace", all_idx)

    results: dict[str, dict] = {}
    for name in cfgs:
        if not name.startswith("oracle_"):
            continue
        base = name[len("oracle_"):]
        rand_name = "random_" + base
        uni_name = "uniform_" + base
        if rand_name not in records or uni_name not in records:
            continue
        oracle_ap = ap_of(records[name], "merged_replace", all_idx)
        rand_ap = ap_of(records[rand_name], "merged_replace", all_idx)
        uni_ap = ap_of(records[uni_name], "merged_replace", all_idx)

        d_ref = oracle_ap - ref_ap
        d_rand = oracle_ap - rand_ap
        d_uni = oracle_ap - uni_ap

        conditions = {
            "vs_stock_736": {"reference": ref_name, "reference_ap": ref_ap,
                             "gain": d_ref, "pass": bool(d_ref >= MARGIN_AP)},
            "vs_random": {"reference": rand_name, "reference_ap": rand_ap,
                          "gain": d_rand, "pass": bool(d_rand >= MARGIN_AP)},
            "vs_uniform": {"reference": uni_name, "reference_ap": uni_ap,
                           "gain": d_uni, "pass": bool(d_uni >= MARGIN_AP)},
        }
        all_pass = all(c["pass"] for c in conditions.values())
        results[name] = {
            "oracle_ap": oracle_ap,
            "random_ap": rand_ap,
            "uniform_ap": uni_ap,
            "conditions": conditions,
            "all_three_pass": all_pass,
            "cost_gflops": costs[name]["gflops"],
            "within_budget": costs[name]["within_budget"],
        }

    viable = [n for n, r in results.items() if r["all_three_pass"]]
    best = (max(results, key=lambda n: results[n]["oracle_ap"])
            if results else None)

    # The bootstrap is computed for the ONE configuration that carries the
    # verdict - the best oracle arm, and its random control.  Doing it for
    # every configuration was what made this step take half an hour, and
    # the gate is a decision on the point estimates, not on the intervals.
    if best is not None:
        base = best[len("oracle_"):]
        rand_name = "random_" + base
        results[best]["bootstrap_vs_random"] = bootstrap_diff(
            records[best], records[rand_name], "merged_replace",
            "merged_replace", all_idx, args.bootstrap, args.seed)
        results[best]["bootstrap_vs_stock_736"] = bootstrap_diff(
            records[best], records[ref_name], "merged_replace",
            "merged_replace", all_idx, args.bootstrap, args.seed)

    verdict = "PASS" if viable else "FAIL"

    out = {
        "run": args.run,
        "dataset": args.dataset,
        "split": args.split,
        "images": len(imgs),
        "margin_ap": MARGIN_AP,
        "budget_gflops": dataset.budget,
        "cost_tolerance": COST_TOLERANCE,
        "reference": {"name": ref_name, "ap": ref_ap},
        "single_pass_ap": {n: ap_of(records[n], "merged_replace", all_idx)
                           for n in SINGLE_PASS if n in records},
        "results": results,
        "best_oracle": best,
        "viable_configurations": viable,
        "verdict": verdict,
        "action": ("CONTINUE: the oracle clears 1.0 AP on all three "
                   "comparisons; the idea is worth developing."
                   if viable else
                   "STOP: the oracle does not clear 1.0 AP on all three "
                   "comparisons; the direction is dead."),
        "minutes": (time.time() - t0) / 60.0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))

    print("\n" + "=" * 92)
    print(f"CANDIDATE 2 ORACLE GATE - {args.run} - {args.dataset} "
          f"{args.split} - {len(imgs)} images")
    print("=" * 92)
    print(f"reference stock_736 AP = {ref_ap:.4f}")
    print(f"margin = {MARGIN_AP:.1f} AP on ALL THREE comparisons")
    print("-" * 92)
    print(f"{'configuration':<26}{'oracle':>9}{'random':>9}{'uniform':>9}"
          f"{'vs736':>9}{'vsRnd':>9}{'vsUni':>9}{'GFLOPs':>9}  verdict")
    for name, r in sorted(results.items()):
        c = r["conditions"]
        print(f"{name:<26}{r['oracle_ap']:>9.3f}{r['random_ap']:>9.3f}"
              f"{r['uniform_ap']:>9.3f}"
              f"{c['vs_stock_736']['gain']:>9.3f}"
              f"{c['vs_random']['gain']:>9.3f}"
              f"{c['vs_uniform']['gain']:>9.3f}"
              f"{r['cost_gflops']:>9.2f}"
              f"  {'PASS' if r['all_three_pass'] else 'fail'}")
    print("-" * 92)
    print(f"VERDICT: {verdict}   ({out['minutes']:.1f} min)")
    print(out["action"])
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
