#!/usr/bin/env python3
"""Paper 2 plan B: both arms on every seed of one checkpoint family.

WHY THIS EXISTS
---------------
    The R2 number rests on one two-pass training seed.  This script
    measures, for one seed, the two-pass method (g576_t384_x2var1, the
    frozen replace merge - NOT border weighting) and its control
    uniform_672 on the SAME checkpoint, so the two arms are paired by
    seed.  It is committed BEFORE the s1/s2 training runs and first
    reproduces the recorded s0 number.

WHAT IT REPORTS
---------------
    For each requested seed: the method's AP, the control's AP and their
    difference, on the full VisDrone val split (548 images), plus half A
    and half B separately.  Every seed is written to the artifact,
    whatever the outcome.

    It refuses to start if the checkpoint is missing, so a crashed
    training run can never be silently scored from a half-written
    weights file.

Usage::
    python3 -m ofsw.paper2_seed_eval --seeds 0 --device 2          # check
    python3 -m ofsw.paper2_seed_eval --seeds 0 1 2 --device 2      # report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402
import torch  # noqa: E402

from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.phaseR_r2 import CONFIGS, ap_of, measure_image  # noqa: E402

METHOD = "g576_t384_x2var1"
BUDGET_GFLOPS = 33.57
#: The recorded s0 value this script must reproduce before any new seed is
#: reported (results/phaseR_r2_method.json, full val, merged_replace).
S0_METHOD = 24.4779
S0_CONTROL = 25.821


def eval_seed(seed: int, device, conf, iou, max_det, dataset, split="val"):
    run = f"tilemix_736_s{seed}"
    w = _ROOT / "runs" / run / "weights" / "best.pt"
    if not w.exists():
        raise SystemExit(f"[seed] MISSING checkpoint {w} - not scoring a "
                         f"half-written run")
    from ofsw.flops import gflops_or_raise
    from ultralytics.nn.tasks import attempt_load_one_weight
    import copy
    model = attempt_load_one_weight(str(w))[0].float().to(device).eval()
    cpu_model = copy.deepcopy(model).cpu()
    cfg = dict(CONFIGS[METHOD])
    cfg.update({"tile_gflops": gflops_or_raise(cpu_model, cfg["tile_size"]),
                "global_gflops": gflops_or_raise(cpu_model, cfg["global_size"]),
                "budget_gflops": BUDGET_GFLOPS, "budget_tolerance": 0.05})
    uni = {"global_size": 672, "tile_size": 0, "grid": 0}
    imgs = sorted(dataset.images(split))
    recs = []
    t0 = time.time()
    for i, ip in enumerate(imgs):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        lab = dataset.label_dir(split) / (ip.stem + ".txt")
        rec = measure_image(model, img, lab, cfg, device, conf, iou, max_det)
        for k, v in measure_image(model, img, lab, uni, device, conf,
                                  iou, max_det)["arms"].items():
            rec["arms"][f"uni_{k}"] = v
        recs.append(rec)
        if (i + 1) % 100 == 0:
            print(f"[seed] {run}: {i+1}/{len(imgs)} ({time.time()-t0:.0f}s)",
                  flush=True)
    idx = list(range(len(recs)))
    a = list(range(0, len(recs), 2))
    b = list(range(1, len(recs), 2))
    out = {"run": run, "seed": seed, "images": len(recs),
           "method_arm": METHOD, "merge": "replace (the frozen R2 merge)",
           "full": {"method": round(ap_of(recs, "merged_replace", idx), 4),
                    "control": round(ap_of(recs, "uni_merged_nms", idx), 4)},
           "half_A": {"method": round(ap_of(recs, "merged_replace", a), 4),
                      "control": round(ap_of(recs, "uni_merged_nms", a), 4)},
           "half_B": {"method": round(ap_of(recs, "merged_replace", b), 4),
                      "control": round(ap_of(recs, "uni_merged_nms", b), 4)}}
    out["full"]["difference"] = round(out["full"]["method"]
                                      - out["full"]["control"], 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="2")
    ap.add_argument("--out", default=str(_ROOT / "results" / "paper2_seeds.json"))
    ap.add_argument("--append", action="store_true",
                    help="merge into an existing artifact instead of overwriting")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                         EVAL_KWARGS["max_det"])
    dataset = get_dataset("visdrone")
    results = {}
    for s in args.seeds:
        results[str(s)] = eval_seed(s, device, conf, iou, max_det, dataset)
    if 0 in args.seeds:
        got = results["0"]["full"]
        ok = (abs(got["method"] - S0_METHOD) < 0.01
              and abs(got["control"] - S0_CONTROL) < 0.01)
        print(f"[seed] s0 check: method {got['method']} (recorded {S0_METHOD}), "
              f"control {got['control']} (recorded {S0_CONTROL}) -> "
              f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("[seed] s0 does not reproduce - stop")
    out_path = Path(args.out)
    data = {}
    if args.append and out_path.exists():
        data = json.loads(out_path.read_text())
    data.update(results)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    for s, r in results.items():
        f = r["full"]
        print(f"[seed] s{s}: method {f['method']:.4f}  control {f['control']:.4f}  "
              f"diff {f['difference']:+.4f}")
    print(f"[seed] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
