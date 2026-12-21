#!/usr/bin/env python3
"""Evaluate the headline arms on VisDrone test-dev - ONCE, at the very end.

Why this exists
---------------
    Every number in the study so far is on ``val``.  That is correct
    practice for model selection, but it leaves two things unanswered
    that a reviewer will ask:

    1. do the selected models hold on a held-out split, or was some of
       the val performance an artefact of the selection itself?
    2. the protocol (PROTOCOL.md section 2) says the test split is
       touched **once, at the very end**.  That has not happened, so
       the protocol's own promise is currently unkept.

    This script is that one touch.

The rules, which are the whole point
------------------------------------
    * **The arms and the seeds are fixed in advance**, in
      ``ofsw/phaseN_plan.md`` Step N1.  Nothing is selected here.
    * **No tuning.**  The evaluator is the shared one, unchanged; only
      ``split`` changes from ``val`` to ``test-dev``.
    * **Whatever comes out is reported.**  There is no second look.

    The point of a held-out measurement is that it can come out worse.
    A script that re-ran until the number looked good would not be a
    held-out measurement, it would be a search - and the whole value of
    the exercise would be gone.

What it writes
--------------
    ``results/testdev/<run>.json`` - one record per arm, carrying the
    same fields as the val records so the two can be compared directly,
    plus the val number for the same checkpoint, so the val-to-test-dev
    gap is visible in the artifact itself and not only in the prose.

    ``results/testdev/summary.json`` - the roll-up.

    ``results/testdev/TESTDEV.md`` - the table.

Usage::

    python3 ofsw/eval_testdev.py
    python3 ofsw/eval_testdev.py --device 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

from ofsw.evaluator import EVAL_KWARGS, describe  # noqa: E402
from ofsw.paths import resolve_runs_dir  # noqa: E402
from ofsw.nwd import install_pickle_shim  # noqa: E402

ROOT = _ROOT
RUNS = resolve_runs_dir(verbose=False)
OUT = ROOT / "results" / "testdev"

#: The split this script touches.  It is the ONE touch.
#:
#: Ultralytics names the split by its KEY IN THE DATASET YAML, and the
#: VisDrone yaml declares ``test: images/test-dev``.  So the split
#: argument is ``test`` and the directory it resolves to is the
#: test-dev one.  The name is recorded in the artifact as ``test-dev``,
#: because that is what the split IS - the yaml key and the directory
#: name disagree, and only the directory name tells a reader which
#: images were measured.
SPLIT = "test"
SPLIT_NAME = "test-dev"

#: The file that holds the arm set.  It is committed to git BEFORE the
#: split is read, so the decision of what is measured cannot be made
#: after seeing the numbers.  See the file for the rules.
ARMS_FILE = ROOT / "ofsw" / "testdev_arms.json"

#: The fallback arm set, used ONLY if the committed file is missing or
#: unreadable.  It is the Phase-N set, which is what the script used
#: before the file existed.
FALLBACK_ARMS: dict[str, tuple[int, ...]] = {
    "baseline_stock": (0, 1, 2),
    "haarpar_static": (0, 1, 2),
    "p2": (0, 1, 2),
    "stock_800": (0, 1, 2),
    "stock_1024": (0, 1, 2),
}


def _arms_from_file() -> dict[str, tuple[int, ...]]:
    """The arm set, read from the committed file.

    A missing file is a hard error, not a silent fallback: the whole
    point of the committed file is that the arm set is fixed in advance
    and recorded, so a run that cannot see it must not proceed on a
    different set.
    """
    try:
        data = json.loads(ARMS_FILE.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"[testdev] FATAL: the committed arm set {ARMS_FILE} could not "
            f"be read ({type(exc).__name__}: {exc}).  The arm set has to "
            f"be fixed in advance, so this run does not proceed."
        ) from exc
    arms = data.get("arms")
    if not isinstance(arms, dict) or not arms:
        raise SystemExit(
            f"[testdev] FATAL: {ARMS_FILE} has no 'arms' mapping.  The "
            f"arm set has to be fixed in advance, so this run does not "
            f"proceed."
        )
    out: dict[str, tuple[int, ...]] = {}
    for name, seeds in arms.items():
        if not isinstance(seeds, (list, tuple)) or not seeds:
            raise SystemExit(
                f"[testdev] FATAL: the arm {name} in {ARMS_FILE} has no "
                f"seeds.  The arm set has to be fixed in advance, so this "
                f"run does not proceed."
            )
        out[name] = tuple(int(s) for s in seeds)
    split = data.get("split")
    if split and split != SPLIT_NAME:
        raise SystemExit(
            f"[testdev] FATAL: {ARMS_FILE} declares the split {split!r}, "
            f"but this script reads {SPLIT_NAME!r}.  The file and the "
            f"script must agree about which split is touched."
        )
    return out


ARMS: dict[str, tuple[int, ...]] = _arms_from_file()

install_pickle_shim()


def _val_records() -> dict[str, dict]:
    """The val evaluation records, keyed by run name."""
    out: dict[str, dict] = {}
    p = ROOT / "results" / "eval" / "summary.json"
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return out
    for rec in data if isinstance(data, list) else []:
        if isinstance(rec, dict) and "run" in rec:
            out[rec["run"]] = rec
    return out


def evaluate_run(run_dir: Path, device: str, batch_override: int = 0) -> dict | None:
    """Evaluate one run's ``best.pt`` on the test-dev split."""
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.build import (build_haar_model, build_haarpar_model,
                             build_p2_model, build_competitor_model)
    from ofsw.eval_all import (_dataset_of, _nc_of, _train_imgsz_of,
                               _variant_of)

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        return None

    data = _dataset_of(run_dir)
    nc = _nc_of(run_dir, data)
    arch, gate = _variant_of(run_dir)

    if arch == "p2":
        model = build_p2_model(None, nc=nc)
    elif arch == "p2_haarstem":
        # Phase P/Q: the P2 head behind the lossless stem.  The
        # architecture is rebuilt from the manifest (the ``gate`` field
        # holds the basis: "haar" or "s2d") and the checkpoint's weights
        # are loaded on top of it - the same path ofsw/eval_all.py uses,
        # so the test-dev measurement and the val measurement are the
        # same measurement with a different split.
        from ofsw.p2haarstem import build_p2_haarstem_model

        model = build_p2_haarstem_model(mode=gate, levels=2, nc=nc)
    elif arch in ("p2slim", "p2side32", "p2side48"):
        from ofsw.p2cheap import build_cheap_p2_model

        model = build_cheap_p2_model(arch, None, nc=nc)
    elif arch == "haar":
        model = build_haar_model(None, gate=gate, nc=nc)
    elif arch == "haarpar":
        model = build_haarpar_model(None, gate=gate, nc=nc)
    elif arch == "competitor":
        model = build_competitor_model(None, gate, stages="p2p3", nc=nc)
    else:
        model = attempt_load_one_weight(str(weights))[0].float()

    if arch in ("haar", "haarpar", "p2", "competitor", "p2slim",
                 "p2side32", "p2side48", "p2_haarstem"):
        ckpt = attempt_load_one_weight(str(weights))[0]
        model.load(ckpt, verbose=False)

    # ONLY the split differs from the shared evaluator.  conf, iou,
    # max_det and the arm's own image size are exactly what every val
    # number used, so the two measurements differ in the DATA and in
    # nothing else.
    #
    # The BATCH is the one thing that does differ, and it cannot: the
    # shared evaluator's batch of 16 is sized for 640 px, and at 1024 px
    # it does not fit on a 24 GB card that already has another job on
    # it.  Batch size does not change the metrics - validation is
    # per-image (no batch statistics, NMS is per-image), so the same
    # checkpoint at the same size gives the same numbers at any batch.
    # It is scaled down here only so that the measurement fits, and the
    # value used is recorded in the artifact so a reader can see it.
    imgsz = _train_imgsz_of(run_dir)
    batch = EVAL_KWARGS["batch"]
    if imgsz > 640:
        batch = max(1, batch * 640 // imgsz)
    if batch_override:
        batch = batch_override
    args = {
        "data": str(data),
        "conf": EVAL_KWARGS["conf"],
        "iou": EVAL_KWARGS["iou"],
        "max_det": EVAL_KWARGS["max_det"],
        "imgsz": imgsz,
        "batch": batch,
        "split": SPLIT,
        "plots": False,
        "save_json": False,
        "project": str(RUNS),
        "name": "_testdev_eval",
        "exist_ok": True,
        "verbose": False,
        "device": device,
        "half": False,
        "save_txt": False,
        "save_hybrid": False,
        "rect": False,
        "single_cls": False,
        "classes": None,
        "agnostic_nms": False,
        "augment": False,
        "task": "detect",
        "mode": "val",
        "model": str(weights),
        "dnn": False,
        "nms": False,
        "stream_buffer": False,
        "save_conf": False,
        "save_crop": False,
        "show": False,
        "show_labels": False,
        "show_conf": False,
        "show_boxes": False,
        "line_width": None,
        "format": "torchscript",
        "keras": False,
        "optimize": False,
        "int8": False,
        "dynamic": False,
        "simplify": True,
        "opset": None,
        "workspace": None,
        "seed": 0,
    }
    validator = DetectionValidator(args=args)
    metrics = validator(model=model)
    box = getattr(metrics, "box", None)
    if box is None:
        box = validator.metrics.box
    return {
        "run": run_dir.name,
        "architecture": arch,
        "gate": gate,
        "nc": nc,
        "data": str(data),
        "weights": str(weights),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "evaluator": "shared",
        "conf": EVAL_KWARGS["conf"],
        "iou": EVAL_KWARGS["iou"],
        "max_det": EVAL_KWARGS["max_det"],
        "imgsz": imgsz,
        "batch": batch,
        "split": SPLIT_NAME,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="override the fixed arm list (for debugging only; "
                         "the paper's numbers come from the fixed list)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="re-run only these RUN names (e.g. stock_1024_s0). "
                         "Used to fill in a run that failed on a busy GPU; "
                         "the arm list is unchanged, so this cannot change "
                         "which arms are reported.")
    ap.add_argument("--batch", type=int, default=0,
                    help="override the evaluation batch size (0 = the "
                         "shared evaluator's, scaled down by resolution). "
                         "Validation is per-image, so the batch does not "
                         "change the metrics; it only has to fit in memory.")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    arms = ARMS if args.arms is None else {
        a: ARMS.get(a, (0, 1, 2)) for a in args.arms}

    print(f"[testdev] evaluator: {describe()}  split={SPLIT_NAME}")
    print(f"[testdev] arms: {arms}")

    val_recs = _val_records()
    results: list[dict] = []

    # Which runs this invocation is responsible for.  With ``--only`` the
    # set is narrowed; without it, every run of every arm is done.
    wanted: set[str] | None = None
    if args.only:
        wanted = set(args.only)
        print(f"[testdev] restricted to: {sorted(wanted)}")

    for variant, seeds in arms.items():
        for seed in seeds:
            run_dir = RUNS / f"{variant}_s{seed}"
            name = run_dir.name
            if wanted is not None and name not in wanted:
                continue
            if not run_dir.exists():
                print(f"[testdev] {name}: missing, skipping")
                continue
            t0 = time.time()
            try:
                rec = evaluate_run(run_dir, args.device, args.batch)
            except Exception as exc:  # noqa: BLE001 - one arm must not stop the rest
                print(f"[testdev] {name}: FAILED ({type(exc).__name__}: {exc})")
                continue
            if rec is None:
                print(f"[testdev] {name}: no best.pt, skipping")
                continue
            rec["seconds"] = round(time.time() - t0, 1)

            # The val number for the SAME checkpoint, so the gap is in the
            # artifact and not only in the prose.
            v = val_recs.get(name)
            if v is not None:
                rec["val_map50_95"] = float(v["map50_95"])
                rec["val_map50"] = float(v["map50"])
                rec["delta_map50_95"] = rec["map50_95"] - rec["val_map50_95"]

            (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))
            results.append(rec)
            gap = (f"  (val {rec['val_map50_95']:.4f}, "
                   f"delta {rec['delta_map50_95'] * 100:+.2f} AP)"
                   if "val_map50_95" in rec else "")
            print(f"[testdev] {name:<26} mAP50={rec['map50']:.4f}  "
                  f"mAP50-95={rec['map50_95']:.4f}  ({rec['seconds']}s){gap}")

    # ---- the roll-up ------------------------------------------------
    #
    # The roll-up is built from EVERY per-run file in the directory, not
    # only from the runs this invocation measured.  A re-run of one
    # failed arm must not drop the other eleven arms from the summary.
    from collections import defaultdict

    merged: dict[str, dict] = {}
    for f in sorted(OUT.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and "run" in rec:
            merged[rec["run"]] = rec
    for r in results:
        merged[r["run"]] = r

    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in merged.values():
        by_variant[r["run"].rsplit("_s", 1)[0]].append(r)

    summary = []
    for variant in sorted(by_variant):
        rs = by_variant[variant]
        m95 = [r["map50_95"] for r in rs]
        m50 = [r["map50"] for r in rs]
        vm = [r["val_map50_95"] for r in rs if "val_map50_95" in r]
        summary.append({
            "variant": variant,
            "n": len(rs),
            "imgsz": rs[0]["imgsz"],
            "map50_95_mean": statistics.mean(m95),
            "map50_95_sd": (statistics.stdev(m95) if len(m95) > 1 else 0.0),
            "map50_mean": statistics.mean(m50),
            "val_map50_95_mean": (statistics.mean(vm) if vm else None),
            "seeds": sorted(int(r["run"].rsplit("_s", 1)[1]) for r in rs),
            "split": SPLIT_NAME,
        })

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- the table --------------------------------------------------
    lines = [
        "# VisDrone test-dev — the one touch",
        "",
        "Generated by `ofsw/eval_testdev.py`.  Every number is read from",
        "`results/testdev/`, which was written by the shared evaluator with",
        f"`{describe()} split={SPLIT_NAME}`.",
        "",
        "**The arms and the seeds were fixed in advance**, in the committed",
        "file `ofsw/testdev_arms.json`, and nothing was tuned.  This split",
        "was touched once, at the end of the study, as the protocol requires.",
        "",
        "| arm | input | n | mAP50-95 (test-dev) | mAP50-95 (val) | delta (AP) |",
        "|---|---|---|---|---|---|",
    ]
    for s in summary:
        gap = ("n/a" if s["val_map50_95_mean"] is None
               else f"{(s['map50_95_mean'] - s['val_map50_95_mean']) * 100:+.2f}")
        vm = ("n/a" if s["val_map50_95_mean"] is None
              else f"{s['val_map50_95_mean']:.4f}")
        sd = (f" ± {s['map50_95_sd']:.4f}" if s["n"] > 1 else "")
        lines.append(
            f"| `{s['variant']}` | {s['imgsz']} | {s['n']} | "
            f"{s['map50_95_mean']:.4f}{sd} | {vm} | {gap} |")

    lines += [
        "",
        "## How to read this",
        "",
        "This is an **out-of-sample confirmation**, not a replacement.  The",
        "study's model selection, its gates and its claims were all decided on",
        "`val`; these numbers were produced afterwards, from checkpoints that",
        "were already fixed.  A negative delta is a real and reportable",
        "finding — it is what a held-out split is for — and nothing here is",
        "re-selected on the strength of it.",
        "",
        "The comparison across ARMS is the like-for-like one: every arm is",
        "measured with the same evaluator on the same images at the same",
        "image size it was trained at.",
        "",
    ]
    (OUT / "TESTDEV.md").write_text("\n".join(lines))

    print(f"[testdev] wrote {OUT}/summary.json and {OUT}/TESTDEV.md "
          f"({len(merged)} run(s), {len(results)} measured in this invocation)")
    for s in summary:
        print(f"  {s['variant']:<22} n={s['n']} "
              f"test-dev={s['map50_95_mean']:.4f} "
              f"val={(s['val_map50_95_mean'] or 0):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
