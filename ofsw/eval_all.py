#!/usr/bin/env python3
"""Re-measure every existing checkpoint with the ONE evaluator.

Why this exists
---------------
    The training runs were evaluated with Ultralytics' default NMS IoU of
    **0.7**, while PROTOCOL.md section 2 (and the weather evaluator) specify
    **0.6**.  Both numbers are "mAP50", but they are not the same
    measurement, so the Phase B table and the Phase E weather table could
    not be compared.

    The weights themselves do not depend on the NMS threshold - only the
    reported metrics do.  So the fix is to re-EVALUATE, not to retrain.
    That is cheap: one validation pass over 548 images per checkpoint.

    This script walks the run registry, rebuilds each model from its
    ``manifest.json`` (or from the variant name), loads ``best.pt`` and
    runs the shared evaluator from ``ofsw.evaluator``.  The results are
    written to ``results/eval/<run>.json``.

    The per-epoch ``results.csv`` files are NOT touched: they are the
    training-time record and remain what they are.  The re-measured
    numbers live in their own file, and ``ofsw.make_tables`` reads those
    files when they exist, so the paper tables are internally consistent.

Usage::

    python3 ofsw/eval_all.py                    # every complete run
    python3 ofsw/eval_all.py --runs p2_s0 haar_none_s0
    python3 ofsw/eval_all.py --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

from ofsw.evaluator import EVAL_KWARGS, describe  # noqa: E402
from ofsw.build import COMPETITOR_MODULES  # noqa: E402
from ofsw.paths import resolve_runs_dir  # noqa: E402
from ofsw.nwd import install_pickle_shim  # noqa: E402
from ofsw.run_queue import (  # noqa: E402
    EPOCHS,
    PATIENCE,
    _early_stopped,
    _run_epoch_budget,
    _run_patience,
    completed_epochs,
)

ROOT = _ROOT
RUNS = resolve_runs_dir(verbose=False)
OUT = ROOT / "results" / "eval"

# The NWD-trained checkpoints pickle a bound method whose name does not
# resolve on a fresh model, so they need the shim installed before any
# checkpoint is loaded.  See ``ofsw.nwd.install_pickle_shim``.
install_pickle_shim()

# The sanity-check runs are not experiments and are not reported.
SANITY = {"overfit", "overfit_noaug", "label_overlay",
          "label_overlay_aitod_phaseD", "_eval_recheck"}


def _run_is_complete(run_dir: Path) -> bool:
    """True if the run directory holds a FINISHED run.

    ``haar_static_s2`` was still training when ``eval_all`` ran, and the
    evaluator happily measured its half-trained ``best.pt`` and wrote the
    number to ``results/eval/``.  The gate prefers the re-measured number
    over the training CSV, so an eval of an unfinished run silently
    replaces a real measurement with a partial one.

    The same reasoning as ``ofsw.gate._run_is_complete`` applies: a run
    counts as finished when it has the manifest that ``train.py`` writes
    only after a clean exit, or - for the legacy runs that predate the
    manifest - when it ran the full epoch count or stopped early by the
    patience rule.

    The epoch count and the patience are the RUN'S OWN, not the
    protocol's.  The AI-TOD extension trains for 250 epochs with
    ``patience=0`` (no early stopping), so those runs are only finished at
    250.  The old code used the protocol's 100 epochs, so a D4 run that
    was still training at epoch 150 was declared FINISHED and its
    mid-training ``best.pt`` was measured - and that partial number then
    overwrote the real one in ``results/eval/``, which is where the gate
    and ``decide.py`` read from.  The same class of defect as the one
    section 9.17 records, moved from the queue into the evaluator.
    """
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return False
    if (run_dir / "manifest.json").exists():
        return True
    budget = _run_epoch_budget(run_dir)
    patience = _run_patience(run_dir)
    target = budget if budget else EPOCHS
    if completed_epochs(csv_path) >= target:
        return True
    if patience is not None and patience <= 0:
        # No early stopping was in force: the run always completes its
        # whole budget, so it has not finished.
        return False
    return _early_stopped(csv_path, patience if patience is not None else PATIENCE)


def _eval_is_stale(run_dir: Path, out_dir: Path) -> bool:
    """True if the stored eval does not match the current ``best.pt``.

    ``eval_all`` wrote ``results/eval/haar_static_s*.json`` at 09:48.  The
    runs were then interrupted, resumed and finished at 10:44, which
    rewrote ``best.pt``.  The stored numbers now describe the *previous*
    training attempt, but nothing records that, so the stale JSON is
    preferred by the gate and by ``make_tables`` as if it were current.

    A stale eval is detected by comparing the modification times of the
    JSON and of the checkpoint it was measured from.
    """
    json_path = out_dir / f"{run_dir.name}.json"
    weights = run_dir / "weights" / "best.pt"
    if not json_path.exists():
        return True
    if not weights.exists():
        return False
    try:
        return weights.stat().st_mtime > json_path.stat().st_mtime
    except OSError:
        return False


def _variant_of(run_dir: Path) -> tuple[str, str]:
    """Return the ``(architecture, gate)`` pair for a run directory.

    The variant is taken from the manifest when there is one, and guessed
    from the run name otherwise (the legacy runs predate the manifest).
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            return data.get("architecture", "stock"), data.get("gate", "none")
        except (OSError, ValueError, KeyError):
            pass

    name = run_dir.name
    base = name.rsplit("_s", 1)[0]
    if base.endswith("aitod"):
        base = base[: -len("aitod")]
    if base.endswith("uavdt"):
        # The UAVDT arms (gap G2) are a dataset axis like ``aitod``: the
        # architecture is unchanged and only the dataset yaml changes.
        # This fallback matters because getting it wrong would evaluate
        # a UAVDT checkpoint on VISDRONE, which would produce a number
        # that is not merely wrong but meaningless - 10 VisDrone classes
        # against a 4-class UAVDT model.
        base = base[: -len("uavdt")]
    if base.endswith("_fog"):
        base = base[: -len("_fog")]
    if base.endswith("_mixed"):
        base = base[: -len("_mixed")]
    if base == "baseline_stock":
        return "stock", "none"
    if base == "stock":
        return "stock", "none"
    if base == "p2":
        return "p2", "none"
    if base == "yolo11_p2":
        return "yolo11_p2", "none"
    if base == "yolo11_p2_haarstem":
        return "yolo11_p2_haarstem", "haar"
    # Phase M Step 1 ceiling probes (name fallback when no manifest):
    # the run NAME keeps the training-only suffix, the architecture is
    # the base kind.
    for _sfx in ("_nwd", "_800", "_1024", "_1280", "_736", "_672"):
        if base.endswith(_sfx):
            core = base[: -len(_sfx)]
            if core in ("baseline_stock", "stock"):
                return "stock", "none"
            if core == "p2":
                return "p2", "none"
            if core == "p2_haarstem":
                # The P2 head behind the lossless stem.  The stem BASIS
                # is not recoverable from the name - the manifest carries
                # it - so "haar" is the default, and it is the basis the
                # Phase P arms use.
                return "p2_haarstem", "haar"
    if base.startswith("p2haarpar_p2p3p4_"):
        # Phase L redesign: the P2 head with wider Haar coverage.
        return "p2haarpar_p2p3p4", base[len("p2haarpar_p2p3p4_"):]
    if base.startswith("p2haarpar_all_"):
        return "p2haarpar_all", base[len("p2haarpar_all_"):]
    if base.startswith("p2haarpar_"):
        # The P2 head with the parallel Haar branch on the backbone.
        return "p2haarpar", base[len("p2haarpar_"):]
    if base == "p2haarpar":
        # Bare name (no gate suffix): the decisive Phase J arm's default.
        return "p2haarpar", "static"
    if base == "stock":
        return "stock", "none"
    if base in COMPETITOR_MODULES:
        # The prior-art modules, reimplemented in ``ofsw.competitors``.
        # The module name is carried in the ``gate`` field because the
        # manifest schema has only ``(architecture, gate)`` - and the
        # module IS the architecture here.
        return "competitor", base
    if base.startswith("haarpar_"):
        # The parallel construction: the conv is kept and a zero-initialised
        # Haar branch is added next to it.
        return "haarpar", base[len("haarpar_"):]
    if base.startswith("haar_"):
        return "haar", base[len("haar_"):]
    return "stock", "none"


def _dataset_of(run_dir: Path) -> Path | None:
    """Return the data yaml a run was trained on, or None for VisDrone.

    The manifest is preferred, then ``args.yaml`` (which Ultralytics
    writes for every run and which records the exact ``data:`` path), and
    finally a guess from the run name.  Getting this wrong would evaluate
    an AI-TOD checkpoint on VisDrone, so the ``args.yaml`` fallback
    matters.
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text()).get("data")
            if data and Path(data).exists():
                return Path(data)
        except (OSError, ValueError, KeyError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            for line in args_yaml.read_text().splitlines():
                if line.startswith("data:"):
                    data = line.split(":", 1)[1].strip()
                    if data and Path(data).exists():
                        return Path(data)
        except OSError:
            pass

    name = run_dir.name
    base = name.rsplit("_s", 1)[0]
    if base.endswith("aitod"):
        p = ROOT / "datasets" / "aitod_phaseD" / "aitod_phaseD.yaml"
        if p.exists():
            return p
    if base.endswith("uavdt"):
        # The UAVDT fallback.  Without it, a UAVDT run whose manifest and
        # args.yaml were both unreadable would be evaluated on VISDRONE -
        # 10 classes against a 4-class model - and the resulting mAP
        # would be reported as if it meant something.  The manifest and
        # args.yaml paths are the primary route and are correct; this is
        # the last-resort path, and it must not silently pick the wrong
        # dataset.
        p = ROOT / "datasets" / "uavdt_yolo" / "uavdt.yaml"
        if p.exists():
            return p
    return ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"


def _nc_of(run_dir: Path, data: Path | None) -> int:
    """The number of classes the run was trained with.

    This MUST come from the dataset, not from a constant.  AI-TOD has 8
    classes and VisDrone has 10.  The first version of this script
    hard-coded ``nc=10``, which silently produced mAP=0.0000 for every
    AI-TOD Haar and P2 checkpoint: the model was rebuilt with a 10-class
    head and the checkpoint's 8-class head could not be loaded into it.

    The dataset yaml is the authority, so it is read from there.
    """
    if data is not None and data.exists():
        try:
            for line in data.read_text().splitlines():
                if line.strip().startswith("nc:"):
                    return int(line.split(":", 1)[1].strip())
        except (OSError, ValueError):
            pass
    return 10


def _train_imgsz_of(run_dir: Path) -> int:
    """The image size a run was TRAINED at, from its manifest.

    Phase M Step 1 trains size arms at 800/1024 px.  A model trained at
    1024 and evaluated at 640 is measured off its operating point, so
    each run is evaluated at its own training size (the gate comparison
    for a size arm is then within-size: stock_800 vs p2_800, both at
    800).  Runs without a manifest predate the size arms and are 640.
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            v = json.loads(manifest.read_text()).get("imgsz")
            if isinstance(v, int) and v > 0:
                return v
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    return 640


def evaluate_run(run_dir: Path, device: str) -> dict | None:
    """Evaluate one run's ``best.pt`` with the shared evaluator."""
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.build import (build_haar_model, build_haarpar_model,
                             build_p2_model, build_p2haarpar_model,
                             build_competitor_model)

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        return None

    data = _dataset_of(run_dir)
    nc = _nc_of(run_dir, data)

    arch, gate = _variant_of(run_dir)
    if arch == "p2":
        model = build_p2_model(None, nc=nc)
    elif arch == "p2_haarstem":
        # Phase P: the P2 head behind the lossless stem.  The
        # architecture is rebuilt from the manifest (the ``gate`` field
        # holds the basis: "haar" or "s2d") and the checkpoint's weights
        # are loaded on top of it.
        from ofsw.p2haarstem import build_p2_haarstem_model

        model = build_p2_haarstem_model(mode=gate, levels=2, nc=nc)
    elif arch == "yolo11_p2":
        # The SECOND family's P2 reference.
        from ofsw.p11haarstem import build_yolo11_p2_model

        model = build_yolo11_p2_model(None, nc=nc)
    elif arch == "yolo11_p2_haarstem":
        # The SECOND family's stem arm.
        from ofsw.p11haarstem import build_yolo11_p2_haarstem_model

        model = build_yolo11_p2_haarstem_model(mode=gate, levels=2, nc=nc)
    elif arch in ("p2slim", "p2side32", "p2side48"):
        from ofsw.p2cheap import build_cheap_p2_model

        model = build_cheap_p2_model(arch, None, nc=nc)
    elif arch == "p2haarpar":
        model = build_p2haarpar_model(None, stages="p2p3", gate=gate, nc=nc)
    elif arch == "p2haarpar_p2p3p4":
        model = build_p2haarpar_model(None, stages="p2p3p4", gate=gate, nc=nc)
    elif arch == "p2haarpar_all":
        model = build_p2haarpar_model(None, stages="all", gate=gate, nc=nc)
    elif arch == "haar":
        model = build_haar_model(None, gate=gate, nc=nc)
    elif arch == "haarpar":
        model = build_haarpar_model(None, gate=gate, nc=nc)
    elif arch == "competitor":
        # The three prior-art modules, reimplemented in
        # ``ofsw.competitors``.  They are PLAIN YOLOv12s variants - no P2
        # head - so the comparison against ``haarpar_static`` is on the
        # same backbone.
        #
        # The manifest records the architecture as ``competitor`` and the
        # module NAME in the ``gate`` field, because the module is not a
        # gate - it is a different downsampling operator - but the
        # manifest schema has only these two fields.
        model = build_competitor_model(None, gate, stages="p2p3", nc=nc)
    else:
        model = attempt_load_one_weight(str(weights))[0].float()

    if arch in ("haar", "haarpar", "p2", "p2haarpar", "p2haarpar_p2p3p4",
                 "p2haarpar_all", "competitor", "p2slim", "p2side32",
                 "p2side48", "p2_haarstem", "yolo11_p2", "yolo11_p2_haarstem"):
        ckpt = attempt_load_one_weight(str(weights))[0]
        model.load(ckpt, verbose=False)

    args = {
        "data": str(data),
        **EVAL_KWARGS,
        # Phase M Step 1 size arms are evaluated at their own training
        # size (see _train_imgsz_of).  The shared evaluator's conf/iou/
        # max_det/split are unchanged - only the image size follows the
        # run, so a 1024-trained model is not measured off its point.
        "imgsz": _train_imgsz_of(run_dir),
        "plots": False,
        "save_json": False,
        "project": str(RUNS),
        "name": "_eval_recheck",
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
        # The evaluator settings, recorded with the measurement.
        #
        # The protocol's single-evaluator authority (conf=0.001,
        # iou=0.6, max_det=300, imgsz=640, split=val) is a claim about
        # every number in the study, and until now it could not be
        # CHECKED from the artifacts: the eval records said which
        # checkpoint they came from and what they scored, but not the
        # settings that produced the score.  A record written with the
        # old training-time evaluator (iou=0.7) and one written with
        # the shared evaluator (iou=0.6) were indistinguishable in the
        # file.
        #
        # The settings are written from the SAME source of truth the
        # measurement used (``ofsw.evaluator``), so the record cannot
        # drift from the run.  The mixed-evaluator check in
        # ``ofsw/final_decision.py`` can then be done on the data
        # instead of on an assumption.
        "evaluator": "shared",
        "conf": EVAL_KWARGS.get("conf"),
        "iou": EVAL_KWARGS.get("iou"),
        "max_det": EVAL_KWARGS.get("max_det"),
        # The size the run was actually MEASURED at, not the shared
        # evaluator's default.  The Phase M Step 1 size arms are trained
        # at 800 / 1024 px and evaluated at their own training size (see
        # ``_train_imgsz_of``), so recording ``EVAL_KWARGS["imgsz"]``
        # (always 640) wrote a number that contradicts the measurement:
        # the artifact claimed a 640 px measurement for a run that was
        # measured at 1024 px.  The record has to describe the run.
        "imgsz": _train_imgsz_of(run_dir),
        "split": EVAL_KWARGS.get("split"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run directory names to evaluate (default: all)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs:
        candidates = [RUNS / r for r in args.runs]
    else:
        candidates = sorted(d for d in RUNS.iterdir()
                            if d.is_dir()
                            and d.name not in SANITY
                            and (d / "weights" / "best.pt").exists())

    print(f"[eval_all] evaluator: {describe()}")
    print(f"[eval_all] {len(candidates)} candidate run(s)")

    results = []
    for run_dir in candidates:
        if not run_dir.exists():
            print(f"[eval_all] {run_dir.name}: missing, skipping")
            continue
        # Only a FINISHED run may be measured.  An unfinished run's
        # best.pt is a mid-training checkpoint, and the number written
        # for it would be preferred by the gate over the training record.
        if not _run_is_complete(run_dir):
            print(f"[eval_all] {run_dir.name}: not a finished run, skipping")
            continue
        # Re-measure when the stored eval no longer matches the checkpoint
        # it was taken from (the run was resumed and retrained after the
        # eval was written).
        if _eval_is_stale(run_dir, out_dir):
            print(f"[eval_all] {run_dir.name}: stored eval is stale, re-measuring")
        t0 = time.time()
        try:
            r = evaluate_run(run_dir, args.device)
        except Exception as exc:  # noqa: BLE001 - one bad run must not stop the rest
            print(f"[eval_all] {run_dir.name}: FAILED ({type(exc).__name__}: {exc})")
            continue
        if r is None:
            print(f"[eval_all] {run_dir.name}: no best.pt, skipping")
            continue
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        (out_dir / f"{run_dir.name}.json").write_text(json.dumps(r, indent=2))
        print(f"[eval_all] {run_dir.name:<26} mAP50={r['map50']:.4f}  "
              f"mAP50-95={r['map50_95']:.4f}  P={r['precision']:.4f}  "
              f"R={r['recall']:.4f}  ({r['seconds']}s)")

    summary = out_dir / "summary.json"
    # The summary is the union of EVERY run that has been measured, not
    # just the runs this invocation happened to measure.
    #
    # The old code wrote ``results`` - the list built during THIS run -
    # so ``eval_all.py --runs haarpar_none_s0`` replaced a 22-run summary
    # with a ONE-run summary.  Every subsequent single-run invocation (and
    # the shard script runs it once per run) did the same, so the file
    # ended up describing only the last run measured.  It is the natural
    # place to look for "all the numbers", so it must be complete.
    #
    # The per-run files in ``results/eval/<run>.json`` were always
    # complete and correct; only this roll-up was wrong.  So the roll-up
    # is now REBUILT from those per-run files, which are the source of
    # truth, and the previous summary is only used for runs whose
    # per-run file is missing.
    merged: dict[str, dict] = {}
    for f in sorted(out_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and "run" in rec:
            merged[rec["run"]] = rec
    try:
        for old in json.loads(summary.read_text()):
            merged.setdefault(old["run"], old)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for r in results:
        merged[r["run"]] = r

    # A STALE evaluation of a run that is no longer finished is DROPPED.
    #
    # The per-run files are the source of truth, and they persist across
    # invocations.  A run that was measured when it was finished, and has
    # since been retrained (the D4 queue deleted it and started it again),
    # keeps its old evaluation file - and that file holds the number of
    # the OLD training attempt.  ``make_tables`` prefers the re-measured
    # number over the training record, so the stale file silently takes
    # the place of the new measurement.
    #
    # ``p2aitod_s2`` and ``stockaitod_s0`` were measured at 14 and 20
    # epochs of their previous attempt, and the table showed those
    # numbers next to runs that had had 250.  The evaluations were also
    # STALE in the other direction: ``_eval_is_stale`` compares the
    # checkpoint's mtime with the JSON's, and the new attempt's
    # ``best.pt`` was written after the old JSON, so the run was
    # correctly flagged as stale and skipped - which left the stale file
    # in place.
    #
    # So a run that is not finished must have NO evaluation: it is not a
    # measurement of anything.
    dropped: list[str] = []
    for name in list(merged):
        run_dir = RUNS / name
        if not run_dir.exists():
            continue
        if _run_is_complete(run_dir):
            continue
        dropped.append(name)
        del merged[name]
        stale_file = out_dir / f"{name}.json"
        if stale_file.exists():
            stale_file.unlink()
    if dropped:
        print(f"[eval_all] dropped {len(dropped)} stale evaluation(s) of runs "
              f"that are not finished: {', '.join(sorted(dropped)[:8])}"
              f"{' ...' if len(dropped) > 8 else ''}")

    summary_rows = [merged[k] for k in sorted(merged)]
    summary.write_text(json.dumps(summary_rows, indent=2))
    print(f"[eval_all] wrote {summary} ({len(summary_rows)} runs, "
          f"{len(results)} measured in this invocation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
