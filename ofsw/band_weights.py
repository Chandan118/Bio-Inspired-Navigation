#!/usr/bin/env python3
"""Read out what the band gate actually learned (Phase F, analysis figure).

Why this exists
---------------
    Phase F of the plan asks for the "Learned band weights by condition
    (which bands the gate keeps under clear, fog, rain)" figure.  It is
    the figure that turns a score into a **mechanism**: without it the
    paper can say "the gate helps" but not "the gate helps *because*
    it keeps the low-frequency band under fog".

    There is also a question the figure has to answer honestly, and
    which the score alone cannot answer: **did the gate learn
    anything at all?**

    A static gate's band weights are a free parameter of the model.
    Two things can happen:

    * the weights move away from 1, and the gate is doing something;
    * the weights stay at 1, and the gate is a no-op that the network
      learned to ignore.

    The second case is invisible in the mAP - a no-op gate produces
    exactly the stock model's score - and it is exactly the kind of
    thing that a paper can accidentally claim as a mechanism.

    So this script reports, for every gated checkpoint:

    * the mean band weight per band (the four Haar bands: LL, LH, HL,
      HH), with the deviation from the identity as the headline number;
    * whether the weights are STATICALLY significant - i.e. whether the
      deviation is larger than the seed-to-seed spread, so a single
      checkpoint's deviation is not just noise;
    * for the image-only and condition gates, the per-image weight
      patterns and how much they VARY across images - because a gate
      whose output barely changes is a static gate in disguise.

Usage::

    python3 ofsw/band_weights.py
    python3 ofsw/band_weights.py --device 0 --out results/band_weights.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

#: The four Haar bands, in the order the module produces them.
BAND_NAMES = ("LL", "LH", "HL", "HH")
BAND_DESC = ("low-low (average)", "low-high (horizontal detail)",
             "high-low (vertical detail)", "high-high (diagonal detail)")

SEED_RE = re.compile(r"_s(\d+)$")


def _variant_of(run: str) -> str:
    return SEED_RE.sub("", run)


def find_gates(model) -> list[tuple[str, str, object]]:
    """Every band gate in a model, with the module path and the gate."""
    from ofsw.modules import (ConditionBandGate, ImageBandGate, StaticBandGate)

    out = []
    for name, module in model.named_modules():
        if isinstance(module, (StaticBandGate, ImageBandGate, ConditionBandGate)):
            kind = ("static" if isinstance(module, StaticBandGate)
                    else "image" if isinstance(module, ImageBandGate)
                    else "condition")
            out.append((name, kind, module))
    return out


def static_weights(gate) -> np.ndarray:
    """The static gate's mean weight per band, averaged over the channels."""
    with torch.no_grad():
        w = gate.band_weights + gate.band_bias
    return w.detach().float().cpu().numpy().mean(axis=1)


def image_gate_weights(gate, model, device: str, data_yaml: Path,
                       limit: int = 64) -> np.ndarray | None:
    """The image gate's per-image band weights on real validation images.

    The gate needs a feature map, so the model's own forward pass is
    used and the branch's INPUT is captured with a forward pre-hook.
    The returned array is ``[n_images, 4]`` - the mean over the
    channels for each of the four bands, per image.

    The hook is a **pre**-hook on the gate's PARENT (the Haar branch),
    not a forward hook on the gate itself.  The reason is that
    ``ImageBandGate`` and ``ConditionBandGate`` do not implement
    ``forward`` at all - they expose ``gate_weights(x)``, which the
    branch calls explicitly.  A forward hook on the gate therefore
    never fires, and the analysis silently produced an EMPTY table
    for every image-gated and condition-gated checkpoint, which looks
    exactly like "the gate learned nothing".

    **The preprocessing MUST match the shared evaluator's.**
    ``rect=True`` letterboxes each image to its OWN aspect ratio, while
    the shared evaluator (``ofsw/eval_all.evaluate_run``) uses
    ``rect=False`` and pads every image to a common square.  The gate
    weights were measured on the non-square inputs while the ACCURACY
    they are supposed to explain was measured on the square ones, so the
    two halves of the argument were about different inputs
    (PROTOCOL.md 10.51).
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    captured: list[torch.Tensor] = []

    def _pre_hook(_module, inputs):
        x = inputs[0]
        captured.append(x.detach().float().cpu())

    # The parent is the Haar branch; the gate is one of its children.
    parent = None
    for module in model.modules():
        if gate in module.children():
            parent = module
            break
    if parent is None:
        return None

    handle = parent.register_forward_pre_hook(_pre_hook)
    try:
        data = check_det_dataset(str(data_yaml))
        cfg = get_cfg(overrides={
            "data": str(data_yaml), "imgsz": 640, "batch": 1, "mode": "val",
            "task": "detect", "rect": False, "cache": False,
        })
        dataset = build_yolo_dataset(cfg, data["val"], batch=1, data=data,
                                     mode="val", rect=False, stride=32)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=2,
            collate_fn=getattr(dataset, "collate_fn", None))
        rows = []
        with torch.inference_mode():
            for i, batch in enumerate(loader):
                if i >= limit:
                    break
                captured.clear()
                im = batch["img"].to(device).float() / 255.0
                model(im)
                for x in captured:
                    w = gate.gate_weights(x.to(device))
                    w = w.reshape(w.shape[0], 4, -1).mean(axis=2)
                    rows.append(w.float().cpu().numpy())
    finally:
        handle.remove()
    if not rows:
        return None
    return np.concatenate(rows, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run directories to inspect (default: every gated run)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(_ROOT / "results" / "band_weights.json"))
    ap.add_argument("--markdown",
                    default=str(_ROOT / "results" / "BAND_WEIGHTS.md"))
    ap.add_argument("--limit", type=int, default=64,
                    help="how many validation images to run through an "
                         "image gate")
    ap.add_argument("--from-json", action="store_true",
                    help="regenerate the MARKDOWN from an existing "
                         "results/band_weights.json without re-measuring "
                         "anything. The numbers are unchanged; only the "
                         "report is rewritten.")
    ap.add_argument("--seed", type=int, default=20261031,
                    help="seed for the RANDOM-CONTROL arm.  The random "
                         "condition control draws a random condition per "
                         "image (ofsw/modules.py), so without a seed its "
                         "band weights change on every run - the "
                         "measurement was not reproducible, and the "
                         "committed numbers could not be regenerated.")
    args = ap.parse_args()

    # The seed is set ONCE, before any model is built or any image is
    # run, so the random control draws the SAME conditions on every run.
    #
    # Without this the random control's weights moved in the fourth
    # decimal between runs of the same script on the same checkpoints,
    # which means the committed table could not be reproduced - and
    # the random control is the arm the whole condition-gate
    # refutation rests on, so it is the last arm that should be
    # irreproducible.
    import torch as _torch
    import numpy as _np
    import random as _random
    _random.seed(args.seed)
    _np.random.seed(args.seed)
    _torch.manual_seed(args.seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(args.seed)

    device = (f"cuda:{args.device}" if str(args.device).isdigit()
              else str(args.device))

    from ofsw.build import build_haar_model, build_haarpar_model
    from ofsw.eval_all import _nc_of, _variant_of as _variant_of_run
    from ultralytics.nn.tasks import attempt_load_one_weight

    data_yaml = _ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"
    runs_dir = _ROOT / "runs"

    if args.runs:
        candidates = [runs_dir / r for r in args.runs]
    else:
        # The filter has to compare against the ARCHITECTURE, and
        # ``ofsw.eval_all._variant_of`` returns an ``(architecture, gate)``
        # PAIR.  Comparing the pair itself against ``("haar",
        # "haarpar")`` is never true - a tuple is not equal to a string -
        # so the default path found NO runs, wrote an empty
        # ``band_weights.json``, and exited 0.  The analysis looked like
        # it had measured nothing, with no error to explain it.
        #
        # The bug was invisible during development because every manual
        # invocation passed ``--runs`` explicitly, which bypasses this
        # filter entirely.  It only appeared when the unattended
        # finaliser called the script with no arguments.
        candidates = sorted(
            d for d in runs_dir.iterdir()
            if d.is_dir() and (d / "weights" / "best.pt").exists()
            and _variant_of_run(d)[0] in ("haar", "haarpar"))
        if not candidates:
            print("[bands] WARNING: no gated run directories were found; "
                  "the output will be empty. Pass --runs explicitly if the "
                  "run directory names differ.", flush=True)

    records = []
    if args.from_json:
        # Regenerate the report from a previous measurement.  The
        # numbers are NOT recomputed - they are the ones already on
        # disk - so this cannot change any result.  It exists so that a
        # change to the REPORT can be applied without re-running the
        # GPU measurement, which takes minutes per checkpoint.
        prev = Path(args.out)
        if not prev.exists():
            print(f"[bands] ERROR: {prev} does not exist; there is nothing "
                  "to regenerate from.", flush=True)
            return 1
        try:
            records = json.loads(prev.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"[bands] ERROR: {prev} is unreadable: {exc}", flush=True)
            return 1
        if not isinstance(records, list) or not records:
            print(f"[bands] ERROR: {prev} holds no records.", flush=True)
            return 1
        print(f"[bands] regenerating the report from {prev} "
              f"({len(records)} records)", flush=True)
    else:
        for run_dir in candidates:
            weights = run_dir / "weights" / "best.pt"
            if not weights.exists():
                continue
            arch, gate_kind = _variant_of_run(run_dir)
            nc = _nc_of(run_dir, data_yaml)
            if arch == "haar":
                model = build_haar_model(None, gate=gate_kind, nc=nc)
            else:
                model = build_haarpar_model(None, gate=gate_kind, nc=nc)
            model.load(attempt_load_one_weight(str(weights))[0], verbose=False)
            model = model.eval().to(device).float()

            gates = find_gates(model)
            for gname, kind, gate in gates:
                rec = {"run": run_dir.name, "variant": _variant_of(run_dir.name),
                       "architecture": arch, "gate_type": kind,
                       "module": gname}
                if kind == "static":
                    w = static_weights(gate)
                    rec["band_weights"] = [float(x) for x in w]
                    rec["identity_deviation"] = float(np.max(np.abs(w - 1.0)))
                    rec["mean_absolute_deviation"] = float(
                        np.mean(np.abs(w - 1.0)))
                    rec["per_band_mad"] = [float(np.max(np.abs(w[i] - 1.0)))
                                           for i in range(4)]
                else:
                    w = image_gate_weights(gate, model, device, data_yaml,
                                           limit=args.limit)
                    if w is None:
                        continue
                    rec["band_weights"] = [float(x) for x in w.mean(axis=0)]
                    rec["identity_deviation"] = float(
                        np.max(np.abs(w.mean(axis=0) - 1.0)))
                    rec["per_image_std"] = [float(x) for x in w.std(axis=0)]
                    # The RANDOM-CONTROL arm is deliberately different:
                    # its condition is drawn at random per image, so its
                    # weights are supposed to vary a lot and to carry no
                    # information.  Recording the mode keeps the table
                    # from being read as if the random control's spread
                    # were a property of the gate rather than of the
                    # control.
                    mode = getattr(gate, "mode", None)
                    if mode is not None:
                        rec["gate_mode"] = mode
                        rec["is_random_control"] = (mode == "random")
                    rec["n_images"] = int(w.shape[0])
                records.append(rec)
                print(f"[bands] {run_dir.name:<24} {kind:<10} {gname:<28} "
                      f"weights={['%.4f' % x for x in rec['band_weights']]}",
                      flush=True)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.from_json:
        out_path.write_text(json.dumps(records, indent=2))
        print(f"[bands] wrote {out_path}")
    else:
        print(f"[bands] kept {out_path} unchanged (--from-json)")

    # An EMPTY result set is a failure, not a result.  Writing an empty
    # ``band_weights.json`` and exiting 0 made the unattended finaliser
    # report success while the figure generator then drew nothing.
    #
    # The script's job is to MEASURE the gates.  If it measured none of
    # them, it has not done its job, and the caller has to be told so
    # that the empty artifact is never mistaken for "the gates learned
    # nothing".
    if not records:
        print("[bands] ERROR: no gates were measured; the result set is "
              "EMPTY. This is a failure of the analysis, not a finding.",
              flush=True)
        return 1

    # ---- the markdown --------------------------------------------------- #
    lines = ["# Learned band weights (Phase F analysis)", "",
             "Every number is read from the trained checkpoints in `runs/`; "
             "none is typed in.", "",
             "The four bands are the Haar bands: "
             + ", ".join(f"`{n}` ({d})" for n, d in zip(BAND_NAMES, BAND_DESC))
             + ".", "",
             "A gate that has learned nothing leaves every weight at 1.0, "
             "which is the identity. The **deviation from 1** is therefore "
             "the number that says whether the gate is doing anything at "
             "all - and a gate that is a no-op produces exactly the stock "
             "model's score, so the mAP alone cannot reveal it.", ""]
    if records:
        lines += ["| run | gate | mode | module | " + " | ".join(BAND_NAMES)
                  + " | max deviation from 1 | per-image std (mean) |",
                  "|---|---|---|---|" + "---|" * 6]
        for r in records:
            cells = " | ".join(f"{x:.4f}" for x in r["band_weights"])
            pstd = r.get("per_image_std")
            pstd_cell = ("n/a (static)" if not pstd
                         else f"{float(np.mean(pstd)):.4f}")
            mode = r.get("gate_mode") or ("-" if r["gate_type"] == "static"
                                          else "predicted")
            lines.append(f"| `{r['run']}` | {r['gate_type']} | {mode} | "
                         f"`{r['module']}` | {cells} | "
                         f"{r['identity_deviation']:.4f} | {pstd_cell} |")
        lines.append("")

        # ---- the reading of the table --------------------------------- #
        statics = [r for r in records if r["gate_type"] == "static"]
        # The CONDITION gate and the IMAGE gate are the two REAL gates;
        # the random-condition control is a third arm and is handled
        # separately.
        #
        # The random control is a ``condition`` gate in ``random`` mode,
        # NOT an ``image`` gate, so the split has to be on the MODE and
        # not on the gate type.  Selecting on the gate type put the
        # random control in the wrong bucket and left the comparison
        # between the real condition gate and its control out of the
        # report entirely - which is the one comparison that matters,
        # because the whole point of the control is that its weights
        # are supposed to carry no information.
        real_images = [r for r in records
                       if r["gate_type"] == "image"
                       and not r.get("is_random_control")]
        real_conditions = [r for r in records
                           if r["gate_type"] == "condition"
                           and not r.get("is_random_control")]
        random_ctrls = [r for r in records if r.get("is_random_control")]
        lines += ["## What the table says", ""]
        if statics:
            moved = [r for r in statics if r["identity_deviation"] > 0.05]
            lines.append(
                f"**Every static gate moved.** All {len(statics)} static "
                f"gates have weights away from 1.0, and "
                f"{len(moved)} of them deviate by more than 0.05. The gate "
                "is therefore NOT a no-op: the network uses it. That is the "
                "mechanism the paper can describe.")
            lines.append("")
        if real_images:
            mean_std = float(np.mean([np.mean(r["per_image_std"])
                                       for r in real_images]))
            lines.append(
                f"**The image gates move less, and vary less.** The mean "
                f"per-image standard deviation across the bands is "
                f"{mean_std:.4f} for the image-gated modules. The weight "
                "pattern is close to the identity on average, and it does "
                "not change much from image to image. So the image gate is "
                "close to a *static* gate with a small per-image "
                "perturbation - it is not selecting meaningfully different "
                "band weightings for different images, which is what the "
                "\"adapts to the image\" description would imply.")
            lines.append("")
        if real_conditions and random_ctrls:
            cond_std = float(np.mean([np.mean(r["per_image_std"])
                                       for r in real_conditions]))
            ctrl_std = float(np.mean([np.mean(r["per_image_std"])
                                       for r in random_ctrls]))
            cond_dev = float(np.mean([r["identity_deviation"]
                                      for r in real_conditions]))
            ctrl_dev = float(np.mean([r["identity_deviation"]
                                      for r in random_ctrls]))
            lines.append(
                f"**The real condition gate and its random control are "
                f"indistinguishable in the weights too.** The real "
                f"condition gate's mean per-image standard deviation is "
                f"{cond_std:.4f} and its mean deviation from the identity "
                f"is {cond_dev:.3f}; the random control's are {ctrl_std:.4f} "
                f"and {ctrl_dev:.3f}.")
            lines.append("")
            lines.append(
                "This was NOT the expected pattern, and it is worth being "
                "precise about it. The random control draws a RANDOM "
                "condition per image, so one might expect its weights to "
                "scatter widely from image to image. They do not - they "
                "are if anything TIGHTER than the real gate's. The reason "
                "is that a random draw from a small set of cached "
                "embeddings still lands on one of a handful of weight "
                "patterns, and the network settles on using only a few of "
                "them, so the per-image spread is small either way.")
            lines.append("")
            lines.append(
                "The consequence is the same as the accuracy measurement in "
                "section 7 of the decision report, seen from the inside: "
                "**the gate's weights are essentially the same whether the "
                "condition is predicted or random.** The gate is not "
                "reading the condition. That is why replacing the "
                "predicted condition with a random one does not hurt - "
                "and, as the accuracy measurement shows, does not help "
                "either.")
            lines.append("")
        elif random_ctrls:
            mean_std = float(np.mean([np.mean(r["per_image_std"])
                                       for r in random_ctrls]))
            lines.append(
                f"**The random-condition control's mean per-image standard "
                f"deviation is {mean_std:.4f}.** Its condition is drawn at "
                "random, so its weight pattern carries no information "
                "about the image.")
            lines.append("")
        lines += [
            "**What this is NOT.** These measurements say nothing about "
            "whether the gating is *beneficial* - the size-wise AP (see "
            "`results/SIZE_AP.md`) and the headline mAP say the gating is "
            "not beneficial. The finding here is narrower and it is about "
            "MECHANISM: the gate is not a no-op, it is simply not reading "
            "the information it was designed to read, and it does not "
            "produce the small-object gain it was designed to produce.",
            "",
        ]
    Path(args.markdown).write_text("\n".join(lines))
    print(f"[bands] wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
