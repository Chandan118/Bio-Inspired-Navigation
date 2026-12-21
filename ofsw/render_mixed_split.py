#!/usr/bin/env python3
"""Render a MIXED-weather training split and a MIXED-weather validation split.

WHY THIS EXISTS
---------------
    The condition gate (H3) was refuted, and the refutation is clean: the
    **real** condition gate was 0.31 AP *worse* than the **random-condition
    control** (PROTOCOL.md section 9.57).  Replacing the predicted
    condition with a random one IMPROVED the model.

    That result is decisive, but it is decisive **on the wrong data**, and
    the report says so in the wrong place.  The condition gate was trained
    and tested on **clean VisDrone**, where the scene condition (the class
    of scene: clear / fog / rain) is **constant**.  A gate that is
    conditioned on a quantity that never varies has nothing to condition
    on.  The random control "helping" is therefore the expected result on
    that data, not evidence that the mechanism is broken.

    So the honest test of the mechanism is: give the gate a data set where
    the condition ACTUALLY VARIES, and see whether the real condition then
    beats the random control.  That is what this script makes possible:

    * the training split has each image rendered as **clear, fog or rain**,
      assigned at random, so the condition is a real, varying nuisance
      variable the network has to cope with; and
    * the validation split has the same three-way mix, so the metric
      measures performance on a set that actually contains all three
      conditions.

    The evaluation is then exactly the one the protocol already specifies
    for the condition claim (PROTOCOL.md section 2.1): the real condition
    gate must beat BOTH the image-only gate AND the random-condition
    control, by >= 0.50 AP and > 2 x se.

    Two design decisions worth stating, because they decide whether the
    test is fair:

    1. **The render is deterministic given its seed.**  Every image's
       condition and severity come from one ``numpy.random.RandomState``,
       so the SAME split is produced for every arm - and the four arms of
       the experiment (real condition, image-only, random control, static)
       are trained on byte-identical images.  A difference between the
       arms is then a difference between the ARCHITECTURES and not
       between the training data.

    2. **The condition is rendered by a generator the model has not seen
       at test time.**  The training mix uses generator **A** for fog and
       rain; the validation mix uses generator **B**.  The same
       cross-generator rule the robustness arm uses, for the same reason:
       a result that only holds under the generator it was trained on is
       an artefact of that generator.

    The rendered validation set is BALANCED: the same number of clear,
    fog and rain images.  An unbalanced set would let an arm be better on
    the majority condition and worse overall for reasons that have
    nothing to do with the gate.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.render_mixed_split \
        --split train --out train_mixed --generator A --seed 0
    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.render_mixed_split \
        --split val --out val_mixed --generator B --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/render_mixed_split.py`` puts ``<root>/ofsw`` on
# ``sys.path`` and NOT ``<root>``, so the ``ofsw.*`` imports below failed
# with ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets" / "visdrone_yolo12"

#: The three conditions the mixed split contains.
CONDITIONS = ("clear", "fog", "rain")

#: The severities used for the two weather conditions.  The same ladder
#: the single-weather renders use, so a mixed image is not systematically
#: easier or harder than a single-weather one.
SEVERITIES = (0.1, 0.2, 0.3, 0.4, 0.5)

#: The probability of each condition for a TRAINING image.  The clear
#: condition is over-represented so that the mixed set is not a pure
#: weather benchmark - a detector trained only on fog would be a
#: different experiment, and the claim under test is about the gate, not
#: about a weather-specialist detector.
TRAIN_WEIGHTS = (0.40, 0.30, 0.30)


def assign_condition(rng: np.random.RandomState) -> str:
    """Pick the condition for one training image."""
    return str(rng.choice(CONDITIONS, p=list(TRAIN_WEIGHTS)))


def assign_balanced(n: int, seed: int) -> list[str]:
    """Assign the conditions for the VALIDATION images, balanced.

    The same number of images per condition, in a shuffled order, so the
    assignment is deterministic and the mix is exactly 1/3 each.
    """
    rng = np.random.RandomState(seed)
    labels = list(CONDITIONS) * (n // len(CONDITIONS))
    labels += list(CONDITIONS)[: n - len(labels)]
    rng.shuffle(labels)
    return labels


def render_image(src: Path, condition: str, severity: float,
                 generator: str) -> Image.Image:
    """Render one image under one condition."""
    arr = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    if condition != "clear":
        from ofsw.weather import apply_weather

        t = apply_weather(t, condition, severity, generator)
    out = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out)


def render(split: str, out_name: str, generator: str, seed: int,
           balanced: bool) -> Path:
    """Render one mixed split and write its dataset yaml.

    Args:
        split: ``"train"`` or ``"val"``.
        out_name: the directory name under ``datasets/visdrone_yolo12``.
        generator: the weather generator letter used for fog and rain.
        seed: the seed for the condition/severity assignment.
        balanced: ``True`` for the validation split (exactly equal
            counts), ``False`` for the training split (random mix).
    """
    img_dir = SRC / "images" / split
    lbl_dir = SRC / "labels" / split
    out_root = SRC / out_name
    out_img = out_root / "images"
    out_lbl = out_root / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no images in {img_dir}")
    rng = np.random.RandomState(seed)

    if balanced:
        conditions = assign_balanced(len(imgs), seed)
    else:
        conditions = [assign_condition(rng) for _ in imgs]

    manifest = []
    for ip, cond in zip(imgs, conditions):
        sev = 0.0 if cond == "clear" else float(rng.choice(SEVERITIES))
        dst = out_img / ip.name
        if not dst.exists():
            render_image(ip, cond, sev, generator).save(dst, quality=95)
        lp = lbl_dir / f"{ip.stem}.txt"
        link = out_lbl / lp.name
        if lp.exists() and not link.exists():
            link.symlink_to(lp.resolve())
        manifest.append({"image": ip.name, "condition": cond,
                         "severity": round(sev, 3)})

    # The manifest records WHICH image got WHICH condition and severity.
    # Without it, the split is not reproducible from the artifacts alone -
    # the rendering is stochastic (the rain generators draw a random
    # streak field), so a rerun with the same seed reproduces the
    # CONDITIONS and SEVERITIES but not the exact rain pixels.  The
    # manifest is what makes the split's *content* checkable.
    (out_root / "manifest.json").write_text(
        json.dumps({"split": split, "generator": generator, "seed": seed,
                    "balanced": balanced,
                    "weights": list(TRAIN_WEIGHTS) if not balanced else None,
                    "images": manifest}, indent=2))

    counts = {c: sum(1 for m in manifest if m["condition"] == c)
              for c in CONDITIONS}
    yaml_path = out_root / "data.yaml"
    # WHICH validation split the yaml points at is a decision, not a
    # detail, and it decides what the run's metric MEANS.
    #
    # For the TRAINING split the validation reference is the MIXED
    # validation split, NOT the clean one.  The reason is that the
    # per-epoch validation metric is what selects ``best.pt``: Ultralytics
    # keeps the checkpoint with the best fitness, and the fitness is
    # computed on the validation split.  If the training split validated
    # against the CLEAN images, then a model that overfits the weather
    # would be selected by how well it does on data where 60 % of the
    # conditions are absent - and the study would be reporting a mixed-
    # weather model that was chosen for its clean-weather behaviour.
    #
    # The mixed validation split must therefore be rendered BEFORE the
    # training split's yaml is written.  The script renders the validation
    # split first for exactly this reason, and the check below refuses to
    # write a yaml that points at a split that does not exist.
    if split == "train":
        val_ref = SRC / "val_mixed" / "images"
        if not val_ref.is_dir():
            raise SystemExit(
                f"the mixed validation split is missing: {val_ref}\n"
                "Render it first:\n"
                "  python3 -m ofsw.render_mixed_split --split val "
                "--out val_mixed --generator B --seed 0 --balanced")
        val_ref = f"{val_ref}\n"
    else:
        val_ref = f"{out_img}\n"
    yaml_path.write_text(
        f"path: {out_root}\n"
        f"train: {out_img}\n"
        f"val: {val_ref}"
        "nc: 10\n"
        "names: {0: pedestrian, 1: person, 2: bicycle, 3: car, 4: van,\n"
        "       5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}\n"
    )
    print(f"[mixed] {split} -> {out_name}: {len(imgs)} images, "
          f"generator {generator}, seed {seed}, mix {counts}")
    print(f"[mixed] wrote {yaml_path}")
    return yaml_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--out", default=None,
                    help="output directory name (default: <split>_mixed)")
    ap.add_argument("--generator", default="A", choices=["A", "B"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balanced", action="store_true",
                    help="use exactly equal counts of each condition "
                         "(the validation split); the default is the "
                         "random training mix")
    args = ap.parse_args()

    out = args.out or f"{args.split}_mixed"
    render(args.split, out, args.generator, args.seed, args.balanced)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
