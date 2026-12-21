#!/usr/bin/env python3
"""Render the Phase R, step R1 training split: FULL IMAGES + SCALE CROPS.

WHY THIS EXISTS
---------------
``ofsw/phaseR_r0.py`` measures whether a high-resolution tile pass can beat
the global pass **on the tile's own objects**, using checkpoints that were
trained on whole images.  A positive result there measures the
checkpoint's ROBUSTNESS to a scale it never saw - it is not yet a method.

This file produces the training data that closes that gap: a model trained
on a MIX of

* the **full** training images, and
* **crops at 0.6-1.0 scale** of the training images - the scale a tile
  pass serves its objects at, in the method's own operating regime,

so that the model has SEEN the scale the tile pass will use.

The crop is taken at a random position and a random scale in [0.6, 1.0],
where the scale is the fraction of the image's long side the crop covers.
A crop at scale ``s`` shows the objects inside it at ``1/s`` of their
natural size, so ``s = 0.6`` shows them at 1.67x the natural size and
``s = 1.0`` at the natural size.  That range brackets the tile pass's
operating point (the R0 configurations serve their tiles at 1.7-3.5x the
global pass's scale, i.e. roughly 0.6-1.1x the natural size).

THE LABELS ARE TRANSLATED, NOT COPIED
-------------------------------------
A crop is a new image, so its labels are the source labels with the
coordinates translated into the crop's frame and the boxes clipped to the
crop's bounds.  Boxes that fall entirely outside the crop are DROPPED.
A box that is cut in half keeps its visible part - which is exactly what
a detector sees at the crop's edge, and dropping it would teach the model
that cut objects do not exist.

The crop's labels are **normalised** to the crop's own width and height,
because the YOLO format is normalised per image.

THE VALIDATION SPLIT STAYS CLEAN
--------------------------------
The validation split is the unmodified one, so the per-epoch metric and
the final evaluation are comparable with every other arm in the study.

DETERMINISM
-----------
Every crop's position, scale and the mix's own random choice come from
one seeded ``numpy.random.RandomState``, so the SAME split is produced on
every run - and the R1 arm and its control are trained on byte-identical
images.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.render_tile_mix \
        --split train --out train_tilemix --seed 0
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
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets" / "visdrone_yolo12"

#: The AI-TOD subset (Phase D).  Its images are 800x800 NATIVE, so a
#: tile of an AI-TOD image is a crop of an 800-px image and is never
#: upsampled.
AITOD_SRC = ROOT / "datasets" / "aitod_phaseD"

#: The crop scale range, as a fraction of the image's long side.
MIN_SCALE = 0.6
MAX_SCALE = 1.0

#: The number of crops taken per source image.  The mix is 1 crop + 1
#: full image per source image, so the model sees each scene at both
#: scales in the same epoch.
CROPS_PER_IMAGE = 1


def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """The labels of one image, as ``(cls, cx, cy, w, h)`` in NORMALISED
    coordinates."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        out.append((int(float(p[0])), float(p[1]), float(p[2]),
                    float(p[3]), float(p[4])))
    return out


def crop_labels(labels, w: int, h: int, x0: int, y0: int, cw: int, ch: int):
    """Translate the labels into the crop's frame.

    The boxes are translated, clipped to the crop, and renormalised to
    the crop's own dimensions.  Boxes that are entirely outside the crop
    are dropped; boxes that are cut keep their visible part.
    """
    out = []
    for (cls, cx, cy, bw, bh) in labels:
        # Normalised -> the crop's pixel frame.
        x1 = cx * w - x0
        y1 = cy * h - y0
        x2 = x1 + bw * w
        y2 = y1 + bh * h
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(float(cw), x2), min(float(ch), y2)
        if x2c - x1c <= 1.0 or y2c - y1c <= 1.0:
            continue
        out.append((cls,
                    (x1c + x2c) / 2.0 / cw,
                    (y1c + y2c) / 2.0 / ch,
                    (x2c - x1c) / cw,
                    (y2c - y1c) / ch))
    return out


def write_labels(path: Path, labels) -> None:
    path.write_text("".join(
        f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        for (c, cx, cy, bw, bh) in labels))


def render(split: str, out_name: str, seed: int,
           min_scale: float = MIN_SCALE, max_scale: float = MAX_SCALE,
           crops_per_image: int = CROPS_PER_IMAGE,
           dataset: str = "visdrone") -> Path:
    """Render the mixed split into ``out_name``.

    ``dataset`` is ``visdrone`` or ``aitod``.  The two differ in the
    image format (``.jpg`` vs ``.png``), the class count and the
    validation split's location - and in one thing that matters for the
    method: **AI-TOD's images are 800x800 NATIVE**, so a tile of an
    AI-TOD image is a crop of an 800-px image and is NEVER upsampled.
    The crop scale range is therefore the SAME, but the pixels a crop
    carries are the dataset's own, at the dataset's own resolution.
    """
    if dataset == "aitod":
        src = AITOD_SRC
        exts = (".png", ".jpg", ".jpeg")
        nc = 8
        #
        # The class names are written in the NUMERIC-KEYED DICT form, the
        # same form the AI-TOD tree's own ``aitod_phaseD.yaml`` uses and
        # the form Ultralytics' ``check_class_names`` accepts.
        #
        # This used to be written as a bare comma-separated list:
        #
        #     names = ("airplane, bridge, storage-tank, ship, "
        #              "swimming-pool, vehicle, person, wind-mill")
        #
        # which the writer below turned into ``names: {airplane, bridge,
        # ...}`` - a Python SET LITERAL.  Ultralytics parsed that as a
        # dict whose KEYS are the class names and ran ``int(k)`` on each
        # one, so every training job against the AI-TOD tile-mix split
        # died at startup with::
        #
        #     ValueError: invalid literal for int() with base 10: 'airplane'
        #
        # That is why the six AI-TOD tile-mix arms were declared in
        # ``ofsw/queue_phaseR_r4_aitod.txt`` but never trained: their
        # ``args.yaml`` was written and then the job died before epoch 1,
        # and the queue logged the six failures without anything louder
        # than ``FAIL(1)``.  See ``PROTOCOL.md`` 10.75.
        #
        # The class ORDER is unchanged and is the order of
        # ``aitod_phaseD.yaml`` and of the label files themselves.
        names = ["airplane", "bridge", "storage-tank", "ship",
                 "swimming-pool", "vehicle", "person", "wind-mill"]
        val_ref = f"{src / 'images' / 'val'}\n"
    else:
        src = SRC
        exts = (".jpg", ".jpeg", ".png")
        nc = 10
        names = ["pedestrian", "person", "bicycle", "car", "van",
                 "truck", "tricycle", "awning-tricycle", "bus", "motor"]
        val_ref = f"{src / 'images' / 'val'}\n"

    img_dir = src / "images" / split
    lbl_dir = src / "labels" / split
    out_root = src / out_name
    out_img = out_root / "images"
    out_lbl = out_root / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    imgs = []
    for e in exts:
        imgs.extend(img_dir.glob(f"*{e}"))
    imgs = sorted(set(imgs))
    print(f"[tilemix] {dataset}/{split} -> {out_name}: {len(imgs)} source "
          f"images, {crops_per_image} crop(s) each, scale in "
          f"[{min_scale}, {max_scale}], seed {seed}", flush=True)

    rng = np.random.RandomState(seed)
    n_full = 0
    n_crop = 0

    for i, ip in enumerate(imgs):
        arr = np.asarray(Image.open(ip).convert("RGB"))
        h, w = arr.shape[:2]
        labels = read_labels(lbl_dir / f"{ip.stem}.txt")

        # The FULL image, with its labels unchanged.
        dst = out_img / ip.name
        if not dst.exists():
            if ip.suffix.lower() in (".png",):
                Image.fromarray(arr).save(dst)
            else:
                Image.fromarray(arr).save(dst, quality=95)
        lp = out_lbl / f"{ip.stem}.txt"
        if not lp.exists():
            write_labels(lp, labels)
        n_full += 1

        # The CROPS.
        for c in range(crops_per_image):
            scale = float(rng.uniform(min_scale, max_scale))
            # The crop's long side, in pixels.
            cw = int(round(w * scale))
            ch = int(round(h * scale))
            # The crop's top-left, so the crop stays inside the image.
            x0 = int(rng.randint(0, max(1, w - cw + 1)))
            y0 = int(rng.randint(0, max(1, h - ch + 1)))
            crop = arr[y0:y0 + ch, x0:x0 + cw]
            if crop.size == 0:
                continue
            cname = f"{ip.stem}__crop{c}.jpg"
            cpath = out_img / cname
            if not cpath.exists():
                Image.fromarray(crop).save(cpath, quality=95)
            clp = out_lbl / f"{ip.stem}__crop{c}.txt"
            if not clp.exists():
                write_labels(clp, crop_labels(labels, w, h, x0, y0, cw, ch))
            n_crop += 1

        if (i + 1) % 200 == 0:
            print(f"[tilemix]   {i+1}/{len(imgs)}", flush=True)

    yaml_path = out_root / "data.yaml"
    # The VALIDATION split stays CLEAN, so the per-epoch metric is
    # comparable with every other arm in the study.
    #
    # The ``names`` block is written in the NUMERIC-KEYED DICT form, the
    # form Ultralytics accepts and the form the rest of this project's
    # data files use.  It used to be written as ``names: {<names>}``, a
    # Python set literal, which Ultralytics rejected with ``ValueError:
    # invalid literal for int() with base 10: 'airplane'`` - see the
    # note on ``names`` above and ``PROTOCOL.md`` 10.75.
    #
    # The ``val:`` line ends with a NEWLINE: it used to be concatenated
    # with ``nc:`` without one, so the file's ``val`` key held the
    # string ``<path>nc: 8`` and the validator's path did not exist.
    #
    # The names are indented UNIFORMLY.  YAML requires every key of a
    # mapping to sit at the same column, and the first attempt at this
    # indented only the first line, which produced a file that failed
    # to parse at all ("mapping values are not allowed here").
    name_block = "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    yaml_path.write_text(
        f"path: {out_root}\n"
        f"train: {out_img}\n"
        f"val: {val_ref}"
        f"nc: {nc}\n"
        f"names:\n"
        f"{name_block}"
    )
    print(f"[tilemix] wrote {yaml_path}")
    print(f"[tilemix] {n_full} full images + {n_crop} crops")
    return yaml_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="train_tilemix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-scale", type=float, default=MIN_SCALE)
    ap.add_argument("--max-scale", type=float, default=MAX_SCALE)
    ap.add_argument("--crops", type=int, default=CROPS_PER_IMAGE)
    ap.add_argument("--dataset", default="visdrone",
                    choices=["visdrone", "aitod"])
    args = ap.parse_args()
    render(args.split, args.out, args.seed, args.min_scale, args.max_scale,
           args.crops, dataset=args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
