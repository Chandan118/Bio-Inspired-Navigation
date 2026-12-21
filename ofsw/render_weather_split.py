#!/usr/bin/env python3
"""Render a fogged (or rained) copy of a training split, for Phase E.

The fog-trained models must be trained on weather produced by the **same**
generator family that is used for testing, otherwise the comparison is
meaningless.  This script renders the training images with generator A at a
randomly chosen severity per image, and writes a dataset yaml for it.

The labels are symlinked, so the rendered set needs no extra disk for labels.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 -m ofsw.render_weather_split \
        --kind fog --generator A --split train --out train_fogA
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/render_weather_split.py`` puts ``<root>/ofsw`` on
# ``sys.path`` and NOT ``<root>``, so the ``ofsw.*`` imports below failed
# with ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets" / "visdrone_yolo12"

SEVERITIES = (0.1, 0.2, 0.3, 0.4, 0.5)


def render(split: str, kind: str, generator: str, out_name: str,
           seed: int = 0) -> Path:
    from ofsw.weather import apply_weather

    img_dir = SRC / "images" / split
    lbl_dir = SRC / "labels" / split
    out_root = SRC / out_name
    out_img = out_root / "images"
    out_lbl = out_root / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed)
    imgs = sorted(img_dir.glob("*.jpg"))
    print(f"[render] {split} -> {out_name}: {len(imgs)} images, "
          f"kind={kind} generator={generator}")

    for i, ip in enumerate(imgs):
        dst = out_img / ip.name
        if not dst.exists():
            sev = float(rng.choice(SEVERITIES))
            arr = np.asarray(Image.open(ip).convert("RGB")).astype(np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
            t = apply_weather(t, kind, sev, generator)
            out = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(out).save(dst, quality=95)
        lp = lbl_dir / f"{ip.stem}.txt"
        link = out_lbl / lp.name
        if lp.exists() and not link.exists():
            link.symlink_to(lp.resolve())
        if (i + 1) % 1000 == 0:
            print(f"[render]   {i + 1}/{len(imgs)}", flush=True)

    yaml_path = out_root / "data.yaml"
    # The weather is applied to the TRAINING images only (protocol, Phase E).
    # The validation split therefore stays CLEAN, so that the per-epoch
    # validation metric is comparable with every other run and does not
    # silently measure "how well does the model fit fog".
    if split == "train":
        val_ref = f"{SRC / 'images' / 'val'}\n"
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
    print(f"[render] wrote {yaml_path}")
    return yaml_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fog", choices=["fog", "rain"])
    ap.add_argument("--generator", default="A", choices=["A", "B"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.out or f"{args.split}_{args.kind}{args.generator}"
    render(args.split, args.kind, args.generator, out, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
