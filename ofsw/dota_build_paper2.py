#!/usr/bin/env python3
"""Build the DOTA v1.5 YOLO training set for Paper 2 item (a).

Reads only the images that are NOT in the committed held-out split
(``paper2/results/dota_holdout_split.json``), converts the DOTA oriented
boxes to axis-aligned YOLO boxes, and writes 1024 px tiles with 200 px
overlap (stride 824), as frozen in ``paper2/STRENGTHEN_PAPER2_PLAN.md``
section 1.

Class mapping: the same DOTA -> COCO-visible mapping the repository
already uses in ``ofsw/paper2_stage0_dota.py`` (plane/helicopter ->
airplane, ship -> boat, small-vehicle -> car, large-vehicle -> truck),
compact ids 0..4.  It is written into the data.yaml so it is part of the
record.

A box is kept in a tile when its CENTRE is inside the tile (so an object
belongs to exactly one tile, no duplicate labels), clipped to the tile,
and dropped if the clipped area is < 4 px on either side.  Tiles with no
box are dropped (DOTA is dense; keeping pure background tiles would only
dilute the training).

The held-out 300 images are NOT touched here: they are copied only as a
full-size evaluation list (images + converted labels), never tiled.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path("/home/chandan/munna")
DOTA = ROOT / "datasets/dota_v15_raw"
OUT = ROOT / "datasets/dota_paper2"
SPLIT = ROOT / "paper2/results/dota_holdout_split.json"

TILE = 1024
OVERLAP = 200
STRIDE = TILE - OVERLAP

DOTA_TO_CLASS = {
    "plane": 0, "helicopter": 0,
    "ship": 1,
    "small-vehicle": 2,
    "large-vehicle": 3,
}
NAMES = ["airplane", "boat", "car", "truck"]


def load_obb(lab: Path):
    boxes = []
    if not lab.exists():
        return boxes
    for line in lab.read_text(errors="ignore").splitlines():
        p = line.split()
        if len(p) < 9 or line.startswith(("imagesource:", "gsd:")):
            continue
        name = p[8]
        if name not in DOTA_TO_CLASS:
            continue
        xy = np.asarray(p[:8], dtype=np.float32).reshape(4, 2)
        x1, y1 = float(xy[:, 0].min()), float(xy[:, 1].min())
        x2, y2 = float(xy[:, 0].max()), float(xy[:, 1].max())
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((DOTA_TO_CLASS[name], x1, y1, x2, y2))
    return boxes


def yolo_line(c: int, x1, y1, x2, y2, w0, h0, off_x, off_y):
    """A box in tile coordinates as a normalised YOLO line."""
    x1, y1 = max(x1 - off_x, 0), max(y1 - off_y, 0)
    x2, y2 = min(x2 - off_x, TILE), min(y2 - off_y, TILE)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    cx, cy = (x1 + x2) / 2 / TILE, (y1 + y2) / 2 / TILE
    return f"{c} {cx:.6f} {cy:.6f} {(x2 - x1) / TILE:.6f} {(y2 - y1) / TILE:.6f}"


def main() -> int:
    from PIL import Image

    hold = set(json.loads(SPLIT.read_text())["kept"])
    if len(hold) != 300:
        raise SystemExit(f"held-out split has {len(hold)} names, expected 300")
    (OUT / "train/images").mkdir(parents=True, exist_ok=True)
    (OUT / "train/labels").mkdir(parents=True, exist_ok=True)
    (OUT / "holdout/images").mkdir(parents=True, exist_ok=True)
    (OUT / "holdout/labels").mkdir(parents=True, exist_ok=True)

    train_imgs = sorted(p for p in (DOTA / "train/images").glob("*.png")
                        if p.name not in hold)
    print(f"[dota-set] train images (held-out excluded): {len(train_imgs)}")

    n_tiles = n_boxes = 0
    for i, p in enumerate(train_imgs, 1):
        boxes = load_obb(DOTA / "train/labels" / (p.stem + ".txt"))
        if not boxes:
            continue
        with Image.open(p) as im:
            w0, h0 = im.size
        for ty in range(0, h0, STRIDE):
            for tx in range(0, w0, STRIDE):
                lines = []
                for c, x1, y1, x2, y2 in boxes:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    if not (tx <= cx < tx + TILE and ty <= cy < ty + TILE):
                        continue
                    ln = yolo_line(c, x1, y1, x2, y2, w0, h0, tx, ty)
                    if ln:
                        lines.append(ln)
                if not lines:
                    continue
                name = f"{p.stem}_{tx}_{ty}"
                with Image.open(p) as im:
                    im.crop((tx, ty, min(tx + TILE, w0), min(ty + TILE, h0))).save(
                        OUT / "train/images" / f"{name}.png")
                (OUT / "train/labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
                n_tiles += 1
                n_boxes += len(lines)
        if i % 200 == 0:
            print(f"[dota-set] {i}/{len(train_imgs)} images, {n_tiles} tiles", flush=True)

    for name in sorted(hold):
        src = DOTA / "train/images" / name
        shutil.copy2(src, OUT / "holdout/images" / name)
        lines = []
        with Image.open(src) as im:
            w0, h0 = im.size
        for c, x1, y1, x2, y2 in load_obb(DOTA / "train/labels" / (Path(name).stem + ".txt")):
            cx, cy = (x1 + x2) / 2 / w0, (y1 + y2) / 2 / h0
            lines.append(f"{c} {cx:.6f} {cy:.6f} {(x2 - x1) / w0:.6f} {(y2 - y1) / h0:.6f}")
        (OUT / "holdout/labels" / (Path(name).stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""))

    for split, sub in (("train", "train"), ("val", "holdout")):
        (OUT / f"{sub}.yaml").write_text(
            f"path: {OUT}\ntrain: {sub}/images\nval: {sub}/images\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    summary = {"train_images": len(train_imgs), "train_tiles": n_tiles,
               "train_boxes": n_boxes, "holdout_images": len(hold),
               "tile": TILE, "overlap": OVERLAP, "names": NAMES,
               "class_mapping": DOTA_TO_CLASS,
               "heldout_split_sha256": json.loads(SPLIT.read_text())["split_sha256"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
