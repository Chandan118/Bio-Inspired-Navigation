#!/usr/bin/env python3
"""How concentrated are VisDrone's objects?  The feasibility bound for
adaptive resolution.

WHY THIS EXISTS
---------------
``ofsw/phaseR_probe.py`` established the constraint that shapes the whole
phase: at an identical INFERENCE resolution, training at 1024 px buys
+0.30 AP over training at 736 px, and at 672 px it buys -0.17 AP.  So
the ~6 AP of headroom between 32 GFLOPs and 68 GFLOPs is a property of
the TEST-TIME resolution, and the only way to reach it at a lower FLOPs
budget is to spend the compute NON-UNIFORMLY: at high resolution where
the objects are, and at low resolution where they are not.

That idea is only worth building if the objects are CONCENTRATED.  If the
objects were spread evenly over the image, then any budget split that
gives some area the high resolution would give the same treatment to
every object, and the adaptive method could not beat a uniform one - it
would just be a uniform method with extra steps.

This module answers the question from the LABELS alone, with no GPU and
no training, so the answer is known before the method is written.

THE MEASUREMENT
---------------
For each image, the objects' boxes are dilated by a margin (a crop needs
some slack around an object to see it whole) and the union of the
dilated boxes is taken.  Then, for a range of area fractions ``f``, the
question is: what fraction of the OBJECTS is inside the smallest set of
regions covering fraction ``f`` of the image?

The regions are a grid of tiles (the unit an adaptive method can
actually afford to crop), and the greedy choice is by tile density
(object count per tile area), which is what a density map would
estimate.

The number that matters is ``coverage(f)``: the fraction of objects
recovered when the budget buys fraction ``f`` of the area at high
resolution.  If ``coverage(f)`` rises steeply - most objects inside a
small fraction of the area - the method has room.  If it is flat, the
method cannot win and the honest thing is to say so before spending a
GPU-week on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

#: The dilation margin around each object's box, in pixels, at the
#: IMAGE's own scale.  A crop needs slack: an object cut in half is
#: missed, and a detector asked about a clipped object reports a clipped
#: box.  16 px is roughly the study's own median VisDrone object size.
MARGIN_PX = 16

#: The tile grid.  A tile is the unit an adaptive method crops, so the
#: grid resolution sets the granularity of the density map.
TILES = 4


def _load_labels(label_file: Path) -> list[tuple[float, float, float, float, float]]:
    """Read ONE YOLO label file: ``(cx, cy, w, h)`` normalised, plus the class.

    It takes a file, not a directory: the labels are matched to the
    images one by one, because the two directories are only known to
    correspond by their file stems.
    """
    out = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:5])
        out.append((cx, cy, w, h, cls))
    return out


def _box_pixels(box, w_img: int, h_img: int, margin: float):
    """A label box in pixels, dilated by ``margin``."""
    cx, cy, bw, bh = box[:4]
    x1 = (cx - bw / 2) * w_img - margin
    y1 = (cy - bh / 2) * h_img - margin
    x2 = (cx + bw / 2) * w_img + margin
    y2 = (cy + bh / 2) * h_img + margin
    return (max(0.0, x1), max(0.0, y1), min(float(w_img), x2), min(float(h_img), y2))


def analyse(labels_dir: Path, images_dir: Path, margin: float = MARGIN_PX,
             tiles: int = TILES) -> dict:
    """The concentration curve of one split."""
    from PIL import Image

    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise SystemExit(f"no labels in {labels_dir}")

    n_obj = 0
    n_img_with_obj = 0
    per_image = []

    for lf in label_files:
        # The label file name matches the image name, with the extension
        # changed.  VisDrone's names carry the split's index, so the
        # matching is by stem.
        stem = lf.stem
        candidates = list(images_dir.glob(f"{stem}.*"))
        if not candidates:
            continue
        img_path = candidates[0]
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        boxes = _load_labels(lf)
        if not boxes:
            continue
        n_img_with_obj += 1
        n_obj += len(boxes)

        # Which TILE does each object fall in, and does its dilated box
        # touch more than one tile?  An object is counted for EVERY tile
        # it touches, so the tile's density is the number of objects it
        # could hold.
        tw = w_img / tiles
        th = h_img / tiles
        tile_hits = [[0] * tiles for _ in range(tiles)]
        tile_area_px = [[0.0] * tiles for _ in range(tiles)]

        for b in boxes:
            x1, y1, x2, y2 = _box_pixels(b, w_img, h_img, margin)
            r0 = max(0, int(y1 // th))
            r1 = min(tiles - 1, int(y2 // th))
            c0 = max(0, int(x1 // tw))
            c1 = min(tiles - 1, int(x2 // tw))
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    tile_hits[r][c] += 1

        for r in range(tiles):
            for c in range(tiles):
                tile_area_px[r][c] = tw * th

        # The greedy density selection: take tiles by object count,
        # highest first, until the area budget is spent.
        flat = []
        for r in range(tiles):
            for c in range(tiles):
                flat.append((tile_hits[r][c], r, c))
        flat.sort(key=lambda t: -t[0])

        # An object is covered when EVERY tile it touches is selected.
        # Requiring all of them is the conservative choice, and the one a
        # real implementation has to make: a crop of a selected tile can
        # still cut an object that straddles the tile boundary, because
        # the method cannot crop half an object.
        obj_tiles = []
        for b in boxes:
            x1, y1, x2, y2 = _box_pixels(b, w_img, h_img, margin)
            ts = set()
            r0 = max(0, int(y1 // th))
            r1 = min(tiles - 1, int(y2 // th))
            c0 = max(0, int(x1 // tw))
            c1 = min(tiles - 1, int(x2 // tw))
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    ts.add((r, c))
            obj_tiles.append(ts)

        best_by_k = {}
        total_tiles = tiles * tiles
        for k in range(1, total_tiles + 1):
            sel = {(r, c) for _h, r, c in flat[:k]}
            cov = sum(1 for ts in obj_tiles if ts <= sel)
            best_by_k[k] = cov / len(obj_tiles)

        per_image.append({
            "image": img_path.name,
            "w": w_img, "h": h_img,
            "n_obj": len(boxes),
            "coverage_by_k": best_by_k,
        })

    # Average the coverage curve over the images.
    total_tiles = tiles * tiles
    curve = {}
    for k in range(1, total_tiles + 1):
        vals = [im["coverage_by_k"][k] for im in per_image]
        curve[k] = sum(vals) / len(vals) if vals else 0.0

    return {
        "split": labels_dir.name,
        "images": len(per_image),
        "objects": n_obj,
        "tiles_per_axis": tiles,
        "margin_px": margin,
        "coverage_by_k": curve,
        "area_fraction_by_k": {k: k / total_tiles for k in curve},
    }


def _tile_contains(tile_hits, rr, cc, r, c) -> bool:
    """True if tiles (rr,cc) and (r,c) are the same tile."""
    return rr == r and cc == c


def _tile_contains(tile_hits, rr, cc, r, c) -> bool:
    """True if tiles (rr,cc) and (r,c) are the same tile."""
    return rr == r and cc == c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--tiles", type=int, default=TILES)
    ap.add_argument("--margin", type=float, default=MARGIN_PX)
    ap.add_argument("--out", default=str(_ROOT / "results" / "phaseR_concentration.json"))
    args = ap.parse_args()

    base = _ROOT / "datasets" / "visdrone_yolo12"
    res = analyse(base / "labels" / args.split, base / "images" / args.split,
                  margin=args.margin, tiles=args.tiles)

    print(f"[conc] {res['split']}: {res['images']} images, {res['objects']} objects")
    print(f"[conc] area fraction -> object coverage (tile density, greedy)")
    for k in sorted(res["coverage_by_k"]):
        f = k / (args.tiles ** 2)
        c = res["coverage_by_k"][k]
        bar = "#" * int(round(c * 50))
        print(f"[conc]   f={f:5.3f}  coverage={c:6.3f}  {bar}")

    try:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(f"[conc] wrote {args.out}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
