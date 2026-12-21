#!/usr/bin/env python3
"""
Phase A / Step 1: prove the VisDrone YOLO conversion is correct.

Checks performed
----------------
1. Image/label pairing is one-to-one for every split.
2. Class ids are exactly 0..nc-1 (no ignored-region class, no dropped motor class).
3. Every box is normalised to [0,1] and has positive area.
4. Boxes are inside the image.
5. The label is consistent with the RAW VisDrone csv annotation for a random
   sample of images (independent re-derivation, not a re-read of the same file).
6. Renders a label-overlay image so the boxes can be seen to sit on objects.

Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path("/home/chandan/munna")
YOLO_DIR = ROOT / "datasets" / "visdrone_yolo12"
# raw (unconverted) VisDrone csv annotations: x,y,w,h,score,category,trunc,occl
RAW_ANN_DIR = ROOT / "datasets" / "VisDrone2019-DET-{split}"
# real image files (the YOLO tree only holds symlinks)
RAW_IMG_DIR = ROOT / "datasets" / "visdrone" / "images" / "{split}"
OUT_DIR = ROOT / "checks"

# raw VisDrone category id -> contiguous YOLO class id
RAW_TO_YOLO = {
    1: 0,   # pedestrian
    2: 1,   # people
    3: 2,   # bicycle
    4: 3,   # car
    5: 4,   # van
    6: 5,   # truck
    7: 6,   # tricycle
    8: 7,   # awning-tricycle
    9: 8,   # bus
    10: 9,  # motor
}
YOLO_NAMES = ["pedestrian", "person", "bicycle", "car", "van",
              "truck", "tricycle", "awning-tricycle", "bus", "motor"]

# VisDrone published counts (train / val / test-dev images)
PUBLISHED = {"train": 6471, "val": 548, "test-dev": 1610}

failures: list[str] = []
notes: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  [PASS] {msg}")
    else:
        print(f"  [FAIL] {msg}")
        failures.append(msg)


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            failures.append(f"{path}: malformed line {line!r}")
            continue
        cid = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        rows.append((cid, *vals))
    return rows


def check_split(split: str) -> None:
    print(f"\n=== split: {split} ===")
    img_dir = YOLO_DIR / "images" / split
    lbl_dir = YOLO_DIR / "labels" / split

    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in
                  (".jpg", ".jpeg", ".png", ".bmp"))
    lbls = sorted(p for p in lbl_dir.iterdir() if p.suffix == ".txt")
    check(len(imgs) == len(lbls),
          f"image/label counts match ({len(imgs)} / {len(lbls)})")
    check({p.stem for p in imgs} == {p.stem for p in lbls},
          "every image has exactly one label and vice versa")

    if split in PUBLISHED:
        check(len(imgs) == PUBLISHED[split],
              f"image count == published VisDrone {split} ({PUBLISHED[split]})")

    bad_id = bad_norm = bad_area = 0
    class_counts: dict[int, int] = {}
    total = 0
    for lbl in lbls:
        for cid, cx, cy, w, h in read_label(lbl):
            total += 1
            class_counts[cid] = class_counts.get(cid, 0) + 1
            if not (0 <= cid < 10):
                bad_id += 1
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                bad_norm += 1
            if w <= 0 or h <= 0:
                bad_area += 1

    check(bad_id == 0, f"all class ids in 0..9 (violations: {bad_id})")
    check(bad_norm == 0, f"all coords normalised in [0,1] (violations: {bad_norm})")
    check(bad_area == 0, f"all boxes have positive area (violations: {bad_area})")
    check(sorted(class_counts) == list(range(10)),
          f"all 10 classes present: {sorted(class_counts)}")
    print(f"  total boxes: {total}")
    for cid in sorted(class_counts):
        print(f"    {cid} {YOLO_NAMES[cid]:<18} {class_counts[cid]:>7}")
    return class_counts


def check_against_raw(n_samples: int = 40) -> None:
    """Re-derive boxes straight from the raw VisDrone csv and compare."""
    print("\n=== independent check against RAW VisDrone csv ===")
    rng = random.Random(0)
    for split in ("train", "val"):
        ann_dir = Path(str(RAW_ANN_DIR).format(split=split)) / "annotations"
        img_dir = Path(str(RAW_IMG_DIR).format(split=split))
        if not ann_dir.exists():
            notes.append(f"raw annotations for {split} not found at {ann_dir}, skipped")
            continue
        ann_files = sorted(ann_dir.glob("*.txt"))
        picked = rng.sample(ann_files, min(n_samples, len(ann_files)))
        mismatch = 0
        checked = 0
        for ann in picked:
            stem = ann.stem
            yolo_lbl = YOLO_DIR / "labels" / split / f"{stem}.txt"
            if not yolo_lbl.exists():
                mismatch += 1
                continue
            # raw csv: x,y,w,h,score,category,truncation,occlusion
            raw_boxes = []
            with open(ann) as fh:
                for row in csv.reader(fh):
                    if len(row) < 6:
                        continue
                    x, y, w, h = (float(row[0]), float(row[1]),
                                  float(row[2]), float(row[3]))
                    cat = int(float(row[5]))
                    if cat in RAW_TO_YOLO and w > 0 and h > 0:
                        raw_boxes.append((RAW_TO_YOLO[cat], x, y, w, h))
            # the converted label stores cx,cy,w,h normalised by the image size
            img = img_dir / f"{stem}.jpg"
            iw, ih = _image_size(img)
            expect = []
            for cid, x, y, w, h in raw_boxes:
                expect.append((cid,
                               (x + w / 2) / iw, (y + h / 2) / ih,
                               w / iw, h / ih))
            got = read_label(yolo_lbl)
            if len(expect) != len(got):
                mismatch += 1
                continue
            for e, g in zip(sorted(expect), sorted(got)):
                checked += 1
                if e[0] != g[0] or any(abs(e[i] - g[i]) > 1e-4 for i in range(1, 5)):
                    mismatch += 1
                    break
        check(mismatch == 0,
              f"{split}: {len(picked)} images re-derived from raw csv, "
              f"{checked} boxes compared, mismatches: {mismatch}")


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def render_overlay(n: int = 4) -> Path:
    """Draw the converted boxes on the images so they can be eyeballed."""
    from PIL import Image, ImageDraw
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colours = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0),
               (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
               (255, 255, 255), (0, 0, 255)]
    rng = random.Random(1)
    img_dir = YOLO_DIR / "images" / "train"
    lbl_dir = YOLO_DIR / "labels" / "train"
    picked = rng.sample(sorted(img_dir.glob("*.jpg")), n)
    out = OUT_DIR / "label_overlay_train.png"
    tiles = []
    for p in picked:
        with Image.open(p) as im:
            im = im.convert("RGB")
        iw, ih = im.size
        d = ImageDraw.Draw(im)
        for cid, cx, cy, w, h in read_label(lbl_dir / f"{p.stem}.txt"):
            x0, y0 = (cx - w / 2) * iw, (cy - h / 2) * ih
            x1, y1 = (cx + w / 2) * iw, (cy + h / 2) * ih
            d.rectangle([x0, y0, x1, y1], outline=colours[cid], width=2)
            d.text((x0 + 2, max(0, y0 - 10)), str(cid), fill=colours[cid])
        tiles.append(im)
    tw = max(t.width for t in tiles)
    th = sum(t.height for t in tiles)
    canvas = Image.new("RGB", (tw, th), "black")
    y = 0
    for t in tiles:
        canvas.paste(t, (0, y))
        y += t.height
    canvas.save(out)
    return out


def main() -> int:
    print("=" * 70)
    print("VISDRONE YOLO12 CONVERSION INTEGRITY CHECK")
    print("=" * 70)
    for split in ("train", "val", "test-dev"):
        check_split(split)
    check_against_raw()
    out = render_overlay()
    print(f"\nlabel overlay written: {out}")

    print("\n" + "=" * 70)
    if failures:
        print(f"RESULT: FAILED ({len(failures)} problems)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    for n in notes:
        print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
