#!/usr/bin/env python3
"""Deterministic 300-image DOTA held-out split for Paper 2 item (a).

Implements the rule frozen in ``paper2/STRENGTHEN_PAPER2_PLAN.md`` section 1
(written 2026-12-20, before any held-out image was listed):

* Population: the train images that are on disk AND have a verified sha256
  record in ``datasets/dota_v15_raw/train/image_sha256.jsonl``. An image
  without a hash record is refused (the script exits non-zero).
* Order: ``random.Random(SEED).shuffle`` of the sorted file-name list,
  SEED = 0.
* Walk the shuffled list in order and keep an image unless it is flagged as
  a near-duplicate of any usable val image. Flagged images are skipped and
  the walk continues with the NEXT image - no re-shuffle, no second draw.
  The final 300 are the first 300 non-flagged entries.
* Near-duplicate test against the val images: dHash (9x8 grayscale resize,
  adjacent-pixel comparison) and aHash (8x8 mean) with Hamming distance
  <= 6 on either, AND a size match (image width and height equal) AND a
  source match (the ``imagesource:`` metadata line in the DOTA label file;
  a val image without a label file is treated as unknown source and can
  never flag a candidate).

The output is a JSON file with the 300 kept names, the flagged (name, val
match, distances) entries and a sha256 of the sorted kept list. The script
is read-only on the datasets: it writes only the output JSON.

Usage::

    python3 ofsw/dota_holdout_split.py            # walk, print, write JSON
    python3 ofsw/dota_holdout_split.py --dry-run  # print only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/chandan/munna")
DOTA = ROOT / "datasets/dota_v15_raw"
TRAIN_IMG = DOTA / "train/images"
TRAIN_HASHES = DOTA / "train/image_sha256.jsonl"
TRAIN_LABELS = DOTA / "train/labels"
VAL_IMG = DOTA / "val/images"
VAL_LABELS = DOTA / "val/labels"
OUT = ROOT / "paper2/results/dota_holdout_split.json"

SEED = 0
KEEP = 300
DHASH_MAX = 6
AHASH_MAX = 6


def load_hash_records() -> dict[str, dict]:
    rec: dict[str, dict] = {}
    for line in TRAIN_HASHES.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        rec[Path(e["path"]).name] = e
    return rec


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gray64x64(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("L").resize((64, 64), Image.LANCZOS),
                          dtype=np.float64)


def _resize_ints(p: Path, w: int, h: int) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("L").resize((w, h), Image.LANCZOS),
                          dtype=np.float64)


def dhash(p: Path) -> np.ndarray:
    a = _resize_ints(p, 9, 8)
    return (a[:, 1:] > a[:, :-1]).flatten()


def ahash(p: Path) -> np.ndarray:
    a = _resize_ints(p, 8, 8)
    return (a > a.mean()).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def image_size(p: Path) -> tuple[int, int]:
    with Image.open(p) as im:
        return im.size  # (width, height)


def label_source(p: Path) -> str | None:
    """Return the ``imagesource:`` metadata value, or None if unknown."""
    if not p.exists():
        return None
    for line in p.read_text(errors="replace").splitlines():
        if line.strip().lower().startswith("imagesource:"):
            return line.split(":", 1)[1].strip()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    records = load_hash_records()
    on_disk = sorted(p.name for p in TRAIN_IMG.glob("*.png"))
    unhashed = [n for n in on_disk if n not in records]
    if unhashed:
        print(f"[split] REFUSED: {len(unhashed)} train images have no hash "
              f"record, e.g. {unhashed[:5]}")
        return 2
    bad = [n for n in on_disk if records[n].get("matches_mirror") is False]
    if bad:
        print(f"[split] REFUSED: {len(bad)} hash records do not match the "
              f"mirror, e.g. {bad[:5]}")
        return 2
    print(f"[split] population: {len(on_disk)} hashed train images")

    val_names = sorted(p.name for p in VAL_IMG.glob("*.png"))
    val, val_unreadable = [], []
    for n in val_names:
        p = VAL_IMG / n
        try:
            size, dh, ah = image_size(p), dhash(p), ahash(p)
        except OSError as exc:
            # P0179.png is corrupt upstream: its sha256 matches the mirror
            # and libpng fails too. It is recorded, never silently dropped.
            val_unreadable.append({"name": n, "error": str(exc)})
            continue
        val.append({"name": n, "size": size, "dhash": dh, "ahash": ah,
                    "source": label_source(VAL_LABELS / (p.stem + ".txt"))})
    print(f"[split] val references: {len(val)} usable of {len(val_names)} "
          f"({sum(v['source'] is not None for v in val)} with a source label); "
          f"unreadable: {[v['name'] for v in val_unreadable]}")
    if not val:
        print("[split] REFUSED: no usable val image for the duplicate check")
        return 2

    order = list(on_disk)
    random.Random(SEED).shuffle(order)

    kept: list[str] = []
    flagged: list[dict] = []
    for name in order:
        if len(kept) == KEEP:
            break
        p = TRAIN_IMG / name
        try:
            size = image_size(p)
            dh, ah = dhash(p), ahash(p)
        except OSError as exc:
            print(f"[split] REFUSED: train image {name} unreadable ({exc})")
            return 2
        source = label_source(TRAIN_LABELS / (p.stem + ".txt"))
        match = None
        for v in val:
            if v["size"] != size:
                continue
            if v["source"] is not None and source is not None and v["source"] != source:
                continue
            dd, ad = hamming(dh, v["dhash"]), hamming(ah, v["ahash"])
            if dd <= DHASH_MAX or ad <= AHASH_MAX:
                match = {"val": v["name"], "dhash": dd, "ahash": ad,
                         "size": list(size), "source": source}
                break
        if match is not None:
            flagged.append({"name": name, **match})
        else:
            kept.append(name)

    if len(kept) < KEEP:
        print(f"[split] ERROR: only {len(kept)} kept, the walk ran out")
        return 1

    kept_sorted = sorted(kept)
    split_sha = hashlib.sha256(
        "\n".join(kept_sorted).encode()).hexdigest()
    out = {"seed": SEED, "keep": KEEP, "population": len(on_disk),
           "val_images": len(val), "dhash_max": DHASH_MAX,
           "ahash_max": AHASH_MAX, "kept": kept_sorted,
           "kept_in_walk_order": kept, "flagged": flagged,
           "split_sha256": split_sha}
    print(f"[split] flagged (skipped) images: {len(flagged)}")
    for f in flagged:
        print(f"  FLAG {f['name']} ~ val {f['val']} dHash {f['dhash']} "
              f"aHash {f['ahash']} size {f['size']} source {f['source']}")
    print(f"[split] kept {len(kept)} images")
    print(f"[split] first 10 kept (walk order): {kept[:10]}")
    print(f"[split] split_sha256 = {split_sha}")
    if args.dry_run:
        print("[split] dry run: nothing written")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[split] wrote {OUT} (sha256 {sha256_file(OUT)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
