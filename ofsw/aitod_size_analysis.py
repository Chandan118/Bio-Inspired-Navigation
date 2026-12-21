#!/usr/bin/env python3
"""The AI-TOD object-size statistics, measured from the labels.

WHY THIS FILE EXISTS
--------------------
The manuscript attributes the method's AI-TOD loss to the input size:
AI-TOD's images are natively 800x800, and the method's design point is a
1280-px input, so the method evaluates an up-sampled image while the
matched control evaluates one at its own native-ish size.

That explanation is a HYPOTHESIS, and a hypothesis that explains a
negative result needs evidence, not just a plausible story.  This
script produces the evidence: it measures the ground-truth object
sizes on AI-TOD and on VisDrone, so the two datasets can be compared
on the quantity the hypothesis actually talks about.

WHAT IT MEASURES
----------------
For each dataset, the ground-truth box areas in the ORIGINAL image, and
the same boxes expressed as a fraction of the image, because the
question is not "how big is an object" but "how big is an object
RELATIVE TO THE IMAGE, and therefore how does it land after a resize".

The decisive quantity is the object size AFTER the resize each arm
actually performs:

    native 800 px image -> method evaluates at 1280 px  (scale 1.60)
    native 800 px image -> control evaluates at 736 px  (scale 0.92)

If the method's loss comes from the up-sampling, then the objects that
matter are being magnified by 1.6x into a 1280 px canvas, and the
method's effective object scale is 1.6x the control's on the SAME
pixels.  The hypothesis predicts that the method's advantage, if any,
would come from larger objects - and that on the tiny band, which
dominates the object count, the up-sampling cannot help.

The band breakdown reported here is the same routine the study already
uses (``ofsw/eval_size.py``), so the bands mean the same thing in both
places.

Usage::

    python3 ofsw/aitod_size_analysis.py
    python3 ofsw/aitod_size_analysis.py --out results/aitod_size_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sys as _sys

_sys.path.insert(0, "/home/chandan/.ofsw/pylibs")

import numpy as np  # noqa: E402

#: The COCO size bands, in the SAME units and with the SAME definition
#: as ``ofsw/eval_size.py``: the area of the ground-truth box in the
#: ORIGINAL image, in pixels squared.
SIZE_BANDS = (
    ("tiny", 0.0, 32.0 * 32.0),
    ("small", 32.0 * 32.0, 96.0 * 96.0),
    ("medium", 96.0 * 96.0, float("inf")),
)


def _band_of(area: float) -> str:
    for name, lo, hi in SIZE_BANDS:
        if lo <= area < hi:
            return name
    return SIZE_BANDS[-1][0]


def load_boxes(labels_dir: Path, images_dir: Path) -> list[tuple[float, float]]:
    """Return (width, height) in ORIGINAL PIXELS of every ground-truth box.

    YOLO labels are ``class cx cy w h`` with the geometry NORMALISED to
    the image, so the pixel size is ``w * image_width``.  Getting this
    wrong makes every box 1x1 px, which is what the first version of
    this script did - so the conversion is done per image, against that
    image's own dimensions.

    The image dimensions come from the image file itself rather than
    from a constant, because VisDrone's images are variable-sized and
    AI-TOD's are 800x800.  A script that assumed one size for both
    would mis-scale one of them.

    A label file with no matching image is SKIPPED and counted, not
    silently dropped: a label/image mismatch is a dataset defect worth
    seeing in the output.
    """
    from PIL import Image

    out: list[tuple[float, float]] = []
    unmatched = 0
    for lf in sorted(labels_dir.glob("*.txt")):
        stem = lf.stem
        img = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            cand = images_dir / f"{stem}{ext}"
            if cand.exists():
                img = cand
                break
        if img is None:
            unmatched += 1
            continue
        try:
            with Image.open(img) as im:
                iw, ih = im.size
        except Exception:  # noqa: BLE001 - a corrupt image must not stop the analysis
            unmatched += 1
            continue
        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                w = float(parts[3]) * iw
                h = float(parts[4]) * ih
            except ValueError:
                continue
            out.append((w, h))
    if unmatched:
        print(f"[size-analysis]   {unmatched} label file(s) had no matching image")
    return out


def image_sizes(images_dir: Path) -> list[tuple[int, int]]:
    from PIL import Image

    sizes = []
    for f in sorted(images_dir.glob("*")):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        try:
            with Image.open(f) as im:
                sizes.append(im.size)  # (w, h)
        except Exception:  # noqa: BLE001 - a corrupt file must not stop the analysis
            continue
    return sizes


def describe(name: str, labels_dir: Path, images_dir: Path) -> dict:
    boxes = load_boxes(labels_dir, images_dir)
    sizes = image_sizes(images_dir)

    if not boxes:
        return {"dataset": name, "n_boxes": 0}

    w = np.asarray([b[0] for b in boxes])
    h = np.asarray([b[1] for b in boxes])
    area = w * h
    mean_side = 0.5 * (w + h)

    native_w = float(np.median([s[0] for s in sizes])) if sizes else None
    native_h = float(np.median([s[1] for s in sizes])) if sizes else None

    # The band's counts, on the ORIGINAL image.
    bands: dict[str, int] = {b: 0 for b, _, _ in SIZE_BANDS}
    for a in area:
        bands[_band_of(float(a))] += 1

    # The band counts AFTER each arm's own resize.  This is the
    # quantity the hypothesis turns on: a box's area is multiplied by
    # the square of the scale factor, so a box moves between bands.
    def band_counts_at(scale: float) -> dict[str, int]:
        out = {b: 0 for b, _, _ in SIZE_BANDS}
        for a in area:
            out[_band_of(float(a) * scale * scale)] += 1
        return out

    # The aspect of the annotation: are AI-TOD's objects small AND
    # square-ish (aerial vehicles seen from above)?
    aspect = np.where(w > 0, np.maximum(w, h) / np.maximum(np.minimum(w, h), 1e-6), 1.0)

    res = {
        "dataset": name,
        "n_boxes": int(len(boxes)),
        "n_images": int(len(sizes)),
        "native_size": [native_w, native_h],
        "box_width": {
            "median": float(np.median(w)),
            "mean": float(np.mean(w)),
            "p10": float(np.percentile(w, 10)),
            "p90": float(np.percentile(w, 90)),
        },
        "box_height": {
            "median": float(np.median(h)),
            "mean": float(np.mean(h)),
            "p10": float(np.percentile(h, 10)),
            "p90": float(np.percentile(h, 90)),
        },
        "box_mean_side": {
            "median": float(np.median(mean_side)),
            "mean": float(np.mean(mean_side)),
        },
        "box_area": {
            "median": float(np.median(area)),
            "mean": float(np.mean(area)),
        },
        "aspect_ratio_median": float(np.median(aspect)),
        "fraction_under_20px": float(np.mean(mean_side < 20.0)),
        "fraction_under_32px": float(np.mean(mean_side < 32.0)),
        "bands_at_native": bands,
    }

    # The resize the two arms actually perform, and the band counts
    # each of them sees.
    if native_w and native_h:
        for label, size in (("method_1280", 1280.0), ("control_736", 736.0)):
            scale = size / float((native_w + native_h) / 2.0)
            res[f"{label}_scale"] = scale
            res[f"{label}_bands"] = band_counts_at(scale)
            # The effective object size the network sees.
            res[f"{label}_mean_side_median"] = float(np.median(mean_side) * scale)

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "aitod_size_analysis.json"))
    ap.add_argument("--markdown", default=str(ROOT / "results" / "AITOD_SIZE_ANALYSIS.md"))
    args = ap.parse_args()

    ds = ROOT / "datasets"

    specs = [
        ("AI-TOD", ds / "aitod_phaseD" / "labels" / "val",
         ds / "aitod_phaseD" / "images" / "val"),
        ("VisDrone", ds / "visdrone_yolo12" / "labels" / "val",
         ds / "visdrone_yolo12" / "images" / "val"),
    ]

    out = {
        "purpose": (
            "The measured object-size statistics behind the AI-TOD "
            "explanation: AI-TOD's images are natively 800x800 and the "
            "method's design point is a 1280-px input, so the method "
            "evaluates an up-sampled image.  This file measures the "
            "ground-truth sizes that the claim refers to, so the claim "
            "can be checked rather than asserted."
        ),
        "band_definition": "COCO bands on the ORIGINAL image: tiny < 32^2, "
                           "small 32^2..96^2, medium >= 96^2",
        "datasets": {},
    }

    for name, ldir, idir in specs:
        if not ldir.exists():
            out["datasets"][name] = {"error": f"{ldir} does not exist"}
            continue
        out["datasets"][name] = describe(name, ldir, idir)
        print(f"[size-analysis] {name}: {out['datasets'][name].get('n_boxes', 0)} boxes")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[size-analysis] wrote {args.out}")

    # ---- the markdown rendering ----
    md = ["# AI-TOD object sizes — the evidence behind the explanation", ""]
    md.append(out["purpose"])
    md.append("")
    md.append("| quantity | AI-TOD | VisDrone |")
    md.append("|---|---|---|")

    a = out["datasets"].get("AI-TOD", {})
    v = out["datasets"].get("VisDrone", {})

    def row(label, key, fmt="{:.1f}"):
        av = a.get(key)
        vv = v.get(key)
        if isinstance(av, dict):
            av = av.get("median")
        if isinstance(vv, dict):
            vv = vv.get("median")
        if av is None or vv is None:
            return
        try:
            md.append(f"| {label} | {fmt.format(av)} | {fmt.format(vv)} |")
        except (TypeError, ValueError):
            pass

    row("images", "n_images", "{:.0f}")
    row("ground-truth instances", "n_boxes", "{:.0f}")
    row("native size (median w, h)", "native_size", "{:.0f}")
    row("box width, median (px)", "box_width")
    row("box height, median (px)", "box_height")
    row("box mean side, median (px)", "box_mean_side")
    row("fraction under 20 px", "fraction_under_20px", "{:.3f}")
    row("fraction under 32 px", "fraction_under_32px", "{:.3f}")

    md.append("")
    md.append("### The bands each arm actually sees, after its own resize")
    md.append("")
    md.append("| dataset / arm | scale | tiny | small | medium |")
    md.append("|---|---|---|---|---|")
    for dname, d in out["datasets"].items():
        for arm in ("method_1280", "control_736"):
            key = f"{arm}_bands"
            if key not in d:
                continue
            b = d[key]
            md.append(
                f"| {dname} / `{arm}` | {d.get(arm + '_scale', 0):.3f} | "
                f"{b.get('tiny', 0)} | {b.get('small', 0)} | {b.get('medium', 0)} |"
            )

    Path(args.markdown).write_text("\n".join(md) + "\n")
    print(f"[size-analysis] wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
