"""Render the box-downsampled control dataset for the Haar-stem arms.

The ``stock_boxdown_1280`` arm is the control for the HIGH-RES PIXELS: it
runs the STOCK 640-px architecture on images that were 1280 px and were
then box-downsampled to 640 px.

Why it needs a rendered dataset rather than a model change
----------------------------------------------------------
The arm's question is "what do the extra pixels buy, on their own, with
no lossless stem?".  For that to be a clean control, the MODEL must be
the stock one - so the downsampling has to happen to the IMAGES, before
the model ever sees them.  Downsampling inside the model would be a
different architecture, and the comparison would be confounded.

The downsampling is a plain BOX filter (area average), which is the same
operation the Haar stem's comparison control uses, so the two arms see
images produced by the same rule.

The LABELS are symlinked, not copied: the boxes are normalised
coordinates, and a uniform downscale leaves them exactly unchanged.  So
the label files are the same files, and there is no chance of a label
being subtly altered along with the image.

The VALIDATION split is left ALONE (the clean one), so the per-epoch
validation metric is comparable with every other run in the study.  The
arm's own evaluation is on the same clean val split as every other arm -
what differs is only the TRAINING images.

Usage::

    python3 -m ofsw.render_boxdown --split train --size 640
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

SRC = ROOT / "datasets" / "visdrone_yolo12"


def box_downsample(arr: np.ndarray, size: int, via: int | None = None) -> np.ndarray:
    """Downsample an image with a box (area-average) filter.

    A box filter is the right choice because it is what a DOWNSAMPLED
    image means for a detector: each output pixel is the mean of the
    input pixels it covers.  It is also the operation that loses exactly
    the high-frequency content the Haar stem keeps - so the control is
    the right counterfactual for the method.

    ``via`` is the size the image is UPSCALED to first, which is what
    makes this arm a genuine control for the high-res pixels: the image
    goes out to 1280 and comes back to 640, so the pixels have been
    through exactly the same resampling path as the Haar arm's input,
    and only the lossless stem is missing.

    The ASPECT RATIO is preserved.  The labels are normalised to the
    original image's box, so any non-uniform change would move the
    objects relative to their labels.  A uniform scale leaves them
    exactly correct.
    """
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    h, w = t.shape[-2:]
    if via:
        # Round the long side to the intermediate size, keeping the
        # aspect ratio (and rounding to a multiple of 32 so the size is
        # a legal network input dimension).
        scale = via / max(h, w)
        nh = max(32, int(round(h * scale / 32)) * 32)
        nw = max(32, int(round(w * scale / 32)) * 32)
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        h, w = nh, nw
    scale = size / max(h, w)
    nh = max(32, int(round(h * scale / 32)) * 32)
    nw = max(32, int(round(w * scale / 32)) * 32)
    t = F.interpolate(t, size=(nh, nw), mode="area")
    return t.squeeze(0).permute(1, 2, 0).numpy()


def render(split: str, size: int, out_name: str, via: int | None = None) -> Path:
    """Render one split, box-downsampled to ``size``, into ``out_name``."""
    img_dir = SRC / "images" / split
    lbl_dir = SRC / "labels" / split
    out_root = SRC / out_name
    out_img = out_root / "images"
    out_lbl = out_root / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_dir.glob("*.jpg"))
    print(f"[boxdown] {split} -> {out_name}: {len(imgs)} images at {size} px"
          + (f" (via {via} px)" if via else ""), flush=True)

    for i, ip in enumerate(imgs):
        dst = out_img / ip.name
        if not dst.exists():
            arr = np.asarray(Image.open(ip).convert("RGB")).astype(np.float32) / 255.0
            small = box_downsample(arr, size, via=via)
            out = (small * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(out).save(dst, quality=95)

        # The labels are normalised coordinates, so a uniform downscale
        # leaves them EXACTLY unchanged.  They are symlinked so the two
        # are provably the same files.
        lp = lbl_dir / f"{ip.stem}.txt"
        link = out_lbl / lp.name
        if lp.exists() and not link.exists():
            link.symlink_to(lp.resolve())

        if (i + 1) % 1000 == 0:
            print(f"[boxdown]   {i + 1}/{len(imgs)}", flush=True)

    yaml_path = out_root / "data.yaml"
    # The VALIDATION split stays CLEAN, so the per-epoch validation
    # metric is comparable with every other run in the study and does not
    # measure "how well does the model fit a box-downsampled image".
    val_ref = f"{SRC / 'images' / 'val'}\n"
    yaml_path.write_text(
        f"path: {out_root}\n"
        f"train: {out_img}\n"
        f"val: {val_ref}"
        "nc: 10\n"
        "names: {0: pedestrian, 1: person, 2: bicycle, 3: car, 4: van,\n"
        "       5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}\n"
    )
    print(f"[boxdown] wrote {yaml_path}")
    return yaml_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--via", type=int, default=0,
                    help="upscale to this size first (the control for the "
                         "high-res pixels); 0 = no upscale")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_name = args.out or f"train_boxdown{args.size}"
    render(args.split, args.size, out_name, via=args.via or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
