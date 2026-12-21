"""Measure what a space-to-depth / Haar STEM actually buys.

The claim under test
--------------------
The idea is "resolution without the FLOPs": feed a large image into a
lossless wavelet stem, so the backbone sees a small grid but the image's
full information content is preserved, and get the big input's accuracy
at the small input's cost.

Three things have to be true for that to work, and none of them is
obvious:

1. **The stem must be information-preserving.**  A stride-2 convolution
   throws away half the input pixels; the stem must not.  (This is
   pinned in ``ofsw/tests/test_stem.py``.)

2. **The stem must not cost extra.**  The stem's learned expansion sees
   ``4 * c_in`` channels instead of ``c_in``, so it is slightly MORE
   expensive than the convolution it replaces - not less.  The saving has
   to come from the reduced GRID.

3. **The saving has to be real.**  If the stem's output grid is the same
   size as the stock model's grid at the same input, the whole network
   costs the same and there is nothing to win.

Point 3 is where the naive version of the idea fails: a stride-2 stem at
1024 px produces a 512 px grid, which is exactly the grid stock
produces at 1024 px.  The backbone cost is therefore UNCHANGED
(55 GFLOPs), and the stem buys nothing in cost.

The way to actually get the saving is to make the stem's total stride
FOUR: a 1024 px image is reduced to a 256 px grid, so the backbone runs
at a quarter of the pixels - roughly the cost of stock at 512 px - while
the information that survives is the information of the full 1024 px
image.

This script measures all of that, so the decision is made on numbers
rather than on the argument.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/measure_stem.py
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

import torch
import torch.nn as nn

from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------- #
def build_stock(nc: int = 10) -> DetectionModel:
    return DetectionModel("yolo12s.yaml", nc=nc, verbose=False)


def build_stem(stem: str = "haar", stride: int = 2, nc: int = 10) -> DetectionModel:
    """Stock YOLO12 with the first stage replaced by a stem of the given stride.

    ``stride=2`` keeps the stock geometry exactly (the naive version).
    ``stride=4`` reduces the grid twice as much, which is where the
    actual cost saving comes from.
    """
    from ofsw.build_stem import replace_stem

    model = build_stock(nc=nc)
    replace_stem(model, stem=stem)
    if stride == 4:
        _make_stem_stride4(model)
    return model


def _make_stem_stride4(model: DetectionModel) -> None:
    """Turn the stem's total stride from 2 into 4.

    The stem currently does a stride-2 wavelet transform.  To get a
    total stride of 4 the transform is applied twice: the wavelet
    reduces 1024 -> 512 and a second one reduces 512 -> 256.

    Applying the wavelet TWICE is a two-level Haar decomposition, which
    is the natural thing for a wavelet stem to do and gives four bands
    per level instead of one - so the second level's bands are the
    detail bands of the first level's approximation.  It is still exactly
    invertible as a whole.
    """
    layer = model.model[0]
    c_in = layer.c_in

    if hasattr(layer, "dwt"):
        from ofsw.stem import haar_stem_kernels

        dwt2 = nn.Conv2d(c_in * 4, c_in * 16, 2, 2, 0, groups=c_in * 4, bias=False)
        with torch.no_grad():
            dwt2.weight.copy_(haar_stem_kernels().repeat(c_in * 4, 1, 1, 1))
        layer.dwt2 = dwt2
        layer.conv = nn.Conv2d(c_in * 16, layer.c_out, layer.k, 1,
                                padding=layer.k // 2, bias=False)
        layer.bn = nn.BatchNorm2d(layer.c_out)
        layer.act = nn.SiLU()

        def forward(x):
            y = layer.dwt(layer.input_proj(x))
            y = layer.dwt2(y)
            return layer.act(layer.bn(layer.conv(y)))

        layer.forward = forward
    else:
        # The space-to-depth stem: a second 2x2 unshuffle.
        layer.pixel_unshuffle2 = nn.PixelUnshuffle(2)
        layer.conv = nn.Conv2d(c_in * 16, layer.c_out, layer.k, 1,
                                padding=layer.k // 2, bias=False)
        layer.bn = nn.BatchNorm2d(layer.c_out)
        layer.act = nn.SiLU()

        def forward(x):
            y = layer.pixel_unshuffle(layer.input_proj(x))
            y = layer.pixel_unshuffle2(y)
            return layer.act(layer.bn(layer.conv(y)))

        layer.forward = forward

    layer.np = sum(q.numel() for q in layer.parameters())


# ---------------------------------------------------------------------- #
def measure(name: str, model: DetectionModel, imgsz: int) -> dict:
    """GFLOPs and parameters at the given input size."""
    g = get_flops(model, imgsz)
    p = sum(q.numel() for q in model.parameters())
    return {"variant": name, "imgsz": imgsz, "gflops": g, "params": p}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", type=int, default=10)
    ap.add_argument("--sizes", default="640,800,1024,1280")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]

    rows = []
    for S in sizes:
        rows.append(measure(f"stock@{S}", build_stock(args.nc), S))

    for stem in ("haar", "s2d"):
        for stride in (2, 4):
            name = f"{stem}_stem_s{stride}"
            try:
                m = build_stem(stem=stem, stride=stride, nc=args.nc)
            except Exception as exc:  # a broken design must not stop the table
                print(f"[ofsw] {name} failed to build: {exc}")
                continue
            for S in sizes:
                rows.append(measure(f"{name}@{S}", m, S))

    print()
    print(f"{'variant':28s} {'GFLOPs':>9s} {'params':>12s}")
    print("-" * 52)
    for r in rows:
        print(f"{r['variant']:28s} {r['gflops']:9.2f} {r['params']:12,d}")

    print()
    print("The cost-matched target: beat stock_1024's 0.3285 mAP50-95")
    print("at a GFLOPs number well below stock_1024's 55.15.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
