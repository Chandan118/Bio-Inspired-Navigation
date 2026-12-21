"""Build the space-to-depth / Haar STEM variants of YOLOv12.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/build_stem.py --list
    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/build_stem.py --stem haar --pretrained yolo12s.pt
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

from ofsw.stem import HaarStem, SpaceToDepthStem

ROOT = Path(__file__).resolve().parent.parent

STEMS = ("s2d", "haar")


def _set_layer_attrs(new: nn.Module, index: int, f, old: nn.Module) -> None:
    new.i = index
    new.f = f
    new.type = f"{type(old).__name__}"
    new.np = sum(p.numel() for p in new.parameters())


def replace_stem(model: DetectionModel, stem: str = "haar") -> int:
    """Replace the FIRST backbone stride-2 convolution with the stem.

    Layer 0 is ``Conv(64, 3, 2)`` in yolo12.yaml, which at the ``s``
    scale becomes ``Conv(16, 3, 3, 2)`` - a 3x3 stride-2 convolution from
    3 channels to 16.  That is the stage that discards half the input
    pixels, so it is the stage the stem has to replace.

    The stem keeps the SAME output shape (stride 2, ``c_out`` channels),
    so the stride geometry of the whole network is unchanged and the
    Detect head is untouched.
    """
    old = model.model[0]
    if not isinstance(old, Conv):
        raise SystemExit(f"layer 0 is not a Conv (got {type(old).__name__})")
    c1 = old.conv.in_channels
    c2 = old.conv.out_channels
    if stem == "s2d":
        new = SpaceToDepthStem(c1, c2, k=old.conv.kernel_size[0])
    elif stem == "haar":
        new = HaarStem(c1, c2, k=old.conv.kernel_size[0])
    else:
        raise SystemExit(f"unknown stem {stem!r}")
    new.init_from_conv(old.conv, old.bn)
    _set_layer_attrs(new, 0, old.f, old)
    model.model[0] = new
    return 0


def build_stem_model(pretrained: Path | None, stem: str = "haar",
                      nc: int = 10) -> DetectionModel:
    """Stock YOLOv12 with the first stride-2 convolution replaced by the stem."""
    model = DetectionModel("yolo12s.yaml", nc=nc, verbose=False)
    if pretrained is not None:
        from ultralytics.nn.tasks import attempt_load_one_weight
        weights, _ = attempt_load_one_weight(str(pretrained))
        model.load(weights, verbose=False)
    replace_stem(model, stem=stem)
    print(f"[ofsw] replaced layer 0 with {stem} stem")
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="haar", choices=list(STEMS))
    ap.add_argument("--pretrained", default=str(ROOT / "yolo12s.pt"))
    ap.add_argument("--nc", type=int, default=10)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print("stems:", ", ".join(STEMS))
        return 0

    model = build_stem_model(Path(args.pretrained), stem=args.stem, nc=args.nc)
    x = torch.zeros(1, 3, 1024, 1024)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"[ofsw] forward OK at 1024px, output shape {tuple(out[0].shape)}")
    print(f"[ofsw] params: {sum(p.numel() for p in model.parameters()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
