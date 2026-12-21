#!/usr/bin/env python3
"""Where does the Haar variant lose its baseline performance?

The question
------------
    The Haar variants are 0.7 to 1.7 AP behind the stock baseline.  The
    plan says the Haar module should be initialised so the pretrained
    weights stay useful.  ``ofsw.modules.HaarDown.init_from_conv`` fits
    the 1x1 reduction by least squares, but it fits it against
    ``torch.randn`` - RANDOM GAUSSIAN NOISE.

    That matters, because the Haar bands have wildly different scales on
    real images.  On the validation set:

        ll (approximation)  mean |x| = 0.463
        lh (h-detail)       mean |x| = 0.019
        hl (v-detail)       mean |x| = 0.014
        hh (diagonal)       mean |x| = 0.008

    A 1x1 convolution over all four bands is therefore an ill-conditioned
    problem: the fit is dominated by the approximation band and the
    detail bands are almost free to take any value.  Random Gaussian
    input has no such imbalance, so the fit is optimised for the wrong
    input distribution.

What this script measures
-------------------------
    It compares several constructions by their VALIDATION mAP, all at
    INITIALISATION (no training at all).  A construction that starts at
    the stock model's score is one that preserves the pretrained
    behaviour; one that starts lower is one that does not.

    1. ``stock``            - the pretrained YOLOv12s, untouched.
    2. ``haar_none``        - the current implementation (lstsq on randn).
    3. ``haar_realfit``     - the same, but the lstsq is fitted on REAL
                               images instead of random noise.
    4. ``haar_parallel``    - the strided convolution is KEPT and the
                               Haar branch is added as a parallel branch
                               fused by a residual sum whose weight starts
                               at ZERO.  This starts EXACTLY at the stock
                               model and can only learn a gain.

    The mAP of (4) must equal the mAP of (1) to within numerical noise.
    If it does not, there is a bug in the parallel branch.  The gap
    between (2) and (4) is the price the current implementation pays for
    its initialisation.

Usage::

    python3 ofsw/diag_init_val.py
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

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ofsw.evaluator import EVAL_KWARGS  # noqa: E402

ROOT = _ROOT
WEIGHTS = ROOT / "yolo12s.pt"
DATA = ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"


def real_images(n: int = 32, seed: int = 0) -> torch.Tensor:
    """``n`` real validation images, letterboxed to 640x640."""
    import numpy as np
    from PIL import Image
    from ultralytics.data.utils import check_det_dataset

    ds = check_det_dataset(str(DATA))
    val_dir = Path(ds["val"])
    img_dir = val_dir / "images"
    if not img_dir.exists():
        img_dir = val_dir
    files = sorted(p for p in img_dir.rglob("*")
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
    if not files:
        raise SystemExit(f"no images under {img_dir}")

    imgs = []
    for p in files:
        im = Image.open(p).convert("RGB").resize((640, 640), Image.BILINEAR)
        imgs.append(np.asarray(im))
    arr = np.stack(imgs).astype("float32") / 255.0
    return torch.from_numpy(np.transpose(arr, (0, 3, 1, 2)))


def val_map(model) -> tuple[float, float]:
    """Validation mAP50 and mAP50-95 of a model, with the shared evaluator."""
    from ultralytics.models.yolo.detect import DetectionValidator

    args = {
        "data": str(DATA),
        **EVAL_KWARGS,
        "plots": False, "save_json": False,
        "project": str(ROOT / "runs"), "name": "_diag_init",
        "exist_ok": True, "verbose": False, "device": "0", "half": False,
        "save_txt": False, "save_hybrid": False, "rect": False,
        "single_cls": False, "classes": None, "agnostic_nms": False,
        "augment": False, "task": "detect", "mode": "val",
        "model": str(WEIGHTS), "dnn": False, "nms": False,
        "stream_buffer": False, "save_conf": False, "save_crop": False,
        "show": False, "show_labels": False, "show_conf": False,
        "show_boxes": False, "line_width": None, "format": "torchscript",
        "keras": False, "optimize": False, "int8": False, "dynamic": False,
        "simplify": True, "opset": None, "workspace": None, "seed": 0,
    }
    validator = DetectionValidator(args=args)
    metrics = validator(model=model)
    box = getattr(metrics, "box", None) or validator.metrics.box
    return float(box.map50), float(box.map)


# ------------------------------------------------------------------ #
# The parallel Haar branch
# ------------------------------------------------------------------ #
class ParallelHaarDown(nn.Module):
    """The strided convolution KEPT, plus a zero-initialised Haar branch.

    ``out = conv_path(x) + alpha * haar_path(x)`` with ``alpha`` starting
    at exactly 0.  The model therefore starts *identically* to the stock
    model and can only learn a gain - it can never be worse than the
    baseline at initialisation, and the pretrained convolution is never
    discarded.

    This is the construction the plan suggests for making the Haar idea
    safe: the question it answers is "can the Haar branch learn
    something useful", not "can the network recover from a bad
    initialisation".
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, act: nn.Module,
                 c1: int, c2: int):
        super().__init__()
        self.conv_path = nn.Sequential(conv, bn, act)
        self.reduce = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = act
        self.alpha = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.reduce.weight, std=0.01)
        nn.init.zeros_(self.bn.weight)
        nn.init.ones_(self.bn.running_var)
        nn.init.zeros_(self.bn.running_mean)
        nn.init.zeros_(self.bn.bias)

    def forward(self, x):
        from ofsw.modules import haar_decompose
        base = self.conv_path(x)
        feats = torch.cat(haar_decompose(x), dim=1)
        haar = self.act(self.bn(self.reduce(feats)))
        return base + self.alpha * haar


def build_parallel(model, indices):
    """Replace the given layers with the parallel-branch construction."""
    from ofsw.build import _is_stride2_conv, _set_layer_attrs

    for i in indices:
        old = model.model[i]
        assert _is_stride2_conv(old)
        c1 = old.conv.in_channels
        c2 = old.conv.out_channels
        new = ParallelHaarDown(old.conv, old.bn, old.act, c1, c2)
        _set_layer_attrs(new, i, old.f, old)
        model.model[i] = new
    return model


def build_stock():
    from ultralytics.nn.tasks import DetectionModel
    from ofsw.build import _transfer
    m = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(m, WEIGHTS)
    return m


def build_haar(gate="none", realfit=False, images=None):
    from ultralytics.nn.tasks import DetectionModel
    from ofsw.build import HAAR_STAGE_SETS, _transfer, replace_conv_with_haar
    from ofsw.modules import HaarDown

    m = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(m, WEIGHTS)
    indices = HAAR_STAGE_SETS["p2p3"]

    # Replace, but keep a reference to the originals so we can re-fit.
    from ofsw.build import _is_stride2_conv
    originals = {}
    for i in indices:
        layer = m.model[i]
        assert _is_stride2_conv(layer)
        originals[i] = layer

    replace_conv_with_haar(m, indices, gate=gate)

    if realfit:
        # Re-fit the 1x1 reduction against REAL images, using the
        # convolution's true output as the target.
        from ofsw.modules import haar_decompose
        with torch.no_grad():
            feats = images
            targets = {}
            for i in indices:
                layer = originals[i]
                targets[i] = layer(feats)
                feats = layer(feats)
            for i in indices:
                haar = m.model[i]
                conv = originals[i].conv
                a = torch.cat(haar_decompose(feats), dim=1)
                a = a.permute(0, 2, 3, 1).reshape(-1, 4 * conv.in_channels)
                b = targets[i].permute(0, 2, 3, 1).reshape(-1, conv.out_channels)
                # Solve for the 1x1 weights in the least-squares sense.
                w = torch.linalg.lstsq(a.double(), b.double()).solution
                haar.reduce.weight.copy_(
                    w.t().float().reshape(conv.out_channels, 4 * conv.in_channels, 1, 1))
                haar.bn.weight.copy_(originals[i].bn.weight)
                haar.bn.bias.copy_(originals[i].bn.bias)
                haar.bn.running_mean.copy_(originals[i].bn.running_mean)
                haar.bn.running_var.copy_(originals[i].bn.running_var)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(0)
    imgs = real_images(args.images)

    print("=" * 70)
    print("Validation mAP at INITIALISATION (no training at all)")
    print(f"evaluator: conf={EVAL_KWARGS['conf']} iou={EVAL_KWARGS['iou']}")
    print("=" * 70)

    results = {}

    m = build_stock()
    results["stock"] = val_map(m)
    print(f"  stock            mAP50={results['stock'][0]:.4f}  "
          f"mAP50-95={results['stock'][1]:.4f}")

    m = build_haar(gate="none", realfit=False)
    results["haar_none (randn lstsq)"] = val_map(m)
    print(f"  haar_none        mAP50={results['haar_none (randn lstsq)'][0]:.4f}  "
          f"mAP50-95={results['haar_none (randn lstsq)'][1]:.4f}")

    m = build_haar(gate="none", realfit=True, images=imgs)
    results["haar_none (realfit lstsq)"] = val_map(m)
    print(f"  haar_realfit     mAP50={results['haar_none (realfit lstsq)'][0]:.4f}  "
          f"mAP50-95={results['haar_none (realfit lstsq)'][1]:.4f}")

    m = build_parallel(build_stock(), (1, 3))
    results["haar_parallel (zero-init)"] = val_map(m)
    print(f"  haar_parallel    mAP50={results['haar_parallel (zero-init)'][0]:.4f}  "
          f"mAP50-95={results['haar_parallel (zero-init)'][1]:.4f}")

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    base = results["stock"]
    for name, (m50, m95) in results.items():
        print(f"  {name:<28} Δ mAP50 = {m50 - base[0]:+.4f}   "
              f"Δ mAP50-95 = {m95 - base[1]:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
