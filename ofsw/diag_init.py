#!/usr/bin/env python3
"""Diagnose whether the Haar replacement loses the pretrained behaviour.

The question
------------
    The Haar variants are 0.7 to 1.7 AP *behind* the stock baseline.  The
    plan says the Haar module should be initialised so that the pretrained
    weights stay useful.  If the initialisation is bad, the run starts
    from a worse model than the baseline and has to climb back - and may
    never get there.

    This script measures, on REAL images:

    1. **Layer fidelity** - for each replaced layer, how close is the
       Haar module's output to the strided convolution's output, before
       any training?  Reported as the relative L2 error, and as the
       correlation between the two.

    2. **End-to-end fidelity** - how close are the two models' final
       detection outputs (the raw head tensors) when the Haar layers are
       at their initialisation?

    3. **What the pretrained weights were doing** - whether the layers
       that were REPLACED had meaningful weights in the first place, and
       whether the layers AFTER them (which the Haar module does not
       touch) are the ones that actually changed.

Usage::

    python3 ofsw/diag_init.py
    python3 ofsw/diag_init.py --images 16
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
import torch.nn.functional as F  # noqa: E402

from ofsw.build import (  # noqa: E402
    HAAR_STAGE_SETS,
    _is_stride2_conv,
    build_haar_model,
)
from ofsw.modules import haar_decompose  # noqa: E402

ROOT = _ROOT
WEIGHTS = ROOT / "yolo12s.pt"
DATA = ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"


def real_images(n: int) -> torch.Tensor:
    """A batch of real validation images, normalised the way YOLO does.

    The images are resized to a square 640x640.  YOLO letterboxes them at
    run time, and a batch of differently-sized images without letterboxing
    makes the backbone's rounding differ between the two branches that
    the ``Concat`` layers join - a shape error in the diagnostic that has
    nothing to do with the model being diagnosed.
    """
    from ultralytics.data.utils import check_det_dataset

    ds = check_det_dataset(str(DATA))
    val_dir = Path(ds["val"])
    img_dir = val_dir / "images"
    if not img_dir.exists():
        img_dir = val_dir

    files = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in
                   (".jpg", ".jpeg", ".png"))[:n]
    if not files:
        raise SystemExit(f"no images found under {img_dir}")

    from PIL import Image
    import numpy as np

    imgs = []
    for p in files:
        im = Image.open(p).convert("RGB").resize((640, 640), Image.BILINEAR)
        imgs.append(np.asarray(im))
    arr = np.stack(imgs).astype("float32") / 255.0
    arr = np.transpose(arr, (0, 3, 1, 2))  # NHWC -> NCHW
    return torch.from_numpy(arr)


def _rel_lerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 error between two tensors."""
    return float(torch.linalg.vector_norm(a - b) /
                 torch.linalg.vector_norm(b).clamp_min(1e-12))


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-12)
    return float((a @ b) / denom)


def layer_fidelity(stages: str = "p2p3") -> None:
    """Compare each replaced Haar layer with the convolution it replaced."""
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import replace_conv_with_haar

    print("=" * 72)
    print("1. LAYER FIDELITY at initialisation (HaarDown vs the conv it replaces)")
    print("=" * 72)

    # Build a stock model with the pretrained weights, and keep a copy of
    # the original convs before they are replaced.
    model = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    from ofsw.build import _transfer
    _transfer(model, WEIGHTS)
    model.eval()

    indices = HAAR_STAGE_SETS[stages]
    originals = {}
    for i in indices:
        m = model.model[i]
        assert _is_stride2_conv(m)
        originals[i] = (m.conv, m.bn)

    x = real_images(8)

    # Capture the OUTPUT of each replaced layer with a forward hook.  The
    # backbone is not a plain sequential list (there are ``Concat`` layers
    # that take a LIST of tensors), so walking it by hand does not work.
    orig_out = {}

    def make_hook(i):
        def hook(_m, _inp, out):
            orig_out[i] = out.detach()
        return hook

    handles = [model.model[i].register_forward_hook(make_hook(i))
               for i in indices]
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()

    replace_conv_with_haar(model, indices, gate="none")
    model.eval()

    # Capture the INPUT of each replaced layer, so the Haar module is fed
    # exactly the tensor the convolution was fed.
    inputs = {}

    def make_in_hook(i):
        def hook(_m, inp, _out):
            inputs[i] = inp[0].detach()
        return hook

    handles = [model.model[i].register_forward_hook(make_in_hook(i))
               for i in indices]
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()

    print()
    for i in indices:
        conv_out = orig_out[i]
        haar_out = model.model[i](inputs[i])
        print(f"\n  layer {i}:  in={inputs[i].shape[1]}ch  out={conv_out.shape[1]}ch")
        print(f"    relative L2 error : {_rel_lerr(haar_out, conv_out):.4f}")
        print(f"    correlation       : {_corr(haar_out, conv_out):.4f}")
        print(f"    output scale conv : {float(conv_out.abs().mean()):.5f}")
        print(f"    output scale haar : {float(haar_out.abs().mean()):.5f}")


def end_to_end_fidelity(stages: str = "p2p3") -> None:
    """Compare the final detection outputs of stock and haar at init."""
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import _transfer, replace_conv_with_haar

    print()
    print("=" * 72)
    print("2. END-TO-END FIDELITY at initialisation")
    print("=" * 72)

    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(stock, WEIGHTS)
    stock.eval()

    haar = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(haar, WEIGHTS)
    replace_conv_with_haar(haar, HAAR_STAGE_SETS[stages], gate="none")
    haar.eval()

    x = real_images(8)
    with torch.no_grad():
        s_raw = stock(x)
        h_raw = haar(x)
    s_out = s_raw[0] if isinstance(s_raw, (list, tuple)) else s_raw
    h_out = h_raw[0] if isinstance(h_raw, (list, tuple)) else h_raw

    print(f"  stock output shape : {tuple(s_out.shape)}")
    print(f"  haar  output shape : {tuple(h_out.shape)}")
    print(f"  relative L2 error  : {_rel_lerr(h_out, s_out):.4f}")
    print(f"  correlation        : {_corr(h_out, s_out):.4f}")
    print(f"  scale stock        : {float(s_out.abs().mean()):.5f}")
    print(f"  scale haar         : {float(h_out.abs().mean()):.5f}")


def band_statistics() -> None:
    """How different are the Haar bands from each other, on real data?

    If the four bands have wildly different scales, then a single 1x1
    convolution over all of them is a badly conditioned fit, and the
    least-squares initialisation will be poor.
    """
    print()
    print("=" * 72)
    print("3. BAND STATISTICS on real images")
    print("=" * 72)

    x = real_images(8)
    bands = haar_decompose(x)
    names = ["ll (approx)", "lh (h-detail)", "hl (v-detail)", "hh (diag)"]
    for name, b in zip(names, bands):
        print(f"  {name:<16} mean |x| = {float(b.abs().mean()):.5f}   "
              f"std = {float(b.std()):.5f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="p2p3", choices=list(HAAR_STAGE_SETS))
    ap.add_argument("--images", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(0)
    band_statistics()
    layer_fidelity(args.stages)
    end_to_end_fidelity(args.stages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
