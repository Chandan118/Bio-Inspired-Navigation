"""Does a LARGER expansion kernel close the YOLO11 gap?

The stem's expansion is a k x k convolution over the Haar bands.  The
stock first convolution is a 3x3 stride-2 convolution over the pixels.
The two grids are offset by half a pixel, so with k=3 the stock
function is not exactly representable and the residual is the best
approximable error.

With k=5 the expansion's window over the bands covers pixels
(2i-4 .. 2i+5), which CONTAINS the stock conv's window
(2i-1 .. 2i+1).  The Haar transform is invertible, so the stock
function becomes exactly representable and the residual should collapse.

This builds the REAL models (yaml, weights, inflation) at k=3 and k=5
and reports the build check's own number - the head-input error - for
both families.  If k=5 brings YOLO11 under the 0.02 gate, the
expansion's kernel size is the fix, and it costs almost nothing
(the expansion is a 3x3 -> 5x5 on a 320-px grid at 48 channels).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from haarstem_yolo12 import (_head_inputs, build_reference_model,
                             _copy_from_reference, _inflate_stem,
                             _recompute_stride, stem_yaml)
from ultralytics.nn.modules import HaarConv
from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight


def build_with_k(family: str, ckpt: str, k: int, head: str = "p2",
                 levels: int = 2, mode: str = "haar", nc: int = 10,
                 imgsz: int = 1280):
    """Build the stem model with a given expansion kernel size."""
    pretrained = Path(ckpt)
    weights, _ = attempt_load_one_weight(str(pretrained))

    # the reference
    if family == "yolo11":
        from ofsw.p11 import P11_YAML
        p = ROOT / "ofsw" / "yolo11s-p2.yaml"
        p.write_text(P11_YAML)
        ref = DetectionModel(str(p), nc=nc, verbose=False)
    else:
        from ofsw.build import P2_YAML
        p = ROOT / "ofsw" / "yolo12s-p2.yaml"
        p.write_text(P2_YAML)
        ref = DetectionModel(str(p), nc=nc, verbose=False)
    ref.load(weights, verbose=False)
    ref.eval()

    # the stem model, with the yaml's HaarConv kernel size set to k
    text = stem_yaml(levels=levels, mode=mode, nc=nc, head=head,
                     family=family)
    text = text.replace("HaarConv, [64, 3,", f"HaarConv, [64, {k},")
    name = (f"yolo12s-p2-haarstem-l{levels}-{mode}-nc{nc}" if family == "yolo12"
            else f"yolo11s-p2-haarstem-l{levels}-{mode}-nc{nc}")
    path = ROOT / "ofsw" / f"{name}-k{k}.yaml"
    path.write_text(text)
    model = DetectionModel(str(path), nc=nc, verbose=False)
    model.load(weights, verbose=False)
    _copy_from_reference(model, ref)
    _inflate_stem(model, pretrained, source_model=ref)
    _recompute_stride(model)
    model.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, imgsz, imgsz)
    x = F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02
    x_down = F.avg_pool2d(x, 2 ** (levels - 1))
    with torch.no_grad():
        a = _head_inputs(ref, x_down)
        b = _head_inputs(model, x)
    rels = [(u - v).norm().item() / u.norm().item() for u, v in zip(a, b)]
    nparam = sum(p.numel() for p in model.parameters())
    return max(rels), rels, nparam


if __name__ == "__main__":
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        for k in (3, 5, 7):
            worst, rels, n = build_with_k(family, ckpt, k)
            per = "  ".join(f"{r:.5f}" for r in rels)
            verdict = "PASS" if worst <= 0.02 else "FAIL"
            print(f"  {family:8s} k={k}  worst {worst:.5f} [{verdict}]  "
                  f"params {n:,}   per-level: {per}")
