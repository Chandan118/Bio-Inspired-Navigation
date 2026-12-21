"""Why is the YOLO11 stem's inflation residual larger than YOLOv12's?

The stem's expansion is a k x k convolution over the Haar BANDS.  The
stock first convolution is a 3x3 stride-2 convolution over the PIXELS.
Those two grids are offset by half a pixel: the Haar decomposition
groups pixels (2i, 2i+1), while the stock conv's padding-1 stride-2
window samples pixels (2i-1, 2i, 2i+1).

The consequence is a FUNCTION-CLASS limit: with k=3 the expansion's
window over the bands reaches pixels (2i-2 .. 2i+3), while the stock
conv's window reaches (2i-1 .. 2i+1) - so the stock function is not
even representable, and the residual is the best approximable error.

With k=5 the expansion reaches pixels (2i-4 .. 2i+5), which CONTAINS
the stock conv's window.  The Haar transform is invertible, so the
stock function becomes representable exactly and the residual should
collapse towards zero.

This script measures the fit residual as a function of k, for both
families, so the claim is checked rather than assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from ultralytics.nn.modules import HaarConv
from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight


def _bn(conv_out, bn):
    var = bn.running_var.reshape(1, -1, 1, 1)
    mean = bn.running_mean.reshape(1, -1, 1, 1)
    return (bn.weight.reshape(1, -1, 1, 1) * (conv_out - mean)
            / torch.sqrt(var + bn.eps) + bn.bias.reshape(1, -1, 1, 1))


def fit_residual_for_k(family: str, ckpt: str, k: int, n: int = 256,
                        levels: int = 2, head: str = "p2"):
    weights, _ = attempt_load_one_weight(ckpt)
    if family == "yolo11":
        from ofsw.p11 import P11_YAML
        p = ROOT / "ofsw" / "yolo11s-p2.yaml"
        p.write_text(P11_YAML)
        ref = DetectionModel(str(p), nc=10, verbose=False)
    else:
        from ofsw.build import P2_YAML
        p = ROOT / "ofsw" / "yolo12s-p2.yaml"
        p.write_text(P2_YAML)
        ref = DetectionModel(str(p), nc=10, verbose=False)
    ref.load(weights, verbose=False)
    ref.eval()

    conv, bn = ref.model[0].conv, ref.model[0].bn
    c1, c2 = conv.in_channels, conv.out_channels
    device = conv.weight.device

    stem_mod = HaarConv(c1, c2, k, levels, "haar").to(device)

    def make_data(m, seed):
        torch.manual_seed(seed)
        b = torch.rand(m, c1, 64, 64, device=device, dtype=torch.float32)
        return F.avg_pool2d(b, 5, 1, 2) * 3.0 + torch.randn_like(b) * 0.02

    def bands(x):
        f = x
        for lvl in range(levels):
            f = getattr(stem_mod, f"dwt{lvl}")(f)
        return f

    extra = 2 ** (levels - 1)

    base = make_data(n, 0)
    target = _bn(F.conv2d(F.avg_pool2d(base, extra), conv.weight, conv.bias,
                           stride=conv.stride, padding=conv.padding), bn)
    a = F.unfold(bands(base), kernel_size=k, padding=k // 2)
    a = a.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    b = target.permute(0, 2, 3, 1).reshape(-1, c2)
    ata = a.t() @ a
    reg = 1e-3 * torch.eye(ata.shape[0], device=device, dtype=ata.dtype)
    w = torch.linalg.solve(ata + reg, a.t() @ b)

    val = make_data(16, 1234)
    tv = _bn(F.conv2d(F.avg_pool2d(val, extra), conv.weight, conv.bias,
                       stride=conv.stride, padding=conv.padding), bn)
    av = F.unfold(bands(val), kernel_size=k, padding=k // 2)
    av = av.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    bv = tv.permute(0, 2, 3, 1).reshape(-1, c2)

    fit = ((a @ w) - b).norm().item() / b.norm().item()
    gen = ((av @ w) - bv).norm().item() / bv.norm().item()
    return fit, gen


if __name__ == "__main__":
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        for k in (3, 5, 7):
            fit, gen = fit_residual_for_k(family, ckpt, k)
            print(f"  {family:8s} k={k}  fit {fit:.5f}   held-out {gen:.5f}")
