"""Is the inflation's residual a CONDITIONING artifact or a real limit?

The stem's expansion is fitted by ridge least squares.  The ridge term
is 1e-3 and the fit uses 64 samples.  If the residual is a
conditioning artifact, a smaller ridge or more samples would drive it
down.  If it is the function class's limit, it will not move.

The reference's first convolution is a 3x3 stride-2 convolution over
the PIXELS; the stem's expansion is a k x k convolution over the Haar
BANDS.  The two grids are offset by half a pixel, so the stock function
is not exactly representable at k=3 - and the residual would then be
the best approximable error, which no amount of fitting removes.

This sweeps the ridge and the sample count, at several spatial sizes.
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


def build_ref(family: str, ckpt: str):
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
    return ref


def sweep(family: str, ckpt: str, k: int = 3, levels: int = 2):
    ref = build_ref(family, ckpt)
    conv, bn = ref.model[0].conv, ref.model[0].bn
    c1, c2 = conv.in_channels, conv.out_channels
    device = conv.weight.device
    stem_mod = HaarConv(c1, c2, k, levels, "haar").to(device)

    def make(m, seed, size):
        torch.manual_seed(seed)
        b = torch.rand(m, c1, size, size, device=device, dtype=torch.float32)
        return F.avg_pool2d(b, 5, 1, 2) * 3.0 + torch.randn_like(b) * 0.02

    def bands(x):
        f = x
        for lvl in range(levels):
            f = getattr(stem_mod, f"dwt{lvl}")(f)
        return f

    extra = 2 ** (levels - 1)
    print(f"\n  --- {family} k={k} ---")
    for n, size, reg in ((64, 64, 1e-3), (256, 64, 1e-3), (256, 64, 1e-6),
                         (1024, 64, 1e-6), (256, 128, 1e-6),
                         (1024, 128, 1e-8)):
        base = make(n, 0, size)
        target = _bn(F.conv2d(F.avg_pool2d(base, extra), conv.weight,
                              conv.bias, stride=conv.stride,
                              padding=conv.padding), bn)
        a = F.unfold(bands(base), kernel_size=k, padding=k // 2)
        a = a.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
        b = target.permute(0, 2, 3, 1).reshape(-1, c2)
        ata = a.t() @ a
        r = reg * torch.eye(ata.shape[0], device=device, dtype=ata.dtype)
        try:
            w = torch.linalg.solve(ata + r, a.t() @ b)
        except Exception as e:
            print(f"    n={n} size={size} reg={reg:g}: SOLVE FAILED {e!r}")
            continue
        res = ((a @ w) - b).norm().item() / b.norm().item()
        # condition number of the normal equations
        cond = torch.linalg.cond(ata).item()
        print(f"    n={n:5d} size={size:3d} reg={reg:<8g} residual "
              f"{res:.6f}   cond(ata) {cond:.3e}")


if __name__ == "__main__":
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        sweep(family, ckpt, k=3)
