"""Is the inflation's residual a FUNCTION-CLASS limit or a FIT-DATA artefact?

WHY THIS QUESTION
    ``phaseP2_yolo11_check.md`` concludes that the YOLO11 stem's residual
    (0.0228 at the head inputs, vs the YOLOv12 one's 0.0129) is an
    irreducible function-class limit, and that the plan's build-check
    precondition is therefore not met.  The sweep behind that conclusion
    varied the ridge, the sample count and the spatial size - and the
    residual did not move.  A float64 re-run (scripts/diag_float32_floor.py)
    reproduces the float32 numbers to four decimals, so it is NOT a
    float32 arithmetic floor.

    But the theory says the class should CONTAIN the stock function
    exactly, and if it does then the fit must be failing to find it:

        * the 2-level Haar decomposition of a 4x4 pixel block is a
          COMPLETE orthonormal transform of that block, so any linear
          functional of the block's 16 pixels is a linear functional of
          its 16 band coefficients;
        * the stock 3x3 stride-2 convolution, evaluated on the
          box-downsampled image, needs original pixels 4i-2 .. 4i+3 at
          grid position i - i.e. the bottom-right 2x2 of block (i-1, j-1)
          and the whole of block (i, j);
        * a 3x3 expansion over the band grid reads blocks
          (i-1..i+1) x (j-1..j+1), which CONTAINS both of those.

        So the representable class contains the stock function, and the
        least-squares residual should be ZERO - not 0.009.

    The most likely reason it is not zero is the FIT DATA.  The fit uses
    ``avg_pool2d(rand, 5, 1, 2) * 3.0 + randn * 0.02`` - a heavily
    SMOOTHED field.  On that distribution the detail bands carry very
    little energy, and the design matrix therefore has almost no leverage
    in the directions that carry the stock convolution's high-frequency
    sensitivity.  A least-squares fit can be inexact on directions it
    barely sees.

    This script tests that directly:

        * the fit with the smooth input (the project's current one),
        * the fit with WHITE NOISE (full-band excitation),
        * the fit with a natural-image-like input,
        * the fit in float64 throughout, and
        * the residual split into INTERIOR and BORDER positions, since a
          boundary mismatch would show up there and nowhere else.

    The gate does NOT move.  The gate is 0.02 and it is pre-registered.
    What is being determined here is whether the YOLO11 arm can be built
    at all, and the reason if it cannot.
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


def _build_ref(family: str):
    weights, _ = attempt_load_one_weight(str(ROOT / f"{family}s.pt"))
    if family == "yolo11":
        from ofsw.p11 import P11_YAML
        p = ROOT / "ofsw" / "yolo11s-p2.yaml"
        p.write_text(P11_YAML)
    else:
        from ofsw.build import P2_YAML
        p = ROOT / "ofsw" / "yolo12s-p2.yaml"
        p.write_text(P2_YAML)
    ref = DetectionModel(str(p), nc=10, verbose=False)
    ref.load(weights, verbose=False)
    ref.eval()
    return ref


def _input(kind: str, c1: int, n: int, size: int, dtype):
    g = torch.Generator().manual_seed(0)
    b = torch.rand(n, c1, size, size, generator=g, dtype=torch.float64)
    if kind == "smooth":            # the project's current fit input
        b = F.avg_pool2d(b, 5, 1, 2) * 3.0 + torch.randn(
            n, c1, size, size, generator=g, dtype=torch.float64) * 0.02
    elif kind == "white":           # full-band excitation
        b = b * 3.0 + torch.randn(
            n, c1, size, size, generator=g, dtype=torch.float64) * 0.02
    elif kind == "image":           # a 1/f-ish field: smooth + real detail
        r = torch.rand(n, c1, size, size, generator=g, dtype=torch.float64)
        lo = F.avg_pool2d(r, 16, 16)
        hi = r - F.avg_pool2d(r, 2, 2)
        b = (lo * 2.0 + hi * 1.0)
    else:
        raise ValueError(kind)
    return b.to(dtype)


def fit(family: str, kind: str, k: int = 3, levels: int = 2, ridge: float = 1e-3,
        n: int = 64, size: int = 64):
    """Fit the expansion; return (overall, interior, border) relative residuals."""
    ref = _build_ref(family)
    conv, bn = ref.model[0].conv, ref.model[0].bn
    c1, c2 = conv.in_channels, conv.out_channels

    conv_w = conv.weight.detach().double()
    conv_b = conv.bias.detach().double() if conv.bias is not None else None

    stem = HaarConv(c1, c2, k, levels, "haar")
    extra = 2 ** (levels - 1)

    base = _input(kind, c1, n, size, torch.float64)

    target = F.conv2d(F.avg_pool2d(base, extra), conv_w, conv_b,
                      stride=conv.stride, padding=conv.padding)
    var = bn.running_var.detach().double().reshape(1, -1, 1, 1)
    mean = bn.running_mean.detach().double().reshape(1, -1, 1, 1)
    target = (bn.weight.detach().double().reshape(1, -1, 1, 1)
              * (target - mean) / torch.sqrt(var + bn.eps)
              + bn.bias.detach().double().reshape(1, -1, 1, 1))

    feats = base
    for level in range(levels):
        feats = getattr(stem, f"dwt{level}")(
            feats.to(next(stem.parameters()).dtype)).double()

    a = F.unfold(feats, kernel_size=k, padding=k // 2)
    a = a.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    b = target.permute(0, 2, 3, 1).reshape(-1, c2)

    ata = a.t() @ a
    r = ridge * torch.eye(ata.shape[0], dtype=a.dtype)
    w = torch.linalg.solve(ata + r, a.t() @ b)

    pred = a @ w
    err = (pred - b).norm(dim=1)
    denom = b.norm(dim=1)

    # The grid is (size/4) x (size/4); positions within k//2 of an edge
    # are the ones where the zero-padding of the unfold can bite.
    m = size // (4)
    rel = (err / denom.clamp_min(1e-30)).reshape(n, m, m)
    interior = rel[:, 1:-1, 1:-1] if m > 2 else rel
    border = torch.cat([rel[:, 0, :].flatten(), rel[:, -1, :].flatten(),
                        rel[:, 1:-1, 0].flatten(), rel[:, 1:-1, -1].flatten()])

    overall = ((pred - b).norm() / b.norm()).item()
    return overall, interior.mean().item(), border.mean().item()


def main():
    for family in ("yolo12", "yolo11"):
        print(f"\n=== {family} (float64, ridge 1e-3, k=3, n=64, 64px) ===")
        for kind in ("smooth", "white", "image"):
            try:
                o, i, bd = fit(family, kind)
                print(f"  input {kind:<7} overall {o:.8f}   interior {i:.8f}"
                      f"   border {bd:.8f}")
            except Exception as e:
                print(f"  input {kind:<7} FAILED {e!r}")


if __name__ == "__main__":
    main()
