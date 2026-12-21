"""Is the inflation's residual a FLOAT32 ARTEFACT rather than a function-class limit?

WHY THIS QUESTION
    ``phaseP2_yolo11_check.md`` concludes that the YOLO11 stem's residual
    (0.0228 vs the YOLOv12 one's 0.0069) is an irreducible function-class
    limit, and that the plan's build-check precondition is therefore not
    met.  That conclusion was reached by sweeping the ridge, the sample
    count and the spatial size - and the residual did not move.

    But all of that sweep was done in FLOAT32, and the normal equations
    are ILL-CONDITIONED: ``cond(ata) ~ 2e6``.  Solving a float32 system
    with a condition number of 2e6 has a relative error of roughly
    ``eps * cond ~ 1.2e-7 * 2e6 ~ 0.25``.  That is the same order as the
    residual being measured.

    So the "irreducible limit" may simply be the numerical floor of the
    FIT, not a limit of the function class.  And the theory says the
    opposite of what was concluded: the target IS exactly representable
    by a 3x3 expansion over the band grid.  The band transform is a
    COMPLETE orthonormal transform of each 4x4 pixel block, so any linear
    functional of a block's pixels is a linear functional of that block's
    16 band coefficients; the stock 3x3 stride-2 convolution needs pixels
    from the two-by-two neighbourhood of blocks, and a 3x3 expansion reads
    exactly that neighbourhood.  The representable class therefore
    CONTAINS the stock function, and the exact fit should have a residual
    of ZERO - up to the solver's arithmetic.

    This script settles it: the same fit in float64, and the same fit in
    float64 with the normal equations SOLVED IN A WAY THAT DOES NOT
    SQUARE THE CONDITION NUMBER (the QR/Cholesky route, not the normal
    equations).

    The point is NOT to move the gate.  The gate is 0.02, it is
    pre-registered, and it does not move.  The point is to find out
    whether the YOLO11 arm can be built at all, and to say truthfully why.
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


def _make_input(c1: int, n: int, size: int, device, dtype):
    g = torch.Generator(device="cpu").manual_seed(0)
    b = torch.rand(n, c1, size, size, generator=g, dtype=torch.float64)
    b = F.avg_pool2d(b, 5, 1, 2) * 3.0 + torch.randn(
        n, c1, size, size, generator=g, dtype=torch.float64) * 0.02
    return b.to(device=device, dtype=dtype)


def fit(family: str, dtype: torch.dtype, solver: str, n: int = 64,
        size: int = 64, k: int = 3, levels: int = 2, ridge: float = 1e-3):
    """Fit the expansion and return the relative residual on the fit's data."""
    ref = _build_ref(family)
    conv, bn = ref.model[0].conv, ref.model[0].bn
    c1, c2 = conv.in_channels, conv.out_channels
    device = torch.device("cpu")

    conv_w = conv.weight.detach().double()
    conv_b = conv.bias.detach().double() if conv.bias is not None else None

    stem = HaarConv(c1, c2, k, levels, "haar")
    extra = 2 ** (levels - 1)

    base = _make_input(c1, n, size, device, dtype)

    # The target: the stock function at the SAME grid the stem produces.
    target = F.conv2d(F.avg_pool2d(base, extra), conv_w, conv_b,
                      stride=conv.stride, padding=conv.padding)
    var = bn.running_var.detach().double().reshape(1, -1, 1, 1)
    mean = bn.running_mean.detach().double().reshape(1, -1, 1, 1)
    w_bn = bn.weight.detach().double().reshape(1, -1, 1, 1)
    b_bn = bn.bias.detach().double().reshape(1, -1, 1, 1)
    target = w_bn * (target - mean) / torch.sqrt(var + bn.eps) + b_bn

    feats = base
    for level in range(levels):
        feats = getattr(stem, f"dwt{level}")(
            feats.to(next(stem.parameters()).dtype)).to(dtype)

    a = F.unfold(feats, kernel_size=k, padding=k // 2)
    a = a.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    b = target.permute(0, 2, 3, 1).reshape(-1, c2)

    if solver == "normal":
        ata = a.t() @ a
        r = ridge * torch.eye(ata.shape[0], dtype=a.dtype)
        w = torch.linalg.solve(ata + r, a.t() @ b)
    elif solver == "lstsq":
        w = torch.linalg.lstsq(a, b).solution
    elif solver == "qr":
        q, r_ = torch.linalg.qr(a, mode="reduced")
        w = torch.linalg.solve(r_, q.t() @ b)
    else:
        raise ValueError(solver)

    res = ((a @ w) - b).norm().item() / b.norm().item()
    return res


def main():
    for family in ("yolo12", "yolo11"):
        print(f"\n=== {family} ===")
        for dtype, dname in ((torch.float32, "float32"), (torch.float64, "float64")):
            for solver in ("normal", "lstsq", "qr"):
                try:
                    res = fit(family, dtype, solver)
                    print(f"  {dname:<9} {solver:<7} residual {res:.8f}")
                except Exception as e:
                    print(f"  {dname:<9} {solver:<7} FAILED {e!r}")


if __name__ == "__main__":
    main()
