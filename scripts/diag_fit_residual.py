"""The YOLO11 stem check: is the residual in the FIT or in the FAMILY?

The equivalence check measures the Detect head's inputs, so it mixes
two things:

  A. the inflation FIT's own residual - how well the stem's learned
     expansion reproduces the reference's first convolution;
  B. the family's BACKBONE amplification - how much that residual grows
     as it propagates to the head.

This script measures (A) directly, using the project's OWN ``HaarConv``
module (so the band features are exactly the ones the real inflation
fits), and reports:

  * the residual on the fit's own data;
  * the residual on FRESH data of the same distribution - if these
    differ a lot, the fit is under-determined and more samples would
    help; if they match, the fit is at its function-class limit.

Then it reports (B) by running the real head-input comparison.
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

from haarstem_yolo12 import _head_inputs, build_reference_model, build_stem_model


def _bn(conv_out, bn):
    var = bn.running_var.reshape(1, -1, 1, 1)
    mean = bn.running_mean.reshape(1, -1, 1, 1)
    return (bn.weight.reshape(1, -1, 1, 1) * (conv_out - mean)
            / torch.sqrt(var + bn.eps) + bn.bias.reshape(1, -1, 1, 1))


def _bands(stem: HaarConv, x):
    feats = x
    for lvl in range(stem.levels):
        if stem.mode == "haar":
            feats = getattr(stem, f"dwt{lvl}")(feats)
        else:
            feats = getattr(stem, f"unshuffle{lvl}")(feats)
    return feats


def refit_and_measure(family: str, ckpt: str, n: int, levels: int = 2,
                       head: str = "p2"):
    """Refit the expansion with ``n`` samples; report fit and held-out error."""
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
    k = 3
    device = conv.weight.device

    # The stem module, for its band features.
    stem_mod = HaarConv(c1, conv.out_channels, k, levels, "haar").to(device)

    def make_data(m, seed):
        torch.manual_seed(seed)
        b = torch.rand(m, c1, 64, 64, device=device, dtype=torch.float32)
        return F.avg_pool2d(b, 5, 1, 2) * 2.0 + torch.randn_like(b) * 0.05

    base = make_data(n, 0)
    extra = 2 ** (levels - 1)
    target = _bn(F.conv2d(F.avg_pool2d(base, extra), conv.weight, conv.bias,
                           stride=conv.stride, padding=conv.padding), bn)

    feats = _bands(stem_mod, base)
    a = F.unfold(feats, kernel_size=k, padding=k // 2)
    a = a.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    b = target.permute(0, 2, 3, 1).reshape(-1, c2)
    ata = a.t() @ a
    reg = 1e-3 * torch.eye(ata.shape[0], device=device, dtype=ata.dtype)
    w = torch.linalg.solve(ata + reg, a.t() @ b)
    fit_rel = ((a @ w) - b).norm().item() / b.norm().item()

    val = make_data(16, 1234)
    tv = _bn(F.conv2d(F.avg_pool2d(val, extra), conv.weight, conv.bias,
                       stride=conv.stride, padding=conv.padding), bn)
    av = F.unfold(_bands(stem_mod, val), kernel_size=k, padding=k // 2)
    av = av.permute(0, 2, 1).reshape(-1, c1 * (4 ** levels) * k * k)
    bv = tv.permute(0, 2, 3, 1).reshape(-1, c2)
    gen_rel = ((av @ w) - bv).norm().item() / bv.norm().item()

    print(f"  {family:8s} n={n:5d}  fit {fit_rel:.5f}   held-out {gen_rel:.5f}")
    return fit_rel, gen_rel


def head_amplification(family: str, ckpt: str, imgsz: int = 640,
                       levels: int = 2, head: str = "p2"):
    pretrained = Path(ckpt)
    ref = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                family=family)
    stem = build_stem_model(levels=levels, mode="haar", nc=10,
                            pretrained=pretrained, inflate=True,
                            head=head, reference=ref, family=family)
    stem.eval()
    torch.manual_seed(0)
    x = torch.rand(1, 3, imgsz, imgsz)
    x = F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02
    x_down = F.avg_pool2d(x, 2 ** (levels - 1))
    with torch.no_grad():
        a = _head_inputs(ref, x_down)
        b = _head_inputs(stem, x)
    print(f"  {family:8s} head-input amplification:")
    for i, (u, v) in enumerate(zip(a, b)):
        d = u - v
        print(f"      level {i}: rel {d.norm().item() / u.norm().item():.5f}")


if __name__ == "__main__":
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        for n in (64, 256, 1024):
            refit_and_measure(family, ckpt, n)
    print()
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        head_amplification(family, ckpt)
