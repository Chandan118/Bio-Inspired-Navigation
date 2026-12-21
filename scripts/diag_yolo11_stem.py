"""Why does the YOLO11 stem's inflation check fail?

The check compares the stem model's Detect-head inputs against the
reference model's, on a same-grid comparison (full-size image into the
stem, box-downsampled image into the reference).  YOLOv12 passes it
(0.0125 at 1280 px) and YOLO11 does not (0.0226).

This isolates WHERE the difference comes from.  The stem's expansion
convolution is fitted by least squares to reproduce the reference's
first strided convolution, so there are two candidate sources of the
residual:

  A. the FIT itself (the pre-BN residual of the expansion conv against
     the reference conv) - a property of the stem and the checkpoint;
  B. the AMPLIFICATION of that residual by the family's backbone as it
     propagates to the Detect head's inputs.

It also measures a third thing, which is the real suspect: **the
reference's own BatchNorm statistics.**  The stem copies the
reference's BN running statistics, but the reference's first BN has a
running variance of ~0.0025 for YOLOv12 - i.e. the pretrained first
conv's output is tiny, and the BN rescales it by a large factor.  A
stem whose expansion conv is fitted in the PRE-BN space but whose BN
inherits a different variance will amplify a small pre-BN residual into
a large post-BN one.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from haarstem_yolo12 import (build_reference_model, build_stem_model,
                             _head_inputs)


def _first_block(model):
    return model.model[0]


def diag(family: str, ckpt: str, imgsz: int = 640, levels: int = 2,
         mode: str = "haar", head: str = "stock"):
    pretrained = Path(ckpt)
    ref = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                family=family)
    stem = build_stem_model(levels=levels, mode=mode, nc=10,
                            pretrained=pretrained, inflate=True,
                            head=head, reference=ref, family=family)
    stem.eval()

    rb = _first_block(ref)
    sb = _first_block(stem)
    conv, bn = rb.conv, rb.bn
    sconv, sbn = sb.conv, sb.bn

    print(f"\n===== {family} / {Path(ckpt).name} / head={head} =====")
    print(f"  ref conv : in={conv.in_channels} out={conv.out_channels} "
          f"k={conv.kernel_size} s={conv.stride}")
    print(f"  ref bn   : var.mean={bn.running_var.mean():.5f} "
          f"eps={bn.eps}  |w|.mean={bn.weight.abs().mean():.4f} "
          f"|b|.mean={bn.bias.abs().mean():.4f}")
    print(f"  stem bn  : var.mean={sbn.running_var.mean():.5f} "
          f"eps={sbn.eps}  |w|.mean={sbn.weight.abs().mean():.4f} "
          f"|b|.mean={sbn.bias.abs().mean():.4f}")
    print(f"  stem conv: in={sconv.in_channels} out={sconv.out_channels} "
          f"k={sconv.kernel_size} s={sconv.stride}")

    torch.manual_seed(0)
    x = torch.rand(1, 3, imgsz, imgsz)
    x = F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02

    with torch.no_grad():
        # (A) the fit's own residual, PRE-BN, on the SAME grid.
        raw_ref = F.conv2d(x, conv.weight, conv.bias, stride=conv.stride,
                            padding=conv.padding)
        # the stem's BAND features (before the learned expansion)
        feats = x
        nlev = getattr(sb, "levels", levels)
        for lvl in range(nlev):
            if getattr(sb, "mode", mode) == "haar":
                feats = getattr(sb, f"dwt{lvl}")(feats)
            else:
                feats = getattr(sb, f"unshuffle{lvl}")(feats)
        raw_stem = F.conv2d(feats, sconv.weight, sconv.bias,
                            stride=sconv.stride, padding=sconv.padding)

        if raw_ref.shape == raw_stem.shape:
            d = raw_ref - raw_stem
            print(f"  (A) pre-BN fit residual: rel "
                  f"{d.norm().item() / raw_ref.norm().item():.5f} "
                  f"max-abs {d.abs().max().item():.3e}   "
                  f"|ref|={raw_ref.norm().item():.3f} "
                  f"|stem|={raw_stem.norm().item():.3f}")
        else:
            print(f"  (A) pre-BN grids differ: ref {tuple(raw_ref.shape)} "
                  f"stem {tuple(raw_stem.shape)}  (stride differs)")

        # (B) the POST-BN residual on the same grid.
        post_ref = bn(raw_ref)
        post_stem = sbn(raw_stem)
        if post_ref.shape == post_stem.shape:
            d = post_ref - post_stem
            print(f"  (B) post-BN residual   : rel "
                  f"{d.norm().item() / post_ref.norm().item():.5f} "
                  f"max-abs {d.abs().max().item():.3e}   "
                  f"|ref|={post_ref.norm().item():.3f}")
        else:
            print(f"  (B) post-BN grids differ: ref {tuple(post_ref.shape)} "
                  f"stem {tuple(post_stem.shape)}")

    # (C) the head-input comparison, the way the real check does it.
    x_down = F.avg_pool2d(x, 2 ** (levels - 1))
    with torch.no_grad():
        a = _head_inputs(ref, x_down)
        b = _head_inputs(stem, x)
    print(f"  (C) head-input levels ({len(a)}):")
    for i, (u, v) in enumerate(zip(a, b)):
        d = u - v
        print(f"      level {i}: rel {d.norm().item() / u.norm().item():.5f} "
              f"max-abs {d.abs().max().item():.3e}")


if __name__ == "__main__":
    diag("yolo12", str(ROOT / "yolo12s.pt"))
    diag("yolo11", str(ROOT / "yolo11s.pt"))
