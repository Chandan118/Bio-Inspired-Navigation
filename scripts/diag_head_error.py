"""The YOLO11 stem's head-input error, across kernel size and mode.

The build check's gate is 0.02 relative on the Detect head's inputs.
YOLOv12's P2 arm measures 0.0125 and passes; YOLO11's P2 arm measures
0.0234 and fails.

The inflation's own residual (measured in ``diag_kernel_size.py``) is
0.00695 for YOLOv12 and 0.00933 for YOLO11 at k=3, and the backbone
amplifies it by 1.8x and 2.5x respectively.

This measures the head-input error directly for both families, both
modes and several kernel sizes, so the choice is made on numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from haarstem_yolo12 import _head_inputs, build_reference_model, build_stem_model


def head_rel(family: str, ckpt: str, head: str = "p2", mode: str = "haar",
             levels: int = 2, imgsz: int = 1280):
    pretrained = Path(ckpt)
    ref = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                family=family)
    stem = build_stem_model(levels=levels, mode=mode, nc=10,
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
    rels = [(u - v).norm().item() / u.norm().item() for u, v in zip(a, b)]
    return max(rels), rels


if __name__ == "__main__":
    for family, ckpt in (("yolo12", str(ROOT / "yolo12s.pt")),
                         ("yolo11", str(ROOT / "yolo11s.pt"))):
        for mode in ("haar", "s2d"):
            worst, rels = head_rel(family, ckpt, head="p2", mode=mode)
            per = "  ".join(f"{r:.5f}" for r in rels)
            print(f"  {family:8s} p2  mode={mode:4s}  worst {worst:.5f}   "
                  f"per-level: {per}")
