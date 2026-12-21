"""Is the YOLO11 reference model ACTUALLY carrying the pretrained weights?

The stem's inflation is fitted to reproduce the reference's FIRST
convolution.  If the reference model did not load the checkpoint's
layer-0 convolution, the inflation is being fitted to a random
convolution - and the residual would be large for reasons that have
nothing to do with the stem or the family.

This checks, layer by layer, that the reference model's weights are
bit-identical to the checkpoint's, for both families.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight


def build_ref(family: str, ckpt: str, head: str = "p2"):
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


def check(family: str, ckpt: str):
    ref = build_ref(family, ckpt)
    sd = ref.state_dict()

    print(f"\n===== {family} ({Path(ckpt).name}) =====")
    print(f"  reference state_dict has {len(sd)} tensors")

    # The checkpoint's own layer-0 conv, and the reference's layer-0 conv.
    try:
        from ultralytics import YOLO
        y = YOLO(ckpt)
        ck_sd = y.model.state_dict()
    except Exception as e:
        print(f"  (could not load the checkpoint's model: {e!r})")
        return

    # Compare the shared BACKBONE layers (the reference's layers 0..10 are
    # the checkpoint's layers 0..10, since the P2 additions are after).
    bad = []
    for i in range(11):
        for suffix in ("conv.weight", "conv.bias", "bn.weight", "bn.bias",
                       "bn.running_mean", "bn.running_var"):
            a = ck_sd.get(f"model.{i}.{suffix}")
            b = sd.get(f"model.{i}.{suffix}")
            if a is None or b is None:
                bad.append((i, suffix, "MISSING",
                            None if a is None else tuple(a.shape),
                            None if b is None else tuple(b.shape)))
                continue
            if a.shape != b.shape:
                bad.append((i, suffix, "SHAPE", tuple(a.shape), tuple(b.shape)))
                continue
            d = (a.float() - b.float()).abs().max().item()
            if d > 0:
                bad.append((i, suffix, "VALUE", f"max|d|={d:.3e}", ""))

    if bad:
        print(f"  {len(bad)} MISMATCHED backbone tensors:")
        for row in bad[:25]:
            print(f"    layer {row[0]:>2} {row[1]:<18} {row[2]:<7} "
                  f"{row[3]} {row[4]}")
    else:
        print("  every backbone tensor (layers 0..10) is bit-identical "
              "to the checkpoint")

    # The first convolution specifically - the inflation target.
    a = ck_sd.get("model.0.conv.weight")
    b = sd.get("model.0.conv.weight")
    if a is not None and b is not None:
        d = (a.float() - b.float()).abs().max().item()
        print(f"  layer-0 conv weight: checkpoint |w|="
              f"{a.float().norm().item():.5f}  reference |w|="
              f"{b.float().norm().item():.5f}  max|d|={d:.3e}")


if __name__ == "__main__":
    check("yolo12", str(ROOT / "yolo12s.pt"))
    check("yolo11", str(ROOT / "yolo11s.pt"))
