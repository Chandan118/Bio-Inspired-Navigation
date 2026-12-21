"""Is the YOLO11 stem model ACTUALLY identical to its reference, outside layer 0?

The build check compares the stem model's Detect-head inputs against the
reference model's.  That comparison is only meaningful if the two models
are bit-identical everywhere EXCEPT layer 0.

``_copy_from_reference`` is supposed to guarantee that, by copying the
reference's weights into every other layer.  If any tensor is MISSING
from one of the two state dicts - or has a different shape - the copy
silently skips it, and the two models keep their own RANDOM weights
there.  The head-input comparison then measures two different random
necks, not the stem.

That is exactly the failure mode the copy's own docstring warns about
("the first build check reported a 1.42 relative error, and it is a
property of the comparison, not of the stem").

This checks every tensor of both state dicts, for both families.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from haarstem_yolo12 import build_reference_model, build_stem_model


def compare(family: str, ckpt: str, head: str = "p2"):
    pretrained = Path(ckpt)
    ref = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                family=family)
    stem = build_stem_model(levels=2, mode="haar", nc=10,
                            pretrained=pretrained, inflate=True,
                            head=head, reference=ref, family=family)

    rs = ref.state_dict()
    ss = stem.state_dict()
    print(f"\n===== {family} / head={head} =====")
    print(f"  reference tensors: {len(rs)}   stem tensors: {len(ss)}")

    only_ref = sorted(set(rs) - set(ss))
    only_stem = sorted(set(ss) - set(rs))
    if only_ref:
        print(f"  {len(only_ref)} tensors ONLY IN THE REFERENCE:")
        for k in only_ref[:20]:
            print(f"    {k}  {tuple(rs[k].shape)}")
    if only_stem:
        print(f"  {len(only_stem)} tensors ONLY IN THE STEM:")
        for k in only_stem[:20]:
            print(f"    {k}  {tuple(ss[k].shape)}")

    mismatched = []
    zeroed = []
    for k in sorted(set(rs) & set(ss)):
        if k.startswith("model.0."):
            continue
        a, b = rs[k], ss[k]
        if a.shape != b.shape:
            mismatched.append((k, "SHAPE", tuple(a.shape), tuple(b.shape)))
            continue
        d = (a.float() - b.float()).abs().max().item()
        if d > 0:
            mismatched.append((k, "VALUE", f"max|d|={d:.3e}", ""))
        # a parameter that is still at its initial value is a red flag
        if a.float().abs().max().item() == 0.0 and b.float().abs().max().item() == 0.0:
            zeroed.append(k)

    print(f"  non-layer-0 tensors that DIFFER: {len(mismatched)}")
    for row in mismatched[:30]:
        print(f"    {row[0]:<55} {row[1]:<6} {row[2]} {row[3]}")

    # Which tensors are RANDOM in the reference (i.e. not in the
    # checkpoint) and therefore the ones the copy has to get right?
    try:
        from ultralytics import YOLO
        ck = YOLO(str(ckpt)).model.state_dict()
        random_in_ref = [k for k in rs if k not in ck]
        print(f"  tensors in the reference that are NOT in the checkpoint "
              f"(randomly initialised): {len(random_in_ref)}")
        bad_random = [k for k in random_in_ref
                      if k in ss and not torch.equal(rs[k].float(),
                                                    ss[k].float())]
        print(f"  of those, NOT copied into the stem: {len(bad_random)}")
        for k in bad_random[:30]:
            print(f"    {k}")
    except Exception as e:
        print(f"  (checkpoint inspection failed: {e!r})")


if __name__ == "__main__":
    compare("yolo12", str(ROOT / "yolo12s.pt"))
    compare("yolo11", str(ROOT / "yolo11s.pt"))
