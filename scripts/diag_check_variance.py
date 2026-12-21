"""How much does the build check's VERDICT move with the FIT's random draw?

WHY THIS QUESTION
    ``phaseP2_yolo11_check.md`` records the YOLO11 build check as FAILING
    at 0.02275 against a 0.02 gate, and concludes that the residual is an
    irreducible function-class limit.  Re-running the same command now
    gives 0.01157 and 0.01181 - PASSING, and indistinguishable from the
    YOLOv12 arm's 0.01145.

    So the check's verdict is NOT reproducible, and the reason is visible
    in the code: the STEM's inflation is fitted against a RANDOM input
    that is drawn WITHOUT a seed::

        n = 64
        base = torch.rand(n, c1, 64, 64, device=device, dtype=torch.float32)

    while the check's own comparison input IS seeded
    (``torch.manual_seed(0)``) - and that seed is set AFTER the models are
    built, so it does not reach the fit either.

    So every build draws a different fit, and the check reports a
    different number every time.  The fit's residual is not a property of
    the checkpoint alone; it is a property of the checkpoint AND the
    particular 64-sample draw.

    This script measures the SPREAD, by running the check repeatedly with
    the global RNG seeded differently before each build.  If the spread
    straddles the 0.02 gate, then the gate cannot be applied to a single
    unseeded draw, and the fix is to make the FIT deterministic - not to
    move the gate.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

spec = importlib.util.spec_from_file_location(
    "haarstem_yolo12", str(ROOT / "haarstem_yolo12.py"))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    for family, ckpt in (("yolo12", "yolo12s.pt"), ("yolo11", "yolo11s.pt")):
        vals = []
        print(f"\n=== {family} ===")
        for r in range(reps):
            # A DIFFERENT global RNG state before each build, which is
            # exactly what happens between two runs of the real command.
            torch.manual_seed(1000 + r)
            try:
                passed, _abs, rel = driver.check_equivalence(
                    imgsz=1280, levels=2, mode="haar", head="p2",
                    pretrained=ROOT / ckpt, family=family)
            except Exception as e:
                print(f"  draw {r}: FAILED {e!r}")
                continue
            vals.append(rel)
            print(f"  draw {r}: rel {rel:.5f}  -> {'PASS' if passed else 'FAIL'}")
        if vals:
            print(f"  spread: min {min(vals):.5f}  max {max(vals):.5f}  "
                  f"mean {sum(vals) / len(vals):.5f}   (gate 0.02)")
            print(f"  draws above the gate: {sum(1 for v in vals if v > 0.02)}"
                  f"/{len(vals)}")


if __name__ == "__main__":
    main()
