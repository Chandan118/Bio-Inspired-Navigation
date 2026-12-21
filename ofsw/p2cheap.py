"""Cheaper-P2 prototypes (Phase M Step 2 candidates).

P2's cost comes from the high-resolution 160x160 detection branch.  The
plain P2 reference costs 28.3 GFLOPs vs 21.5 stock (1.31x).  The cost gate
is <= 23.65 GFLOPs (1.10x stock), so ~4.6 GFLOPs must go.

Three variants, all keeping the P2/4 detection head (the tiny-object
sensitivity) while cutting the 160x160 cost:

* ``p2slim``  - the P2 neck block (A2C2f at 160x160) and its downsample
  conv use HALF the channels (128 -> 64).  P3-P5 are untouched.
* ``p2liteck`` - the P2 neck block is a single C3k2 (n=1) instead of
  A2C2f (n=2): fewer repeats at 160x160, same channels.
* ``p2slimlite`` - both: half channels AND the lighter block.  The
  cheapest probe; if even this loses the tiny gain, the head needs its
  capacity and the answer is negative.

Weight transfer: ``ofsw.build._transfer`` intersects the state dict, so
every layer whose shape still matches keeps its pretrained weight and
only the reshaped P2-neck layers start random.  That is recorded here so
the paper can state it.
"""

from __future__ import annotations

from pathlib import Path

from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parent.parent


def _p2_yaml_variant(p2_neck: str, p2_ch: int, down_ch: int) -> str:
    """Render the P2 yaml with a modified 160x160 branch.

    ``p2_neck`` is the block spec line for the P2-level feature
    (e.g. ``[-1, 2, A2C2f, [64, False, -1]]``), ``p2_ch`` the P2
    channels, ``down_ch`` the downsample conv channels.
    """
    return f"""
nc: 80
scales:
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]       # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]      # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]      # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]      # 5-P4/16
  - [-1, 4, A2C2f, [512, True, 4]]
  - [-1, 1, Conv, [1024, 3, 2]]     # 7-P5/32
  - [-1, 4, A2C2f, [1024, True, 1]]

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]       # cat backbone P4
  - [-1, 2, A2C2f, [512, False, -1]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]       # cat backbone P3
  - [-1, 2, A2C2f, [256, False, -1]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 1], 1, Concat, [1]]       # cat backbone P2
{p2_neck}

  - [-1, 1, Conv, [{down_ch}, 3, 2]]
  - [[-1, 14], 1, Concat, [1]]      # cat head P3
  - [-1, 2, A2C2f, [256, False, -1]]

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 11], 1, Concat, [1]]      # cat head P4
  - [-1, 2, A2C2f, [512, False, -1]]

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 8], 1, Concat, [1]]       # cat head P5
  - [-1, 2, C3k2, [1024, True]]

  - [[17, 20, 23, 26], 1, Detect, [nc]]  # Detect(P2, P3, P4, P5)
"""


P2SLIM_YAML = _p2_yaml_variant("  - [-1, 2, C3k2, [64, False, 0.25]]", 64, 64)
P2LITENECK_YAML = _p2_yaml_variant("  - [-1, 1, C3k2, [128, False, 0.25]]", 128, 128)
P2SLIMLITE_YAML = _p2_yaml_variant("  - [-1, 1, C3k2, [64, False, 0.25]]", 64, 64)
# Micro probe: 32-ch P2 branch.  The downsampled P2 (32 ch) concatenates
# with the 256-ch head-P3 path, so P3-P5 keep their capacity - only the
# 160x160 branch is throttled.  C3k2 has no %32 constraint, so 32 is valid.
P2MICRO_YAML = _p2_yaml_variant("  - [-1, 1, C3k2, [32, False, 0.25]]", 32, 32)
P2MICRO48_YAML = _p2_yaml_variant("  - [-1, 1, C3k2, [48, False, 0.25]]", 48, 48)

# Side-branch probe (plan Step 2b): the P2 branch DETECTS ONLY and never
# feeds back into P3-P5, so the main path is bit-identical to stock.  This
# removes the downsample conv AND the fatter P3 concat block - the two
# costs the slim variants above cannot cut.  Indices: stock head occupies
# 9-20, then 21 upsamples head-P3, 22 concats backbone P2 (128 ch), 23 is
# the light neck, 24 detects [P2, P3, P4, P5].
def _p2_side_yaml(ch: int) -> str:
    return f"""
nc: 80
scales:
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]       # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]      # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]      # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]      # 5-P4/16
  - [-1, 4, A2C2f, [512, True, 4]]
  - [-1, 1, Conv, [1024, 3, 2]]     # 7-P5/32
  - [-1, 4, A2C2f, [1024, True, 1]]

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]       # cat backbone P4
  - [-1, 2, A2C2f, [512, False, -1]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]       # cat backbone P3
  - [-1, 2, A2C2f, [256, False, -1]]

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 11], 1, Concat, [1]]      # cat head P4
  - [-1, 2, A2C2f, [512, False, -1]]

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 8], 1, Concat, [1]]       # cat head P5
  - [-1, 2, C3k2, [1024, True]]

  # The side branch taps backbone P2 (layer 1, already 160x160) DIRECTLY:
  # no upsample, no feedback into P3-P5.  A 1x1 adapter keeps the Detect
  # head's input narrow, which is what keeps the 4th branch cheap.
  - [1, 1, Conv, [{ch}, 1, 1]]

  - [[21, 14, 17, 20], 1, Detect, [nc]]  # Detect(P2, P3, P4, P5)
"""


P2SIDE32_YAML = _p2_side_yaml(32)
P2SIDE48_YAML = _p2_side_yaml(48)

CHEAP_YAMLS = {
    "p2slim": P2SLIM_YAML,
    "p2liteneck": P2LITENECK_YAML,
    "p2slimlite": P2SLIMLITE_YAML,
    "p2micro": P2MICRO_YAML,
    "p2micro48": P2MICRO48_YAML,
    "p2side32": P2SIDE32_YAML,
    "p2side48": P2SIDE48_YAML,
}


def build_cheap_p2_model(kind: str, pretrained=None, nc: int = 10) -> DetectionModel:
    """Build one of the cheap-P2 variants, optionally from ``yolo12s.pt``."""
    from ofsw.build import _transfer

    yaml_text = CHEAP_YAMLS[kind]
    yaml_path = ROOT / "ofsw" / f"yolo12s-{kind}.yaml"
    yaml_path.write_text(yaml_text)
    model = DetectionModel(str(yaml_path), nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    return model
