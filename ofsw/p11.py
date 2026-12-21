"""The YOLO11 P2 reference architecture, for the second detector family.

Why this exists
---------------
A study that covers one detector family looks narrow to reviewers, and
the lossless stem has to be shown to be a property of the STEM and not
of YOLOv12's particular backbone.  YOLO11 is the natural second family:
it has the same backbone shape (a stride-2 ``Conv`` first stage, then
C3k2 blocks) and the same head structure, so the stem ports to it
directly.

This module is the YOLO11 counterpart of ``ofsw.build.P2_YAML``: the
stock YOLO11 architecture with a P2/4 detection level added, so the
comparison is the same one the study makes for YOLOv12 - the P2 head
with and without the lossless stem.

The yaml is the project's own file, written next to the YOLOv12 one so
both are visible side by side.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

#: The YOLO11 architecture with a P2/4 detection head.
#:
#: It is the stock YOLO11 backbone (``ultralytics/cfg/models/11/yolo11.yaml``)
#: with a P2 upsample-and-concat stage added to the neck and the Detect
#: head extended to four levels.
P11_YAML = """
# Ultralytics YOLO11 with a P2/4 detection head (the second detector family).
#
# The stock YOLO11 backbone, with a P2 stage added to the neck and the
# Detect head extended to (P2, P3, P4, P5).  This is the YOLO11
# counterpart of ofsw/yolo12s-p2.yaml, so the lossless stem can be
# measured against the same P2 reference on a second family.

nc: 80
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]        # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]       # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]       # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]       # 5-P4/16
  - [-1, 2, C3k2, [512, True]]       # 6
  - [-1, 1, Conv, [1024, 3, 2]]      # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]      # 8
  - [-1, 1, SPPF, [1024, 5]]         # 9
  - [-1, 2, C2PSA, [1024]]           # 10

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]        # cat backbone P4
  - [-1, 2, C3k2, [512, False]]      # 13

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]        # cat backbone P3
  - [-1, 2, C3k2, [256, False]]      # 16 (P3/8-small)

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 1], 1, Concat, [1]]        # cat backbone P2
  - [-1, 2, C3k2, [128, False]]      # 19 (P2/4-tiny)

  - [-1, 1, Conv, [128, 3, 2]]
  - [[-1, 16], 1, Concat, [1]]       # cat head P3
  - [-1, 2, C3k2, [256, False]]      # 22 (P3/8-small)

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]       # cat head P4
  - [-1, 2, C3k2, [512, False]]      # 25 (P4/16-medium)

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]       # cat head P5
  - [-1, 2, C3k2, [1024, True]]      # 28 (P5/32-large)

  - [[19, 22, 25, 28], 1, Detect, [nc]]  # Detect(P2, P3, P4, P5)
"""


def build_p11_model(pretrained: Path | None = None, nc: int = 10):
    """Build the YOLO11 P2 reference model, optionally from a checkpoint."""
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import _transfer

    yaml_path = _ROOT / "ofsw" / "yolo11s-p2.yaml"
    yaml_path.write_text(P11_YAML)
    model = DetectionModel(str(yaml_path), nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    return model
