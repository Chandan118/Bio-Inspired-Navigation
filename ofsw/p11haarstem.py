"""The Phase P arm on the SECOND detector family: YOLO11's P2 head + stem.

This is step 3 of ``phaseP2_plan.md``: the generality check.  The study's
headline claim is about the LOSSLESS STEM, not about YOLOv12's particular
backbone, so the stem has to be shown to work on a second family or the
paper is a single-architecture result with the word "general" in it.

Why YOLO11
----------
YOLO11 has the same backbone shape (a stride-2 ``Conv(3 -> 32, k=3, s=2)``
first stage) and the same head structure as YOLOv12, so the stem ports
directly.  ``ofsw.p11`` holds the YOLO11 P2 reference architecture.

Why the reference is built FIRST
--------------------------------
Exactly as for the YOLOv12 arm (``ofsw.p2haarstem``): the P2 head's
layers are not in the pretrained checkpoint, so they are RANDOMLY
INITIALISED.  Two separately built YOLO11 P2 models would therefore carry
DIFFERENT random necks, and a comparison between them would measure the
two random necks rather than the stem.  So the reference is built first
and its weights are copied into the stem model, and the two models then
differ in layer 0 ONLY.

The initialisation caveat
-------------------------
``phaseP2_yolo11_check.md`` records that this family's inflation residual
is measurably larger than YOLOv12's (0.0228 vs 0.0129 relative at the
head inputs), because the stock 3x3 stride-2 convolution's window is
offset by half a pixel from the band grid.  The gate is 0.02 and it does
NOT move.  This module therefore does not assert that the check passes;
it builds the arm so the comparison can be RUN and reported with the
caveat stated, and ``ofsw.haarstem_yolo12.check_equivalence`` is what
decides whether the arm may be started.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

#: The YOLO11 checkpoint.  It was fetched for this phase with
#: ``python3 -m ofsw.fetch_asset --url .../yolo11s.pt``.
WEIGHTS = _ROOT / "yolo11s.pt"


def build_yolo11_p2_model(pretrained: Path | None = None, nc: int = 10):
    """The YOLO11 P2 reference model, initialised from ``yolo11s.pt``."""
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    from ofsw.p11 import P11_YAML

    pretrained = pretrained or WEIGHTS
    yaml_path = _ROOT / "ofsw" / "yolo11s-p2.yaml"
    yaml_path.write_text(P11_YAML)
    model = DetectionModel(str(yaml_path), nc=nc, verbose=True)
    weights, _ = attempt_load_one_weight(str(pretrained))
    model.load(weights, verbose=False)
    return model


def build_yolo11_p2_haarstem_model(mode: str = "haar", levels: int = 2,
                                   nc: int = 10, weights: Path | None = None):
    """The YOLO11 P2 head behind the lossless stem.

    Args:
        mode: ``"haar"`` for the wavelet stem (the method) or ``"s2d"``
            for the plain pixel-unshuffle stem (the basis control).
        levels: the stem's number of 2x2 decomposition steps; ``levels=2``
            gives a total stride of 4, matching the YOLOv12 arm exactly.
        nc: the number of classes.
        weights: the pretrained checkpoint - the SAME one the YOLO11 P2
            reference starts from.

    Returns:
        The built ``DetectionModel``, ready to be trained.
    """
    weights = weights or WEIGHTS

    # The driver lives at the project root, next to ``ofsw/``.  It is
    # imported rather than duplicated so that the model the training
    # builds and the model the build check verifies are the SAME model.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "haarstem_yolo12", str(_ROOT / "haarstem_yolo12.py")
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    # The reference is built FIRST and becomes the stem model's weight
    # source, so the two models differ only in layer 0.
    reference = driver.build_reference_model(head="p2", nc=nc,
                                             pretrained=weights, family="yolo11")
    model = driver.build_stem_model(
        levels=levels, mode=mode, nc=nc, pretrained=weights, inflate=True,
        head="p2", reference=reference, family="yolo11",
    )
    return model
