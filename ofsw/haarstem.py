"""Builders for the Phase O Haar-stem arms.

Four arms, all measured against the same protocol as ``stock_1024``:

    haarstem_1280        the method - a lossless Haar stem at 1280 px
    haarstem_1024        the cheaper variant - the same stem at 1024 px
    s2d_1280             the CONTROL - pixel-unshuffle instead of the
                         Haar basis, which isolates the basis from the
                         lossless rearrangement itself
    stock_boxdown_1280   the CONTROL for the high-res pixels - the stock
                         640-px model trained on 1280-px images box-
                         downsampled to 640

The stem's weights are INFLATED from the pretrained first convolution, so
the model starts from the pretrained function.  The inflation is checked
by ``haarstem_yolo12.py build`` before any training happens: the head's
input features must match the stock model's to within 2 % relative.

The stock_boxdown arm needs no stem - it is the stock architecture with
the IMAGES box-downsampled.  That is done by the dataset, not the model,
so the model's own forward pass is untouched: the arm exists to answer
"what do the high-res pixels buy on their own, without the lossless
stem?".
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402

WEIGHTS = _ROOT / "yolo12s.pt"


def build_haarstem_model(kind: str = "haar", levels: int = 2, nc: int = 10,
                         weights: Path | None = None):
    """Build the Haar-stem model, with the stem inflated from ``yolo12s.pt``.

    Args:
        kind: ``"haar"`` for the wavelet stem, ``"s2d"`` for the
            pixel-unshuffle control.
        levels: the stem's number of 2x2 decomposition steps.  ``levels=2``
            gives a total stride of 4.
        nc: the number of classes.
        weights: the pretrained checkpoint to inflate from.

    Returns:
        The built ``DetectionModel``, ready to be trained.
    """
    weights = weights or WEIGHTS

    # The driver lives at the project root, next to ``ofsw/``.  It is
    # imported rather than duplicated so that the model the training
    # builds and the model the build check verifies are the SAME model -
    # two copies of the stem builder would drift, and the check would
    # certify one while the training ran the other.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "haarstem_yolo12", str(_ROOT / "haarstem_yolo12.py")
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    model = driver.build_stem_model(
        levels=levels, mode=kind, nc=nc, pretrained=weights, inflate=True
    )
    return model


def build_boxdown_model(nc: int = 10, weights: Path | None = None):
    """Build the stock model for the box-downsampled control arm.

    The architecture is the stock one - the box-downsampling happens to
    the IMAGES, in the dataset, so the model is untouched.  This arm
    therefore uses exactly the same model builder as every other stock
    arm, which is what makes the comparison clean: the only difference
    between it and ``stock_1024`` is the pixels the model is shown.
    """
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import _transfer

    weights = weights or WEIGHTS
    model = DetectionModel("yolo12s.yaml", nc=nc, verbose=True)
    _transfer(model, weights)
    return model
