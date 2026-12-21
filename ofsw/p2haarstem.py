"""The Phase P arm: the P2/4 head behind the lossless Haar stem.

Phase P is the decisive experiment for the paper.  Phase O put the
lossless stem on the STOCK backbone - a backbone with NO P2 level - and
the study's own size-wise decomposition says the P2/4 level is the only
thing that moves the tiny band on VisDrone.  So Phase O measured the
stem on a backbone that structurally cannot use what the stem carries.

Phase P puts the two together:

    p2_haarstem_1280   the METHOD - P2 head + Haar stem, 1280 px
    p2_s2d_1280        the CONTROL - P2 head + plain pixel-unshuffle
                       stem, 1280 px

The control matters as much as the method.  The Haar transform and the
pixel-unshuffle span the SAME four-dimensional space per 2x2 block, so
the two arms carry exactly the same information; any difference between
them isolates the BASIS and not the lossless rearrangement itself.

Why the initialisation is handled the way it is
-----------------------------------------------
The P2 head's layers are NOT in the pretrained checkpoint - they are new
layers, so they are RANDOMLY INITIALISED.  Two separately built P2
models therefore carry DIFFERENT random necks, and a comparison between
them measures the difference between two random necks rather than the
stem.  The first build check of this arm reported a 1.42 relative error
for exactly that reason.

So the P2 REFERENCE is built first, and its weights are copied into the
stem model.  The two models then differ in layer 0 ONLY, which is
precisely the claim the arm makes.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

WEIGHTS = _ROOT / "yolo12s.pt"


def build_p2_haarstem_model(mode: str = "haar", levels: int = 2, nc: int = 10,
                             weights: Path | None = None):
    """Build the P2 + lossless-stem model.

    Args:
        mode: ``"haar"`` for the wavelet stem (the method) or ``"s2d"``
            for the plain pixel-unshuffle stem (the control).
        levels: the stem's number of 2x2 decomposition steps.  ``levels=2``
            gives a total stride of 4, so a 1280-px image reaches the
            backbone on a 320-px grid - the same grid the plain P2 model
            has at 640 px - while the P2 detection level runs on a
            160x160 grid, exactly as plain P2 does at 640 px.
        nc: the number of classes.
        weights: the pretrained checkpoint.  It MUST be the same one the
            plain P2 arm starts from, or the two arms would not share an
            initialisation.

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

    # The reference is built FIRST and becomes the stem model's weight
    # source, so the two models differ only in layer 0.
    reference = driver.build_reference_model(head="p2", nc=nc,
                                            pretrained=weights)
    model = driver.build_stem_model(
        levels=levels, mode=mode, nc=nc, pretrained=weights, inflate=True,
        head="p2", reference=reference,
    )
    return model
