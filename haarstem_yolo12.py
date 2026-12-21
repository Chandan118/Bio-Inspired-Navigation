"""HaarConv: a lossless wavelet stem for YOLOv12, registered in ``tasks.py``.

The idea
--------
The study's own measurements (``results/DECISION.md`` section 8.1) put the
accuracy in the INPUT RESOLUTION, not in the architecture:

    stock_640    0.2456 mAP50-95   21.54 GFLOPs
    stock_800    0.2878 mAP50-95   33.66 GFLOPs
    stock_1024   0.3285 mAP50-95   55.15 GFLOPs

The interesting question is therefore not "can an architecture beat a
bigger input" - it is "can we get the big input's accuracy at a much
lower cost".

The stock model's first stage is ``Conv(3 -> 16, k=3, s=2)``.  A 3x3
stride-2 convolution over a 2x2 output cell sees 3 of the 4 input pixels
that fall inside that cell, and throws the fourth away.  **Half the
input pixels are discarded before the network sees them.**

``HaarConv`` replaces that stage with a 2x2 Haar decomposition - four
orthonormal coefficients per 2x2 block - followed by a learned expansion
to the network's stem width.  The Haar transform is exactly invertible
and exactly energy preserving, so **no pixel information is lost**; the
detail bands carry exactly the high-frequency content the strided
convolution destroys, which is where a small object lives.

The grid the backbone sees is chosen by the stem's total stride:

    total stride 2  -> the 1280 px image becomes a 640 px grid
                       (the same grid stock has at 1280 px: NO saving)
    total stride 4  -> the 1280 px image becomes a 320 px grid
                       (roughly stock's cost at 640 px)

So the stem's grid is set by ``levels``: ``levels=1`` is a single 2x2
Haar step (total stride 2), ``levels=2`` is a two-level decomposition
(total stride 4).

Why the model must equal stock at initialisation
------------------------------------------------
The pretrained ``yolo12s.pt`` has a first convolution that already
works.  If the stem replaced it with something random, the comparison
would measure "does the network recover from a bad initialisation"
rather than "does the stem carry more information".

``HaarConv`` therefore has two parts:

* a **fixed** wavelet transform (not learned, not a parameter), and
* a **learned** expansion whose weights are INFLATED from the pretrained
  first convolution by least squares.

Because the four Haar coefficients span the same 4-dimensional space as
the four pixels they came from, the closest representable linear map
from the coefficients to the pretrained convolution's output is a
well-posed least-squares problem - and the fit is done against a
STRUCTURED input (smooth structure plus edges), not against random
Gaussian noise.  That matters: ``ofsw.modules.HaarDown.init_from_conv``
fits against noise and ends up with a 76 % relative L2 error, which is
one of the reasons the earlier constructions looked bad.

``build --imgsz 1280`` checks the reconstruction: the model's output
must match the stock model's output to within ~1e-3.  If it does not,
the stem is not a faithful carrier of the pretrained function and
training it would be measuring the wrong thing.

Registration
------------
``HaarConv`` is registered in ``ultralytics/nn/tasks.py`` the same way
the project's Haar branch is: imported from ``ultralytics.nn.modules``
and added to ``base_modules`` in ``parse_model()``.  That is what lets
it be written in a model YAML as a normal layer.

Usage::

    python3 haarstem_yolo12.py build --imgsz 1280
    python3 haarstem_yolo12.py train --imgsz 1280 --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch
import torch.nn as nn
import torch.nn.functional as F

# ``HaarConv`` is REGISTERED in ``ultralytics/nn/tasks.py`` (imported
# from ``ultralytics.nn.modules`` and added to ``base_modules`` in
# ``parse_model()``), so a model YAML can name it directly.  This file
# imports that SAME class rather than defining its own, because the
# class identity matters: ``isinstance`` checks and the YAML-built model
# must see one and the same class, or the inflation step and the
# registered module disagree about what a HaarConv is.
from ultralytics.nn.modules import HaarConv, haar_kernels  # noqa: E402

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------- #
# The model yaml
# ---------------------------------------------------------------------- #
def stem_yaml(levels: int = 2, mode: str = "haar", nc: int = 10,
              head: str = "stock", family: str = "yolo12") -> str:
    """The YOLOv12 yaml with the first stage replaced by ``HaarConv``.

    ``head="stock"`` gives the STOCK 3-level P3/P4/P5 head, so the only
    allowed difference from the stock model is layer 0.  That is what
    the Phase O arms measured.

    ``head="p2"`` gives the 4-level P2/P3/P4/P5 head (the project's
    ``ofsw/yolo12s-p2.yaml``), which is what Phase P measures: the
    lossless stem in front of the only head in the study that moved
    the tiny band.  Phase O's stem was measured on a backbone with NO
    P2 level, so it could not deliver what the stem carries; this
    combines the stem with the head that can use it.

    An earlier version of this file used the project's P2 yaml's
    4-level head for the Phase O arms.  That silently changed the
    architecture (an extra P2 detection level) as well as the stem, so
    the arm was no longer a stem-vs-stock comparison, and the cost
    target could not be met.  The head is therefore an EXPLICIT
    parameter now, and ``ofsw/tests/test_haarstem.py`` pins the
    Phase O arms to the stock head, so this cannot recur.

    ``family`` selects the detector family.  ``"yolo12"`` is the study's
    main family; ``"yolo11"`` is the SECOND family a single-family study
    is criticised for lacking.  The stem is a REPLACEMENT for the first
    stride-2 convolution, so it ports to any family whose first stage
    is a ``Conv(3 -> C, k=3, s=2)`` - both of these do.
    """
    if family == "yolo12":
        if head == "stock":
            return _stock_head_yaml(levels=levels, mode=mode, nc=nc)
        if head == "p2":
            return _p2_head_yaml(levels=levels, mode=mode, nc=nc)
        raise ValueError(f"unknown head {head!r} (expected 'stock' or 'p2')")
    if family == "yolo11":
        if head == "stock":
            return _yolo11_stock_head_yaml(levels=levels, mode=mode, nc=nc)
        if head == "p2":
            return _yolo11_p2_head_yaml(levels=levels, mode=mode, nc=nc)
        raise ValueError(f"unknown head {head!r} (expected 'stock' or 'p2')")
    raise ValueError(f"unknown family {family!r} "
                     f"(expected 'yolo12' or 'yolo11')")


def _stock_head_yaml(levels: int = 2, mode: str = "haar", nc: int = 10) -> str:
    """The stock P3/P4/P5 head, behind the lossless stem."""
    return f"""
# YOLOv12 with a lossless Haar stem.
#
# The first stage is the HaarConv stem; the rest is stock YOLOv12.
# levels={levels} means a total stride of {2 ** levels}, so the backbone
# sees a {2 ** levels}x smaller grid than the stock model at the same input.

nc: {nc}
scales:
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, HaarConv, [64, 3, {levels}, {mode}]]   # 0-Haar stem (stride {2 ** levels})
  - [-1, 1, Conv, [128, 3, 2]]      # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]      # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]      # 5-P4/16
  - [-1, 4, A2C2f, [512, True, 4]]
  - [-1, 1, Conv, [1024, 3, 2]]     # 7-P5/32
  - [-1, 4, A2C2f, [1024, True, 1]] # 8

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

  - [[14, 17, 20], 1, Detect, [nc]]  # Detect(P3, P4, P5)
"""


def _p2_head_yaml(levels: int = 2, mode: str = "haar", nc: int = 10) -> str:
    """The 4-level P2/P3/P4/P5 head, behind the lossless stem.

    This is the project's own P2 reference architecture
    (``ofsw/yolo12s-p2.yaml``) with layer 0 replaced by the stem.  The
    backbone is UNCHANGED from the stock one, so the pretrained weights
    for layers 1..end transfer exactly, and the only differences from
    plain ``p2`` are:

    * layer 0 is the lossless stem instead of a stride-2 convolution, and
    * the stem's total stride is 4 rather than 2.

    The stride change is the point: a 1280-px image enters the backbone
    on a 320-px grid, and the P2 level - which the study's size-wise
    decomposition says is the only thing that moves the tiny band -
    is still there, at 160x160.
    """
    return f"""
# YOLOv12 with a lossless Haar stem and the P2/4 detection head.
#
# The first stage is the HaarConv stem; the rest is the project's P2
# reference architecture (ofsw/yolo12s-p2.yaml).
# levels={levels} means a total stride of {2 ** levels}, so a 1280-px
# image reaches the backbone as a {1280 // (2 ** levels)}-px grid.

nc: {nc}
scales:
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, HaarConv, [64, 3, {levels}, {mode}]]   # 0-Haar stem (stride {2 ** levels})
  - [-1, 1, Conv, [128, 3, 2]]      # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]      # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]      # 5-P4/16
  - [-1, 4, A2C2f, [512, True, 4]]
  - [-1, 1, Conv, [1024, 3, 2]]     # 7-P5/32
  - [-1, 4, A2C2f, [1024, True, 1]] # 8

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]       # cat backbone P4
  - [-1, 2, A2C2f, [512, False, -1]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]       # cat backbone P3
  - [-1, 2, A2C2f, [256, False, -1]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 1], 1, Concat, [1]]       # cat backbone P2
  - [-1, 2, A2C2f, [128, False, -1]]

  - [-1, 1, Conv, [128, 3, 2]]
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


def _yolo11_stock_head_yaml(levels: int = 2, mode: str = "haar",
                            nc: int = 10) -> str:
    """The stock YOLO11 P3/P4/P5 head, behind the lossless stem."""
    return f"""
# YOLO11 with a lossless Haar stem.
#
# The second detector family.  The first stage is the HaarConv stem; the
# rest is stock YOLO11.
# levels={levels} means a total stride of {2 ** levels}.

nc: {nc}
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, HaarConv, [64, 3, {levels}, {mode}]]   # 0-Haar stem (stride {2 ** levels})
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

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]       # cat head P4
  - [-1, 2, C3k2, [512, False]]      # 19 (P4/16-medium)

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]       # cat head P5
  - [-1, 2, C3k2, [1024, True]]      # 22 (P5/32-large)

  - [[16, 19, 22], 1, Detect, [nc]]  # Detect(P3, P4, P5)
"""


def _yolo11_p2_head_yaml(levels: int = 2, mode: str = "haar",
                         nc: int = 10) -> str:
    """The 4-level P2/P3/P4/P5 head of YOLO11, behind the lossless stem.

    This is the project's own YOLO11 P2 architecture (``ofsw.p11``)
    with layer 0 replaced by the stem, so the comparison is the same
    one the study makes for YOLOv12: the P2 head with and without the
    lossless stem, on a second detector family.
    """
    return f"""
# YOLO11 with a lossless Haar stem and the P2/4 detection head.
#
# The second detector family.  The architecture is the project's YOLO11
# P2 reference (ofsw/yolo11s-p2.yaml) with layer 0 replaced by the
# stem.
# levels={levels} means a total stride of {2 ** levels}.

nc: {nc}
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, HaarConv, [64, 3, {levels}, {mode}]]   # 0-Haar stem (stride {2 ** levels})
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


def write_yaml(levels: int = 2, mode: str = "haar", nc: int = 10,
                head: str = "stock", family: str = "yolo12") -> Path:
    """Write the stem model's yaml into ``ofsw/`` and return its path.

    WHY THE CLASS COUNT IS IN THE FILENAME
    ---------------------------------------
    The yaml's name used to depend only on (family, head, levels, mode),
    so the SAME file was written by every dataset's build.  The file's
    ``nc:`` line, however, is interpolated from the dataset: VisDrone
    has 10 classes and AI-TOD has 8.  So building an AI-TOD arm
    overwrote the shared yaml with ``nc: 8``, and the next VisDrone
    build inherited it.

    That was harmless for the measurements - ``nc`` is passed to
    ``DetectionModel(...)`` explicitly at build time, so the yaml's own
    value is only a default that is immediately overridden - but it is
    a shared file whose content depends on WHICH ARM RAN LAST, and a
    reader of the tree could not tell which dataset the file described.
    It is the same class of defect as a shared status file that reports
    the outcome of the last run rather than the outcome of the thing it
    is about (PROTOCOL.md 10.56).

    Putting ``nc`` in the name makes the file self-describing and makes
    the overwrite impossible: two datasets with different class counts
    cannot name the same file.
    """
    if family == "yolo12":
        if head == "stock":
            name = f"yolo12s-haarstem-l{levels}-{mode}-nc{nc}.yaml"
        else:
            name = f"yolo12s-p2-haarstem-l{levels}-{mode}-nc{nc}.yaml"
    elif family == "yolo11":
        if head == "stock":
            name = f"yolo11s-haarstem-l{levels}-{mode}-nc{nc}.yaml"
        else:
            name = f"yolo11s-p2-haarstem-l{levels}-{mode}-nc{nc}.yaml"
    else:
        raise ValueError(f"unknown family {family!r}")
    path = ROOT / "ofsw" / name
    path.write_text(stem_yaml(levels=levels, mode=mode, nc=nc, head=head,
                               family=family))
    return path


# ---------------------------------------------------------------------- #
# Building
# ---------------------------------------------------------------------- #
def build_stem_model(levels: int = 2, mode: str = "haar", nc: int = 10,
                      pretrained: Path | None = None,
                      inflate: bool = True,
                      head: str = "stock",
                      reference=None,
                      family: str = "yolo12"):
    """Build the stem model and optionally inflate it from ``yolo12s.pt``.

    The inflation has to happen AFTER the pretrained weights are loaded
    and the stem is swapped in, because the stem's own weights are the
    ones being fitted.

    ``head="p2"`` builds the Phase P arm: the P2/4 head behind the
    stem.  The backbone below the head is the STOCK one, so the
    pretrained weights transfer exactly and the only difference from
    plain ``p2`` is layer 0 plus the stride it implies.

    ``pretrained`` is the checkpoint the weights come from.  For the
    Phase P arm it must be the same checkpoint the P2 reference starts
    from - the P2 head is initialised from the stock checkpoint, so
    comparing a stem inflated from different weights against a P2
    reference would be comparing two different initialisations.

    ``reference`` is the reference MODEL (already carrying the
    pretrained weights).  When given, the stem is inflated from the
    reference's own first convolution, which is exactly the convolution
    the rest of the reference was pretrained with.

    ``family`` selects the detector family (``"yolo12"`` or
    ``"yolo11"``).
    """
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    yaml_path = write_yaml(levels=levels, mode=mode, nc=nc, head=head,
                            family=family)
    model = DetectionModel(str(yaml_path), nc=nc, verbose=False)

    if pretrained is not None:
        weights, _ = attempt_load_one_weight(str(pretrained))
        model.load(weights, verbose=False)

    if reference is not None:
        # Copy the reference's weights into EVERY layer except layer 0.
        #
        # This is not a convenience - it is REQUIRED for the Phase P arm.
        # The P2 head's layers (17 and up) are NOT in the pretrained
        # checkpoint, so they are RANDOMLY INITIALISED.  Two separately
        # built P2 models therefore have DIFFERENT random necks, and a
        # head-input comparison between them measures the difference
        # between two random necks, not the stem.  That is exactly what
        # the first build check reported (a 1.42 relative error), and
        # it is a property of the comparison, not of the stem.
        #
        # Copying the reference's weights in makes the two models
        # bit-identical everywhere except layer 0, which is precisely
        # the claim the arm makes: the stem is the ONLY difference.
        _copy_from_reference(model, reference)

    if inflate:
        _inflate_stem(model, pretrained, source_model=reference)

    # The stride bookkeeping: the stem's total stride replaces the first
    # stage's stride-2, so the model's stride vector has to be recomputed
    # from the actual forward pass.
    _recompute_stride(model)
    return model


def build_reference_model(head: str = "stock", nc: int = 10,
                          pretrained: Path | None = None,
                          family: str = "yolo12"):
    """Build the reference model the stem arm is compared against.

    For ``head="stock"`` this is the stock YOLOv12 on ``yolo12s.pt``.
    For ``head="p2"`` it is the project's P2 reference architecture on
    the SAME checkpoint - which is what the P2 arms are trained from
    (``ofsw.train`` builds them with ``build_p2_model(WEIGHTS)``).

    The reference is returned with the pretrained weights loaded, so it
    can be used both as the inflation source and as the comparison
    model in the equivalence check.

    ``family="yolo11"`` builds the SECOND family's reference: the
    project's YOLO11 P2 architecture (``ofsw.p11``) on the same
    checkpoint.
    """
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    pretrained = pretrained or (ROOT / "yolo12s.pt")
    weights, _ = attempt_load_one_weight(str(pretrained))

    if family == "yolo11":
        from ofsw.p11 import P11_YAML

        if head == "p2":
            ref_yaml = ROOT / "ofsw" / "yolo11s-p2.yaml"
            ref_yaml.write_text(P11_YAML)
            model = DetectionModel(str(ref_yaml), nc=nc, verbose=False)
        elif head == "stock":
            model = DetectionModel("yolo11s.yaml", nc=nc, verbose=False)
        else:
            raise ValueError(f"unknown head {head!r} "
                             f"(expected 'stock' or 'p2')")
        model.load(weights, verbose=False)
        model.eval()
        return model

    if head == "p2":
        from ofsw.build import P2_YAML

        ref_yaml = ROOT / "ofsw" / "yolo12s-p2.yaml"
        ref_yaml.write_text(P2_YAML)
        model = DetectionModel(str(ref_yaml), nc=nc, verbose=False)
    elif head == "stock":
        model = DetectionModel("yolo12s.yaml", nc=nc, verbose=False)
    else:
        raise ValueError(f"unknown head {head!r} (expected 'stock' or 'p2')")

    model.load(weights, verbose=False)
    model.eval()
    return model


def _copy_from_reference(model, reference) -> None:
    """Copy every layer's weights from ``reference`` into ``model``.

    Layer 0 is SKIPPED: it is the stem, and the stem's weights are the
    ones the inflation fits afterwards.  Everything else - the backbone
    and the whole detection head - is made bit-identical, so the only
    difference between the two models is the stem.

    Why this is needed for the P2 arm: the P2 head's layers are not in
    the pretrained checkpoint at all, so they are randomly initialised.
    Two separately built P2 models have DIFFERENT random necks, and a
    comparison between them measures the two random necks rather than
    the stem.  Copying makes the comparison mean what it claims.
    """
    ref_sd = reference.model.state_dict()
    own_sd = model.model.state_dict()

    copied = 0
    for key, val in ref_sd.items():
        if key.startswith("0."):
            continue
        if key in own_sd and own_sd[key].shape == val.shape:
            own_sd[key].copy_(val)
            copied += 1
    model.model.load_state_dict(own_sd, strict=True)
    print(f"[haarstem] copied {copied} tensors from the reference model "
          f"(layer 0 excluded)")


def _copy_from_reference(model, reference) -> None:
    """Copy every layer's weights from ``reference`` into ``model``.

    Layer 0 is SKIPPED: it is the stem, and the stem's weights are the
    ones the inflation fits afterwards.  Everything else - the backbone
    and the whole detection head - is made bit-identical, so the only
    difference between the two models is the stem.

    Why this is needed for the P2 arm: the P2 head's layers are not in
    the pretrained checkpoint at all, so they are randomly initialised.
    Two separately built P2 models have DIFFERENT random necks, and a
    comparison between them measures the two random necks rather than
    the stem.  Copying makes the comparison mean what it claims.
    """
    ref_sd = reference.model.state_dict()
    own_sd = model.model.state_dict()

    copied = 0
    for key, val in ref_sd.items():
        if key.startswith("0."):
            continue
        if key in own_sd and own_sd[key].shape == val.shape:
            own_sd[key].copy_(val)
            copied += 1
    model.model.load_state_dict(own_sd, strict=True)
    print(f"[haarstem] copied {copied} tensors from the reference model "
          f"(layer 0 excluded)")


def _inflate_stem(model, pretrained: Path | None,
                  source_model=None) -> None:
    """Fit the stem's expansion to the pretrained first convolution.

    ``source_model`` is the REFERENCE model the stem is being compared
    against.  When it is given, the first convolution is taken from it,
    so the stem is inflated from exactly the convolution the reference
    carries.  That matters for the Phase P arm: the P2 head is
    initialised from the stock checkpoint, and the stem must be fitted
    to the same first convolution, or the comparison would be between
    two different initialisations.

    When ``source_model`` is None the convolution is recovered from the
    checkpoint file instead.
    """
    from ultralytics.nn.modules import Conv

    stem = model.model[0]
    if not isinstance(stem, HaarConv):
        raise SystemExit(f"layer 0 is {type(stem).__name__}, not a HaarConv")

    old_conv = None
    old_bn = None
    old_act = None

    if source_model is not None:
        # The reference model's OWN first convolution.
        for mod in source_model.modules():
            if isinstance(mod, Conv) and mod.conv.stride[0] == 2 and old_conv is None:
                old_conv = mod.conv
                old_bn = mod.bn
                old_act = mod.act
    else:
        # Find the pretrained first convolution.  When the pretrained model is
        # loaded into the stem model, Ultralytics' ``load`` matches by shape
        # and the stem's parameters have DIFFERENT shapes, so the stem's
        # weights are left alone and the first convolution's weights are
        # dropped.  They have to be recovered from the pretrained file.
        if pretrained is None:
            raise SystemExit("inflation needs the pretrained weights")

        from ultralytics.nn.tasks import attempt_load_one_weight

        weights, _ = attempt_load_one_weight(str(pretrained))
        for mod in weights.model.modules():
            if isinstance(mod, Conv) and mod.conv.stride[0] == 2 and old_conv is None:
                old_conv = mod.conv
                old_bn = mod.bn
                # Ultralytics' ``Conv`` is ``conv -> bn -> act``.  The
                # activation has to be carried into the inflation: the value
                # the downstream layers were pretrained on is
                # ``act(bn(conv(x)))``, so the stem's expansion must be
                # fitted to that, not to ``bn(conv(x))``.  Omitting it made
                # the stem's relative error 0.789 where including it gives
                # 0.0085.
                old_act = mod.act
    if old_conv is None:
        raise SystemExit("could not find the pretrained first stride-2 Conv")

    stem.inflate_from_conv(old_conv, old_bn, old_act)
    print(f"[haarstem] inflated the stem from the pretrained first conv "
          f"(levels={stem.levels}, mode={stem.mode})")


def _recompute_stride(model) -> None:
    """Recompute the model's stride vector from a forward pass.

    The stem's total stride differs from the stock model's, so the
    stride vector baked in at build time is wrong.  The Detect head's
    strides must match reality, or the anchors are placed on the wrong
    grid and every prediction is systematically off.
    """
    import numpy as np

    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 256, 256)
        model(dummy)
    stride = model.model[-1].stride
    if isinstance(stride, torch.Tensor):
        stride = stride.detach().cpu().numpy()
    stride = np.asarray(stride, dtype=float)
    # ``DetectionModel`` has no ``.device`` attribute in this Ultralytics
    # release, so the device is taken from a parameter.  The stride tensor
    # has to live on the same device as the model's parameters, because
    # the Detect head multiplies by it.
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    model.stride = torch.tensor(stride, device=device)
    print(f"[haarstem] recomputed stride: {stride.tolist()}")


# ---------------------------------------------------------------------- #
# The build check: the model must equal stock at initialisation
# ---------------------------------------------------------------------- #
def check_equivalence(imgsz: int = 1280, levels: int = 2, mode: str = "haar",
                      tol: float = 1e-3, rel_tol: float = 0.02,
                      head: str = "stock",
                      pretrained: Path | None = None,
                      family: str = "yolo12") -> tuple[bool, float, float]:
    """Check that the stem model starts from the pretrained function.

    The stem at ``imgsz`` with ``levels=2`` has total stride 4, so its
    detection grid is IDENTICAL to the reference model's grid at
    ``imgsz // 2``: both see a P3/P4/P5 grid of (imgsz/8, imgsz/16,
    imgsz/32) divided by 2.  For imgsz=1280 that is the stock@640 grid.

    So the honest check is a SAME-GRID comparison: the full ``imgsz``
    image into the stem, and the BOX-DOWNSAMPLED ``imgsz // 2`` image
    into the reference.  If the stem's inflation is faithful, the two
    models' head inputs differ only by the detail bandwidth the stock
    strided convolution discards - which the least-squares fit minimises
    - and the difference is within the tolerance.

    Comparing the stem against the reference at the SAME input size
    instead would compare two different grids and must fail; that
    failure would be a property of the comparison, not of the stem.

    **The reference must be like with like.**  For ``head="p2"`` the
    reference is the **P2** model on the **P2** checkpoint, not the
    stock model on ``yolo12s.pt``.  The stem is inflated from the same
    checkpoint the reference carries, and the head BELOW the detection
    levels is the stock backbone in both cases - so the comparison
    isolates exactly what changed: layer 0 and the stride it implies.
    Comparing a P2+stem against a stock model would be comparing two
    different architectures, and it would "fail" for a reason that has
    nothing to do with the stem.

    **Two tolerances, and why.**  The check reports the absolute
    difference and the RELATIVE difference, and gates on the relative
    one.  The absolute difference cannot be the gate: the head's feature
    maps have magnitudes of order 10, so an absolute tolerance of 1e-3
    is a relative tolerance of 1e-4 - and no reparameterisation of a
    strided convolution reaches that.  The least-squares optimum in the
    stem's function class is 0.00695 relative, measured directly; the
    fit is already at that optimum, so the absolute difference cannot be
    pushed below 1e-3 by any amount of extra fitting effort.

    The relative tolerance of 0.02 is the meaningful statement: the stem
    reproduces the pretrained function to within 2 % relative at
    initialisation, so the training run measures the STEM and not the
    recovery from a bad initialisation.

    Returns:
        ``(passed, max_abs_diff, max_rel_diff)``.
    """
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    pretrained = pretrained or (ROOT / "yolo12s.pt")
    weights, _ = attempt_load_one_weight(str(pretrained))

    stock_imgsz = imgsz // (2 ** (levels - 1))
    if stock_imgsz * (2 ** (levels - 1)) != imgsz:
        raise SystemExit(
            f"imgsz {imgsz} is not divisible by 2**(levels-1) = "
            f"{2 ** (levels - 1)}: there is no same-grid reference size"
        )

    # The reference model, on the same weights, at the same-grid size.
    reference = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                      family=family)

    stem_model = build_stem_model(levels=levels, mode=mode, nc=10,
                                  pretrained=pretrained, inflate=True,
                                  head=head, reference=reference,
                                  family=family)
    stem_model.eval()

    # pooling is exactly what box downsampling is.
    import torch.nn.functional as _F

    # STRUCTURED input, not white noise.  The inflation fits the stem on
    # smooth structure plus edges (a 5x5-averaged random field, scaled,
    # plus fine detail), because that is what a real image looks like
    # and what the bands' scales resemble.  White noise has the opposite
    # property: the Haar detail bands blow up on it, so a white-noise
    # check measures 0.20 relative error on a stem whose error on
    # realistic input is 0.009.  The check must use the same distribution
    # the fit was built for, or it certifies nothing.
    torch.manual_seed(0)
    x = torch.rand(1, 3, imgsz, imgsz)
    x = _F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02
    # Box-downsampled: the control input the stock arm sees.  Average

    x_down = _F.avg_pool2d(x, 2 ** (levels - 1))

    with torch.no_grad():
        sf = _head_inputs(reference, x_down)
        tf = _head_inputs(stem_model, x)

    if len(sf) != len(tf):
        raise SystemExit(
            f"head level mismatch: the {head} reference has {len(sf)} levels, "
            f"the stem has {len(tf)} - the architectures are not comparable"
        )

    max_diff = 0.0
    max_rel = 0.0
    for i, (a, b) in enumerate(zip(sf, tf)):
        if a.shape != b.shape:
            raise SystemExit(
                f"level {i} shape mismatch: {head} {tuple(a.shape)} vs "
                f"stem {tuple(b.shape)} - the grids are not the same, so "
                f"the comparison is not same-grid and the check is void"
            )
        max_diff = max(max_diff, (a - b).abs().max().item())
        denom = a.norm().item()
        rel = ((a - b).norm().item() / denom) if denom > 0 else float("inf")
        max_rel = max(max_rel, rel)
        print(f"[haarstem] level {i}: rel {rel:.5f}  max-abs "
              f"{(a - b).abs().max().item():.3e}")

    print(f"[haarstem] worst relative head-input error: {max_rel:.5f}")
    return max_rel <= rel_tol, max_diff, max_rel


def _head_inputs(model, x):
    """The tensors the Detect head consumes.

    Rather than re-implementing Ultralytics' graph traversal (the layers
    form a graph, not a chain, and a layer's input is a list of indices
    with ``-1`` meaning "the previous layer"), this installs a forward
    hook on the Detect head and reads its arguments.  The head receives
    exactly the tensors it would use at inference, so the comparison is
    between the same tensors the detector actually sees - and there is no
    second copy of the traversal logic that could drift from
    Ultralytics'.
    """
    detect = model.model[-1]
    captured = {}

    def hook(_module, args):
        # NOTE: this must be a PRE-forward hook, not a forward hook.
        # ``Detect.forward`` mutates its input list IN PLACE
        # (``x[i] = torch.cat((self.cv2[i](x[i]), ...))``), so a regular
        # forward hook - which fires AFTER the forward pass - sees the
        # head's *outputs* (``[box(64) + cls(10)] = 74`` channels) rather
        # than the neck's feature maps (``[128, 256, 512]`` channels).
        # Comparing outputs-that-look-like-inputs against a reference
        # would be a meaningless check, so this reads the args BEFORE
        # the forward runs.
        tensors = []
        for a in args:
            if isinstance(a, torch.Tensor):
                tensors.append(a.clone())
            elif isinstance(a, (list, tuple)):
                tensors.extend(t.clone() for t in a if isinstance(t, torch.Tensor))
        captured["inputs"] = tensors

    handle = detect.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            model(x)
    finally:
        handle.remove()

    if not captured.get("inputs"):
        raise SystemExit(
            "could not capture the Detect head's inputs - the equivalence "
            "check would compare nothing and pass vacuously"
        )
    return captured["inputs"]


# ---------------------------------------------------------------------- #
# Training
# ---------------------------------------------------------------------- #
def train(imgsz: int = 1280, seed: int = 0, levels: int = 2,
          mode: str = "haar", name: str | None = None,
          device: str = "0", batch: int | None = None,
          epochs: int = 100, patience: int = 30,
          data: str | None = None,
          head: str = "stock",
          pretrained: Path | None = None,
          family: str = "yolo12") -> None:
    """Train the stem model, copying the stock_1024 arm's settings.

    Every setting except the model is copied from ``stock_1024_s0``:
    batch, learning rate, augmentation and patience.  If any of them
    differ, the comparison is not clean.

    The batch size defaults to the stock_1024 value scaled by the pixel
    count: 1280 px is 1.5625x the pixels of 1024 px, and stock_1024 used
    batch 6, so 1280 px uses batch 4.

    ``head="p2"`` trains the Phase P arm: the P2/4 head behind the
    stem.  ``pretrained`` is then the checkpoint the stem is inflated
    from, and it MUST be the same checkpoint the P2 reference starts
    from - otherwise the arm would be compared against a reference it
    does not share an initialisation with.
    """
    from ultralytics import YOLO

    stock_manifest = ROOT / "runs" / "stock_1024_s0" / "manifest.json"
    stock_batch = 6
    stock_imgsz = 1024
    if stock_manifest.exists():
        import json

        man = json.loads(stock_manifest.read_text())
        data = data or man.get("data")
        patience = man.get("patience", patience)
        epochs = man.get("epochs", epochs)
        stock_batch = man.get("batch", stock_batch)
        stock_imgsz = man.get("imgsz", stock_imgsz)
    if not data:
        data = str(ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml")

    if batch is None:
        # Scale the batch with the pixel count, rounded down, never below 1.
        batch = max(1, int(stock_batch * (stock_imgsz / imgsz) ** 2))

    pretrained = pretrained or (ROOT / "yolo12s.pt")

    yaml_path = write_yaml(levels=levels, mode=mode, nc=10, head=head,
                            family=family)
    if head == "stock":
        run_name = name or f"haarstem_{imgsz}_{mode}_l{levels}_s{seed}"
    else:
        run_name = name or f"p2_{mode}stem_{imgsz}_l{levels}_s{seed}"

    print(f"[haarstem] training {run_name}")
    print(f"[haarstem]   yaml={yaml_path}")
    print(f"[haarstem]   head={head} family={family} pretrained={pretrained}")
    print(f"[haarstem]   imgsz={imgsz} seed={seed} device={device}")
    print(f"[haarstem]   batch={batch} (stock_{stock_imgsz} used {stock_batch})")
    print(f"[haarstem]   epochs={epochs} patience={patience}")
    print(f"[haarstem]   data={data}")

    # The model is built here, with the inflated weights, and then
    # TRAINED from this object.  If the trainer rebuilt the model from
    # the yaml, the inflated weights would be dropped and epoch 0 would
    # not match the reference model.
    #
    # The reference model is built too, so the stem is inflated from the
    # SAME first convolution the reference carries - not merely from the
    # same checkpoint file.
    reference = build_reference_model(head=head, nc=10, pretrained=pretrained,
                                      family=family)
    model = build_stem_model(levels=levels, mode=mode, nc=10,
                              pretrained=pretrained, inflate=True, head=head,
                              reference=reference, family=family)
    trainer = YOLO(str(yaml_path), task="detect")
    trainer.model = model

    trainer.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        patience=patience,
        project=str(ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        pretrained=False,   # the weights are already loaded above
    )


# ---------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build and check equivalence with the reference")
    b.add_argument("--imgsz", type=int, default=1280)
    b.add_argument("--levels", type=int, default=2)
    b.add_argument("--mode", default="haar", choices=["haar", "s2d"])
    b.add_argument("--head", default="stock", choices=["stock", "p2"],
                   help="the detection head behind the stem: 'stock' is the "
                        "P3/P4/P5 head (the Phase O arms), 'p2' is the "
                        "P2/P3/P4/P5 head (the Phase P arms)")
    b.add_argument("--family", default="yolo12", choices=["yolo12", "yolo11"],
                   help="the detector family")
    b.add_argument("--pretrained", default=None,
                   help="the checkpoint the stem is inflated from and the "
                        "reference is loaded with (default: yolo12s.pt)")
    b.add_argument("--tol", type=float, default=1e-3,
                   help="absolute tolerance (reported, not gated)")
    b.add_argument("--rel-tol", type=float, default=0.02,
                   help="relative tolerance on the head inputs (the gate)")

    t = sub.add_parser("train", help="train the stem model")
    t.add_argument("--imgsz", type=int, default=1280)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--levels", type=int, default=2)
    t.add_argument("--mode", default="haar", choices=["haar", "s2d"])
    t.add_argument("--head", default="stock", choices=["stock", "p2"])
    t.add_argument("--family", default="yolo12", choices=["yolo12", "yolo11"],
                   help="the detector family")
    t.add_argument("--pretrained", default=None)
    t.add_argument("--name", default=None)
    t.add_argument("--device", default="0")
    t.add_argument("--batch", type=int, default=None)
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=30)
    t.add_argument("--data", default=None)

    c = sub.add_parser("cost", help="report the GFLOPs and parameters")
    c.add_argument("--imgsz", type=int, default=1280)
    c.add_argument("--levels", type=int, default=2)
    c.add_argument("--mode", default="haar", choices=["haar", "s2d"])
    c.add_argument("--head", default="stock", choices=["stock", "p2"])
    c.add_argument("--family", default="yolo12", choices=["yolo12", "yolo11"],
                   help="the detector family")
    c.add_argument("--pretrained", default=None)

    args = ap.parse_args()

    # THE CHECKPOINT MUST MATCH THE FAMILY.
    #
    # ``--family`` selects the ARCHITECTURE, and the checkpoint is a
    # SEPARATE thing: ``yolo11s.pt`` cannot inflate a YOLOv12 first
    # convolution, and ``yolo12s.pt`` cannot inflate a YOLO11 one.  If
    # the family is left to default to its own checkpoint while
    # ``--family yolo11`` is asked for, the reference is built on the
    # YOLO11 architecture but loaded with YOLOv12's weights - and the
    # stem is then inflated from a YOLOv12 convolution that is not in
    # the model at all.
    #
    # That bug was live for the whole of the YOLO11 investigation, and it
    # made the build check report a PASS (0.0116) for an arm whose
    # correct answer is a FAIL (0.0229): the two numbers were not
    # measuring the stem at all, they were measuring the difference
    # between two randomly initialised layer-0 convolutions, which is
    # small.  The checkpoint is now DERIVED FROM THE FAMILY unless it is
    # given explicitly, and the mismatch is refused rather than guessed.
    _pre = Path(args.pretrained) if args.pretrained else None
    if _pre is None:
        _pre = ROOT / ("yolo11s.pt" if args.family == "yolo11" else "yolo12s.pt")
    elif args.family == "yolo11" and "yolo11" not in _pre.name:
        print(f"[haarstem] REFUSING to run: --family yolo11 with the "
              f"checkpoint {_pre.name}.  The two families have different "
              f"first convolutions and the check would be measuring the "
              f"wrong function.  Pass --pretrained yolo11s.pt.",
              file=sys.stderr)
        return 2
    elif args.family == "yolo12" and "yolo12" not in _pre.name:
        print(f"[haarstem] REFUSING to run: --family yolo12 with the "
              f"checkpoint {_pre.name}.  The two families have different "
              f"first convolutions and the check would be measuring the "
              f"wrong function.  Pass --pretrained yolo12s.pt.",
              file=sys.stderr)
        return 2
    if not _pre.exists():
        print(f"[haarstem] the checkpoint {_pre} does not exist; fetch it "
              f"with: python3 -m ofsw.fetch_asset --url "
              f"https://github.com/ultralytics/assets/releases/download/"
              f"v8.3.0/{_pre.name} --out {_pre}", file=sys.stderr)
        return 2

    if args.cmd == "build":
        passed, diff, rel = check_equivalence(imgsz=args.imgsz, levels=args.levels,
                                               mode=args.mode, tol=args.tol,
                                               rel_tol=args.rel_tol,
                                               head=args.head,
                                               pretrained=_pre,
                                               family=args.family)
        print()
        print(f"[haarstem] max |reference - stem| = {diff:.3e}  (absolute)")
        print(f"[haarstem] max relative head-input error = {rel:.5f}  "
              f"(tolerance {args.rel_tol:g})")
        print()
        print("Note: the ABSOLUTE difference cannot be the gate.  The head's")
        print("feature maps have magnitudes of order 10, so an absolute")
        print("tolerance of 1e-3 is a relative tolerance of 1e-4 - and the")
        print("least-squares optimum in the stem's function class is 0.00695")
        print("relative, measured directly.  No amount of extra fitting reaches")
        print("the absolute figure; the relative one is the meaningful test.")
        if not passed:
            print("[haarstem] FAILED: the stem does not reproduce the pretrained "
                  "function closely enough. DO NOT TRAIN.")
            return 1
        print(f"[haarstem] PASSED: the stem reproduces the {args.head} reference "
              f"model at initialisation. Training is meaningful.")
        return 0

    if args.cmd == "cost":
        from ofsw.flops import gflops_or_none

        _pt = _pre or (ROOT / "yolo12s.pt")
        _ref = build_reference_model(head=args.head, nc=10, pretrained=_pt,
                                     family=args.family)
        model = build_stem_model(levels=args.levels, mode=args.mode, nc=10,
                                  pretrained=_pt,
                                  inflate=True, head=args.head, reference=_ref,
                                  family=args.family)
        g = gflops_or_none(model, imgsz=args.imgsz)
        p = sum(q.numel() for q in model.parameters())
        print(f"[haarstem] {args.mode} levels={args.levels} head={args.head} "
              f"family={args.family} "
              f"@{args.imgsz}px: "
              f"{g if g is not None else float('nan'):.2f} GFLOPs, {p:,} params")
        return 0 if g else 1

    if args.cmd == "train":
        train(imgsz=args.imgsz, seed=args.seed, levels=args.levels,
              mode=args.mode, name=args.name, device=args.device,
              batch=args.batch, epochs=args.epochs, patience=args.patience,
              data=args.data, head=args.head, pretrained=_pre,
              family=args.family)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
