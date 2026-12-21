"""Build OFSW-Net variants inside official Ultralytics YOLOv12.

Two ways a variant is produced:

``build_p2_model``
    A YOLOv12 with an extra P2/4 detection head, written as a normal
    Ultralytics model yaml.  This is the reference point a reviewer will
    compare against, not a contribution.

``build_haar_model``
    The stock YOLOv12 with selected backbone strided convolutions replaced by
    :class:`ofsw.modules.HaarDown`.  Everything else - the assigner, the
    loss, the decoder, the NMS, the evaluator, the checkpoint logic - is the
    official Ultralytics code, untouched.

The replacement is done on the already-built model so that every other layer
keeps its pretrained weights.  The Haar module is then initialised to the
closest representable equivalent of the convolution it replaces
(least-squares fit), so a Haar variant starts at the baseline's behaviour
rather than from scratch.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 ofsw/build.py --list
    PYTHONPATH=/dev/shm/pylibs python3 ofsw/build.py haar --gate static
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/build.py`` puts ``<root>/ofsw`` on ``sys.path`` and NOT
# ``<root>``, so the ``ofsw.*`` imports below failed with
# ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel

from ofsw.modules import HaarDown, ParallelHaarDown

ROOT = Path(__file__).resolve().parent.parent

# Backbone stride-2 convolutions of yolo12.yaml, by layer index:
#   0 -> P1/2, 1 -> P2/4, 3 -> P3/8, 5 -> P4/16, 7 -> P5/32
#
# The stages that matter for VisDrone are the high-resolution ones, because
# the objects are 8-40 px and vanish at P4/P5.  ``haar_p2p3`` therefore
# replaces the P2/4 and P3/8 downsamplings.
HAAR_STAGE_SETS = {
    "p2p3": (1, 3),
    "p2p3p4": (1, 3, 5),
    "all": (0, 1, 3, 5, 7),
}

GATES = ("none", "static", "image", "condition", "randcond")


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #
def _is_stride2_conv(m: nn.Module) -> bool:
    return (isinstance(m, Conv) and m.conv.stride[0] == 2 and m.conv.stride[1] == 2
            and isinstance(m.conv, nn.Conv2d) and not isinstance(m.conv, nn.ConvTranspose2d))


def _set_layer_attrs(new: nn.Module, index: int, f, old: nn.Module) -> None:
    """Copy the bookkeeping attributes Ultralytics sets on every layer."""
    new.i = index
    new.f = f
    new.type = f"{type(old).__name__}"
    new.np = sum(p.numel() for p in new.parameters())


def replace_conv_with_haar(model: DetectionModel, indices, gate: str = "none") -> list[int]:
    """Swap the given backbone convolutions for :class:`HaarDown`.

    Args:
        model (DetectionModel): a built YOLOv12 model.
        indices (tuple): layer indices whose strided conv is replaced.
        gate (str): one of ``none``, ``static``, ``image``, ``condition``.

    Returns:
        list[int]: the indices that were actually replaced.
    """
    done = []
    for i in indices:
        old = model.model[i]
        if not _is_stride2_conv(old):
            raise SystemExit(f"layer {i} is not a stride-2 Conv (got {type(old).__name__})")
        c1 = old.conv.in_channels
        c2 = old.conv.out_channels
        new = HaarDown(c1, c2, gate=gate)
        new.init_from_conv(old.conv, old.bn)
        _set_layer_attrs(new, i, old.f, old)
        model.model[i] = new
        done.append(i)
    return done


def replace_conv_with_parallel(model: DetectionModel, indices, gate: str = "none") -> list[int]:
    """ADD a Haar branch alongside the convolutions, keeping the convs.

    The pretrained strided convolution is kept exactly as it is, and a
    zero-initialised Haar branch is added next to it as a residual sum::

        out = conv_path(x) + alpha * haar_branch(x),   alpha starts at 0

    The model therefore starts identical to the stock model, and the
    experiment measures what the Haar branch can learn rather than how
    well the network recovers from a poor initialisation.

    See :class:`ofsw.modules.ParallelHaarDown` for why the replacing
    construction has a problem that this one does not.
    """
    done = []
    for i in indices:
        old = model.model[i]
        if not _is_stride2_conv(old):
            raise SystemExit(f"layer {i} is not a stride-2 Conv (got {type(old).__name__})")
        c1 = old.conv.in_channels
        c2 = old.conv.out_channels
        new = ParallelHaarDown(old.conv, old.bn, old.act, c1, c2, gate=gate)
        _set_layer_attrs(new, i, old.f, old)
        model.model[i] = new
        done.append(i)
    return done


# ------------------------------------------------------------------ #
# P2 model
# ------------------------------------------------------------------ #
P2_YAML = """
# Ultralytics YOLO12 with a P2/4 detection head (reference baseline, not a
# contribution).  P2 is where the VisDrone tiny objects survive, so this is
# the strong simple baseline the OFSW variants must beat.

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


def build_p2_model(pretrained: Path | None = None, nc: int = 10) -> DetectionModel:
    """Build the P2 reference model, optionally initialised from yolo12s.pt."""
    yaml_path = ROOT / "ofsw" / "yolo12s-p2.yaml"
    yaml_path.write_text(P2_YAML)
    model = DetectionModel(str(yaml_path), nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    return model

def build_haar_model(pretrained: Path | None, stages: str = "p2p3", gate: str = "none",
                     nc: int = 10) -> DetectionModel:
    """Build stock YOLOv12 with Haar downsampling at the chosen stages."""
    model = DetectionModel("yolo12s.yaml", nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    indices = HAAR_STAGE_SETS[stages]
    done = replace_conv_with_haar(model, indices, gate=gate)
    print(f"[ofsw] replaced layers {done} with HaarDown(gate={gate})")
    return model


def build_haarpar_model(pretrained: Path | None, stages: str = "p2p3",
                        gate: str = "none", nc: int = 10) -> DetectionModel:
    """Build stock YOLOv12 with a PARALLEL Haar branch at the chosen stages.

    The pretrained strided convolution is kept exactly as it is, and a
    zero-initialised Haar branch is added next to it as a residual sum.
    The model starts identical to the stock model.

    See :func:`replace_conv_with_parallel` and
    :class:`ofsw.modules.ParallelHaarDown` for why.
    """
    model = DetectionModel("yolo12s.yaml", nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    indices = HAAR_STAGE_SETS[stages]
    done = replace_conv_with_parallel(model, indices, gate=gate)
    print(f"[ofsw] added parallel Haar branches at layers {done} (gate={gate})")
    return model


def build_p2haarpar_model(pretrained: Path | None, stages: str = "p2p3",
                           gate: str = "static", nc: int = 10) -> DetectionModel:
    """Build the P2/4 head WITH a parallel Haar branch on the backbone.

    Why this model exists
    ---------------------
    The decisive experiment that was never run: **P2 + Haar** against
    **P2 alone**.

    WEYOLO and CoSWA both build on P2-level features, so "does a wavelet
    branch add anything ON TOP OF P2" is the comparison those papers
    actually make.  The study had only ever measured the wavelet branch
    on the STOCK backbone (where it lost 1.07 AP to P2) and the P2 head on
    its own (where it won 1.07 AP).  Those two numbers cannot be
    composed: a branch that is redundant with what the P2 head already
    does may still be additive on top of it, and that is exactly the
    question.

    The construction is the same as :func:`build_haarpar_model` - the
    pretrained strided convolution is KEPT and a zero-initialised Haar
    branch is added beside it as a residual - but applied to the P2
    model's backbone.

    The P2 yaml's backbone has the SAME layer indices as the stock
    backbone (0-P1/2, 1-P2/4, 3-P3/8, 5-P4/16, 7-P5/32), because the P2
    head is a HEAD change and does not touch the backbone.  So the
    ``HAAR_STAGE_SETS`` indices mean the same thing here, and the branch
    lands on the two high-resolution downsamplings where the tiny
    VisDrone objects live.

    ``alpha`` starts at exactly 0, so this model starts IDENTICALLY to
    plain P2 and can only learn a gain.  The comparison is therefore
    clean: any difference at epoch 100 is learned, not initialisation.
    """
    model = build_p2_model(pretrained, nc=nc)
    indices = HAAR_STAGE_SETS[stages]
    done = replace_conv_with_parallel(model, indices, gate=gate)
    print(f"[ofsw] P2 + parallel Haar branches at layers {done} (gate={gate})")
    return model


# ------------------------------------------------------------------ #
# The competitors' modules, reimplemented in this pipeline
# ------------------------------------------------------------------ #
# "I beat X" is only a claim if X was retrained under the SAME protocol.
# Each of these replaces the backbone's strided convolutions with a
# published module, taken from ``ofsw.competitors``, which documents the
# paper and section each one comes from.
#
# ``weyl_falh``   WEYOLO's Frequency-Aware Lifting Haar (REPLACES the conv)
# ``ffr_fapd``    FFR-YOLO's frequency-guided anti-alias downsampling
#                 (REPLACES the conv)
# ``coswa_wdr``   CoSWA's wavelet detail residual (KEEPS the conv, adds a
#                 zero-initialised high-frequency branch)
#
# All three are plain YOLOv12s variants - NO P2 head - so the table is
# "our branch against all three" on the same backbone.
COMPETITOR_MODULES = ("weyl_falh", "ffr_fapd", "coswa_wdr")


def replace_conv_with_competitor(model: DetectionModel, indices,
                                 module: str) -> list[int]:
    """Swap the given backbone convolutions for a competitor's module.

    Args:
        model (DetectionModel): a built YOLOv12 model.
        indices (tuple): layer indices whose strided conv is replaced.
        module (str): one of :data:`COMPETITOR_MODULES`.

    Returns:
        list[int]: the indices that were actually replaced.
    """
    from ofsw.competitors import FAPD, FaLH, WDR

    done = []
    for i in indices:
        old = model.model[i]
        if not _is_stride2_conv(old):
            raise SystemExit(f"layer {i} is not a stride-2 Conv (got {type(old).__name__})")
        c1 = old.conv.in_channels
        c2 = old.conv.out_channels
        if module == "weyl_falh":
            new = FaLH(c1, c2)
        elif module == "ffr_fapd":
            new = FAPD(c1, c2)
        elif module == "coswa_wdr":
            new = WDR(old.conv, old.bn, old.act, c1, c2)
        else:
            raise SystemExit(f"unknown competitor module {module!r}")
        _set_layer_attrs(new, i, old.f, old)
        model.model[i] = new
        done.append(i)
    return done


def build_competitor_model(pretrained: Path | None, module: str,
                           stages: str = "p2p3", nc: int = 10) -> DetectionModel:
    """Build stock YOLOv12 with a competitor's downsampling module.

    The pretrained weights are transferred FIRST and the module is
    swapped in afterwards, so the module's own parameters keep their
    initialisation.  For ``coswa_wdr`` this matters: its ``gamma``
    starts at 0, so the model reproduces the pretrained baseline exactly
    at initialisation, which is CoSWA's stated "transfer-safe" property
    and this study's fairness requirement.
    """
    model = DetectionModel("yolo12s.yaml", nc=nc, verbose=True)
    if pretrained is not None:
        _transfer(model, pretrained)
    indices = HAAR_STAGE_SETS[stages]
    done = replace_conv_with_competitor(model, indices, module)
    print(f"[ofsw] replaced layers {done} with {module}")
    return model


def _transfer(model: DetectionModel, pretrained: Path) -> None:
    """Load the pretrained yolo12s weights into a model built from yaml."""
    from ultralytics.nn.tasks import attempt_load_one_weight

    weights, _ = attempt_load_one_weight(str(pretrained))
    model.load(weights, verbose=True)


# ------------------------------------------------------------------ #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["haar", "p2", "list"])
    ap.add_argument("--stages", default="p2p3", choices=list(HAAR_STAGE_SETS))
    ap.add_argument("--gate", default="none", choices=list(GATES))
    ap.add_argument("--pretrained", default=str(ROOT / "yolo12s.pt"))
    ap.add_argument("--nc", type=int, default=10)
    args = ap.parse_args()

    if args.kind == "list":
        print("stages:", ", ".join(f"{k}={v}" for k, v in HAAR_STAGE_SETS.items()))
        print("gates :", ", ".join(GATES))
        return 0

    model = (build_p2_model(Path(args.pretrained), args.nc) if args.kind == "p2"
             else build_haar_model(Path(args.pretrained), args.stages, args.gate, args.nc))
    x = torch.zeros(1, 3, 640, 640)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"[ofsw] forward OK, output shape {tuple(out[0].shape)}")
    print(f"[ofsw] params: {sum(p.numel() for p in model.parameters()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
