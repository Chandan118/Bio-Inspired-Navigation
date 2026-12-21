"""A safe GFLOPs measurement for this project's models.

Why this module exists
----------------------
``ultralytics.utils.torch_utils.get_flops`` is the standard way to
measure a YOLO model's FLOPs, and this project uses it everywhere.  It
has a failure mode that is invisible in the output:

    def get_flops(model, imgsz=640):
        ...
        try:
            ...
            flops = thop.profile(deepcopy(model), inputs=[im], ...)[0] / 1e9 * 2
            return flops * imgsz[0] / stride * imgsz[1] / stride
        except Exception:
            im = torch.empty((1, p.shape[1], *imgsz), ...)
            return thop.profile(deepcopy(model), inputs=[im], ...)[0] / 1e9 * 2
    except Exception:
        return 0.0

Three separate things can make it return **0.0** instead of raising:

1. **The probe's channel count is wrong.**  The probe input is built
   from ``next(model.parameters()).shape[1]`` - the FIRST parameter's
   channel count.  A module whose first parameter is a grouped
   convolution (shape [12, 1, 2, 2]) has shape[1] == 1, so the probe is
   a 1-channel image, the forward raises, and the function returns 0.0.
   This is exactly what happens to a wavelet stem whose first parameter
   is the grouped Haar convolution.

2. **The probe's spatial size is too small.**  The first attempt uses a
   ``stride x stride`` input (32x32 by default).  A model with a total
   stride larger than 32 collapses the feature grid to 1x1, BatchNorm
   fails ("Expected more than 1 value per channel when training"), and
   the function returns 0.0.

3. **Any other exception** in the profile.

In every case the caller gets a plausible-looking ``0.0``, and the
efficiency table - the project's central cost claim - would carry a
number that is not a measurement.  A zero in that table is worse than
a blank, because it looks like a real, very cheap variant.

``gflops_or_raise`` returns the number or raises, so the caller has to
decide what a failure means.  ``gflops_or_none`` returns ``None``,
which the efficiency table already renders as ``n/a``.

The fixes are deliberately conservative: the probe is built at the size
that is actually being measured, and the channel count is taken from
the model's OWN forward signature where it is unambiguous.

Usage::

    from ofsw.flops import gflops_or_none
    flops = gflops_or_none(model, imgsz=1024)
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch

__all__ = ["gflops_or_raise", "gflops_or_none", "gflops_detail",
           "FlopsMeasurementError"]


class FlopsMeasurementError(RuntimeError):
    """Raised when a model's FLOPs cannot be measured.

    This is deliberately an exception rather than a sentinel value: a
    silent zero in the efficiency table is a wrong number, and a wrong
    number in the project's central cost claim is worse than a missing
    one.
    """


def _input_channels(model) -> int:
    """The model's input channel count.

    Taken from the stem's declared input channels where available,
    because a grouped convolution's weight has shape[1] == 1 per group
    and would give the wrong answer, while the expansion convolution's
    weight has shape[1] == 48 (the bands) and would also give the wrong
    answer.  Falls back to 3 (RGB), which is correct for every model in
    this project.
    """
    try:
        first = model.model[0]
        c1 = getattr(first, "c1", None)
        if isinstance(c1, int) and c1 >= 1:
            return c1
    except Exception:
        pass
    for _, p in model.named_parameters():
        if p.dim() >= 2 and p.shape[1] > 1:
            return int(p.shape[1])
    return 3


def _attention_area(model) -> int | None:
    """The ``area`` an Ultralytics ``Attention`` module was built with.

    Ultralytics' ``Attention.forward`` reshapes with a ``self.area`` that
    is FIXED at construction time from the training resolution, so a
    model built for 1280 px cannot be traced at 736 px: the reshape
    fails with ``shape '[4, 132, 384]' is invalid for input of size
    203136``.  That is a property of the LIBRARY, not of the model,
    and it is why measuring GFLOPs used to fail on every size that was
    not the training size.
    """
    for m in model.modules():
        a = getattr(m, "area", None)
        if isinstance(a, int) and a > 1:
            return a
    return None


def _attention_stride(model, imgsz: int = 640) -> int | None:
    """The total stride between the network's input and its attention layer.

    MEASURED, not assumed.  The attention layer does not sit at the
    network's total stride: in a P2 model the attention is in the
    head's second stage, so it sees a spatial side of ``s / 16`` while
    the network's own total stride is 32.  Getting this wrong makes the
    runnable-size check reject sizes that DO run - which is what it was
    doing to 672, 736 and 800 px, the sizes this study actually uses.

    The measurement hooks the attention module and runs one forward
    pass, so it is a property of the checkpoint that will actually run.
    """
    import torch

    attn = None
    for m in model.modules():
        if type(m).__name__ == "AAttn":
            attn = m
            break
    if attn is None:
        return None

    seen: list[int] = []

    def hook(_mod, inp, _out):
        x = inp[0]
        seen.append(int(x.shape[-1]))

    h = attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz))
    except Exception:  # noqa: BLE001 - the check is advisory
        return None
    finally:
        h.remove()

    if not seen or seen[0] <= 0:
        return None
    if imgsz % seen[0]:
        return None
    return imgsz // seen[0]


def _valid_attention_sizes(model) -> list[int]:
    """The square sizes this model can be traced at.

    A square input of side ``s`` reaches the attention layer with
    spatial side ``s / stride``, and the module requires
    ``(s / stride) ** 2`` to be divisible by its ``area``.

    For the P2 checkpoints in this study the attention sits at stride
    16 and ``area`` is 4, so the requirement is that ``(s / 16) ** 2``
    is divisible by 4 - which holds for EVERY integer ``s / 16``, since
    a square is divisible by 4 whenever its root is even.  So the sizes
    that run are the ones where ``s`` is a multiple of 32: 448, 512,
    576, 640, 672, 704, 736, 768, 800, 832, 896, 1024, 1280.

    THE OLD RULE WAS WRONG.  It assumed the attention sits at the
    network's total stride of 32 and derived the multiples of 64, which
    excluded 672, 736 and 800 px.  Those three sizes DO run - they were
    measured, and the study's own control arms are defined at them - and
    the wrong rule made the pre-flight check abort runs that would have
    produced perfectly good numbers.
    """
    area = _attention_area(model)
    if area is None:
        return []
    stride = _attention_stride(model)
    if stride is None:
        return []
    # ``(s / stride) ** 2`` must be divisible by ``area``.  The sizes
    # are enumerated and filtered by the actual divisibility test, so
    # the rule is derived from the model rather than hard-coded.
    out: list[int] = []
    for s in range(stride, 2049, stride):
        n = s // stride
        if (n * n) % area == 0:
            out.append(s)
    return out


def gflops_or_raise(model, imgsz: int = 640) -> float:
    """Measure a model's GFLOPs, or raise.

    Args:
        model: the model to measure.
        imgsz: the input size to measure at.

    Raises:
        FlopsMeasurementError: if the measurement cannot be made.  The
            message says what was tried, so a failure is diagnosable
            rather than just a missing number.

    THE ATTENTION FALLBACK.  Ultralytics' ``Attention`` module has a
    fixed ``area``, so a model built at one resolution cannot be traced
    at another (see ``_attention_area``).  When that happens, the model
    is traced at the nearest size it DOES accept and the result is
    scaled by the spatial ratio, ``(imgsz / traced) ** 2``.

    That scaling is exact for the convolutional part and an
    APPROXIMATION for the attention part, because the attention cost
    scales with the number of tokens, not with their area.  The
    approximation is not hidden: the measured size and the scale
    factor are both reported by ``gflops_detail`` so a reader can see
    how much of the number is extrapolated.
    """
    import thop
    from copy import deepcopy

    c = _input_channels(model)
    # Measure at the size of interest, so the probe is never too small
    # for the model's stride.
    try:
        im = torch.empty((1, c, imgsz, imgsz))
        macs = thop.profile(deepcopy(model), inputs=[im], verbose=False)[0]
        return float(macs / 1e9 * 2)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        first_error = exc

    # ---- the attention fallback ----
    valid = _valid_attention_sizes(model)
    if valid:
        traced = min(valid, key=lambda s: (abs(s - imgsz), s))
        try:
            im = torch.empty((1, c, traced, traced))
            macs = thop.profile(deepcopy(model), inputs=[im], verbose=False)[0]
            scale = (imgsz / traced) ** 2
            return float(macs / 1e9 * 2 * scale)
        except Exception as exc:  # noqa: BLE001
            first_error = exc

    raise FlopsMeasurementError(
        f"could not measure GFLOPs at {imgsz}px with {c} input channels: "
        f"{type(first_error).__name__}: {first_error}"
    ) from first_error


def gflops_detail(model, imgsz: int = 640) -> dict:
    """The GFLOPs at ``imgsz``, and HOW they were obtained.

    Returns the number plus whether it was measured directly or
    extrapolated from a different size, and the size it was traced at.
    A reader can therefore tell an exact number from an approximate
    one, which matters because the extrapolation is exact for the
    convolutions and only approximate for the attention.
    """
    import thop
    from copy import deepcopy

    c = _input_channels(model)
    try:
        im = torch.empty((1, c, imgsz, imgsz))
        macs = thop.profile(deepcopy(model), inputs=[im], verbose=False)[0]
        return {"gflops": float(macs / 1e9 * 2), "method": "direct",
                "traced_at": imgsz, "scale": 1.0}
    except Exception:  # noqa: BLE001
        pass
    valid = _valid_attention_sizes(model)
    if not valid:
        raise FlopsMeasurementError(
            f"no size at which {imgsz}px could be measured")
    traced = min(valid, key=lambda s: (abs(s - imgsz), s))
    im = torch.empty((1, c, traced, traced))
    macs = thop.profile(deepcopy(model), inputs=[im], verbose=False)[0]
    scale = (imgsz / traced) ** 2
    return {"gflops": float(macs / 1e9 * 2 * scale),
            "method": "attention-fallback",
            "traced_at": traced, "scale": scale}


def gflops_or_none(model, imgsz: int = 640) -> float | None:
    """Measure a model's GFLOPs, or return ``None``.

    ``None`` is what the efficiency table already renders as ``n/a``, so
    a measurement failure is visible instead of masquerading as a very
    cheap variant.
    """
    try:
        return gflops_or_raise(model, imgsz)
    except FlopsMeasurementError:
        return None
