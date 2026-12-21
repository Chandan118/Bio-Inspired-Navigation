"""Tests for the space-to-depth / Haar STEM (``ofsw/stem.py``).

Every test here corresponds to a property the paper's claim rests on, or
to a defect that has already occurred once.  The stem is new machinery,
so its properties are pinned rather than assumed.

Run::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m pytest ofsw/tests/test_stem.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

from ofsw.stem import HaarStem, SpaceToDepthStem, haar_stem_kernels  # noqa: E402


# ---------------------------------------------------------------------- #
# The four bands, against the block formulas
# ---------------------------------------------------------------------- #
def test_haar_bands_match_the_block_formulas():
    """Each kernel must compute its documented block formula.

    This is the check that would have caught the sign bug in the LH
    kernel: with the wrong sign, LH computes the negative of the
    horizontal detail band, the basis is no longer the one the docstring
    describes, and the inverse reconstruction silently fails.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)

    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    expected = [
        (a + b + c + d) / 2,   # LL
        (a - b + c - d) / 2,   # LH
        (a + b - c - d) / 2,   # HL
        (a - b - c + d) / 2,   # HH
    ]

    kernels = haar_stem_kernels()
    for i, want in enumerate(expected):
        got = F.conv2d(x, kernels[i:i + 1].repeat(3, 1, 1, 1), stride=2, groups=3)
        assert torch.allclose(got, want, atol=1e-6), f"band {i} mismatch"


def test_haar_transform_is_orthonormal_and_invertible():
    """The stem's wavelet must be exactly invertible and energy preserving.

    This is what makes the "lossless" claim checkable rather than
    rhetorical: no pixel information is discarded by the stem.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16)
    kernels = haar_stem_kernels()
    bands = [
        F.conv2d(x, kernels[i:i + 1].repeat(3, 1, 1, 1), stride=2, groups=3)
        for i in range(4)
    ]
    ll, lh, hl, hh = bands

    # Energy: an orthonormal transform preserves the squared norm.
    assert torch.allclose(
        sum((t ** 2).sum() for t in bands), (x ** 2).sum(), rtol=1e-5
    )

    # Invertibility: rebuild the original pixels from the four bands.
    a = (ll + lh + hl + hh) / 2
    b = (ll - lh + hl - hh) / 2
    c = (ll + lh - hl - hh) / 2
    d = (ll - lh - hl + hh) / 2
    out = torch.zeros_like(x)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b
    out[:, :, 1::2, 0::2] = c
    out[:, :, 1::2, 1::2] = d
    assert torch.allclose(out, x, atol=1e-5)


def test_haar_kernels_are_mutually_orthogonal():
    """The four kernels must be pairwise orthogonal and unit-norm."""
    kernels = haar_stem_kernels().reshape(4, 4)
    gram = kernels @ kernels.t()
    assert torch.allclose(gram, torch.eye(4), atol=1e-6)


# ---------------------------------------------------------------------- #
# Stem geometry: the stride must be unchanged
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", [HaarStem, SpaceToDepthStem])
def test_stem_preserves_the_stride_geometry(cls):
    """The stem must keep the stock model's output shape.

    The whole point is that the network's stride geometry is untouched,
    so the pretrained weights and the Detect head still apply.  A stem
    that changed the output shape would silently change the detection
    grid.
    """
    stem = cls(3, 16, k=3)
    x = torch.randn(2, 3, 64, 64)
    out = stem(x)
    assert out.shape == (2, 16, 32, 32), f"unexpected shape {tuple(out.shape)}"


@pytest.mark.parametrize("cls", [HaarStem, SpaceToDepthStem])
def test_stem_first_parameter_has_the_input_channel_count(cls):
    """``get_flops`` reads the input channel count off the FIRST parameter.

    ``ultralytics.utils.torch_utils.get_flops`` builds its probe input
    from ``next(model.parameters()).shape[1]`` and swallows any failure
    into ``return 0.0``.  If the first parameter is a grouped convolution
    (shape[1] == 1), the probe is a 1-channel image, the forward raises,
    and the model is reported as **0.0 GFLOPs** - a silent, wrong number
    that would land straight in the efficiency table.
    """
    stem = cls(3, 16, k=3)
    first = next(stem.parameters())
    assert first.shape[1] == 3, (
        f"first parameter {tuple(first.shape)} has shape[1] == {first.shape[1]}, "
        "so get_flops would probe with the wrong channel count"
    )


def test_haar_stem_reports_real_gflops():
    """``get_flops`` must return a non-zero, plausible number.

    A zero in the efficiency table is worse than no number at all, so
    the stem's FLOPs are checked against the stock model's.

    The model is built through ``ofsw.build_stem.build_stem_model`` rather
    than by hand, because the stem has to carry Ultralytics' graph
    bookkeeping (``f``, ``i``, ``np``, ``type``).  A stem installed
    without those attributes raises ``AttributeError: 'HaarStem' object
    has no attribute 'f'`` inside ``DetectionModel._predict_once``, and
    ``get_flops`` would swallow that into ``return 0.0`` - the same
    silent-zero failure, reached by a different route.
    """
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    from ofsw.build_stem import build_stem_model

    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    model = build_stem_model(None, stem="haar", nc=10)

    g_stock = get_flops(stock, 640)
    g_stem = get_flops(model, 640)
    assert g_stock > 0, "the stock model reported 0 GFLOPs - the environment is broken"
    assert g_stem > 0, "the stem model reported 0 GFLOPs - the probe channel count is wrong"
    # The stem replaces one convolution with a slightly wider one, so it
    # must be in the same ballpark, not a different order of magnitude.
    assert 0.8 * g_stock <= g_stem <= 1.3 * g_stock, (
        f"stem GFLOPs {g_stem:.2f} is not comparable to stock {g_stock:.2f}"
    )


def test_stem_carries_the_graph_bookkeeping():
    """The stem must carry the attributes Ultralytics' forward pass reads.

    ``DetectionModel._predict_once`` walks the layers and reads ``m.f``,
    so a stem installed without ``f``/``i``/``np``/``type`` raises
    ``AttributeError`` - which ``get_flops`` then reports as 0.0 GFLOPs
    rather than as a failure.
    """
    from ofsw.build_stem import build_stem_model

    for stem in ("haar", "s2d"):
        model = build_stem_model(None, stem=stem, nc=10)
        layer = model.model[0]
        for attr in ("f", "i", "np", "type"):
            assert hasattr(layer, attr), f"{stem}: layer 0 is missing {attr!r}"

        # And the forward pass must actually work.  YOLO12 in eval mode
        # returns a tuple whose first element is the decoded detections,
        # shaped [batch, n_detections, 4 + nc + 4*reg_max] - so the
        # check is that inference completes and the box count is sane,
        # not that a particular spatial size comes out.
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 64, 64))
        det = out[0] if isinstance(out, (list, tuple)) else out
        assert det.ndim == 3 and det.shape[0] == 1, (
            f"{stem}: unexpected detection output {tuple(det.shape)}"
        )
        assert det.shape[-1] > 4, f"{stem}: detection rows look wrong {tuple(det.shape)}"


# ---------------------------------------------------------------------- #
# The initialisation: the stem must approximate the pretrained conv
# ---------------------------------------------------------------------- #
def test_stem_init_from_conv_approximates_the_pretrained_convolution():
    """The least-squares fit must be good, not merely well-posed.

    ``ofsw.modules.HaarDown.init_from_conv`` fitted against random
    Gaussian noise and ended up with a 76 % relative L2 error.  This
    stem fits against structured input, so the error must be far lower -
    and the check is on the RELATIVE error, so it is comparable across
    resolutions.
    """
    torch.manual_seed(0)
    from ultralytics.nn.modules import Conv

    conv = Conv(3, 16, 3, 2)
    stem = HaarStem(3, 16, k=3)
    stem.init_from_conv(conv.conv, conv.bn)

    # A structured test image, not noise.
    x = torch.rand(8, 3, 64, 64)
    x = F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02

    with torch.no_grad():
        want = conv(x)
        got = stem(x)
    rel = (got - want).norm() / want.norm()
    assert rel < 0.25, f"relative L2 error {rel:.3f} is too high"


def test_both_stems_use_the_same_fitting_procedure():
    """The two bases span the same space, so the fit must be equally good.

    Pixel-unshuffle and Haar are two bases for the same 4-dimensional
    space.  If one fitted well and the other badly, the difference would
    be in the fit rather than in the basis.
    """
    torch.manual_seed(0)
    from ultralytics.nn.modules import Conv

    conv = Conv(3, 16, 3, 2)
    x = torch.rand(8, 3, 64, 64)
    x = F.avg_pool2d(x, 5, 1, 2) * 3.0 + torch.randn_like(x) * 0.02

    rels = {}
    for cls in (HaarStem, SpaceToDepthStem):
        torch.manual_seed(0)
        stem = cls(3, 16, k=3)
        stem.init_from_conv(conv.conv, conv.bn)
        with torch.no_grad():
            want = conv(x)
            got = stem(x)
        rels[cls.__name__] = ((got - want).norm() / want.norm()).item()

    assert rels["HaarStem"] < 0.25, rels
    assert rels["SpaceToDepthStem"] < 0.25, rels
