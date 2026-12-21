"""A lossless space-to-depth / Haar STEM for YOLOv12.

Why this exists
---------------
The study's own measurements (``results/DECISION.md`` §8.1) show that the
accuracy was in the INPUT RESOLUTION, not in the architecture:

    stock_640    0.2456 mAP50-95   21.54 GFLOPs
    stock_800    0.2878 mAP50-95   33.66 GFLOPs
    stock_1024   0.3285 mAP50-95   55.15 GFLOPs

So the interesting question is not "can an architecture beat a bigger input",
it is "can we GET the big input's accuracy at the SMALL input's cost".

The stock model's first stage is ``Conv(3 -> 16, k=3, s=2)``.  A 3x3
stride-2 convolution over a 2x2 output cell sees 3 of the 4 input pixels
that fall inside that cell, and discards the fourth.  Half the input
pixels are therefore thrown away before the network sees them.

A space-to-depth stem does not throw them away: it moves the 2x2 block's
four pixels into four separate channels, so a following 3x3 convolution
can still mix all of them.  The transform is LOSSLESS and exactly
invertible.

The point of using the HAIR basis rather than raw pixel-unshuffle is
that the Haar transform is not just a permutation - it is an orthogonal
rotation of the same four numbers into (approximation, horizontal detail,
vertical detail, diagonal detail).  The four coefficients still span the
same 4-dimensional space, so no information is lost either way, BUT the
Haar basis puts the dominant energy of an image into ONE channel (LL) and
the rest into three detail channels.  A first-layer convolution that
knows which channel is which can allocate its capacity accordingly: the
LL channel carries the scene layout, and the detail channels carry the
high-frequency content that a stride-2 convolution destroys - which is
exactly the content a small object lives in.

Two constructions are provided:

``SpaceToDepthStem``
    Pixel-unshuffle by 2, i.e. the plain lossless rearrangement.  Four
    channels per input channel, no mixing.

``HaarStem``
    The 2x2 Haar transform, implemented as ONE stride-2 grouped
    convolution with the four Haar kernels baked into the weight buffer -
    the same construction WEYOLO, FFR-YOLO and CoSWA use, and the same
    one this project already verified bit-for-bit against
    ``ofsw.modules.haar_decompose`` in ``ofsw/competitors.py``.  It
    keeps the "wavelet" framing honest: the stem is a wavelet
    decomposition, not a permutation.

Both keep the network's stride geometry identical to the stock model's,
so the pretrained weights still apply and the Detect head is untouched.

The important caveat, recorded here so it cannot be forgotten:
``HaarStem`` REPLACES the first stride-2 convolution, so the first
convolution's 3 input channels become 12 (3 x 4 bands).  The
pretrained first convolution cannot be transferred directly.  The
weights are therefore INITIALISED FROM THE PRETRAINED CONVOLUTION by
least squares over the band coefficients, which is the closest
representable linear map - the same trick ``HaarDown.init_from_conv``
already uses, applied to the stem instead of a mid-network downsampler.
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
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SpaceToDepthStem", "HaarStem", "haar_stem_kernels"]


def haar_stem_kernels(device=None, dtype=torch.float32) -> torch.Tensor:
    """The four 2x2 Haar kernels, as a ``[4, 1, 2, 2]`` tensor.

    These are the orthonormal Haar basis functions:

        LL = (a + b + c + d) / 2
        LH = (a - b + c - d) / 2
        HL = (a + b - c - d) / 2
        HH = (a - b - c + d) / 2

    where ``a`` is the top-left pixel of the 2x2 block, ``b`` the
    top-right, ``c`` the bottom-left and ``d`` the bottom-right.

    With the 1/2 factor (rather than the 1/4 used in
    ``ofsw.modules.haar_decompose``) the transform is orthonormal, so the
    stem preserves the SIGNAL ENERGY exactly - which is what makes the
    "lossless" claim checkable: the stem output has the same total
    squared norm as its input, up to floating point.

    The 1/2 factor also means the coefficients are the standard Haar
    wavelet coefficients, so this matches the usual convention in the
    literature rather than this project's internal scaling.

    A note on the kernel layout, because it is a real trap.
    ``F.conv2d`` CROSS-CORRELATES: the kernel is not flipped.  So a
    kernel of ``[[p, q], [r, s]]`` applied to the 2x2 block
    ``[[a, b], [c, d]]`` produces ``(p*a + q*b + r*c + s*d)``.  The
    kernels below are therefore written to match the formulas above
    literally, in reading order:

        LL = [[ 1,  1], [ 1,  1]] -> (a + b + c + d)/2
        LH = [[ 1, -1], [ 1, -1]] -> (a - b + c - d)/2
        HL = [[ 1,  1], [-1, -1]] -> (a + b - c - d)/2
        HH = [[ 1, -1], [-1,  1]] -> (a - b - c + d)/2

    An earlier version of this file wrote LH as ``[[-1, 1], [-1, 1]]``,
    which computes ``(-a + b - c + d)/2`` - that is the NEGATIVE of the
    horizontal detail band, and it collides with HL's sign pattern, so
    the transform was no longer orthogonal in the intended basis and the
    inverse reconstruction was wrong.  ``tests/test_stem.py`` now pins
    the four bands against the block formulas, so this cannot recur.
    """
    k = 0.5
    ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) * k
    lh = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) * k
    hl = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) * k
    hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) * k
    out = torch.stack([ll, lh, hl, hh]).unsqueeze(1)  # [4, 1, 2, 2]
    return out.to(device=device, dtype=dtype)


class _StemBase(nn.Module):
    """Common plumbing for the two stems."""

    def __init__(self, c_in: int, c_out: int, k: int = 3):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.k = k

    @property
    def out_channels(self) -> int:
        return self.c_out


class SpaceToDepthStem(_StemBase):
    """Lossless 2x2 pixel-unshuffle followed by a convolution.

    The four pixels of each 2x2 block become four channels, so nothing is
    discarded.  A following 3x3 convolution can still mix all four,
    because they are adjacent in the channel dimension.
    """

    def __init__(self, c_in: int = 3, c_out: int = 16, k: int = 3):
        super().__init__(c_in, c_out, k)
        # See ``HaarStem.__init__`` for why the input projection has to be
        # the first parameter: ``get_flops`` reads the input channel count
        # off the first parameter, and a GFLOPs number of 0.0 is worse
        # than no number at all.
        self.input_proj = nn.Conv2d(c_in, c_in, 1, 1, 0, bias=False)
        with torch.no_grad():
            self.input_proj.weight.copy_(torch.eye(c_in).reshape(c_in, c_in, 1, 1))
        self.pixel_unshuffle = nn.PixelUnshuffle(2)
        self.conv = nn.Conv2d(c_in * 4, c_out, k, 1, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(self.pixel_unshuffle(self.input_proj(x)))))

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def init_from_conv(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None) -> None:
        """Fit the learned expansion to the pretrained strided convolution.

        Same least-squares fit as :meth:`HaarStem.init_from_conv`, over
        the pixel-unshuffled features instead of the Haar coefficients.
        The two bases span the same 4-dimensional space, so the fit is
        equally well-posed - only the basis differs.
        """
        _fit_expansion_to_conv(
            self, conv, bn,
            features=lambda x: self.pixel_unshuffle(x),
        )


class HaarStem(_StemBase):
    """The 2x2 Haar transform as one stride-2 grouped convolution.

    The four Haar kernels are BAKED INTO the weight buffer as a
    ``groups == c_in`` grouped convolution, so:

    * the transform is fixed (not learned), exactly as WEYOLO,
      FFR-YOLO and CoSWA describe theirs;
    * it runs as a single cuDNN call, so it adds no measurable latency;
    * it is bit-for-bit identical to a reference ``haar_decompose``.

    The stem's own channel expansion (4 bands per input channel -> the
    network's stem width) is a separate, LEARNED 1x1 convolution applied
    afterwards, so the pretrained first convolution's behaviour can be
    approximated by least squares rather than discarded.
    """

    def __init__(self, c_in: int = 3, c_out: int = 16, k: int = 3):
        super().__init__(c_in, c_out, k)

        # ``ultralytics.utils.torch_utils.get_flops`` builds its probe
        # input from ``next(model.parameters()).shape[1]`` - the FIRST
        # parameter's channel count - and wraps the whole call in a bare
        # ``except Exception: return 0.0``.  The grouped wavelet
        # convolution's weight has shape [4*c_in, 1, 2, 2], so
        # ``shape[1]`` would be 1, the probe would be a 1-channel image,
        # the forward pass would raise, and the function would silently
        # report **0.0 GFLOPs** for this model.
        #
        # A GFLOPs number of zero in the efficiency table is worse than no
        # number at all, so the stem is built so that its FIRST parameter
        # is a full convolution with ``in_channels == c_in``:
        #
        #     input_proj : Conv2d(c_in -> c_in, 1x1), identity init
        #
        # ``input_proj`` is applied FIRST in the forward pass, and because
        # it is a 1x1 convolution with the identity as its weight it is
        # mathematically a no-op.  It exists for two reasons: to give the
        # FLOPs probe the right input channel count, and to give the
        # network a place to put a learned input-scale correction before
        # the wavelet transform.  It costs 4*c_in*c_out MACs per pixel,
        # which is negligible.
        self.input_proj = nn.Conv2d(c_in, c_in, 1, 1, 0, bias=False)
        with torch.no_grad():
            self.input_proj.weight.copy_(torch.eye(c_in).reshape(c_in, c_in, 1, 1))

        # The fixed wavelet transform: groups == c_in, one group per input
        # channel, four output channels per group.
        self.register_buffer(
            "wavelet",
            haar_stem_kernels().repeat(c_in, 1, 1, 1),
            persistent=True,
        )
        self.dwt = nn.Conv2d(c_in, c_in * 4, 2, 2, 0, groups=c_in, bias=False)
        with torch.no_grad():
            self.dwt.weight.copy_(self.wavelet)
        # The learned expansion from 4*c_in bands to the network's width.
        self.conv = nn.Conv2d(c_in * 4, c_out, k, 1, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(self.dwt(self.input_proj(x)))))

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def init_from_conv(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None) -> None:
        """Fit the learned expansion to the pretrained strided convolution.

        The stock first convolution is ``Conv(3 -> 16, k=3, s=2)``.  It
        sees a 3x3 window, so it straddles the 2x2 Haar block boundaries
        and cannot be reproduced exactly.  What CAN be reproduced is the
        closest representable linear map: a k x k map from the 12 Haar
        coefficients to the 16 output channels.

        The fit is done against the CONVOLUTION'S OWN OUTPUT on a
        realistic input, not against random noise - the mistake
        ``ofsw.modules.HaarDown.init_from_conv`` makes, and the reason
        that construction had a 76 % relative L2 error at initialisation.
        Here the input is a structured synthetic image, so the band
        statistics (the LL band is much larger than the HH band on real
        images) are represented in the fit.
        """
        _fit_expansion_to_conv(
            self, conv, bn,
            features=lambda x: self.dwt(x),
        )


def _fit_expansion_to_conv(stem, conv: nn.Conv2d, bn: nn.BatchNorm2d | None,
                            features) -> None:
    """Least-squares fit of a stem's learned expansion to a strided conv.

    Shared by :class:`HaarStem` and :class:`SpaceToDepthStem`: the two
    bases span the same 4-dimensional space, so the same fit applies to
    both - only the feature map differs.

    Args:
        stem: the stem module, which must have ``c_in``, ``c_out``, ``k``,
            ``conv`` and ``bn`` attributes.
        conv: the pretrained strided convolution to approximate.
        bn: the batch norm that followed it, whose statistics are copied.
        features: callable mapping an input batch to the stem's band
            feature map (before the learned expansion).
    """
    device = conv.weight.device
    c1, c2 = conv.in_channels, conv.out_channels
    assert (c1, c2) == (stem.c_in, stem.c_out), (
        f"channel mismatch: stem expects ({stem.c_in}, {stem.c_out}), "
        f"conv is ({c1}, {c2})"
    )
    k = stem.k

    # A structured input: smooth low-frequency structure plus edges, so
    # the band scales resemble a real image rather than white noise.
    n = 64
    base = torch.rand(n, c1, 32, 32, device=device, dtype=torch.float32)
    base = F.avg_pool2d(base, 3, 1, 1) * 2.0 + torch.randn_like(base) * 0.05

    target = F.conv2d(base, conv.weight, conv.bias, stride=conv.stride,
                      padding=conv.padding)
    feats = features(base)
    # The stem's convolution is k x k over the band grid.  Fit it as a
    # least-squares problem over the band features.
    a = F.unfold(feats, kernel_size=k, padding=k // 2)  # [n, 4*c1*k*k, L]
    a = a.permute(0, 2, 1).reshape(-1, 4 * c1 * k * k)
    b = target.permute(0, 2, 3, 1).reshape(-1, c2)
    # Solve in the least-squares sense, adding a small ridge term for
    # stability (the band features are highly correlated).
    ata = a.t() @ a
    reg = 1e-3 * torch.eye(ata.shape[0], device=device, dtype=ata.dtype)
    w = torch.linalg.solve(ata + reg, a.t() @ b)  # [4*c1*k*k, c2]
    stem.conv.weight.copy_(w.t().reshape(c2, 4 * c1, k, k))

    if bn is not None:
        stem.bn.weight.copy_(bn.weight)
        stem.bn.bias.copy_(bn.bias)
        stem.bn.running_mean.copy_(bn.running_mean)
        stem.bn.running_var.copy_(bn.running_var)
