"""Prior-art modules, reimplemented so they can be retrained in THIS pipeline.

WHY THIS FILE EXISTS
--------------------
The study can only say "I beat X" if X was retrained under the same
protocol.  Quoting a paper's own number is not a comparison: the papers
use different backbones, different datasets, different epoch budgets and
different evaluators, so their mAP is not commensurable with ours.

So the three closest competitors' DOWNSAMPLING modules are reimplemented
here, in the same Ultralytics YOLOv12 pipeline, on the same data, with
the same evaluator and the same seed count.

Each class below names the paper it comes from and the section it comes
from.  Nothing here is claimed as new: wavelet downsampling, Haar
decomposition, subband gating and the zero-initialised residual are all
prior art, and the protocol's own instruction is that the study must
cite them rather than claim them.

THE THREE MODULES
-----------------

``FaLH``  - WEYOLO, "A Wavelet-Enhanced Detector for Tiny Objects in
            Remote-Sensing Images", Remote Sensing 18(8):1109, section 3.2.
            A *learnable lifting* scheme (split / predict / update) with
            depthwise-3x3 + pointwise-1x1 operators in place of the fixed
            Haar rules, followed by subband attention that reweights the
            four bands by their global energy, then a 1x1 fusion
            convolution.  It REPLACES the strided convolution.

``FAPD``  - FFR-YOLO, "A Frequency-Guided Fusion Reconstruction Network
            for Small-Object Detection in Remote Sensing Images",
            Remote Sensing 18(17):2872, section 3.2.
            A pre-aggregation 3x3 conv, then a FIXED Haar decomposition,
            then a *low-frequency-guided high-frequency gate*: the LL
            band is globally pooled and used to produce three channel-wise
            sigmoid gates for the LH, HL and HH bands, then a 1x1
            cross-frequency fusion.  It REPLACES the strided convolution.

``WDR``   - CoSWA-YOLOv12, "Scale-Invariant Tiny Object Detection and
            Segmentation of Malaria Parasites", arXiv:2609.29527,
            section 3.1.
            A *wavelet detail residual*: the strided convolution is KEPT
            and a branch carrying the three HIGH-FREQUENCY Haar bands is
            added as a residual with a learned scalar ``gamma`` that
            starts at exactly 0::

                WDR(x) = Conv_s(x) + gamma * Proj(H(x))

            So it reproduces the pretrained model exactly at
            initialisation.  It is the closest of the three to this
            study's own parallel branch, and the difference is precise:
            CoSWA uses the three DETAIL bands and NO gate, this study's
            branch uses all FOUR bands and a learned static gate.

A NOTE ON THE FIXED HAAR TRANSFORM
-----------------------------------
FFR-YOLO and CoSWA both use a FIXED Haar decomposition, and WEYOLO's
FDPP does too.  It is implemented here as :class:`HaarDWT2D`: ONE
stride-2 grouped convolution with the four Haar kernels baked into its
weights as buffers.  That is exactly how the papers describe it
("registered as buffers rather than learnable parameters and applied
through grouped convolution with Stride 2"), and it is also the fix for
this study's one real deployment weakness: the elementwise
slice/multiply/add form of the transform exported to ONNX as 140 extra
nodes and cost 9.9 % on the CPU.  One grouped convolution
exports as ONE node.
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

__all__ = [
    "HaarDWT2D",
    "FaLH",
    "FAPD",
    "WDR",
    "WaveletDetailBranch",
]


class HaarDWT2D(nn.Module):
    """The FIXED 2D Haar decomposition, as one stride-2 grouped convolution.

    The four Haar kernels are baked into the convolution's weight buffer,
    so the whole transform is a single ``Conv2d`` with ``stride=2`` and
    ``groups=C``: each input channel is decomposed independently into its
    four sub-bands.

    Output channel order: ``[LL, LH, HL, HH]``, each block of ``C``
    channels, where ``LL`` is the approximation and the other three are
    the detail bands.

    The scale factors match the Haar normalisation used everywhere else in
    this project (``ofsw.modules.haar_decompose``): every band is scaled
    by ``0.25``, which is the orthonormal 2x2 Haar transform.

    Why a grouped convolution rather than slicing
    ---------------------------------------------
    The slicing form (``x[:, :, 0::2, 0::2]`` and three friends) is
    simple in PyTorch and terrible on an edge device.  It exports to ONNX
    as 16 ``Slice`` nodes plus dozens of elementwise nodes for the
    arithmetic, which is exactly the 140 extra nodes this study's Haar
    branch added and the reason it was 9.9 % slower than the stock model
    on the CPU while being only 5 % more expensive in GFLOPs.

    A grouped convolution is the SAME arithmetic expressed as ONE op, and
    TensorRT can fuse it into a single kernel.

    The channel order, and the one permutation it needs
    ---------------------------------------------------
    A grouped convolution lays its output out GROUP-major: the group for
    input channel ``c`` owns output channels ``4c .. 4c+3``.  The bands
    are therefore interleaved per channel - ``LL_c0, LH_c0, HL_c0,
    HH_c0, LL_c1, ...`` - while every consumer downstream wants them
    BAND-major: all the ``LL`` channels, then all the ``LH`` channels.

    That permutation is applied here, once, as a reshape/transpose/reshape
    (three ONNX nodes, against the ~140 the slicing form needed).  The
    alternative - keeping the group-major order and slicing the bands out
    of it everywhere - needs a strided gather per band, and gets the
    interleaved layout wrong in a way that is easy to miss: the bands
    still decompose correctly, but the gate in FFR-YOLO's FAPD would be
    applied to the wrong channels, because the gate's output layout and
    the band's output layout would have to agree *and* be permuted
    together.

    The permutation is verified against the reference implementation in
    ``ofsw.test_budget_rules``: the maximum absolute difference on
    random inputs is 0.
    """

    def __init__(self, channels: int, pad_mode: str = "replicate"):
        super().__init__()
        self.channels = channels
        self.pad_mode = pad_mode
        # [4C, 1, 2, 2]: each group takes one input channel and produces
        # four output channels (one per sub-band).
        #
        # The weight for input channel ``c`` and band ``b`` goes at row
        # ``4c + b``, because that is the row the group owns.
        w = torch.zeros(4 * channels, 1, 2, 2)
        for c in range(channels):
            for b in range(4):
                row = 4 * c + b
                # (a, bq, c2, d) = (top-left, top-right, bottom-left,
                # bottom-right) of the 2x2 block.
                signs = {
                    0: (1, 1, 1, 1),    # LL = (a + bq + c2 + d) / 4
                    1: (1, -1, 1, -1),  # LH = (a - bq + c2 - d) / 4
                    2: (1, 1, -1, -1),  # HL = (a + bq - c2 - d) / 4
                    3: (1, -1, -1, 1),  # HH = (a - bq - c2 + d) / 4
                }[b]
                w[row, 0, 0, 0] = 0.25 * signs[0]
                w[row, 0, 0, 1] = 0.25 * signs[1]
                w[row, 0, 1, 0] = 0.25 * signs[2]
                w[row, 0, 1, 1] = 0.25 * signs[3]
        self.register_buffer("haar_weight", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[B, 4C, H/2, W/2]`` with the bands in channel order."""
        c = self.channels
        # Pad to an even size.  FFR-YOLO's HaarDWT2D replicate-pads;
        # the study's own reference implementation zero-pads.
        h, w = x.shape[-2:]
        pad_h, pad_w = h % 2, w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=self.pad_mode)
        y = F.conv2d(x, self.haar_weight, bias=None, stride=2, padding=0,
                     groups=c)
        # Group-major -> band-major.
        #
        # y is [B, 4C, H2, W2] and the group for input channel c owns rows
        # 4c..4c+3, so y.view(B, C, 4, H2, W2) indexes [batch, channel,
        # band, h, w].  Band-major wants [batch, band, channel, h, w], so
        # the channel and band axes swap.
        b, _, h2, w2 = y.shape
        y = y.view(b, c, 4, h2, w2).permute(0, 2, 1, 3, 4)
        return y.reshape(b, 4 * c, h2, w2)

    def bands(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return ``(ll, lh, hl, hh)``, each ``[B, C, H/2, W/2]``."""
        y = self.forward(x)
        c = self.channels
        return (y[:, 0:c], y[:, c:2 * c], y[:, 2 * c:3 * c], y[:, 3 * c:4 * c])


class _LiftOp(nn.Module):
    """One lifting operator: depthwise 3x3, pointwise 1x1, norm, SiLU.

    WEYOLO's FaLH describes both ``P_row`` and ``U_row`` as "lightweight
    two-layer convolutional operators, each consisting of a depthwise 3x3
    followed by a pointwise 1x1 convolution, normalization, and SiLU
    activation", with no parameter sharing between the predict and update
    branches.  This is that operator.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pw = nn.Conv2d(channels, channels, 1)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.pw(self.dw(x))))


class FaLH(nn.Module):
    """WEYOLO's Frequency-Aware Lifting Haar module (Remote Sensing 18(8):1109).

    It REPLACES a strided convolution:

    1. **Split.** Split the rows into even and odd samples.
    2. **Predict.** A learnable ``P_row`` estimates the odd rows from the
       even ones; the residual ``d_r = x_o - P_row(x_e)`` carries the
       vertical high-frequency detail.
    3. **Update.** ``s_r = x_e + U_row(d_r)`` gives the approximation.

    The same is done along the columns, which yields the four sub-bands
    ``LL, LH, HL, HH``.

    4. **Subband attention.** Each band's *global energy* produces a
       normalised weight ``alpha_b``, and the bands are rescaled by it.
       The paper's HTML does not render the explicit normalisation
       equation, so the standard energy-normalised softmax is used:
       ``alpha_b = softmax_b(mean(x_b^2))``.  This is the reading of
       "based on each subband's global energy, the module produces
       normalized weights and rescales the bands accordingly".

    5. **Fusion.** The weighted bands are concatenated and fused by a
       1x1 convolution.

    The output keeps the strided convolution's shape
    (``ceil(H/2) x ceil(W/2)``, ``c2`` channels) so the rest of the
    network and the pretrained weights are unaffected.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        # Predict and update, rows and columns: four separate operators,
        # with no parameter sharing between them.
        self.p_row = _LiftOp(c1)
        self.u_row = _LiftOp(c1)
        self.p_col = _LiftOp(c1)
        self.u_col = _LiftOp(c1)
        self.fuse = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    @staticmethod
    def _split_rows(x: torch.Tensor):
        """Split along the HEIGHT axis into even and odd rows.

        The two halves must have the SAME height, or the subtraction
        below fails.  They do not when the input's height is ODD: the
        even rows are ``ceil(H/2)`` and the odd rows are ``floor(H/2)``.

        In this project's network the sizes are always even (640 -> 320
        -> 160), so this never fires in training.  But a module that
        only works at even sizes fails at the first odd size, and the
        failure is a shape error deep inside the forward pass.  So the
        odd case is padded with the last row, which is the standard
        "replicate" padding for a downsample and keeps the transform
        well defined for any input.
        """
        h = x.shape[2]
        if h % 2:
            x = torch.cat([x, x[:, :, -1:, :]], dim=2)
        return x[:, :, 0::2, :], x[:, :, 1::2, :]

    @staticmethod
    def _split_cols(x: torch.Tensor):
        """Split along the WIDTH axis into even and odd columns."""
        w = x.shape[3]
        if w % 2:
            x = torch.cat([x, x[:, :, :, -1:]], dim=3)
        return x[:, :, :, 0::2], x[:, :, :, 1::2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --- ROW stage: split the rows, predict the odd ones from the
        # even ones, and update the even ones.  The residual carries the
        # vertical (row-direction) detail. ---
        xe, xo = self._split_rows(x)
        dr = xo - self.p_row(xe)
        sr = xe + self.u_row(dr)

        # --- COLUMN stage, applied to BOTH the approximation and the
        # detail with the SAME operators.  This is what makes the
        # transform separable, and it is what produces four bands
        # instead of two. ---
        #
        # Applying the column operators only to the approximation (the
        # first version of this code) leaves the row detail unresolved
        # and the band shapes do not match, so the concatenation fails.
        s_ce, s_co = self._split_cols(sr)
        dl = s_co - self.p_col(s_ce)      # horizontal (column) detail
        sl = s_ce + self.u_col(dl)        # LL: the approximation

        d_ce, d_co = self._split_cols(dr)
        dh = d_co - self.p_col(d_ce)      # diagonal detail
        dh_a = d_ce + self.u_col(dh)      # HL: the vertical detail

        ll, lh, hl, hh = sl, dl, dh_a, dh

        bands = [ll, lh, hl, hh]
        # Subband attention: global energy per band, normalised across
        # the four bands with a softmax.
        #
        # The energy is PER SAMPLE and PER BAND: each band is reduced
        # over its channel and spatial dimensions, so the four numbers
        # for one image are the four bands' global energies for THAT
        # image.  The softmax is over the BAND axis, so the four weights
        # for one image sum to 1.
        #
        # The shape of the weight matters and was wrong at first: the
        # stack is ``(4, batch)``, so ``alpha[i]`` is a vector of one
        # weight per image, and it has to be broadcast as
        # ``(batch, 1, 1, 1)`` against a band of shape
        # ``(batch, C, H, W)``.  Reshaping it to ``(1, 1, 1, 1)`` works
        # only when the batch is 1 - so the module ran, produced the
        # right shape, and then CRASHED on the first real training batch.
        energy = torch.stack([b.pow(2).mean(dim=(1, 2, 3)) for b in bands])
        alpha = torch.softmax(energy, dim=0)
        bands = [b * alpha[i].view(-1, 1, 1, 1) for i, b in enumerate(bands)]

        out = torch.cat(bands, dim=1)
        return self.act(self.bn(self.fuse(out)))


class FAPD(nn.Module):
    """FFR-YOLO's Frequency-guided Anti-alias Progressive Downsampling
    (Remote Sensing 18(17):2872, section 3.2).

    It REPLACES a strided convolution, and has four stages:

    1. **Pre-aggregation.** A 3x3 convolution + norm + SiLU, so the
       neighbourhood is integrated before the downsampling ("a learnable
       blending operation within the local neighborhood before the
       downsampling is executed").
    2. **Fixed Haar decomposition** into LL, LH, HL, HH.
    3. **Low-frequency-guided high-frequency gating.** The LL band is
       globally average pooled and put through two 1x1 convolutions and a
       sigmoid to give a channel-wise gate.  The gate is split into three
       vectors ``g_LH, g_HL, g_HH`` and multiplied into the three
       high-frequency bands, channel-wise.  So high-frequency retention
       is decided by the low-frequency structure, not by the high
       frequency's own amplitude.
    4. **Cross-frequency fusion.** The four bands are halved and
       *interleaved* along the channel dimension into a 4C tensor, then
       compressed to ``c2`` by a 1x1 convolution.

    The interleaving is what distinguishes FFR-YOLO's arrangement from a
    plain concatenation: the bands are not forwarded as four contiguous
    blocks, but their halves are interleaved, so the network sees
    mixed-frequency channel groups.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.pre = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
        )
        self.dwt = HaarDWT2D(c1)
        # The gate: GAP over LL, then two 1x1 convolutions and a sigmoid.
        #
        # The gate produces THREE channel-wise vectors - one for each of
        # the three high-frequency bands - so it has ``3 * c1`` output
        # channels, which are then split into three.  A gate with only
        # ``c1`` output channels would be split into three vectors of
        # ``c1/3`` channels each, and the multiplication into the bands
        # would fail on the channel dimension.
        self.gate = nn.Sequential(
            nn.Conv2d(c1, c1, 1),
            nn.SiLU(),
            nn.Conv2d(c1, 3 * c1, 1),
        )
        self.fuse = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c1
        f = self.pre(x)
        ll, lh, hl, hh = self.dwt.bands(f)

        # Low-frequency-guided high-frequency gate.
        g = torch.sigmoid(self.gate(F.adaptive_avg_pool2d(ll, 1)))
        # The gate's channels are split into three independent vectors.
        g_lh, g_hl, g_hh = g.chunk(3, dim=1)
        lh = lh * g_lh
        hl = hl * g_hl
        hh = hh * g_hh

        # Halve and INTERLEAVE along the channel dimension.
        # Each band contributes two segments of c/2 channels; the eight
        # segments are interleaved so that the 4C tensor mixes the
        # frequencies rather than keeping them in contiguous blocks.
        half = c // 2
        segs = []
        for band in (ll, lh, hl, hh):
            segs.append(band[:, :half])
            segs.append(band[:, half:])
        interleaved = torch.cat([segs[i] for i in (0, 2, 4, 6, 1, 3, 5, 7)], dim=1)

        out = self.fuse(interleaved)
        return self.act(self.bn(out))


class WaveletDetailBranch(nn.Module):
    """The branch inside :class:`WDR`: the three Haar DETAIL bands.

    CoSWA's ``H(.)`` "extracts the three Haar detail sub-bands".  The
    low-frequency band is deliberately NOT included: the point of the
    residual is to add the high-frequency structure the strided
    convolution threw away.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.dwt = HaarDWT2D(c1)
        # Proj is a 1x1 projection from the three detail bands (3c1
        # channels) to the output channels.
        self.proj = nn.Conv2d(3 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ll, lh, hl, hh = self.dwt.bands(x)
        out = torch.cat([lh, hl, hh], dim=1)
        return self.act(self.bn(self.proj(out)))


class WDR(nn.Module):
    """CoSWA-YOLOv12's Wavelet Detail Residual (arXiv:2609.29527, section 3.1).

    ``WDR(x) = Conv_s(x) + gamma * Proj(H(x))``

    with ``gamma`` a single learnable scalar that starts at exactly **0**.
    So at initialisation ``WDR(x) == Conv_s(x)`` exactly: the pretrained
    model is reproduced, and the detail branch can only ever add.

    This is the construction this study's own parallel branch also uses,
    with two differences worth stating precisely, because they are the
    comparison:

    * CoSWA's branch carries the **three detail bands only**; this
      study's carries all **four** bands (LL included) and applies a
      learned **static gate** to them.
    * CoSWA's ``gamma`` is one scalar for the whole branch; this study's
      ``alpha`` is likewise one scalar, but the gate inside it is
      per-band and per-channel.

    The strided convolution is KEPT here, exactly as CoSWA specifies.
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, act: nn.Module,
                 c1: int, c2: int):
        super().__init__()
        self.conv_path = nn.Sequential(conv, bn, act)
        self.branch = WaveletDetailBranch(c1, c2)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_path(x) + self.gamma * self.branch(x)
