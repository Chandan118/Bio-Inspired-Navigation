"""OFSW-Net modules that plug into official Ultralytics YOLOv12.

The wavelet primitives and the band gates live here so that the OFSW-Net
contribution is a *module inside the official pipeline*, exactly as the
execution plan requires (plan, section 2: stop debugging the custom stack).

Design rules baked into every module:

* The output spatial size and channel count of a Haar downsampler are
  identical to the strided ``Conv`` it replaces, so the rest of the network
  (and the pretrained weights) are untouched.
* Every gate starts as the identity (all band weights equal 1), so a gated
  variant starts exactly at the ungated variant and can only improve on it
  through training.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/modules.py`` puts ``<root>/ofsw`` on ``sys.path`` and NOT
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

__all__ = [
    "haar_decompose",
    "HaarDown",
    "HaarBranch",
    "ParallelHaarDown",
    "StaticBandGate",
    "ImageBandGate",
    "ConditionBandGate",
]


def haar_decompose(x: torch.Tensor):
    """Exact 2x2 Haar decomposition of a 4D tensor.

    Args:
        x: ``[B, C, H, W]`` with H and W even (odd sizes are padded at the end).

    Returns:
        ``ll, lh, hl, hh`` - each ``[B, C, H/2, W/2]``.
    """
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2))

    a = x[:, :, 0::2, 0::2]    # top-left
    bq = x[:, :, 0::2, 1::2]   # top-right
    c2 = x[:, :, 1::2, 0::2]   # bottom-left
    d = x[:, :, 1::2, 1::2]    # bottom-right

    ll = (a + bq + c2 + d) * 0.25   # approximation
    lh = (a - bq + c2 - d) * 0.25   # horizontal detail
    hl = (a + bq - c2 - d) * 0.25   # vertical detail
    hh = (a - bq - c2 + d) * 0.25   # diagonal detail
    return ll, lh, hl, hh


class _BandGateBase(nn.Module):
    """Common plumbing: hold per-band weights and apply them to the bands."""

    def apply_to(self, bands):
        raise NotImplementedError

    @staticmethod
    def _reshape(weights, c):
        """``weights`` is ``[B, 4, C]`` -> list of four ``[B, C, 1, 1]``."""
        return [weights[:, i].reshape(weights.shape[0], c, 1, 1) for i in range(4)]


class StaticBandGate(_BandGateBase):
    """Learned constant band weights (plan, hypothesis H2 / baseline #5).

    There is no conditioning: the weights are a free parameter of the model.
    Initialised to exactly 1 so the module starts as the identity.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.band_weights = nn.Parameter(torch.ones(4, channels))
        self.band_bias = nn.Parameter(torch.zeros(4, channels))

    def apply_to(self, bands):
        w = self.band_weights + self.band_bias  # [4, C]
        return [b * w[i].reshape(1, self.channels, 1, 1) for i, b in enumerate(bands)]


class ImageBandGate(_BandGateBase):
    """Gate predicted from the image itself (plan, baseline #6 / control for H3).

    A global descriptor of the input produces the band weights, so the gate
    adapts per image without any text or metadata. The last layer is
    zero-initialised and the output is ``1 + tanh(...)``, so the gate starts
    as the identity and can only deviate by learning.
    """

    def __init__(self, channels: int, hidden: int = 128):
        super().__init__()
        self.channels = channels
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4 * channels),
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the gate weights for an input feature map (``[B, 4, C]``)."""
        desc = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return 1.0 + torch.tanh(self.fc(desc)).reshape(-1, 4, self.channels)


class ConditionBandGate(_BandGateBase):
    """Gate driven by a discrete per-image condition (plan, hypothesis H3).

    This is the proposed OFSW-Net gate.  The design follows the plan
    literally: a tiny classifier over the feature map predicts a *condition*
    (a scene type), and the condition selects one of a few **cached
    embeddings**.  The band weights are produced from the selected embedding.

    The distinction from :class:`ImageBandGate` matters for the paper claim:

    * ``ImageBandGate`` regresses the band weights directly from the global
      descriptor, so it can produce any weight pattern.
    * ``ConditionBandGate`` can only produce as many distinct weight patterns
      as there are conditions, and the pattern for a condition is shared by
      every image with that condition.

    That is exactly what makes the random-condition control meaningful: if
    replacing the predicted condition with a random one does **not** hurt,
    the condition adds nothing and must not be claimed.

    Args:
        channels (int): number of input channels.
        num_conditions (int): how many conditions (scene types) to cache.
        embed_dim (int): dimension of the cached embeddings.
    """

    def __init__(self, channels: int, num_conditions: int = 8, embed_dim: int = 128):
        super().__init__()
        self.channels = channels
        self.num_conditions = num_conditions
        self.embed_dim = embed_dim

        # The tiny condition classifier.
        self.classifier = nn.Sequential(
            nn.Linear(channels, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, num_conditions),
        )
        # The cached embeddings, one per condition.  Learned, not computed.
        self.embeddings = nn.Parameter(torch.randn(num_conditions, embed_dim) * 0.02)
        # Band weights are read out of the selected embedding.
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 4 * channels),
        )
        # Zero-init so the gate starts as the identity.
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

        self.mode = "predicted"  # "predicted" | "random"

    # ------------------------------------------------------------------ #
    def _logits(self, desc: torch.Tensor) -> torch.Tensor:
        return self.classifier(desc)

    def select(self, desc: torch.Tensor) -> torch.Tensor:
        """Return the condition distribution per image (``[B, K]``).

        The selection is **soft** (a softmax over the cached conditions), not
        an ``argmax``.  An argmax would be non-differentiable, so the
        classifier would never receive a gradient and the condition
        assignment would stay at its random initialisation.  The soft form
        keeps the "select one of a few cached embeddings" semantics of the
        plan while remaining trainable.
        """
        logits = self._logits(desc)
        if self.mode == "random":
            # The required control: a random condition per image, one-hot.
            idx = torch.randint(0, self.num_conditions, (desc.shape[0],),
                                device=desc.device)
            # The one-hot has to carry the dtype of the CACHED EMBEDDINGS,
            # not a hard-coded float32.
            #
            # The bug this fixes: ``F.one_hot(...).float()`` produced a
            # float32 matrix while ``self.embeddings`` is a half tensor
            # under Ultralytics' AMP, so the matmul raised
            #
            #     RuntimeError: expected mat1 and mat2 to have the same
            #     dtype, but got: float != c10::Half
            #
            # and took down the ``haarpar_randcond`` runs at the first
            # validation pass - i.e. at the very first epoch.  The
            # RANDOM-CONTROL arm of the study could therefore never be
            # measured at all, and the failure happened on the arm whose
            # whole purpose is to be compared against the real condition
            # gate.  It was invisible until the arm was actually run.
            #
            # The dtype is taken from the embeddings, so the control works
            # in fp32 and in AMP without a special case.
            return F.one_hot(idx, self.num_conditions).to(self.embeddings.dtype)
        return F.softmax(logits, dim=1)

    def gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the gate weights for an input feature map (``[B, 4, C]``)."""
        desc = F.adaptive_avg_pool2d(x, 1).flatten(1)
        probs = self.select(desc)
        # The matmul needs both sides in the same dtype.  ``probs`` comes
        # from the softmax (or the one-hot of the random control) and
        # ``self.embeddings`` is a model parameter, which can be fp32 or
        # fp16 depending on whether the module is running under AMP or
        # has been cast for a half-precision validation pass.  The
        # embeddings' own dtype is the reference, so the product is
        # well-typed in every mode.
        probs = probs.to(self.embeddings.dtype)
        emb = probs @ self.embeddings              # [B, embed_dim]
        return 1.0 + torch.tanh(self.proj(emb)).reshape(-1, 4, self.channels)

    def apply_to(self, bands):
        raise NotImplementedError  # needs the input map, use gate_weights() below


class HaarBranch(nn.Module):
    """The Haar branch of :class:`ParallelHaarDown`, on its own.

    Takes the four Haar bands of the input, gates them, reduces them with
    a 1x1 convolution and normalises them.  The output is scaled by a
    scalar ``alpha`` that starts at exactly 0, so the branch contributes
    nothing at initialisation and can only ever add a gain.
    """

    def __init__(self, c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.gate_type = gate
        self.reduce = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

        if gate == "static":
            self.gate = StaticBandGate(c1)
        elif gate == "image":
            self.gate = ImageBandGate(c1)
        elif gate in ("condition", "randcond"):
            self.gate = ConditionBandGate(c1)
            if gate == "randcond":
                self.gate.mode = "random"
        else:
            self.gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bands = list(haar_decompose(x))
        if self.gate is not None:
            if self.gate_type == "static":
                bands = self.gate.apply_to(bands)
            else:
                w = self.gate.gate_weights(x)
                bands = [b * w[:, i].reshape(x.shape[0], self.c1, 1, 1)
                         for i, b in enumerate(bands)]
        out = torch.cat(bands, dim=1)
        return self.act(self.bn(self.reduce(out)))


class ParallelHaarDown(nn.Module):
    """The strided convolution KEPT, plus a zero-initialised Haar branch.

    ``out = act(bn(conv(x))) + alpha * haar_branch(x)``

    with ``alpha`` starting at exactly 0.  The model therefore starts
    *identically* to the stock model and can only learn a gain: it can
    never be worse than the baseline at initialisation, and the
    pretrained convolution is never discarded.

    Why this exists
    ---------------
        The replacing construction (:class:`HaarDown`) discards the
        pretrained convolution and tries to recover its behaviour with a
        least-squares fit of a 1x1 reduction over the Haar bands.  That
        fit is poor in two independent ways:

        1. It is fitted against ``torch.randn`` - random Gaussian noise -
           while the real bands have wildly different scales (the
           approximation band is ~25x larger than the diagonal band on
           real images).  The fit is therefore optimised for the wrong
           input distribution.
        2. A 3x3 stride-2 convolution sees a window that straddles the
           2x2 Haar block boundaries, so it is not exactly representable
           as a 1x1 map over the bands at all.

        Measured at initialisation, the replacing construction has a
        76 % relative L2 error at the P2/4 layer, and the downstream
        batch norms - whose running statistics were calibrated on the
        CONVOLUTION's output - then see a shifted distribution.

        Keeping the convolution and adding the Haar branch as a
        zero-initialised residual removes both problems at once: the
        question it answers becomes "can the Haar branch learn something
        useful", not "can the network recover from a bad initialisation".
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, act: nn.Module,
                 c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.conv_path = nn.Sequential(conv, bn, act)
        self.branch = HaarBranch(c1, c2, gate=gate)
        # Starts at exactly zero: the branch contributes nothing until
        # training gives it a reason to.
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_path(x) + self.alpha * self.branch(x)


class HaarDown(nn.Module):
    """Haar downsampling in place of a strided convolution.

    Replaces ``Conv(c1, c2, k=3, s=2)``: the input is split into its four
    Haar bands (each at half resolution), the bands are optionally gated, and
    a 1x1 convolution reduces the ``4 * c1`` band channels back to ``c2``.

    The output shape is identical to the strided convolution it replaces
    (``ceil(H/2) x ceil(W/2)``), so the surrounding network and the
    pretrained weights are unaffected.

    Args:
        c1 (int): input channels.
        c2 (int): output channels.
        gate (str): ``"none"``, ``"static"``, ``"image"`` or ``"condition"``.
    """

    def __init__(self, c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.gate_type = gate
        self.reduce = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

        if gate == "static":
            self.gate = StaticBandGate(c1)
        elif gate == "image":
            self.gate = ImageBandGate(c1)
        elif gate in ("condition", "randcond"):
            self.gate = ConditionBandGate(c1)
            if gate == "randcond":
                # The required control for any language/condition claim.
                self.gate.mode = "random"
        else:
            self.gate = None

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bands = list(haar_decompose(x))
        if self.gate is not None:
            if self.gate_type == "static":
                bands = self.gate.apply_to(bands)
            else:
                w = self.gate.gate_weights(x)
                bands = [b * w[:, i].reshape(x.shape[0], self.c1, 1, 1)
                         for i, b in enumerate(bands)]
        out = torch.cat(bands, dim=1)
        return self.act(self.bn(self.reduce(out)))

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def init_from_conv(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None) -> None:
        """Initialise this module so that it starts close to a strided conv.

        A 3x3 stride-2 convolution sees a 3x3 window, which straddles the
        2x2 block boundaries of the Haar bands, so it cannot be reproduced
        exactly. We therefore fit the 1x1 reduction by least squares against
        the pretrained convolution, which is the closest representable linear
        map, and copy the batch-norm statistics.

        Args:
            conv (nn.Conv2d): the pretrained strided convolution to mimic.
            bn (nn.BatchNorm2d | None): the batch norm that followed it.
        """
        device = conv.weight.device
        c1, c2 = conv.in_channels, conv.out_channels
        assert (c1, c2) == (self.c1, self.c2), "channel mismatch"

        x = torch.randn(32, c1, 16, 16, device=device, dtype=torch.float32)
        target = F.conv2d(x, conv.weight, conv.bias, stride=conv.stride,
                          padding=conv.padding)
        feats = torch.cat(haar_decompose(x), dim=1)
        a = feats.permute(0, 2, 3, 1).reshape(-1, 4 * c1)
        b = target.permute(0, 2, 3, 1).reshape(-1, c2)
        w = torch.linalg.lstsq(a, b).solution  # [4*c1, c2]
        self.reduce.weight.copy_(w.t().reshape(c2, 4 * c1, 1, 1))

        if bn is not None:
            self.bn.weight.copy_(bn.weight)
            self.bn.bias.copy_(bn.bias)
            self.bn.running_mean.copy_(bn.running_mean)
            self.bn.running_var.copy_(bn.running_var)
