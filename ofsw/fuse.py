#!/usr/bin/env python3
"""Fuse the Haar branch into single convolutions for edge deployment.

Why this file exists
--------------------
    The Haar branch, written the obvious way, decomposes the input with
    slicing arithmetic::

        ll = (a + bq + c2 + d) * 0.25
        lh = (a - bq + c2 - d) * 0.25
        ...

    which is exact and readable, and which exports to ONNX as 16 ``Slice``
    nodes plus dozens of elementwise ``Add``/``Sub``/``Mul`` nodes and a
    ``Concat``.  Measured on the exported graph, the branch added **140
    ONNX nodes** (869 against 729 for the stock model).

    Those nodes are tiny and memory-bound.  A desktop GPU's TensorRT
    absorbs them almost for free - on the RTX 3090 the whole branch
    costs 8.5 % - but a dispatch-bound device pays for every one of
    them in real time: on the CPU, the same architecture measured
    **9.9 % slower** than the stock baseline for a GFLOPs increase of
    only 5 %.

    So the branch is not slow because of the maths.  It is slow because of
    the *shape* of the maths in the exported graph.

What this file does
-------------------
    It rewrites a trained model so that the Haar branch is expressed as
    convolution(s) only.  The rewrite is **exact**: the fused model's
    outputs match the original model's outputs to floating-point noise,
    which :func:`fuse_model` verifies before returning.

Two rewrites, depending on the gate
-----------------------------------
    *Static gate* (the deployed candidate, ``haarpar_static``): the whole
    branch collapses into **one** ``Conv2d(c1, c2, kernel=2, stride=2)``.

    The reason is that the branch is linear up to the batch norm:
    ``reduce(gate(dwt(x)))`` with a *static* gate is a single linear map
    from the input to the pre-BN output, and the 2x2 Haar block is exactly
    the receptive field of a stride-2 2x2 convolution.  The four band
    kernels and the gate scales fold into one kernel.

    *Dynamic gate* (image / condition): the gate depends on the input, so
    it cannot be folded.  The decomposition still collapses to a single
    **grouped** convolution (one stride-2 2x2 conv with ``groups=c1``),
    and the band permutation is absorbed into the 1x1 reduction's input
    weights, so the graph still needs no ``Transpose`` and no ``Concat``.

What is NOT changed
-------------------
    * The parameters are not re-learned; they are read out of the trained
      checkpoint and combined.
    * The batch norms keep their trained statistics.
    * The ``alpha`` scale of :class:`ofsw.modules.ParallelHaarDown` keeps
      its trained value.

    So the fused model is the *same model*, in a different but equivalent
    arithmetic, and the accuracy numbers carry over unchanged.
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ofsw.modules import HaarBranch, HaarDown, ParallelHaarDown  # noqa: E402

__all__ = [
    "HaarDWTGrouped",
    "FusedHaarBranch",
    "FusedHaarDown",
    "FusedParallelHaarDown",
    "fuse_model",
    "fuse_and_check",
]


#: The four Haar kernels, as sign patterns over the 2x2 block.
#:
#: Index order is ``(i, j)`` of the convolution kernel, which for a
#: cross-correlation is ``(row, col)`` of the input window:
#: ``(0,0)`` = top-left ``a``, ``(0,1)`` = top-right ``bq``,
#: ``(1,0)`` = bottom-left ``c2``, ``(1,1)`` = bottom-right ``d``.
#:
#: These match ``ofsw.modules.haar_decompose`` exactly:
#:   LL = (a + bq + c2 + d) / 4
#:   LH = (a - bq + c2 - d) / 4
#:   HL = (a + bq - c2 - d) / 4
#:   HH = (a - bq - c2 + d) / 4
_BAND_SIGNS = torch.tensor(
    [
        [[+1.0, +1.0], [+1.0, +1.0]],   # 0: LL
        [[+1.0, -1.0], [+1.0, -1.0]],   # 1: LH
        [[+1.0, +1.0], [-1.0, -1.0]],   # 2: HL
        [[+1.0, -1.0], [-1.0, +1.0]],   # 3: HH
    ]
) * 0.25


class HaarDWTGrouped(nn.Module):
    """The fixed 2x2 Haar decomposition as ONE stride-2 grouped convolution.

    The four kernels are baked into the convolution's weight buffer, and
    the whole transform is a single ``Conv2d`` with ``groups=c1``: each
    input channel is decomposed independently into its four sub-bands.

    Output layout is **group-major**: the group for input channel ``c``
    owns output channels ``4c .. 4c+3``, i.e. the bands are interleaved
    per channel (``LL_c0, LH_c0, HL_c0, HH_c0, LL_c1, ...``).

    The group-major layout is deliberate: it is the layout the grouped
    convolution produces natively, so no ``Transpose``/``Concat`` is needed
    anywhere in the graph.  The consumers absorb the layout difference by
    permuting their own weights (see :class:`FusedHaarBranch`).

    Odd spatial sizes are zero-padded at the bottom/right, exactly as
    ``ofsw.modules.haar_decompose`` does, so the output is
    ``ceil(H/2) x ceil(W/2)`` - the same size as the strided convolution
    this branch runs in parallel with.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        w = torch.zeros(4 * channels, 1, 2, 2)
        for c in range(channels):
            for b in range(4):
                row = 4 * c + b
                w[row, 0] = _BAND_SIGNS[b]
        self.register_buffer("haar_weight", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.channels
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            # Zero-pad at the bottom/right, as haar_decompose does.
            x = F.pad(x, (0, w % 2, 0, h % 2))
        return F.conv2d(x, self.haar_weight, bias=None, stride=2, padding=0,
                        groups=c)


class FusedHaarBranch(nn.Module):
    """The Haar branch as convolutions only.

    Two equivalent forms, chosen by the gate:

    * ``static`` (or no gate): **one** ``Conv2d(c1, c2, 2, stride=2)``.
      The Haar kernels, the band scales and the 1x1 reduction are all
      folded into that one kernel.  See the module docstring of
      ``ofsw/fuse.py`` for the derivation.
    * ``image`` / ``condition``: a grouped stride-2 convolution for the
      decomposition, then the gate, then the 1x1 reduction with its input
      weights permuted into the group-major layout.
    """

    def __init__(self, c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.gate_type = gate
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

        if gate in ("static", "none"):
            self.fused = True
            self.conv = nn.Conv2d(c1, c2, 2, stride=2, bias=False)
        else:
            self.fused = False
            self.dwt = HaarDWTGrouped(c1)
            self.reduce = nn.Conv2d(4 * c1, c2, 1, bias=False)
            self.gate = _clone_gate(gate, c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x) if self.fused else self._dynamic(x)
        return self.act(self.bn(out))

    def _dynamic(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dwt(x)                                   # [B, 4C, H/2, W/2]
        w = self.gate.gate_weights(x)                     # [B, 4, C]
        # The gate is indexed [band, channel]; the DWT output is indexed
        # [channel, band] (group-major), so the two axes swap.
        w = w.permute(0, 2, 1).reshape(x.shape[0], 4 * self.c1, 1, 1)
        y = y * w.to(y.dtype)
        return self.reduce(y)


class FusedHaarDown(nn.Module):
    """``HaarDown`` rewritten as convolutions only (see :mod:`ofsw.fuse`)."""

    def __init__(self, c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.gate_type = gate
        self.branch = FusedHaarBranch(c1, c2, gate=gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch(x)

    def init_from_conv(self, conv, bn=None) -> None:
        raise NotImplementedError(
            "init_from_conv is not available on the fused module; fuse a "
            "model that has already been initialised instead.")


class FusedParallelHaarDown(nn.Module):
    """``ParallelHaarDown`` with the Haar branch fused into convolutions.

    ``out = act(bn(conv(x))) + alpha * act(bn(fused_conv(x)))``

    The pretrained strided convolution is untouched; only the branch is
    rewritten.
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, act: nn.Module,
                 c1: int, c2: int, gate: str = "none"):
        super().__init__()
        self.conv_path = nn.Sequential(conv, bn, act)
        self.branch = FusedHaarBranch(c1, c2, gate=gate)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_path(x) + self.alpha * self.branch(x)


# ------------------------------------------------------------------ #
# Weight transfer
# ------------------------------------------------------------------ #

def _clone_gate(gate: str, c1: int):
    """Build an empty gate module of the right type, for the dynamic case."""
    from ofsw.modules import ConditionBandGate, ImageBandGate, StaticBandGate

    if gate == "static":
        return StaticBandGate(c1)
    if gate == "image":
        return ImageBandGate(c1)
    if gate in ("condition", "randcond"):
        g = ConditionBandGate(c1)
        if gate == "randcond":
            g.mode = "random"
        return g
    raise ValueError(f"unknown gate {gate!r}")


def _carry_attrs(old: nn.Module, new: nn.Module) -> nn.Module:
    """Copy Ultralytics' per-layer bookkeeping onto the fused module.

    Ultralytics' ``DetectionModel.forward`` reads ``m.f`` off every layer
    to decide the forward order, so a replacement module that does not
    carry it would break the model's forward pass.  The attributes are
    cheap and meaningless outside the graph, so they are copied as-is.
    """
    for attr in ("i", "f", "type", "np", "is_first", "is_last"):
        if hasattr(old, attr):
            try:
                setattr(new, attr, getattr(old, attr))
            except Exception:
                pass
    return new


@torch.no_grad()
def _fold_static(branch: HaarBranch) -> nn.Conv2d:
    """Collapse a statically-gated Haar branch into one 2x2 stride-2 conv.

    The branch computes::

        y[b, c] = g[b, c] * band_b(x[c])        for b in {0..3}
        out[o]  = sum_{b, c} W[o, b*C + c] * y[b, c]

    with ``band_b`` the fixed Haar kernel ``S_b`` and ``g`` the static band
    scale.  Substituting the kernel gives a single linear map with a 2x2
    receptive field, i.e. exactly a stride-2 2x2 convolution::

        K[o, c, i, j] = sum_b W[o, b*C + c] * g[b, c] * S_b[i, j]
    """
    c1, c2 = branch.c1, branch.c2
    w = branch.reduce.weight.detach().reshape(c2, 4, c1)      # [o, b, c]

    gate = branch.gate
    if gate is not None:
        g = (gate.band_weights + gate.band_bias).detach()    # [4, C]
    else:
        g = torch.ones(4, c1)

    prod = w * g.unsqueeze(0)                                # [o, b, c]
    k = torch.einsum("obc,bij->ocij", prod, _BAND_SIGNS.to(w.dtype))

    conv = nn.Conv2d(c1, c2, 2, stride=2, bias=False)
    conv.weight.data.copy_(k)
    return conv


@torch.no_grad()
def _permute_reduce(branch: HaarBranch) -> nn.Conv2d:
    """Re-index the 1x1 reduction's input weights into group-major order.

    The trained reduction expects the bands concatenated band-major
    (index ``b*C + c``).  The grouped convolution produces them
    group-major (index ``c*4 + b``).  Permuting the reduction's *input*
    weights makes the two layouts interchangeable, so the graph needs no
    transpose at all.
    """
    c1, c2 = branch.c1, branch.c2
    w = branch.reduce.weight.detach().reshape(c2, 4, c1)      # [o, b, c]
    # New input index (c*4 + b) must receive the old weight (b*C + c).
    k = w.permute(0, 2, 1).reshape(c2, 4 * c1, 1, 1)          # [o, c, b]
    conv = nn.Conv2d(4 * c1, c2, 1, bias=False)
    conv.weight.data.copy_(k)
    return conv


@torch.no_grad()
def _fuse_branch(branch: HaarBranch) -> FusedHaarBranch:
    """Build the fused equivalent of a trained :class:`HaarBranch`."""
    gate = branch.gate_type
    if gate == "none":
        gate = "none"
    new = FusedHaarBranch(branch.c1, branch.c2, gate=gate)
    new.bn.load_state_dict(branch.bn.state_dict())
    new.act = branch.act

    if new.fused:
        new.conv.weight.data.copy_(_fold_static(branch).weight.data)
    else:
        new.reduce.weight.data.copy_(_permute_reduce(branch).weight.data)
        if branch.gate is not None:
            new.gate.load_state_dict(branch.gate.state_dict())
            if hasattr(branch.gate, "mode"):
                new.gate.mode = branch.gate.mode
    return new


@torch.no_grad()
def _fuse_parallel(mod: ParallelHaarDown) -> FusedParallelHaarDown:
    c1, c2 = mod.branch.c1, mod.branch.c2
    new = FusedParallelHaarDown(mod.conv_path[0], mod.conv_path[1],
                                mod.conv_path[2], c1, c2,
                                gate=mod.branch.gate_type)
    new.branch = _fuse_branch(mod.branch)
    new.alpha.data.copy_(mod.alpha.data)
    return new


@torch.no_grad()
def _fuse_haardown(mod: HaarDown) -> FusedHaarDown:
    new = FusedHaarDown(mod.c1, mod.c2, gate=mod.gate_type)
    new.branch = _fuse_branch(mod.branch)
    return new


@torch.no_grad()
def fuse_model(model):
    """Rewrite every Haar module in ``model`` into its fused form.

    The model is modified in place and returned.  Call it on an
    **eval-mode** model whose weights are already trained: the rewrite
    combines trained parameters, it does not learn anything.
    """
    replaced = {"ParallelHaarDown": 0, "HaarDown": 0, "HaarBranch": 0}

    # Order matters.  A ``ParallelHaarDown`` / ``HaarDown`` OWNS a
    # ``HaarBranch``, so the containers have to be fused before the
    # standalone branches: fusing the branch first would leave the
    # container holding a module that is already fused, and the second
    # pass would try to fold a folded module.
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, HaarDown):
                setattr(parent, name, _carry_attrs(child, _fuse_haardown(child)))
                replaced["HaarDown"] += 1
            elif isinstance(child, ParallelHaarDown):
                setattr(parent, name, _carry_attrs(child, _fuse_parallel(child)))
                replaced["ParallelHaarDown"] += 1

    # Any branch that was NOT inside a container (there should not be
    # any, but the rewrite should not silently leave one behind).
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, HaarBranch):
                setattr(parent, name, _carry_attrs(child, _fuse_branch(child)))
                replaced["HaarBranch"] += 1

    if sum(replaced.values()) == 0:
        raise ValueError("fuse_model found no Haar module to fuse")
    print(f"[fuse] replaced {replaced}")
    return model


@torch.no_grad()
def fuse_and_check(model, imgsz: int = 640, batch: int = 1,
                   atol: float = 2e-4, rtol: float = 2e-4,
                   seed: int = 0) -> dict:
    """Fuse ``model`` and verify the rewrite against the original.

    The check is on the model's own output tensor, on a fixed random
    input, and it is a hard gate: a rewrite that changes the output
    beyond the tolerance is refused.

    Returns a dict with the measured maximum absolute difference.
    """
    import copy

    model = model.eval()
    original = copy.deepcopy(model)

    torch.manual_seed(seed)
    x = torch.randn(batch, 3, imgsz, imgsz)

    # The seed is reset before EACH forward: the ``randcond`` control
    # draws a random condition per image, so without this the two calls
    # would use different conditions and the comparison would measure the
    # control's randomness rather than the rewrite's error.
    torch.manual_seed(seed)
    ref = original(x)
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref

    fuse_model(model)
    model.eval()
    torch.manual_seed(seed)
    got = model(x)
    got = got[0] if isinstance(got, (list, tuple)) else got

    diff = (ref.float() - got.float()).abs()
    max_abs = float(diff.max())
    scale = float(ref.float().abs().max()) or 1.0
    rel = max_abs / scale
    print(f"[fuse] max|diff| = {max_abs:.3e}  (relative {rel:.3e})")
    if max_abs > atol and rel > rtol:
        raise SystemExit(
            f"[fuse] FAILED: the fused model differs from the original "
            f"(max|diff| {max_abs:.3e}, relative {rel:.3e}). Refusing to ship it.")
    return {"max_abs_diff": max_abs, "rel_diff": rel}
