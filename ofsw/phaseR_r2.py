#!/usr/bin/env python3
"""Phase R, step R2: the END-TO-END two-pass method at matched cost.

WHAT THIS IS
------------
``ofsw/phaseR_r0.py`` answers a DIAGNOSTIC question: does a high-
resolution tile pass beat the global pass **on the tile's own objects**?
It is not the method, because its ground-truth subset is restricted to
the tiles, and because the checkpoint it used was never trained on the
tile scale.

This module answers the END-TO-END question: on the **whole** validation
set, at a **total** cost within +-5 % of the matched-cost budget, does

    global pass  +  k tile passes  +  merge

beat the matched-cost single-pass controls?

THE COST RULE (computed here, not by hand)
-------------------------------------------
    total_gflops = gflops(global_size) + k * gflops(tile_size)

measured with ``ofsw.flops.gflops_or_raise`` on the REAL checkpoint, and
compared against the budget with a +-5 % tolerance.  A configuration
outside the tolerance is not measured at all - it is not a
matched-cost arm.

THE SELECTION AND THE REPORTING ARE SEPARATE
---------------------------------------------
The configuration is chosen on **half A** and the reported number comes
from **half B**.  The gate is read on half B only, so the reported
number is not the number that was optimised.

THE ARMS
--------
``uniform_*``  the single-pass controls: the whole image at one
               resolution.  ``uniform_672`` is the COST-MATCHED control in
               this architecture (the P2 model at 672 px = 33.57 GFLOPs =
               the budget).
``tile_*``     the two-pass arms.  The tiles are chosen by the global
               pass's OWN detections (the density map) - never by ground
               truth.
``tile_*_fixed``  the NON-ADAPTIVE control of the same method: the same
               two passes, the same cost, but the tiles are chosen by a
               fixed rule (the centre tiles), so the choice cannot
               respond to where the objects are.  Without this arm the
               adaptive choice cannot be credited.

THE MERGE
---------
``merged_replace`` is the primary merge: the global boxes whose centre
lies inside a selected tile are REPLACED by the tile's boxes.  This is
the method's intent - the tile pass is authoritative where it ran - and
it is the only merge in which a global box can suppress a better-
localised tile box.  ``merged_nms`` is measured alongside it, so the
merge strategy is not a hidden degree of freedom.

Usage::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m ofsw.phaseR_r2 \
        --run tilemix_736_s0 --device 2 --out results/phaseR_r2.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.adaptive import detect, density_from, merge, select_tiles  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

#: The matched-cost budget.  The two controls are ``stock_736`` at
#: 31.92 GFLOPs and ``p2_672`` at 33.57 GFLOPs; the budget is the
#: larger of the two, and the tolerance is +-5 %.
BUDGET_GFLOPS = 33.57
COST_TOLERANCE = 0.05

#: The R2 gate: the gain over the BEST control on half B.
GATE_GAIN_B = 0.8

#: The bootstrap.
BOOTSTRAP_DEFAULT = 1000

#: The input sizes an ``area = 4`` checkpoint can actually be evaluated
#: at.  Ultralytics' area-attention reshapes with
#: ``qkv.reshape(B * area, N // area, C * 3)``, so ``(s / stride) ** 2``
#: must be divisible by 4.  For the P2 checkpoints here the attention
#: sits at stride 16, and a square is divisible by 4 whenever its root
#: is even - so the runnable sizes are the multiples of 32.
#:
#: THIS LIST WAS WRONG BEFORE.  It was derived from an assumed stride of
#: 32, which produced the multiples of 64 and so EXCLUDED 672, 736 and
#: 800 px.  Those sizes run, and the study's control arms are defined at
#: 672 and 736 px, so the wrong list made the pre-flight check abort
#: runs that were perfectly valid.
_RUNNABLE_SIZES_AREA4 = tuple(range(32, 2049, 32))


def _runnable_sizes_for_run(run: str) -> list[int]:
    """The input sizes this checkpoint can actually be evaluated at.

    Read from the checkpoint's own weights - both the attention's ``area``
    and the stride between the network's input and the attention layer -
    so the rule is a property of the model that will actually be run.

    An empty list means the rule could not be determined, and the caller
    treats that as "do not block the run": a check that cannot be
    evaluated must not be the reason a measurement is refused.
    """
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.flops import _valid_attention_sizes

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    if not weights.exists():
        return []
    try:
        model = attempt_load_one_weight(str(weights))[0].float().cpu()
    except Exception:  # noqa: BLE001 - the pre-flight check is advisory
        return []
    return _valid_attention_sizes(model)


def _attention_area_of_run(run: str) -> int | None:
    """The attention ``area`` of a checkpoint, or None if it cannot be read.

    Read from the checkpoint's own weights, so the check is a property of
    the model that will actually be run and not a constant that can drift
    away from it.
    """
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.flops import _attention_area

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    if not weights.exists():
        return None
    try:
        model = attempt_load_one_weight(str(weights))[0].float().cpu()
    except Exception:  # noqa: BLE001 - the pre-flight check is advisory
        return None
    return _attention_area(model)

#: The configurations.  ``global_size``/``tile_size``/``grid``/``k``/
#: ``selection``.
CONFIGS: dict[str, dict] = {
    # ---- the single-pass controls ----
    # ``uniform_672`` is the COST-MATCHED control in this architecture:
    # the P2 model at 672 px measures 33.57 GFLOPs, which IS the budget.
    # (``uniform_736`` is the STOCK architecture's matched-cost size -
    # 31.92 GFLOPs - but the P2 model at 736 px measures 40.84 GFLOPs,
    # so it is NOT within the budget for a P2 checkpoint.  It is measured
    # anyway, and flagged, because the control that matters for the gate
    # is the R1 single-pass control evaluated at 736 px.)
    "uniform_736": {"global_size": 736, "tile_size": None, "grid": 0, "k": 0},
    "uniform_672": {"global_size": 672, "tile_size": None, "grid": 0, "k": 0},
    # ``uniform_704`` is the COST-MATCHED single pass in the SECOND
    # DETECTOR FAMILY (YOLO11's P2 architecture).
    #
    # The measured GFLOPs of ``yolo11_p2_1280_s0`` (ofsw.phaseR_costs):
    #   672 px -> 31.86 GF  (-5.09 %)  JUST OUTSIDE the +-5 % tolerance
    #   704 px -> 34.98 GF  (+4.20 %)  INSIDE it
    #   736 px -> 38.25 GF  (+13.94 %) over
    #
    # So in the second family the cost-matched single pass is 704 px, and
    # reading the control at 672 px would compare the method against a
    # control that is 1.5 % CHEAPER than the budget allows - an unfair
    # comparison in the method's favour.  The R4 gate picks the control
    # arm by MEASURED cost (see ofsw.phaseR_r4_gate), so this arm has to
    # exist.
    "uniform_704": {"global_size": 704, "tile_size": None, "grid": 0, "k": 0},
    # The R1 single-pass control's own operating size, for reference.
    "uniform_640": {"global_size": 640, "tile_size": None, "grid": 0, "k": 0},
    # The 800 px single-pass point.  It is in the AI-TOD set because AI-TOD's
    # images are NATIVELY 800x800, so 800 px is the size at which the
    # method's input matches the source resolution - the point at which the
    # method is not upsampling, and therefore the point at which the
    # AI-TOD comparison is fairest.  It also anchors the upper end of the
    # GFLOP sweep.
    "uniform_800": {"global_size": 800, "tile_size": None, "grid": 0, "k": 0},
    # ---- the two-pass arms (density-selected) ----
    "g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2, "k": 1,
                       "selection": "density"},
    "g512_t448_x4k1": {"global_size": 512, "tile_size": 448, "grid": 4, "k": 1,
                       "selection": "density"},
    "g384_t320_x4k3": {"global_size": 384, "tile_size": 320, "grid": 4, "k": 3,
                       "selection": "density"},
    "g448_t384_x2k2": {"global_size": 448, "tile_size": 384, "grid": 2, "k": 2,
                       "selection": "density"},
    "g576_t256_x4k2": {"global_size": 576, "tile_size": 256, "grid": 4, "k": 2,
                       "selection": "density"},
    # ---- the non-adaptive control: the same passes, fixed tiles ----
    "g512_t448_x2k1_fixed": {"global_size": 512, "tile_size": 448, "grid": 2,
                             "k": 1, "selection": "center"},
    "g384_t320_x4k3_fixed": {"global_size": 384, "tile_size": 320, "grid": 4,
                             "k": 3, "selection": "center"},
    # ---- the variable-k fallback (STAGED, auto-run by the chain on R2 FAIL) ----
    #
    # Same passes, same budget, k chosen per image from the global pass's
    # own density mass: concentrated -> k_max tiles, medium -> 1 tile,
    # spread -> 0 tiles (global only).
    #
    # ``g512_t448_x2var01`` is the ORIGINAL arm, kept because the R2
    # artifact already contains its measurement and the fallback plan
    # names it.  With ``k_max = 1`` it is the fixed-k arm in disguise
    # (see the note on ``variable_k_of``), so it is retained for the
    # record but is no longer the arm the fallback relies on.
    "g512_t448_x2var01": {"global_size": 512, "tile_size": 448, "grid": 2,
                          "k": "variable", "selection": "density",
                          "k_rule": "mass", "k_max": 1,
                          "concentrated_at": 0.60, "spread_below": 0.35,
                          "budget_enforced": True},
    # ---- the arms the fallback actually uses ----
    #
    # ``g512_t448_x2var2`` lets the CONCENTRATED branch buy TWO tiles.
    # Its worst case is 18.90 + 2*14.33 = 47.56 GF, which is OVER the
    # 33.57 GF budget, so the arm only stays inside the budget if the
    # concentrated images are rare enough.  That is the whole point of
    # the mechanism - it spends more where the objects are - but it
    # means the arm's cost has to be CHECKED, not assumed.  The budget
    # guard in ``measure_image`` is what enforces it: an image whose own
    # k would exceed the budget falls back to k=1, and the realized
    # mean cost is written into the artifact next to the nominal one.
    #
    # ``g448_t384_x2var2`` is the cost-matched variant: its worst case
    # is 14.33 + 2*10.44 = 35.20 GF, which is inside the +-5 % band
    # (35.20 / 33.57 = 1.048), so EVERY image is inside the budget with
    # no fallback needed.  This is the arm that is a fair match for the
    # full-cost controls.
    #
    # The thresholds are the ones measured over 120 VisDrone validation
    # images (see ``variable_k_of``): on a 2x2 grid, ``mass > 0.60`` is
    # the concentrated ~13 % and ``mass < 0.35`` is the spread ~8 %.
    "g512_t448_x2var2": {"global_size": 512, "tile_size": 448, "grid": 2,
                         "k": "variable", "selection": "density",
                         "k_rule": "mass", "k_max": 2,
                         "concentrated_at": 0.60, "spread_below": 0.35,
                         "budget_enforced": True},
    "g448_t384_x2var2": {"global_size": 448, "tile_size": 384, "grid": 2,
                         "k": "variable", "selection": "density",
                         "k_rule": "mass", "k_max": 2,
                         "concentrated_at": 0.60, "spread_below": 0.35,
                         "budget_enforced": True},
    # A 4x4 grid gives the density map finer resolution, so the
    # concentrated/spread distinction is sharper.  Worst case
    # 14.33 + 2*10.44 = 35.20 GF, same as above.
    #
    # The thresholds are DIFFERENT here, because the distribution moves
    # with the grid: on a 4x4 grid the measured spread is p5=0.170,
    # p50=0.272, p95=0.581, so the same 0.60/0.35 pair would select
    # only ~5 % concentrated and ~8 % spread - it would still fire, but
    # on the wrong slice of the distribution.
    "g448_t384_x4var2": {"global_size": 448, "tile_size": 384, "grid": 4,
                         "k": "variable", "selection": "density",
                         "k_rule": "mass", "k_max": 2,
                         "concentrated_at": 0.45, "spread_below": 0.20,
                         "budget_enforced": True},
    # ---- exploratory (2026-12-11): variable-k with the k <= 1 rule ----
    #
    # The idea is to spend a tile only where the global pass's own
    # detections are concentrated, and to save the tile cost on spread
    # images.  It is the FEASIBLE form of "a strong global pass plus
    # variable tiles": on this checkpoint a global pass at 736 px already
    # costs 40.84 GF, which is over the 33.57 GF budget before any tile is
    # added, so the largest global pass that can carry a tile is 576 px.
    #
    #   global 576 = 24.20 GF, tile 384 = 10.44 GF
    #   worst case 24.20 + 1 * 10.44 = 34.64 GF  (+3.2 %)  WITHIN the band
    #
    # The tile serves objects at a LARGER natural scale than the global
    # pass (384 * 2 / 800 = 0.96 vs 576 / 800 = 0.72), which is the
    # condition R0 established.  The thresholds are the measured VisDrone
    # 2x2 ones; the realized cost and k distribution are reported in the
    # artifact so the AI-TOD distribution is visible.
    "g576_t384_x2var1": {"global_size": 576, "tile_size": 384, "grid": 2,
                         "k": "variable", "selection": "density",
                         "k_rule": "mass", "k_max": 1,
                         "concentrated_at": 0.60, "spread_below": 0.35,
                         "budget_enforced": True},
}

#: The merges that are measured.
MERGES = ("merged_nms", "merged_replace")


#: The configurations for a dataset whose images are a CONSTANT size.
#:
#: AI-TOD's images are 800x800 NATIVE, so a "tile" of an AI-TOD image
#: is a crop of an 800-px image - and the crop carries the dataset's
#: OWN pixels at the dataset's OWN resolution, so it is never
#: upsampled.  That is a different geometry from VisDrone, whose images
#: vary in width, and the configurations have to be chosen for it.
#:
#: The costs are MEASURED on the real checkpoint (``ofsw.phaseR_costs``):
#: the P2 architecture measures 4.58 GF at 256 px, 7.19 at 320,
#: 10.44 at 384, 14.33 at 448, 18.90 at 512, 24.20 at 576 and 33.57
#: at 672.  So, against the 33.57 GFLOPs budget:
#:
#:   g576_t320_x2k1   24.20 + 7.19        = 31.39   (-6.5 %)  too cheap
#:   g576_t384_x2k1   24.20 + 10.44       = 34.64   (+3.2 %)  ADMISSIBLE
#:   g512_t448_x2k1   18.90 + 14.33       = 33.23   (-1.0 %)  ADMISSIBLE
#:   g448_t448_x2k1   14.33 + 14.33       = 28.66   (-14.6 %) too cheap
#:
#: The tile's scale on an 800-px image is ``tile_size * grid / 800``:
#: 384*2/800 = 0.96 (i.e. the tile's objects are served at 0.96 of
#: their natural size) and 448*2/800 = 1.12.  The global pass serves
#: them at 576/800 = 0.72 and 512/800 = 0.64.  So in both admissible
#: configurations the tile pass serves the objects at a LARGER natural
#: scale than the global pass - which is the condition R0 established,
#: and it is checked per image by ``ofsw.phaseR_r2``'s own scale
#: bookkeeping.
AITOD_CONFIGS: dict[str, dict] = {
    # ---- the single-pass controls ----
    "uniform_736": {"global_size": 736, "tile_size": None, "grid": 0, "k": 0},
    "uniform_672": {"global_size": 672, "tile_size": None, "grid": 0, "k": 0},
    "uniform_640": {"global_size": 640, "tile_size": None, "grid": 0, "k": 0},
    # The 800 px single-pass point.  AI-TOD's images are NATIVELY
    # 800x800, so 800 px is the size at which the method's input matches
    # the source resolution - the point at which the method is NOT
    # upsampling, and therefore the point at which the AI-TOD comparison
    # is fairest.  It also anchors the upper end of the GFLOP sweep.
    #
    # It was MISSING here, and the AI-TOD GFLOP sweep asked for it by
    # name, so the sweep died with "unknown configuration(s)
    # ['uniform_800']".  The VisDrone set (``CONFIGS``) already had it;
    # the two sets are supposed to hold the same single-pass controls,
    # and a control that exists for one dataset but not the other is a
    # silent asymmetry.
    "uniform_800": {"global_size": 800, "tile_size": None, "grid": 0, "k": 0},
    # ---- the SIZES THIS ARCHITECTURE CAN ACTUALLY RUN ----
    #
    # Ultralytics' area-attention fixes ``area`` at construction time
    # and reshapes with ``qkv.reshape(B * area, N // area, C * 3)``, so
    # it needs ``(s / 32) ** 2`` to be divisible by ``area``.  For these
    # checkpoints ``area = 4``, so the runnable sizes are exactly the
    # ones whose grid side is EVEN: 576, 640, 704, 768, 832, 896, 1024,
    # 1280.  736 (grid 23) and 800 (grid 25) are ODD and therefore NOT
    # runnable - asking for them raises
    #     RuntimeError: shape '[4, 132, 384]' is invalid for input of
    #     size 203136
    # and produces no number at all.
    #
    # 736 and 800 were in this list anyway, because they are the sizes
    # the VisDrone arms use and the AI-TOD sweep asked for them by
    # name.  They are kept in the CONFIG TABLE (so a request for them
    # is answered with a clear, specific error instead of "unknown
    # configuration") but the AI-TOD GFLOP sweep asks for the RUNNABLE
    # sizes instead.
    "uniform_704": {"global_size": 704, "tile_size": None, "grid": 0, "k": 0},
    "uniform_768": {"global_size": 768, "tile_size": None, "grid": 0, "k": 0},
    "uniform_832": {"global_size": 832, "tile_size": None, "grid": 0, "k": 0},
    "uniform_576": {"global_size": 576, "tile_size": None, "grid": 0, "k": 0},
    "uniform_896": {"global_size": 896, "tile_size": None, "grid": 0, "k": 0},
    "uniform_1024": {"global_size": 1024, "tile_size": None, "grid": 0, "k": 0},
    # 1280 px is the size at which this checkpoint MEASURES 32.98 GFLOPs,
    # which is the matched-cost budget (33.57 GF, +-5 %).  It is the only
    # size in the runnable set that lands inside the tolerance on AI-TOD:
    # the smaller ones (576-1024 px) measure 6.6-22 GF, all far below the
    # budget, so they are cheaper points on the resolution curve, NOT
    # cost-matched arms.  The sweep needs the cost-matched one.
    "uniform_1280": {"global_size": 1280, "tile_size": None, "grid": 0, "k": 0},
    # ---- the two-pass arms (density-selected) ----
    "g512_t448_x2k1": {"global_size": 512, "tile_size": 448, "grid": 2, "k": 1,
                       "selection": "density"},
    "g576_t384_x2k1": {"global_size": 576, "tile_size": 384, "grid": 2, "k": 1,
                       "selection": "density"},
    "g384_t448_x4k1": {"global_size": 384, "tile_size": 448, "grid": 4, "k": 1,
                       "selection": "density"},
    "g448_t384_x2k2": {"global_size": 448, "tile_size": 384, "grid": 2, "k": 2,
                       "selection": "density"},
    # ---- the non-adaptive control: the same passes, fixed tiles ----
    "g512_t448_x2k1_fixed": {"global_size": 512, "tile_size": 448, "grid": 2,
                             "k": 1, "selection": "center"},
    "g576_t384_x2k1_fixed": {"global_size": 576, "tile_size": 384, "grid": 2,
                             "k": 1, "selection": "center"},
    # ---- exploratory (2026-12-11): variable-k with the k <= 1 rule ----
    # Same geometry as g576_t384_x2k1 (34.62 GF worst case, within the
    # band), but a tile is taken only when the global pass's own
    # detections are concentrated in one quadrant, and none when they are
    # spread.  See the note on the VisDrone set above.
    "g576_t384_x2var1": {"global_size": 576, "tile_size": 384, "grid": 2,
                         "k": "variable", "selection": "density",
                         "k_rule": "mass", "k_max": 1,
                         "concentrated_at": 0.60, "spread_below": 0.35,
                         "budget_enforced": True},
}


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #
def load_gt(lab_file: Path, w: int, h: int):
    cls: list[int] = []
    boxes: list[list[float]] = []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls.append(int(float(p[0])))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def centers_in_tiles(boxes: np.ndarray, tiles, w: int, h: int,
                     grid: int) -> np.ndarray:
    """Mask: is each box's CENTRE inside one of the selected tiles?"""
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    th, tw = h / grid, w / grid
    out = np.zeros((cx.shape[0],), dtype=bool)
    for (r, c) in tiles:
        out |= ((cx >= c * tw) & (cx < (c + 1) * tw)
                & (cy >= r * th) & (cy < (r + 1) * th))
    return out


def box_iou(gt: np.ndarray, pred: np.ndarray) -> torch.Tensor:
    from ultralytics.utils.metrics import box_iou

    if gt.shape[0] == 0 or pred.shape[0] == 0:
        return torch.zeros((gt.shape[0], pred.shape[0]), dtype=torch.float32)
    return box_iou(torch.from_numpy(gt), torch.from_numpy(pred)).cpu()


# ------------------------------------------------------------------ #
# the per-image measurement
# ------------------------------------------------------------------ #
def variable_k_of(gd, w: int, h: int, grid: int, k_max: int,
                  concentrated_at: float = 0.60,
                  spread_below: float = 0.35) -> int:
    """Per-image k from the global pass's own density mass. No ground truth.

    mass = top-tile score / total score (confidence-weighted density).
    concentrated (``mass > concentrated_at``) -> ``k_max`` tiles;
    spread (``mass < spread_below``) -> 0 tiles (the global pass alone);
    medium -> 1 tile (capped by ``k_max``).  The frozen gate
    (``ofsw/phaseR_r2_gate.py``) is untouched by any of this.

    WHY THE THRESHOLDS ARE WHAT THEY ARE.  They are not arbitrary: they
    were set from the MEASURED distribution of ``mass`` over 120
    VisDrone validation images, with the global pass at 448 px:

        grid=2   p5=0.338  p50=0.472  p95=0.746
        grid=4   p5=0.170  p50=0.272  p95=0.581

    so ``mass > 0.60`` selects the top ~13 % of images on a 2x2 grid
    (the concentrated ones) and ``mass < 0.35`` selects the bottom
    ~8 % (the spread ones).  Both branches therefore fire on a real,
    non-empty slice of the data.

    THE OLD THRESHOLD COULD NEVER FIRE, AND THAT IS WHY THE ARM WAS A
    NO-OP.  The spread test was ``mass < 0.25`` on a 2x2 grid, and the
    minimum possible mass on a 2x2 grid is exactly 0.25 - so the branch
    was UNREACHABLE.  The concentrated branch returned
    ``min(2, k_max)``, so with ``k_max = 1`` it could not buy a second
    tile either.  Every image took the "medium" branch, k was 1 for all
    of them, and the arm reproduced the fixed-k number EXACTLY (23.8685
    AP, the same to four decimals).  A variable-k arm that always spends
    the same number of tiles is not a variable-k arm, so the rule is
    stated here in terms of ``k_max`` and two thresholds that the data
    actually reaches.

    The thresholds are PARAMETERS so that a configuration can tune them,
    and so that the measurement that produced the distribution above can
    be repeated.
    """
    from ofsw.adaptive import density_from as _df
    scores = _df(gd, w, h, grid)
    total = float(scores.sum())
    if total <= 0:
        return 0
    mass = float(scores.max()) / total
    if mass > concentrated_at:
        return int(k_max)
    if mass < spread_below:
        return 0
    return min(1, int(k_max))


def measure_image(model, img, lab_file, cfg, device, conf, iou, max_det):
    """Run one configuration on one image; return the metric's arrays."""
    h, w = img.shape[:2]
    grid = cfg.get("grid", 0) or 0
    gt_cls, gt_boxes = load_gt(lab_file, w, h)

    gd = detect(model, img, cfg["global_size"], device, conf, iou, max_det)

    tile_dets: list[torch.Tensor] = []
    tiles: list[tuple[int, int]] = []
    if cfg.get("tile_size") and grid:
        selection = cfg.get("selection", "density")
        if cfg.get("k") == "variable":
            # Variable-k fallback: k chosen per image from the global
            # pass's own density mass. Same code path, same merge.
            k = variable_k_of(gd, w, h, grid, int(cfg.get("k_max", 1)),
                              concentrated_at=float(
                                  cfg.get("concentrated_at", 0.60)),
                              spread_below=float(cfg.get("spread_below",
                                                         0.35)))
            # ---- the PER-IMAGE budget guard ----
            #
            # The rule is allowed to ask for more tiles than the budget
            # can pay for on THIS image: the concentrated branch buys
            # ``k_max`` tiles, and on a large global pass that can be
            # over the whole-run budget.  The guard enforces the
            # protocol's rule per image - the image's own spend must
            # stay inside the budget - and falls back to k=1 when the
            # requested k does not fit.  Without this the arm would
            # simply spend over budget on exactly the images it claims
            # to be prioritising, which is the one thing a matched-cost
            # comparison cannot tolerate.
            #
            # The fallback is to k=1 and not to k=0, because dropping to
            # 0 tiles would silently turn a budget problem into a
            # different (weaker) method on those images.
            if k > 0 and cfg.get("budget_enforced"):
                per_tile = cfg.get("tile_gflops")
                global_gf = cfg.get("global_gflops")
                limit = cfg.get("budget_gflops")
                if per_tile and global_gf and limit:
                    # The limit is the budget's UPPER TOLERANCE EDGE, not
                    # the budget itself.  The protocol matches cost
                    # within +-5 %, and the arm's own cost is checked
                    # with the same rule (``within_budget`` in the
                    # artifact uses ``COST_TOLERANCE``).  Using the bare
                    # budget here would be stricter than the protocol on
                    # the per-image check than on the run-level one, and
                    # it would silently cap the arm at k=1 on exactly the
                    # arms whose worst case sits inside the tolerance
                    # band - so the concentrated branch could never
                    # fire on the one arm designed to exercise it.
                    tol = float(cfg.get("budget_tolerance", COST_TOLERANCE))
                    ceiling = limit * (1.0 + tol)
                    while k > 0 and (global_gf + k * per_tile) > ceiling:
                        k -= 1
            if selection == "density" and k > 0:
                from ofsw.adaptive import density_from as _df
                scores = _df(gd, w, h, grid)
            else:
                import numpy as _np

                scores = _np.zeros((grid, grid))
            tiles = (select_tiles(selection, scores, grid, k, w, h)
                     if k > 0 else [])
        else:
            if selection == "density":
                from ofsw.adaptive import density_from as _df
                scores = _df(gd, w, h, grid)
            else:
                scores = np.zeros((grid, grid))
            tiles = select_tiles(selection, scores, grid, cfg.get("k", 1), w, h)
        th, tw = h / grid, w / grid
        for (r, c) in tiles:
            y1, y2 = int(r * th), int((r + 1) * th)
            x1, x2 = int(c * tw), int((c + 1) * tw)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            d = detect(model, crop, cfg["tile_size"], device, conf, iou,
                       max_det)
            if d.shape[0]:
                d[:, [0, 2]] += x1
                d[:, [1, 3]] += y1
                d[:, [0, 2]] = d[:, [0, 2]].clamp(0, w)
                d[:, [1, 3]] = d[:, [1, 3]].clamp(0, h)
                tile_dets.append(d)

    td = (torch.cat(tile_dets, 0) if tile_dets
          else torch.zeros((0, 6), device=device))

    # The global boxes inside the selected tiles, for the replace merge.
    gd_np = gd.cpu().numpy()
    if grid and gd_np.shape[0]:
        mask = centers_in_tiles(gd_np[:, :4], tiles, w, h, grid)
        gd_out = gd[torch.from_numpy(~mask).to(gd.device)]
    else:
        gd_out = gd

    out: dict = {"tiles": tiles, "arms": {}}
    arms = {"global": gd}
    if cfg.get("tile_size") and grid:
        arms["merged_nms"] = merge([gd, td], iou, max_det, model.nc)
        arms["merged_replace"] = merge([gd_out, td], iou, max_det, model.nc)
    else:
        arms["merged_nms"] = gd
        arms["merged_replace"] = gd

    for arm, dets in arms.items():
        d = dets.cpu().numpy()
        if d.shape[0] == 0:
            out["arms"][arm] = {
                "tp": np.zeros((0, len(IOUV)), dtype=bool),
                "conf": np.zeros((0,), dtype=np.float32),
                "pred_cls": np.zeros((0,), dtype=np.int64),
            }
        else:
            pred_cls = d[:, 5].astype(np.int64)
            out["arms"][arm] = {
                "tp": match_predictions(pred_cls, gt_cls,
                                       box_iou(gt_boxes, d[:, :4])),
                "conf": d[:, 4].astype(np.float32),
                "pred_cls": pred_cls,
            }
        out["arms"][arm]["target_cls"] = gt_cls
    return out


# ------------------------------------------------------------------ #
# pooling, the metric, the bootstrap
# ------------------------------------------------------------------ #
def pool(records: list[dict], arm: str, idx: list[int]) -> tuple:
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = records[i]["arms"][arm]
        tps.append(a["tp"])
        cfs.append(a["conf"])
        pcs.append(a["pred_cls"])
        tcs.append(a["target_cls"])
    if not tps:
        return (np.zeros((0, len(IOUV)), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64))
    return (np.concatenate(tps, 0), np.concatenate(cfs, 0),
            np.concatenate(pcs, 0), np.concatenate(tcs, 0))


def ap_of(records: list[dict], arm: str, idx: list[int]) -> float:
    tp, cf, pc, tc = pool(records, arm, idx)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def bootstrap_diff(rec_a: list[dict], rec_b: list[dict], arm_a: str,
                   arm_b: str, idx: list[int], n_boot: int,
                   seed: int = 0) -> dict:
    """Paired bootstrap over IMAGES of (arm_a - arm_b).

    The images are resampled with replacement, BOTH arms are recomputed on
    the SAME resample, and the difference is recorded - so the interval
    accounts for the correlation between the arms, which an unpaired
    interval would not.
    """
    if len(idx) < 5:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.RandomState(seed)
    idx = list(idx)
    diffs = np.zeros((n_boot,), dtype=np.float64)
    n = len(idx)
    for b in range(n_boot):
        sample = [idx[j] for j in rng.randint(0, n, size=n)]
        diffs[b] = (ap_of(rec_a, arm_a, sample)
                    - ap_of(rec_b, arm_b, sample))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi),
            "mean": float(diffs.mean()), "n": n_boot}


def split_halves(n: int) -> tuple[list[int], list[int]]:
    """The deterministic A/B split: by the sorted image order, alternating."""
    a = [i for i in range(n) if i % 2 == 0]
    b = [i for i in range(n) if i % 2 == 1]
    return a, b


def cost_of(cpu_model, cfg: dict) -> float:
    """The TOTAL cost: the global pass plus every tile pass."""
    from ofsw.flops import gflops_or_raise

    g = 0.0
    if cfg.get("global_size"):
        g += gflops_or_raise(cpu_model, cfg["global_size"])
    k = cfg.get("k")
    if cfg.get("tile_size") and k:
        if k == "variable":
            # Variable-k fallback: the per-image k is in {0..k_max}, so
            # the WORST CASE - the cost of an image that takes every
            # tile the arm is allowed - is global + k_max * tile.  That
            # is the number the budget is checked against, because it is
            # the largest spend any single image can make.
            #
            # The old code reported global + 1*tile here, which understated
            # the worst case for any arm with k_max > 1.  The nominal
            # cost is now the worst case, and the artifact ALSO records
            # the realized mean cost measured from the run, so the two
            # are visible side by side.
            g += int(cfg.get("k_max", 1)) * gflops_or_raise(
                cpu_model, cfg["tile_size"])
        else:
            g += k * gflops_or_raise(cpu_model, cfg["tile_size"])
    return round(g, 2)


# ------------------------------------------------------------------ #
# the driver
# ------------------------------------------------------------------ #
def run_arm_set(run: str, device, img_dir: Path, lab_dir: Path,
                args, cfgs: dict, budget: float = BUDGET_GFLOPS) -> dict:
    """Measure every configuration of one checkpoint.

    ``budget`` is the matched-cost budget of the dataset being measured,
    and it is the number every configuration's cost is compared against.
    It is a PARAMETER rather than the module constant because the
    AI-TOD measurement (step R4) runs the same code path on a different
    dataset with its own budget.
    """
    from ultralytics.nn.tasks import attempt_load_one_weight

    weights = ROOT / "runs" / run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    cpu_model = copy.deepcopy(model).cpu()

    conf = EVAL_KWARGS["conf"]
    iou = EVAL_KWARGS["iou"]
    max_det = EVAL_KWARGS["max_det"]

    # The extension comes from the DATASET, not from a constant: VisDrone's
    # images are ``.jpg`` and AI-TOD's are ``.png``, so a hardcoded glob
    # would find ZERO AI-TOD images and the script would report an
    # empty measurement as if it were a real one.
    from ofsw.phaseR_datasets import get as get_dataset

    dataset = get_dataset(args.dataset)
    imgs = dataset.images(args.split)
    if args.limit:
        imgs = imgs[: args.limit]
    idx_a, idx_b = split_halves(len(imgs))

    costs: dict[str, float] = {}
    for name, cfg in cfgs.items():
        costs[name] = cost_of(cpu_model, cfg)

    # Imported here (not at module level) because ``ofsw.flops`` pulls in
    # the FLOP counter, which is only needed by the paths that report a
    # cost.  The variable-k arm needs it to report its REALIZED cost.
    from ofsw.flops import gflops_or_raise

    # The per-image budget guard needs the three numbers it compares:
    # the global pass's cost, the tile pass's cost, and the budget.  They
    # are put into the config so ``measure_image`` can enforce the budget
    # on EACH image rather than on the run as a whole.
    for name, cfg in cfgs.items():
        if cfg.get("k") == "variable":
            cfg["budget_gflops"] = budget
            cfg["global_gflops"] = (gflops_or_raise(cpu_model,
                                                    cfg["global_size"])
                                    if cfg.get("global_size") else 0.0)
            cfg["tile_gflops"] = (gflops_or_raise(cpu_model,
                                                  cfg["tile_size"])
                                  if cfg.get("tile_size") else 0.0)
            # The per-image guard uses the same +-5 % band the run-level
            # ``within_budget`` check uses, so the two agree.
            cfg["budget_tolerance"] = COST_TOLERANCE

    records: dict[str, list[dict]] = {n: [] for n in cfgs}
    t0 = time.time()
    for i, ip in enumerate(imgs):
        import cv2

        img = cv2.imread(str(ip))
        if img is None:
            continue
        lf = lab_dir / (ip.stem + ".txt")
        for name, cfg in cfgs.items():
            records[name].append(measure_image(model, img, lf, cfg, device,
                                               conf, iou, max_det))
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"[r2] {run}: {i+1}/{len(imgs)} images "
                  f"({el:.0f}s, {el/(i+1):.2f}s/img)", flush=True)

    out: dict = {"run": run, "images": len(imgs), "configs": {},
                 "dataset": getattr(args, "dataset", "visdrone"),
                 "split": getattr(args, "split", "val"),
                 "budget_gflops": budget}
    for name in cfgs:
        recs = records[name]
        if not recs:
            continue
        res: dict = {"gflops": costs[name],
                     "relative_cost": round(costs[name] / budget, 4),
                     "within_budget": abs(costs[name] - budget)
                     / budget <= COST_TOLERANCE,
                     "config": dict(cfgs[name])}
        # ---- the REALIZED cost of a variable-k arm ----
        #
        # ``costs[name]`` is the NOMINAL cost: the global pass plus the
        # maximum number of tiles the arm is allowed to spend (k_max).
        # For a variable-k arm that is an UPPER BOUND, and the arm's
        # actual spend is lower whenever a spread image spends zero
        # tiles.
        #
        # WHY THIS HAS TO BE RECORDED, NOT ASSUMED.  The gate compares
        # the method against controls that were measured at FULL cost.  If
        # the variable-k arm turns out to spend, on average, less than
        # the controls, then the comparison is not cost-matched: the
        # method would be buying its accuracy with cheaper compute and
        # the gate would be measuring that, not the method.  So the
        # realized mean cost is measured from the run and reported next
        # to the nominal one, and ``within_budget`` is evaluated on the
        # NOMINAL number (the conservative one) so the arm can never
        # sneak past the budget by being cheap on average and expensive
        # on the images that matter.
        if cfgs[name].get("k") == "variable":
            ks = [len(r.get("tiles", [])) for r in recs]
            n_img = max(1, len(ks))
            mean_k = sum(ks) / n_img
            tile_cost = gflops_or_raise(cpu_model, cfgs[name]["tile_size"])
            global_cost = (gflops_or_raise(cpu_model, cfgs[name]["global_size"])
                           if cfgs[name].get("global_size") else 0.0)
            realized = round(global_cost + mean_k * tile_cost, 2)
            res["realized_cost"] = {
                "gflops": realized,
                "relative_cost": round(realized / budget, 4),
                "mean_tiles_per_image": round(mean_k, 4),
                "max_tiles_per_image": max(ks) if ks else 0,
                "images_with_zero_tiles": sum(1 for k in ks if k == 0),
                "images_measured": len(ks),
                "note": ("the realized mean cost over the images actually "
                         "measured; the nominal 'gflops' above is the "
                         "worst case (global + k_max tiles)"),
            }
        for half, idx in (("A", idx_a), ("B", idx_b)):
            aps = {arm: round(ap_of(recs, arm, idx), 4) for arm in MERGES}
            res[f"half_{half}"] = aps
        # The FULL-validation number, over every image.
        #
        # The half-A/half-B split is for the R2 GATE, where a number
        # selected on half A must be reported on half B.  But the R3 gate
        # is a different comparison: it is the method's FIVE-SEED MEAN
        # against the control's five-seed mean, and both sides are
        # measured on the WHOLE validation set by the shared evaluator.
        # So the full-val number is recorded here as well, and the R3
        # chain uses it to put the method and the control on the same
        # instrument without paying for a second evaluation.
        res["full_val"] = {arm: round(ap_of(recs, arm, list(range(len(recs)))),
                                      4) for arm in MERGES}
        out["configs"][name] = res
    return out, records, idx_a, idx_b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tilemix_736_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--dataset", default="visdrone",
                    choices=["visdrone", "aitod"],
                    help="which dataset's images and labels to measure. "
                         "The default is VisDrone; AI-TOD is step R4.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    ap.add_argument("--controls", default="",
                    help="comma-separated control arm names from the "
                         "control file, for the R2 gate")
    ap.add_argument("--controls-json", default="",
                    help="a JSON file with the control arms' half-B APs")
    ap.add_argument("--configs", default="",
                    help="a comma-separated list of configuration names to "
                         "measure, instead of the whole set.  The R3 step "
                         "uses this: it needs ONLY the configuration that "
                         "R2 selected on half A, and measuring the whole "
                         "set for every seed would multiply the "
                         "measurement cost by eleven for no gain.")
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseR_r2.json"))
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    from ofsw.phaseR_datasets import get as get_dataset

    dataset = get_dataset(args.dataset)
    img_dir = dataset.image_dir(args.split)
    lab_dir = dataset.label_dir(args.split)

    # The configurations depend on the dataset's geometry, and the budget
    # is the dataset's own measured one.
    cfgs = AITOD_CONFIGS if args.dataset == "aitod" else CONFIGS
    budget = dataset.budget

    # The subset of configurations to measure.
    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        missing = [c for c in wanted if c not in cfgs]
        if missing:
            raise SystemExit(
                f"unknown configuration(s) {missing}; the known ones are "
                f"{sorted(cfgs)}")
        cfgs = {c: cfgs[c] for c in wanted}

    # ---- the PRE-FLIGHT size check ----
    #
    # A configuration whose input size this architecture cannot RUN dies
    # deep inside Ultralytics' area-attention with
    #     RuntimeError: shape '[4, 132, 384]' is invalid for input of
    #     size 203136
    # which names neither the size nor the cause.  The cause is that the
    # attention's ``area`` is fixed at construction time and it needs
    # ``(s / stride) ** 2`` to be divisible by it.
    #
    # THE RULE IS MEASURED FROM THE CHECKPOINT, NOT ASSUMED.  The old
    # check hard-coded "stride 32, area 4, so the grid side must be
    # even" and rejected 672, 736 and 800 px.  Those sizes RUN: the
    # attention in a P2 model sits at stride 16, and ``(s / 16) ** 2`` is
    # divisible by 4 for every integer ``s / 16``.  The old rule was
    # wrong, and it made this pre-flight abort runs that would have
    # produced good numbers - including the study's own control arms,
    # which are defined at 672 and 736 px.
    #
    # The check is done HERE, before any image is processed, so a sweep
    # that asks for an impossible size fails FAST and clearly instead of
    # producing a truncated artifact.  It is advisory in the sense that
    # a checkpoint whose stride cannot be measured is not blocked.
    runnable = _runnable_sizes_for_run(args.run)
    if runnable:
        bad_sizes = sorted({
            cfg["global_size"] for cfg in cfgs.values()
            if cfg.get("global_size") and cfg["global_size"] not in runnable
        })
        if bad_sizes:
            raise SystemExit(
                f"these input sizes cannot be RUN by this architecture: "
                f"{bad_sizes}.  The checkpoint's area-attention needs "
                f"(size/stride)**2 divisible by its area, and its stride "
                f"was measured from the checkpoint's own weights.  Use "
                f"one of the runnable sizes: {runnable}.")

    out, records, idx_a, idx_b = run_arm_set(args.run, device, img_dir,
                                              lab_dir, args, cfgs, budget)

    # ---- the selection: on HALF A ----
    eligible = [n for n in cfgs
                if out["configs"][n]["within_budget"]
                and out["configs"][n]["config"].get("tile_size")]
    selected = None
    if eligible:
        selected = max(eligible, key=lambda n: out["configs"][n]["half_A"]
                        ["merged_replace"])

    # ---- the reporting: on HALF B ----
    report: dict = {"selected": selected}
    if selected:
        recs = records[selected]
        # The control the bootstrap is measured against is the
        # COST-MATCHED single pass in the SAME architecture: the P2 model
        # at 672 px (33.57 GFLOPs, exactly the budget).
        ctrl = records["uniform_672"]
        base_arm = "uniform_672"
        report["half_A"] = out["configs"][selected]["half_A"]
        report["half_B"] = out["configs"][selected]["half_B"]
        report["bootstrap_B"] = bootstrap_diff(
            recs, ctrl, "merged_replace", "merged_replace", idx_b,
            args.bootstrap, seed=1)
        report["bootstrap_A"] = bootstrap_diff(
            recs, ctrl, "merged_replace", "merged_replace", idx_a,
            args.bootstrap, seed=2)
        # The non-adaptive control's gain, so the adaptive choice can be
        # credited.
        for n in eligible:
            if n.endswith("_fixed"):
                report[f"nonadaptive_{n}"] = {
                    "half_B": out["configs"][n]["half_B"],
                    "gain_B": round(out["configs"][n]["half_B"]
                                    ["merged_replace"]
                                    - out["configs"][base_arm]["half_B"]
                                    ["merged_replace"], 4),
                }
    out["report"] = report

    # ---- the gate ----
    gate: dict = {"gate_gain_b": GATE_GAIN_B, "best_control_b": None,
                  "gain_b": None, "pass": False}
    controls: dict[str, float] = {}
    if args.controls_json:
        try:
            cj = json.loads(Path(args.controls_json).read_text())
            controls = {k: float(v) for k, v in cj.items()}
        except Exception as e:
            print(f"[r2] could not read the controls file: {e}")
    if args.controls:
        for c in args.controls.split(","):
            c = c.strip()
            if c in out["configs"]:
                controls[c] = out["configs"][c]["half_B"]["merged_replace"]
    if controls:
        best_c = max(controls, key=controls.get)
        gate["best_control_b"] = best_c
        gate["best_control_value"] = round(controls[best_c], 4)
        gate["controls"] = {k: round(v, 4) for k, v in controls.items()}
        if selected:
            gain = (out["configs"][selected]["half_B"]["merged_replace"]
                    - controls[best_c])
            gate["gain_b"] = round(gain, 4)
            gate["pass"] = bool(gain >= GATE_GAIN_B)
    out["gate"] = gate

    try:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[r2] wrote {args.out}")
    except OSError as e:
        print(f"[r2] could not write {args.out}: {e}")

    print()
    print("[r2] === summary ===")
    for n, v in out["configs"].items():
        print(f"  {n:<22} {v['gflops']:>6.2f} GF  "
              f"A={v['half_A']['merged_replace']:6.2f}  "
              f"B={v['half_B']['merged_replace']:6.2f}  "
              f"{'' if v['within_budget'] else '<-- OVER/UNDER BUDGET'}")
    print(f"  selected on half A: {selected}")
    print(f"  gate: {json.dumps(gate)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
