"""Train OFSW-Net variants inside the official Ultralytics YOLOv12 loop.

Everything about the training loop is the official code: the assigner, the
loss, the augmentation pipeline, the evaluator, the checkpoint logic and the
early-stopping rule.  This module only supplies the *model* - a YOLOv12 whose
selected downsamplings are Haar modules with a band gate - through a
``DetectionTrainer`` subclass whose ``get_model`` builds that model.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 -m ofsw.train --variant haar_static --seed 0 --device 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The pinned environment (torch + ultralytics) is put on ``sys.path`` here,
# before torch is imported.  It used to live in ``/dev/shm/pylibs``, which is
# a tmpfs: a reboot wiped it and ``import torch`` failed, so no run could
# start even with a healthy driver.  The environment now lives on the
# persistent disk; ``ofsw.env`` is the single place that knows where.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402

# The run registry.  ``ofsw.paths`` decides between the offload target and
# the local disk, and repairs a stale symlink.
from ofsw.paths import resolve_runs_dir  # noqa: E402

# The evaluator settings, defined once in ``ofsw.evaluator``.  Every
# measurement in this project uses them, so the training table and the
# weather table are always comparable.
from ofsw.evaluator import (  # noqa: E402
    CONF as EVAL_CONF,
    EVAL_KWARGS,
    IOU as EVAL_IOU,
    MAX_DET as EVAL_MAX_DET,
)

# The cumulative training time across resumes.
from ofsw.timing import cumulative_seconds  # noqa: E402

RUNS = resolve_runs_dir(verbose=False)
DATA = ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"
WEIGHTS = ROOT / "yolo12s.pt"

#: The SECOND detector family's checkpoint (step 3 of phaseP2_plan.md).
#: It is a separate file because it is a separate pretrained model, and
#: the second family's arms must start from it - starting the YOLO11 arms
#: from ``yolo12s.pt`` would be training one family's architecture on
#: another family's weights, which is not a family comparison.
WEIGHTS_YOLO11 = ROOT / "yolo11s.pt"

#: The architecture kinds that are built from the SECOND family's
#: checkpoint.  Everything else is built from ``yolo12s.pt``.
YOLO11_KINDS = frozenset({"yolo11_p2", "yolo11_p2_haarstem"})

#: The SOTA comparison arm's checkpoint (gap G1,
#: ``paper1/GAP_CLOSING_PLAN.md`` §2).  YOLOv10-s is a **whole
#: detector** with public weights, and at 736 px it measures
#: **33.416 GFLOPs** against the control's 31.92 GF (+4.69 %), which is
#: inside the pre-declared +-5 % band and is the SAME input size as the
#: control, so the comparison's three rows differ in one respect each.
#:
#: RT-DETR-L was the cross-family candidate and was **rejected by
#: measurement**: it costs 110.244 GF at 640 px, so reaching 31.92 GF
#: would mean running at about 345 px - below the small-object regime
#: the arm exists to test.  That rejection is recorded in PROTOCOL.md
#: 10.60, and the concession that this is therefore a SAME-FAMILY arm is
#: recorded there too.
WEIGHTS_YOLOV10S = ROOT / "yolov10s.pt"

#: The architecture kinds built from the YOLOv10 checkpoint.
YOLOV10_KINDS = frozenset({"yolov10s"})


def _pretrained_for(kind: str) -> Path:
    """The pretrained checkpoint an architecture kind is built from.

    The manifest records this, so it has to be the checkpoint the model
    was ACTUALLY built from - not a constant.  The YOLO11 arms are built
    from ``yolo11s.pt`` and everything else from ``yolo12s.pt``, so the
    field is derived from the architecture's kind.
    """
    if kind in YOLO11_KINDS:
        return WEIGHTS_YOLO11
    if kind in YOLOV10_KINDS:
        return WEIGHTS_YOLOV10S
    return WEIGHTS

# Phase D: the AI-TOD subset. Built by ``datasets/build_aitod_phaseD.py``.
AITOD_DATA = ROOT / "datasets" / "aitod_phaseD" / "aitod_phaseD.yaml"

# VEDAI third dataset (Paper 1 generality arm). Built by
# ``datasets/build_vedai.py`` from the official fold01 split
# (1,089 train / 121 val-as-test, peer-reviewed JVCIR 2015).
VEDAI_DATA = ROOT / "datasets" / "vedai" / "vedai.yaml"

# UAVDT fourth dataset (Paper 1 gap G2, ``paper1/GAP_CLOSING_PLAN.md`` §3).
# Built by ``datasets/build_uavdt.py`` from the DatasetNinja/Supervisely
# re-export.  UAVDT's frames are native-resolution, so nothing upsamples -
# this is the clean second dataset AI-TOD is not.
UAVDT_DATA = ROOT / "datasets" / "uavdt_yolo" / "uavdt.yaml"

# Phase E: the fog-trained training split, rendered by
# ``ofsw.render_weather_split`` with generator A.  Built by::
#
#     PYTHONPATH=/dev/shm/pylibs python3 -m ofsw.render_weather_split \
#         --kind fog --generator A --split train --out train_fogA
#
# The fog is applied to the TRAINING images only; the validation split stays
# clean here and is rendered separately by ``ofsw.eval_weather`` at test time.
FOG_DATA = ROOT / "datasets" / "visdrone_yolo12" / "train_fogA" / "data.yaml"

# ------------------------------------------------------------------ #
# The fixed protocol (see PROTOCOL.md).  Every variant uses these values.
# ------------------------------------------------------------------ #
EPOCHS = 100
IMGSZ = 640
BATCH = 16
PATIENCE = 30

VARIANTS = {
    "stock": ("stock", "none"),
    # ``baseline_stock`` is the RUN NAME of the clean-trained stock
    # baseline, and the protocol's final candidate set is specified in
    # terms of that name ("Seeds: 0, 1, 2 (5 for the final baseline +
    # final candidate)").  The queue file names its jobs by variant, so
    # the variant has to accept the name the protocol uses, otherwise
    # the final 5-seed set cannot be expressed in a queue at all.
    #
    # It is the SAME architecture as ``stock`` - the stock yolo12s with
    # the strided convolutions - so it maps to the same entry.
    "baseline_stock": ("stock", "none"),
    "p2": ("p2", "none"),
    # Phase M Step 2 cheap-P2 candidates (SAME P2/4 detection head, cut
    # 160x160 cost).  ``p2slim`` halves the P2 neck channels (full-loop
    # P2, 25.50 GFLOPs); ``p2side32``/``p2side48`` are side branches that
    # tap backbone P2 directly with no feedback into P3-P5 (23.61/23.95
    # GFLOPs - only side32 passes the 23.65 gate).  The run NAME keeps
    # the kind, the manifest records it as the architecture.
    "p2slim": ("p2slim", "none"),
    "p2side32": ("p2side32", "none"),
    "p2side48": ("p2side48", "none"),
    # Phase M Step 1 ceiling probes (NOT contributions).  Same architectures
    # as stock/P2 - the (kind, gate) maps to the base kind, so the runners,
    # evaluators and tables treat them as stock/P2 - with a training-only
    # difference: ``_nwd`` blends the NWD tiny-box loss into the box loss
    # (zero inference cost), ``_800``/``_1024`` train at a larger image
    # size.  The run NAME keeps the suffix (``stock_nwd_s0``), the manifest
    # records the loss and the image size, and the gate compares every arm
    # against the same-size baseline that gets the same trick.
    "stock_nwd": ("stock", "none"),
    "p2_nwd": ("p2", "none"),
    "stock_800": ("stock", "none"),
    "p2_800": ("p2", "none"),
    "stock_1024": ("stock", "none"),
    "p2_1024": ("p2", "none"),
    # ---------------------------------------------------------------- #
    # Phase Q: the MATCHED-COST controls.
    #
    # Phase P's method (``p2_haarstem_1280``) costs 32.98 GFLOPs at 1280
    # px.  The obvious alternative is not a different architecture but
    # simply MORE PIXELS: the stock model at a higher input size.  The
    # study's own size curve (stock at 640/800/1024 px gives
    # 24.42/28.78/32.85 mAP50-95 at 23.5/38.5/68.0 GFLOPs) interpolates
    # to roughly 27.2 AP at 33 GFLOPs - which is at the method's own
    # cost.  That interpolation is why the control has to be MEASURED.
    #
    # The two controls below are the same two architectures as the
    # method's own comparison arms (stock, and stock + the P2/4 head),
    # at input sizes chosen so their MEASURED GFLOPs are within +-5% of
    # the method's 32.979 (measured with ``ofsw/flops.py`` at the true
    # input size - see phaseQ_plan.md section 3):
    #
    #     stock_736   32.12 GFLOPs   (-2.6%)
    #     p2_672      33.57 GFLOPs   (+1.8%)
    #
    # The architectures are the stock ones; the size suffix carries the
    # training-time difference, exactly as ``stock_800`` does.  The
    # run NAME keeps the size, the manifest records the architecture and
    # the image size.
    "stock_736": ("stock", "none"),
    "p2_672": ("p2", "none"),
    # ---------------------------------------------------------------- #
    # Phase R, step R1: the arms that have SEEN the tile scale.
    #
    # ``ofsw/phaseR_r0.py`` measures whether a high-resolution tile pass
    # beats the global pass on the tile's own objects, using a checkpoint
    # trained on WHOLE images.  A positive result there measures the
    # checkpoint's ROBUSTNESS to a scale it never saw - it is not yet a
    # method.  These two arms close that gap.
    #
    # ``tilemix_736``      the METHOD arm: the P2 architecture trained on
    #                      the MIXED split (full images + crops at
    #                      0.6-1.0 scale), used two ways at inference -
    #                      as a two-pass detector, and as a single pass.
    # ``tilemix_ctrl_736`` the CONTROL: the SAME mixed split, the SAME
    #                      architecture, evaluated as a SINGLE uniform pass
    #                      at 736 px.  This is the real bar in R2 - it
    #                      isolates "trained on the tile scale" from
    #                      "the tile pass".
    #
    # Only the training DATA and the model differ from the stock arm;
    # every other setting is the stock recipe (see phaseR_plan.md 3.1).
    "tilemix_736": ("p2", "none"),
    "tilemix_ctrl_736": ("p2", "none"),
    # The Phase R, step R4 AI-TOD arms (the ``aitod`` suffix selects the
    # dataset and the tile-mix split).
    "tilemix_736aitod": ("p2", "none"),
    "tilemix_ctrl_736aitod": ("p2", "none"),
    # The Phase R, step R4 SECOND DETECTOR FAMILY arms.
    #
    # The family check needs the tile-mix recipe to port with it: the
    # YOLO11 P2 reference exists at 1280 px, and the tile-mix arms are
    # the SAME recipe at 736 px so they are comparable with the
    # VisDrone arms rather than with a 1280-px model of another family.
    #
    # The YOLO11 P2 architecture is built from ``yolo11s.pt`` (not
    # ``yolo12s.pt``), which is what ``ofsw.train._pretrained_for``
    # already handles through ``YOLO11_KINDS``.
    "tilemix_736yolo11": ("yolo11_p2", "none"),
    "tilemix_ctrl_736yolo11": ("yolo11_p2", "none"),    # ---------------------------------------------------------------- #
    # Phase O: the lossless Haar STEM (Idea A - "resolution without the
    # FLOPs").
    #
    # The study's own measurements put the accuracy in the INPUT
    # RESOLUTION, not in the architecture: stock at 640/800/1024 px gives
    # 24.42/28.78/32.85 mAP50-95 at 23.5/38.5/68.0 GFLOPs (measured at the
    # true input size by ``ofsw/flops.py``).  So the real
    # target is not "beat a bigger input" but "get the big input's
    # accuracy at a much lower cost".
    #
    # ``HaarConv`` replaces the stock first stage - a 3x3 stride-2
    # convolution, which DISCARDS half the input pixels - with a 2-level
    # orthonormal Haar decomposition plus a learned expansion.  The
    # transform is exactly invertible, so no pixel information is lost,
    # and the stem's total stride of 4 means the 1280-px image reaches
    # the backbone as a 320-px grid.  That is stock's 640-px grid, so the
    # cost stays near stock's while the INPUT is 4x the pixels.
    #
    # The four arms are the pre-declared set:
    #
    #   haarstem_1280     the method (Haar stem, 2 levels, 1280 px)
    #   haarstem_1024     the cheaper variant (grid 256 relative to 1024)
    #   s2d_1280          the CONTROL: the same stem with the Haar basis
    #                     replaced by plain pixel-unshuffle.  Both bases
    #                     span the same 4-dimensional space, so any
    #                     difference isolates the BASIS, not the
    #                     information content.
    #   stock_boxdown_1280  the CONTROL for the high-res pixels: the stock
    #                     640-px model trained on 1280-px images box-
    #                     downsampled to 640.  This is what the Haar stem
    #                     must beat, because it is the arm that has the
    #                     high-res pixels WITHOUT the lossless stem.
    #
    # The gate values are pre-declared (see results/DECISION.md):
    #   Tier 1: >= 25.17 and > 2x se
    #   Tier 2: >= 26.13 and it beats P2   (the minimum for a paper)
    #   Tier 3: >= 28.78 (stock_800) at <= ~25 GFLOPs
    "haarstem_1280": ("haarstem", "haar"),
    "haarstem_1024": ("haarstem", "haar"),
    "s2d_1280": ("haarstem", "s2d"),
    "stock_boxdown_1280": ("haarstem", "boxdown"),
    # ---------------------------------------------------------------- #
    # Phase P: the P2/4 head WITH the lossless Haar stem, at 1280 px.
    #
    # THIS IS THE DECISIVE EXPERIMENT FOR THE PAPER.  Phase O put the
    # stem on the STOCK backbone, which has NO P2 level - and the study's
    # own size-wise decomposition says the P2/4 level is the only thing
    # that moves the tiny band.  So the stem was measured on a backbone
    # that structurally cannot use what the stem carries.  Phase P puts
    # the two together: the P2 head (which won +1.07 AP) in front of the
    # lossless stem (which carries 4x the pixels).
    #
    #   p2_haarstem_1280   the METHOD: P2 head + Haar stem at 1280 px
    #   p2_s2d_1280        the CONTROL: P2 head + plain pixel-unshuffle
    #                      stem at 1280 px.  Both bases span the same
    #                      4-dimensional space, so the difference between
    #                      the two arms isolates the BASIS and not the
    #                      lossless rearrangement.
    #
    # The gate is on ``p2_haarstem_1280`` alone (seed 0), against the
    # plain P2 reference of 25.62 mAP50-95.  The thresholds were
    # committed to git BEFORE any training (see phaseP_plan.md), so the
    # decision is not made after seeing the numbers.
    #
    # The architecture string is ``p2_haarstem`` so the evaluator can
    # rebuild the exact architecture from the manifest.
    "p2_haarstem_1280": ("p2_haarstem", "haar"),
    "p2_s2d_1280": ("p2_haarstem", "s2d"),
    # The SECOND DETECTOR FAMILY (step 3 of phaseP2_plan.md).  YOLO11 has
    # the same backbone shape and the same head structure as YOLOv12, so
    # the lossless stem ports to it directly - and a study that covers one
    # family looks narrow to a reviewer.
    #
    #   yolo11_p2_1280        the YOLO11 P2 REFERENCE
    #   yolo11_p2_haarstem_1280  the YOLO11 P2 + the lossless stem
    #
    # Both are at 1280 px with batch 6, exactly like the YOLOv12 arms, so
    # the family comparison is like-for-like AND comparable with the
    # YOLOv12 one.  This is a GENERALITY check (one seed), not a headline
    # result.
    #
    # The initialisation caveat is recorded in phaseP2_yolo11_check.md:
    # this family's inflation residual is larger than YOLOv12's, so the
    # build check may refuse the arm.  That decision is made by the
    # check, not here.
    "yolo11_p2_1280": ("yolo11_p2", "none"),
    "yolo11_p2_haarstem_1280": ("yolo11_p2_haarstem", "haar"),
    # The SECOND family's MATCHED-COST control.
    #
    # The YOLO11 generality claim needs a like-for-like control, and the
    # 1280-px reference is not one: ``yolo11_p2_1280`` measures 117.02
    # GFLOPs, while ``yolo11_p2_haarstem_1280`` measures 31.62.  The
    # stem's total stride is 4, so the 1280-px image reaches the backbone
    # as a 320-px grid - the two "1280 px" arms are NOT the same
    # operating point, and quoting the pair as a family result compares a
    # 117 GF model against a 32 GF one.
    #
    # The cost-matched control in this family is the plain YOLO11 P2 at
    # 672 px, which measures 31.86 GFLOPs - within +0.8 % of the stem's
    # 31.62.  (At 704 px it measures 34.98 GF, +10.6 %, which is
    # outside the +-5 % tolerance, so 672 px is the right control.)
    "yolo11_p2_672": ("yolo11_p2", "none"),
    "haar_none": ("haar", "none"),
    "haar_static": ("haar", "static"),
    "haar_image": ("haar", "image"),
    "haar_condition": ("haar", "condition"),
    "haar_randcond": ("haar", "randcond"),
    # Fog-trained variants (plan, Phase E).  The weather is applied to the
    # training images only, with generator A.  They are then tested under
    # both generators, which is what makes the robustness claim meaningful.
    "stock_fog": ("stock", "none"),
    "haar_static_fog": ("haar", "static"),
    # The parallel construction, fog-trained (plan, Phase E).  This is the
    # variant Phase E SHOULD be fog-training, because it is the best OFSW
    # variant on the clean benchmark:
    #
    #     haar_static    (replacing)  0.2370 mAP50-95
    #     haarpar_static (parallel)   0.2455 mAP50-95   <- best
    #
    # The Phase E queue originally fog-trained only ``haar_static_fog``,
    # i.e. the worst OFSW variant, so the robustness measurement was made
    # on a candidate that had already lost the clean comparison.  Both are
    # trained now: the protocol asks for the best variant, and keeping the
    # replacing construction gives a like-for-like comparison between the
    # two constructions under weather.
    "haarpar_static_fog": ("haarpar", "static"),
    # The PARALLEL construction (plan, option 1).  The pretrained strided
    # convolution is kept and a zero-initialised Haar branch is added next
    # to it, so the model starts EXACTLY at the stock model and can only
    # learn a gain.
    #
    # This exists because the replacing construction above discards the
    # pretrained convolution and recovers its behaviour with a least-squares
    # fit that is fitted against random Gaussian noise instead of real
    # images.  Measured at initialisation, that leaves a 76 % relative L2
    # error at the P2/4 layer and shifts the distribution seen by the
    # downstream batch norms, whose running statistics were calibrated on
    # the convolution's output.  See ``ofsw.diag_init_val``.
    "haarpar_none": ("haarpar", "none"),
    "haarpar_static": ("haarpar", "static"),
    "haarpar_image": ("haarpar", "image"),
    "haarpar_condition": ("haarpar", "condition"),
    "haarpar_randcond": ("haarpar", "randcond"),
    # The DECISIVE experiment: the P2/4 head WITH the parallel Haar
    # branch, against the P2 head alone.
    #
    # Why it exists: the study measured the wavelet branch on the STOCK
    # backbone (where it lost 1.07 AP to P2) and the P2 head on its own
    # (where it won 1.07 AP).  Those two numbers cannot be composed - a
    # branch that is redundant with what the P2 head already does may
    # still be additive ON TOP of it.  WEYOLO and CoSWA both build on
    # P2-level features, so this is the comparison those papers actually
    # make, and the study had never made it.
    #
    # The gate is ``static`` and there is NO condition: the condition
    # gate has been refuted by its own random-condition control (see
    # results/DECISION.md section 7), so it must not appear in the
    # decisive arm.  The static gate is the honest one.
    #
    # The architecture is the P2 model with the same parallel branch
    # (``alpha`` starts at 0) on the P2/4 and P3/8 downsamplings, so the
    # model starts IDENTICALLY to plain P2 and any difference at epoch 100
    # is learned rather than initialisation.
    "p2haarpar_static": ("p2haarpar", "static"),
    # The P2-LEVEL REDESIGN (Phase L, 2026-11-02).  The decisive comparison
    # (§1.4) showed the p2p3 branch is NOT additive on top of P2 (+0.14 AP,
    # misses the 26.13 bar by 0.38 AP).  The redesign below is the honest
    # next step the review demanded: instead of re-arguing the same two
    # stages, put the zero-initialised parallel branch on MORE stages and
    # re-measure against the SAME plain-P2 baseline under the SAME gate.
    #
    # Both arms start IDENTICALLY to plain P2 (alpha = 0) and differ from
    # it ONLY in branch coverage, so any difference at epoch 100 is the
    # coverage, not initialisation and not training data:
    #
    #   p2haarpar_p2p3p4_static   branches on P2/4, P3/8 AND P4/16
    #   p2haarpar_all_static      branches on every stride-2 downsampling
    #                             (P1/2, P2/4, P3/8, P4/16, P5/32)
    #
    # Gate is ``static`` in both: the condition gate stays out of the
    # accuracy arms (refuted, §6).  The bar is UNCHANGED (§1.2): ≥ 26.13
    # and beat plain P2 by > 2 x se, 5 seeds each.
    "p2haarpar_p2p3p4_static": ("p2haarpar_p2p3p4", "static"),
    "p2haarpar_all_static": ("p2haarpar_all", "static"),
    # The COMPETITORS' modules, reimplemented in this pipeline
    # (``ofsw/competitors.py``) so they can be retrained under the same
    # protocol.  "I beat X" is only a claim if X was retrained here.
    #
    # All three are PLAIN YOLOv12s variants - NO P2 head - so the table
    # is "our branch against all three" on the same backbone.
    #
    #   weyl_falh  WEYOLO's Frequency-Aware Lifting Haar  (Remote Sensing 18(8):1109, s3.2)
    #   ffr_fapd   FFR-YOLO's frequency-guided anti-alias downsampling (Remote Sensing 18(17):2872, s3.2)
    #   coswa_wdr  CoSWA's wavelet detail residual (arXiv:2609.29527, s3.1)
    "weyl_falh": ("competitor", "weyl_falh"),
    "ffr_fapd": ("competitor", "ffr_fapd"),
    "coswa_wdr": ("competitor", "coswa_wdr"),
    # The SOTA comparison arm (gap G1, ``paper1/GAP_CLOSING_PLAN.md`` §2).
    #
    # §5.11 compares three REIMPLEMENTED MODULES against our arms.  What
    # Pattern Recognition will ask is how a whole RECENT DETECTOR does at
    # the same compute.  This is that arm: a full YOLOv10-s detector,
    # trained from its public weights under this study's exact recipe,
    # data, seed handling and evaluator, and evaluated on the same
    # VisDrone val split with the same conf/iou/max_det.
    #
    # Its input size is FIXED at 736 px by measurement (33.416 GF, +4.69 %
    # against the control's 31.92 GF, inside the pre-declared +-5 % band)
    # and it is the control's OWN input size, so the three rows of the
    # comparison table differ in one respect each.  PROTOCOL.md 10.60
    # records the RT-DETR-L rejection (110.244 GF at 640 px) and the
    # concession that this is therefore a SAME-FAMILY arm.
    "yolov10s": ("yolov10s", "none"),
}

# A ``<variant>aitod`` name trains the same architecture on the AI-TOD subset
# (Phase D). The architecture is identical; only the dataset yaml changes, so
# Phase D reuses every variant above without duplicating the config table.
AITOD_SUFFIX = "aitod"

# A ``<variant>vedai`` name trains the same architecture on the VEDAI
# third dataset (Paper 1 generality arm). Same pattern as ``aitod``:
# architecture identical, only the dataset yaml changes.
VEDAI_SUFFIX = "vedai"

# A ``<variant>uavdt`` name trains the same architecture on the UAVDT
# fourth dataset (Paper 1 gap G2).  Same pattern as ``aitod`` and
# ``vedai``: architecture identical, only the dataset yaml changes.
#
# WHY UAVDT IS A SEPARATE DATASET AXIS AND NOT A SIZE VARIANT.  UAVDT's
# frames are NATIVE to the dataset, so the size arms here land on
# DIFFERENT sides of the native resolution: the 1280-px arm upsamples
# them by 1.25x while the 736-px control downsamples them by 0.72x.
# That is the reason the dataset is being added - it is a fourth dataset
# with a different native aspect ratio and a different size of mismatch
# between the design point and the native resolution.
#
# THE ORIGINAL CLAIM ABOUT IT WAS WRONG, and is corrected here rather
# than deleted (PROTOCOL.md 10.62).  This comment used to say UAVDT's
# frames are "NATIVE 1080x1920-ish", so that the 1280-px design point
# would be BELOW the native resolution and "no arm upsamples".  The
# export that was actually obtained is **1024x540** - measured, on 8,000
# sampled annotations and on the decoded pixels - so 1280 px DOES
# upsample and UAVDT is NOT the regime-opposite dataset it was taken to
# be.  The dataset is still worth having; the reason is different.
UAVDT_SUFFIX = "uavdt"

# A ``<variant>_fog`` name trains the same architecture on the fog-rendered
# training split (Phase E).  The architecture is identical; only the dataset
# yaml changes, so Phase E reuses every variant above without duplicating the
# config table.  Without this the fog variants would train on the *clean*
# images and the robustness claim would be meaningless.
FOG_SUFFIX = "_fog"

# A ``<variant>_mixed`` name trains the same architecture on the MIXED-weather
# training split (clear + fog + rain).  Built by::
#
#     python3 -m ofsw.render_mixed_split --split train --out train_mixed \
#         --generator A --seed 0
#
# WHY THIS EXISTS.  The condition gate (H3) was refuted on CLEAN VisDrone,
# where the scene condition never varies - so the gate had nothing to
# condition on and the random-condition control was bound to win.  That was
# the right refutation of the right question on the wrong data.  The mixed
# split makes the condition a real, varying nuisance variable, so the
# comparison the protocol specifies (real condition vs the random-condition
# control) becomes a fair test for the first time.
#
# The architecture is identical; only the dataset yaml changes, so the
# mixed arms reuse every variant above without duplicating the config table.
MIXED_SUFFIX = "_mixed"

#: The mixed-weather training split, rendered by ``ofsw.render_mixed_split``.
MIXED_DATA = ROOT / "datasets" / "visdrone_yolo12" / "train_mixed" / "data.yaml"

#: The box-downsampled training split, rendered by ``ofsw.render_boxdown``.
#:
#: This is the CONTROL for the high-res pixels in the Phase O Haar-stem
#: arms.  The images go out to 1280 px and come back to 640 px through a
#: box (area-average) filter, so they have been through exactly the same
#: resampling path as the Haar arm's input - and only the LOSSLESS STEM
#: is missing.  The stock architecture then trains on them.
#:
#: The VALIDATION split is the clean one, so the per-epoch metric and the
#: final evaluation are comparable with every other arm in the study.
BOXDOWN_DATA = (ROOT / "datasets" / "visdrone_yolo12"
                / "train_boxdown640_via1280" / "data.yaml")

#: The arms that train on the box-downsampled split.
#:
#: The architecture is the stock one, so this is a DATA variant, not an
#: architecture variant - but it lives in the same table because the
#: queue's job names are variant names, and the run directory's name is
#: the arm's name.
BOXDOWN_ARMS = {"stock_boxdown_1280"}

#: The Phase R, step R1 arms that train on the TILE-MIX split.
#:
#: The split is rendered by ``ofsw.render_tile_mix``: the full training
#: images PLUS crops at 0.6-1.0 scale, with their labels translated into
#: the crop's frame.  The validation split stays clean, so the per-epoch
#: metric is comparable with every other arm in the study.
TILEMIX_DATA = (ROOT / "datasets" / "visdrone_yolo12"
                / "train_tilemix" / "data.yaml")

#: The arms that train on the tile-mix split.
TILEMIX_ARMS = {"tilemix_736", "tilemix_ctrl_736"}

#: The Phase R, step R4 SECOND FAMILY arms.
#:
#: The YOLO11 family needs the SAME tile-mix training data as the
#: YOLOv12 arms, or the family comparison would measure the data as
#: well as the family.  The tile-mix split is a property of the DATA,
#: not of the architecture, so the second family uses the SAME rendered
#: images - byte-identical to the YOLOv12 arms'.
YOLO11_SUFFIX = "yolo11"
TILEMIX_YOLO11_ARMS = {"tilemix_736yolo11", "tilemix_ctrl_736yolo11"}

#: The architecture each FAMILY suffix selects.
#:
#: It is applied as an OVERRIDE when a family arm is not registered
#: under its own name in ``VARIANTS``.  The registered arms already
#: carry the right architecture; this is the fallback, and it is what
#: keeps a fallback arm from silently becoming the FIRST family's
#: architecture.
FAMILY_ARCHITECTURE: dict[str, tuple[str, str]] = {
    YOLO11_SUFFIX: ("yolo11_p2", "none"),
}

#: The Phase R, step R4 AI-TOD arms: the same tile-mix recipe, on AI-TOD.
#:
#: AI-TOD's images are 800x800 NATIVE, so a tile of an AI-TOD image is a
#: crop of an 800-px image and is never upsampled - the crop carries the
#: dataset's own pixels at the dataset's own resolution.  The training
#: size is the same 736 px as the VisDrone arms, and the matched-cost
#: controls (``stock_736aitod``, ``p2_672aitod``) exist at the same
#: sizes, so the comparison is like-for-like.
TILEMIX_AITOD_DATA = (ROOT / "datasets" / "aitod_phaseD"
                      / "train_tilemix" / "data.yaml")

#: The AI-TOD tile-mix arms.
TILEMIX_AITOD_ARMS = {"tilemix_736aitod", "tilemix_ctrl_736aitod"}

VARIANT_NAMES = list(VARIANTS) + [
    f"{v}{AITOD_SUFFIX}" for v in VARIANTS if not v.endswith(FOG_SUFFIX)
] + [
    f"{v}{VEDAI_SUFFIX}" for v in VARIANTS if not v.endswith(FOG_SUFFIX)
    and not v.endswith(AITOD_SUFFIX)
] + [
    f"{v}{UAVDT_SUFFIX}" for v in VARIANTS if not v.endswith(FOG_SUFFIX)
    and not v.endswith(AITOD_SUFFIX) and not v.endswith(VEDAI_SUFFIX)
] + [
    f"{v}{MIXED_SUFFIX}" for v in VARIANTS
    if not v.endswith(FOG_SUFFIX) and not v.endswith(AITOD_SUFFIX)
]


def resolve_variant(variant: str) -> tuple[tuple, Path]:
    """Split a variant name into its architecture and its dataset yaml.

    Returns:
        ``(VARIANTS[base], data_yaml)``.  The dataset yaml is chosen by the
        suffix:

        * no suffix -> VisDrone (clean),
        * ``aitod`` -> the AI-TOD subset (Phase D),
        * ``_fog``  -> the fog-rendered VisDrone training split (Phase E),
        * ``_mixed`` -> the mixed-weather VisDrone training split (clear +
          fog + rain), where the scene condition actually varies.

    The architecture and gate come from the *base* name in every case, so
    ``haar_static_fog`` is the ``haar_static`` model trained on fog, and
    ``haar_static`` is the same model trained on clean images.

    THE TWO SUFFIX AXES ARE INDEPENDENT
    ------------------------------------
    ``yolo11`` names the DETECTOR FAMILY and ``aitod`` names the DATASET.
    They can be combined (``tilemix_736yolo11aitod``), so they cannot be
    resolved by a chain of ``endswith`` tests in one fixed order: the
    order decides which axis is stripped first, and a wrong order makes
    the architecture come out as the WRONG FAMILY.

    That is not hypothetical: the first version of this function tested
    ``aitod`` before ``yolo11``, so ``tilemix_736yolo11`` fell through to
    the plain branch and resolved to the **YOLOv12** P2 architecture - a
    "second detector family" arm that was secretly the first family
    again.  The axes are therefore resolved EXPLICITLY here: strip every
    known dataset suffix, then every known family suffix, and look the
    two bases up separately.
    """
    # ---- axis 1: the DATASET suffix ----
    dataset_suffix = ""
    data = DATA
    base = variant
    for suffix, yaml_path in ((AITOD_SUFFIX, AITOD_DATA),
                               (VEDAI_SUFFIX, VEDAI_DATA),
                               (UAVDT_SUFFIX, UAVDT_DATA),
                               (MIXED_SUFFIX, MIXED_DATA),
                               (FOG_SUFFIX, FOG_DATA)):
        if variant.endswith(suffix):
            dataset_suffix = suffix
            base = variant[: -len(suffix)]
            data = yaml_path
            break

    # ---- axis 2: the FAMILY suffix ----
    #
    # The family is looked up as the WHOLE remaining name first, because
    # the second family's arms are registered in ``VARIANTS`` under their
    # own names (``tilemix_736yolo11`` -> the YOLO11 P2 architecture).
    # Stripping the suffix first and then looking up the remainder would
    # find ``tilemix_736`` - the YOLOv12 arm - and the "second detector
    # family" would be the first family again.
    #
    # The suffix is stripped only as a FALLBACK, for a family arm that is
    # not registered under its own name, and then the family is applied
    # as an OVERRIDE on the architecture kind.
    family_suffix = ""
    if base not in VARIANTS and base.endswith(YOLO11_SUFFIX):
        family_suffix = YOLO11_SUFFIX
        base = base[: -len(YOLO11_SUFFIX)]

    if base not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r} (base {base!r})")

    kind, gate = VARIANTS[base]
    if family_suffix:
        kind, gate = FAMILY_ARCHITECTURE[family_suffix]
    # ---- the tile-mix splits ----
    #
    # The tile-mix arms are the ones that train on the rendered
    # full-images-plus-crops split.  Which split that is depends on the
    # DATASET axis, and the family does not change it: the tile-mix
    # split is a property of the DATA, so the second family trains on
    # byte-identical images to the first.
    if dataset_suffix == AITOD_SUFFIX and variant in TILEMIX_AITOD_ARMS:
        # The Phase R, step R4 AI-TOD tile-mix arms: the tile-mix
        # split rendered on AI-TOD (800x800 NATIVE, so the crops carry
        # the dataset's own pixels and are never upsampled).
        return (kind, gate), TILEMIX_AITOD_DATA
    if variant in TILEMIX_ARMS or variant in TILEMIX_YOLO11_ARMS:
        # The Phase R, step R1 arms: the tile-mix TRAINING images, and the
        # CLEAN validation split, so the per-epoch metric is comparable
        # with every other arm in the study.
        return (kind, gate), TILEMIX_DATA

    if dataset_suffix == AITOD_SUFFIX:
        return (kind, gate), AITOD_DATA
    if dataset_suffix == VEDAI_SUFFIX:
        return (kind, gate), VEDAI_DATA
    if dataset_suffix == UAVDT_SUFFIX:
        return (kind, gate), UAVDT_DATA
    if dataset_suffix == MIXED_SUFFIX:
        return (kind, gate), MIXED_DATA
    if dataset_suffix == FOG_SUFFIX:
        return (kind, gate), FOG_DATA
    if variant in BOXDOWN_ARMS:
        # The box-downsampled control arm: the stock architecture, the
        # stock validation split, and the box-downsampled TRAINING images.
        return (kind, gate), BOXDOWN_DATA
    return (kind, gate), data


def build_model(variant: str, nc: int = 10):
    """Build the OFSW-Net variant as an Ultralytics ``DetectionModel``."""
    from ofsw.build import (build_competitor_model, build_haar_model,
                             build_haarpar_model, build_p2_model,
                             build_p2haarpar_model)

    kind, gate = resolve_variant(variant)[0]
    if kind == "haarstem":
        # Phase O: the lossless Haar stem.  ``gate`` selects the arm:
        # "haar" is the method, "s2d" is the pixel-unshuffle control that
        # isolates the Haar basis, and "boxdown" is the stock model for
        # the box-downsampled control arm.
        from ofsw.haarstem import build_boxdown_model, build_haarstem_model

        if gate == "boxdown":
            return build_boxdown_model(nc=nc)
        return build_haarstem_model(kind=gate, levels=2, nc=nc)
    if kind == "p2":
        return build_p2_model(WEIGHTS, nc=nc)
    if kind == "yolo11_p2":
        # The second family's P2 REFERENCE.  It starts from ``yolo11s.pt``
        # on the project's own YOLO11 P2 architecture.
        from ofsw.p11haarstem import build_yolo11_p2_model

        return build_yolo11_p2_model(WEIGHTS_YOLO11, nc=nc)
    if kind == "yolo11_p2_haarstem":
        # The second family's stem arm.  The reference is built FIRST and
        # its weights are copied into the stem model, exactly as for the
        # YOLOv12 arm, so the two differ ONLY in layer 0 - otherwise the
        # comparison would measure two different random P2 necks.
        from ofsw.p11haarstem import build_yolo11_p2_haarstem_model

        return build_yolo11_p2_haarstem_model(mode=gate, nc=nc,
                                              weights=WEIGHTS_YOLO11)
    if kind == "p2_haarstem":
        # Phase P: the P2 head behind the lossless stem.
        #
        # The stem model is built with the P2 REFERENCE as its weight
        # source, so the two models differ ONLY in layer 0.  That matters
        # because the P2 head's layers are not in the pretrained
        # checkpoint: they are randomly initialised, and two separately
        # built P2 models would have DIFFERENT random necks.  The
        # reference is therefore built FIRST and its weights are copied
        # into the stem model, so the arms start from the same
        # initialisation and the only difference at epoch 0 is the stem.
        from ofsw.p2haarstem import build_p2_haarstem_model

        return build_p2_haarstem_model(mode=gate, nc=nc, weights=WEIGHTS)
    if kind in ("p2slim", "p2side32", "p2side48"):
        from ofsw.p2cheap import build_cheap_p2_model

        return build_cheap_p2_model(kind, WEIGHTS, nc=nc)
    if kind == "p2haarpar":
        return build_p2haarpar_model(WEIGHTS, stages="p2p3", gate=gate, nc=nc)
    if kind == "p2haarpar_p2p3p4":
        return build_p2haarpar_model(WEIGHTS, stages="p2p3p4", gate=gate, nc=nc)
    if kind == "p2haarpar_all":
        return build_p2haarpar_model(WEIGHTS, stages="all", gate=gate, nc=nc)
    if kind == "competitor":
        return build_competitor_model(WEIGHTS, module=gate, stages="p2p3", nc=nc)
    if kind == "stock":
        from ultralytics.nn.tasks import DetectionModel

        from ofsw.build import _transfer

        model = DetectionModel("yolo12s.yaml", nc=nc, verbose=True)
        _transfer(model, WEIGHTS)
        return model
    if kind == "yolov10s":
        # The SOTA comparison arm (gap G1).  It is built from its OWN
        # public checkpoint - ``yolov10s.pt`` - so the arm starts from a
        # released model rather than from scratch, and it is NOT built from
        # ``yolo12s.pt`` like every other arm.
        #
        # The class count is set by REBUILDING the head rather than by
        # loading the checkpoint and hoping the head matches: the released
        # weights carry COCO's 80 classes and the study's dataset has 10,
        # so the head has to be replaced.  Ultralytics' own ``nc`` handling
        # is used so the replacement is the same one every other arm gets.
        from ultralytics.nn.tasks import DetectionModel

        model = DetectionModel("yolov10s.yaml", nc=nc, verbose=True)
        from ofsw.build import _transfer as _transfer_yolov10

        _transfer_yolov10(model, WEIGHTS_YOLOV10S)
        return model
    if kind == "haarpar":
        return build_haarpar_model(WEIGHTS, stages="p2p3", gate=gate, nc=nc)
    return build_haar_model(WEIGHTS, stages="p2p3", gate=gate, nc=nc)


def _architecture_types(model) -> dict:
    """Count the module types that tell the detector families apart."""
    counts: dict[str, int] = {}
    for m in model.modules():
        t = type(m).__name__
        counts[t] = counts.get(t, 0) + 1
    return counts


#: Marker modules per family.  YOLO11 has C3k2 and C2PSA and no A2C2f;
#: YOLOv12 has A2C2f.  C2f appears in neither built model, so it is not
#: used as a marker.
_FAMILY_MARKERS = {
    "yolo11": {"need": ("C3k2", "C2PSA"), "forbid": ("A2C2f",)},
    "yolo12": {"need": ("A2C2f",), "forbid": ()},
}


def _check_architecture(variant: str, model) -> None:
    """Print the module types and abort if they are the wrong family.

    The expected family comes from the variant's architecture kind, not
    from its name: ``yolo11_p2`` is the YOLO11 family and every other kind
    is the project's YOLOv12-s family.  This runs before epoch 1 so a
    mislabelled or mis-wired arm can never train 100 epochs again.
    """
    kind = resolve_variant(variant)[0][0]
    family = "yolo11" if kind.startswith("yolo11") else "yolo12"
    counts = _architecture_types(model)
    print(f"[arch-check] {variant}: family expected {family}; "
          f"markers " + ", ".join(f"{k}={counts.get(k, 0)}"
                                 for k in ("C3k2", "C2PSA", "SPPF", "A2C2f")),
          flush=True)
    rule = _FAMILY_MARKERS[family]
    problems = [f"missing {k}" for k in rule["need"] if counts.get(k, 0) == 0]
    problems += [f"has forbidden {k}" for k in rule["forbid"] if counts.get(k, 0)]
    if problems:
        raise SystemExit(
            f"[arch-check] ABORT {variant}: expected the {family} family "
            f"but the built model " + ", ".join(problems))


def make_trainer(variant: str, extend_epochs: int | None = None,
                 patience: int | None = None,
                 nwd_c: float | None = None):
    """Return a ``DetectionTrainer`` subclass that builds our variant.

    ``nwd_c`` selects the NWD tiny-box loss (Phase M Step 1): when given,
    the model's ``init_criterion`` is overridden to return
    :class:`ofsw.nwd.NwdDetectionLoss` with that constant instead of the
    stock ``v8DetectionLoss``.  The override is on ``init_criterion`` -
    not a pre-built criterion - so the loss is still created lazily on
    the training device, exactly like the stock one.

    ``extend_epochs`` is the number of epochs to train for when the run is
    CONTINUED past the protocol's 100.  It is applied here, in the
    trainer's ``__init__``, because Ultralytics' ``check_resume``
    REPLACES ``self.args`` with the checkpoint's saved args - so an epoch
    count passed on the command line would be reset to the checkpoint's 100
    and a run asked to continue to 200 would stop at 100 again.

    ``patience`` is the early-stopping patience, and it has to be applied
    in the same place for the same reason.  ``check_resume`` restores the
    checkpoint's ``args``, which include its ``patience`` (30), so a
    continued run asked for ``--patience 0`` would silently get the
    checkpoint's patience back - and would be cut short by the very rule
    this continuation exists to escape.  The patience that is actually in
    force is printed, so a resumed run's log says which rule it ran under.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.data.build import build_dataloader
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    class OFSWDetectionTrainer(DetectionTrainer):
        """Official detection trainer with a different model builder."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if extend_epochs is not None and extend_epochs > self.args.epochs:
                print(f"[ofsw] continuing to {extend_epochs} epochs "
                      f"(checkpoint was trained for {self.args.epochs})",
                      flush=True)
                self.args.epochs = extend_epochs
                # ``self.epochs`` MUST be updated as well, and this is easy to
                # miss: ``BaseTrainer.__init__`` sets ``self.epochs =
                # self.args.epochs`` and then STOPS using ``self.args.epochs``
                # for the schedule.  Everything that matters reads
                # ``self.epochs``:
                #
                #   * the LR schedule: ``self.lf = lambda x: max(1 - x /
                #     self.epochs, 0) * ...`` - a LINEAR decay over
                #     ``self.epochs``;
                #   * the loop's stop condition: ``final_epoch = epoch + 1 >=
                #     self.epochs``;
                #   * the mosaic-closing point: ``epoch == (self.epochs -
                #     self.args.close_mosaic)``;
                #   * the optimizer's iteration count.
                #
                # So setting only ``self.args.epochs`` leaves ``self.epochs``
                # at the checkpoint's 100, and a run asked to continue to 250
                # STOPS AT 100 AGAIN - it trains epochs 100..100 and finishes.
                # The run looks complete, writes its manifest, and the queue
                # records it as done; the AI-TOD table then reports 100-epoch
                # numbers for runs that were asked for 250.
                self.epochs = extend_epochs
            if patience is not None:
                # ``check_resume`` has just replaced ``self.args`` with the
                # checkpoint's saved args, which carry the checkpoint's own
                # patience (30).  A continued run asked for ``--patience 0``
                # would get that patience back and be cut short by the very
                # rule the continuation exists to escape, so it is reapplied
                # here.
                actual = getattr(self.args, "patience", None)
                if actual != patience:
                    print(f"[ofsw] patience {actual} -> {patience} "
                          f"(the checkpoint's patience was restored by "
                          f"check_resume)", flush=True)
                    self.args.patience = patience
            # Make the ``time`` column CUMULATIVE across a resume.
            #
            # Ultralytics fires ``on_train_start`` through
            # ``run_callbacks``, so a METHOD with that name would never be
            # called - the offset has to be registered as a CALLBACK.
            self.add_callback("on_train_start", _cumulative_time_callback)

        def get_validator(self):
            """Return a validator that validates with the training batch size.

            Ultralytics builds the validation dataloader with
            ``batch_size * 2`` (trainer.py line 295).  With a training batch
            of 16 that is 32 images per validation batch, and the P2 model -
            which has a stride-4 detection head, so 34,000 anchors against
            the stock model's 8,400 - does not fit that in VRAM.  The three
            AI-TOD validation images that carry more than 300 objects make it
            worse.

            When the assignment does not fit, ``TaskAlignedAssigner`` catches
            the CUDA OOM and silently computes the assignment ON THE CPU
            instead.  The run does not fail and nothing in the output says the
            numbers came from a different numerical path than every other
            variant's - but the CPU path is roughly ten times slower, and the
            P2 model was the only one to take it.

            The validation batch size changes only how many images are
            processed at once; it does not change the metrics.  It is pinned
            to the training batch size so that every variant validates the
            same way.
            """
            return super().get_validator()

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            """Build the dataloader, keeping the validation batch at the
            training batch size.

            See :meth:`get_validator` for why the batch is not doubled.

            The worker count is also pinned.  Ultralytics uses
            ``self.args.workers * 2`` for the validation dataloader, so with
            ``workers=4`` that would be 8 - 4 train workers plus 8 validation
            workers per run, 12 in all, and three concurrent runs held the
            62 GB of RAM on the machine at 53 GB before the kernel OOM killer
            ended one of them.  The validation dataloader gets the same number
            of workers as the training one.
            """
            if mode == "val":
                batch_size = self.batch_size
                workers = self.args.workers
                with torch_distributed_zero_first(rank):
                    dataset = self.build_dataset(dataset_path, mode, batch_size)
                return build_dataloader(dataset, batch_size, workers, shuffle=False,
                                        rank=-1)
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = build_model(variant, nc=self.data["nc"])
            # Architecture assertion before epoch 1.  The run NAME is not
            # evidence of the family: a "_yolo11" arm has trained with a
            # YOLOv12-s architecture in a past scare, and the only ground
            # truth is the module types of the built model.  The expected
            # family is derived from the variant's architecture kind, and
            # a mismatch aborts the run instead of training the wrong one.
            _check_architecture(variant, model)
            if nwd_c is not None:
                # Phase M Step 1: NWD tiny-box loss.  The override is on
                # ``init_criterion`` - not a pre-built criterion - so the
                # loss is created lazily on the training device, exactly
                # like the stock one.
                #
                # The override is CLASS-LEVEL and the constant rides on
                # the model as an ordinary instance attribute, and that is
                # not a style choice - it is what makes the checkpoint
                # readable.  The first version bound a method onto the
                # INSTANCE with ``types.MethodType``.  Pickle serialises a
                # bound method as ``(getattr, (obj, func.__name__))``: it
                # stores the function's name, not the attribute it is
                # bound to, and it stores the bound method on the INSTANCE
                # - so the rebuilt model came back with no
                # ``init_criterion`` at all and every NWD checkpoint was
                # an unreadable artefact.  Not evaluated, not exported,
                # not checked.
                #
                # With the override on the class and the constant on the
                # instance, the checkpoint carries ``_nwd_c`` as ordinary
                # state, and the class-level method rebuilds the criterion
                # from it.  See ``ofsw.nwd.install_pickle_shim``, which
                # installs the class-level override and repairs the
                # checkpoints already written with the old scheme.
                from ofsw.nwd import install_pickle_shim

                install_pickle_shim()
                model._nwd_c = float(nwd_c)
                print(f"[ofsw] NWD loss active (C={nwd_c:.1f} px, w=0.5)",
                      flush=True)
            # On a RESUME, Ultralytics calls this with the checkpoint's
            # weights (the EMA of the interrupted run).  Our ``build_model``
            # deliberately ignores that argument and starts from
            # ``yolo12s.pt``, because the whole point of the Haar variants is
            # that they are fitted to the pretrained convolution.  But on a
            # resume the pretrained start is WRONG: it throws away the
            # weights the interrupted run had already trained and restarts
            # the run from the beginning's behaviour, while the epoch
            # counter, the optimizer state and the EMA keep going - so the
            # run would silently be a different model than its own history.
            #
            # The fix is to load the checkpoint's weights ON TOP of the model
            # we just built.  ``BaseModel.load`` intersects the two state
            # dicts and loads with ``strict=False``, so any key that the
            # checkpoint does not have keeps its freshly-built value, and the
            # four gate tensors are restored exactly.
            if weights is not None and getattr(self, "resume", False):
                model.load(weights, verbose=verbose)
            return model

    return OFSWDetectionTrainer


def _cumulative_time_callback(trainer) -> None:
    """Make the ``time`` column of ``results.csv`` cumulative across a resume.

    Ultralytics writes the ``time`` column of ``results.csv`` as
    ``time.time() - self.train_time_start``, and ``train_time_start`` is
    reset to ``time.time()`` in ``BaseTrainer._setup_train`` on every
    process start.  So a run that was interrupted at epoch 60 and resumed
    wrote ``time`` restarting from 0 - the compute table then reported 40 %
    of the real cost for that run, and any comparison of "hours per
    variant" was meaningless.

    The cumulative time of the interrupted run is recoverable from its
    ``results.csv``.  We subtract it from ``train_time_start`` so that
    ``time`` continues from where it stopped instead of restarting from
    zero.

    The offset is computed with ``ofsw.timing``, which sums the monotonic
    segments of the ``time`` column.  Reading only the LAST row would be
    wrong for a run that was resumed twice: the last row holds the cost of
    the final segment alone (154 s for ``haar_static_s0``), while the true
    total is 6400 s.

    The offset is idempotent: if the CSV cannot be read the offset is 0 and
    the behaviour is the old one (no silent guessing).
    """
    offset = _cumulative_offset_seconds(trainer.save_dir)
    if offset:
        trainer.train_time_start -= offset
        trainer.cumulative_time_offset_s = offset
        print(f"[ofsw] cumulative time offset: +{offset:.1f}s "
              f"(this run continues an earlier one)", flush=True)


def _cumulative_offset_seconds(save_dir) -> float:
    """Seconds already spent on this run before the current process started.

    Computed with ``ofsw.timing``, which sums the monotonic segments of
    the ``time`` column of ``results.csv`` in ``save_dir``.  That handles a
    run that was resumed more than once, where the last row holds only the
    cost of the final segment.

    Returns 0.0 when there is no CSV, when it has no ``time`` column, or
    when the value cannot be parsed - in every one of those cases the run
    simply starts its clock from zero, which is the old behaviour, and no
    number is invented.
    """
    csv_path = Path(save_dir) / "results.csv"
    if not csv_path.exists():
        return 0.0
    return cumulative_seconds(csv_path)


def _common_kwargs(args) -> dict:
    return dict(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        mosaic=1.0,
        close_mosaic=10,
        scale=0.3,
        degrees=0.0,
        shear=0.0,
        translate=0.1,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mixup=0.0,
        copy_paste=0.0,
        # The evaluator settings come from the single source of truth in
        # ``ofsw.evaluator``.  The training runs used to take Ultralytics'
        # default NMS IoU of 0.7, while the weather evaluator used the
        # protocol's 0.6 - so the Phase B table and the Phase E table were
        # measured with two different evaluators and could not be compared.
        # Every run from now on uses the protocol's settings.
        conf=EVAL_CONF,
        iou=EVAL_IOU,
        max_det=EVAL_MAX_DET,
        # The patience rule is the protocol's (30), UNLESS the caller
        # overrides it.
        #
        # It has to be overridable because the patience rule is what made
        # the AI-TOD table incomparable: it fired while SEVEN of the
        # fifteen AI-TOD runs were still improving (measured slope over
        # the last 30 epochs they ran: +0.001 to +0.010 mAP50-95 per 30
        # epochs, against the +0.0005 the protocol itself calls "real
        # headroom left").  A run cut while still climbing is compared
        # against a run that got the full schedule, and the difference
        # between them is then a property of the epoch count rather than
        # of the architecture.
        #
        # ``patience=0`` means "no early stopping" in Ultralytics:
        # ``EarlyStopping.__init__`` does ``self.patience = patience or
        # float("inf")``, so 0 becomes infinity and the run always
        # completes its epoch budget.  That is what "the same epoch budget
        # for every variant" has to mean.
        patience=(args.patience if args.patience is not None else PATIENCE),
        seed=args.seed,
        # The dataloader worker count is limited deliberately.
        #
        # Ultralytics computes the number of workers as
        # ``nw = min(os.cpu_count() // max(torch.cuda.device_count(), 1),
        # workers)``.  On this machine that is ``min(80 // 3, 8) = 8``, so
        # EVERY training run spawns 8 train workers AND 8 validation workers
        # (the validator builds its own dataloader) - 16 processes per run.
        # The AI-TOD images are 800x800 PNGs, and each worker prefetches a
        # whole batch of them, so a worker holds roughly 450 MB of decoded
        # tensors.  Three concurrent runs therefore held
        # 3 x 16 x 450 MB = 21 GB in workers ALONE, on top of ~17 GB of
        # resident memory in each trainer process: ~53 GB against a 62 GB
        # machine.
        #
        # The kernel OOM killer ended the third run with SIGKILL (the queue
        # reported "FAIL(-9)"), and it did so silently: the run directory kept
        # a partial results.csv, so the next queue start RESUMED it from a
        # checkpoint and carried on, and the study carried on with a missing
        # seed.
        #
        # The worker count is not a hyperparameter: it does not change the
        # data order, the augmentation or the arithmetic, only how fast the
        # batches arrive.  The protocol (section 2) does not mention it.  Four
        # workers per dataloader keeps three concurrent runs inside the
        # machine's memory while still keeping the GPUs fed.
        workers=args.workers,
        device=args.device,
        project=str(RUNS),
        name=args.name,
        exist_ok=True,
        plots=True,
        val=True,
        deterministic=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANT_NAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default=str(DATA),
                    help="dataset yaml; used to train on a rendered fog set")
    ap.add_argument("--resume", default=None,
                    help="checkpoint to resume from; restarts the run at the "
                         "epoch it stopped at, keeping the optimizer and EMA state")
    ap.add_argument("--extend-epochs", type=int, default=None,
                    help="continue a resumed run to this many epochs. The "
                         "AI-TOD runs were still improving at epoch 100 (best "
                         "epoch 95, 96 and 100 for the three seeds), so the "
                         "100-epoch protocol under-trains them. This survives "
                         "Ultralytics' check_resume, which would otherwise "
                         "restore the checkpoint's own epoch count.")
    ap.add_argument("--patience", type=int, default=None,
                    help="override the early-stopping patience. 0 means NO "
                         "early stopping (Ultralytics turns 0 into infinity), "
                         "so the run always completes its whole epoch budget. "
                         "The patience rule stopped several AI-TOD runs while "
                         "they were still improving, so a table that compares "
                         "them against runs that got the full budget compares "
                         "epoch counts rather than architectures.")
    ap.add_argument("--workers", type=int, default=4,
                    help="dataloader workers. Not a hyperparameter - it does "
                         "not change the data order, the augmentation or the "
                         "arithmetic, only how fast the batches arrive. It "
                         "is kept low because three concurrent runs with "
                         "Ultralytics' default of 8 (plus 8 more for the "
                         "validator) held the machine's 62 GB of RAM at 53 GB "
                         "and the kernel OOM killer ended one of them.")
    args = ap.parse_args()

    # The ``aitod`` suffix picks the Phase D dataset unless --data overrides.
    if args.data == str(DATA):
        args.data = str(resolve_variant(args.variant)[1])
    args.data = Path(args.data)
    if not args.data.exists():
        raise SystemExit(f"dataset yaml not found: {args.data}")

    if args.name is None:
        args.name = f"{args.variant}_s{args.seed}"

    # Refuse to start if the run directory already exists.  A second start
    # into an existing directory silently SHARED it: the "YOLO11 s1" method
    # run was resumed mid-run at epoch 24 into its own directory and its
    # epoch-92 best.pt was overwritten by the resume's final save, and a
    # later launch with the same name would have overwritten it again.
    # ``exist_ok=True`` is still passed to Ultralytics for the resumed run,
    # which legitimately reuses its own directory, but a fresh run may not.
    _run_dir = RUNS / args.name
    if _run_dir.exists() and not args.resume:
        raise SystemExit(
            f"run directory already exists: {_run_dir}\n"
            f"refusing to start - pass a new --name (e.g. "
            f"{args.name}_retrain) instead of reusing it")

    # Phase M Step 1 per-arm defaults.  The queue file has no imgsz/batch
    # columns, so the size arms carry their size in the VARIANT NAME and
    # the default is applied here.  An explicit CLI override still wins:
    # the default is only applied when the arg still holds the protocol
    # default, so a manual `--imgsz 640 --batch 16` debug run is possible.
    #
    # The BATCH depends on the ARCHITECTURE, and the reason is measured
    # VRAM, not caution.  Peak training memory on a 24 GB card:
    #
    #     P2   1024px  b2 =  5.0 GB   b4 =  9.9 GB   b8 = 19.8 GB
    #     P2    800px  b4 =  5.8 GB   b8 = 11.5 GB
    #     P2    640px  b4 =  3.6 GB
    #
    # At 1024px the P2 head has 34,000 anchors, so batch 8 would sit at
    # 19.8 GB of a 24 GB card - with the validator's own batch on top,
    # that is the CUDA OOM that killed the first Phase D attempt.  So the
    # P2 size arms use batch 4 at 1024 and batch 8 at 800, while the
    # stock arms (no P2 head, far fewer anchors) can afford 6 and 12.
    #
    # Both arms of a comparison get the SAME image size and the SAME
    # batch rule - the batch is a hardware limit, not a knob - so the
    # stock-vs-P2 comparison at a given size stays like-for-like.
    _SIZE_DEFAULTS = {
        "stock_800": (800, 12),
        # Phase Q: the matched-cost controls.  The batch follows the same
        # rule the other size arms use - it is a hardware limit read off
        # the measured VRAM footprint, not a knob.  ``stock_800`` ran at
        # batch 12 in 15.4 GB and ``p2_800`` at batch 8 in 20.4 GB, and
        # both of these sizes are SMALLER than 800 px, so those batches
        # fit with room to spare.
        "stock_736": (736, 12),
        "p2_672": (672, 8),
        # Phase R, step R1: the tile-mix arms.  They run at 736 px - the
        # TRAINING size - and with the P2 architecture's own batch rule
        # at that size (8, the same as ``p2_672``), because the batch
        # changes the effective learning rate schedule and the
        # augmentation's random state, so a different batch would make
        # this a different training run.  The P2 head is required: the
        # tile pass serves tiny objects, and the stock architecture has
        # no stride-4 head to see them.
        "tilemix_736": (736, 8),
        "tilemix_ctrl_736": (736, 8),
        # The AI-TOD tile-mix arms: the same 736 px and the same P2 batch
        # rule as their VisDrone counterparts, so the two datasets'
        # arms differ only in the dataset.
        "tilemix_736aitod": (736, 8),
        "tilemix_ctrl_736aitod": (736, 8),
        # The SECOND FAMILY's tile-mix arms: the same 736 px and the same
        # batch rule, so the family comparison is like-for-like with the
        # YOLOv12 arms.
        "tilemix_736yolo11": (736, 8),
        "tilemix_ctrl_736yolo11": (736, 8),
        # The SOTA comparison arm (gap G1): 736 px - the CONTROL's own
        # input size, chosen by measurement (PROTOCOL.md 10.60) so the
        # comparison table's three rows differ in one respect each.  The
        # batch is the control's own batch at that size (12), so the
        # effective learning-rate schedule is the same too.
        "yolov10s": (736, 12),
        "stock_1024": (1024, 6),
        "p2_800": (800, 8),
        "p2_1024": (1024, 4),
        # Phase O: the Haar-stem arms.
        #
        # The stem's total stride is 4, so a 1280-px image reaches the
        # backbone as a 320-px grid - the SAME grid stock has at 640 px.
        # The stem's activations are therefore the size of a 640-px run's,
        # and the extra cost is the stem's own expansion convolution on 48
        # channels at the 320-px grid.  So the memory is close to a 640-px
        # stock run (batch 16), and the batch here is set from the
        # MEASURED footprint, not from the input pixels.
        #
        # The batch is deliberately the SAME as the stock arm's at the
        # same nominal size where the comparison demands it, because the
        # batch changes the effective learning rate schedule and the
        # augmentation's random state - so a different batch is a
        # different training run, not just a different memory setting.
        "haarstem_1280": (1280, 6),
        "haarstem_1024": (1024, 6),
        "s2d_1280": (1280, 6),
        # Phase P: the P2 head behind the stem.
        #
        # The stem's total stride is 4, so a 1280-px image reaches the
        # backbone as a 320-px grid.  But the P2 head DETECTS on the
        # stride-8 grid, which at 1280 px is 160x160 - the SAME spatial
        # size as plain P2's P2 level at 640 px.  So the activations are
        # the size of a 640-px P2 run's, not of a 1280-px one, even
        # though the INPUT is 1280 px.
        #
        # The measured footprint of plain P2 at 640 px is 3.6 GB at batch
        # 4, and the P2 head's anchors are what dominate memory.  The
        # Phase P arms therefore use the SAME batch as the plain P2
        # reference: the batch changes the effective learning rate
        # schedule and the augmentation's random state, so a different
        # batch would make the comparison against the P2 reference a
        # comparison of two different training runs.
        #
        # The batch is also deliberately the same as the Phase O
        # haarstem_1280 arm's (6), so the stem-only and stem+P2 arms
        # differ in the HEAD and in nothing else.
        "p2_haarstem_1280": (1280, 6),
        "p2_s2d_1280": (1280, 6),
        # The second family's arms are at 1280 px with batch 6 too, so the
        # family comparison is like-for-like AND comparable with the
        # YOLOv12 one.
        "yolo11_p2_1280": (1280, 6),
        "yolo11_p2_haarstem_1280": (1280, 6),
        # The second family's matched-cost control: 672 px, the size at
        # which the plain YOLO11 P2 measures 31.86 GFLOPs against the
        # stem's 31.62.  The batch follows the P2 head's own rule at that
        # size (8), the same as ``p2_672``, so the family comparison is
        # like-for-like.
        "yolo11_p2_672": (672, 8),
        # The box-downsampled control runs the STOCK architecture on
        # 640-px images, so its batch is stock's 640-px batch.
        "stock_boxdown_1280": (640, 16),
    }
    # The size suffix is matched on the BASE name, not on the whole
    # variant name.
    #
    # The dataset suffix comes AFTER the size suffix
    # (``stock_800aitod`` is the 800-px stock model on AI-TOD), so
    # ``endswith("_800")`` is FALSE for it - and an AI-TOD size arm would
    # have been trained at 640 px while its VisDrone counterpart was
    # trained at 800, which is exactly the asymmetry the fairness rule
    # forbids.  The comparison the AI-TOD size arm exists to make
    # (stock at 640 vs stock at 800, both on AI-TOD) would then have
    # compared a 640-px model against a 640-px model.
    _base = args.variant
    for _sfx in (AITOD_SUFFIX, VEDAI_SUFFIX, UAVDT_SUFFIX, MIXED_SUFFIX, FOG_SUFFIX):
        if _base.endswith(_sfx):
            _base = _base[: -len(_sfx)]
            break
    for _suffix, (_size, _batch) in _SIZE_DEFAULTS.items():
        if _base.endswith(_suffix):
            if args.imgsz == IMGSZ:
                args.imgsz = _size
            if args.batch == BATCH:
                args.batch = _batch
            print(f"[ofsw] size arm {args.variant}: imgsz={args.imgsz} "
                  f"batch={args.batch}", flush=True)
            break

    # Phase M Step 1 NWD arm: blend constant scales with the image size,
    # because the same normalized box covers more pixels at 800/1024 px.
    nwd_c = None
    if "_nwd" in args.variant:
        from ofsw.nwd import NWD_C_AT_640

        nwd_c = NWD_C_AT_640 * args.imgsz / IMGSZ
        print(f"[ofsw] NWD arm {args.variant}: C={nwd_c:.1f} px "
              f"at imgsz={args.imgsz}", flush=True)

    from ultralytics import YOLO

    kwargs = _common_kwargs(args)
    if args.resume:
        # Resume keeps the optimizer state, the EMA and the epoch counter, so
        # a run that was interrupted does not have to start over.
        #
        # The model object passed to ``YOLO`` must BE the checkpoint: in
        # ``ultralytics/engine/model.py`` the resume argument is replaced by
        # ``self.ckpt_path``, i.e. by the path of the model the YOLO object
        # was built from.  Building the YOLO object from the placeholder
        # weights (``yolo12s.pt``) therefore made the trainer resume from
        # ``yolo12s.pt`` instead of from the checkpoint, and ``check_resume``
        # then failed on a checkpoint that has no ``train_args``.
        ckpt = Path(args.resume)
        if not ckpt.exists():
            raise SystemExit(f"resume checkpoint not found: {ckpt}")
        print(f"[ofsw] resuming {args.name} from {ckpt}")
        kwargs["resume"] = str(ckpt)
        # The run name must survive: ``check_resume`` restores the config
        # from the checkpoint, including its original save directory.
        kwargs["name"] = args.name
        model = YOLO(str(ckpt))
        model.train(trainer=make_trainer(args.variant, args.extend_epochs,
                                         args.patience, nwd_c),
                    **kwargs)
    else:
        model = YOLO(str(WEIGHTS))  # placeholder; the trainer builds the real model
        model.train(trainer=make_trainer(args.variant, args.extend_epochs,
                                         args.patience, nwd_c),
                    **kwargs)

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    variant_kind, variant_gate = resolve_variant(args.variant)[0]
    manifest = {
        "name": args.name,
        "variant": args.variant,
        "architecture": variant_kind,
        "gate": variant_gate,
        "seed": args.seed,
        "device": args.device,
        "epochs": args.extend_epochs or args.epochs,
        # The patience that was actually in force.  It is recorded because
        # the epoch budget is only meaningful together with the rule that
        # was allowed to cut a run short: a run with patience=30 that
        # stopped at epoch 89 and a run with patience=0 that stopped at
        # epoch 250 are NOT comparable, and this field is what makes that
        # visible in the table.
        "patience": (args.patience if args.patience is not None else PATIENCE),
        "imgsz": args.imgsz,
        "batch": args.batch,
        # Phase M Step 1: the training-only trick this run used, or
        # "none".  The architecture field still says stock/P2 (the
        # checkpoint IS that architecture), and this field says how it
        # was trained - so the table can pair each arm with the baseline
        # that got the same trick.
        "loss": ("nwd" if nwd_c is not None else "none"),
        "nwd_c": nwd_c,
        # The checkpoint this arm's ARCHITECTURE was actually built from.
        #
        # This was hardcoded to ``WEIGHTS`` (yolo12s.pt) for every arm,
        # which is wrong for the SECOND detector family: the YOLO11 arms
        # are built from ``yolo11s.pt`` (``ofsw.train.WEIGHTS_YOLO11``),
        # so their manifests claimed a YOLOv12 checkpoint they never
        # loaded.  The field is the audit trail for "which pretrained
        # model did this arm start from", and an audit trail that is
        # wrong on some arms is worse than none - it is what made the
        # YOLO11 arms look like a cross-family comparison until someone
        # read the code instead of the manifest.
        #
        # It is derived from the VARIANT's architecture, not from the
        # architecture's gate, so it is right for every arm.
        "pretrained": str(_pretrained_for(variant_kind)),
        # Ultralytics' ``args.yaml`` records the placeholder ``YOLO`` object
        # was built from (``yolo12s.pt``), NOT the model the trainer built.
        # This field is the real one; the architecture check
        # (``[arch-check]`` in the log) is the evidence that the family is
        # what the variant name says.
        "architecture_checked": True,
        "data": str(args.data),
    }
    # The git commit hash is recorded with EVERY run, so a result can
    # always be traced back to the exact code that produced it.  The plan
    # requires this, and without it a number in the paper cannot be
    # reproduced or defended.
    commit = git_commit()
    if commit:
        manifest["git_commit"] = commit
        manifest["git_dirty"] = git_dirty()
    # The evaluator settings, recorded for the same reason: a reader of
    # the manifest can see exactly how the run was measured.
    manifest["evaluator"] = dict(EVAL_KWARGS)
    try:
        import ultralytics
        manifest["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[ofsw] done: {out}")
    return 0


def git_commit() -> str:
    """The short git commit hash of the working tree, or "" if there is none.

    The hash identifies the code that produced a run.  It is written into
    every run's ``manifest.json``.
    """
    try:
        res = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def git_dirty() -> bool:
    """True if the working tree has uncommitted changes.

    A dirty tree means the commit hash alone does not identify the code,
    so the manifest says so explicitly rather than letting a reader
    assume the commit is the whole story.
    """
    try:
        res = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode == 0:
            return bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return False


if __name__ == "__main__":
    raise SystemExit(main())
