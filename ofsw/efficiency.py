#!/usr/bin/env python3
"""Measure params, GFLOPs and inference latency for every variant.

Why this exists
---------------
    The plan's documented fallback for a gain under 1 AP on clean data is
    explicit: *"Lead with robustness and efficiency, not clean AP"*
    (Final Execution Plan, section 9, Risks and fallbacks).  The
    accuracy-efficiency framing is also the one the plan recommends as the
    headline: *"a gain at equal GFLOPs, or P2-like gain at a fraction of
    the P2 cost"*.

    But there was no script that measured any of that.  Everything that
    existed measured ACCURACY only, so the efficiency half of the
    recommended framing had no numbers behind it at all.

    The three architectures being compared have very different costs, and
    the difference is the whole point of the comparison:

    * ``baseline_stock`` - the strided convolutions are the only downsampler.
    * ``haar_*`` (replacing) - the strided convolution is REPLACED by a
      Haar block transform, which is a fixed linear operation with no
      learnable weights, so it is much cheaper.
    * ``p2`` - an extra P2/4 detection head, which is the EXPENSIVE
      reference point: it is what the method is supposed to be cheaper
      than.

    So the honest efficiency claim is the one the plan already names:
    **P2-like gain at a fraction of the P2 cost**, or a gain at equal
    GFLOPs.  This script produces the numbers that claim needs.

How it is measured
------------------
    * **params** - the learnable parameter count of the *architecture*
      (not of a checkpoint), so it is a property of the design.
    * **GFLOPs** - ``ultralytics.utils.torch_utils.get_flops`` at 640 px,
      which is the protocol's image size.
    * **latency** - batch-size-1 forward-pass time on the GPU, measured
      AFTER a warm-up, because the first forward pass pays for CUDA
      context creation, cuDNN autotuning and lazy allocation.  A
      cold-start measurement is several times too slow and would make
      every variant look equally bad.

    The numbers are architecture properties, so they do NOT depend on a
    trained checkpoint: the model is built from its yaml and the
    pretrained weights, exactly as training would build it.  That also
    means this script can measure a variant that has not been trained
    yet.

Usage::

    python3 ofsw/efficiency.py
    python3 ofsw/efficiency.py --device 0 --repeats 100
    python3 ofsw/efficiency.py --out results/efficiency.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402

from ofsw.build import (  # noqa: E402
    build_haar_model,
    build_haarpar_model,
    build_p2_model,
)

ROOT = _ROOT
WEIGHTS = ROOT / "yolo12s.pt"

# The protocol's image size (PROTOCOL.md section 2).
IMGSZ = 640

#: The image size each variant is MEASURED at, when it is not the
#: protocol's 640 px.
#:
#: Phase M Step 1 trains size arms at 800 px and 1024 px, and evaluates
#: each at its OWN training size (``ofsw.eval_all._train_imgsz_of``) - a
#: 1024-trained model measured at 640 would be measured off its operating
#: point.  The COST of those arms has to be measured at the same size,
#: or the comparison would be "1024 px accuracy against 640 px cost",
#: which is not a real operating point anywhere.
#:
#: The key is the VARIANT NAME; the value is the resolution.
VARIANT_IMGSZ = {
    "stock_800": 800,
    "p2_800": 800,
    "stock_1024": 1024,
    "p2_1024": 1024,
    # Phase Q: the matched-cost controls.  Measured at the size they were
    # TRAINED at, which is the only size at which their cost is a real
    # operating point.
    "stock_736": 736,
    "p2_672": 672,
    # The SECOND family's matched-cost control, measured at the size it
    # was TRAINED at (672 px, 31.86 GFLOPs against the stem's 31.62).
    "yolo11_p2_672": 672,
    "stock_736aitod": 736,
    "p2_672aitod": 672,
    # Phase O (the lossless Haar stem).  The stem's total stride is 4,
    # so a 1280-px image reaches the backbone as a 320-px grid - which
    # is why these arms cost what they do.  ``stock_boxdown_1280`` is
    # the STOCK architecture (the box-downsampling is in the DATA), so
    # it is measured at 640 px, the size it was actually trained at.
    "haarstem_1280": 1280,
    "haarstem_1024": 1024,
    "s2d_1280": 1280,
    "stock_boxdown_1280": 640,
    # Phase P: the P2 head behind the lossless stem.  The arms are
    # measured at 1280 px - the size they were TRAINED at, and the size
    # the whole cost claim is about (a 1280-px input that still reaches
    # the P2 level at 160x160).
    "p2_haarstem_1280": 1280,
    "p2_s2d_1280": 1280,
    # The AI-TOD arms are the same architecture at the same size - only
    # the dataset differs - and the second family's arms are trained at
    # 1280 px too.
    "p2_haarstem_1280aitod": 1280,
    "p2_s2d_1280aitod": 1280,
    "yolo11_p2_1280": 1280,
    "yolo11_p2_haarstem_1280": 1280,
}

#: The architectures the paper compares, in the order the tables use.
# The fog-trained variants are the SAME architectures as their clean
# counterparts (only the training data differs), so they are not listed
# separately: ``haar_static_fog`` is ``haar_static``.
VARIANTS = [
    ("baseline_stock", "stock", "none"),
    ("p2", "p2", "none"),
    # Phase M Step 1 ceiling probes that change the INPUT SIZE.  They are
    # BASELINES, not contributions: their job is to show what a bigger
    # input alone buys, so that a "new" gain can be told apart from it.
    ("stock_800", "stock", "none"),
    ("p2_800", "p2", "none"),
    ("stock_1024", "stock", "none"),
    ("p2_1024", "p2", "none"),
    # Phase M Step 2 cheap-P2 candidates (same P2/4 head, cut 160x160
    # cost).  Only p2side32 passes the 23.65 GFLOPs gate.
    ("p2slim", "p2slim", "none"),
    ("p2side32", "p2side32", "none"),
    ("p2side48", "p2side48", "none"),
    ("haar_none", "haar", "none"),
    ("haar_static", "haar", "static"),
    ("haar_image", "haar", "image"),
    ("haarpar_none", "haarpar", "none"),
    ("haarpar_static", "haarpar", "static"),
    ("haarpar_image", "haarpar", "image"),
    # The FUSED rewrite of the parallel Haar branch.  Same weights, same
    # accuracy, different graph - so it gets its own row rather than
    # being assumed to match ``haarpar_static``.
    ("haarpar_static_fused", "haarpar_fused", "static"),
    # The prior-art competitor modules, reimplemented in
    # ``ofsw.competitors``.  Their COST is part of the comparison: a
    # competitor that is more accurate but far more expensive is a
    # different claim from one that is more accurate at the same cost.
    ("weyl_falh", "competitor", "weyl_falh"),
    ("ffr_fapd", "competitor", "ffr_fapd"),
    ("coswa_wdr", "competitor", "coswa_wdr"),
    # Phase O: the lossless Haar stem and its two controls.  These are
    # measured here for the same reason as every other row: the Phase O
    # claim is a COST claim (get the 1280-px accuracy at a fraction of
    # the FLOPs), so the cost has to come from the same measurement
    # pass as the accuracy it is compared against.
    #
    # ``stock_boxdown_1280`` uses the STOCK architecture - the
    # box-downsampling happens in the dataset, not the model - so it
    # shares the stock builder.
    ("haarstem_1280", "haarstem", "haar"),
    ("haarstem_1024", "haarstem", "haar"),
    ("s2d_1280", "haarstem", "s2d"),
    ("stock_boxdown_1280", "stock", "none"),
    # Phase P: the P2 head behind the lossless stem.  The cost claim of
    # this phase is the whole point (a 1280-px input that reaches the
    # P2 level at 160x160), so the cost has to come from the same
    # measurement pass as the accuracy.
    ("p2_haarstem_1280", "p2_haarstem", "haar"),
    ("p2_s2d_1280", "p2_haarstem", "s2d"),
    # Phase Q: the MATCHED-COST controls.  The cost claim of the method
    # is that it reaches 1280-px accuracy at ~33 GFLOPs, so the controls
    # that decide the claim have to be measured at the SAME cost - and
    # they are measured at their own training size, because a 736-px
    # model measured at 640 px is not an operating point that exists.
    ("stock_736", "stock", "none"),
    ("p2_672", "p2", "none"),
    ("stock_736aitod", "stock", "none"),
    ("p2_672aitod", "p2", "none"),
    # The Phase P arms on the AI-TOD subset.  The ARCHITECTURE is the
    # same as the VisDrone ones - only the dataset differs - so the
    # cost rows are the same shapes measured on the same pass, and the
    # AI-TOD table can quote the same cost/accuracy pairing.
    ("p2_haarstem_1280aitod", "p2_haarstem", "haar"),
    ("p2_s2d_1280aitod", "p2_haarstem", "s2d"),
    # The SECOND detector family.  These rows are only meaningful if the
    # family's build check passes - see phaseP2_yolo11_check.md - but the
    # COST of the stem does not depend on the check, so the rows are
    # measured and the accuracy rows are simply absent until the arms
    # are trained.
    ("yolo11_p2_1280", "yolo11_p2", "none"),
    ("yolo11_p2_haarstem_1280", "yolo11_p2_haarstem", "haar"),
    # The second family's MATCHED-COST control.  Without it the family's
    # generality claim is not a cost-matched claim at all: the 1280-px
    # reference measures 117 GFLOPs against the stem's 31.6.
    ("yolo11_p2_672", "yolo11_p2", "none"),
]

#: The batch sizes the plan asks for in Phase G item 3 ("Throughput at
#: batch sizes 1, 8 and 32 (images per second)").  The batch-1 number is
#: the latency measurement every other table quotes, so it is measured
#: again here under the same conditions rather than derived from it.
BATCHES = (1, 8, 32)


def build(arch: str, gate: str):
    """Build one architecture exactly as training would build it."""
    if arch == "p2":
        return build_p2_model(None, nc=10)
    if arch in ("p2slim", "p2side32", "p2side48"):
        from ofsw.p2cheap import build_cheap_p2_model

        return build_cheap_p2_model(arch, None, nc=10)
    if arch == "haar":
        return build_haar_model(None, gate=gate, nc=10)
    if arch == "haarpar":
        return build_haarpar_model(None, gate=gate, nc=10)
    if arch == "haarstem":
        # The Phase O lossless stem.  ``gate`` carries the BASIS
        # (``haar`` for the wavelet, ``s2d`` for the pixel-unshuffle
        # control) because the basis is what distinguishes the two arms
        # - the rest of the architecture is identical.
        #
        # The stem's weights are inflated from the same pretrained
        # checkpoint every other arm starts from, so the measured cost
        # is the cost of the model that was actually trained.
        from ofsw.haarstem import build_haarstem_model

        return build_haarstem_model(kind=gate, levels=2, nc=10)
    if arch == "p2_haarstem":
        # Phase P: the P2 head behind the lossless stem.  ``gate``
        # carries the BASIS (``haar`` for the wavelet, ``s2d`` for the
        # pixel-unshuffle control), exactly as it does for Phase O.
        from ofsw.p2haarstem import build_p2_haarstem_model

        return build_p2_haarstem_model(mode=gate, levels=2, nc=10)
    if arch == "yolo11_p2":
        # The SECOND family's P2 reference.
        from ofsw.p11haarstem import build_yolo11_p2_model

        return build_yolo11_p2_model(None, nc=10)
    if arch == "yolo11_p2_haarstem":
        # The SECOND family's stem arm.
        from ofsw.p11haarstem import build_yolo11_p2_haarstem_model

        return build_yolo11_p2_haarstem_model(mode=gate, levels=2, nc=10)
    if arch == "haarpar_fused":
        # The FUSED rewrite of the parallel Haar branch: the same model,
        # with the branch expressed as convolutions only.  It is a
        # different ARCHITECTURE in the sense that matters for a
        # deployment claim - it has a different GFLOPs count and a
        # different graph - so it is measured, not assumed to match
        # ``haarpar_static``.
        from ofsw.fuse import fuse_model

        model = build_haarpar_model(None, gate=gate, nc=10)
        fuse_model(model)
        return model
    if arch == "competitor":
        # The prior-art modules, reimplemented in ``ofsw.competitors``.
        # The module NAME is carried in the ``gate`` field, because the
        # manifest schema has only ``(architecture, gate)`` - and here the
        # module IS the architecture.
        from ofsw.build import build_competitor_model

        return build_competitor_model(None, module=gate, stages="p2p3", nc=10)
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import _transfer

    model = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    if WEIGHTS.exists():
        _transfer(model, WEIGHTS)
    return model


def measure(model, device: str, repeats: int, warmup: int,
            imgsz: int = IMGSZ) -> dict:
    """Measure the GFLOPs and the batch-size-1 latency of one model.

    ``imgsz`` is the resolution the model is measured AT.  It is a
    parameter rather than the module constant because the Phase M Step 1
    size arms are measured at their own training size: their GFLOPs at
    640 px would describe a model that is not the one that was trained.
    """
    from ultralytics.utils.torch_utils import get_num_params

    from ofsw.flops import gflops_or_none

    params = int(get_num_params(model))

    # ``ultralytics.utils.torch_utils.get_flops`` returns **0.0** - not an
    # exception - when its probe fails (wrong channel count from the first
    # parameter, or a probe too small for the model's stride).  A zero in
    # this table would look like a very cheap variant rather than a
    # failed measurement, so the project's own helper is used instead: it
    # returns ``None`` on failure, which renders as ``n/a``.
    flops = gflops_or_none(model, imgsz=imgsz)

    model = model.eval().to(device)
    dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)

    # Warm-up.  The first forward pass pays for the CUDA context, the
    # cuDNN algorithm search and the lazy allocator, and can be several
    # times slower than a steady-state pass.  Measuring it would add a
    # constant to every variant and distort the comparison.
    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    times = []
    with torch.inference_mode():
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(dummy)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    times.sort()
    return {
        "params": params,
        "gflops": flops,
        "latency_ms_mean": statistics.mean(times) * 1000.0,
        "latency_ms_median": statistics.median(times) * 1000.0,
        "latency_ms_p10": times[max(0, int(0.10 * len(times)) - 1)] * 1000.0,
        "repeats": repeats,
    }


def measure_interleaved(models: dict, device: str, repeats: int,
                        warmup: int,
                        sizes: dict | None = None) -> dict:
    """Measure every model's batch-1 latency in ONE round-robin pass.

    Why this exists
    ---------------
        The per-model measurement above (``measure``) is SEQUENTIAL:
        model A is measured to completion, then model B, then model C.
        On a GPU that means each model after the first is measured on a
        hotter card than the one before it.  That is not a fair
        comparison, and this study has already been bitten by it twice:
        the eager-PyTorch A/B reported the WRONG SIGN when measured
        sequentially, and the deployment report's per-engine numbers
        disagreed with its interleaved ones on the same engines.

        A round-robin removes the order: every model sees the same
        distribution of clock and thermal states, and the *ratio*
        between two models becomes a like-for-like number rather than
        the ratio of a cool measurement to a hot one.

        The per-model numbers are still recorded - they are the honest
        "this model, measured on its own" figure - but the table's
        latency column is the interleaved one, because that is the one
        the table's ratios are computed from.

    ``sizes`` maps a model name to the resolution it is measured at.
    The Phase M Step 1 size arms run at 800 / 1024 px while everything
    else runs at 640, so a single shared dummy input would be wrong for
    them - the 640 px dummy would not even fit their network.
    """
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    sizes = sizes or {}

    def _size(name: str) -> int:
        return int(sizes.get(name, IMGSZ))

    # Warm every model first, so no model pays the CUDA-context or
    # cuDNN-search cost inside the measured window.
    for name, m in models.items():
        s = _size(name)
        with torch.inference_mode():
            for _ in range(warmup):
                m(torch.zeros(1, 3, s, s, device=device))
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    samples: dict[str, list[float]] = {n: [] for n in models}
    with torch.inference_mode():
        for _ in range(repeats):
            for name, m in models.items():
                s = _size(name)
                t0 = time.perf_counter()
                m(torch.zeros(1, 3, s, s, device=device))
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - t0) * 1000.0)

    out = {}
    for name, vals in samples.items():
        vals = sorted(vals)
        out[name] = {
            "latency_ms_median": statistics.median(vals),
            "latency_ms_mean": statistics.mean(vals),
            "latency_ms_p10": vals[max(0, int(0.10 * len(vals)) - 1)],
            "latency_ms_p90": vals[min(len(vals) - 1, int(0.90 * len(vals)))],
            "repeats": repeats,
        }
    return out


def measure_throughput(model, device: str, batch: int, repeats: int,
                       warmup: int, imgsz: int = IMGSZ) -> dict:
    """Throughput (images/s) and peak memory at a given batch size.

    This is Phase G item 3 and item 4 of the plan, which the first
    version of this script did not measure at all: it reported only the
    batch-1 forward-pass latency.  A model can be fast per image and
    still be a poor throughput citizen, and the peak-memory number is
    what decides whether a batch of 32 fits on a 24 GB card - which is
    the deployment claim the plan actually makes.

    The memory is the PEAK allocation reported by
    ``torch.cuda.max_memory_allocated``, which is what the plan asks
    for.  It is reset before the measurement so it describes this
    measurement and not some earlier one.
    """
    model = model.eval().to(device)
    dummy = torch.zeros(batch, 3, imgsz, imgsz, device=device)

    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
    if is_cuda:
        torch.cuda.synchronize()

    times = []
    with torch.inference_mode():
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(dummy)
            if is_cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    times.sort()
    median = statistics.median(times)
    peak = None
    if is_cuda:
        peak = int(torch.cuda.max_memory_allocated(device))
    return {
        "batch": batch,
        "throughput_img_s": (batch / median) if median > 0 else None,
        "latency_ms_median": median * 1000.0,
        "peak_mem_mib": (peak / (1024 ** 2)) if peak is not None else None,
        "repeats": repeats,
    }


def _query_power_watts(device_index: int) -> float | None:
    """Read the card's instantaneous ``power.draw`` in watts, once."""
    cmd = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
           "-i", str(device_index)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=10).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        line = line.strip()
        if line:
            try:
                return float(line)
            except ValueError:
                return None
    return None


def measure_power_interleaved(models: dict, device: str,
                               device_index: int | None,
                               n_samples: int = 30, interval: float = 0.1,
                               warmup: int = 10,
                               sizes: dict | None = None) -> dict:
    """Measure every model's power under load in ONE round-robin pass.

    Why this exists
    ---------------
        The power pass has the same problem the latency pass had, and it
        had it for the same reason: measuring the models ONE AFTER
        ANOTHER means the last model is measured on a hotter card than
        the first.  The fix for the latency column was to interleave the
        measurement; the power column needs exactly the same fix,
        otherwise the energy ratios are partly an artefact of the order
        in which the variants happen to appear in the table.

        The effect is not small.  Measured sequentially, the card's
        power draw rose from 171 W for the first variant to 196 W for
        the last one on a run where every model was doing exactly the
        same kind of work.

    How it works
    ------------
        The card must be BUSY while the sample is taken, because
        ``nvidia-smi`` takes ~40 ms to answer and the GPU draws far
        less power when it has nothing to do.  Sampling the card from
        the same thread that drives the model therefore measures mostly
        idle power - the first version of this function did exactly
        that and reported 123 W for a card that was drawing 171 W.

        So the model is driven by a BACKGROUND THREAD that keeps the
        card busy continuously, and the main thread does nothing but
        sample.  The background thread is told which model to drive, and
        the pass rotates through the variants in the SAME order on every
        round, so every variant is preceded by the same predecessor and
        sees the same distribution of clock and thermal states.

        Each model is given a short settling window after the switch,
        so the clock has ramped up to its steady state before the
        samples are taken.
    """
    if device_index is None:
        return {name: {"power_w_mean": None, "power_samples": 0}
                for name in models}

    is_cuda = device.startswith("cuda")
    sizes = sizes or {}
    dummies = {name: torch.zeros(1, 3, int(sizes.get(name, IMGSZ)),
                                 int(sizes.get(name, IMGSZ)), device=device)
               for name in models}
    for name, model in models.items():
        model.eval().to(device)
        with torch.inference_mode():
            for _ in range(warmup):
                model(dummies[name])
    if is_cuda:
        torch.cuda.synchronize()

    # ---- the background driver --------------------------------------
    #
    # It keeps the card busy and switches models on demand.  The model
    # it drives is held in ``active``, which the main thread swaps
    # between rounds.
    active: list[str | None] = [None]
    stop = threading.Event()
    error: list[BaseException] = []

    def _drive():
        try:
            with torch.inference_mode():
                while not stop.is_set():
                    name = active[0]
                    if name is None:
                        time.sleep(0.001)
                        continue
                    models[name](dummies[name])
                    if is_cuda:
                        torch.cuda.synchronize()
        except BaseException as exc:  # noqa: BLE001 - reported, not swallowed
            error.append(exc)

    worker = threading.Thread(target=_drive, daemon=True)
    worker.start()

    # How many samples every variant gets, and how they are spread over
    # the rounds.  Every variant is sampled the same number of times.
    rounds = max(1, n_samples // 4)
    per_round = max(1, n_samples // rounds)
    settle = 0.3

    samples: dict[str, list[float]] = {name: [] for name in models}
    try:
        for _ in range(rounds):
            for name in models:
                active[0] = name
                # Let the card settle on this model before sampling.
                time.sleep(settle)
                for _ in range(per_round):
                    watts = _query_power_watts(device_index)
                    if watts is not None:
                        samples[name].append(watts)
                    time.sleep(interval)
    finally:
        stop.set()
        worker.join(timeout=30)

    if error:
        return {name: {"power_w_mean": None, "power_samples": 0,
                       "power_error": repr(error[0])} for name in models}

    out = {}
    for name, vals in samples.items():
        if not vals:
            out[name] = {"power_w_mean": None, "power_samples": 0}
            continue
        out[name] = {
            "power_w_mean": statistics.mean(vals),
            "power_w_min": min(vals),
            "power_w_max": max(vals),
            "power_samples": len(vals),
            "power_method": ("nvidia-smi power.draw sampled at "
                             f"{1.0 / interval:.0f} Hz in an interleaved "
                             "round-robin over all the variants, with the "
                             "card kept busy by a background thread driving "
                             "the model being sampled"),
        }
    return out


def _measured_map(variant: str) -> float | None:
    """The measured mAP50-95 of a variant, read from the eval artifacts.

    Why this exists
    ---------------
        The accuracy-efficiency section of the generated markdown used to
        contain two HARD-CODED mAP numbers::

            f"- `p2` reaches {0.2563:.4f} mAP50-95 against the stock "
            f"baseline's {0.2446:.4f} "

        Those were typed in by hand from an earlier measurement.  Two
        things were wrong with that:

        1. the numbers could not change when the runs changed, so the
           document drifted away from the artifacts it claims to
           summarise - and a stale number in a generated file is
           indistinguishable from a fresh one;
        2. worse, the two numbers came from DIFFERENT populations.  The
           0.2563 was the 3-seed mean of ``p2`` and the 0.2446 was a
           5-seed mean of ``baseline_stock``, so the sentence compared
           two means over different numbers of seeds.

        The numbers are now READ from ``results/eval/`` - the same
        artifacts every other table is built from - and the seed counts
        are reported next to them so a reader can see what is being
        compared.  If a variant has not been measured, the line is
        omitted rather than filled with a remembered number.
    """
    eval_dir = ROOT / "results" / "eval"
    if not eval_dir.is_dir():
        return None
    values: list[float] = []
    seed_re = re.compile(r"_s(\d+)$")
    for f in sorted(eval_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or "map50_95" not in rec:
            continue
        run = str(rec.get("run", ""))
        m = seed_re.search(run)
        if not m:
            continue
        base = run[: m.start()]
        if base != variant:
            continue
        try:
            values.append(float(rec["map50_95"]))
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return sum(values) / len(values)


def _seed_count(variant: str) -> int:
    """How many seeds of a variant have been measured."""
    eval_dir = ROOT / "results" / "eval"
    if not eval_dir.is_dir():
        return 0
    seed_re = re.compile(r"_s(\d+)$")
    seeds = set()
    for f in sorted(eval_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        run = str(rec.get("run", ""))
        m = seed_re.search(run)
        if m and run[: m.start()] == variant:
            seeds.add(int(m.group(1)))
    return len(seeds)


def _thr_phrase(rows: list[dict]) -> str:
    """The size arms' throughput drop, READ from the measured rows.

    The batch-1 latency column of the size arms barely moves with the
    input size, because at batch 1 this GPU is launch-bound.  The
    sentence that explains that has to quote the throughput that
    actually shows the difference - and it must be read from the
    measured rows, not typed in by hand, or it would drift from the
    table above it the next time the table is re-measured.
    """
    def _at(variant: str, batch: int) -> float | None:
        row = next((r for r in rows if r["variant"] == variant), None)
        if not row:
            return None
        for t in row.get("throughput") or []:
            if t.get("batch") == batch:
                return t.get("throughput_img_s")
        return None

    big = _at("stock_1024", 8)
    small = _at("baseline_stock", 8)
    if not big or not small:
        return ("the 1024 px stock arm's throughput against the 640 px "
                "arm's at batch 8")
    return (f"the 1024 px stock arm runs at {big:.1f} images/s against the "
            f"640 px arm's {small:.1f} at batch 8, a {small / big:.1f}x drop, "
            "which is the ratio the FLOPs predict")


def _render_markdown(rows: list[dict], args, device: str) -> None:
    """Write results/EFFICIENCY.md from the measured rows.

    Split out of ``main`` so the table can be re-rendered from an
    ALREADY-MEASURED ``efficiency.json`` without re-measuring
    anything (``--render-only``).  The table's prose quotes numbers
    (the size arms' throughput drop, for instance), and those
    numbers have to come from the same rows the table is built from -
    a prose number typed in by hand would drift the next time the
    table is re-measured.
    """
    # The markdown table, with the relative-to-baseline columns that make
    # the accuracy-efficiency comparison readable.
    base = next((r for r in rows if r["variant"] == "baseline_stock"), None)
    p2 = next((r for r in rows if r["variant"] == "p2"), None)

    lines = ["# Efficiency table (Phase F)", "",
             f"Measured at each arm's own training resolution "
             f"(the table carries an input-px column - the Phase M/O size "
             f"arms are measured at the resolution they were "
             f"trained at, not {IMGSZ} px), batch size 1, on {device}. "
             f"Latency is the median of {args.repeats} timed forward "
             f"passes after a warm-up of {args.warmup}, taken in an "
             f"**interleaved round-robin** over all the variants in the "
             f"table so that every model sees the same distribution of "
             f"clock and thermal states. The per-model sequential numbers "
             f"are kept in `efficiency.json` as "
             f"`latency_ms_median_sequential`, but the table quotes the "
             f"interleaved ones: the ratio between two models measured "
             f"one after another is the ratio of a cool measurement to a "
             f"hot one, which is an artefact of the order rather than of "
             f"the models.", "",
             "| variant | params (M) | input px | GFLOPs | latency (ms) | "
             "GFLOPs vs stock | latency vs stock |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        # A FLOPs measurement can be unavailable: ``measure()`` catches the
        # exception and records None, so that a FLOPs failure does not lose
        # the latency too.  But the markdown writer used to format that
        # None as a float, which raised
        #
        #     TypeError: unsupported format string passed to NoneType.__format__
        #
        # and took down the whole script AFTER the measurements had been
        # taken - so ``results/efficiency.json`` was written and the table
        # was not, and the run looked like it had failed for no reason.
        # The unavailable cells now say so.
        gf_text = f"{r['gflops']:.1f}" if r["gflops"] is not None else "n/a"
        if base and base["gflops"] and r["gflops"] is not None:
            gf = f"{r['gflops'] / base['gflops']:.2f}x"
        else:
            gf = "n/a"
        if base and base["latency_ms_median"]:
            lt = f"{r['latency_ms_median'] / base['latency_ms_median']:.2f}x"
        else:
            lt = "n/a"
        lines.append(
            f"| {r['variant']} | {r['params'] / 1e6:.2f} | "
            f"{r.get('imgsz', IMGSZ)} | {gf_text} | "
            f"{r['latency_ms_median']:.2f} | {gf} | {lt} |")
    if p2 and base and p2["gflops"] and base["gflops"]:
        lines += ["", "## The accuracy-efficiency comparison the plan asks for", "",
                  f"- `p2` costs {p2['gflops'] / base['gflops']:.2f}x the GFLOPs "
                  f"and {p2['latency_ms_median'] / base['latency_ms_median']:.2f}x "
                  f"the latency of the stock baseline."]
        # The accuracy numbers are READ from the measured eval artifacts,
        # never typed in.  The seed counts are printed next to them so a
        # reader can see that the two means are over the same number of
        # seeds - the comparison is only meaningful if they are.
        p2_map = _measured_map("p2")
        base_map = _measured_map("baseline_stock")
        if p2_map is not None and base_map is not None:
            p2_n = _seed_count("p2")
            base_n = _seed_count("baseline_stock")
            lines.append(
                f"- `p2` reaches {p2_map:.4f} mAP50-95 (n={p2_n} seeds) "
                f"against the stock baseline's {base_map:.4f} "
                f"(n={base_n} seeds), a difference of "
                f"{(p2_map - base_map) * 100:+.2f} AP "
                "(measured; see `results/RESULTS.md`).")
            if p2_n != base_n:
                lines.append(
                    f"- **NOTE**: the two means above are over different "
                    f"seed counts ({p2_n} vs {base_n}), so the difference "
                    "between them mixes the architecture with the seed "
                    "count. Read the paired per-seed comparison in "
                    "`results/RESULTS.md` instead.")
        else:
            lines.append(
                "- The accuracy side of this comparison is not quoted here "
                "because it could not be read from `results/eval/`. It is "
                "reported in `results/RESULTS.md`, which is generated from "
                "the measured artifacts.")
    lines += ["", "The numbers here are ARCHITECTURE properties and do not "
              "depend on a trained checkpoint, so they can be quoted without "
              "re-training anything.", ""]

    # ---- Phase G items 3, 4 and 5: throughput, memory, energy ----------
    #
    # These are the three Phase G measurements the plan asks for and
    # that did not exist before: throughput at batch 1, 8 and 32, the
    # peak inference memory at each of those batch sizes, and the energy
    # drawn per image.
    #
    # The plan asks for the energy as a RELATIVE quantity ("Report
    # relative energy per image between models, not absolute power"),
    # because the absolute number depends on the card's power limit.
    # So the table gives the absolute measurement AND the ratio to the
    # stock baseline, and the ratio is the number that can be quoted.
    have_thr = any(r.get("throughput") for r in rows)
    if have_thr:
        lines += ["## Throughput and peak inference memory (Phase G item 3 and 4)", "",
                  f"Measured at {IMGSZ} px (or at the row's own training "
                  f"size for the Phase M size arms) on {device}. Throughput is the median "
                  f"of {args.repeats} timed passes per batch size. The peak "
                  "memory is `torch.cuda.max_memory_allocated` over the same "
                  "measurement, so it describes this model at this batch size "
                  "and nothing else.", "",
                  "| variant | " + " | ".join(
                      f"img/s @ b{b}" for b in BATCHES) + " | "
                  + " | ".join(f"peak MiB @ b{b}" for b in BATCHES) + " |",
                  "|---" * (1 + 2 * len(BATCHES)) + "|"]
        for r in rows:
            thr = {t["batch"]: t for t in (r.get("throughput") or [])}
            cells = []
            for b in BATCHES:
                t = thr.get(b)
                cells.append(f"{t['throughput_img_s']:.1f}" if t else "n/a")
            for b in BATCHES:
                t = thr.get(b)
                cells.append(f"{t['peak_mem_mib']:.0f}" if t and
                             t.get("peak_mem_mib") is not None else "n/a")
            lines.append(f"| {r['variant']} | " + " | ".join(cells) + " |")
        # The size arms are the clearest case in the table of a model
        # whose BATCH-1 latency does not move with its input size.  That
        # is not a measurement error: at batch 1 the GPU is LAUNCH-BOUND,
        # not compute-bound, so the cost of the extra pixels is hidden
        # behind the kernel-launch overhead.  The throughput column is
        # where the difference shows up, and it is large - so the
        # latency column alone must not be read as "the bigger input is
        # free".  This note says so where a reader will see the table.
        if any(r["variant"] in VARIANT_IMGSZ for r in rows):
            lines += ["",
                      "**The size arms and the batch-1 latency.** The 800 px "
                      "and 1024 px rows have almost the same batch-1 "
                      "latency as the 640 px rows, but that is NOT because "
                      "the bigger input is free. At batch 1 this GPU is "
                      "**launch-bound**, not compute-bound: the cost of the "
                      "extra pixels is hidden behind the kernel-launch "
                      "overhead. The throughput column is where the "
                      "difference actually shows - "
                      f"{_thr_phrase(rows)}"
                      " - and so is the GFLOPs column. "
                      "The batch-1 latency of these rows must not be quoted "
                      "as evidence that a larger input is free."]

    have_pw = any(r.get("power_w_mean") for r in rows)
    if have_pw:
        base_power = None
        base_energy = None
        base_row = next((r for r in rows if r["variant"] == "baseline_stock"), None)
        if base_row and base_row.get("power_w_mean"):
            base_power = base_row["power_w_mean"]
            base_energy = base_row.get("energy_j_per_image")
        lines += ["", "## Energy per image (Phase G item 5)", "",
                  "The power is the mean of `nvidia-smi power.draw` sampled at "
                  f"{args.energy_hz} Hz **while the model is being driven**, "
                  "in an interleaved round-robin over all the variants - the "
                  "same treatment the latency column gets, and for the same "
                  "reason: measuring the models one after another makes the "
                  "last one look like it draws more power simply because it "
                  "ran on a hotter card. So it is the power the card draws "
                  "doing THIS model's work, not its idle power. (The first "
                  "version of this measurement sampled the card *after* the "
                  "throughput pass had finished, when the GPU was idle; it "
                  "under-measured the power by roughly a quarter. The fix is "
                  "in `measure_power_interleaved`.) The energy per image is "
                  "that power multiplied by the interleaved batch-1 "
                  "latency, so the numerator and the denominator come from "
                  "the same like-for-like pass. **The plan "
                  "asks for the relative figure**, because the absolute "
                  "number depends on the card's power limit and on what else "
                  "was running - so the ratio to the stock baseline is the "
                  "number to quote.", "",
                  "| variant | mean power (W) | energy (J/img) | energy vs stock |",
                  "|---|---|---|---|"]
        for r in rows:
            pw = r.get("power_w_mean")
            en = r.get("energy_j_per_image")
            if pw is None:
                lines.append(f"| {r['variant']} | n/a | n/a | n/a |")
                continue
            if en is None:
                lines.append(f"| {r['variant']} | {pw:.1f} | n/a | n/a |")
                continue
            ratio = (f"{en / base_energy:.2f}x" if base_energy else "n/a")
            lines.append(f"| {r['variant']} | {pw:.1f} | {en:.3f} | {ratio} |")
        if base_energy:
            lines += ["",
                      f"Reference: the stock baseline draws {base_power:.1f} W "
                      f"and uses {base_energy:.3f} J per image."]

    Path(args.markdown).write_text("\n".join(lines))
    print(f"[efficiency] wrote {args.markdown}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "efficiency.json"))
    ap.add_argument("--markdown", default=str(ROOT / "results" / "EFFICIENCY.md"))
    ap.add_argument("--energy", action="store_true",
                    help="sample nvidia-smi power.draw while each model is "
                         "exercised, and report the mean power and the "
                         "relative energy per image (Phase G item 5)")
    ap.add_argument("--energy-samples", type=int, default=30,
                    help="how many power samples to take per variant "
                         "(at the --energy-hz rate, so 30 at 10 Hz is "
                         "about 3 seconds)")
    ap.add_argument("--energy-hz", type=int, default=10,
                    help="how often to sample nvidia-smi power.draw "
                         "while the model is running")
    ap.add_argument("--only", default="",
                    help="comma-separated variant names to measure "
                         "(default: all of them)")
    ap.add_argument("--merge", action="store_true",
                    help="update only the measured variants in the output "
                         "file and keep the other rows as they are")
    ap.add_argument("--render-only", action="store_true",
                    help="re-render the markdown table from an "
                         "ALREADY-MEASURED efficiency.json without "
                         "re-measuring anything. Use this when the "
                         "table's PROSE changed (a number in it, a "
                         "caveat) but the measurements did not: the "
                         "numbers stay exactly as they were measured, "
                         "and only the text around them is rebuilt.")
    ap.add_argument("--force-device-change", action="store_true",
                    help="allow a --merge whose rows were measured on a "
                         "DIFFERENT device than this run. This replaces "
                         "the existing rows with these ones, so it "
                         "destroys the measurements they were measured "
                         "under. The guard exists because a merge on a "
                         "contended card is how a clean table was "
                         "silently contaminated once already.")
    args = ap.parse_args()

    device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        if not out_path.exists():
            raise SystemExit(f"[efficiency] no measurements to render from: "
                             f"{out_path} does not exist")
        rows = json.loads(out_path.read_text())
        print(f"[efficiency] rendering {len(rows)} measured row(s) from "
              f"{out_path} (no re-measurement)")
        _render_markdown(rows, args, device)
        return 0

    wanted = [v.strip() for v in args.only.split(",") if v.strip()]
    variants = [v for v in VARIANTS if not wanted or v[0] in wanted]
    if wanted:
        missing = set(wanted) - {v[0] for v in variants}
        if missing:
            raise SystemExit(f"[efficiency] unknown variant(s): {missing}")

    rows = []
    built: dict[str, object] = {}
    measurements: dict[str, dict] = {}
    sizes = {name: VARIANT_IMGSZ.get(name, IMGSZ) for name, _, _ in variants}
    for name, arch, gate in variants:
        print(f"[efficiency] {name} ...", flush=True)
        model = build(arch, gate)
        built[name] = model
        measurements[name] = measure(model, device, args.repeats,
                                      args.warmup, imgsz=sizes[name])

    # ---- the interleaved latency pass -------------------------------
    #
    # Every model is measured in ONE round-robin, so the table's latency
    # ratios compare numbers taken under the same thermal conditions.
    # See ``measure_interleaved`` for why the sequential per-model
    # numbers are not the ones the table quotes.
    print("[efficiency] interleaved latency pass ...", flush=True)
    interleaved = measure_interleaved(built, device, args.repeats,
                                       args.warmup, sizes=sizes)
    for name, il in interleaved.items():
        m = measurements[name]
        m["latency_ms_median_sequential"] = m["latency_ms_median"]
        m["latency_ms_p10_sequential"] = m["latency_ms_p10"]
        m["latency_ms_mean"] = il["latency_ms_mean"]
        m["latency_ms_median"] = il["latency_ms_median"]
        m["latency_ms_p10"] = il["latency_ms_p10"]
        m["latency_ms_p90"] = il["latency_ms_p90"]
        m["latency_method"] = ("interleaved round-robin, eager PyTorch, "
                               f"{device}")

    # ---- the interleaved power pass -------------------------------
    #
    # The power has to be measured under the same kind of like-for-like
    # conditions as the latency: measuring the models one after another
    # makes the last variant look like it draws more power simply
    # because it ran on a hotter card.  See ``measure_power_interleaved``.
    power_rows: dict[str, dict] = {}
    if args.energy:
        dev_index = int(args.device) if args.device.isdigit() else None
        print("[efficiency] interleaved power pass ...", flush=True)
        power_rows = measure_power_interleaved(
            built, device, dev_index,
            n_samples=args.energy_samples,
            interval=1.0 / max(1, args.energy_hz),
            sizes=sizes)

    for name, arch, gate in variants:
        model = built[name]
        m = measurements[name]
        m["variant"] = name
        m["architecture"] = arch
        m["gate"] = gate
        # The resolution THIS variant was measured at.  For the Phase M
        # size arms that is 800 or 1024 px, not the protocol's 640, and
        # the record has to say so - otherwise a 1024 px row reads as a
        # 640 px row and the GFLOPs column looks impossibly cheap.
        m["imgsz"] = sizes[name]

        # ---- Phase G items 3, 4 and 5 -------------------------------
        #
        # Throughput at batch 1, 8 and 32, the peak inference memory at
        # each of those batch sizes, and the energy drawn while the
        # model is being exercised.
        #
        # The plan asks for all three, and none of them was measured
        # before: the first version of this script reported only the
        # batch-1 forward-pass latency, so the throughput, the memory
        # and the energy columns of the Phase G table did not exist.
        m["throughput"] = []
        for b in BATCHES:
            t = measure_throughput(model, device, b, args.repeats,
                                   max(2, args.warmup // 2),
                                   imgsz=sizes[name])
            m["throughput"].append(t)
            mem = (f"peak={t['peak_mem_mib']:.0f} MiB"
                   if t["peak_mem_mib"] is not None else "peak=n/a")
            print(f"[efficiency] {name:<18} batch={b:<3} "
                  f"{t['throughput_img_s']:.1f} img/s  {mem}", flush=True)

        # The energy sample is taken while the model is exercised, so
        # the number is the power the card actually draws while this
        # model is running - not its idle power.
        #
        # The power comes from the INTERLEAVED pass above, so the ratios
        # between the variants are like-for-like; see
        # ``measure_power_interleaved`` for why the sequential version
        # was not good enough.
        if args.energy:
            pw = power_rows.get(name, {})
            m.update(pw)
            # The energy per image is the power divided by the
            # throughput.  The throughput used here is the one from the
            # INTERLEAVED latency pass - 1000 / the interleaved median
            # latency - and NOT the sequential batch-1 throughput, so the
            # numerator and the denominator of the energy come from the
            # same like-for-like measurement.  Mixing an interleaved
            # power with a sequential throughput would reintroduce the
            # ordering artefact in the denominator.
            lat = m.get("latency_ms_median")
            if m.get("power_w_mean") and lat:
                m["energy_j_per_image"] = (
                    m["power_w_mean"] * lat / 1000.0)
            else:
                m["energy_j_per_image"] = None
            if m.get("power_w_mean"):
                extra = (f"  energy={m['energy_j_per_image']:.3f} J/img"
                         if m.get("energy_j_per_image") else "")
                print(f"[efficiency] {name:<18} power={m['power_w_mean']:.1f} W"
                      f"{extra}", flush=True)

        rows.append(m)
        gf_text = f"{m['gflops']:8.1f}" if m["gflops"] is not None else "     n/a"
        print(f"[efficiency] {name:<18} params={m['params']:>9,}  "
              f"GFLOPs={gf_text}  "
              f"latency={m['latency_ms_median']:6.2f} ms", flush=True)

    # The models are freed only after every per-model measurement is
    # done - the interleaved pass above needs all of them resident.
    del built
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # In ``--merge`` mode the measured variants REPLACE their rows in the
    # existing file and the other rows are kept as they were measured.
    # That matters: the efficiency numbers are a comparison between
    # variants measured under the SAME conditions, and re-measuring one
    # variant on a different GPU (or at a different thermal state) and
    # writing it next to the others would silently make the table
    # incomparable.
    if args.merge and out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except json.JSONDecodeError:
            existing = []

        # ---- the contamination guard ---------------------------------
        #
        # A merge REPLACES rows, so a merge run on a contended card
        # DESTROYS the clean measurements it replaces.  That is exactly
        # what happened: the Phase P2 chain re-measured four variants on
        # ``cuda:0`` while a training job was running there, and was
        # about to write those numbers over the clean ``cuda:2`` rows
        # the whole table had just been re-measured onto.
        #
        # So a merge refuses to proceed when the rows it would replace
        # were measured on a DIFFERENT device than the one it is
        # measuring on, unless the operator says so explicitly with
        # ``--force-device-change``.  The error names both devices and
        # the rows affected, so the decision is the operator's and it is
        # an informed one.
        existing_devices = {
            r.get("latency_method", "") for r in existing
            if r.get("variant") in {x["variant"] for x in rows}
        }
        mine = str(device)
        others = {d for d in existing_devices
                  if d and mine not in d}
        if others and not args.force_device_change:
            raise SystemExit(
                f"[efficiency] REFUSING to merge: the rows being replaced "
                f"were measured on {sorted(others)} and this run is "
                f"measuring on {mine!r}.  A merge on a different card "
                f"would replace the clean measurements with these, and "
                f"the table's ratios would compare numbers taken under "
                f"different conditions.  Re-run on the same card, or "
                f"pass --force-device-change if you are certain."
            )

        measured = {r["variant"] for r in rows}
        merged = [r for r in existing if r.get("variant") not in measured]
        # The order of the file is the order of VARIANTS, so the merged
        # file reads the same way the original did.
        order = {v[0]: i for i, v in enumerate(VARIANTS)}
        merged.extend(rows)
        merged.sort(key=lambda r: order.get(r.get("variant"), 999))
        rows = merged

    out_path.write_text(json.dumps(rows, indent=2))
    print(f"[efficiency] wrote {out_path}")

    # The markdown table, with the relative-to-baseline columns that make
    # the accuracy-efficiency comparison readable.
    _render_markdown(rows, args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
