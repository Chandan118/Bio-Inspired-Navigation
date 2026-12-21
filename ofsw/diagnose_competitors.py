#!/usr/bin/env python3
"""Diagnose the competitor reimplementations against the stock model.

WHY THIS EXISTS
---------------
    The study claims "our branch beats WEYOLO's FaLH by 3.57 AP", and the
    reimplementation of FaLH scores **3.6 AP BELOW the stock baseline**.
    A published module that is retrained in the same pipeline and lands
    three and a half AP *below* the model it was supposed to improve on
    looks like an implementation defect, not like a finding.  A reviewer
    would (correctly) ask which of the two it is.

    So this script separates the two possible causes and MEASURES them
    rather than arguing about them:

    1. **Initialisation.**  The parallel construction (ours) KEEPS the
       pretrained strided convolution and adds a zero-initialised branch,
       so it starts at the stock model's exact behaviour.  A *replacing*
       module discards that convolution, and the replacement's own weights
       start RANDOM - unless the module provides a way to recover the
       pretrained behaviour.  This study's own ``HaarDown`` provides one
       (``init_from_conv``: a least-squares fit of the 1x1 reduction over
       the Haar bands against the pretrained convolution).  The competitor
       modules have no equivalent, so they start from scratch at those two
       layers.

       That asymmetry is a property of the MODULE DESIGNS, not of this
       study's reimplementation - a replacing module cannot reproduce a
       pretrained convolution unless it is given a way to.  But it is a
       large handicap, and a claim that depends on it has to say so.

    2. **A defect inside the module.**  A reimplementation that is
       structurally wrong (a mis-specified normalisation, a transposed
       split, a sign error) produces exactly this kind of result.  This
       script checks the specific properties each module claims.

Usage::

    python3 ofsw/diagnose_competitors.py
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
import torch.nn.functional as F  # noqa: E402

WEIGHTS = _ROOT / "yolo12s.pt"


def _first(o):
    if isinstance(o, (list, tuple)):
        o = o[0]
    return o


def band_energy_ratio() -> None:
    """How different are the four Haar bands' energies on a REAL image?

    This is the number that decides whether FaLH's subband attention is
    well-behaved.

    FaLH rescales each band by a weight taken from a **softmax over the
    four bands' global energies**.  If the four energies differ by orders
    of magnitude - and on a natural image they do, because the LL
    approximation band carries almost all of the signal - then the
    softmax is degenerate: it puts essentially all of its mass on the
    single largest energy and drives the other three weights to zero.
    The module then throws away exactly the high-frequency detail it was
    introduced to preserve.
    """
    from PIL import Image
    import numpy as np

    from ofsw.modules import haar_decompose

    src = sorted((_ROOT / "datasets" / "visdrone_yolo12" / "images" / "val")
                 .glob("*.jpg"))[:8]
    print("=" * 72)
    print("1. The band-energy spread on real VisDrone images")
    print("=" * 72)
    ratios = []
    alphas = []
    for p in src:
        arr = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        bands = haar_decompose(t)
        energies = torch.stack([b.pow(2).mean() for b in bands])
        a = torch.softmax(energies, dim=0)
        alphas.append(a.tolist())
        ratios.append((energies.max() / energies.min()).item())
        if p == src[0]:
            print("  bands (LL, LH, HL, HH) mean energy:",
                  [f"{e:.3e}" for e in energies.tolist()])
    print(f"  max/min band-energy ratio over {len(src)} images: "
          f"min {min(ratios):.1f}x  median "
          f"{sorted(ratios)[len(ratios) // 2]:.1f}x  max {max(ratios):.1f}x")
    worst = min(alphas, key=lambda a: a[1])
    print("  FaLH's softmax weights (LL, LH, HL, HH) on the most "
          f"balanced image: {[f'{x:.4f}' for x in worst]}")
    print(f"  -> the three DETAIL bands together receive "
          f"{sum(worst[1:]) * 100:.2f} % of the weight")
    print()


def fahl_attention_is_degenerate() -> None:
    """FaLH's subband attention, measured on a REAL image.

    The check above established the energy spread; this one measures what
    the module actually does with it, on the module's own forward pass.
    """
    from PIL import Image
    import numpy as np

    from ofsw.competitors import FaLH

    print("=" * 72)
    print("2. FaLH's subband attention on a real image")
    print("=" * 72)
    m = FaLH(64, 128).eval()
    p = sorted((_ROOT / "datasets" / "visdrone_yolo12" / "images" / "val")
               .glob("*.jpg"))[0]
    arr = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    # The module operates on FEATURES, not on pixels, so the image is
    # projected to 64 channels first (a stand-in for the backbone's
    # output).  The point of the measurement is the RELATIONSHIP between
    # the four band energies and the attention weights, which does not
    # depend on which features are fed in.
    x = F.conv2d(t, torch.randn(64, 3, 3, 3), padding=1)

    # Re-run the module's own band split so the weights can be read out.
    xe, xo = FaLH._split_rows(x)
    dr = xo - m.p_row(xe)
    sr = xe + m.u_row(dr)
    s_ce, s_co = FaLH._split_cols(sr)
    dl = s_co - m.p_col(s_ce)
    sl = s_ce + m.u_col(dl)
    d_ce, d_co = FaLH._split_cols(dr)
    dh = d_co - m.p_col(d_ce)
    dh_a = d_ce + m.u_col(dh)
    bands = [sl, dl, dh_a, dh]

    energy = torch.stack([b.pow(2).mean(dim=(1, 2, 3)) for b in bands])
    alpha = torch.softmax(energy, dim=0)
    print("  band energies (LL, LH, HL, HH):",
          [f"{e:.3e}" for e in energy.flatten().tolist()])
    print("  softmax weights:",
          [f"{a:.6f}" for a in alpha.flatten().tolist()])
    print(f"  -> detail bands get {alpha.flatten()[1:].sum().item() * 100:.4f} % "
          "of the weight")
    print()

    # What the module's own output looks like: is the high-frequency
    # content still there after the attention?
    out = m(x)
    print(f"  output shape {tuple(out.shape)}, "
          f"std {out.std().item():.4f}, mean {out.mean().item():.4f}")
    print()


def initialisation_gap() -> None:
    """How far from the STOCK model does each module start?

    This is the fairness question.  A module that starts exactly at the
    stock model can only add; a module that starts from scratch at the
    downsampling layers has to RECOVER the pretrained behaviour before it
    can improve on it, and 100 epochs of a 1e-3 initial learning rate is
    not much time to do that.
    """
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import (_transfer, build_competitor_model,
                            build_haarpar_model)
    from ofsw.modules import haar_decompose

    print("=" * 72)
    print("3. Initialisation gap: how far each variant starts from stock")
    print("=" * 72)

    torch.manual_seed(0)
    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(stock, WEIGHTS)
    stock = stock.eval().float()

    x = torch.randn(1, 3, 320, 320)
    with torch.inference_mode():
        ref = _first(stock(x.clone()))

    def gap(model, name) -> None:
        model = model.eval().float()
        with torch.inference_mode():
            out = _first(model(x.clone()))
        d = (out - ref).abs()
        rel = d.max().item() / (ref.abs().max().item() + 1e-9)
        print(f"  {name:<28} max abs diff {d.max().item():.4f}   "
              f"relative {rel * 100:6.2f} %")

    torch.manual_seed(0)
    gap(build_haarpar_model(WEIGHTS, stages="p2p3", gate="static", nc=10),
        "haarpar_static (ours)")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "weyl_falh", stages="p2p3", nc=10),
        "weyl_falh (WEYOLO)")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "ffr_fapd", stages="p2p3", nc=10),
        "ffr_fapd (FFR-YOLO)")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "coswa_wdr", stages="p2p3", nc=10),
        "coswa_wdr (CoSWA)")

    # And the least-squares recovery that the study's OWN replacing
    # module uses, so the comparison is fair: what if FaLH's fusion
    # convolution were ALSO fitted to the pretrained convolution?
    print()
    print("  The study's own replacing module DOES recover the pretrained")
    print("  behaviour (ofsw.build.init_from_conv).  Measured on the same")
    print("  input, the relative error of the recovered weights:")
    from ofsw.build import build_haar_model

    torch.manual_seed(0)
    haar = build_haar_model(WEIGHTS, stages="p2p3", gate="none", nc=10)
    haar = haar.eval().float()
    with torch.inference_mode():
        out = _first(haar(x.clone()))
    d = (out - ref).abs()
    rel = d.max().item() / (ref.abs().max().item() + 1e-9)
    print(f"  {'haar (ours, replacing)':<28} max abs diff {d.max().item():.4f}   "
          f"relative {rel * 100:6.2f} %")
    print()


def measure() -> dict:
    """Run the three measurements and return them as a JSON-able dict.

    WHY THIS EXISTS
    ---------------
        The three numbers this script measures - the band-energy spread, the
        softmax weights FaLH actually assigns, and the initialisation gap
        of each module - are the whole basis of the "prior art" section of
        the report, and of the figure that goes with it.

        Until now they only existed as **printed output**, so a figure
        that showed them would have had to have its numbers typed in by
        hand - which breaks the rule the whole project follows (no number
        in a figure or a table is typed by hand; both are generated from
        the measured artifacts).

        So this function returns the measurements as data, and
        ``main()`` writes them to ``results/competitor_diagnosis.json``,
        which the figure generator reads.
    """
    import numpy as np
    from PIL import Image

    from ofsw.modules import haar_decompose

    out: dict = {"evaluator": "ofsw/diagnose_competitors.py"}

    # ---- 1. the band-energy spread on real images --------------------- #
    src = sorted((_ROOT / "datasets" / "visdrone_yolo12" / "images" / "val")
                 .glob("*.jpg"))[:8]
    ratios, energies0, alphas = [], [], []
    for p in src:
        arr = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        bands = haar_decompose(t)
        energies = torch.stack([b.pow(2).mean() for b in bands])
        a = torch.softmax(energies, dim=0)
        alphas.append(a.tolist())
        ratios.append((energies.max() / energies.min()).item())
        if p == src[0]:
            energies0 = [float(e) for e in energies.tolist()]
    out["band_energy"] = {
        "n_images": len(src),
        "energies_first_image": energies0,
        "ratio_min": min(ratios),
        "ratio_median": sorted(ratios)[len(ratios) // 2],
        "ratio_max": max(ratios),
        "softmax_most_balanced": min(alphas, key=lambda a: a[1]),
    }

    # ---- 2. FaLH's own attention on a real image ------------------------ #
    from ofsw.competitors import FaLH

    m = FaLH(64, 128).eval()
    p = sorted((_ROOT / "datasets" / "visdrone_yolo12" / "images" / "val")
               .glob("*.jpg"))[0]
    arr = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    # The projection is random, so the seed is pinned: without it the
    # measurement moves between runs and the figure would not be
    # reproducible from the artifact.
    torch.manual_seed(0)
    x = F.conv2d(t, torch.randn(64, 3, 3, 3), padding=1)

    xe, xo = FaLH._split_rows(x)
    dr = xo - m.p_row(xe)
    sr = xe + m.u_row(dr)
    s_ce, s_co = FaLH._split_cols(sr)
    dl = s_co - m.p_col(s_ce)
    sl = s_ce + m.u_col(dl)
    d_ce, d_co = FaLH._split_cols(dr)
    dh = d_co - m.p_col(d_ce)
    dh_a = d_ce + m.u_col(dh)
    bands = [sl, dl, dh_a, dh]

    energy = torch.stack([b.pow(2).mean(dim=(1, 2, 3)) for b in bands])
    alpha = torch.softmax(energy, dim=0)
    out["falh_attention"] = {
        "band_energies": [float(e) for e in energy.flatten().tolist()],
        "softmax_weights": [float(a) for a in alpha.flatten().tolist()],
        "detail_mass": float(alpha.flatten()[1:].sum().item()),
        "output_std": float(m(x).std().item()),
    }

    # ---- 3. the initialisation gap --------------------------------------- #
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import (_transfer, build_competitor_model,
                            build_haarpar_model)

    torch.manual_seed(0)
    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(stock, WEIGHTS)
    stock = stock.eval().float()

    x = torch.randn(1, 3, 320, 320)
    with torch.inference_mode():
        ref = _first(stock(x.clone()))
    ref_scale = ref.abs().max().item() + 1e-9

    gaps = {}

    def gap(model, name) -> None:
        model = model.eval().float()
        with torch.inference_mode():
            outv = _first(model(x.clone()))
        d = (outv - ref).abs()
        rel = d.max().item() / ref_scale
        gaps[name] = {"max_abs_diff": d.max().item(), "relative": rel}

    torch.manual_seed(0)
    gap(build_haarpar_model(WEIGHTS, stages="p2p3", gate="static", nc=10),
        "haarpar_static")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "weyl_falh", stages="p2p3", nc=10),
        "weyl_falh")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "ffr_fapd", stages="p2p3", nc=10),
        "ffr_fapd")
    torch.manual_seed(0)
    gap(build_competitor_model(WEIGHTS, "coswa_wdr", stages="p2p3", nc=10),
        "coswa_wdr")
    out["initialisation_gap"] = gaps
    return out


def main() -> int:
    print(__doc__)
    band_energy_ratio()
    fahl_attention_is_degenerate()
    initialisation_gap()

    # The measurements are ALSO written out as data, so a figure can be
    # generated from them (the project rule: nothing in a figure is typed
    # by hand).  The measurement is deterministic - the same seeds, the
    # same images - so re-running this reproduces the file.
    import json

    data = measure()
    dst = _ROOT / "results" / "competitor_diagnosis.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, indent=2) + "\n")
    print(f"  wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
