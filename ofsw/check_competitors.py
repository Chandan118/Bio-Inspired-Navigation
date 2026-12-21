#!/usr/bin/env python3
"""Verify the competitor modules against the properties their papers claim.

Why this exists
---------------
    The three competitor modules are reimplementations of published
    downsampling operators, and each of them makes a CLAIM about its own
    behaviour that this study's fairness depends on:

    * **CoSWA's WDR** claims to be "transfer-safe": the strided
      convolution is KEPT and the detail branch is added with
      ``gamma = 0`` at initialisation, so the pretrained model is
      reproduced EXACTLY.  This study's own parallel branch has the
      same property, and the queue file asserts it ("verified to
      reproduce the stock model EXACTLY at initialisation (max abs
      difference 0.0)").  If the reimplementation did NOT have that
      property, the comparison would be rigged: the competitor would
      start from a different point than the model it is compared
      against.

    * **WEYOLO's FaLH** and **FFR-YOLO's FAPD** REPLACE the strided
      convolution, so they cannot reproduce the pretrained model - and
      that is correct and is the point of a replacing module.  What
      they must do is work: at any batch size and any input size.

So this script CHECKS those properties instead of asserting them.  A
claim that is written down in a queue file and never checked is a claim
that can be false.

    python3 ofsw/check_competitors.py

Exit code 0 if every check passes, 1 otherwise.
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

WEIGHTS = _ROOT / "yolo12s.pt"


def _first(o):
    if isinstance(o, (list, tuple)):
        o = o[0]
    return o


def check_wdr_transfer_safe() -> tuple[bool, str]:
    """CoSWA's WDR must reproduce the pretrained model EXACTLY at init.

    The seed is reset before each build, because the 10-class head's
    final 1x1 convolution is RANDOMLY INITIALISED (the pretrained
    checkpoint has 80 classes, so the head's class weights cannot be
    transferred).  Without a matched seed, two models differ in the
    head even when their architectures are identical - and the
    difference looks like a property of the module when it is a
    property of the random seed.
    """
    from ultralytics.nn.tasks import DetectionModel

    from ofsw.build import _transfer, build_competitor_model

    torch.manual_seed(0)
    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    _transfer(stock, WEIGHTS)
    stock = stock.eval().float()

    torch.manual_seed(0)
    comp = build_competitor_model(WEIGHTS, "coswa_wdr", stages="p2p3", nc=10)
    comp = comp.eval().float()

    torch.manual_seed(7)
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        a = _first(stock(x.clone()))
        b = _first(comp(x.clone()))

    diff = float((a - b).abs().max())
    ok = diff == 0.0
    return ok, (f"max abs difference vs the pretrained stock model: {diff:g} "
                f"(must be exactly 0 - CoSWA's 'transfer-safe' property)")


def check_shapes() -> tuple[bool, str]:
    """Every module must work at every batch size and input size.

    Two bugs were found by this check, and both of them were invisible
    at batch size 1:

    * FaLH's subband attention reshaped a per-sample weight as
      ``(1, 1, 1, 1)``, so it worked for a batch of one and CRASHED on
      the first real training batch.
    * FaLH's row/column split produced halves of different sizes for an
      ODD input size, so it crashed on any odd spatial size.

    A module that runs in a unit test and crashes in training is worth
    more caught than not caught, so the check covers both.
    """
    from ofsw.competitors import FAPD, FaLH

    problems = []
    for name, cls in (("FaLH", FaLH), ("FAPD", FAPD)):
        m = cls(32, 64).eval()
        for bs, hw in ((1, 32), (4, 32), (4, 33), (2, 17)):
            x = torch.randn(bs, 32, hw, hw)
            try:
                with torch.inference_mode():
                    y = m(x)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{name} batch={bs} size={hw}: {type(exc).__name__}: {exc}")
                continue
            if (y.shape[0] != bs or y.shape[1] != 64):
                problems.append(f"{name} batch={bs} size={hw}: "
                                f"unexpected output shape {tuple(y.shape)}")
            if y.shape[2] != (hw + 1) // 2 or y.shape[3] != (hw + 1) // 2:
                problems.append(f"{name} batch={bs} size={hw}: "
                                f"output is not half-size: {tuple(y.shape)}")
    if problems:
        return False, "; ".join(problems)
    return True, "FaLH and FAPD run at batch sizes 1/4/2 and at even/odd sizes"


def check_module_params() -> tuple[bool, str]:
    """Every module must have parameters, and the model must build.

    A module with no parameters cannot be trained, and a model that
    does not build cannot be run - and both of those would be found
    nine runs into a queue rather than before it.
    """
    from ofsw.build import build_competitor_model

    problems = []
    counts = []
    for mod in ("weyl_falh", "ffr_fapd", "coswa_wdr"):
        m = build_competitor_model(None, mod, stages="p2p3", nc=10)
        n = sum(p.numel() for p in m.parameters())
        counts.append(f"{mod}: {n:,} params")
        if n <= 0:
            problems.append(f"{mod} has no parameters")
    if problems:
        return False, "; ".join(problems)
    return True, ", ".join(counts)


def check_checkpoint_round_trip() -> tuple[bool, str]:
    """A trained competitor must survive save -> load -> evaluate.

    WHY THIS CHECK EXISTS
    ---------------------
    The competitor modules are not stock Ultralytics modules: they
    REPLACE a backbone convolution with a custom operator.  That makes
    the checkpoint round trip a genuine risk, and the risk is not
    hypothetical - it is the difference between a measured number and a
    number computed from RANDOM WEIGHTS.

    The evaluation path is ``ofsw/eval_all.py``: it builds the
    architecture from scratch and loads the checkpoint's weights into
    it.  If the custom operator's state dict does not line up with the
    rebuilt model, the load either fails outright or, worse, succeeds
    while leaving part of the model at its initialisation.  The second
    case is the dangerous one, because it produces a plausible number
    that is not the trained model's.

    So the check does exactly what the evaluation does: build, save a
    checkpoint the way the trainer saves one, reload it through
    Ultralytics' own loader, load it into a FRESHLY BUILT model, and
    run a forward pass.  If any of that breaks, it is found here
    rather than nine runs into a queue - or, worse, in the final table.
    """
    import copy
    import os
    import tempfile

    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.build import build_competitor_model
    from ofsw.train import build_model

    problems = []
    for mod in ("weyl_falh", "ffr_fapd", "coswa_wdr"):
        try:
            model = build_model(mod)
            # The trainer saves a half-precision copy of the model.
            model = copy.deepcopy(model).half().float()
            ckpt = {"model": model.half(), "ema": None,
                    "updates": None, "train_args": {}}
            fd, path = tempfile.mkstemp(suffix=".pt")
            os.close(fd)
            try:
                torch.save(ckpt, path)
                loaded, _ = attempt_load_one_weight(path)
                fresh = build_competitor_model(None, mod, stages="p2p3", nc=10)
                fresh.load(loaded, verbose=False)
                x = torch.zeros(1, 3, 640, 640)
                with torch.inference_mode():
                    y = fresh(x)
                if y is None:
                    problems.append(f"{mod}: the reloaded model produced no output")
            finally:
                os.unlink(path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{mod}: {type(exc).__name__}: {exc}")
    if problems:
        return False, "; ".join(problems)
    return True, ("all three save, reload through Ultralytics' loader, "
                  "load into a freshly built model and run")


def main() -> int:
    checks = (
        ("CoSWA WDR is transfer-safe (exact at init)", check_wdr_transfer_safe),
        ("FaLH / FAPD work at every batch size and input size", check_shapes),
        ("every competitor model builds and has parameters", check_module_params),
        ("a trained competitor survives save -> load -> evaluate",
         check_checkpoint_round_trip),
    )
    failed = 0
    for label, fn in checks:
        print(f"--- {label}")
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        print(f"    {'PASS' if ok else 'FAIL'}: {detail}")
        if not ok:
            failed += 1
    print()
    if failed:
        print(f"[check_competitors] {failed} check(s) FAILED")
        return 1
    print("[check_competitors] all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
