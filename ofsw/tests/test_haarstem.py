"""Tests for the HaarConv stem driver (``haarstem_yolo12.py``).

Every test here pins a defect that has already occurred once while
building the stem:

1. The stem YAML silently carried a 4-level (P2-style) head while every
   comparison was against the stock 3-level head.  The arm was therefore
   not a stem-vs-stock comparison - the architecture changed as well as
   the stem, and the cost target could not be met.

2. The Detect-head hook filtered positional args for tensors, but the
   head receives a LIST, so nothing was captured.  The equivalence
   check then compared two empty lists and reported a difference of
   0.0 - a check that passed vacuously and would have certified any
   broken inflation as faithful.

Run::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 -m pytest ofsw/tests/test_haarstem.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()


@pytest.fixture(scope="module")
def driver():
    sys.path.insert(0, str(_ROOT))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "haarstem_yolo12", str(_ROOT / "haarstem_yolo12.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stem_yaml_matches_the_stock_head(driver):
    """The stem YAML must keep the stock P3/P4/P5 head.

    The comparison that the gates use is stem-vs-stock, so the ONLY
    allowed difference is layer 0.  A P2-level Detect head would add an
    extra detection level - a different architecture, not a stem - and
    would show up in the GFLOPs and the AP as an architecture effect
    that the paper could not attribute to the stem.
    """
    import yaml as _yaml

    for levels in (1, 2):
        for mode in ("haar", "s2d"):
            yaml_path = driver.write_yaml(levels=levels, mode=mode, nc=10)
            raw = _yaml.safe_load(yaml_path.read_text())

            detect = [r for r in raw["head"] if r[2] == "Detect"]
            assert len(detect) == 1, "the yaml must have exactly one Detect layer"
            sources = detect[0][0]
            assert sources == [14, 17, 20], (
                f"levels={levels} mode={mode}: the Detect inputs are "
                f"{sources}, not the stock [14, 17, 20] (P3, P4, P5)"
            )
            # The neck rows are the stock ones: no P2 upsample-and-concat
            # stage.  The P2 stage is recognisable as a Concat with the
            # backbone P2 layer (index 1).
            concats = [r for r in raw["head"] if r[2] == "Concat"]
            for row in concats:
                assert 1 not in row[0], (
                    f"levels={levels} mode={mode}: a neck Concat reads the "
                    f"backbone P2 layer - this is a P2 head, not the stock one"
                )


def test_head_hook_captures_all_detection_levels(driver):
    """``_head_inputs`` must return one tensor per detection level.

    The Detect head receives its feature maps as a LIST.  A hook that
    filters the positional args for bare tensors captures nothing, and
    the equivalence check then compares two empty lists - which passes
    with a difference of exactly 0.0 for ANY model, including a random
    one.  This test pins the count (3 for the stock P3/P4/P5 head), so
    a vacuous capture is a failure rather than a pass.
    """
    from ultralytics.nn.tasks import DetectionModel

    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    stock.eval()
    with torch.no_grad():
        out = driver._head_inputs(stock, torch.zeros(1, 3, 64, 64))
    assert len(out) == 3, (
        f"captured {len(out)} head inputs, expected 3 (P3, P4, P5) - "
        "the hook is not seeing the head's feature maps"
    )


def test_stem_matches_stock_grid_same_size(driver):
    """A levels=1 stem must match the stock model point-for-point.

    At ``levels=1`` the stem's total stride is 2, the same as the stock
    first convolution, so the grids are IDENTICAL at the SAME input
    size.  The inflated stem must therefore reproduce the stock
    features closely - this is the only configuration where an exact
    same-input comparison is meaningful, and it validates the inflation
    machinery independent of the grid question.
    """
    from pathlib import Path as _Path

    import torch.nn as _nn

    pretrained = _Path("/home/chandan/munna/yolo12s.pt")
    if not pretrained.exists():
        pytest.skip("yolo12s.pt not available")

    from ultralytics.nn.modules import Conv, HaarConv
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    weights, _ = attempt_load_one_weight(str(pretrained))
    stock = DetectionModel("yolo12s.yaml", nc=10, verbose=False)
    stock.load(weights, verbose=False)
    stock.eval()

    stem_model = driver.build_stem_model(levels=1, mode="haar", nc=10,
                                         pretrained=pretrained, inflate=True)
    stem_model.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        sf = driver._head_inputs(stock, x)
        tf = driver._head_inputs(stem_model, x)

    assert len(sf) == len(tf) == 3, "both models must have 3 head levels"
    for i, (a, b) in enumerate(zip(sf, tf)):
        assert a.shape == b.shape, (
            f"level {i}: stock {tuple(a.shape)} vs stem {tuple(b.shape)}"
        )
    rel = max((a - b).norm() / a.norm() for a, b in zip(sf, tf)).item()
    assert rel < 0.25, f"relative feature error {rel:.3f} is too high"


def test_p2_stem_model_differs_from_the_reference_only_in_layer_0(driver):
    """The P2 arm's two models must be identical except for the stem.

    The P2 head's layers are NOT in the pretrained checkpoint - they are
    new layers, so they are RANDOMLY INITIALISED.  Two separately built
    P2 models therefore carry DIFFERENT random necks, and a comparison
    between them measures the two random necks rather than the stem.

    That is exactly what the first build check of the Phase P arm
    reported: a 1.42 relative error, which looked like a broken
    inflation and was nothing of the kind.  The fix is that the
    reference model's weights are copied into the stem model, so the two
    models differ in layer 0 only.

    This test pins that fix: without it, the reference and the stem model
    differ in ~800 tensors.
    """
    from pathlib import Path as _Path

    pretrained = _Path("/home/chandan/munna/yolo12s.pt")
    if not pretrained.exists():
        pytest.skip("yolo12s.pt not available")

    reference = driver.build_reference_model(head="p2", nc=10,
                                             pretrained=pretrained)
    stem_model = driver.build_stem_model(levels=2, mode="haar", nc=10,
                                         pretrained=pretrained, inflate=True,
                                         head="p2", reference=reference)

    ref_sd = reference.model.state_dict()
    own_sd = stem_model.model.state_dict()
    differing = [
        k for k in ref_sd
        if not k.startswith("0.")
        and k in own_sd
        and own_sd[k].shape == ref_sd[k].shape
        and not torch.allclose(ref_sd[k], own_sd[k], atol=1e-8)
    ]
    assert not differing, (
        f"{len(differing)} tensors differ between the P2 reference and the "
        f"P2+stem model outside layer 0 (first: {differing[:5]}) - the P2 "
        "neck is randomly initialised, so the two models would be "
        "comparing two different random necks"
    )


def test_p2_equivalence_check_passes(driver):
    """The P2 arm's build check must PASS at the declared tolerance.

    The check compares the P2+stem model's head inputs against the P2
    reference's.  It can only mean anything if the two models share
    their initialisation (see the test above), and it must land inside
    the 2 % relative tolerance that the plan declares.
    """
    from pathlib import Path as _Path

    pretrained = _Path("/home/chandan/munna/yolo12s.pt")
    if not pretrained.exists():
        pytest.skip("yolo12s.pt not available")

    passed, _abs_diff, rel = driver.check_equivalence(
        imgsz=1280, levels=2, mode="haar", head="p2", pretrained=pretrained
    )
    assert passed, (
        f"the P2+Haar stem does not reproduce the P2 reference at "
        f"initialisation (relative error {rel:.5f}, tolerance 0.02)"
    )


def test_the_checkpoint_must_match_the_family(driver):
    """The build check must REFUSE a checkpoint from the other family.

    A defect that occurred while wiring up the second detector family.
    ``--family`` selects the ARCHITECTURE and the checkpoint is a
    separate argument, and the command line defaulted the checkpoint to
    ``yolo12s.pt`` for every family.  So ``--family yolo11`` built the
    YOLO11 architecture, loaded it with YOLOv12's weights, and inflated
    the stem from a YOLOv12 first convolution that was not in the model
    at all.

    The result was a build check that reported a PASS (0.0116) for the
    arm whose correct answer is a FAIL (0.0236) - because it was
    measuring the difference between two RANDOMLY INITIALISED layer-0
    convolutions, which is small, and calling it the stem.

    A check that compares the wrong pair of models is not a weak check,
    it is a wrong answer presented as evidence.  So the mismatch must be
    REFUSED, not guessed.
    """
    import subprocess
    import sys as _sys

    yolo11 = _ROOT / "yolo11s.pt"
    yolo12 = _ROOT / "yolo12s.pt"
    if not (yolo11.exists() and yolo12.exists()):
        pytest.skip("both checkpoints are needed for this test")

    # The mismatch must be refused, and the refusal must be quick: the
    # check must not get as far as building anything.
    r = subprocess.run(
        [_sys.executable, str(_ROOT / "haarstem_yolo12.py"), "build",
         "--family", "yolo11", "--head", "p2", "--imgsz", "1280",
         "--pretrained", str(yolo12)],
        capture_output=True, text=True, timeout=600,
        cwd=str(_ROOT),
    )
    assert r.returncode != 0, (
        "the check ran with --family yolo11 and the yolo12s.pt checkpoint; "
        "it must REFUSE, because the two families have different first "
        "convolutions and the comparison would be against the wrong "
        "function"
    )
    assert "REFUSING" in (r.stdout + r.stderr), (
        "the refusal must say that it is refusing; got:\n"
        f"{r.stdout}\n{r.stderr}"
    )


def test_the_family_selects_its_own_checkpoint(driver):
    """With no ``--pretrained``, the family must pick its OWN checkpoint.

    This is the other half of the fix: the checkpoint is DERIVED from the
    family rather than defaulting to YOLOv12's for every family.
    """
    import subprocess
    import sys as _sys

    r = subprocess.run(
        [_sys.executable, str(_ROOT / "haarstem_yolo12.py"), "build",
         "--family", "yolo11", "--head", "p2", "--imgsz", "1280"],
        capture_output=True, text=True, timeout=1800,
        cwd=str(_ROOT),
    )
    out = r.stdout + r.stderr
    assert "REFUSING" not in out, (
        f"the family did not pick its own checkpoint:\n{out}"
    )
    # The YOLO11 stem is KNOWN to fail the check (phaseP2_yolo11_check.md),
    # so the exit code is 1 here.  What matters is that it ran at all and
    # reported a real number rather than a spurious PASS.
    assert "worst relative head-input error" in out, (
        f"the check did not report a number:\n{out}"
    )
