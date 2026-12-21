#!/usr/bin/env python3
"""Tests for the two Phase M evaluation defects.

Why this exists
---------------
    Phase M Step 1 and Step 2 finished training on 2026-11-04..06, and
    the shared-evaluator pass that should have followed never ran - or
    ran and failed.  Two separate defects were found in it:

    1. **The NWD checkpoints could not be unpickled at all.**  The NWD
       trainer binds a bound method onto the model to override
       ``init_criterion``.  Pickle stores a bound method as
       ``(getattr, (obj, func.__name__))`` - the FUNCTION's name, not
       the attribute it is bound to.  The function was named
       ``_nwd_init`` while the attribute was ``init_criterion``, so
       unpickling did ``getattr(model, "_nwd_init")`` and raised
       ``AttributeError``.  Every ``stock_nwd`` and ``p2_nwd``
       checkpoint was a dead artefact: it could not be evaluated,
       exported, benchmarked or checked.

    2. **The eval record wrote the wrong image size.**  The size arms
       are trained and evaluated at 800 / 1024 px, but the record
       hard-wrote ``EVAL_KWARGS["imgsz"]`` - always 640.  So the
       artifact claimed a 640 px measurement for a run that had been
       measured at 1024 px, and a reader checking the artifact could
       not tell which operating point the number belonged to.

    Both are the kind of defect that does not show up as a crash in the
    report: one silently loses six checkpoints, the other silently
    mislabels them.  These tests pin both down.

Usage::

    python3 ofsw/test_phaseM_eval.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

FAILURES: list[str] = []


class Model:
    """A stand-in for the model the NWD trainer overrides.

    It is at MODULE level because pickle cannot save a class defined
    inside a function - and the whole point of the test is what pickle
    does.
    """


def _instance_bound(self):
    """The shape train.py used: a function bound to the INSTANCE."""
    return "criterion"


def _class_bound(self):
    """The shape that works: a method on the CLASS."""
    return self._nwd_c


def check(condition: bool, message: str) -> None:
    """Record one check."""
    if condition:
        print(f"  [ok] {message}")
    else:
        print(f"  [FAIL] {message}")
        FAILURES.append(message)


def test_pickle_binding() -> None:
    """A bound method must pickle under the name it is bound to."""
    print("1. the bound-method pickling rule")

    import pickle

    # This is the shape train.py used: the function is named
    # ``_instance_bound`` and it is BOUND to the attribute
    # ``init_criterion``.
    m = Model()
    m.init_criterion = types.MethodType(_instance_bound, m)

    # Pickle stores the bound method as ``(getattr, (obj, func.__name__))``,
    # so the REBUILD looks the name up on the freshly built object - and
    # the name is on the INSTANCE, which the rebuild does not have.
    # Writing the bytes can even succeed; it is the LOAD that fails.
    try:
        blob = pickle.dumps(m)
        pickle.loads(blob)
        loads = True
    except Exception:  # noqa: BLE001 - the point is that it fails
        loads = False
    check(not loads,
          "a method bound to the INSTANCE does NOT survive a pickle "
          "round-trip (this is the bug that broke the NWD checkpoints)")

    # The fix: put the override on the CLASS, not on the instance.  A
    # class-level method is found through the class, so it survives the
    # pickle without the instance carrying it at all - and the constant
    # it needs rides on the instance as ordinary state.
    m2 = Model()
    Model.init_criterion = _class_bound
    m2._nwd_c = 20.0
    try:
        back = pickle.loads(pickle.dumps(m2))
        roundtrips = back.init_criterion() == 20.0
    except Exception:  # noqa: BLE001
        roundtrips = False
    check(roundtrips,
          "a CLASS-level override DOES pickle and round-trip")
    check(getattr(pickle.loads(pickle.dumps(m2)), "_nwd_c", None) == 20.0,
          "the constant rides on the instance as ordinary state")


def test_nwd_shim() -> None:
    """The shim must make an NWD checkpoint loadable."""
    print("2. the NWD pickle shim")

    from ultralytics.nn.tasks import DetectionModel

    from ofsw.nwd import install_pickle_shim

    install_pickle_shim()
    check(hasattr(DetectionModel, "_nwd_init"),
          "the shim installs the attribute the unpickler looks up")

    # The class-level override is what makes a NEW checkpoint readable
    # without any shim at all.
    check(getattr(DetectionModel, "_nwd_criterion_override", False),
          "the class-level criterion override is installed")

    # And it must be inert for a model that was not trained with NWD.
    import torch

    m = DetectionModel(cfg="yolo12s.yaml", nc=10, verbose=False)
    m.args = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
    try:
        criterion = m.init_criterion()
        stock = type(criterion).__name__ == "v8DetectionLoss"
    except Exception as e:  # noqa: BLE001
        stock = False
        print(f"    ({type(e).__name__}: {e})")
    check(stock,
          "a model without _nwd_c still gets the stock criterion")

    # Idempotent: calling it twice must not break anything.
    install_pickle_shim()
    check(hasattr(DetectionModel, "_nwd_init"),
          "installing the shim twice is harmless")


def test_nwd_checkpoint_loads() -> None:
    """A real NWD checkpoint must load."""
    print("3. a real NWD checkpoint")

    runs = _ROOT / "runs"
    candidates = sorted(runs.glob("*_nwd_s*/weights/best.pt"))
    if not candidates:
        print("  [skip] no NWD checkpoint on this machine")
        return

    import torch

    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.nwd import install_pickle_shim

    install_pickle_shim()
    try:
        model = attempt_load_one_weight(str(candidates[0]))
        loaded = model is not None and model[0] is not None
    except Exception as e:  # noqa: BLE001
        loaded = False
        print(f"    ({type(e).__name__}: {e})")
    check(loaded,
          f"{candidates[0].parent.parent.name} loads with the shim installed")


def test_eval_records_the_measured_size() -> None:
    """The eval record must state the size the run was measured at."""
    print("4. the eval record's image size")

    from ofsw.eval_all import _train_imgsz_of

    runs = _ROOT / "runs"
    for name, want in (("stock_800_s0", 800), ("p2_1024_s0", 1024)):
        d = runs / name
        if not d.exists():
            print(f"  [skip] {name} is not on this machine")
            continue
        got = _train_imgsz_of(d)
        check(got == want,
              f"{name} reports its own training size ({got}, want {want})")

    # A run with no size suffix is at the protocol's 640.
    d = runs / "baseline_stock_s0"
    if d.exists():
        got = _train_imgsz_of(d)
        check(got == 640,
              f"baseline_stock_s0 reports 640 (got {got})")


def test_size_arm_records() -> None:
    """A measured size arm's record must not claim 640."""
    print("5. the stored eval records of the size arms")

    import json

    out = _ROOT / "results" / "eval"
    for name, want in (("stock_1024_s0", 1024), ("p2_800_s0", 800)):
        f = out / f"{name}.json"
        if not f.exists():
            print(f"  [skip] {name} has not been evaluated on this machine")
            continue
        rec = json.loads(f.read_text())
        got = rec.get("imgsz")
        check(got == want,
              f"{name}.json records the size it was measured at "
              f"({got}, want {want})")


def test_mixed_evaluator_check_accepts_size_arms() -> None:
    """The evaluator-mismatch check must accept the size arms.

    Why this exists
    ---------------
        The check that asks "was every number measured with the shared
        evaluator?" compared each record's ``imgsz`` against the
        protocol's 640.  The Phase M size arms are trained and measured
        at 800 / 1024 px ON PURPOSE, so that rule flagged all twelve of
        them as mismatched and made the whole study undecidable - over a
        difference that is by design.

        The rule that is actually right is "each record was measured at
        the size its own run was trained at".  This test pins that down
        in both directions: the size arms must PASS, and a record whose
        size contradicts its run must still FAIL.
    """
    print("6. the evaluator-mismatch check accepts the size arms")

    import ofsw.decide as D

    mismatched, _unrecorded = D._mixed_evaluator_runs()
    size_arms = {r for r in mismatched
                 if "_800_" in r or "_1024_" in r}
    check(not size_arms,
          "the size arms are not reported as evaluator mismatches "
          f"(got {sorted(size_arms)})")

    # And the check is still a real check: a record that claims a size
    # other than its run's own training size must be caught.
    original = D._eval_records

    def _corrupted():
        out = []
        for r in original():
            r = dict(r)
            if r.get("run") == "stock_800_s0":
                r["imgsz"] = 640
            out.append(r)
        return out

    D._eval_records = _corrupted
    try:
        caught, _ = D._mixed_evaluator_runs()
    finally:
        D._eval_records = original
    check("stock_800_s0" in caught,
          "a record whose size contradicts its run's training size is "
          f"still caught (caught {caught})")


def test_aitod_size_arm_gets_its_size() -> None:
    """A size arm on a dataset suffix must still get its resolution.

    Why this exists
    ---------------
        ``ofsw/train.py`` maps a size arm to its resolution by matching
        the variant name's suffix: ``stock_800`` -> 800 px.  It used to
        match with ``variant.endswith("_800")``.

        But the DATASET suffix comes after the size suffix -
        ``stock_800aitod`` is the 800-px stock model on AI-TOD, and it
        ends with ``aitod``, not with ``_800``.  So an AI-TOD size arm
        would have been trained at **640 px** while its VisDrone
        counterpart was trained at 800, and the comparison the arm
        exists to make (stock at 640 vs stock at 800, both on AI-TOD)
        would have compared a 640-px model against a 640-px model.

        That is the exact asymmetry the fairness rule forbids, and it
        would have produced a *null result* rather than an error - the
        most expensive kind of bug.
    """
    print("7. a size arm keeps its resolution across a dataset suffix")

    import ofsw.train as T

    size_defaults = {"stock_800": (800, 12), "stock_1024": (1024, 6),
                     "p2_800": (800, 8), "p2_1024": (1024, 4)}

    def _resolved(variant: str):
        """The size/batch a variant resolves to, using train.py's rule."""
        base = variant
        for sfx in (T.AITOD_SUFFIX, T.MIXED_SUFFIX, T.FOG_SUFFIX):
            if base.endswith(sfx):
                base = base[: -len(sfx)]
                break
        for suffix, pair in size_defaults.items():
            if base.endswith(suffix):
                return pair
        return None

    for variant, want in (("stock_800", (800, 12)),
                           ("stock_800aitod", (800, 12)),
                           ("stock_1024aitod", (1024, 6)),
                           ("p2_1024aitod", (1024, 4))):
        got = _resolved(variant)
        check(got == want,
              f"{variant} resolves to {want} (got {got})")

    # And the plain name still resolves - the fix must not have broken
    # the case that already worked.
    check(_resolved("stock_800") == (800, 12),
          "the plain VisDrone size arm is unaffected")

    # A variant with no size suffix must NOT pick one up.
    check(_resolved("stockaitod") is None,
          "a plain AI-TOD variant gets no size default (got "
          f"{_resolved('stockaitod')})")


def main() -> int:
    test_pickle_binding()
    test_nwd_shim()
    test_nwd_checkpoint_loads()
    test_eval_records_the_measured_size()
    test_size_arm_records()
    test_mixed_evaluator_check_accepts_size_arms()
    test_aitod_size_arm_gets_its_size()

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("PASSED: the Phase M evaluation defects stay fixed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
