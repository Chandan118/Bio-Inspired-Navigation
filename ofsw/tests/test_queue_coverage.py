"""The declared-job check must agree with the evidence when it reports a gap.

WHY THESE TESTS EXIST
--------------------
    ``ofsw/queue_coverage.py`` is the standing check that catches a
    declared job with no measurement (PROTOCOL.md 10.75, 10.76).  On
    2026-12-10 it printed ``tilemix_736aitod_s0 (250/250 epochs)`` under
    the label "INCOMPLETE (short of the declared epochs)" - a label and
    a count that contradicted each other - and it flagged that arm even
    though its measurement existed in ``results/phaseR_r4_aitod_*.json``.
    A check that cries wolf is a check that gets ignored, so these
    tests pin both behaviours:

      * an arm measured through a Phase R artifact counts as measured;
      * a run that reached every declared epoch is never called
        "incomplete", whatever else it is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ofsw import queue_coverage  # noqa: E402


def test_a_phase_r_measured_arm_is_not_reported_as_missing() -> None:
    """The AI-TOD method arm was measured - the R4a artifact names it."""
    measured = queue_coverage._measured_by_phase_r()
    method = json.loads(
        (ROOT / "results" / "phaseR_r4_aitod_method.json").read_text())
    assert method["run"] in measured


def test_incomplete_never_holds_a_run_at_its_declared_epochs() -> None:
    """A label and a count must not contradict each other."""
    rep = queue_coverage.build()
    for row in rep["incomplete"]:
        declared = row.get("epochs_declared")
        done = row.get("epochs_done")
        assert not (declared and done is not None and done >= declared), (
            f"{row['run']} is in 'incomplete' at {done}/{declared} epochs")
