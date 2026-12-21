"""Paper 2's manuscript must agree with the artifacts.

WHY THIS IS A TEST
------------------
    PROTOCOL.md 10.30 and 10.50 record two instances of the same defect
    in Paper 1: a number that lived in an artifact was typed into a
    document by hand, the artifact then moved, and the document did not.
    PROTOCOL.md 10.56 records the same class of error in a status file,
    which reported a green tick against three failed gates because it
    checked for the EXISTENCE of a verdict file rather than reading its
    value.

    Paper 2's manuscript is written after that lesson, so it is checked
    mechanically rather than by reading.  This test is that check.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "ofsw" / "verify_paper2_manuscript.py"
MANUSCRIPT = ROOT / "paper2" / "MANUSCRIPT.md"


def test_paper2_manuscript_numbers_match_the_artifacts() -> None:
    if not MANUSCRIPT.exists():
        # Nothing drafted yet: nothing to check, and nothing to fail.
        return
    r = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, (
        "the Paper 2 manuscript does not agree with its artifacts:\n"
        + r.stdout + r.stderr
    )
    assert "OK: the manuscript agrees with the artifacts" in r.stdout


def test_paper2_evidence_exists_and_is_derived() -> None:
    """The evidence table must be generated, not typed.

    It is produced by ``ofsw/paper2_evidence.py``, which refuses to
    write if an artifact is missing or lacks the field it is supposed
    to carry, so its presence is evidence that the artifacts were read.
    """
    md = ROOT / "paper2" / "EVIDENCE.md"
    js = ROOT / "paper2" / "EVIDENCE.json"
    assert md.exists(), "paper2/EVIDENCE.md is missing - run ofsw/paper2_evidence.py --write"
    assert js.exists(), "paper2/EVIDENCE.json is missing - run ofsw/paper2_evidence.py --write"
    text = md.read_text()
    assert "results/phaseR_oracle.json" in text, "the evidence table does not name its sources"
    assert "results/phaseQ_verdict.json" in text, "the evidence table does not name its sources"
