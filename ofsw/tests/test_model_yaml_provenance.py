"""The model yamls must not depend on which arm ran last.

THE DEFECT
----------
    ``haarstem_yolo12.write_yaml`` wrote the stem model's yaml into
    ``ofsw/`` with a name derived only from (family, head, levels, mode),
    but the yaml's ``nc:`` line is interpolated from the DATASET:
    VisDrone has 10 classes and AI-TOD has 8.  So building an AI-TOD
    arm overwrote the shared yaml with ``nc: 8``, and the next VisDrone
    build inherited it.

    It was harmless for the measurements - ``nc`` is passed to
    ``DetectionModel(...)`` explicitly at build time, so the yaml's value
    is a default that is immediately overridden - but it is a shared file
    whose content depends on run order, and a reader of the tree cannot
    tell which dataset it describes.

    The fix puts the class count in the FILENAME, so two datasets with
    different class counts cannot name the same file.  This test holds
    that fix in place.

WHAT IT CHECKS
--------------
    1. every stem yaml under ``ofsw/`` that carries an ``nc:`` line has
       the class count in its FILENAME, and the two agree;
    2. no stem yaml is left over from the old naming scheme, i.e. there
       is no ``*-haarstem-l*-*.yaml`` without an ``nc`` suffix, because
       such a file is exactly the shared one that gets overwritten;
    3. building with two different class counts produces two DIFFERENT
       paths - the property the fix relies on.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

YAML_DIR = ROOT / "ofsw"


def _stem_yamls() -> list[Path]:
    return sorted(YAML_DIR.glob("*haarstem-l*.yaml"))


def test_every_stem_yaml_names_its_class_count() -> None:
    yamls = _stem_yamls()
    assert yamls, "no stem yamls were found - the glob is wrong"
    for p in yamls:
        text = p.read_text()
        m = re.search(r"^nc:\s*(\d+)\s*$", text, re.M)
        if not m:
            continue
        nc = int(m.group(1))
        # the class count must be in the file name
        assert f"-nc{nc}" in p.name, (
            f"{p.name} carries 'nc: {nc}' but the class count is not in "
            f"its name.  A file whose name does not carry its class "
            f"count is shared between datasets, and the last arm to be "
            f"built overwrites it for the others."
        )


def test_no_legacy_shared_stem_yaml_remains() -> None:
    """No stem yaml may exist under the OLD, dataset-agnostic name.

    Such a file is the shared one: it is what an AI-TOD build overwrites
    with ``nc: 8`` while a VisDrone build is using it.
    """
    legacy = []
    for p in _stem_yamls():
        # a legacy name is one with no -nc<N> token at all
        if not re.search(r"-nc\d+", p.name):
            legacy.append(p.name)
    assert not legacy, (
        "these stem yamls still use the dataset-agnostic name, so an "
        f"AI-TOD build overwrites them for the VisDrone arms: {legacy}"
    )


def test_two_class_counts_produce_two_different_paths() -> None:
    """The property the fix relies on, checked on the real function."""
    import haarstem_yolo12

    a = haarstem_yolo12.write_yaml(levels=2, mode="haar", nc=10,
                                   head="p2", family="yolo12")
    b = haarstem_yolo12.write_yaml(levels=2, mode="haar", nc=8,
                                   head="p2", family="yolo12")
    try:
        assert a != b, (
            "writing the VisDrone and AI-TOD stem yamls produced the same "
            "path, so the two datasets still share one file"
        )
        assert a.exists() and b.exists()
        assert "-nc10" in a.name and "-nc8" in b.name
        assert "nc: 10" in a.read_text()
        assert "nc: 8" in b.read_text()
    finally:
        # leave the tree as we found it
        for p in (a, b):
            if p.exists():
                p.unlink()
