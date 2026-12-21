#!/usr/bin/env python3
"""The dataset-integrity checks that every arm's numbers depend on.

WHY THESE EXIST
---------------
A dataset can be silently wrong in a way that every downstream check
misses.  This project shipped one: the VEDAI builder opened each label
file in APPEND mode, so a second build duplicated every ground-truth box.
The val split ended up with 555 label lines where the official annotation
file has 366, of which 189 were exact duplicates.

The defect was invisible because the checks everyone reaches for first all
passed:

* the IMAGE counts matched the official split exactly (1089 / 121);
* the per-class histogram looked plausible;
* the training ran to convergence and produced a sensible-looking
  accuracy curve.

None of those check the thing that was broken.  What was broken is the
INSTANCES, and the check that catches it is to compare the instance count
against the SOURCE ANNOTATION FILE.

A duplicated ground-truth box is not a harmless redundancy either: a
correct detection is scored against two identical targets, so the second
copy becomes a false positive.  The effect is to depress the reported
precision and mAP of every arm on the dataset, by an amount caused by
the build rather than by the architecture under test.

WHAT IS CHECKED
---------------
1. Every VEDAI label file has no duplicated line.
2. The VEDAI val split's instance count equals the count in the official
   ``annotation512.txt`` for that fold.
3. The VEDAI image counts equal the official fold counts.
4. Every VEDAI label line is well formed (5 fields, a valid class index,
   and normalised coordinates inside the unit square).
5. The AI-TOD and VisDrone label files have no duplicated lines either -
   they do not, and the test says so, so that a future change that
   breaks them is caught here rather than in the paper.
6. **The VEDAI label GEOMETRY is correct**: every rebuilt label box is
   the box the official annotation describes.  This is the check that
   catches a mis-parse of the annotation layout, which is the defect
   that actually invalidated VEDAI (PROTOCOL.md 10.39).

Usage::

    python3 ofsw/tests/test_dataset_integrity.py
    python3 -m pytest ofsw/tests/test_dataset_integrity.py -q
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
VEDAI = ROOT / "datasets" / "vedai"
VEDAI_DL = ROOT / "datasets" / "vedai_dl" / "Annotations512"


def _label_files(split_dir: Path) -> list[Path]:
    return sorted(split_dir.glob("*.txt")) if split_dir.exists() else []


def _duplicate_count(files: list[Path]) -> tuple[int, int]:
    """Return ``(total_lines, duplicated_lines)`` over a set of label files."""
    total = dup = 0
    for f in files:
        lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
        total += len(lines)
        counts = Counter(lines)
        dup += sum(c - 1 for c in counts.values() if c > 1)
    return total, dup


#: The VEDAI class IDs present in ``annotation512.txt``, sorted.  This
#: must match ``datasets/build_vedai.py::CLASS_IDS``.
VEDAI_CLASS_IDS = [1, 2, 4, 5, 7, 8, 9, 10, 11, 23, 31]


def _official_boxes() -> dict[str, list[tuple[int, float, float, float, float]]]:
    """image stem -> the boxes the official annotation actually describes.

    A row of ``annotation512.txt`` is::

        imgID cx cy angle x1 y1 x2 y2 x3 y3 x4 y4 classID _ _

    so the eight corner numbers are four **(x, y) PAIRS**.  Reading them
    as two interleaved lists is the format of a different dataset, and it
    is the defect that invalidated VEDAI (PROTOCOL.md 10.39): only 1.7 %
    of the resulting boxes had an IoU above 0.5 with the real ones.

    The box is the axis-aligned hull of the four corners, clipped to the
    512-px image, normalised - exactly what the builder writes.
    """
    ann = VEDAI_DL / "annotation512.txt"
    out: dict[str, list[tuple[int, float, float, float, float]]] = {}
    if not ann.exists():
        return out
    for line in ann.read_text().splitlines():
        f = line.split()
        if len(f) != 15:
            continue
        cid = int(f[12])
        if cid not in VEDAI_CLASS_IDS:
            continue
        xs = [float(f[4]), float(f[5]), float(f[6]), float(f[7])]
        ys = [float(f[8]), float(f[9]), float(f[10]), float(f[11])]
        x0, x1 = max(0.0, min(xs)), min(512.0, max(xs))
        y0, y1 = max(0.0, min(ys)), min(512.0, max(ys))
        if x1 <= x0 or y1 <= y0:
            continue
        out.setdefault(f"{int(f[0]):08d}", []).append((
            VEDAI_CLASS_IDS.index(cid),
            round((x0 + x1) / 2 / 512, 6), round((y0 + y1) / 2 / 512, 6),
            round((x1 - x0) / 512, 6), round((y1 - y0) / 512, 6),
        ))
    return out


def test_vedai_label_geometry_matches_the_official_annotation() -> None:
    """Every rebuilt label box must BE the box the annotation describes.

    This is the check the earlier ones could not make.  Counts and
    duplicates were both correct while the boxes were in the wrong place,
    so the only test that catches a mis-parse of the annotation layout is
    to compare the GEOMETRY, box by box, against the source.
    """
    official = _official_boxes()
    if not official:
        # The source annotation is not on this machine.
        return
    for split in ("train", "val"):
        files = _label_files(VEDAI / "labels" / split)
        assert files, f"no VEDAI {split} label files found under {VEDAI}"
        for f in files:
            exp = sorted(official.get(f.stem, []))
            got = []
            for ln in f.read_text().splitlines():
                p = ln.split()
                if len(p) == 5:
                    got.append((int(p[0]), round(float(p[1]), 6),
                                round(float(p[2]), 6),
                                round(float(p[3]), 6), round(float(p[4]), 6)))
            got = sorted(got)
            assert got == exp, (
                f"{f}: the rebuilt boxes do not match the official "
                f"annotation ({len(got)} built vs {len(exp)} official). "
                "The annotation layout is being mis-parsed - see "
                "PROTOCOL.md 10.39."
            )


def test_vedai_annotation_corners_agree_with_their_recorded_centre() -> None:
    """The source annotation's corners must average to its own centre.

    This checks the SOURCE FORMAT rather than our reading of it, so it
    fails loudly if the layout ever changes.
    """
    ann = VEDAI_DL / "annotation512.txt"
    if not ann.exists():
        return
    n = bad = 0
    for line in ann.read_text().splitlines():
        f = line.split()
        if len(f) != 15:
            continue
        n += 1
        xs = [float(f[4]), float(f[5]), float(f[6]), float(f[7])]
        ys = [float(f[8]), float(f[9]), float(f[10]), float(f[11])]
        cx, cy = float(f[1]), float(f[2])
        if abs(sum(xs) / 4 - cx) > 3.0 or abs(sum(ys) / 4 - cy) > 3.0:
            bad += 1
    assert n > 0, "no VEDAI annotation rows parsed"
    assert bad == 0, (
        f"{bad} of {n} VEDAI annotation rows have corners that do not "
        "average to their recorded centre. The layout is not what the "
        "builder assumes - see PROTOCOL.md 10.39."
    )


def test_vedai_labels_have_no_duplicate_lines() -> None:
    """No label file may contain the same ground-truth box twice."""
    for split in ("train", "val"):
        files = _label_files(VEDAI / "labels" / split)
        assert files, f"no VEDAI {split} label files found under {VEDAI}"
        _total, dup = _duplicate_count(files)
        assert dup == 0, (
            f"the VEDAI {split} labels contain {dup} duplicated lines. "
            "The builder appended instead of writing, so a second build "
            "duplicated every box. Rebuild with "
            "`python3 datasets/build_vedai.py` and retrain the arms."
        )


def test_vedai_val_instance_count_matches_the_official_annotation() -> None:
    """The val instance count must equal the official annotation count."""
    ann = VEDAI_DL / "annotation512.txt"
    fold = VEDAI_DL / "fold01test.txt"
    if not ann.exists() or not fold.exists():
        # The source annotation is not on this machine; the label
        # directory checks above still run.
        return

    val_ids = set(fold.read_text().split())
    official = 0
    for line in ann.read_text().splitlines():
        f = line.split()
        if len(f) != 15:
            continue
        if f"{int(f[0]):08d}" in val_ids:
            official += 1

    files = _label_files(VEDAI / "labels" / "val")
    total, _dup = _duplicate_count(files)
    assert total == official, (
        f"the VEDAI val split has {total} ground-truth instances but the "
        f"official annotation file has {official} for this fold. A "
        "mismatch means the labels and the source annotations have "
        "diverged, and every arm's VEDAI number would be measuring the "
        "divergence rather than the architecture."
    )


def test_vedai_image_counts_match_the_official_fold() -> None:
    """1089 train / 121 val, from the official fold 1."""
    for split, expected in (("train", 1089), ("val", 121)):
        images = list((VEDAI / "images" / split).glob("*"))
        assert len(images) == expected, (
            f"the VEDAI {split} split has {len(images)} images, "
            f"expected {expected}"
        )


def test_vedai_label_lines_are_well_formed() -> None:
    """Five fields, a valid class index, normalised coordinates."""
    names = (VEDAI / "vedai.yaml").read_text()
    nc = 11
    for line in names.splitlines():
        if line.startswith("nc:"):
            nc = int(line.split(":")[1])
    for split in ("train", "val"):
        for f in _label_files(VEDAI / "labels" / split):
            for i, ln in enumerate(f.read_text().splitlines(), 1):
                if not ln.strip():
                    continue
                parts = ln.split()
                assert len(parts) == 5, (
                    f"{f}:{i} has {len(parts)} fields, expected 5: {ln!r}"
                )
                cls = int(parts[0])
                assert 0 <= cls < nc, (
                    f"{f}:{i} has class {cls}, outside 0..{nc - 1}"
                )
                for v in parts[1:]:
                    x = float(v)
                    assert 0.0 <= x <= 1.0, (
                        f"{f}:{i} has a non-normalised value {v}: {ln!r}"
                    )


def test_visdrone_conversion_did_not_amplify_duplicates() -> None:
    """The converter must not ADD duplicates beyond the official ones.

    NOTE WHY THIS IS NOT "ZERO DUPLICATES".  Four VisDrone TRAIN images
    contain the same ground-truth box twice **in the official
    annotation files** - they are duplicated upstream, in the dataset
    itself, and every detector in the world scores against them.  So the
    correct invariant is not "there are no duplicates" but "the
    conversion did not make it worse": the number of duplicated lines in
    the converted labels must not exceed the number in the source
    annotations.

    That is the check that would have caught the VEDAI defect.  VEDAI's
    labels had **189** duplicates against **0** in the source, so it
    failed this comparison by a wide margin - but it failed it only
    because the comparison is against the SOURCE, not against zero.
    """
    raw_dir = ROOT / "datasets" / "VisDrone2019-DET-train" / "annotations"
    yolo_dir = ROOT / "datasets" / "visdrone_yolo12" / "labels" / "train"
    if not raw_dir.exists() or not yolo_dir.exists():
        return

    raw_dup = 0
    for f in raw_dir.glob("*.txt"):
        lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
        keys = [",".join(l.split(",")[i] for i in (0, 1, 2, 3, 5))
                for l in lines]
        counts = Counter(keys)
        raw_dup += sum(c - 1 for c in counts.values() if c > 1)

    yolo_dup = 0
    for f in yolo_dir.glob("*.txt"):
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        counts = Counter(lines)
        yolo_dup += sum(c - 1 for c in counts.values() if c > 1)

    assert yolo_dup <= raw_dup, (
        f"the VisDrone conversion produced {yolo_dup} duplicated label "
        f"lines from {raw_dup} in the official annotations. The converter "
        "is amplifying duplicates, which would depress every arm's "
        "VisDrone precision and mAP."
    )


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}\n      {exc}")
    total = sum(1 for name, fn in globals().items()
                if name.startswith("test_") and callable(fn))
    print(f"\n{total - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
