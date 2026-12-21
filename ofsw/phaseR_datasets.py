#!/usr/bin/env python3
"""The Phase R dataset registry - ONE place that knows where things are.

WHY THIS IS A MODULE
--------------------
    Phase R measures on two datasets (VisDrone and AI-TOD) and on two
    detector families.  Each of those has its own image directory, its
    own label directory, its own file extension, its own matched-cost
    budget and its own training size.  If every script spelled those
    out again, the AI-TOD measurement could easily be run against the
    VisDrone images, or against ``*.jpg`` when AI-TOD's images are
    ``*.png`` - and the measurement would be silently wrong.

    So the facts live here, once, and every script asks for them by
    name.

THE TWO DATASETS
----------------
``visdrone``  the main benchmark.  6471 train / 548 val / 1610 test-dev
              images, ``.jpg``.  The matched-cost budget is 33.57
              GFLOPs, which is the cost of the P2 architecture at
              672 px.
``aitod``     the Phase D subset: 1495 train / 374 val images, ``.png``,
              800x800 NATIVE.  Its matched-cost budget is the same
              33.57 GFLOPs, because the AI-TOD controls were measured
              at the same sizes as the VisDrone ones (``p2_672aitod``
              = 33.56 GFLOPs, ``stock_736aitod`` = 31.92 GFLOPs).

THE BUDGET IS MEASURED, NOT ASSUMED
-----------------------------------
    Every number in ``BUDGET`` comes from ``ofsw/phaseR_costs.py``,
    which measures the REAL checkpoints with ``ofsw.flops``.  A
    budget that is written down from a scale law would be a guess, and
    the whole study is a claim about cost-matched comparisons.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: The matched-cost budget of the VisDrone arms, in GFLOPs.
#:
#: It is the cost of the P2 architecture at 672 px (33.57 GFLOPs), which
#: is also the cost of the STOCK architecture at 736 px (31.92 GFLOPs)
#: within the +-5 % tolerance.  Measured, not derived.
BUDGET_VISDRONE = 33.57

#: The matched-cost budget of the AI-TOD arms.  The same number: the
#: AI-TOD controls exist at the same sizes and measure the same
#: (33.56 and 31.92 GFLOPs).
BUDGET_AITOD = 33.57

#: The matched-cost budget of the SECOND FAMILY (YOLO11).  The YOLO11 P2
#: reference measures 31.86 GFLOPs at 672 px and 34.98 at 704 px, so
#: the cost-matched single pass in that family is 704 px (34.98
#: GFLOPs, +4.2 % of the 33.57 budget) and NOT 672 px (31.86, -5.1 %,
#: which falls just outside the +-5 % tolerance).
BUDGET_YOLO11 = 33.57


class Dataset:
    """One dataset's paths, extension and cost budget."""

    def __init__(self, name: str, root: Path, image_ext: str,
                 budget: float, native: tuple[int, int] | None = None):
        self.name = name
        self.root = root
        self.image_ext = image_ext
        self.budget = budget
        #: The NATIVE pixel size of the images, when it is a constant.
        #: AI-TOD is 800x800, which is what makes its tiles never
        #: upsampled; VisDrone's images vary, so it is None.
        self.native = native

    # ---- paths -----------------------------------------------------
    def image_dir(self, split: str) -> Path:
        return self.root / "images" / split

    def label_dir(self, split: str) -> Path:
        return self.root / "labels" / split

    def images(self, split: str) -> list[Path]:
        """The split's images, in the deterministic sorted order.

        The order matters: the A/B split of the validation set is
        defined by the position in this list, so it has to be the same
        order every time.
        """
        d = self.image_dir(split)
        if not d.exists():
            return []
        return sorted(d.glob(f"*{self.image_ext}"))

    def label_for(self, image: Path) -> Path:
        """The label file of one image."""
        return self.label_dir_of_image(image) / (image.stem + ".txt")

    def label_dir_of_image(self, image: Path) -> Path:
        return self.label_dir(image.parent.name)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Dataset {self.name} budget={self.budget} GF>"


#: The VisDrone dataset.
VISDRONE = Dataset(
    "visdrone",
    ROOT / "datasets" / "visdrone_yolo12",
    ".jpg",
    BUDGET_VISDRONE,
    native=None,
)

#: The AI-TOD subset (Phase D).  Its images are 800x800 NATIVE.
AITOD = Dataset(
    "aitod",
    ROOT / "datasets" / "aitod_phaseD",
    ".png",
    BUDGET_AITOD,
    native=(800, 800),
)

DATASETS: dict[str, Dataset] = {d.name: d for d in (VISDRONE, AITOD)}


def get(name: str) -> Dataset:
    """The dataset with this name, or a clear error."""
    try:
        return DATASETS[name]
    except KeyError:
        raise SystemExit(
            f"unknown dataset {name!r}; known: {sorted(DATASETS)}"
        ) from None


def budget_for(name: str) -> float:
    """The matched-cost budget of a dataset, in GFLOPs."""
    return get(name).budget
