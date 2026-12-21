"""OFSW-Net: wavelet-gated YOLOv12 for tiny-object detection on VisDrone.

Importing this package puts the pinned environment (torch + ultralytics) on
``sys.path``.

Why this matters
----------------
    The environment used to live in ``/dev/shm/pylibs``.  ``/dev/shm`` is a
tmpfs, so **every reboot wiped it**: ``import torch`` raised
``ModuleNotFoundError`` and no training run could start, even though the
NVIDIA driver was healthy again.

    The environment now lives on the persistent disk (``~/.ofsw/pylibs``),
    and ``ofsw.env`` is the single place that knows where.  Doing the
    ``sys.path`` setup here - in the package ``__init__`` - means every
    submodule (``ofsw.train``, ``ofsw.build``, ``ofsw.eval_weather``, ...)
    gets it automatically, including when one of them is run as
    ``python3 -m ofsw.<name>``.

    A submodule that is imported directly by path rather than as part of the
    package would still miss it, so the modules that import torch at module
    level also call ``ofsw.env.ensure_on_path()`` themselves.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

try:
    from ofsw.env import ensure_on_path as _ensure_on_path
except Exception:  # pragma: no cover - the env module must never break an import
    pass
else:
    _ensure_on_path()
