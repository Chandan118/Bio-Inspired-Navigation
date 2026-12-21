"""Locate the pinned Python environment (torch + ultralytics).

Why this exists
---------------
    The environment used to live in ``/dev/shm/pylibs``.  ``/dev/shm`` is a
tmpfs, so **every reboot wiped it** and the whole pipeline had to re-download
~2 GB of CUDA wheels before a single run could start.  The rebuild was slow
for a second reason: the machine's link throttles each connection to roughly
40 kB/s, so a plain ``pip install`` took hours (see ``ofsw.fetch_wheels``,
which fetches the same wheels with 16 parallel connections).

So the environment now lives on the **persistent** disk at
``~/.ofsw/pylibs``, and this module is the single place that knows where it
is.  Every entry point (``run_queue.py``, ``train.py``, ``supervise.sh``,
``run_phases.sh``) resolves it through here, so a moved or rebuilt
environment cannot leave one script pointing at a stale path.

The resolution order is:

1. ``$OFSW_PYLIBS`` - an explicit override;
2. ``~/.ofsw/pylibs`` - the persistent default;
3. ``/dev/shm/pylibs`` - the old tmpfs location, still honoured if it
   happens to be populated (it is fast, just not durable).

A candidate is only accepted if it actually contains both ``torch`` and
``ultralytics``, so an empty directory is never picked up.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: The environment directory that was used before the persistent move.
SHM_PYLIBS = "/dev/shm/pylibs"

#: The persistent default.
PERSISTENT_PYLIBS = Path.home() / ".ofsw" / "pylibs"


def candidates() -> list[Path]:
    """The candidate environment directories, best first."""
    out: list[Path] = []
    override = os.environ.get("OFSW_PYLIBS", "").strip()
    if override:
        out.append(Path(override).expanduser())
    out.append(PERSISTENT_PYLIBS)
    out.append(Path(SHM_PYLIBS))
    # Keep the order but drop duplicates.
    seen: set[str] = set()
    uniq = []
    for p in out:
        s = str(p)
        if s not in seen:
            seen.add(s)
            uniq.append(p)
    return uniq


def is_usable(path: Path) -> bool:
    """True if ``path`` contains both torch and ultralytics."""
    try:
        return (path / "torch").is_dir() and (path / "ultralytics").is_dir()
    except OSError:
        return False


def pylibs_dir() -> Path | None:
    """Return the environment directory, or None if none is usable."""
    for p in candidates():
        if is_usable(p):
            return p
    return None


def pythonpath() -> str:
    """The ``PYTHONPATH`` to use: the environment plus the project root."""
    parts = []
    env = pylibs_dir()
    if env is not None:
        parts.append(str(env))
    root = Path(__file__).resolve().parent.parent
    parts.append(str(root))
    return ":".join(parts)


def ensure_on_path() -> Path | None:
    """Put the environment on ``sys.path`` for a script that has already started."""
    env = pylibs_dir()
    if env is None:
        return None
    s = str(env)
    if s not in sys.path:
        sys.path.insert(0, s)
    return env


def describe() -> str:
    env = pylibs_dir()
    if env is None:
        tried = ", ".join(str(p) for p in candidates())
        return (f"no usable environment found (tried: {tried}). "
                f"Build it with: python3 ofsw/fetch_wheels.py --out "
                f"{PERSISTENT_PYLIBS} --cuda --pytorch-index")
    return f"environment: {env}"


if __name__ == "__main__":
    print(describe())
