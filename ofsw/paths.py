"""Single source of truth for the run-registry path.

Every tool that reads or writes the run registry (``train.py``,
``run_queue.py``, ``gate.py``, ``make_tables.py``, ``eval_weather.py`` and
``collect_results.py``) resolves the registry through this module, so they
can never disagree about where the runs live.

Why this exists
---------------
The registry used to be offloaded to a NAS (``OFSW_RUNS_DIR``) because the
root filesystem was at 97 %.  The NAS then went stale: the NTFS volume was
left "exclusively opened" by a dead FUSE mount, and every path under it
answered ``Transport endpoint is not connected``.  The ``runs/`` symlink
pointed into that dead mount, so the whole registry became unreadable AND
unwritable - training could not start and no result could be read.

The fix is to treat the offload target as *optional*.  It is used only when
it is verifiably healthy; otherwise the registry stays on the local root
filesystem, which is what the rest of the code already supports and what the
machine has plenty of room for (the whole 54-run plan is ~2.5 GB of
checkpoints, and 48 GB of RAM with 26 GB free in ``/dev/shm``).

Health rules (checked in this order, first failure wins):

1. The path must exist and be a directory.
2. The path must actually be *readable* - a dead FUSE mount raises
   ``OSError(ENOTCONN)`` on the first ``stat``, and that is the exact
   failure that broke the registry.
3. The path must be *writable* - a NAS can be mounted read-only or full.
4. There must be free space below the configured threshold, because a
   filesystem that fills mid-run kills the training.

If any rule fails, the registry falls back to ``<root>/runs`` on the local
disk and the reason is logged, so the decision is never silent.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The offload target, if the operator asked for one.  Off by default.
OFFLOAD_ROOT = os.environ.get("OFSW_RUNS_DIR", "").strip()

# Minimum free space required on the filesystem that holds the registry.
# A run costs ~45 MB; the remaining plan needs ~1.5 GB.  10 GB leaves a wide
# margin for the weather renders (~150 MB each) and the AI-TOD renders.
MIN_FREE_GB = float(os.environ.get("OFSW_MIN_FREE_GB", "10"))

# Cache of the decision, so the (relatively expensive) health check runs
# once per process rather than once per file access.
_RESOLVED: Path | None = None
_REASON: str = ""


def _check_healthy(path: Path) -> str:
    """Return "" if ``path`` is usable as the run registry, else the reason.

    The reason strings are deliberately explicit, because the failure this
    guards against is a silent one: a dead mount that looks present.
    """
    # NOTE: every probe below is wrapped in ``try/except OSError``.  On a
    # stale FUSE mount the underlying syscall does not return an error
    # code - it raises, and Python's ``Path.exists()`` propagates the
    # ENOTCONN instead of returning False.  (Python 3.10's ``exists()``
    # catches only ENOENT/ENOTDIR/EBADF/ELOOP, so "Transport endpoint is
    # not connected" escapes.)  A health check that raises is not a health
    # check, so all of it is guarded.
    try:
        if not path.exists():
            return "does not exist"
    except OSError as e:
        return f"not accessible ({e.strerror or e})"
    try:
        if not path.is_dir():
            return "not a directory"
    except OSError as e:
        return f"not accessible ({e.strerror or e})"

    # Rule 2: readability.  This is the check that catches a stale FUSE /
    # NTFS mount, which exists in the mount table but answers every
    # filesystem call with ENOTCONN ("Transport endpoint is not connected").
    try:
        list(path.iterdir())
    except OSError as e:
        return f"not readable ({e.strerror or e})"

    # Rule 3: writability.  The probe file is created and removed, so the
    # check is a real write and not a permission-bit guess.
    probe = path / ".ofsw_write_probe"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        return f"not writable ({e.strerror or e})"

    # Rule 4: free space.  shutil.disk_usage follows the path, so it
    # reports the filesystem that actually holds the directory.
    try:
        usage = shutil.disk_usage(path)
    except OSError as e:
        return f"free space unknown ({e.strerror or e})"
    free_gb = usage.free / (1024 ** 3)
    if free_gb < MIN_FREE_GB:
        return f"only {free_gb:.1f} GB free (need {MIN_FREE_GB:.0f} GB)"

    return ""


def resolve_runs_dir(verbose: bool = True) -> Path:
    """Return the directory the run registry lives in.

    Prefers the offload target when it is healthy; otherwise uses the local
    ``<root>/runs`` on the root filesystem.  The decision is cached, and the
    reason for any fallback is logged once.
    """
    global _RESOLVED, _REASON
    if _RESOLVED is not None:
        return _RESOLVED

    local = ROOT / "runs"
    if not OFFLOAD_ROOT:
        _RESOLVED = local
        _REASON = "no offload target configured; using the local disk"
    else:
        target = Path(OFFLOAD_ROOT).expanduser()
        reason = _check_healthy(target)
        if not reason:
            _RESOLVED = target
            _REASON = f"offload target {target} is healthy"
        else:
            _RESOLVED = local
            _REASON = (f"offload target {target} rejected - {reason}; "
                       f"falling back to the local disk at {local}")

    if verbose:
        print(f"[runs] {_REASON}", flush=True)
    return _RESOLVED


def runs_dir_reason() -> str:
    """The reason behind the current choice of registry path."""
    if _RESOLVED is None:
        resolve_runs_dir(verbose=False)
    return _REASON


def ensure_runs_dir() -> Path:
    """Resolve the registry path and make sure the directory exists.

    A stale symlink is removed and replaced by a real directory.  A symlink
    into a dead mount cannot be written to, and leaving it in place means
    every later tool fails with a confusing "Transport endpoint is not
    connected" instead of a clear "no such run".
    """
    target = resolve_runs_dir()
    try:
        is_link = target.is_symlink()
    except OSError:
        is_link = False
    if is_link:
        try:
            target.resolve(strict=True)
        except OSError:
            # Broken or dead symlink: drop it and use a real directory.
            print(f"[runs] removing unusable symlink {target}", flush=True)
            try:
                target.unlink()
            except OSError as e:
                print(f"[runs] could not remove {target}: {e}", flush=True)
                return target
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"[runs] could not create {target}: {e}", flush=True)
    return target


if __name__ == "__main__":
    # A tiny self-check, so the decision can be inspected without running
    # any training.
    p = ensure_runs_dir()
    print(f"registry : {p}")
    print(f"reason   : {runs_dir_reason()}")
