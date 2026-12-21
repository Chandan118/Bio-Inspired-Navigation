#!/usr/bin/env python3
"""Build the pinned training environment, and keep it across reboots.

Why this exists
---------------
    The pinned environment lived in ``/dev/shm/pylibs``.  ``/dev/shm`` is a
tmpfs, so **the reboot wiped it**: ``import torch`` failed with
``ModuleNotFoundError`` and the whole training pipeline could not start,
even though the driver was healthy again.

    Rebuilding it with a plain ``pip install`` then took hours, because the
download of the ~2 GB of CUDA wheels runs at 40 kB/s on a single
connection.  The same files fetched with 16 parallel connections take
minutes (see ``ofsw/fetch_wheels.py``).

So the environment now lives on the **persistent** disk, under
``~/.ofsw/pylibs``, and this script rebuilds it from scratch when needed.

Usage::

    python3 ofsw/bootstrap_env.py            # build it if missing
    python3 ofsw/bootstrap_env.py --check    # just report the state
    python3 ofsw/bootstrap_env.py --force    # rebuild it
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The persistent location.  NOT /dev/shm: a reboot wipes tmpfs, and the
# pipeline must survive a reboot (the NVIDIA driver itself does not).
ENV_DIR = Path(os.environ.get("OFSW_ENV_DIR", Path.home() / ".ofsw" / "pylibs"))
WHEEL_DIR = Path(os.environ.get(
    "OFSW_WHEEL_DIR", "/media/chandan/Chandan/munna_archive/wheels_20261026"
))

# The pinned versions, from PROTOCOL.md section 2.
#
# The torch build is the **cu118** one from the PyTorch index, not the
# default PyPI wheel.  The plain ``torch==2.7.1`` wheel on PyPI bundles its
# own CUDA 12.x runtime, which does not match this machine's driver
# (535.288.01, CUDA 12.2 capable but the environment was pinned to the
# cu118 stack).  Installing the wrong build gives a ``torch.cuda`` that
# either refuses to initialise or silently falls back to a CPU-only build,
# and every training job then fails at the first batch.
#
# The exact versions of the CUDA wheels are the ones torch's own metadata
# pins, read out of ``Requires-Dist`` of the installed torch wheel - a
# hand-written list is a guess that installs a mismatched CUDA stack and
# fails at import time, long after the download looked fine.
TORCH_SPEC = "torch==2.7.1+cu118"
TORCHVISION_SPEC = "torchvision==0.22.1+cu118"
TORCH = "torch==2.7.1"
TORCHVISION = "torchvision==0.22.1"
ULTRALYTICS = "ultralytics==8.3.100"

# The CUDA wheels torch 2.7.1+cu118 pins.
CUDA_SPECS = [
    "nvidia-cuda-nvrtc-cu11==11.8.89",
    "nvidia-cuda-runtime-cu11==11.8.89",
    "nvidia-cuda-cupti-cu11==11.8.87",
    "nvidia-cudnn-cu11==9.1.0.70",
    "nvidia-cublas-cu11==11.11.3.6",
    "nvidia-cufft-cu11==10.9.0.58",
    "nvidia-curand-cu11==10.3.0.86",
    "nvidia-cusolver-cu11==11.4.1.48",
    "nvidia-cusparse-cu11==11.7.5.86",
    "nvidia-nccl-cu11==2.21.5",
    "nvidia-nvtx-cu11==11.8.86",
    "triton==3.3.1",
]

# The other packages the training loop imports directly.  These are the
# dependencies ``ultralytics==8.3.100`` declares, minus torch/torchvision
# (installed separately from the local wheels).
EXTRA_PACKAGES = [
    "numpy==2.1.1",
    "matplotlib==3.10.0",
    "opencv-python==4.10.0.84",
    "pillow==11.1.0",
    "pyyaml==6.0.2",
    "requests==2.32.3",
    "scipy==1.15.1",
    "pandas==2.2.3",
    "seaborn==0.13.2",
    "tqdm==4.67.1",
    "psutil==6.1.0",
    "py-cpuinfo==9.0.0",
    "ultralytics-thop==2.2.3",
    "typing-extensions==4.12.2",
    "polars==1.9.0",
]


def log(msg: str) -> None:
    print(f"[env] {msg}", flush=True)


def env_python() -> Path:
    return ENV_DIR / "bin" / "python" if (ENV_DIR / "bin").exists() else Path(sys.executable)


def _run(cmd: list[str]) -> int:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd).returncode


def check() -> bool:
    """True if the environment is present and importable."""
    py = sys.executable
    code = (
        "import torch, ultralytics, torchvision;"
        "print(torch.__version__, ultralytics.__version__)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ENV_DIR)
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        log("environment is NOT usable")
        return False
    log(f"environment is usable: {r.stdout.strip()}")
    return True


def fetch_wheels() -> int:
    """Fetch every wheel in parallel (fast) into WHEEL_DIR."""
    # ``fetch_wheels_fast`` resolves through the PyPI *simple* index, which
    # is a small flat page, instead of the JSON API, whose per-package
    # release history is tens of megabytes for the big packages and takes
    # minutes per lookup on this link.  The JSON path hung with no output
    # at all, which looked like a deadlock.
    script = ROOT / "ofsw" / "fetch_wheels_fast.py"
    specs = [TORCH_SPEC, TORCHVISION_SPEC] + CUDA_SPECS + EXTRA_PACKAGES
    cmd = [sys.executable, str(script), "--out", str(WHEEL_DIR), "--jobs", "8"]
    cmd += specs
    return _run(cmd)


def install() -> int:
    """Install the wheels into ENV_DIR."""
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    WHEEL_DIR.mkdir(parents=True, exist_ok=True)

    if fetch_wheels() != 0:
        log("some wheels could not be fetched; continuing with pip for them")

    # The local wheels first, so the big CUDA packages are not downloaded
    # again over the slow single connection.
    #
    # The **cu118** builds are named explicitly.  ``pip install torch==2.7.1``
    # picks the default PyPI wheel, which bundles a CUDA 12.x runtime and
    # does not match the pinned cu118 stack.
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(ENV_DIR),
           "--no-deps", "--find-links", str(WHEEL_DIR),
           TORCH_SPEC, TORCHVISION_SPEC]
    if _run(cmd) != 0:
        log("installing torch from the local wheels failed")
        return 1

    # The rest of the dependencies, from PyPI.  These are small except for
    # the CUDA libraries, which are already local.
    #
    # ``--no-deps`` matters here.  ``pip install --target`` does not see the
    # packages already unpacked in the target directory, so with dependency
    # resolution enabled it would try to download ``torch`` again - over the
    # 40 kB/s link that this whole script exists to avoid.  The dependency
    # list is therefore installed explicitly, with torch and torchvision
    # left out because they are already in place from the local wheels.
    deps = [d for d in EXTRA_PACKAGES]
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(ENV_DIR),
           "--no-deps", "--find-links", str(WHEEL_DIR), ULTRALYTICS] + deps
    if _run(cmd) != 0:
        log("installing ultralytics and the extra packages failed")
        return 1

    # The CUDA libraries, from the local wheels.
    #
    # This step is NOT a no-op: the previous version ran ``pip install`` with
    # no package names at all, which installs nothing and reports success.
    # The CUDA wheels therefore were never installed, and ``import torch``
    # then failed on the missing ``libcudnn``/``libcublas`` - long after the
    # download looked like it had worked.  The exact versions are the ones
    # torch itself pins in ``Requires-Dist``.
    cuda = _cuda_specs()
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(ENV_DIR),
           "--no-deps", "--find-links", str(WHEEL_DIR)] + cuda
    if _run(cmd) != 0:
        log("installing the remaining CUDA wheels failed")
        return 1

    return 0


def _cuda_specs() -> list[str]:
    """The CUDA wheel specs torch pins, read from its own metadata.

    Reading them out of the installed torch's ``Requires-Dist`` is exact; a
    hand-written list is a guess that silently installs a mismatched CUDA
    stack and fails at import time.

    The metadata is read from the *cu118 wheel* in the wheel directory.  If
    that wheel is not there yet, the pinned list is used, which is the same
    list - it is written down from that metadata in the first place.
    """
    from pathlib import Path as _Path

    for cand in sorted(_Path(WHEEL_DIR).glob("torch-*.whl")):
        try:
            import zipfile

            with zipfile.ZipFile(cand) as z:
                name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
                meta = z.read(name).decode("utf-8", "replace")
        except (OSError, StopIteration, zipfile.BadZipFile):
            continue
        out = []
        for line in meta.splitlines():
            if not line.startswith("Requires-Dist:"):
                continue
            spec = line.split(":", 1)[1].strip()
            # Drop the environment markers and the extras.
            spec = spec.split(";")[0].strip()
            if "==" in spec and ("nvidia-" in spec or "triton" in spec):
                out.append(spec)
        if out:
            return out
    return list(CUDA_SPECS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    log(f"environment directory: {ENV_DIR}")
    if not args.force and check():
        return 0
    if args.check:
        return 1
    if args.force and ENV_DIR.exists():
        log("removing the old environment")
        shutil.rmtree(ENV_DIR, ignore_errors=True)
    rc = install()
    if rc != 0:
        return rc
    return 0 if check() else 1


if __name__ == "__main__":
    raise SystemExit(main())
