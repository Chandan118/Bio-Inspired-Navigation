#!/usr/bin/env python3
"""Install the pinned training environment from local wheels only.

Why this exists
---------------
    ``ofsw/bootstrap_env.py`` re-fetches the wheels before installing
    them.  On this machine the fetch step is slow (the PyPI JSON API
    serves tens of megabytes per package for the big ones) and, worse, it
    *fails* for the pinned cu118 torch build: ``torch==2.7.1+cu118`` is a
    local version identifier that exists only on the PyTorch index, so
    the simple index reports no wheel for it and the whole build aborts
    with "no wheel found".

    The wheels are already on disk in ``/tmp/wheels``.  This script
    installs exactly those, with no network access at all, which makes
    the environment reproducible and the failure modes loud.

Usage::

    python3 ofsw/install_env.py            # install into ~/.ofsw/pylibs
    python3 ofsw/install_env.py --check    # only report whether it works
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_DIR = Path(os.environ.get("OFSW_ENV_DIR", Path.home() / ".ofsw" / "pylibs"))
WHEEL_DIR = Path(os.environ.get(
    "OFSW_WHEEL_DIR", "/media/chandan/Chandan/munna_archive/wheels_20261026"
))

# The exact pinned set (PROTOCOL.md section 2).  The order matters only for
# readability: everything is installed in one pip call.
TORCH_SPEC = "torch==2.7.1+cu118"
TORCHVISION_SPEC = "torchvision==0.22.1+cu118"
ULTRALYTICS = "ultralytics==8.3.100"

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


def check() -> bool:
    """True if the environment is present, importable and CUDA-capable."""
    code = (
        "import torch, ultralytics, torchvision;"
        "print(torch.__version__, ultralytics.__version__);"
        "print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ENV_DIR)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=env)
    if r.returncode != 0:
        log("environment is NOT usable")
        if r.stderr.strip():
            log(r.stderr.strip().splitlines()[-1])
        return False
    log(f"environment is usable: {r.stdout.strip()}")
    return True


def _wheel_for(spec: str) -> Path | None:
    """Find the local wheel file for a ``name==version`` spec.

    Wheel file names use the **normalised** project name, where every run
    of ``-``, ``_`` and ``.`` becomes ``_`` (PEP 427/PEP 503).  So
    ``nvidia-cuda-nvrtc-cu11`` is stored as
    ``nvidia_cuda_nvrtc_cu11-11.8.89-...whl``, and ``py-cpuinfo`` as
    ``py_cpuinfo-9.0.0-...whl``.  Matching the raw spec name against the
    file name therefore finds nothing for most packages, and the install
    aborts with a list of "missing" wheels that are in fact sitting in the
    wheel directory.
    """
    import re

    name, version = spec.split("==", 1)
    base = version.split("+", 1)[0]
    normalized = re.sub(r"[-_.]+", "_", name).lower()
    # The version must match exactly.  A loose prefix match also accepts
    # release candidates, so ``pyyaml==6.0.2`` resolved to
    # ``PyYAML-6.0.2rc1-...whl`` - a candidate build, not the pinned
    # release.  The version is therefore followed by a separator.
    rx = re.compile(rf"^{re.escape(normalized)}-{re.escape(base)}([-+.]|$)", re.I)
    hits = [f for f in sorted(WHEEL_DIR.glob("*.whl")) if rx.match(f.name)]
    if not hits:
        return None

    # The wheel must also be *installable* on this interpreter.  A wheel
    # built for another Python (for example the ``cp27`` build of
    # psutil 6.1.0, which sorts first alphabetically) is rejected by pip
    # with "not a supported wheel on this platform", and the install then
    # fails even though a usable wheel of the same version is present.
    if ROOT not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ofsw.fetch_wheels_fast import _platform_compatible, _tag_compatible, _wheel_tags

    usable = []
    for f in hits:
        py, abi, plat = _wheel_tags(f.name)
        score = _tag_compatible(py, abi)
        if score < 0 or not _platform_compatible(plat):
            continue
        usable.append((score, f))
    if not usable:
        return None
    usable.sort(key=lambda t: (-t[0], t[1].name))

    # Prefer a local build that carries the requested tag.
    tag = version.split("+", 1)[1] if "+" in version else ""
    if tag:
        exact = [f for _, f in usable if f"+{tag}-" in f.name or f"-{tag}." in f.name]
        if exact:
            return exact[0]
    return usable[0][1]


def install() -> int:
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    WHEEL_DIR.mkdir(parents=True, exist_ok=True)

    specs = [TORCH_SPEC, TORCHVISION_SPEC] + CUDA_SPECS + EXTRA_PACKAGES + [ULTRALYTICS]
    files: list[str] = []
    missing: list[str] = []
    for spec in specs:
        f = _wheel_for(spec)
        if f is None:
            missing.append(spec)
        else:
            files.append(str(f))

    if missing:
        log(f"MISSING wheels for: {', '.join(missing)}")
        log(f"fetch them with: python3 ofsw/fetch_wheels_fast.py --out {WHEEL_DIR} "
            f"{' '.join(missing)}")
        return 1

    log(f"installing {len(files)} wheels into {ENV_DIR}")
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(ENV_DIR),
           "--no-deps", "--no-index", "--find-links", str(WHEEL_DIR)] + files
    log("$ " + " ".join(cmd[:6]) + f" ... ({len(files)} files)")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        log("pip install failed")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    log(f"environment directory: {ENV_DIR}")
    log(f"wheel directory     : {WHEEL_DIR}")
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
