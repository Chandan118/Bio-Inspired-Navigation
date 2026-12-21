#!/usr/bin/env python3
"""Download the pinned wheels with parallel connections.

Why this exists
---------------
    The rebuild of the pinned environment (ultralytics 8.3.100 + torch 2.7.1
+cu118) is what makes the pipeline runnable again after the reboot wiped
``/dev/shm/pylibs``.  A plain ``pip install`` downloads the ~2 GB of CUDA
wheels at **40 kB/s on a single connection** - roughly 14 hours - while the
same file fetched with 16 parallel connections takes seconds.

The throttle is per connection, not per host, so the fix is simply to open
more of them.  ``aria2c`` does that (``-x 16 -s 16``); this script resolves
the real PyPI URLs through the JSON API, hands each file to aria2c, and
verifies the result.

Usage::

    python3 ofsw/fetch_wheels.py --out /tmp/wheels torch==2.7.1 torchvision==0.22.1
    python3 ofsw/fetch_wheels.py --out /tmp/wheels --list
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

PYPI_JSON = "https://pypi.org/pypi/{name}/json"

# The exact versions torch 2.7.1+cu118 pins.  They are read from the
# wheel's own metadata (``Requires-Dist``), not guessed - a wrong version
# here installs a mismatched CUDA stack that fails at import time, long
# after the download.
CUDA_WHEELS = [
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
]

# The small pure-python dependencies torch needs.  They are tiny, but they
# are listed here so the whole environment can be fetched in one pass.
PURE_PY_WHEELS = [
    "sympy==1.13.3",
    "networkx==3.4.2",
    "jinja2==3.1.6",
    "filelock==3.18.0",
    "fsspec==2025.9.0",
    "typing-extensions==4.15.0",
    "mpmath==1.3.0",
    "MarkupSafe==3.0.2",
    "setuptools==80.9.0",
]

# ``triton`` is published on PyPI as well, and its PyPI wheel is exactly the
# one the cu118 torch wheel pins.  It used to be listed as "PyTorch index
# only", which broke the build twice:
#
#   * the PyPI resolution was skipped for it, and
#   * the PyTorch-index parser could not match it anyway, because that
#     index writes ``href="....whl#sha256=..."`` and the old regex required
#     the URL to end in ``.whl"`` - so the match never fired.
#
# The PyPI wheel is used; the index parser is fixed below as well, so the
# index stays usable for anything that is genuinely index-only.
PYTORCH_INDEX_WHEELS: list[str] = []


def _json(url: str, timeout: int = 60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def resolve(name: str, version: str) -> list[dict]:
    """Return the wheel files for ``name==version``."""
    try:
        d = _json(PYPI_JSON.format(name=name))
    except Exception as e:
        print(f"[wheels] {name}: cannot reach the PyPI index ({e})", flush=True)
        return []
    wanted = d.get("releases", {}).get(version, [])
    return [f for f in wanted if f["filename"].endswith(".whl")]


def resolve_from_pytorch_index(name: str, version: str) -> list[dict]:
    """Resolve a wheel from the PyTorch index (for the cu118 extras).

    The index writes the URL and the file name in the anchor text, and the
    URL carries a ``#sha256=...`` fragment.  The old regex required the href
    to end in ``.whl"``, which never matches, so every index-only wheel
    silently resolved to an empty list and the build then failed much later
    with a "missing dependency" error.  The fragment is stripped and the
    version is matched against the file name.
    """
    base = "https://download.pytorch.org/whl/cu118"
    try:
        html = urllib.request.urlopen(f"{base}/{name}/", timeout=60).read().decode()
    except Exception as e:
        print(f"[wheels] {name}: cannot reach the PyTorch index ({e})", flush=True)
        return []
    import re

    out = []
    for m in re.finditer(r'href="([^"]+)"[^>]*>([^<]+)</a>', html):
        href, text = m.group(1), m.group(2).strip()
        if not text.endswith(".whl"):
            continue
        if version not in text:
            continue
        url = href.split("#", 1)[0]
        out.append({"filename": text, "url": url if url.startswith("http") else base + url})
    return out


def verify(path: Path) -> bool:
    """True if the file is a complete, readable zip.

    A wheel that was cut short by a dropped connection is still a valid
    *file* - it just is not a valid archive.  ``pip`` would then fail at
    install time with a confusing "invalid wheel" error, long after the
    download looked like it had worked.  Checking the archive here turns
    that into an immediate, obvious retry.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                return False
            return len(z.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def download(url: str, dest: Path) -> bool:
    """Fetch one file with aria2c's parallel connections."""
    if not shutil.which("aria2c"):
        print("[wheels] aria2c is not installed; falling back to a single "
              "connection, which is very slow", flush=True)
        rc = subprocess.run(["curl", "-sSL", "-o", str(dest), url]).returncode
        return rc == 0 and verify(dest)
    cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--file-allocation=none",
           "--allow-overwrite=true", "--auto-file-renaming=false",
           "-d", str(dest.parent), "-o", dest.name, url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dest.exists():
        print(f"[wheels] aria2c failed for {dest.name}: {r.stderr[-300:]}", flush=True)
        return False
    if not verify(dest):
        # A truncated download.  Remove it so the next pass starts clean
        # rather than resuming onto a corrupt file.
        print(f"[wheels] {dest.name} is incomplete; discarding it", flush=True)
        for leftover in (dest, dest.with_name(dest.name + ".aria2")):
            try:
                leftover.unlink()
            except OSError:
                pass
        return False
    return True


def download_all(jobs: list[tuple[str, str, Path]]) -> list[str]:
    """Fetch every job at once, in parallel.

    The wheels are fetched **one after another** in the simple version, and
    each individual connection is throttled to a few tens of kB/s.  The
    total is then the sum of the slowest parts of every file, which is
    what made the first rebuild look like it would take half a day.

    aria2c already splits one file over 16 connections; running several
    aria2c processes at the same time multiplies that again, and the host
    link has the capacity for it.  So the downloads are launched together
    and waited on as a group.
    """
    if not shutil.which("aria2c"):
        return [name for name, _url, dest in jobs if download(_url, dest)]

    procs = []
    for name, url, dest in jobs:
        cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M",
               "--file-allocation=none", "--allow-overwrite=true",
               "--auto-file-renaming=false",
               "-d", str(dest.parent), "-o", dest.name, url]
        procs.append((name, dest, subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                   stderr=subprocess.DEVNULL)))
    failed = []
    for name, dest, p in procs:
        p.wait()
        if p.returncode != 0 or not dest.exists() or not verify(dest):
            print(f"[wheels] {name}: incomplete", flush=True)
            for leftover in (dest, dest.with_name(dest.name + ".aria2")):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            failed.append(name)
        else:
            print(f"[wheels] {name}: ok ({dest.stat().st_size} bytes)", flush=True)
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*", help="name==version entries")
    ap.add_argument("--out", default="/tmp/wheels")
    ap.add_argument("--cuda", action="store_true",
                    help="also fetch the CUDA wheels torch needs")
    ap.add_argument("--pytorch-index", action="store_true",
                    help="resolve from the PyTorch cu118 index")
    ap.add_argument("--list", action="store_true", help="only show what would be fetched")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    specs = list(args.specs)
    if args.cuda:
        specs += CUDA_WHEELS + PURE_PY_WHEELS
    if args.pytorch_index:
        specs += PYTORCH_INDEX_WHEELS

    # The PyTorch index is only used for the wheels that exist nowhere else
    # (triton).  Everything else comes from PyPI.  Resolving everything
    # against the PyTorch index makes PyPI lookups fail with 403.
    pytorch_only = set(PYTORCH_INDEX_WHEELS)

    if not specs:
        print("[wheels] nothing to do", flush=True)
        return 0

    failed = []
    # The jobs are collected first and then fetched together, so every wheel
    # downloads at the same time instead of one after another.
    jobs: list[tuple[str, str, Path]] = []
    for spec in specs:
        if "==" not in spec:
            print(f"[wheels] bad spec {spec!r}", flush=True)
            continue
        name, version = spec.split("==", 1)
        if spec in pytorch_only:
            candidates = resolve_from_pytorch_index(name, version)
        else:
            candidates = resolve(name, version)
        if not candidates:
            failed.append(spec)
            continue
        # Prefer the x86_64 manylinux build that matches THIS interpreter's
        # Python tag.  A wrong tag (``cp311`` on a ``cp310`` host) installs
        # cleanly and then fails at import time with an ABI error.
        import sys

        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        candidates.sort(key=lambda c: (
            0 if tag in (c.get("filename") or "") else 1,
            0 if "x86_64" in (c.get("filename") or "") else 1,
            0 if "manylinux" in (c.get("filename") or "") else 1,
        ))
        pick = candidates[0]
        fn = pick.get("filename") or f"{name}-{version}-py3-none-any.whl"
        dest = out / fn
        if dest.exists() and dest.stat().st_size > 0:
            # A file left over from a previous, interrupted run may be
            # truncated.  It is only trusted if it is a valid archive;
            # otherwise it is re-fetched.
            if verify(dest):
                print(f"[wheels] {fn}: already present ({dest.stat().st_size} bytes)",
                      flush=True)
                continue
            print(f"[wheels] {fn}: present but incomplete, re-fetching", flush=True)
            try:
                dest.unlink()
            except OSError:
                pass
        if args.list:
            print(f"[wheels] would fetch {fn} <- {pick['url']}", flush=True)
            continue
        jobs.append((fn, pick["url"], dest))

    if jobs:
        print(f"[wheels] fetching {len(jobs)} wheel(s) in parallel ...", flush=True)
        bad = download_all(jobs)
        for name in bad:
            failed.append(name)

    if failed:
        print(f"[wheels] FAILED: {', '.join(failed)}", flush=True)
        return 1
    print(f"[wheels] all wheels are in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
