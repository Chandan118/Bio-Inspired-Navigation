#!/usr/bin/env python3
"""Fetch pinned wheels from the PyPI *simple* index, in parallel.

Why this exists
---------------
    ``ofsw/fetch_wheels.py`` resolves each package through the PyPI JSON
    API (``/pypi/<name>/json``).  For big packages that response is
    several megabytes of release history - ``polars`` alone is tens of
    megabytes - and on this link it takes minutes per package.  The
    process then sits in ``poll()`` with no output at all, which looks
    exactly like a hang.

    The simple index (``/simple/<name>/``) is a flat HTML page that
    contains only the current files, so it is far smaller and far faster.

    Every wheel is downloaded with ``aria2c`` over 16 connections and
    several files are fetched at the same time, which is what makes the
    ~2 GB CUDA stack take minutes instead of hours.

Usage::

    python3 ofsw/fetch_wheels_fast.py --out /tmp/wheels torch==2.7.1
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIMPLE = "https://pypi.org/simple/{name}/"


def _get(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ofsw-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def simple_links(name: str, version: str) -> list[tuple[str, str]]:
    """Return ``(filename, url)`` for every wheel of ``name==version``."""
    try:
        html = _get(SIMPLE.format(name=name)).decode("utf-8", "replace")
    except Exception as e:
        print(f"[fetch] {name}: simple index unreachable ({e})", flush=True)
        return []

    out = []
    # The simple index anchors look like:
    #   <a href="../../packages/.../foo-1.0-cp310-...whl#sha256=...">foo-1.0-...whl</a>
    #
    # The name is compared case-insensitively, because PyPI normalises the
    # *project* name but not always the *file* name: PyYAML publishes
    # ``PyYAML-6.0.2-...whl``, so a case-sensitive prefix check finds no
    # wheel for ``pyyaml==6.0.2``.
    #
    # The version must match **exactly**.  A prefix match also accepts
    # release candidates, so ``matplotlib==3.10.0`` resolved to
    # ``matplotlib-3.10.0rc1-...whl`` and ``pyyaml==6.0.2`` to
    # ``PyYAML-6.0.2rc1-...whl`` - candidate builds, not the pinned
    # releases.  The version is therefore followed by a separator that is
    # not part of a version number.
    prefix = f"{name}-{version}".lower().replace("_", "-")
    sep = re.compile(r"[-_]")
    for m in re.finditer(r'href="([^"#]+)(?:#[^"]*)?"[^>]*>([^<]+)</a>', html):
        href, text = m.group(1), m.group(2).strip()
        if not text.endswith(".whl"):
            continue
        low = text.lower().replace("_", "-")
        if not low.startswith(prefix):
            continue
        rest = low[len(prefix):]
        # Accept only a wheel whose version is followed by a tag
        # separator, not by more version digits ("rc1", "a1", ...).
        if rest and rest[0] not in "-_":
            continue
        if rest and rest[0] in "-_" and rest[1:2].isdigit():
            # e.g. "3.10.0-1" would be a different version number.
            continue
        url = href if href.startswith("http") else f"https://pypi.org/{href.lstrip('./')}"
        out.append((text, url))
    return out


def _wheel_tags(fn: str) -> tuple[str, str, str]:
    """Return the (python, abi, platform) tags of a wheel file name.

    A wheel file name is
    ``{name}-{version}(-{build})?-{python}-{abi}-{platform}.whl``, so the
    three tags are the **last three** dash-separated fields.
    """
    parts = fn[:-4].split("-")
    if len(parts) < 3:
        return "", "", ""
    return parts[-3], parts[-2], parts[-1]


def _platform_compatible(platform_tag: str) -> bool:
    """True if the wheel's platform tag can run on this machine."""
    if platform_tag.endswith("any"):
        return True
    if "musllinux" in platform_tag or "macosx" in platform_tag or "win" in platform_tag:
        return False
    if "manylinux" in platform_tag:
        # Only the x86_64 builds run here.
        return "x86_64" in platform_tag and "aarch64" not in platform_tag
    if "linux" in platform_tag:
        return "x86_64" in platform_tag
    return False


def _tag_compatible(python_tag: str, abi_tag: str) -> int:
    """Score a wheel's compatibility with this interpreter.

    Returns a score where **higher is better**, and ``-1`` means "not
    installable on this interpreter".

    A wheel is installable when its Python tag is either the interpreter's
    own version, or an ``abi3``/generic tag whose minimum Python version
    is not newer than the interpreter.

    This matters because a naive "prefer cpXY" sort picks the *wrong*
    wheel: for ``psutil==6.1.0`` the available files include
    ``psutil-6.1.0-cp27-cp27m-manylinux2010_x86_64.whl``, which sorts
    first alphabetically but is built for Python 2.7.  ``pip`` then refuses
    it with "not a supported wheel on this platform", and the install
    fails even though a perfectly good ``cp36-abi3`` wheel for the same
    version was sitting in the same directory.
    """
    import re as _re
    import sys

    major, minor = sys.version_info.major, sys.version_info.minor
    cur = f"{major}{minor}"

    # Split a compressed tag set like "cp310" / "py3" / "cp37-abi3".
    pys = python_tag.split(".")
    abis = abi_tag.split(".")

    ok = False
    best = -1
    for py in pys:
        for abi in abis:
            m = _re.fullmatch(r"cp(\d)(\d*)", py)
            if m:
                pmaj, pmin = int(m.group(1)), int(m.group(2) or 0)
                if pmaj != major:
                    continue
                if abi.startswith("abi3"):
                    # abi3 wheels work on this and later minor versions.
                    if pmin <= minor:
                        ok = True
                        best = max(best, 3)
                    continue
                if abi == f"cp{major}{minor}":
                    ok = True
                    best = max(best, 5)
                elif abi.startswith("cp") and abi[2:].isdigit():
                    # A cpXY wheel for an older minor version is not
                    # installable into this interpreter.
                    continue
                continue
            if py in ("py3", f"py{major}"):
                if abi in ("none", "abi3"):
                    ok = True
                    best = max(best, 2)
                continue
            if py.startswith("py") and py[2:].isdigit():
                if int(py[2:]) <= major and abi == "none":
                    ok = True
                    best = max(best, 1)
    return best if ok else -1


def pick_python_tag(cands: list[tuple[str, str]]) -> tuple[str, str] | None:
    """Pick the wheel that is installable on this interpreter.

    Among the installable candidates the preference is

    1. an exact ``cpXY-cpXY`` build (the interpreter's own ABI),
    2. an ``abi3`` build for this minor version or older,
    3. a pure-python (``py3-none-any``) build.

    Candidates that cannot be installed on this interpreter are excluded
    entirely, so a ``cp27`` wheel can never be chosen over a ``cp36-abi3``
    wheel of the same version.
    """
    scored = []
    for fn, url in cands:
        py, abi, plat = _wheel_tags(fn)
        score = _tag_compatible(py, abi)
        if score < 0:
            continue
        if not _platform_compatible(plat):
            continue
        # Prefer an exact-ABI build, then the newest compatible ABI.
        scored.append((score, fn, url))
    if not scored:
        return None
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored[0][1], scored[0][2]


def verify(path: Path) -> bool:
    """True if the file is a complete, readable zip archive.

    A wheel cut short by a dropped connection is still a valid *file*, so
    ``pip`` would only reject it much later with a confusing "invalid
    wheel" error.  Checking the archive here turns that into an
    immediate retry.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None and len(z.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def find_local(out: Path, name: str, version: str) -> tuple[str, str] | None:
    """Look for an already-downloaded wheel of ``name==version`` on disk.

    The pinned torch build is ``torch==2.7.1+cu118``, whose ``+cu118`` is a
    *local* version identifier: it exists only on the PyTorch index, never
    on PyPI, so the simple index reports no wheel for it.  The wheel is
    already in the wheel directory from an earlier fetch, so it is looked
    up there before the network is touched.
    """
    import glob
    import re as _re

    pat = _re.compile(rf"^{_re.escape(name)}-{_re.escape(version)}-", _re.I)
    for f in sorted(out.glob(f"{name}-{version}-*.whl")):
        if pat.match(f.name) and verify(f):
            return f.name, f"file://{f}"
    # The version may carry a build tag, e.g. 2.7.1+cu118.
    base = version.split("+", 1)[0]
    for f in sorted(out.glob(f"{name}-{base}+*-*.whl")):
        if verify(f):
            return f.name, f"file://{f}"
    return None


def fetch_one(spec: str, out: Path) -> tuple[str, bool, str]:
    """Download one ``name==version`` wheel.  Returns (spec, ok, message)."""
    if "==" not in spec:
        return spec, False, "bad spec"
    name, version = spec.split("==", 1)

    local = find_local(out, name, version)
    if local is not None:
        return spec, True, f"already present ({local[0]})"

    cands = simple_links(name, version)
    if not cands:
        return spec, False, "no wheel found on the simple index"
    pick = pick_python_tag(cands)
    if pick is None:
        return spec, False, "no wheel found on the simple index"
    fn, url = pick
    dest = out / fn
    if dest.exists() and verify(dest):
        return spec, True, f"already present ({dest.stat().st_size} bytes)"

    if shutil.which("aria2c"):
        cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M",
               "--file-allocation=none", "--allow-overwrite=true",
               "--auto-file-renaming=false", "--max-tries=3",
               "--retry-wait=3", "--timeout=30",
               "-d", str(dest.parent), "-o", dest.name, url]
        r = subprocess.run(cmd, capture_output=True, text=True)
    else:
        r = subprocess.run(["curl", "-sSL", "--max-time", "600",
                            "-o", str(dest), url])
    if r.returncode != 0 or not dest.exists() or not verify(dest):
        for leftover in (dest, dest.with_name(dest.name + ".aria2")):
            try:
                leftover.unlink()
            except OSError:
                pass
        return spec, False, "download incomplete"
    return spec, True, f"ok ({dest.stat().st_size} bytes)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--out", default="/tmp/wheels")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for spec, ok, msg in ex.map(lambda s: fetch_one(s, out), args.specs):
            print(f"[fetch] {spec}: {msg}", flush=True)
            if not ok:
                failed.append(spec)

    if failed:
        print(f"[fetch] FAILED: {', '.join(failed)}", flush=True)
        return 1
    print(f"[fetch] all {len(args.specs)} wheels are in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
