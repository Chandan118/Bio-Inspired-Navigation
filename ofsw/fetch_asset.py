#!/usr/bin/env python3
"""Download a file with parallel range requests.

Why this exists
---------------
The machine's link throttles each connection to roughly 10-40 kB/s, so
a single-stream download of an 18 MB checkpoint takes half an hour.  The
project already faced this with the Python environment
(``ofsw/fetch_wheels.py``, which uses 16 parallel connections).

The same trick applies here: the server supports ``Range`` requests, so
the file is fetched in N byte ranges concurrently and the pieces are
concatenated.  A HEAD request first asks the server whether it supports
ranges at all; if it does not, the script falls back to a single stream.

Usage::

    python3 ofsw/fetch_asset.py --url URL --out PATH [--connections 16]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _head(url: str) -> tuple[int, bool]:
    """Return ``(size, accepts_ranges)`` for ``url``."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        size = int(resp.headers.get("Content-Length", 0))
        accepts = "bytes" in (resp.headers.get("Accept-Ranges", "") or "").lower()
    return size, accepts


def _fetch_range(url: str, start: int, end: int, path: Path,
                 attempts: int = 6) -> int:
    """Fetch ``[start, end]`` (inclusive) into ``path``; return bytes read.

    The machine's link is slow AND drops connections mid-transfer, so
    every range is retried.  The retry resumes nothing - it restarts the
    range - because a range is small enough (a few hundred KB) that
    restarting costs less than resuming.
    """
    want = end - start + 1
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != want:
                raise OSError(f"short read: {len(data)} of {want} bytes")
            path.write_bytes(data)
            return len(data)
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            print(f"[fetch] range {start}-{end} attempt {attempt + 1} "
                  f"failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30, 3 * (attempt + 1)))
    raise RuntimeError(f"range {start}-{end} failed after {attempts} "
                       f"attempts: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--connections", type=int, default=16)
    ap.add_argument("--min-bytes", type=int, default=1_000_000)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    size, accepts = _head(args.url)
    print(f"[fetch] {size} bytes, ranges supported: {accepts}", flush=True)

    if not accepts or size < args.min_bytes:
        print("[fetch] falling back to a single stream", flush=True)
        with urllib.request.urlopen(args.url, timeout=600) as resp:
            data = resp.read()
        out.write_bytes(data)
        print(f"[fetch] wrote {len(data)} bytes to {out}")
        return 0

    n = max(1, args.connections)
    chunk = (size + n - 1) // n
    tmpdir = out.parent / (out.name + ".parts")
    tmpdir.mkdir(exist_ok=True)

    ranges = [(i, i * chunk, min(size - 1, (i + 1) * chunk - 1))
              for i in range(n) if i * chunk < size]

    print(f"[fetch] {len(ranges)} ranges over {n} connections", flush=True)
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = {
            ex.submit(_fetch_range, args.url, s, e, tmpdir / f"{i:04d}.part"): i
            for i, s, e in ranges
        }
        done = 0
        for fut in futs:
            pass
        for fut, i in futs.items():
            got = fut.result()
            done += got
            print(f"[fetch] part {i}: {got} bytes "
                  f"({done / 1e6:.1f}/{size / 1e6:.1f} MB)", flush=True)
    with out.open("wb") as f:
        for i, _s, _e in ranges:
            f.write((tmpdir / f"{i:04d}.part").read_bytes())

    for p in tmpdir.iterdir():
        p.unlink()
    tmpdir.rmdir()

    total = out.stat().st_size
    if total != size:
        print(f"[fetch] FAILED: got {total} bytes, expected {size}")
        return 1
    print(f"[fetch] wrote {total} bytes to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
