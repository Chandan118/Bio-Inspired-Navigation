#!/usr/bin/env python3
"""An ONNX-level CPU A/B: the plain Haar graph against the FUSED one.

Why this is the right measurement
----------------------------------
    ``ofsw/bench_cpu_ab.py`` measures the models in **eager PyTorch**,
    and it finds that the plain branch and the fused branch cost the
    same.  That is the right answer to the question it asked, and the
    wrong instrument for the question the paper needs answered.

    The deployment penalty was measured on the **exported ONNX graph**,
    and the count that explains it is a *graph* count: the branch as
    written adds **140 ONNX nodes** (869 against 729 for the stock
    model) - 72 ``Constant``, 20 ``Mul``, 16 ``Slice``, 14 ``Add``,
    12 ``Sub``, and a ``Concat``.

    Eager PyTorch fuses those elementwise ops in its own dispatcher, so
    eager timing CANNOT see the penalty that the exported graph
    creates.  The penalty lives in the graph, and the graph has to be
    what is timed.

    So this benchmark runs the **exported ONNX files** on the CPU
    through ONNX Runtime, interleaved, and asks the question the paper
    needs: *does the fused graph remove the node-count penalty in the
    dispatch-bound regime?*

    This measures the **graph-level** penalty on a CPU.  It is not a
    measurement of any particular deployment device - a device's
    latency is not a property of the graph alone - but it is the right
    level to ask the question at, and a much better one than eager
    PyTorch, because ONNX Runtime on a CPU has the property that
    matters: every one of those tiny elementwise ops is a real,
    separately-dispatched node.

Usage::

    python3 ofsw/bench_onnx_cpu_ab.py
    python3 ofsw/bench_onnx_cpu_ab.py --runs 40
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---- pick the ONNX Runtime build BEFORE it is imported --------------
#
# The project's own environment (``~/.ofsw/pylibs``) carries the CPU
# build of ONNX Runtime, and it is put at the FRONT of ``sys.path`` by
# ``ofsw.env.ensure_on_path``.  The GPU build was installed into the
# user site directory, so without this the CUDA provider would never be
# found - ``import onnxruntime`` would silently resolve to the CPU
# build and the benchmark would quietly measure the CPU again.
#
# So the provider is read off ``sys.argv`` FIRST, and the user site
# directory is put in front of the project's environment when the CUDA
# provider is asked for.  The import then resolves to the right build.
_WANT_CUDA = "--provider" in sys.argv and "cuda" in sys.argv
if _WANT_CUDA:
    import site

    for _sp in site.getsitepackages():
        if Path(_sp).is_dir() and _sp not in sys.path:
            sys.path.insert(0, _sp)
    _usr = Path.home() / ".local" / "lib" / (
        f"python{sys.version_info.major}.{sys.version_info.minor}"
    ) / "site-packages"
    if _usr.is_dir():
        sys.path.insert(0, str(_usr))

    # The CUDA provider needs cuDNN 9 and the CUDA 12 runtime libraries,
    # which the pip wheels put under ``site-packages/nvidia/*/lib``.
    # They are NOT on the default loader path, so without this the
    # provider fails to load and ONNX Runtime **silently falls back to
    # the CPU** - which would make a "GPU" measurement a CPU
    # measurement, without any error to show for it.
    #
    # The fallback is caught explicitly below (the providers actually in
    # use are printed and recorded), because a silent fallback is
    # exactly the kind of thing this study keeps finding.
    _nvidia = _usr / "nvidia"
    if _nvidia.is_dir():
        import os

        _libs = [str(p / "lib") for p in sorted(_nvidia.iterdir())
                 if (p / "lib").is_dir()]
        if _libs:
            _existing = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(
                _libs + ([_existing] if _existing else []))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

# ``ensure_on_path`` puts the project's environment at the FRONT of
# ``sys.path``, and that environment carries the CPU build of ONNX
# Runtime.  So the ordering has to be FIXED again afterwards: the GPU
# build has to win, or the CUDA provider is never even found.
if _WANT_CUDA:
    for _sp in list(sys.path):
        if _sp == str(_usr):
            sys.path.remove(_sp)
            sys.path.insert(0, _sp)

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

ROOT = _ROOT
MODELS = ROOT / "edge" / "deploy" / "models"

#: The graphs to compare, and what each one is.
GRAPHS = {
    "baseline_stock": "baseline_stock_s0.onnx",
    "haarpar_static": "haarpar_static_s0.onnx",
    "haarpar_static_fused": "haarpar_static_fused_s0.onnx",
}


def _node_counts(path: Path) -> dict:
    """The node histogram of an ONNX file, read with the ``onnx`` package."""
    import onnx

    m = onnx.load(str(path))
    hist: dict[str, int] = {}
    for n in m.graph.node:
        hist[n.op_type] = hist.get(n.op_type, 0) + 1
    return {"total": len(m.graph.node), "ops": hist}


def _session(path: Path, threads: int, provider: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so,
                                 providers=providers)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--provider", default="cpu",
                    choices=["cpu", "cuda"],
                    help="the ONNX Runtime execution provider.  'cpu' is "
                         "the memory/dispatch-bound regime; 'cuda' is the "
                         "server's regime.")
    ap.add_argument("--out", default=str(ROOT / "results" / "onnx_cpu_ab.json"))
    ap.add_argument("--render-only", action="store_true",
                    help="re-render ONNX_CPU_AB.md from the recorded JSON "
                         "without re-measuring.  The measurement is sensitive "
                         "to the machine's load, so the prose can be "
                         "corrected without silently replacing the numbers.")
    args = ap.parse_args()

    if args.render_only:
        out = json.loads(Path(args.out).read_text())
        args.threads = out.get("threads", args.threads)
        args.runs = out.get("runs", args.runs)
        return _render(out, args)

    paths = {name: MODELS / fn for name, fn in GRAPHS.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"[onnx-ab] missing graph(s): {missing}")
        return 1

    print(f"[onnx-ab] threads={args.threads} runs={args.runs} "
          f"(ONNX Runtime {ort.__version__}, {args.provider} provider)")

    sessions = {name: _session(p, args.threads, args.provider)
                for name, p in paths.items()}
    used = sessions["baseline_stock"].get_providers()
    if args.provider == "cuda" and "CUDAExecutionProvider" not in used:
        print("[onnx-ab] the CUDA provider is not available in this "
              "onnxruntime build - falling back to the CPU provider.")
        sessions = {name: _session(p, args.threads, "cpu")
                    for name, p in paths.items()}
        used = sessions["baseline_stock"].get_providers()
    print(f"[onnx-ab] providers in use: {used}")
    inp = {name: s.get_inputs()[0] for name, s in sessions.items()}
    shapes = {name: i.shape for name, i in inp.items()}

    # Every graph takes the same input shape (1, 3, 640, 640); assert it
    # rather than assume it, because a silent shape mismatch would
    # measure the wrong thing.
    shapes_set = {tuple(s) for s in shapes.values()}
    if len(shapes_set) != 1:
        print(f"[onnx-ab] the graphs disagree on the input shape: {shapes}")
        return 1
    shape = shapes_set.pop()
    x = np.random.randn(*shape).astype(np.float32)

    out = {"threads": args.threads, "runs": args.runs, "device": args.provider,
           "providers": used,
           "ort_version": ort.__version__, "input_shape": list(shape),
           "graphs": {}, "results": {}}

    print()
    for name, p in paths.items():
        counts = _node_counts(p)
        out["graphs"][name] = counts
        hist = counts["ops"]
        print(f"  {name:<24} {counts['total']:>4} nodes  "
              f"Slice={hist.get('Slice', 0)}  "
              f"elementwise={hist.get('Add', 0) + hist.get('Sub', 0) + hist.get('Mul', 0)}")

    # ---- the interleaved measurement -------------------------------
    samples: dict[str, list[float]] = {name: [] for name in sessions}

    def _run(name: str) -> None:
        s = sessions[name]
        feed = {inp[name].name: x}
        t0 = time.perf_counter()
        s.run(None, feed)
        samples[name].append((time.perf_counter() - t0) * 1000.0)

    for _ in range(args.warmup):
        for name in sessions:
            _run(name)

    for _ in range(args.runs):
        for name in sessions:
            _run(name)

    print()
    base_median = None
    for name in sessions:
        s = sorted(samples[name])
        med = statistics.median(s)
        if base_median is None:
            base_median = med
        out["results"][name] = {
            "median_ms": med,
            "p10_ms": s[max(0, int(0.10 * len(s)) - 1)],
            "p90_ms": s[min(len(s) - 1, int(0.90 * len(s)))],
            "min_ms": s[0],
            "n": len(s),
            "vs_stock": med / base_median,
        }
        print(f"  {name:<24} {med:8.2f} ms   "
              f"({med / base_median:.3f}x the stock baseline)")

    plain_m = out["results"]["haarpar_static"]["median_ms"]
    fused_m = out["results"]["haarpar_static_fused"]["median_ms"]
    out["fused_vs_plain"] = fused_m / plain_m
    out["penalty_removed"] = ((plain_m - fused_m) / (plain_m - base_median)
                              if plain_m > base_median else None)

    print()
    print(f"  the plain graph costs  {(plain_m / base_median - 1) * 100:+.1f} % "
          f"against the stock baseline")
    print(f"  the FUSED graph costs  {(fused_m / base_median - 1) * 100:+.1f} % "
          f"against the stock baseline")
    if out["penalty_removed"] is not None:
        print(f"  the fusion removes {out['penalty_removed'] * 100:.1f} % of "
              f"the branch's penalty")
    else:
        print("  the plain graph is not slower than the stock baseline, so "
              "there is no penalty for the fusion to remove")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[onnx-ab] wrote {args.out}")
    return _render(out, args)


def _render(out: dict, args) -> int:
    """Render ``ONNX_CPU_AB.md`` from a measurement record."""
    lines = [
        "# The exported graph, on a CPU: does the fusion remove the penalty?",
        "",
        "Generated by `ofsw/bench_onnx_cpu_ab.py`.  These are the **exported",
        "ONNX graphs**, run through ONNX Runtime's CPU provider - the level",
        "at which the deployment penalty was measured and at which the node",
        "count actually exists.",
        "",
        "This measures the **graph-level** penalty: whether the node count",
        "the fusion removes is the node count that costs the time.  ONNX",
        "Runtime's CPU provider has the property that matters here - every",
        "tiny elementwise op is a separately dispatched node - so it is the",
        "right level to ask the question at.",
        "",
        "| graph | ONNX nodes | Slice | elementwise Add/Sub/Mul | median (ms) | vs stock |",
        "|---|---|---|---|---|---|",
    ]
    for name in GRAPHS:
        g = out["graphs"][name]
        h = g["ops"]
        r = out["results"][name]
        lines.append(
            f"| `{name}` | {g['total']} | {h.get('Slice', 0)} | "
            f"{h.get('Add', 0) + h.get('Sub', 0) + h.get('Mul', 0)} | "
            f"{r['median_ms']:.2f} | {r['vs_stock']:.3f}x |")
    lines += [
        "",
        f"{args.threads} CPU threads, {args.runs} interleaved rounds.",
        "",
    ]
    if out["penalty_removed"] is not None:
        lines.append(
            f"**The fusion removes {out['penalty_removed'] * 100:.1f} % of the "
            "branch's graph-level penalty.**")
    else:
        lines.append(
            "**The plain graph is not slower than the stock baseline here, so "
            "there is no penalty for the fusion to remove.**")
    lines += [
        "",
        "This measures the **graph-level** penalty on a CPU, and nothing",
        "more: it says whether the node-count penalty that the fusion",
        "removes is the penalty that the node count actually costs.  It",
        "does not measure any particular deployment device, and the",
        "latency of a device is not a property of the graph alone.",
        "",
    ]
    Path(args.out).with_name("ONNX_CPU_AB.md").write_text("\n".join(lines))
    print(f"[onnx-ab] wrote {Path(args.out).with_name('ONNX_CPU_AB.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
