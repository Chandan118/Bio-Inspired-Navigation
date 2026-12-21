#!/usr/bin/env python3
"""A CPU A/B of the plain Haar branch against the FUSED one.

Why this exists
---------------
    The study's sharpest deployment finding is that the candidate's
    branch, written the obvious way, exports to **140 extra ONNX
    nodes** (869 against 729) - 72 ``Constant``, 20 ``Mul``, 16
    ``Slice``, 14 ``Add``, 12 ``Sub`` - all of them tiny and
    memory-bound.

    The obvious fix is the fused rewrite (``ofsw/fuse.py``), which
    collapses the branch into a single ``Conv2d`` and takes the graph
    from 869 nodes to 682.  That rewrite is ALREADY DONE and already
    measured on the RTX 3090, where the branch is not the bottleneck.

    **What is NOT known is whether the fused form removes the penalty
    in the regime where the penalty appears** - the regime where the
    node count, rather than the arithmetic, is what costs the time.

    A **CPU** benchmark reproduces that regime far better than a GPU
    benchmark does, because on a CPU every one of those tiny
    elementwise ops has to be dispatched and the data has to make the
    round trip to memory.

    So: measure the same three models on the CPU, interleaved, and see
    whether the fused form keeps its advantage over the plain branch in
    the regime where the plain branch hurt.

What it measures
----------------
    * ``baseline_stock``  - the stock model, no branch.
    * ``haarpar_static``  - the candidate, branch as written.
    * the SAME candidate, **fused** - the exact rewrite, weights
      unchanged.

    The accuracy is not re-measured here (the rewrite is already
    verified exact, to 0.0008 AP, by ``ofsw/fuse.py``'s own check);
    this is purely about TIME.

Usage::

    python3 ofsw/bench_cpu_ab.py
    python3 ofsw/bench_cpu_ab.py --runs 40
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

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402

from ofsw.paths import resolve_runs_dir  # noqa: E402

ROOT = _ROOT
RUNS = resolve_runs_dir(verbose=False)


def _build(run_name: str):
    """The model for a run, as a plain (unfused) module."""
    from ultralytics.nn.tasks import attempt_load_one_weight

    from ofsw.eval_all import _nc_of, _variant_of, _dataset_of

    run_dir = RUNS / run_name
    weights = run_dir / "weights" / "best.pt"
    data = _dataset_of(run_dir)
    nc = _nc_of(run_dir, data)
    arch, gate = _variant_of(run_dir)

    model = attempt_load_one_weight(str(weights))[0].float()
    model.eval()
    return model


def _time_cpu(model, x, runs: int, warmup: int) -> dict:
    """Median latency on the CPU, in milliseconds."""
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        samples = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return {
        "median_ms": statistics.median(samples),
        "p10_ms": samples[max(0, int(0.10 * len(samples)) - 1)],
        "p90_ms": samples[min(len(samples) - 1, int(0.90 * len(samples)))],
        "min_ms": samples[0],
        "n": len(samples),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4,
                    help="CPU threads (4 by default)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "results" / "cpu_ab.json"))
    ap.add_argument("--render-only", action="store_true",
                    help="re-render CPU_AB.md from the recorded JSON without "
                         "re-measuring.  The CPU measurement is sensitive to "
                         "the machine's load, so the prose can be corrected "
                         "without silently replacing the numbers.")
    args = ap.parse_args()

    if args.render_only:
        out = json.loads(Path(args.out).read_text())
        args.threads = out.get("threads", args.threads)
        args.imgsz = out.get("imgsz", args.imgsz)
        args.runs = out.get("runs", args.runs)
        return _render(out, args)

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    from ofsw.fuse import fuse_model, fuse_and_check

    print(f"[cpu-ab] threads={args.threads} imgsz={args.imgsz} "
          f"runs={args.runs}")

    plain = _build("haarpar_static_s0")
    fused = fuse_model(_build("haarpar_static_s0"))
    stock = _build("baseline_stock_s0")

    x = torch.randn(1, 3, args.imgsz, args.imgsz)

    # ---- the fusion is exact, and that is checked first -------------
    try:
        ok = fuse_and_check(plain, imgsz=args.imgsz)
        print(f"[cpu-ab] the fusion check: {ok}")
    except Exception as exc:  # noqa: BLE001
        print(f"[cpu-ab] the fusion check could not run: {exc}")

    # ---- the interleaved measurement -------------------------------
    #
    # INTERLEAVED, not one-after-another: the CPU's frequency and the
    # machine's load drift over a run, and a sequential measurement
    # would fold that drift into the arm that happened to be measured
    # first.  Every round measures all three models back to back, so
    # every model sees the same thermal and load state.
    samples: dict[str, list[float]] = {
        "baseline_stock": [], "haarpar_static": [], "haarpar_static_fused": []}
    models = {"baseline_stock": stock, "haarpar_static": plain,
              "haarpar_static_fused": fused}

    with torch.no_grad():
        for _ in range(args.warmup):
            for m in models.values():
                m(x)

        for _ in range(args.runs):
            for name, m in models.items():
                t0 = time.perf_counter()
                m(x)
                samples[name].append((time.perf_counter() - t0) * 1000.0)

    out = {"threads": args.threads, "imgsz": args.imgsz, "runs": args.runs,
           "device": "cpu", "results": {}}
    print()
    base_median = None
    for name in models:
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
    out["penalty_removed"] = (plain_m - fused_m) / (plain_m - base_median) \
        if plain_m > base_median else None

    print()
    print(f"  the plain branch costs {(plain_m / base_median - 1) * 100:+.1f} % "
          f"against the stock baseline")
    print(f"  the FUSED branch costs {(fused_m / base_median - 1) * 100:+.1f} % "
          f"against the stock baseline")
    if out["penalty_removed"] is not None:
        print(f"  the fusion removes {out['penalty_removed'] * 100:.1f} % of "
              f"the branch's CPU-time penalty")
    else:
        print("  the plain branch is NOT slower than the stock baseline on "
              "the CPU, so there is no penalty for the fusion to remove")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[cpu-ab] wrote {args.out}")
    return _render(out, args)


def _render(out: dict, args) -> int:
    """Render ``CPU_AB.md`` from a measurement record."""
    # ---- the table, for the report ---------------------------------
    lines = [
        "# CPU A/B: does the fused Haar branch remove the edge penalty?",
        "",
        "Generated by `ofsw/bench_cpu_ab.py`.  This is the **dispatch-bound",
        "regime** - the regime where the node count, rather than the",
        "arithmetic, is what costs the time - which is why it is measured",
        "on a CPU.",
        "",
        f"CPU threads: {args.threads}.  Input: {args.imgsz} px.  "
        f"{args.runs} interleaved rounds, so every model sees the same",
        "machine state in every round.",
        "",
        "| model | median (ms) | p10 | p90 | vs stock |",
        "|---|---|---|---|---|",
    ]
    for name, r in out["results"].items():
        lines.append(f"| `{name}` | {r['median_ms']:.2f} | {r['p10_ms']:.2f} | "
                     f"{r['p90_ms']:.2f} | {r['vs_stock']:.3f}x |")
    lines += [
        "",
        f"**The fusion removes {out['penalty_removed'] * 100:.1f} % of the "
        "branch's CPU-time penalty.**" if out["penalty_removed"] is not None
        else "**The plain branch is not slower than the stock baseline on "
             "the CPU, so there is no penalty for the fusion to remove.**",
        "",
    ]
    Path(args.out).with_name("CPU_AB.md").write_text("\n".join(lines))
    print(f"[cpu-ab] wrote {Path(args.out).with_name('CPU_AB.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
