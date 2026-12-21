#!/usr/bin/env python3
"""Write the server-side reference numbers the device report is compared against.

Why this exists
---------------
    ``scripts/make_report.py`` used to hold the server-side numbers as
    constants written into the source:

        SERVER_REFERENCE = {
            "baseline_stock": {"gflops": 21.5, "latency_ms": 16.65, ...},
            ...
        }

    That is a real bug, and it fired.  The efficiency measurement was
    RE-RUN after those constants were written - the finaliser re-measured
    every variant with the throughput and memory instrumentation - and it
    produced FASTER numbers (the stock baseline's median latency went
    from 16.65 ms to 14.33 ms).  The constants were not updated, so the
    report's "deployment claim" section would have claimed a speed-up of
    16.65 / <device latency> against a server latency that the project
    no longer measured.  The mAP values happened to still be right,
    because the evaluator was not re-run, but the latency values were
    stale - and a stale denominator in a speed-up claim is exactly the
    kind of number that silently misleads.

    A constant in a source file is also, by construction, a number that
    nobody re-checks.  This script makes the reference a GENERATED
    ARTIFACT instead: it reads the project's own measured files and
    writes them out.  The report then reads that file, so a stale
    reference is impossible unless the measurement itself is stale - and
    in that case the file's own timestamp says so.

What it reads
-------------
    * ``results/efficiency.json``  - the GFLOPs and the latency.
    * ``results/eval/<variant>_s0.json`` - the mAP50-95.

    Both are the project's own measured artifacts.  Nothing is typed in.

Usage::

    python3 scripts/make_server_reference.py --project <project root> \
        --out models/server_reference.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

#: The variants the deployment pack ships, mapped to the variant name
#: used in the project's artifacts.  The device measures the SEED 0
#: checkpoint of each, so the reference has to be the SEED 0 number and
#: not the multi-seed mean - otherwise the comparison mixes two
#: different quantities.
#
#: The FUSED candidate is in the list because the bundle ships it: it is
#: the same weights with the Haar branch expressed as convolutions only,
#: and the deployment has to be able to say what it costs there.  Its record
#: follows the same ``<variant>_s0.json`` convention
#: (``haarpar_static_fused_s0.json``), written by ``ofsw/eval_fused.py``.
VARIANTS = ("baseline_stock", "haarpar_static", "haarpar_static_fused", "p2")


def build_reference(project: Path) -> tuple[dict, list[str]]:
    """Build the reference table.  Returns (table, problems)."""
    problems: list[str] = []

    eff_path = project / "results" / "efficiency.json"
    if not eff_path.exists():
        return {}, [f"not found: {eff_path}"]
    efficiency = json.loads(eff_path.read_text())

    table: dict[str, dict] = {}
    for variant in VARIANTS:
        rows = [r for r in efficiency if r.get("variant") == variant]
        if not rows:
            problems.append(f"no efficiency row for '{variant}'")
            continue

        eff = rows[0]

        # The mAP comes from the seed-0 evaluation file, which is the
        # same checkpoint the device measures.
        eval_path = project / "results" / "eval" / f"{variant}_s0.json"
        if not eval_path.exists():
            problems.append(f"not found: {eval_path}")
            continue
        ev = json.loads(eval_path.read_text())

        # The evaluator settings are checked, not assumed.  A reference
        # measured with different settings is not comparable with the
        # device number, and saying so here means the report cannot
        # quietly present them as comparable.
        settings_ok = (ev.get("conf") == 0.001
                       and ev.get("iou") == 0.6
                       and ev.get("max_det") == 300
                       and ev.get("imgsz") == 640
                       and ev.get("split") == "val")
        if not settings_ok:
            problems.append(
                f"'{variant}': the reference was measured with settings "
                f"other than the protocol's "
                f"(conf={ev.get('conf')} iou={ev.get('iou')} "
                f"max_det={ev.get('max_det')} imgsz={ev.get('imgsz')} "
                f"split={ev.get('split')})")

        table[variant] = {
            "gflops": round(float(eff["gflops"]), 2),
            "latency_ms": round(float(eff["latency_ms_median"]), 2),
            "latency_ms_mean": round(float(eff["latency_ms_mean"]), 2),
            "latency_ms_p10": round(float(eff["latency_ms_p10"]), 2),
            "params": int(eff.get("params", 0)),
            "map50_95": float(ev["map50_95"]),
            "source": (
                "results/efficiency.json (median of the timed runs), "
                "results/eval/%s_s0.json (RTX 3090, fp32, 640px, "
                "conf=0.001 iou=0.6 max_det=300, split=val)" % variant
            ),
        }

    return table, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="",
                    help="the project root (the folder with results/ in it)")
    ap.add_argument("--out", default="models/server_reference.json")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if anything is missing, so an incomplete "
                         "reference cannot be shipped unnoticed")
    args = ap.parse_args()

    if args.project:
        project = Path(args.project).resolve()
    else:
        # The deploy folder lives at <project>/edge/deploy, so the
        # project root is three levels up.  It is found by walking up
        # until a results/ directory appears, so the script keeps working
        # if the folder is moved.
        project = Path(__file__).resolve().parent
        for _ in range(5):
            if (project / "results" / "efficiency.json").exists():
                break
            project = project.parent
        else:
            print("[ref] could not find the project root; pass --project")
            return 1

    print(f"[ref] project: {project}")

    table, problems = build_reference(project)
    for p in problems:
        print(f"[ref] WARNING: {p}")

    if not table:
        print("[ref] no reference rows could be built")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": "RTX 3090",
        "server": "NVIDIA GeForce RTX 3090",
        "note": "Generated by scripts/make_server_reference.py from the "
                "project's own measured artifacts. Do not hand-edit.",
        "reference": table,
        "problems": problems,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"[ref] wrote {out}")
    for v, r in table.items():
        print(f"  {v}: {r['latency_ms']:.2f} ms, {r['gflops']:.1f} GFLOPs, "
              f"mAP50-95 {r['map50_95']:.5f}")

    if problems and args.strict:
        print("[ref] FAILED: the reference is incomplete")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
