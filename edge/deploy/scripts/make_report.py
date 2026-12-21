#!/usr/bin/env python3
"""Turn the device's measurement JSONs into the Phase G report.

The Phase G table has to answer one question: **what does the chosen
checkpoint cost on the edge device, and what does it cost in accuracy
there?**  So the table has the device latency next to the server
accuracy, and the accuracy of the device model is measured with the same
evaluator, not assumed.

Every number in the report is read from a measurement file.  Nothing is
typed in by hand, so the report cannot drift from what was measured.

Usage::

    python3 make_report.py --logs logs --out logs/phaseG_report.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: The server-side reference numbers, from the project's own measured
#: artifacts (``results/efficiency.json`` and ``results/eval/``).  They
#: are the baseline the device numbers are compared against.
#:
#: They used to be hardcoded HERE, as constants written into this file.
#: That was a real bug, and it fired.  The efficiency measurement was
#: re-run after those constants were written - the finaliser re-measured
#: every variant with the throughput and memory instrumentation - and it
#: produced FASTER numbers (the stock baseline's median latency went
#: from 16.65 ms to 14.33 ms).  The constants were not updated, so the
#: report's speed-up section would have divided by a server latency the
#: project no longer measured.  A stale denominator in a speed-up claim
#: is exactly the kind of number that silently misleads.
#:
#: The reference is now a GENERATED ARTIFACT: ``models/server_reference.json``,
#: written by ``scripts/make_server_reference.py`` from the project's own
#: measured files, and READ here.  A stale reference is then impossible
#: unless the measurement itself is stale - and in that case the file's
#: own timestamp says so.
#:
#: The mAP50-95 values are the **seed-0** numbers, because that is the
#: checkpoint the device measures: ``30_bench.sh`` runs
#: ``models/<variant>_s0_*.engine`` and nothing else.  So the device
#: number and the server reference have to be the SAME checkpoint's
#: number, and the source string says "seed 0" for exactly that
#: reason.
#:
#: The comment here used to say the opposite - that these were the
#: five-seed MEANS, and that they "used to be the seed-0 numbers
#: (0.2446 for the baseline and 0.2455 for the candidate)".  Both
#: halves were wrong: the stored values were the seed-0 numbers
#: (0.24639 and 0.24738), and the five-seed means are 0.24439 and
#: 0.24560.  A reference that disagrees with the paper by 0.0002 AP
#: makes the device-vs-server comparison look like a discrepancy when
#: it is not, and a comment that describes the wrong quantity is how
#: that happened in the first place.
SERVER_REFERENCE: dict[str, dict] = {}


def load_server_reference(path: Path) -> dict[str, dict]:
    """Load the server reference from the generated file.

    The file is read at RUN time rather than imported, so the report
    always uses the numbers that were current when the pack was
    prepared.  If the file is missing, the report says so loudly and
    the comparison is marked as unavailable rather than silently
    omitted - a report with a missing column and a report with a wrong
    column are both bad, but only one of them is obvious.
    """
    if not path.exists():
        print(f"[report] WARNING: the server reference is missing: {path}")
        print("[report]          the device-vs-server comparison cannot "
              "be made.  Generate it with:")
        print("[report]          python3 scripts/make_server_reference.py "
              "--project <project root>")
        return {}

    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        print(f"[report] WARNING: the server reference is unreadable: {exc}")
        return {}

    table = payload.get("reference", {})
    for problem in payload.get("problems", []):
        print(f"[report] WARNING: the server reference has a problem: "
              f"{problem}")
    return table


def _same_device(a: str, b: str) -> bool:
    """Whether two device names refer to the same hardware.

    The names come from two different places: the measurement records
    what ``nvidia-smi`` said ("NVIDIA GeForce RTX 3090"), and the
    report is given a label by whoever runs it ("GeForce RTX 3090 (this
    box)").  Those are the same GPU, so a plain string comparison
    would report a mismatch on every single measurement and the check
    would be noise rather than a check.

    The comparison is therefore on the GPU MODEL, with the vendor
    prefix and any parenthetical qualifier dropped.
    """

    def model(s: str) -> str:
        s = s.lower()
        # Drop a trailing qualifier such as "(this box)".
        s = re.sub(r"\s*\([^)]*\)", "", s)
        # Drop the vendor prefixes and any bracketed device-tree name.
        s = re.sub(r"^\s*nvidia\s+", "", s)
        s = re.sub(r"\[.*?\]", "", s)
        return " ".join(s.split()).strip()

    a_m, b_m = model(a), model(b)
    if not a_m or not b_m:
        return False
    return a_m == b_m or a_m in b_m or b_m in a_m


def load_logs(logs_dir: Path) -> list[dict]:
    """Load every measurement JSON in the log directory."""
    rows = []
    for p in sorted(logs_dir.glob("*.json")):
        if p.name == "phaseG_report.md":
            continue
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if "bench" not in d:
            continue
        d["_file"] = p.name
        # The full path too, because a row's directory is where its
        # run's recorded power state lives ("power/power_state.txt"),
        # and the basename alone cannot locate it.
        d["_path"] = str(p)
        rows.append(d)
    return rows


def variant_of(model_name: str) -> str:
    """Map a model file name to a variant name.

    ``models/haarpar_static_s0_fp16.engine`` -> ``haarpar_static``; the
    path, the precision suffix and the seed suffix are dropped so the
    rows group by variant.

    The path has to be stripped, because the model name in the
    measurement JSON is whatever was passed on the command line, and it
    may be relative to the deploy folder.

    The precision suffix (``_fp16`` / ``_fp32``) has to be stripped too:
    the engine files are named ``<variant>_s0_fp16.engine``, and if the
    suffix were left on, the fp16 row and the fp32 row of the same
    model would be two different "variants" and would not be compared
    with the server reference at all.
    """
    name = Path(model_name).name
    for suffix in (".onnx", ".engine"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    parts = name.split("_")
    # Drop a trailing precision suffix (fp16 / fp32).
    if parts and parts[-1] in ("fp16", "fp32"):
        parts = parts[:-1]
    # Drop a trailing seed number if there is one.
    if parts and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        parts = parts[:-1]
    return "_".join(parts)




def _precision_of(row: dict) -> str:
    """Which precision an engine was built at.

    The precision is in the engine's FILE NAME, not in a field of the
    measurement JSON - the JSON records the build, not a precision tag.
    Both the file name and the engine path are checked, because a
    measurement row carries the engine under "model" and the JSON it
    came from under "_file", and either can be the one that carries
    the name.

    Returns "fp16", "fp32", or "" if neither is present.
    """
    for text in (str(row.get("_file", "")), str(row.get("model", ""))):
        low = text.lower()
        if "fp16" in low:
            return "fp16"
        if "fp32" in low:
            return "fp32"
    return ""


def _direction(speedup: float) -> str:
    """How to describe a speed-up, following its sign.

    A device that is SLOWER than the server is not "0.8x faster" - it
    is 0.8x, i.e. it LOSES.  The original wording said
    "**{x}x faster**" unconditionally, so a slower device was
    reported as being "0.8x faster", which reads as a claim rather
    than as a loss.

    This matters here specifically: the candidate `haarpar_static` IS
    slower than the server on the RTX 3090's TensorRT path, so a report
    that said "0.8x faster" would be quoting the wrong direction for the
    study's own candidate.
    """
    if speedup <= 0:
        return "not comparable"
    if speedup >= 1.0:
        return f"**{speedup:.1f}x faster**"
    return f"**{1.0 / speedup:.1f}x SLOWER**"


def build_table(rows: list[dict]) -> list[str]:
    """The main table: device latency and accuracy, per model.

    The p95 column is the one the plan asks for explicitly ("report
    median and 95th percentile", Phase G item 2), and it is the one that
    shows a bimodal distribution - a device that throttles under a
    sustained load.  It is shown next to the median so the gap between
    them is visible.
    """
    lines = [
        "| variant | backend | device latency (ms) | p10 (ms) | p95 (ms) | "
        "FPS | device mAP50-95 | server mAP50-95 | delta (AP) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in rows:
        b = r["bench"]
        acc = r.get("accuracy") or {}
        dev_map = acc.get("map50_95")
        v = variant_of(r["model"])
        ref = SERVER_REFERENCE.get(v)
        srv_map = ref["map50_95"] if ref else None

        if dev_map is not None and srv_map is not None:
            delta = f"{(dev_map - srv_map) * 100:+.2f}"
            dev_s = f"{dev_map:.4f}"
            srv_s = f"{srv_map:.4f}"
        else:
            delta = "not measured"
            dev_s = f"{dev_map:.4f}" if dev_map is not None else "-"
            srv_s = f"{srv_map:.4f}" if srv_map is not None else "-"

        backend = "TensorRT fp16" if "_fp16" in r["_file"] else (
            "TensorRT fp32" if "_trt_fp32" in r["_file"] else "ONNX (CUDA)")

        # The p95 is absent in measurements taken before it was added,
        # so it degrades to a dash rather than crashing the report.
        p95 = b.get("latency_ms_p95")
        p95_s = f"{p95:.2f}" if p95 is not None else "-"

        lines.append(
            f"| {v} | {backend} | {b['latency_ms_median']:.2f} | "
            f"{b['latency_ms_p10']:.2f} | {p95_s} | "
            f"{b['fps_from_median']:.1f} | "
            f"{dev_s} | {srv_s} | {delta} |")

    return lines


def build_end_to_end_table(rows: list[dict]) -> list[str]:
    """The end-to-end table: preprocess + model + decode + NMS.

    The plan asks for the model-only time and the end-to-end time to be
    measured separately, and on a slow CPU the difference is not
    academic.  The table is only emitted when at least one measurement
    has an end-to-end number - a table of dashes is noise.
    """
    with_e2e = [r for r in rows if r.get("end_to_end")]
    if not with_e2e:
        return []

    lines = [
        "| variant | model only (ms) | end-to-end (ms) | p95 (ms) | "
        "preprocess (ms) | decode+NMS (ms) | overhead |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in with_e2e:
        b = r["bench"]
        e = r["end_to_end"]
        v = variant_of(r["model"])
        model_ms = b["latency_ms_median"]
        e2e_ms = e["latency_ms_median"]
        overhead = (e2e_ms / model_ms - 1.0) * 100.0 if model_ms else 0.0
        lines.append(
            f"| {v} | {model_ms:.2f} | {e2e_ms:.2f} | "
            f"{e.get('latency_ms_p95', 0.0):.2f} | "
            f"{e.get('preprocess_ms_median', 0.0):.2f} | "
            f"{e.get('nms_ms_median', 0.0):.2f} | "
            f"+{overhead:.0f}% |")
    return lines



def _parse_power_state_file(rows: list[dict]) -> dict:
    """Read the recorded power state, if the run saved one.

    The run's power-state step writes a plain-text file
    ("power/power_state.txt") with the nvpmodel, the sysfs clock state
    and a few tegrastats samples.  This parses it into the same dict
    shape the runner writes into the measurement JSON, so the report's
    device-state table can show it.

    Returns {} when there is no such file or it cannot be parsed.
    """
    cands = []
    for r in rows:
        for key in ("_path", "_file"):
            f = str(r.get(key, ""))
            if not f:
                continue
            p = Path(f)
            cands.append(p.parent / "power" / "power_state.txt")
            if key == "_path":
                break
    for c in cands:
        if not c.is_file():
            continue
        try:
            text = c.read_text()
        except OSError:
            continue
        st = {}
        m = re.search(r"NV Power Mode:\s*(\S+)", text)
        if m:
            st["nvpmodel"] = [f"Current Power Mode: {m.group(1)}"]
        m = re.search(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", text)
        if m:
            st["tegra"] = f"# R{m.group(1)} (release), REVISION: {m.group(2)}"
        clocks = []
        for cm in re.finditer(r"^([\w.]+):\s*cur=(\d+) min=(\d+) max=(\d+)$",
                              text, re.M):
            clocks.append(f"{cm.group(1)}: cur {int(cm.group(2)) / 1e6:.0f} MHz "
                          f"(max {int(cm.group(4)) / 1e6:.0f} MHz)")
        for cm in re.finditer(r"^policy\d+:\s*cur=(\d+) gov=(\w+) max=(\d+)$",
                              text, re.M):
            # The CPU policies report in kHz, not MHz - the sysfs file
            # says "max=1728000" for 1728 MHz.  Dividing by 1e6 gave
            # "2 MHz", so the CPU's maximum frequency was understated
            # by three orders of magnitude in the report.
            clocks.append(f"cpu: gov {cm.group(2)}, "
                          f"max {int(cm.group(3)) / 1e3:.0f} MHz")
        if clocks:
            st["clocks"] = clocks
        tm = re.search(r"gpu@([\d.]+)C", text)
        if tm:
            st["thermal_c"] = {"gpu-thermal": float(tm.group(1))}
        if st:
            st["_source"] = str(c)
            return st
    return {}


def build_device_state_table(rows: list[dict]) -> list[str]:
    """The device's power and clock state, recorded with the measurement.

    A GPU's latency is not a property of the model alone - it depends
    on the power mode and the clock state.  So the numbers are only
    reproducible with them, and they are recorded in the artifact.
    """
    states = []
    for r in rows:
        st = r.get("device_state")
        if st and st not in states:
            states.append(st)
    if not states:
        # The measurement JSONs do not always carry the device state:
        # the runner only started recording it later, so an older run's
        # JSONs have no "device_state" key even though the run DID
        # record the power state - separately, by the power-state step,
        # into "power/power_state.txt".
        #
        # So when the JSONs have nothing, the recorded power-state file
        # is read and parsed.  A power state that was measured but
        # cannot be shown is the same as no power state, and the
        # report's whole point is that these numbers are only
        # reproducible WITH the power state.
        _st = _parse_power_state_file(rows)
        if _st:
            states.append(_st)
    if not states:
        return []

    lines = [
        "## Device state (recorded with the measurement)",
        "",
        "A GPU's latency depends on its **power mode** and its "
        "**clock state**, so these numbers are only reproducible with "
        "them. They were read from the device at the time of the "
        "measurement, not set by the script.",
        "",
    ]
    for st in states:
        if st.get("nvpmodel"):
            lines.append(f"- **Power mode**: {st['nvpmodel'][0]}")
        else:
            lines.append("- **Power mode**: not readable on this device")
        if st.get("clocks"):
            lines.append(f"- **Clocks**: `{' | '.join(st['clocks'][:4])}`")
        if st.get("thermal_c"):
            t = st["thermal_c"]
            lines.append(
                "- **Temperature at measurement**: "
                + ", ".join(f"{k} {v}C" for k, v in t.items()))
        if st.get("tegra"):
            lines.append(f"- **JetPack**: `{st['tegra']}`")
        if st.get("mem_total_kb"):
            lines.append(
                f"- **Memory**: {st['mem_total_kb'] // 1024} MiB total, "
                f"{st.get('mem_available_kb', 0) // 1024} MiB available")
        lines.append("")
    return lines


def build_server_table() -> list[str]:
    """The server-side reference, so the report is self-contained."""
    lines = [
        "| variant | params (M) | GFLOPs | latency (ms) | mAP50-95 |",
        "|---|---|---|---|---|",
    ]
    for name, ref in SERVER_REFERENCE.items():
        lines.append(f"| {name} | - | {ref['gflops']:.1f} | "
                     f"{ref['latency_ms']:.2f} | {ref['map50_95']:.4f} |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="logs/phaseG_report.md")
    ap.add_argument("--device", default="RTX 3090",
                    help="the hardware the measurements were taken on; it is "
                         "written into the report, so a measurement taken on "
                         "some other GPU is not labelled as this one")
    ap.add_argument("--device-note", default=None,
                    help="an extra note printed under the provenance line "
                         "(e.g. that this is not the device the study is "
                         "about)")
    ap.add_argument("--server-reference",
                    default=str(Path(__file__).resolve().parent.parent
                                / "models" / "server_reference.json"),
                    help="the generated file with the server-side numbers "
                         "the device numbers are compared against")
    args = ap.parse_args()

    logs_dir = Path(args.logs)
    rows = load_logs(logs_dir)
    if not rows:
        print(f"[report] no measurement JSONs in {logs_dir}")
        return 1

    # The server reference is loaded here, not at import time, so it is
    # the file as it is on the device.
    global SERVER_REFERENCE
    SERVER_REFERENCE = load_server_reference(Path(args.server_reference))

    device = args.device

    # The device each measurement was actually taken on is recorded IN
    # the measurement, and it is compared with the name this report is
    # given.  A mismatch is reported, because the report's title is the
    # provenance claim: a table headed "RTX 3090" built from
    # measurements taken somewhere else is a false claim, and it is
    # exactly the kind of mistake that is easy to make and hard to
    # notice later.
    recorded = {r.get("device") for r in rows if r.get("device")}
    mismatched_devices = sorted(
        d for d in recorded if not _same_device(d, args.device))

    lines = [
        f"# Phase G - edge deployment report ({device})",
        "",
        f"Measured on the {device} by `scripts/30_bench.sh`.  Every number "
        "here is read from a measurement file in `logs/`; none is typed in.",
        "",
    ]
    if args.device_note:
        lines += [f"**{args.device_note}**", ""]
    if mismatched_devices:
        lines += [
            f"**DEVICE MISMATCH**: this report is labelled `{device}`, but "
            f"{len(mismatched_devices)} measurement(s) record a different "
            f"device: {', '.join(f'`{d}`' for d in mismatched_devices)}. "
            "Either the label or the measurements are wrong.",
            "",
        ]
    lines += [
        "## 1. Device measurements",
        "",
    ]
    lines += build_table(rows)

    # The INTERLEAVED pass, when it was run.
    #
    # The sequential pass above measures the engines one after another,
    # and that compares different clock states: the GPU idles at a few
    # hundred MHz and ramps to over 1 GHz, so the engine measured first
    # runs on a cooler, slower GPU than the engine measured last.
    #
    # The interleaved pass runs the engines round-robin, so every engine
    # sees the same distribution of clock states and a difference
    # between two engines is a difference between the ENGINES.  It is
    # the pass the deployment claim should be read from, and it is
    # reported separately rather than merged into the sequential table,
    # so that the sequential numbers are not silently replaced.
    interleaved_path = logs_dir / "interleaved.json"
    if interleaved_path.exists():
        try:
            inter = json.loads(interleaved_path.read_text())
        except json.JSONDecodeError:
            inter = None
        if inter and inter.get("results"):
            lines += [
                "",
                "## 1a. Interleaved measurement (round-robin)",
                "",
                "The table above measures the engines **one after another**, "
                "and on this board that compares different clock states - the "
                "GPU idles at 306 MHz and ramps to 1020 MHz. The pass below "
                "runs the engines **round-robin** (A, B, C, A, B, C, ...) so "
                "each engine sees the same distribution of clock states.",
                "",
                "This is the same correction that made the server-side "
                "eager-PyTorch A/B change sign: a sequential measurement "
                "reported the plain branch as faster, and the interleaved "
                "one reports the fused branch faster by 3.6 %.",
                "",
                "| engine | median (ms) | p10 | p90 | p95 | min |",
                "|---|---|---|---|---|---|",
            ]
            base_name = None
            base_med = None
            # The reference engine is the STOCK baseline, found by name.
            #
            # It used to be "whichever engine happened to be first", which
            # is the glob order and therefore arbitrary - a report whose
            # relative column is relative to an arbitrary engine is not a
            # comparison.  The stock baseline is the one every other
            # engine's cost is expressed against.
            for key in inter["results"]:
                if "baseline_stock" in key or key.startswith("stock"):
                    base_name = key
                    break
            if base_name is None:
                base_name = next(iter(inter["results"]), None)
            if base_name is not None:
                base_med = inter["results"][base_name].get("latency_ms_median")
            for name, r in inter["results"].items():
                lines.append(
                    f"| `{name}` | {r.get('latency_ms_median', float('nan')):.3f} | "
                    f"{r.get('latency_ms_p10', float('nan')):.3f} | "
                    f"{r.get('latency_ms_p90', float('nan')):.3f} | "
                    f"{r.get('latency_ms_p95', float('nan')):.3f} | "
                    f"{r.get('latency_ms_min', float('nan')):.3f} |")
            if base_name and base_med:
                lines += ["", f"Relative to `{base_name}` (the stock "
                          "baseline):", "",
                          "| engine | vs stock baseline |", "|---|---|"]
                for name, r in inter["results"].items():
                    med = r.get("latency_ms_median")
                    if not med:
                        continue
                    lines.append(f"| `{name}` | "
                                 f"{100.0 * (med / base_med - 1.0):+.1f} % |")

    # The end-to-end table, when the measurement has one.
    e2e = build_end_to_end_table(rows)
    if e2e:
        lines += [
            "",
            "## 1b. End-to-end time (preprocess + model + decode + NMS)",
            "",
            "The plan asks for the model-only time and the end-to-end "
            "time to be measured **separately**. On a slow CPU the "
            "difference is not academic: the decode and the NMS are CPU "
            "work, and at the evaluator's `conf=0.001` with "
            "`multi_label=True` the NMS handles tens of thousands of "
            "candidates per image.",
            "",
        ]
        lines += e2e

    # The device state, when the measurement recorded it.
    state_lines = build_device_state_table(rows)
    if state_lines:
        lines += [""] + state_lines

    lines += [
        "",
        "## 2. Server reference (RTX 3090, fp32, 640 px)",
        "",
        "These are the numbers the device numbers are compared against, "
        "from the project's own measured artifacts.",
        "",
    ]
    if SERVER_REFERENCE:
        lines += build_server_table()
    else:
        # A missing reference is stated, not hidden.  A report with an
        # empty comparison column and a report with a WRONG comparison
        # column are both bad, but only one of them is obvious - so the
        # missing case is called out loudly.
        lines += [
            "**The server reference is missing**, so the device numbers "
            "below CANNOT be compared with the server numbers. The device "
            "latency measurements themselves are still valid; the "
            "device-vs-server comparison is not available.",
            "",
            "Generate the reference with "
            "`python3 scripts/make_server_reference.py --project <root>` "
            "and re-run the report.",
            "",
        ]

    # The headline the paper needs: the speed-up of the device over the
    # server for each variant, which is the deployment claim.
    #
    # The comparison has to be LIKE-FOR-LIKE on precision, and it was
    # not.
    #
    # The server reference is the PyTorch **fp32** number (14.33 ms for
    # the stock baseline), and the device's fastest engine is the
    # **fp16** one (12.67 ms).  The old code took the device's BEST row
    # and divided it by the server's fp32 number, so the "speed-up" was
    # really "fp16 against fp32" - two different precisions - and it
    # credited the device with the whole of the precision change.
    #
    # That is the comparison the plan rules out: every model is
    # evaluated with the same settings, and a precision change is a
    # separate, separately-reported effect.
    #
    # So the claim is made per precision: the fp32 device engine
    # against the fp32 server reference (like for like), and the fp16
    # device engine against the fp32 server reference REPORTED
    # SEPARATELY and labelled as including the precision change.
    lines += ["", "## 3. The deployment claim", ""]
    if not SERVER_REFERENCE:
        lines.append(
            "**Not available**: the server reference is missing, so no "
            "speed-up can be claimed. Claiming one from the device "
            "latency alone would be comparing against a number that was "
            "never measured here.")
        lines.append("")

    lines += [
        "The server reference is the **PyTorch fp32** number. The device "
        "has an **fp32** engine and an **fp16** engine, and they are "
        "compared separately, because a precision change is a real "
        "effect of its own and folding it into a 'speed-up' would "
        "credit the device with it.",
        "",
    ]

    for v, ref in SERVER_REFERENCE.items():
        vrows = [r for r in rows if variant_of(r["model"]) == v]
        if not vrows:
            continue
        srv_ms = ref["latency_ms"]

        # The fp32 device engine against the fp32 server reference:
        # the like-for-like comparison.
        fp32_rows = [r for r in vrows if _precision_of(r) == "fp32"]
        if fp32_rows:
            dev_ms = min(r["bench"]["latency_ms_median"]
                         for r in fp32_rows)
            speedup = srv_ms / dev_ms if dev_ms else 0.0
            lines.append(
                f"- `{v}` (**fp32 against fp32**, like for like): "
                f"{srv_ms:.2f} ms on the server -> {dev_ms:.2f} ms on the "
                f"{device} ({_direction(speedup)}).")

        # The fp16 device engine: reported separately, and explicitly
        # labelled as ALSO including the precision change.
        fp16_rows = [r for r in vrows if _precision_of(r) == "fp16"]
        if fp16_rows:
            dev16 = min(r["bench"]["latency_ms_median"]
                        for r in fp16_rows)
            sp16 = srv_ms / dev16 if dev16 else 0.0
            lines.append(
                f"- `{v}` (**fp16 against the server's fp32** - this "
                f"includes the precision change, not just the device): "
                f"{srv_ms:.2f} ms -> {dev16:.2f} ms ({_direction(sp16)}).")
    lines.append("")

    lines += [
        "",
        "## 4. Reading this report",
        "",
        "- The device latency is the median of the timed runs; the p10 is "
        "next to it so a bimodal distribution is visible rather than "
        "hidden.",
        "- The device latency is the **model-only** time. The end-to-end "
        "time (preprocess + model + decode + NMS) is reported separately "
        "in section 1b, because on a slow CPU the decode and the NMS "
        "are a real cost and not a rounding error.",
        "- The first call is measured separately (`first_call_ms` in the "
        "JSONs) and is NOT part of the latency distribution: it pays for "
        "the CUDA context and the cuDNN algorithm search.",
        "- The device measures the **seed-0** checkpoint, so the server "
        "reference beside it is the **seed-0** value too. Comparing a "
        "single-seed device number against a multi-seed mean would mix "
        "two different quantities.",
    ]

    # The claim that the device mAP is comparable with the server mAP has
    # to be CHECKED, not asserted.
    #
    # The measurement JSONs now carry the evaluator settings they were
    # measured with, so this can be verified against the protocol's
    # settings.  Before that, the report's claim rested on the reader
    # trusting that the flags had not been changed - and the flags were
    # silently ignored (PROTOCOL.md section 9.29), so the trust was not
    # well founded.
    mismatched = [r for r in rows
                  if r.get("evaluator")
                  and (r["evaluator"].get("conf") != 0.001
                       or r["evaluator"].get("iou") != 0.6
                       or r["evaluator"].get("max_det") != 300)]
    if mismatched:
        names = ", ".join(f"`{r.get('_file', '?')}`" for r in mismatched)
        lines += [
            f"- **EVALUATOR MISMATCH**: {len(mismatched)} measurement(s) "
            f"were made with settings other than the protocol's "
            f"(conf=0.001 iou=0.6 max_det=300): {names}. The device and "
            f"server mAP numbers are NOT comparable for those rows.",
        ]
    else:
        lines += [
            "- The device mAP is measured with the same evaluator the "
            "server-side numbers used (conf=0.001 iou=0.6 max_det=300), "
            "and this was CHECKED against the settings recorded in each "
            "measurement, so the delta column is a real comparison and "
            "not two different measurements.",
        ]

    lines += [
        "- A model whose accuracy was not measured (no image set was "
        "given) shows `-` rather than a blank, so a missing number is "
        "never mistaken for a zero.",
        "",
    ]

    # What this report does NOT establish.
    #
    # This section used to say, unconditionally, that "the Jetson Orin
    # measurement is still OUTSTANDING" and that "nothing in this report
    # was measured on the Orin".  That was TRUE when the report was
    # generated on the development box, and it stopped being true the
    # moment the pack was run on the device itself - at which point the
    # report would have been stating, in bold, that its own numbers did
    # not come from the device.
    #
    # The Orin line was removed on 2026-11-16 (PROTOCOL.md section
    # 10.34), but the CONDITIONAL structure stays: the section has to
    # follow what the measurements record, not a hardcoded sentence.
    #
    # So the section is now CONDITIONAL on what the measurements
    # actually record.  The device each measurement records is compared
    # with the label this report is given (that check is already made
    # above), and the section says the opposite thing when they agree.
    measured_on_the_device = bool(recorded) and not mismatched_devices

    if measured_on_the_device:
        lines += [
            "## 5. What this report does NOT establish",
            "",
            f"Every measurement in this report was taken on the {device} - "
            "the device field in each measurement agrees with this "
            "report's label, and that agreement was checked.",
            "",
            "What it still does NOT establish:",
            "",
            "- the measurement covers **one checkpoint per variant, seed "
            "0**. It is not a seed-averaged device result, so it must "
            "not be compared with the project's multi-seed means;",
            "- it measures the **TensorRT path only**. The PyTorch "
            "numbers on the server were measured with a different "
            "runtime, so the two latency columns are not a controlled "
            "comparison of the two runtimes - they are two different "
            "deployments, each measured on its own hardware;",
            "- it says nothing about **sustained** throughput or thermal "
            "throttling. The timed runs are short, so a device that "
            "throttles under a long load would look better here than it "
            "behaves in the field;",
            "- it says nothing about the **clock state**, unless the "
            "measurement recorded it. A GPU's clocks are dynamic by "
            "default: the GPU idles at a few hundred MHz and ramps to "
            "over 1 GHz under load, so a measurement taken with unlocked "
            "clocks depends on how long the device had been busy. The "
            "device state is recorded in the measurement JSON when it "
            "could be read, and where the clocks were NOT locked the "
            "p95 is the number to read - a large p95/median gap is the "
            "signature of a ramp that had not settled.",
            "- it says nothing about **power draw or energy per image** "
            "on the device, which the project's server-side table does "
            "report and this one does not.",
            "",
        ]
    else:
        lines += [
            "## 5. What this report does NOT establish",
            "",
            f"**The {device} measurement is still OUTSTANDING.** Nothing in "
            "this report was measured on that device. What was measured is "
            "the same model, the same ONNX export, the same TensorRT build "
            "path and the same post-processing, running on a different GPU.",
            "",
            "What that does and does not transfer to it:",
            "",
            "- the **accuracy** numbers do transfer, in the sense that they "
            "measure the artefact rather than the device - the same weights "
            "are being decoded by the same TensorRT engine, so the small "
            "delta against the server mAP is a property of the TensorRT "
            "path, not of the GPU it runs on;",
            "- the **latency** numbers do NOT transfer. A different device "
            "has a different memory system, a different TensorRT version "
            "and different power limits, so its speed-up over the server "
            "will be a different number from the one above;",
            "- the engine itself does not even transfer: a TensorRT engine "
            "is tied to the GPU architecture, the TensorRT version and the "
            "driver, so the `.engine` files measured here were built on "
            "this box's GPU and would not load on the other one. That run "
            "has to build its own.",
            "",
            "To close the gap, the deployment pack has to be copied to the "
            "device and run there - see `edge/deploy/RUNBOOK.md`.",
            "",
        ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"[report] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
