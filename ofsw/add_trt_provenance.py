"""Add a provenance block to ``edge/deploy/logs/phaseQ_trt.json``.

PROTOCOL.md 10.59: the artifact the paper's matched-cost TensorRT latency
came from recorded NOTHING about how it was measured - not the card, not
its load state, not whether the card was idle.  It was also untracked in
git, so nobody could check it.  This script writes the provenance that is
now known about it, and marks it SUPERSEDED, so that the file itself
refuses to be quoted as a clean measurement.

The provenance is what the investigation in 10.59 established, and it is
written as a record of what is KNOWN, not as a claim that the measurement
was clean.
"""

import json
import os
import sys

PATH = "edge/deploy/logs/phaseQ_trt.json"

PROVENANCE = {
    "status": "SUPERSEDED",
    "superseded_by": "results/matched_trt_latency.loadedhost.rejected.json",
    "measured_on": "2026-11-23",
    "provenance_recorded": "2026-12-04",
    "why_superseded": (
        "PROTOCOL.md 10.59: a re-measurement on an idle-verified card "
        "disagreed with this file by 18-32% on all four arms. The "
        "investigation found the cause to be host CPU contention (load "
        "average 37.78 during the re-measurement), not the card, not the "
        "clock ramp. This artifact recorded no load state at all, so it "
        "cannot be shown to be uncontaminated. Both artifacts therefore "
        "measure the host, not only the models."
    ),
    "what_survives": (
        "The method-vs-control latency RATIO is stable across both "
        "artifacts: 1.701x here and 1.828x in the re-measurement, on two "
        "different cards and two different host-load conditions. The "
        "finding that the method is ~70-80% slower in TensorRT at matched "
        "GFLOPs is robust; the absolute milliseconds are not."
    ),
    "superseded_replacement_status": (
        "results/matched_trt_latency.loadedhost.rejected.json was ALSO "
        "measured on a loaded host, and is retained only as the evidence "
        "for the ratio. It must not be quoted for absolute latency. A "
        "clean measurement requires a quiet host as well as an idle card "
        "(ofsw/measure_matched_trt_when_idle.sh now enforces both)."
    ),
    "original_measurement": {
        "date": "2026-11-23",
        "device": "unknown - not recorded",
        "host_load": "unknown - not recorded",
        "idle_verified": "unknown - not recorded",
        "repeats": "unknown - not recorded",
    },
    "script": "ofsw/add_trt_provenance.py",
}


def main() -> int:
    if not os.path.exists(PATH):
        print(f"[trt-provenance] FATAL: {PATH} does not exist")
        return 1

    with open(PATH) as fh:
        data = json.load(fh)

    if "_provenance" in data:
        print("[trt-provenance] the artifact already carries a provenance block")
        return 0

    out = {"_provenance": PROVENANCE}
    out.update(data)

    with open(PATH, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"[trt-provenance] the provenance block was written into {PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())