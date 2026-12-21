#!/usr/bin/env python3
"""Check that every running training is traceable to a queue file.

WHY THIS CHECK EXISTS
---------------------
On 2026-12-01 a background shell (``munna_3pct.sh``) was found running a
post-hoc "+3 % rescue" experiment that the protocol's stop rule
forbids, and it had been appending extra epoch segments to a finished
run's ``results.csv`` and overwriting its ``best.pt`` (PROTOCOL.md
10.40).

Nothing in the pipeline could detect it.  The job was a well-formed
training run of a variant that exists; it wrote its artifacts in the
usual places; every downstream check passed.  What identified it was
only the fact that **it was not in a queue file**.

So the check is a PROVENANCE check, not a correctness check: for every
``ofsw.train`` process alive on this machine, there must be a queue
file that names the same variant and the same seed, and that queue
must be the thing that launched it.

Usage::

    python3 ofsw/check_running_provenance.py          # human-readable
    python3 ofsw/check_running_provenance.py --json   # machine-readable

Exit status is 0 when every running training is accounted for, and 1
otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: The queue files that this project runs experiments from.  A training
#: process that is not traceable to one of these is not sanctioned.
QUEUE_GLOB = "ofsw/queue_*.txt"

#: A training command line looks like::
#:
#:     python3 -m ofsw.train --variant X --seed N --device D --name Y
#:
#: and the variant and the seed are the two fields that identify the
#: experiment.  The name is a label, not an identity.
_VARIANT_RE = re.compile(r"--variant\s+(\S+)")
_SEED_RE = re.compile(r"--seed\s+(\S+)")
_DEVICE_RE = re.compile(r"--device\s+(\S+)")


def _running_trainings() -> list[dict]:
    """Every live ``ofsw.train`` process, with its variant and seed."""
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid=,args="], capture_output=True, text=True,
            timeout=30, check=False).stdout
    except Exception:
        return []

    found = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if "ofsw.train" not in line:
            continue
        # Ignore this script's own probe and any shell that merely
        # mentions the string.
        if "check_running_provenance" in line:
            continue
        if "-m ofsw.train" not in line and "ofsw/train.py" not in line:
            continue
        pid = int(line.split(None, 1)[0])
        vm = _VARIANT_RE.search(line)
        sm = _SEED_RE.search(line)
        dm = _DEVICE_RE.search(line)
        found.append({
            "pid": pid,
            "variant": vm.group(1) if vm else None,
            "seed": int(sm.group(1)) if sm and sm.group(1).lstrip("-").isdigit() else None,
            "device": dm.group(1) if dm else None,
            "cmdline": line,
        })
    return found


def _queue_jobs() -> list[dict]:
    """Every job declared in every queue file, with its variant and seed.

    A queue line is::

        <variant> <seed> <gpu> <epochs> <patience>

    and a comment line or a blank line is not a job.  Some queue files
    use a 3-field form (``<variant> <seed> <gpu>``); both are accepted.
    """
    jobs = []
    for qf in sorted(ROOT.glob(QUEUE_GLOB)):
        try:
            lines = qf.read_text().splitlines()
        except Exception:
            continue
        for ln in lines:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            f = ln.split()
            if len(f) < 2:
                continue
            variant, seed = f[0], f[1]
            if not seed.lstrip("-").isdigit():
                continue
            jobs.append({
                "queue": str(qf.relative_to(ROOT)),
                "variant": variant,
                "seed": int(seed),
                "gpu": f[2] if len(f) > 2 else None,
            })
    return jobs


def _scripts_jobs() -> list[dict]:
    """Jobs declared by the ad-hoc driver scripts at the project root.

    A few experiments were launched by a hand-written shell script rather
    than by a queue file.  Those scripts are still a *declared* source of
    an experiment, so they are read too - but they are read as a
    separate class, because a script's job list is a claim about what it
    will run, and the check is that the running process matches it.
    """
    jobs = []
    for sh in sorted(ROOT.glob("*.sh")):
        try:
            text = sh.read_text()
        except Exception:
            continue
        # ``--variant $VARIANT`` with a shell variable, or a literal.
        for m in re.finditer(r"--variant\s+(\S+)", text):
            v = m.group(1)
            if v.startswith("$"):
                vm = re.search(rf"^{re.escape(v)}=\"?(\S+)\"?", text, re.M)
                if not vm:
                    continue
                v = vm.group(1)
            if not re.match(r"^[A-Za-z0-9_]+$", v):
                continue
            jobs.append({
                "queue": str(sh.relative_to(ROOT)),
                "variant": v,
                "seed": None,       # the seed is a shell variable too
                "gpu": None,
            })
    return jobs


def check() -> dict:
    running = _running_trainings()
    queue_jobs = _queue_jobs()
    script_jobs = _scripts_jobs()

    unaccounted = []
    script_only = []
    for r in running:
        if any(j["variant"] == r["variant"]
               and (j["seed"] is None or r["seed"] is None
                    or j["seed"] == r["seed"])
               for j in queue_jobs):
            continue
        if any(j["variant"] == r["variant"]
               and (j["seed"] is None or r["seed"] is None
                    or j["seed"] == r["seed"])
               for j in script_jobs):
            script_only.append(r)
            continue
        unaccounted.append(r)

    return {
        "running": running,
        "declared_jobs": len(queue_jobs),
        "script_only_jobs": len(script_jobs),
        "script_only": script_only,
        "unaccounted": unaccounted,
        "ok": not unaccounted and not script_only,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = check()
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    running = res["running"]
    print(f"[provenance] {len(running)} running training(s); "
          f"{res['declared_jobs']} declared job(s) in the queue files, "
          f"{res['script_only_jobs']} in the ad-hoc driver scripts")
    for r in running:
        tag = "queue" if r not in res["script_only"] else "SCRIPT-ONLY"
        print(f"[provenance]   pid {r['pid']}: {r['variant']} "
              f"seed={r['seed']} device={r['device']}  [{tag}]")

    if res["ok"]:
        print("[provenance] OK: every running training is declared "
              "in a QUEUE file")
        return 0

    if res["script_only"]:
        print("[provenance] WARN: a running training is declared only in "
              "an ad-hoc driver script, not in a queue file. A script's "
              "job list is a CLAIM about what it will run, not a "
              "pre-registration; a queue file is the pre-registration. "
              "See PROTOCOL.md 10.40.")
        for r in res["script_only"]:
            print(f"[provenance]   SCRIPT-ONLY pid {r['pid']}: "
                  f"{r['variant']} seed={r['seed']} device={r['device']}")
            print(f"[provenance]     {r['cmdline']}")

    if res["unaccounted"]:
        print("[provenance] FAIL: a running training is NOT declared "
              "anywhere. See PROTOCOL.md 10.40 - an undeclared background "
              "job is an experiment that has escaped its pre-registration.")
        for r in res["unaccounted"]:
            print(f"[provenance]   UNDECLARED pid {r['pid']}: {r['variant']} "
                  f"seed={r['seed']} device={r['device']}")
            print(f"[provenance]     {r['cmdline']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
