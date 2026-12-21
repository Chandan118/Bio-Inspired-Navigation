#!/usr/bin/env python3
"""Run a queue of OFSW-Net training jobs across the three RTX 3090s.

One run per GPU (plan, section 7): three runs execute in parallel and each
free GPU picks up the next job from the queue.  Every job is a separate
process, so a crash never takes the others down.

The queue is a plain text file, one job per line:

    <variant> <seed> <gpu>

Jobs whose run directory already contains a finished ``results.csv`` are
skipped, so the queue is restartable.

Usage::

    python3 ofsw/run_queue.py queue.txt
    python3 ofsw/run_queue.py queue.txt --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/run_queue.py`` puts ``<root>/ofsw`` on ``sys.path`` and NOT
# ``<root>``, so the ``ofsw.*`` imports below failed with
# ``ModuleNotFoundError: No module named 'ofsw'``.  Adding the root
# explicitly makes the script work with no PYTHONPATH set at all.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The run registry.  ``ofsw.paths`` decides whether the registry lives on
# the offload target (a NAS) or on the local disk, and repairs a stale
# symlink.  Every tool that touches the registry goes through it, so they
# can never disagree about where the runs live.
from ofsw.paths import (  # noqa: E402
    OFFLOAD_ROOT,
    ensure_runs_dir,
    resolve_runs_dir,
    runs_dir_reason,
)
from ofsw.env import pythonpath  # noqa: E402

# The AI-TOD 100-epoch records are archived before the runs are retrained.
from ofsw.archive_aitod_100ep import (  # noqa: E402
    AITOD_RUNS,
    archive as archive_aitod_100ep,
)

# The Step 2 (Phase J) arms are archived the same way, for the same
# reason: a FINISHED run cannot be continued - Ultralytics' final_eval
# strips the optimizer out of last.pt - so the queue deletes the
# directory and retrains it, and the pre-retrain record has to be kept
# separately.
#
# The AI-TOD archive cannot do this job: it only accepts a run that
# reached its FULL epoch budget, and every run in the J2 archive is
# EARLY-STOPPED, which is exactly why it is being retrained.  Without a
# separate archive the evidence would be deleted with the directories.
from ofsw.archive_phaseJ_pre_j2 import (  # noqa: E402
    NAMES as PHASEJ_NAMES,
)
from ofsw.archive_phaseJ_pre_j2 import main as archive_phasej_pre_j2  # noqa: E402

RUNS = resolve_runs_dir(verbose=False)
LOGDIR = ROOT / "logs"
# The fixed epoch count from PROTOCOL.md section 2.
EPOCHS = 100
# The fixed early-stopping patience from PROTOCOL.md section 2.  Used to
# recognise legacy runs that finished early (see ``_early_stopped``).
PATIENCE = 30

# A training job that has not written to its ``results.csv`` for this many
# minutes is considered stalled and is killed, so a silent hang cannot block
# the queue.  A VisDrone epoch takes about 70 s at 640 px on a 3090, and an
# AI-TOD epoch about 35 s, so 25 minutes is a very safe threshold.
STALL_MINUTES = 25

# Optional offload of the run directories to a bigger filesystem.
#
# The root filesystem is at 97 % (65 GB free), and the protocol's own note
# says disk is the real bottleneck, not compute.  Each run costs ~45 MB, so
# the remaining 33 runs need only ~1.5 GB - which fits - but the weather
# validation renders (12 x ~70 MB) and the AI-TOD renders are what actually
# push a full filesystem over the edge, and a full filesystem mid-run kills
# the training.
#
# Set ``OFSW_RUNS_DIR`` to offload the run directories somewhere else; the
# directory is then a symlink, so every tool that looks at ``runs/<name>``
# keeps working unchanged.  Off by default.
#
# The offload is OPTIONAL, never mandatory.  ``ofsw.paths`` verifies that the
# target is readable, writable and has room before it is used.  A NAS that
# has gone stale - mounted, but answering every filesystem call with
# ENOTCONN - is rejected and the registry stays on the local disk, which has
# the room.  The earlier code trusted the target and only probed it for
# WRITABILITY, and a dead mount passed that probe because the write was
# redirected into the dead volume.  The registry then became unreadable and
# the whole pipeline stopped.


def job_name(variant: str, seed: int) -> str:
    return f"{variant}_s{seed}"


def setup_offload() -> None:
    """Point ``runs/`` at ``OFSW_RUNS_DIR`` when the environment asks for it.

    The run directory becomes a symlink, so ``runs/<name>/results.csv`` and
    every other path used by ``train.py``, ``gate.py``, ``make_tables.py``
    and ``eval_weather.py`` keeps working unchanged.

    The existing run directories are MOVED, not copied, so the space they
    occupy is actually reclaimed on the root filesystem.  The move is done
    one run at a time and each one is verified before the next is touched,
    so an interrupted move leaves the registry consistent.

    A run directory that a LIVE training job is writing to is never moved.
    Ultralytics opens ``results.csv`` by path on every epoch, so moving the
    directory out from under a running job makes the next epoch raise
    ``FileNotFoundError`` and the job dies.  (This happened once: moving the
    runs while ``haar_static`` was at epoch 74 killed all three seeds.)  The
    live runs are therefore left where they are, and only the finished ones
    are moved; a later call, once the live runs have finished, moves the
    rest.

    The target is only used if ``ofsw.paths`` has verified that it is
    healthy - readable, writable and with room.  If the target is stale or
    gone, the registry simply stays on the local disk, which is the whole
    point of the fallback: the machine has room for the entire plan, so a
    dead NAS must never be able to stop the pipeline.
    """
    local = ROOT / "runs"

    # The health decision and the reason behind it.  ``resolve_runs_dir``
    # has already cached the answer, so this is not a second probe.
    if not OFFLOAD_ROOT:
        print(f"[queue] no offload target; runs/ stays on the local disk",
              flush=True)
        ensure_runs_dir()
        return

    target = Path(OFFLOAD_ROOT).expanduser()
    chosen = resolve_runs_dir()
    if chosen != target:
        # The target was rejected.  Make sure the local registry is usable
        # and, crucially, that no stale symlink is left in its place.
        print(f"[queue] {runs_dir_reason()}", flush=True)
        ensure_runs_dir()
        return

    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"[queue] offload target {target} unusable ({e}); keeping runs/ local",
              flush=True)
        ensure_runs_dir()
        return

    # Already offloaded: runs/ is a symlink to the target.  Nothing to do.
    if local.is_symlink():
        try:
            if local.resolve() == target.resolve():
                return
        except OSError:
            pass
        print(f"[queue] runs/ already points elsewhere, not relinking", flush=True)
        return

    if not local.exists():
        local.symlink_to(target, target_is_directory=True)
        print(f"[queue] runs/ -> {target}", flush=True)
        return

    moved = 0
    skipped_live = []
    for child in sorted(local.iterdir()):
        if child.is_symlink():
            continue
        dest = target / child.name
        if dest.exists():
            continue
        # Never move a directory that a live training job is writing to.
        if _is_live_run_dir(child):
            skipped_live.append(child.name)
            continue
        try:
            shutil.move(str(child), str(dest))
            moved += 1
        except OSError as e:
            print(f"[queue] could not move {child.name} to {target}: {e}", flush=True)
            break
    if skipped_live:
        print(f"[queue] left {len(skipped_live)} live run directories in place: "
              f"{', '.join(skipped_live)}", flush=True)
    # Only replace runs/ with a symlink once it is empty.
    try:
        remaining = [c for c in local.iterdir()]
    except OSError:
        remaining = []
    if remaining:
        print(f"[queue] runs/ still holds {len(remaining)} entries; not relinking",
              flush=True)
        return
    local.rmdir()
    local.symlink_to(target, target_is_directory=True)
    print(f"[queue] moved {moved} run directories to {target}; runs/ -> {target}",
          flush=True)


def _is_live_run_dir(run_dir: Path) -> bool:
    """True if a training process is currently writing into ``run_dir``.

    Two independent signals are used, because either one alone can miss:

    * the open file descriptors of every process, matched against the
      inodes of the files in the run directory - this catches the training
      job itself, even if its command line was rewritten;
    * the command line of every process, matched against the run's own name
      - this catches a training job that has not opened a file in the
      directory yet (it creates the directory and writes ``args.yaml``
      before the first epoch).

    A run whose ``results.csv`` is being appended to must not have its
    directory moved: Ultralytics reopens it by path every epoch, so moving
    the directory makes the next epoch raise ``FileNotFoundError`` and the
    job dies.
    """
    run_name = run_dir.name
    try:
        inodes = {e.stat(follow_symlinks=False).st_ino
                  for e in os.scandir(run_dir)
                  if e.is_file(follow_symlinks=False)}
    except OSError:
        inodes = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            continue
        # /proc/<pid>/cmdline separates the arguments with NUL bytes, not
        # spaces, so the command line is normalised to spaces before it is
        # matched.  (Matching the raw bytes never finds the run name.)
        cmd = raw.replace(b"\x00", b" ").decode(errors="ignore")
        if "ofsw.train" not in cmd:
            continue
        # Signal 2: this process is training this very run.
        if f"--name {run_name}" in cmd:
            return True
        if not inodes:
            continue
        # Signal 1: this process holds a file inside the run directory.
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                st = os.stat(f"{fd_dir}/{fd}")
            except OSError:
                continue
            if st.st_ino in inodes:
                return True
    return False


def completed_epochs(csv_path: Path) -> int:
    """Number of epochs the run has actually completed.

    This is the **highest epoch number** in the CSV, not the number of rows.
    The two differ after an interrupted-and-resumed run: the resume starts a
    fresh Ultralytics output directory and appends to the old CSV, so the
    epochs that were lost in the interruption are missing from the middle of
    the file.  ``haar_static_s0`` was killed at epoch 75 and resumed at
    epoch 76, so its CSV holds 99 rows but reaches epoch 100.

    Counting rows made that finished run look incomplete, and because
    ``clean_stale()`` deletes runs whose optimizer state was stripped (the
    resume cannot continue a run whose checkpoint has no optimizer), the
    queue would have deleted a 100-epoch run and retrained it from scratch.

    Returns 0 when the CSV is missing, empty or unreadable.
    """
    import csv as _csv

    try:
        with open(csv_path) as f:
            rows = list(_csv.DictReader(f))
    except OSError:
        return 0
    best = 0
    for r in rows:
        try:
            epoch = int(float(r["epoch"]))
        except (KeyError, TypeError, ValueError):
            return 0
        if epoch > best:
            best = epoch
    return best


def _early_stopped(csv_path: Path, patience: int) -> bool:
    """True if the run stopped early because it hit the early-stopping rule.

    Ultralytics' ``EarlyStopping`` stops when ``epoch - best_epoch >= patience``
    where ``best_epoch`` is the epoch with the best *fitness*, and fitness is
    ``0.1 * mAP50 + 0.9 * mAP50-95``.  A run that ends with exactly that gap
    stopped cleanly - it is a COMPLETE run, just a shorter one.

    This matters because the run registry has one legacy run
    (``baseline_stock_s1``) that was trained before ``train.py`` wrote a
    manifest.  It early-stopped at epoch 96 after 30 epochs without
    improvement, so it is a finished run, but without this check the queue
    would treat it as a crashed run: delete it and retrain it.

    ``patience`` is the rule that was in force for the run.  A value of 0
    means NO early stopping - Ultralytics turns it into infinity - so such
    a run can never have stopped early, and the signature must not be
    used to judge it.  Without this guard a run that was interrupted after
    30 flat epochs looks exactly like a run that converged under the
    patience rule, and it is accepted as finished.
    """
    if patience <= 0:
        return False
    import csv as _csv

    try:
        with open(csv_path) as f:
            rows = list(_csv.DictReader(f))
    except OSError:
        return False
    if not rows:
        return False
    best_fitness = None
    best_epoch = None
    for r in rows:
        try:
            fitness = (0.1 * float(r["metrics/mAP50(B)"])
                       + 0.9 * float(r["metrics/mAP50-95(B)"]))
            epoch = int(float(r["epoch"]))
        except (KeyError, TypeError, ValueError):
            return False
        if best_fitness is None or fitness > best_fitness:
            best_fitness, best_epoch = fitness, epoch
    if best_epoch is None:
        return False
    # The last epoch is the HIGHEST epoch NUMBER, not the number of rows:
    # a run that was interrupted and resumed has a gap in the middle of
    # its CSV, so ``rows[-1]`` is not necessarily the last epoch.  The
    # row count is used here by mistake, and it under-reports the gap for
    # a resumed run - so a run that stopped 30 epochs after its best is
    # judged not to have stopped early, and it is retrained.
    last_epoch = max(int(float(r["epoch"])) for r in rows)
    return (last_epoch - best_epoch) >= patience


def is_done(variant: str, seed: int, epochs: int | None = None,
            patience: int | None = None) -> bool:
    """True if the run already produced a COMPLETE results.csv.

    A run is only complete when it finished cleanly.  A crashed or OOM-killed
    run leaves a partial results.csv behind, and treating that as "done"
    would silently skip the job forever - which is exactly what happened to
    the first Phase D attempt, where every AI-TOD job died with CUDA OOM
    while a Phase B job was still holding the same GPU.

    The manifest is written by train.py only after a clean exit, so it is the
    authoritative marker.  A run that stopped early (Ultralytics' patience=30
    early stopping) is still a complete run and also has a manifest.

    For the legacy runs that predate the manifest, there are two other ways
    to recognise a finished run: the full epoch count, or the early-stopping
    signature (see :func:`_early_stopped`).  Without the second one,
    ``baseline_stock_s1`` - which early-stopped at epoch 96 - looked like a
    crash and would have been deleted and retrained.

    ``epochs`` is the number of epochs the queue asks for.  When it is given
    and is LARGER than the protocol's 100, a run that stopped at the 100-epoch
    mark is **not** done: the AI-TOD runs were still improving at epoch 100
    (best epoch 95, 96 and 100 for the three seeds), so they were
    under-trained and their numbers are not comparable with a variant that
    did get to converge.  Such a run is continued rather than skipped.
    """
    d = RUNS / job_name(variant, seed)
    csv_path = d / "results.csv"
    if not csv_path.exists():
        return False

    # The run must have reached the requested number of epochs.  The epoch
    # count is read from the CSV itself, so it is the truth.  It is the
    # highest epoch NUMBER, not the number of rows: an interrupted run that
    # was resumed has gaps in the middle of the CSV.  See
    # :func:`completed_epochs`.
    done_epochs = completed_epochs(csv_path)
    if done_epochs < 1:
        return False
    target = epochs if epochs is not None else EPOCHS
    if done_epochs >= target:
        return True

    # Fewer epochs than requested.  It is still a complete run if it stopped
    # EARLY by the patience rule - early stopping is not under-training, it
    # is convergence.  It is NOT complete if it ran the full protocol length
    # and the queue wants more.
    #
    # The guard used to be ``done_epochs >= EPOCHS``, which made this branch
    # UNREACHABLE whenever the queue asked for the normal 100 epochs: the
    # ``done_epochs >= target`` test above had already returned True in that
    # case.  And when the queue asked for MORE than 100 epochs, the guard
    # demanded the run had reached the full 100 AND stopped early, which is
    # a contradiction.  The early-stopping rule therefore never applied,
    # and ``haar_none_s1`` - which converged at epoch 86 with the patience
    # rule - was deleted and retrained from scratch.
    #
    # The correct test is the early-stopping signature alone: the run
    # stopped before the requested target because it converged.
    #
    # But an early stop only counts as convergence if the run was given
    # the budget it was supposed to have.  A patience early stop under a
    # 100-epoch schedule says nothing about a 250-epoch schedule: the
    # run simply ran out of the shorter schedule before the longer one
    # had a chance to show what it could do.  ``p2aitod_s1`` stopped at
    # epoch 92 with the patience signature and a 100-epoch budget, and
    # the queue therefore marked it DONE and skipped it.  It was never
    # retrained, and the AI-TOD table ended up comparing a 92-epoch run
    # against 250-epoch runs - the exact epoch-budget artefact the
    # extension exists to remove.
    #
    # The run's OWN budget is read from its manifest (or its args.yaml),
    # so the test distinguishes the two cases:
    #
    #   stockaitod_s0  budget 250, stopped at 246  -> converged, done
    #   p2aitod_s1     budget 100, stopped at  92  -> ran out of the
    #                                               shorter schedule,
    #                                               NOT done
    #
    # When the budget cannot be determined (a legacy run with neither a
    # manifest nor an args.yaml), the early stop is accepted only when the
    # requested target is the protocol's own epoch count, where the
    # signature was validated on the legacy VisDrone runs.
    #
    # The early-stopping rule that applies is the one the QUEUE asked for,
    # not the protocol's default.  With ``patience=0`` there is NO early
    # stopping at all: Ultralytics turns it into infinity, so a run that
    # stops before its budget was INTERRUPTED, and it is never "converged".
    # The signature of a patience=30 run cannot be used for it, because a
    # run that was interrupted after 30 flat epochs looks exactly like a
    # run that converged under the patience rule - and it would be
    # accepted as done and never retrained, which is precisely the
    # artefact this whole extension exists to remove.
    wanted = patience if patience is not None else PATIENCE
    if wanted <= 0:
        # No early stopping was allowed: reaching the target is the only
        # way to be done.
        return False

    if _early_stopped(csv_path, wanted):
        # The early-stopping rule must be the one the queue asked for.
        # Without this, a run trained under patience=30 that stopped at
        # epoch 89 while still improving is accepted as "converged" for a
        # queue that asked for patience=0 (no early stopping) - and it is
        # never retrained.  The epoch-budget test below cannot catch it,
        # because the run's own budget may well be the full 250 epochs.
        actual = _run_patience(d)
        if actual is not None and actual != wanted:
            return False
        budget = _run_epoch_budget(d)
        if budget is None:
            if target <= EPOCHS:
                return True
        elif budget >= target:
            return True
    return False


def _run_patience(run_dir: Path) -> int | None:
    """Return the early-stopping patience the run was TRAINED with, or None.

    It is read from the run's own record: ``manifest.json`` (written by
    ``ofsw.train`` after a clean exit) or ``args.yaml`` (written by
    Ultralytics at the start of the run).

    It is needed because the patience rule is what made the AI-TOD table
    incomparable, and the epoch count alone cannot detect that.  A run
    trained with patience=30 that stopped at epoch 89 has the SAME epoch
    count as a run trained with patience=0 that stopped at epoch 89, but
    the first was CUT while still improving and the second was not: with
    no early stopping, stopping at 89 of 250 means it was interrupted, not
    that it converged.

    So a run whose patience differs from the one the queue asks for is not
    the run the queue wants, whatever its epoch count says.
    """
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            patience = data.get("patience")
            if isinstance(patience, int) and patience >= 0:
                return patience
        except (OSError, ValueError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            import yaml

            data = yaml.safe_load(args_yaml.read_text())
            patience = data.get("patience")
            if isinstance(patience, int) and patience >= 0:
                return patience
        except (OSError, ValueError, Exception):
            pass

    return None


def _run_epoch_budget(run_dir: Path) -> int | None:
    """Return the epoch budget the run was TRAINED with, or None.

    This is the run's own record of how long it was supposed to train:
    ``manifest.json`` (written by ``ofsw.train`` after a clean exit) or
    ``args.yaml`` (written by Ultralytics at the start of the run).

    It is needed to tell a run that CONVERGED under its own schedule
    apart from one that ran out of a shorter schedule.  A patience early
    stop at epoch 92 under a 100-epoch budget is not evidence that a
    250-epoch schedule would not have improved on it; an early stop at
    epoch 246 under a 250-epoch budget is.
    """
    import yaml

    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
            epochs = data.get("epochs")
            if isinstance(epochs, int) and epochs > 0:
                return epochs
        except (OSError, ValueError):
            pass

    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        try:
            data = yaml.safe_load(args_yaml.read_text())
            epochs = data.get("epochs")
            if isinstance(epochs, int) and epochs > 0:
                return epochs
        except (OSError, ValueError, yaml.YAMLError):
            pass

    return None


def is_active(variant: str, seed: int) -> bool:
    """True if a training process for this run is currently alive."""
    name = job_name(variant, seed)
    out = subprocess.run(["pgrep", "-af", "ofsw.train"],
                         capture_output=True, text=True).stdout
    return any(f"--name {name}" in line for line in out.splitlines())


def resume_checkpoint(variant: str, seed: int) -> Path | None:
    """Return a usable resume checkpoint for an interrupted run, if any.

    A run that was interrupted (a crash, a kill, a full disk) keeps its
    ``weights/last.pt``, which holds the model, the optimizer state, the EMA
    and the epoch counter.  Resuming from it continues the run where it
    stopped instead of throwing away the epochs already trained.

    The checkpoint is only accepted if it is newer than ``results.csv``'s
    last epoch, i.e. it really is the state of this run.
    """
    d = RUNS / job_name(variant, seed)
    ckpt = d / "weights" / "last.pt"
    csv_path = d / "results.csv"
    if not ckpt.exists() or not csv_path.exists():
        return None
    try:
        rows = csv_path.read_text().strip().splitlines()
    except OSError:
        return None
    if len(rows) < 2:
        return None
    last_epoch = completed_epochs(csv_path)
    if last_epoch < 1:
        return None
    try:
        import torch

        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    except Exception:
        return None
    epoch = ck.get("epoch", -1)
    if not isinstance(epoch, int) or epoch < 0:
        return None
    # The checkpoint stores the 0-indexed epoch of the last completed epoch,
    # while results.csv stores the 1-indexed one.  So epoch+1 is the number
    # of epochs that were actually finished.  A checkpoint that is behind the
    # log would rewind the run and is rejected.
    if epoch + 1 < last_epoch:
        return None
    if ck.get("optimizer") is None:
        # Without the optimizer state the run cannot resume faithfully.
        return None
    return ckpt


def clean_stale(variant: str, seed: int, epochs: int | None = None,
                patience: int | None = None) -> None:
    """Prepare an incomplete run directory for a retry.

    If the interrupted run left a usable checkpoint, the retry RESUMES from
    it, keeping the epochs already trained.  Otherwise the directory is
    removed so the retry starts from a clean slate - Ultralytics refuses to
    write into an existing run directory and silently appends a suffix
    (``haar_none_s03``), which would scatter the results across directories
    and break the run registry.

    A run that is COMPLETE but was asked to train for more epochs is a
    different case: it cannot be resumed, because Ultralytics' ``final_eval``
    calls ``strip_optimizer`` on ``last.pt`` at the end of training, which
    sets ``epoch = -1`` and nulls the optimizer state.  There is nothing to
    continue from, so the directory is removed and the run is retrained from
    scratch for the longer schedule.  The old 100-epoch record is archived
    first by ``ofsw.archive_aitod_100ep``.
    """
    d = RUNS / job_name(variant, seed)
    if not d.exists():
        return
    if is_done(variant, seed, epochs, patience):
        return
    if not (d / "results.csv").exists():
        return  # nothing to clean
    if is_active(variant, seed):
        # The run is still going: it is in flight, not stale.  Leave it.
        return
    if resume_checkpoint(variant, seed) is not None:
        print(f"[queue] keeping incomplete run {d.name}; it can be resumed",
              flush=True)
        return
    print(f"[queue] removing incomplete run {d.name}", flush=True)
    shutil.rmtree(d, ignore_errors=True)


def read_queue(path: Path) -> list[tuple[str, int, int, int | None, int | None]]:
    """Read a queue file into ``(variant, seed, gpu, epochs, patience)`` tuples.

    The format is one job per line::

        <variant> <seed> <gpu> [epochs] [patience]

    The fourth column is optional and gives the number of epochs to train
    for.  It exists for the AI-TOD runs: those were still improving at
    epoch 100 (the best epoch was 95, 96 and 100 for the three seeds), so
    the 100-epoch protocol under-trains them and their numbers are not
    comparable with a variant that did get to converge.  Continuing a run
    for more epochs is the fix; changing the epoch count per dataset is
    recorded in the manifest so the table can say what each run got.

    The fifth column is optional and gives the early-stopping patience.
    ``0`` means NO early stopping, so the run always completes its whole
    epoch budget.

    It exists because the patience rule is what made the AI-TOD table
    incomparable: it fired while seven of the fifteen AI-TOD runs were
    still improving (measured slope over the last 30 epochs they ran:
    +0.001 to +0.010 mAP50-95 per 30 epochs, against the +0.0005 the
    protocol itself calls "real headroom left").  A run cut while still
    climbing is compared against a run that got the full schedule, and
    the difference between them is then a property of the epoch count
    rather than of the architecture - which is the exact artefact
    PROTOCOL.md section 9.17 forbids.

    The default (no fourth column) is ``EPOCHS`` from the protocol, and
    the default patience is the protocol's ``PATIENCE``.
    """
    jobs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        variant = parts[0]
        seed = int(parts[1])
        gpu = int(parts[2]) if len(parts) > 2 else -1
        epochs = int(parts[3]) if len(parts) > 3 else None
        patience = int(parts[4]) if len(parts) > 4 else None
        jobs.append((variant, seed, gpu, epochs, patience))
    return jobs


def launch(variant: str, seed: int, gpu: int,
           epochs: int | None = None,
           patience: int | None = None) -> subprocess.Popen:
    name = job_name(variant, seed)
    LOGDIR.mkdir(exist_ok=True)
    log = open(LOGDIR / f"{name}.log", "w")
    cmd = [sys.executable, "-m", "ofsw.train",
           "--variant", variant, "--seed", str(seed),
           "--device", str(gpu), "--name", name]
    # Resume an interrupted run instead of retraining it from scratch.
    ckpt = resume_checkpoint(variant, seed)
    if ckpt is not None:
        cmd += ["--resume", str(ckpt)]
        if epochs is not None:
            # ``check_resume`` REPLACES self.args with the checkpoint's
            # saved args, and only ``imgsz``, ``batch``, ``device``
            # and ``close_mosaic`` may be overridden from the command
            # line.  So an explicit epoch count would be silently
            # reset to the checkpoint's 100, and a run asked to
            # continue to 250 would stop at 100 again.  The epoch
            # count is therefore carried on the command line in a way
            # that survives the resume, and applied by
            # ``ofsw.train`` after the trainer is built.
            cmd += ["--extend-epochs", str(epochs)]
    elif epochs is not None:
        # A fresh run: the epoch count is simply the target.
        cmd += ["--epochs", str(epochs)]
    if patience is not None:
        # The early-stopping patience is passed explicitly, so the run's
        # own record (its manifest) says how it was allowed to be cut.
        #
        # ``patience=0`` means NO early stopping: Ultralytics' EarlyStopping
        # does ``self.patience = patience or float("inf")``, so 0 becomes
        # infinity and the run always completes its epoch budget.
        cmd += ["--patience", str(patience)]
    env = dict(os.environ)
    # The environment path is resolved through ``ofsw.env`` rather than
    # hardcoded.  It used to be ``/dev/shm/pylibs``, which is a tmpfs: a
    # reboot wiped it and every child process died on ``import torch``.
    env["PYTHONPATH"] = pythonpath()
    what = f"resuming {name}" if ckpt is not None else f"start {name}"
    if epochs is not None:
        what += f" for {epochs} epochs"
    if patience is not None:
        what += f" (patience {patience})"
    print(f"[queue] {what} on gpu {gpu}", flush=True)
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            cwd=str(ROOT), env=env)


def job_is_stalled(variant: str, seed: int, minutes: float,
                    launched_at: float | None = None) -> bool:
    """True if the run has not written to ``results.csv`` for ``minutes``.

    A wedged driver kills the training processes, so the failure is loud.
    A *stalled* job is the quiet failure that is still missing: the process
    is alive, the log is still being written, but the run has stopped
    making progress - the GPU is stuck, the dataset is unreadable, or the
    dataloader workers are deadlocked.  The queue would wait for it forever,
    because the process never exits.

    Progress is measured on ``results.csv``, which Ultralytics appends to at
    the end of every epoch.  Its modification time is therefore the honest
    clock of the run.  A run that has not been written for ``minutes`` while
    its process is alive is reported as stalled.

    ``launched_at`` is the time the job was started, and it is used as a
    FLOOR on the clock.  Without it, a RESUMED run is killed instantly: a
    resumed run inherits the old ``results.csv``, whose modification time is
    from the interruption - possibly days old - and the first epoch of the
    resumed run has not finished yet, so the age is enormous and the job
    looks stalled before it has done anything.  Taking the newer of the two
    clocks means a resumed job is only judged on the time since it started,
    which is the correct question.

    ``minutes`` must be comfortably larger than one epoch.  A VisDrone epoch
    takes about 70 s at 640 px on a 3090 and an AI-TOD epoch about 35 s, so
    25 minutes is a very safe threshold.
    """
    csv_path = RUNS / job_name(variant, seed) / "results.csv"
    try:
        mtime = csv_path.stat().st_mtime
    except OSError:
        # No results.csv yet: the run may still be in its first epoch, which
        # is exactly the case this check must not misfire on.
        mtime = None
    now = time.time()
    if mtime is None:
        # Nothing on disk yet: only the launch time can be used, and the job
        # has just started, so it is not stalled.
        return False
    if launched_at is not None:
        mtime = max(mtime, launched_at)
    return (now - mtime) > minutes * 60


def gpu_driver_healthy() -> bool:
    """True if the NVIDIA driver answers a query within a short timeout.

    A wedged driver is SILENT, not loud.  When the driver's kernel threads
    go into an uninterruptible sleep, ``nvidia-smi`` does not report an
    error - it simply never returns, so every caller that waits on it hangs
    forever.  The queue's own ``gpu_is_busy()`` probe would then block on
    the first job and the pipeline would sit there with no output and no
    error.

    This was seen on 2026-10-24: the phase runner stopped dead and the
    supervisor gave up, with nothing in the logs to say why.  The check
    below turns that silence into an explicit failure.

    The timeout is generous (30 s) because ``nvidia-smi`` on a healthy
    machine with three cards takes a second or two, and a heavily loaded
    machine can take longer.  It is short enough that a wedged driver is
    caught in half a minute rather than never.
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


def _available_gpus() -> list[int]:
    """The indices of every GPU on the machine.

    It asks the driver rather than assuming ``[0, 1, 2]``, because the
    machine's GPU count is not a constant of this project: a queue that
    assumes three cards on a box with four leaves a card idle, and one
    that assumes three on a box with two tries to place a job on a card
    that does not exist.

    A driver that does not answer yields an empty list, and the queue
    then falls back to ``[0]`` - the driver-health check in ``main`` will
    have failed the run before that matters.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout
        gpus = sorted(int(line.strip()) for line in out.splitlines()
                      if line.strip().isdigit())
        gpus = [g for g in gpus if g not in _avoided_gpus()]
        return gpus or [0]
    except Exception:
        return [0]


def _avoided_gpus() -> set[int]:
    """The GPU indices this queue must never place a job on.

    The machine is SHARED.  On 2026-11-17 GPU 1 was held by another user's
    training for the whole of Phase P, and the project decided to leave it
    alone entirely - not merely to avoid the OOM of two trainings on one
    card, but to leave the card to its owner.

    That is a policy, not a resource constraint, so it has to be written
    down somewhere the scheduler can act on it.  The environment variable
    ``OFSW_AVOID_GPUS`` is a comma-separated list of indices::

        OFSW_AVOID_GPUS=1 python3 ofsw/run_queue.py ofsw/queue_phaseP2_aitod.txt

    The RELOCATION block in ``main`` moves a job off a busy card onto a
    free one, and without this exclusion it would happily move a job onto
    GPU 1 the moment the other user's job finished.  Excluding the card
    from the candidate list entirely is what makes the promise real.

    The default is an empty set, so a queue that does not ask for the
    exclusion behaves exactly as before.
    """
    raw = os.environ.get("OFSW_AVOID_GPUS", "").strip()
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            out.add(int(part))
    return out


def gpu_is_busy(gpu: int) -> bool:
    """True if another process already holds real VRAM on this GPU.

    Two trainings on one 24 GB card is what killed the first Phase D
    attempt (CUDA OOM).  The queue owns one job per GPU, but an external
    training started outside the queue would break that, so the queue
    checks the card before it launches.

    The threshold matters: a root-owned background process occupies ~258 MiB
    on every card, and counting that as "busy" would stall the queue forever.
    Only a real workload (>= 1 GiB) blocks the card.
    """
    BUSY_MIB = 1024
    try:
        u = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout
        uuids = {}
        for line in u.strip().splitlines():
            idx, uid = line.split(",")
            uuids[int(idx.strip())] = uid.strip()
    except Exception:
        return False
    target = uuids.get(gpu)
    if target is None:
        return False
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or parts[0] != target:
            continue
        try:
            mib = float(parts[2])
        except ValueError:
            continue
        if mib >= BUSY_MIB and parts[1] != str(os.getpid()):
            return True
    return False


def _lock_path(queue_path: Path) -> Path:
    """Path of the advisory lock that guards one queue file.

    The lock is PER QUEUE FILE, not global: two different queues (for
    example Phase H and the Phase H2 retry) legitimately run side by
    side, and a global lock would stop the second one.
    """
    return ROOT / "logs" / f"{queue_path.name}.lock"


def acquire_queue_lock(queue_path: Path):
    """Take an exclusive advisory lock on ``queue_path``.

    Without it, two drivers can end up running the SAME queue file at the
    same time, and each of them thinks it owns the queue.  That happened
    on 2026-10-30: the same ``queue_phaseH.txt`` was launched twice, so
    two independent drivers each launched ``haarpar_condition_s0`` - the
    same run name, the same run directory, the same GPU - and the second
    launch collided with the first.  The result was two training
    processes writing to one ``results.csv`` and one checkpoint
    directory, which corrupts the run registry silently: the CSV ends up
    with duplicated epoch rows and the final checkpoint is whichever
    process wrote last.

    The lock is advisory but it is enforced here by an exclusive
    ``flock``.  It is held for the whole life of the driver and released
    when the driver exits - including on an exception - because the file
    descriptor is closed when the process ends.
    """
    import fcntl

    path = _lock_path(queue_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        print(f"[queue] another driver already holds the lock on "
              f"{path.name}; refusing to start a second driver on the same "
              f"queue file.", flush=True)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f"pid={os.getpid()}\nqueue={queue_path}\n"
                 f"started={time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    return fd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    queue_path = Path(args.queue)

    jobs = read_queue(queue_path)
    pending = [(v, s, g, e, p) for v, s, g, e, p in jobs
               if not is_done(v, s, e, p)]
    # A job whose training process is ALREADY ALIVE is not re-launched.
    #
    # The queue driver is restartable - it can be stopped and started
    # again, and the runs it started keep going as orphans when it is
    # stopped.  Without this check, restarting the driver would see those
    # runs as "not done" and launch a SECOND training process for the same
    # run name, on the same GPU, writing to the same results.csv and the
    # same weights directory.  Two processes writing one results.csv
    # produces a CSV with duplicated epoch rows and a checkpoint that is
    # whichever process wrote last - the silent registry corruption this
    # module's own docstring describes happening on 2026-10-30.
    #
    # The live runs are excluded from the pending list, so they are
    # neither re-launched nor deleted by ``clean_stale``.
    already_running = [(v, s, g, e, p) for v, s, g, e, p in pending
                       if is_active(v, s)]
    if already_running:
        pending = [j for j in pending if not is_active(j[0], j[1])]
        for v, s, g, _e, _p in already_running:
            print(f"[queue] {job_name(v, s)} is already running; not relaunching",
                  flush=True)
    print(f"[queue] {len(jobs)} jobs, {len(jobs) - len(pending)} already done, "
          f"{len(pending)} to run")
    for v, s, g, e, p in pending:
        extra = f" epochs={e}" if e else ""
        if p is not None:
            extra += f" patience={p}"
        print(f"    {job_name(v, s):<28} seed={s} gpu={g}{extra}")

    if args.dry_run:
        return 0

    # Only ONE driver may own a given queue file at a time.
    lock_fd = acquire_queue_lock(queue_path)
    if lock_fd is None:
        return 6

    # Move the run directories onto a larger filesystem if one was requested.
    setup_offload()

    # Archive the 100-epoch AI-TOD records before anything is retrained.
    # A run that has FINISHED cannot be continued (Ultralytics strips the
    # optimizer from last.pt at the end of training), so the directory is
    # removed and the run retrained.  The old record is kept.
    #
    # The list of runs to archive is passed explicitly: ``archive()``
    # takes the names as an argument, and calling it with none raised
    # TypeError, which aborted EVERY queue before a single job was
    # launched.  That is how Phase B2 failed on 2026-10-26 with
    # "archive() missing 1 required positional argument: 'names'".
    archive_aitod_100ep(list(AITOD_RUNS))

    # Archive the Step 2 (Phase J) arms the same way.
    #
    # The AI-TOD archive above only accepts a run that reached its FULL
    # epoch budget, so it refuses every early-stopped run - which is
    # exactly the set the J2 queue retrains.  Without this the curves and
    # the measured numbers of those runs would be deleted with the
    # directories, and the decision to retrain them would leave no record
    # of what they had measured.
    #
    # The archive is idempotent: it copies with ``shutil.copy2`` and
    # overwrites its own copies, so running it on every queue start is
    # safe.  It is a DIFFERENT directory from the AI-TOD one, so the two
    # cannot collide.
    if PHASEJ_NAMES:
        try:
            archive_phasej_pre_j2()
        except Exception as e:  # never let the archive abort a queue
            print(f"[queue] WARNING: the Phase J archive failed ({e!r}); "
                  f"continuing.", flush=True)

    # Discard partial runs left behind by a crash so they are retried cleanly.
    for v, s, _, e, p in pending:
        clean_stale(v, s, e, p)

    # The GPUs the driver will try to place jobs on.
    #
    # It is the union of the GPUs named in the queue AND every GPU on the
    # machine, because a job whose GPU column is ``-1`` means "any GPU
    # that is free".  If the driver only ever looked at the GPUs named
    # in the queue, a queue of ``-1`` jobs would have no GPUs to place
    # them on at all and would sit there forever.
    #
    # A queue that names its GPUs explicitly still prefers them: the scan
    # below takes the FIRST job that fits the GPU being filled, and the
    # queue is written in the intended order.
    gpus = _available_gpus()
    # A card the operator has excluded is excluded even when a queue names
    # it explicitly: the promise is that the card is left alone, not that
    # the queue merely prefers it.  Such a job simply waits for another
    # card.
    avoid = _avoided_gpus()
    named = sorted({g for _, _, g, _, _ in pending if g >= 0} - avoid)
    if named:
        # Keep the named GPUs first so that a queue that pins a job to a
        # specific card still gets it, and append the rest so that a
        # blocked card does not strand the whole queue.
        gpus = named + [g for g in gpus if g not in named]
    running: dict[int, tuple[tuple, subprocess.Popen]] = {}
    # When each job was launched.  The stall detector uses this as a floor
    # on its clock, so a RESUMED run - which inherits an old results.csv
    # whose mtime is from the interruption - is not judged stalled before it
    # has finished even its first epoch.
    launched_at: dict[int, float] = {}
    queue = list(pending)
    # Every job that finished with a non-zero exit code.  The queue used to
    # print "FAIL(-9)" into the log and then exit 0, so a phase that had
    # lost half its runs looked exactly like a phase that had finished and
    # the phase runner moved on to the next one.  The lost runs were never
    # retrained, and the gap only surfaced much later in the results table.
    failed: list[str] = []

    while queue or running:
        # The driver is checked once per pass, and a failure is fatal.  A
        # wedged driver would otherwise hang the first nvidia-smi call and
        # leave the pipeline silent and stuck.
        if not gpu_driver_healthy():
            print("[queue] the NVIDIA driver is not responding; stopping the queue.",
                  flush=True)
            print("[queue] A wedged driver cannot be recovered from userspace "
                  "(the stuck kernel threads are in uninterruptible sleep); "
                  "the machine needs a reboot.", flush=True)
            for (variant, seed, g, _e, _p), proc in running.values():
                proc.terminate()
            return 4
        for gpu in list(running):
            (variant, seed, g, epochs, patience), proc = running[gpu]
            if proc.poll() is not None:
                running.pop(gpu)
                launched_at.pop(gpu, None)
                ok = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
                print(f"[queue] finished {job_name(variant, seed)} on gpu {g}: {ok}",
                      flush=True)
                if proc.returncode != 0:
                    failed.append(job_name(variant, seed))
            elif job_is_stalled(variant, seed, STALL_MINUTES, launched_at.get(gpu)):
                # The process is alive but has stopped producing results.
                # Waiting for it would block the whole queue on a job that
                # will never finish, so it is killed and reported.
                print(f"[queue] STALLED {job_name(variant, seed)} on gpu {g}: "
                      f"no results.csv update for {STALL_MINUTES} min; "
                      f"killing it.", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                running.pop(gpu)
                print(f"[queue] finished {job_name(variant, seed)} on gpu {g}: "
                      f"FAIL(stalled)", flush=True)
                failed.append(job_name(variant, seed))
        for gpu in gpus:
            if gpu in running:
                continue
            # Find the FIRST job in the queue that wants THIS gpu.
            #
            # The old code only ever looked at the HEAD of the queue: it
            # popped the first job, and if that job wanted a different gpu
            # it put it back at the front and moved on to the next gpu.
            # So a free gpu could never be given a job that was waiting
            # further down the queue.
            #
            # That is head-of-line blocking, and it left GPU 1 IDLE for
            # hours during Phase D3: the queue was
            # [haar_noneaitod_s0(gpu0), haar_noneaitod_s1(gpu1), ...], GPU 0
            # was busy with p2aitod_s0, and GPU 1 - completely free -
            # kept requeueing haar_noneaitod_s0 at the front and waiting
            # for GPU 0 to free up.  A third of the machine was idle while
            # the queue reported itself busy.
            #
            # So the queue is now SCANNED for a job that fits this gpu.
            #
            # A job that names a GPU gets THAT gpu when it is free.  A job
            # whose GPU column is ``-1`` goes on any GPU.
            idx = None
            for i, job in enumerate(queue):
                variant, seed, job_gpu, epochs, patience = job
                use = gpu if job_gpu < 0 else job_gpu
                if use == gpu:
                    idx = i
                    break
            if idx is None:
                # No job in the queue wants this gpu.
                continue
            variant, seed, job_gpu, epochs, patience = queue.pop(idx)
            if gpu_is_busy(gpu):
                # Another process owns this card (an external training, or a
                # leftover from the previous phase).  Two trainings on one
                # 24 GB card is what killed the first Phase D attempt with
                # CUDA OOM, so wait instead of launching.
                queue.insert(idx, (variant, seed, job_gpu, epochs, patience))
                time.sleep(10)
                continue
            # The named GPU is free, so this job goes here.
            running[gpu] = ((variant, seed, gpu, epochs, patience),
                           launch(variant, seed, gpu, epochs, patience))
            launched_at[gpu] = time.time()
        # RELOCATION: a job whose named GPU is blocked by another user's
        # process is moved to a GPU that IS free, if one exists.
        #
        # The named GPU was a SCHEDULING HINT, not a requirement - the
        # queue file was written to balance the load, and a run does not
        # care which card it trains on.  Without this, a single unrelated
        # job holding 2.5 GB on one card strands every job that was
        # assigned to it: the queue waits for a card that will not free
        # up for hours, and the rest of the machine's capacity goes
        # unused.
        #
        # This matters in practice because the machine is shared: on
        # 2026-10-31 another user's training job was holding GPU 1, and
        # four of the seven Step 1 jobs were pinned to it.
        #
        # The relocation is only allowed when the job has NOT started -
        # a running job is never moved, because moving it would mean
        # killing it and restarting it from a checkpoint.
        blocked = [j for j in queue if j[2] >= 0
                   and (j[2] in avoid or gpu_is_busy(j[2]))]
        free = [g for g in gpus if g not in running and not gpu_is_busy(g)]
        if blocked and free:
            for job in list(blocked):
                if not free:
                    break
                variant, seed, job_gpu, epochs, patience = job
                target = free.pop(0)
                print(f"[queue] relocating {job_name(variant, seed)} from "
                      f"gpu {job_gpu} (blocked, or excluded by "
                      f"OFSW_AVOID_GPUS) to gpu {target}", flush=True)
                queue.remove(job)
                queue.append((variant, seed, target, epochs, patience))
        time.sleep(5)

    if failed:
        print(f"[queue] {len(failed)} job(s) FAILED: {', '.join(failed)}",
              flush=True)
        print("[queue] the queue did NOT complete; the failed runs are still "
              "pending and will be retried when the queue is next started.",
              flush=True)
        return 5
    print("[queue] all jobs finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
