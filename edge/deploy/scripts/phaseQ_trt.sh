#!/usr/bin/env bash
# Phase Q - the TensorRT latency of the MATCHED-COST arms.
#
# The cost claim of the method is a deployment claim ("1280-px accuracy at
# ~33 GFLOPs"), so the matched-cost controls have to be measured the SAME
# way the method is: TensorRT fp16 on the RTX 3090, in an interleaved
# round-robin so every model sees the same thermal state.
#
# The engine build is slow (minutes per model) and the engine is pinned to
# this exact GPU and TensorRT version, so the engines are built here and not
# copied around.
#
# The TensorRT stack lives in ~/.ofsw/trtvenv (TensorRT 10.3.0), NOT in the
# training environment - the training env has no tensorrt wheel.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"          # edge/deploy

# ------------------------------------------------------------------ #
# THE PROJECT ROOT MUST BE FOUND, NOT ASSUMED.
#
# This script used to compute ``PROJECT`` as ``dirname(dirname(HERE))``,
# which is ``.../edge`` - ONE LEVEL TOO HIGH.  The checkpoints were then
# looked for under ``edge/runs/<name>/weights/best.pt`` and every arm was
# SKIPped, nine times over, in logs/chain_phaseQ.log.  The comment above
# said "the project root" and the arithmetic did not deliver it.
#
# The project root is the directory that holds the REAL ``ofsw`` package.
# It is found by walking up, because the layout is not fixed: the
# repository is ``<root>/edge/deploy/scripts`` but a transfer pack is
# ``<root>/scripts``.  Walking up also means a stale copy of the package
# (which used to sit in ``edge/deploy/ofsw``) can never be mistaken for
# the real one - the real one is the one that has ``flops.py`` and
# ``eval_testdev.py`` in it.
# ------------------------------------------------------------------ #
PROJECT=""
for _d in "$HERE" "$ROOT" "$(dirname "$ROOT")" "$(dirname "$(dirname "$ROOT")")"; do
    if [ -f "$_d/ofsw/paths.py" ] && [ -f "$_d/ofsw/eval_testdev.py" ]; then
        PROJECT="$_d"
        break
    fi
done
if [ -z "$PROJECT" ]; then
    echo "[phaseQ-trt] FATAL: could not find the project root (the"
    echo "[phaseQ-trt]        directory holding the real ofsw package)"
    echo "[phaseQ-trt]        starting from $HERE"
    exit 1
fi
cd "$PROJECT"

# ------------------------------------------------------------------ #
# THE RUN REGISTRY MUST BE RESOLVED, NOT ASSUMED.
#
# The registry path is a DECISION, not a constant: ``ofsw.paths`` can
# offload it to a NAS, and it repairs a stale symlink.  So it is resolved
# through ``ofsw.paths.resolve_runs_dir()`` - the single source of truth
# that every other tool in this project uses - and the result is
# VERIFIED before any work starts.
#
# And it must FAIL LOUDLY.  The old behaviour was to skip every missing
# arm and then report "no engines to measure", which is a sentence that
# looks like a measurement result but is actually a total failure.  A
# missing checkpoint now aborts the script.
# ------------------------------------------------------------------ #
RUNS_DIR="$(PYTHONPATH="$PROJECT:/home/chandan/.ofsw/pylibs:${PYTHONPATH:-}" \
            python3 -c "
import sys
sys.path.insert(0, '$PROJECT')
from ofsw.paths import resolve_runs_dir
print(resolve_runs_dir(verbose=False))
")" || {
    echo "[phaseQ-trt] FATAL: the run registry could not be resolved."
    exit 1
}

if [ -z "$RUNS_DIR" ] || [ ! -d "$RUNS_DIR" ]; then
    echo "[phaseQ-trt] FATAL: the run registry could not be resolved."
    echo "[phaseQ-trt]        PROJECT=$PROJECT"
    echo "[phaseQ-trt]        resolved='$RUNS_DIR'"
    exit 1
fi

echo "[phaseQ-trt] project root : $PROJECT"
echo "[phaseQ-trt] run registry : $RUNS_DIR"

TRT_PY=/home/chandan/.ofsw/trtvenv/bin/python3
MODELS="$ROOT/models"
OUT="$ROOT/logs/phaseQ_trt.json"

if [ ! -x "$TRT_PY" ]; then
    echo "[phaseQ-trt] the TensorRT python is missing: $TRT_PY"
    exit 1
fi

export PYTHONPATH="$PROJECT:/home/chandan/.ofsw/pylibs:${PYTHONPATH:-}"

# The four models of phaseQ_plan.md section 5.  Each is trained at its own
# size, and the exported ONNX is exported at that size too.
#
#     p2_haarstem_1280_s0   1280 px   the method
#     stock_736_s0          736 px   the matched stock control
#     p2_672_s0             672 px   the matched p2 control
#     stock_800_s0          800 px   the measured point above the method
#
# The seed-0 checkpoints are the ones used, because a latency number is a
# property of the GRAPH, not of the seed: the seeds change the weights, not
# the shapes or the kernels.  The accuracy comes from the shared evaluator's
# five-seed means, not from these checkpoints.
MODELS_Q="p2_haarstem_1280_s0 stock_736_s0 p2_672_s0 stock_800_s0"

# Every arm must have its checkpoint, or the bench does not run at all.
#
# The old script SKIPped the missing ones and continued, which produced
# "no engines to measure" - a line that reads like a measurement but is
# actually a total failure.  It hid this bug for nine cycles of the
# chain.  A missing checkpoint is now a hard error.
MISSING=0
for NAME in $MODELS_Q; do
    if [ ! -f "$RUNS_DIR/$NAME/weights/best.pt" ]; then
        echo "[phaseQ-trt] FATAL: no checkpoint at $RUNS_DIR/$NAME/weights/best.pt"
        MISSING=1
    fi
done
if [ "$MISSING" -ne 0 ]; then
    echo "[phaseQ-trt] the registry resolved to '$RUNS_DIR', which does not"
    echo "[phaseQ-trt] hold the matched arms' checkpoints.  Refusing to"
    echo "[phaseQ-trt] report 'no engines to measure' for that."
    exit 1
fi

for NAME in $MODELS_Q; do
    CKPT="$RUNS_DIR/$NAME/weights/best.pt"
    ONNX="$MODELS/$NAME.onnx"
    if [ -f "$MODELS/${NAME}_fp16.engine" ]; then
        echo "[phaseQ-trt] $NAME: engine already built"
        continue
    fi
    # The image size comes from the run's own manifest, so the exported
    # graph is built at the size the model was TRAINED at - a 736-px model
    # exported at 640 px is a different operating point.
    SIZE=$(python3 -c "
import json
print(json.load(open('$RUNS_DIR/$NAME/manifest.json'))['imgsz'])
" 2>/dev/null || echo 640)
    echo "[phaseQ-trt] exporting $NAME at ${SIZE}px"
    python3 "$ROOT/scripts/export_onnx.py" --ckpt "$CKPT" --out "$ONNX" \
        --imgsz "$SIZE" --mode plain 2>&1 | tail -3
    echo "[phaseQ-trt] building the fp16 engine for $NAME"
    "$TRT_PY" "$ROOT/scripts/build_trt.py" --onnx "$ONNX" --fp16 \
        --out "$MODELS/${NAME}_fp16.engine" --imgsz "$SIZE" 2>&1 | tail -3
done

# ---------------------------------------------------------------- the bench
ENGINES=()
for NAME in $MODELS_Q; do
    if [ -f "$MODELS/${NAME}_fp16.engine" ]; then
        ENGINES+=("$MODELS/${NAME}_fp16.engine")
    fi
done

if [ ${#ENGINES[@]} -eq 0 ]; then
    echo "[phaseQ-trt] no engines to measure"
    exit 1
fi

echo "[phaseQ-trt] measuring ${#ENGINES[@]} engines, interleaved"
"$TRT_PY" "$ROOT/scripts/phaseQ_trt.py" --engines "${ENGINES[@]}" \
    --repeats "${REPEATS:-200}" --warmup "${WARMUP:-30}" --out "$OUT" 2>&1 | tail -20