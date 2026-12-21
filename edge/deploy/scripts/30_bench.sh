#!/usr/bin/env bash
# Measure every model on the device and write the Phase G report.
#
# Run this on the machine that has the GPU, after scripts/20_build_trt.sh:
#
#     bash scripts/30_bench.sh
#
# It measures, for every engine in models/:
#   * the fp32 TensorRT engine,
#   * the fp16 TensorRT engine,
# and writes one JSON per measurement plus a combined markdown table.
#
# The engines are run through TensorRT's OWN python API, not through
# ONNX Runtime, because the onnxruntime wheels are not published for
# every CUDA/driver combination and can silently fall back to the CPU -
# which would turn the "TensorRT measurement" into a CPU measurement
# wearing the wrong label.
#
# If a validation image set is present (IMAGES/LABELS), the accuracy is
# measured too, so the report can say what the precision change and the
# device change cost in mAP, not just in milliseconds.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

# shellcheck disable=SC1091
[ -d "$ROOT/.venv" ] && source "$ROOT/.venv/bin/activate"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODELS="$ROOT/models"
LOGS="$ROOT/logs"
mkdir -p "$LOGS"

IMAGES="${IMAGES:-}"
LABELS="${LABELS:-}"
REPEATS="${REPEATS:-200}"
LIMIT="${LIMIT:-0}"

if [ -n "$IMAGES" ]; then
    echo "accuracy set: $IMAGES"
    [ -n "$LABELS" ] && echo "labels:      $LABELS"
    echo
fi

# The engine is built and run by the same python that has TensorRT.
# If the venv cannot see TensorRT, fall back to the system python.
PY="python3"
if ! python3 -c "import tensorrt" 2>/dev/null; then
    if /usr/bin/python3 -c "import tensorrt" 2>/dev/null; then
        PY="/usr/bin/python3"
        echo "using the system python for the engine runs (it has TensorRT)"
        echo
    else
        echo "ERROR: tensorrt is not importable."
        echo "  Use the python that has TensorRT, or install it into the venv."
        exit 1
    fi
fi

run_one() {
    local model="$1" tag="$2"
    local out="$LOGS/$(basename "$model" .engine)_$tag.json"

    local args=(--engine "$model" --bench --repeats "$REPEATS" --out "$out")
    if [ -n "$IMAGES" ] && [ -n "$LABELS" ]; then
        args+=(--images "$IMAGES" --labels "$LABELS")
        [ "$LIMIT" != "0" ] && args+=(--limit "$LIMIT")
    fi

    echo "--- $(basename "$model") [$tag] ---"
    if "$PY" "$ROOT/src/trt_infer.py" "${args[@]}"; then
        echo "  -> $out"
    else
        echo "  -> FAILED"
    fi
    echo
}

shopt -s nullglob
ENGINES=("$MODELS"/*.engine)
shopt -u nullglob

if [ ${#ENGINES[@]} -eq 0 ]; then
    echo "no .engine files in $MODELS - run scripts/20_build_trt.sh first"
    exit 1
fi

for M in "${ENGINES[@]}"; do
    case "$M" in
        *_fp16.engine) run_one "$M" "trt_fp16" ;;
        *)             run_one "$M" "trt_fp32" ;;
    esac
done

# ------------------------------------------------------------------ #
# The INTERLEAVED pass.
#
# WHY IT IS NEEDED
#   The loop above measures the engines one after another, and that is a
#   problem on a GPU with dynamic clocks: the clocks RAMP (the GPU idles
#   at a few hundred MHz and ramps to over 1 GHz), so the first engine
#   measured runs on a cooler, slower GPU than the last one.  A
#   sequential comparison therefore reports a difference that is partly
#   the ramp and partly the engines.
#
#   This is exactly the artefact that made the eager-PyTorch A/B on the
#   server report the WRONG SIGN: a sequential measurement said the
#   plain branch was faster, and the interleaved one said the fused
#   branch was 3.6 % faster.  So the same correction is applied here.
#
#   The interleaved pass runs every engine round-robin - A, B, C, A, B,
#   C, ... - so each engine sees the same distribution of clock states.
#   It is the pass the deployment claim should be read from.
#
#   It is ON by default.  Set INTERLEAVED=0 to skip it (the sequential
#   numbers are still written, and the report says which pass it used).
# ------------------------------------------------------------------ #
INTERLEAVED="${INTERLEAVED:-1}"
if [ "$INTERLEAVED" != "0" ] && [ ${#ENGINES[@]} -gt 1 ]; then
    echo
    echo "=============================================="
    echo " interleaved pass (round-robin, same clock state)"
    echo "=============================================="
    "$PY" "$HERE/bench_interleaved.py" \
        --engines "${ENGINES[@]}" \
        --repeats "$REPEATS" \
        --warmup "${WARMUP:-30}" \
        --out "$LOGS/interleaved.json"
    echo "  -> $LOGS/interleaved.json"
    echo
fi

# ------------------------------------------------------------------ #
echo "building the report"
# The device is named explicitly.  The default is the RTX 3090, which
# is what this script runs on when it is executed on this box - but the
# name is a parameter rather than a hardcoded string, so a measurement
# taken on some other GPU is not labelled as this one.
DEVICE_NAME="${DEVICE_NAME:-RTX 3090}"
"$PY" "$HERE/make_report.py" --logs "$LOGS" --out "$LOGS/phaseG_report.md" \
    --device "$DEVICE_NAME" ${DEVICE_NOTE:+--device-note "$DEVICE_NOTE"}
echo
echo "=============================================="
echo " report: $LOGS/phaseG_report.md"
echo "=============================================="
