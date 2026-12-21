#!/usr/bin/env bash
# Build the TensorRT engines from the exported ONNX models.
#
# Run this on the machine that will run the engines:
#
#     bash scripts/20_build_trt.sh
#
# Two engines are built per model:
#   * fp32 - the reference, matching the server-side numbers exactly.
#   * fp16 - the deployment profile.
#
# The engine build is slow (minutes per model) and it pins the engine
# to this exact GPU and TensorRT version, so the engines are built on
# the device that runs them and are not copied around.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

# shellcheck disable=SC1091
[ -d "$ROOT/.venv" ] && source "$ROOT/.venv/bin/activate"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODELS="$ROOT/models"

# The engine is built on the device, so the python that builds it must
# be able to import tensorrt.  The JetPack system python can; a venv
# usually needs the system site-packages (see the note below).
if ! python3 -c "import tensorrt" 2>/dev/null; then
    echo "WARNING: tensorrt is not importable in this python."
    echo "  It ships with JetPack as a system package, not on PyPI."
    echo "  Fixes, in order of preference:"
    echo
    echo "    1. Use the SYSTEM python (it has TensorRT):"
    echo "         /usr/bin/python3 $HERE/build_trt.py --onnx ..."
    echo
    echo "    2. Or recreate the venv with the system site-packages:"
    echo "         rm -rf $ROOT/.venv"
    echo "         python3 -m venv --system-site-packages $ROOT/.venv"
    echo
    echo "    3. Or install it into the venv:"
    echo "         pip install nvidia-tensorrt --no-deps"
    echo
    exit 1
fi

python3 - <<'PY'
import tensorrt as trt
print(f"TensorRT {trt.__version__}")
PY

shopt -s nullglob
ONNXES=("$MODELS"/*.onnx)
shopt -u nullglob

if [ ${#ONNXES[@]} -eq 0 ]; then
    echo "no .onnx models in $MODELS"
    echo "The ONNX files are exported on the SERVER (they are already"
    echo "in models/ if you copied the whole folder)."
    echo "If they are missing, re-run scripts/export_onnx.py there."
    exit 1
fi

echo "building engines for ${#ONNXES[@]} model(s)"
echo

FAILED=0
for ONNX in "${ONNXES[@]}"; do
    NAME="$(basename "$ONNX" .onnx)"

    # The fp16 engine is built FIRST, because it is the deployment
    # engine - the one the latency claim is about - and the build is
    # the long pole on a slow machine.
    echo "=== $NAME (fp16 - the deployment engine) ==="
    if python3 "$HERE/build_trt.py" --onnx "$ONNX" --fp16 \
            --out "$MODELS/${NAME}_fp16.engine"; then
        echo "  -> OK"
    else
        echo "  -> FAILED"
        FAILED=$((FAILED + 1))
    fi
    echo

    # The fp32 engine is the REFERENCE: it is the one whose accuracy
    # matches the server-side numbers exactly, so it is what the
    # accuracy comparison has to use.
    #
    # It is built SECOND and is optional, because the engine build takes
    # several minutes per engine and there are two per model.  If the run
    # is interrupted, the fp16 engines are the ones that already exist
    # and are the ones the deployment claim needs, so building fp32
    # first would mean an interrupted run produces nothing usable.
    #
    # Pass BUILD_FP32=1 to build both.
    if [ "${BUILD_FP32:-0}" = "1" ]; then
        echo "=== $NAME (fp32 - the accuracy reference) ==="
        if python3 "$HERE/build_trt.py" --onnx "$ONNX" \
                --out "$MODELS/${NAME}_fp32.engine"; then
            echo "  -> OK"
        else
            echo "  -> FAILED"
            FAILED=$((FAILED + 1))
        fi
        echo
    else
        echo "=== $NAME (fp32) ==="
        echo "  skipped - pass BUILD_FP32=1 to build it"
        echo "  (it is only needed for the fp32 accuracy reference)"
        echo
    fi
done

echo "=============================================="
echo " engines built.  Next:  bash scripts/30_bench.sh"
echo "=============================================="
exit "$FAILED"
