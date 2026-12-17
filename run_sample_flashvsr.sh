#!/usr/bin/env bash
# Run FlashVSR through OpenVINO GenAI's GenericPipeline: OpenVINO runtime extension + GenAI extension + GenAI host.
# Needs: 1_build_openvino.sh (OpenVINO install package) and build_genai.sh (GenAI + extension), numpy, opencv-python
# (input is decoded and output is written as MJPG/AVI with OpenCV).
#
# Env overrides:
#   FLASHVSR_IR_DIR  directory with dit/lq_proj_in/tc_decoder xml+bin, config.json, tcdecoder_layers.json, rope_freqs.f32.safetensors
#   INPUT_VIDEO      low resolution input video
#   OUTPUT_VIDEO     output avi (MJPG)          (default: <this dir>/output/flashvsr.avi)
#   DEVICE           GPU | CPU                  (default: GPU)
#   MAX_FRAMES       frames read from the input (default: 121, 0 = all)
#   SEED             seed                       (default: 0)
#   PIPELINE_CONFIG  yaml variant in models_path, e.g. pipeline_1080p.yaml (default: pipeline.yaml)
#   NO_STREAM        1: return the whole video instead of streaming chunks (default: 0)
#   OUT_W / OUT_H    output resolution in pixels, multiples of 128 (e.g. 1280x768 = 720p, 1920x1152 = 1080p);
#                    only yamls that declare out_w/out_h, e.g. pipeline.yaml (default: 1280x768 = 720p; 0 = the yaml's default, 1920x1152)
#   ITERATIONS       number of generate() calls, each timed; output is saved from the first (default: 1)
#   OV_INSTALL_DIR / BUILD_DIR / PYTHON_EXE      as in build_genai.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_INSTALL_DIR="${OV_INSTALL_DIR:-$ROOT/install}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_genai}"
PYTHON_EXE="${PYTHON_EXE:-python3}"

# ---- 1. source OpenVINO ----
set +u
# shellcheck disable=SC1091
source "$OV_INSTALL_DIR/setupvars.sh"
set -u
OV_EXT="$OV_INSTALL_DIR/runtime/lib/intel64/openvino_extensions/libopenvino_runtime_extension.so"

# ---- 2. source GenAI ----
PY_DIR="$BUILD_DIR/openvino_genai"
GENAI_EXT="$PY_DIR/libopenvino_genai_extension.so"
export LD_LIBRARY_PATH="$PY_DIR:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PY_DIR:${PYTHONPATH:-}"

# ---- 3. prepare FlashVSR arguments ----
MX_DIR=/home/xiping/mygithub/modular_genai/openvino.pipeline.mx
FLASHVSR_IR_DIR="${FLASHVSR_IR_DIR:-$MX_DIR/tests/test_models/flashvsr_v1_1_tiny_ir}"
INPUT_VIDEO="${INPUT_VIDEO:-$MX_DIR/tests/test_data/sr_test_video/480p-32s-monkey.mp4}"
OUTPUT_VIDEO="${OUTPUT_VIDEO:-$ROOT/output/flashvsr_monkey.avi}"
DEVICE="${DEVICE:-GPU}"
MAX_FRAMES="${MAX_FRAMES:-121}"
SEED="${SEED:-0}"
PIPELINE_CONFIG="${PIPELINE_CONFIG:-pipeline.yaml}"
NO_STREAM="${NO_STREAM:-0}"
OUT_W="${OUT_W:-1280}"
OUT_H="${OUT_H:-768}"
ITERATIONS="${ITERATIONS:-1}"

GENAI_SRC="$ROOT/openvino.genai"
SAMPLE="$GENAI_SRC/src/extension/samples/python/generic_pipeline.py"
TEMPLATES="$GENAI_SRC/src/extension/src/families/flashvsr/pipeline_templates"

# models_path = IR directory + pipeline*.yaml; if the IR dir has no $PIPELINE_CONFIG, assemble one under output/
# (stale pipeline*.yaml from an earlier run are removed first).
MODELS_PATH="$FLASHVSR_IR_DIR"
if [[ ! -f "$MODELS_PATH/$PIPELINE_CONFIG" ]]; then
    MODELS_PATH="$ROOT/output/model_flashvsr"
    mkdir -p "$MODELS_PATH"
    for f in "$FLASHVSR_IR_DIR"/*; do ln -sfn "$f" "$MODELS_PATH/"; done
    rm -f "$MODELS_PATH"/pipeline*.yaml
    cp "$TEMPLATES"/pipeline*.yaml "$MODELS_PATH/"
fi

mkdir -p "$(dirname "$OUTPUT_VIDEO")"
ARGS=(--models-path "$MODELS_PATH" --input "$INPUT_VIDEO" --output "$OUTPUT_VIDEO"
      --ov-extension "$OV_EXT" --genai-extension "$GENAI_EXT"
      --device "$DEVICE" --seed "$SEED" --max-frames "$MAX_FRAMES" --iterations "$ITERATIONS")
ARGS+=(--config "$PIPELINE_CONFIG")
grep -q 'out_w' "$MODELS_PATH/$PIPELINE_CONFIG" && ARGS+=(--out-width "$OUT_W" --out-height "$OUT_H")
[[ "$NO_STREAM" == "1" ]] && ARGS+=(--no-stream)

# ---- 4. run FlashVSR ----
"$PYTHON_EXE" "$SAMPLE" "${ARGS[@]}"
echo "[done] $OUTPUT_VIDEO"
