#!/usr/bin/env bash
# Convert an original FlashVSR v1.1 checkpoint to OpenVINO IR with `genai-cli export --extension ...`: the GenAI extension
# declares the `flashvsr` model type and converts it in this process with its own modeling code. Needs:
# 1_build_openvino.sh and build_genai.sh (the extension must be built with the converter: build_genai.sh passes the
# OpenVINO source tree, see GENAI_EXT_OV_SOURCE_DIR in cmake/converter.cmake). Takes about a minute.
#
# The Python packages of the builds are used: `openvino` (install/python, set in PYTHONPATH by setupvars.sh) and
# `openvino_genai` (build_genai/openvino_genai, with its genai-cli in _cli). With an installed openvino-genai wheel run directly:
#   genai-cli export -m <ckpt> --extension <libopenvino_runtime_extension.so> --extension <libopenvino_genai_extension.so> <out>
#
# Env overrides:
#   FLASHVSR_CKPT_DIR  original FlashVSR-v1.1 directory: config.json (model_type=flashvsr),
#                      diffusion_pytorch_model_streaming_dmd.safetensors, LQ_proj_in.ckpt, TCDecoder.ckpt, posi_prompt.pth
#                      (default: /home/xiping/mygithub/FlashVSR/examples/WanVSR/FlashVSR-v1.1)
#   OUTPUT_DIR         bundle to write; an existing directory is removed first (default: <this dir>/output/model_flashvsr_ir)
#   WEIGHT_FORMAT      fp16 (recommended, default) | fp32 | int8 (compresses the DiT with NNCF, needs the openvino and
#                      nncf Python packages); any other genai-cli weight format is rejected
#   OV_INSTALL_DIR / BUILD_DIR / PYTHON_EXE      as in build_genai.sh
# Any further arguments are passed to genai-cli export, e.g. --task video-super-resolution. Options genai-cli has no
# argument for (attention mode, KV cache precision, ...) are not exposed: the defaults of the extension (those of mx) are used.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_INSTALL_DIR="${OV_INSTALL_DIR:-$ROOT/install}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_genai}"
PYTHON_EXE="${PYTHON_EXE:-python3}"

FLASHVSR_CKPT_DIR="${FLASHVSR_CKPT_DIR:-/home/xiping/mygithub/FlashVSR/examples/WanVSR/FlashVSR-v1.1}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/model_flashvsr_ir}"
WEIGHT_FORMAT="${WEIGHT_FORMAT:-fp16}"

# ---- 1. source OpenVINO and GenAI ----
set +u
# shellcheck disable=SC1091
source "$OV_INSTALL_DIR/setupvars.sh"
set -u
OV_EXT="$OV_INSTALL_DIR/runtime/lib/intel64/openvino_extensions/libopenvino_runtime_extension.so"
PY_DIR="$BUILD_DIR/openvino_genai"
GENAI_EXT="$PY_DIR/libopenvino_genai_extension.so"
export PYTHONPATH="$BUILD_DIR:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PY_DIR:${LD_LIBRARY_PATH:-}"

# ---- 2. check the inputs ----
for f in "$OV_EXT" "$GENAI_EXT"; do
    [[ -f "$f" ]] || { echo "[error] $f not found: run build_genai.sh" >&2; exit 1; }
done
[[ -d "$OV_INSTALL_DIR/python/openvino" ]] || {
    echo "[error] $OV_INSTALL_DIR/python/openvino not found: run 1_build_openvino.sh (builds the OpenVINO Python API)" >&2
    exit 1
}
[[ -f "$FLASHVSR_CKPT_DIR/config.json" ]] || {
    echo "[error] $FLASHVSR_CKPT_DIR/config.json not found: set FLASHVSR_CKPT_DIR to the original FlashVSR-v1.1 directory" >&2
    exit 1
}

# ---- 3. convert ----
# genai-cli refuses a non-empty output directory: overwrite an existing bundle.
if [[ -e "$OUTPUT_DIR" ]]; then
    [[ -n "$OUTPUT_DIR" && "$OUTPUT_DIR" != "/" && "$OUTPUT_DIR" != "$HOME" ]] || { echo "[error] refusing to remove OUTPUT_DIR=$OUTPUT_DIR" >&2; exit 1; }
    echo "[convert] removing existing $OUTPUT_DIR"
    rm -rf -- "$OUTPUT_DIR"
fi
mkdir -p "$(dirname "$OUTPUT_DIR")"
echo "[convert] $FLASHVSR_CKPT_DIR -> $OUTPUT_DIR (weight format $WEIGHT_FORMAT)"
"$PYTHON_EXE" -m openvino_genai._cli export -m "$FLASHVSR_CKPT_DIR" --weight-format "$WEIGHT_FORMAT" \
    --extension "$OV_EXT" --extension "$GENAI_EXT" "$@" "$OUTPUT_DIR"
echo "[done] $OUTPUT_DIR"
