#!/usr/bin/env bash
# Build OpenVINO (CPU + GPU plugins, benchmark_app) together with the runtime extension
# (src/extension -> libopenvino_runtime_extension.so) and the OpenVINO Python API (installed to <install>/python, which
# setupvars.sh adds to PYTHONPATH: genai-cli and the openvino_genai Python package import openvino).
#
# Env overrides:
#   OV_SRC_DIR   OpenVINO source dir        (default: <this dir>/openvino)
#   BUILD_DIR    build dir                  (default: $OV_SRC_DIR/build)
#   INSTALL_DIR  install prefix             (default: <this dir>/install)
#   BUILD_TYPE   CMake build type           (default: Release)
#   JOBS         parallel jobs              (default: nproc)
#   PYTHON_EXE   python for the Python API  (default: python3; build_genai.sh and convert_flashvsr.sh must use the same)
#   TARGETS      space separated targets    (default: see below)
#   CMAKE_EXTRA  extra cmake configure args (default: switches the unused frontends off)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_SRC_DIR="${OV_SRC_DIR:-$ROOT/openvino}"
BUILD_DIR="${BUILD_DIR:-$OV_SRC_DIR/build}"
INSTALL_DIR="${INSTALL_DIR:-$ROOT/install}"
PYTHON_EXE="${PYTHON_EXE:-python3}"
PY_VERSION="$("$PYTHON_EXE" -c 'import sys; print(f"python{sys.version_info[0]}.{sys.version_info[1]}")')"
INSTALL_COMPONENTS="${INSTALL_COMPONENTS:-core core_dev core_c cpu gpu ir tbb tbb_dev setupvars licensing runtime_extension pyopenvino_$PY_VERSION}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="${JOBS:-$(nproc)}"
TARGETS="${TARGETS:-openvino_runtime_extension openvino_c benchmark_app openvino_intel_cpu_plugin openvino_intel_gpu_plugin openvino_ir_frontend pyopenvino}"

# Unused frontends are not built, so keep them out of the exported targets (the package must be self-consistent for genai).
FRONTEND_OFF="-DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF -DENABLE_OV_TF_FRONTEND=OFF -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_GGUF_FRONTEND=OFF"

echo "[build] src=$OV_SRC_DIR build=$BUILD_DIR type=$BUILD_TYPE jobs=$JOBS"
echo "[build] targets: $TARGETS"

# shellcheck disable=SC2086
cmake -S "$OV_SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DENABLE_OV_RUNTIME_EXTENSION=ON \
    -DENABLE_INTEL_GPU=ON \
    -DENABLE_INTEL_CPU=ON \
    -DENABLE_SAMPLES=ON \
    -DENABLE_PYTHON=ON \
    -DENABLE_WHEEL=OFF \
    -DPython3_EXECUTABLE="$(command -v "$PYTHON_EXE")" \
    ${CMAKE_EXTRA:-$FRONTEND_OFF}

# shellcheck disable=SC2086
cmake --build "$BUILD_DIR" --target $TARGETS -j "$JOBS"
echo "[install] prefix=$INSTALL_DIR"
# Install only the components of the targets built above (a plain 'cmake --install' would also try
# to install frontends/plugins that were not built, e.g. gguf). runtime_extension is EXCLUDE_FROM_ALL.
for comp in $INSTALL_COMPONENTS; do
    echo "[install] component: $comp"
    cmake --install "$BUILD_DIR" --prefix "$INSTALL_DIR" --component "$comp"
done
# benchmark_app: install only this sample (the samples_bin component would also require all other samples to be built).
echo "[install] benchmark_app"
cmake -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" -DCMAKE_INSTALL_COMPONENT=samples_bin \
    -P "$BUILD_DIR/samples/cpp/benchmark_app/cmake_install.cmake" > /dev/null

echo "[install] done. Installed files of interest:"
find "$INSTALL_DIR" \( -name 'benchmark_app' -o -name 'libopenvino_runtime_extension.so' \
    -o -name 'libopenvino.so.*' -o -name 'libopenvino_intel_gpu_plugin.so' -o -name 'plugins.xml' \) | sort
ls -l "$INSTALL_DIR/samples_bin/benchmark_app" "$INSTALL_DIR/runtime/lib/intel64/openvino_extensions/libopenvino_runtime_extension.so"
