#!/usr/bin/env bash
# Build OpenVINO GenAI (host layer + extension) against the OpenVINO install package made by 1_build_openvino.sh.
# The package must contain the dev component (headers + runtime/cmake); 1_build_openvino.sh installs it.
#
# Env overrides:
#   OV_INSTALL_DIR  OpenVINO install package  (default: <this dir>/install)
#   GENAI_SRC_DIR   genai source dir          (default: <this dir>/openvino.genai)
#   BUILD_DIR       build dir                 (default: <this dir>/build_genai)
#   OV_SOURCE_DIR   OpenVINO source tree (dev headers of the extension model converter) (default: <this dir>/openvino)
#   BUILD_TYPE      CMake build type          (default: Release)
#   JOBS            parallel jobs             (default: nproc)
#   WITH_PYTHON     1: also build the Python module          (default: 1)
#   WITH_TESTS      1: also build the extension tests        (default: 1)
#   PYTHON_EXE      python used for the Python module        (default: python3)
#   CMAKE_EXTRA     extra cmake configure args
#
# Outputs (in $BUILD_DIR/openvino_genai): libopenvino_genai.so, libopenvino_tokenizers.so,
# libopenvino_genai_extension.so, py_openvino_genai*.so. Needs network access for FetchContent dependencies.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_INSTALL_DIR="${OV_INSTALL_DIR:-$ROOT/install}"
GENAI_SRC_DIR="${GENAI_SRC_DIR:-$ROOT/openvino.genai}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_genai}"
OV_SOURCE_DIR="${OV_SOURCE_DIR:-$ROOT/openvino}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="${JOBS:-$(nproc)}"
WITH_PYTHON="${WITH_PYTHON:-1}"
WITH_TESTS="${WITH_TESTS:-1}"
PYTHON_EXE="${PYTHON_EXE:-python3}"

OV_CMAKE_DIR="$OV_INSTALL_DIR/runtime/cmake"
if [[ ! -f "$OV_CMAKE_DIR/OpenVINOConfig.cmake" ]]; then
    echo "[error] $OV_CMAKE_DIR/OpenVINOConfig.cmake not found: run 1_build_openvino.sh (installs the core_dev component)" >&2
    exit 1
fi
if [[ ! -f "$OV_INSTALL_DIR/runtime/lib/intel64/openvino_extensions/libopenvino_runtime_extension.so" ]]; then
    echo "[warn] libopenvino_runtime_extension.so is missing in the install package; FlashVSR on GPU needs it" >&2
fi

if [[ ! -f "$GENAI_SRC_DIR/thirdparty/openvino_tokenizers/CMakeLists.txt" ]]; then
    echo "[submodule] init openvino_tokenizers"
    git -C "$GENAI_SRC_DIR" submodule update --init thirdparty/openvino_tokenizers
fi

PY_FLAG=OFF
[[ "$WITH_PYTHON" == "1" ]] && PY_FLAG=ON

echo "[configure] src=$GENAI_SRC_DIR build=$BUILD_DIR ov=$OV_INSTALL_DIR type=$BUILD_TYPE python=$PY_FLAG"
# shellcheck disable=SC2086
cmake -S "$GENAI_SRC_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DOpenVINO_DIR="$OV_CMAKE_DIR" \
    -DENABLE_GENAI_EXTENSION=ON \
    -DGENAI_EXT_OV_SOURCE_DIR="$OV_SOURCE_DIR" \
    -DENABLE_PYTHON="$PY_FLAG" \
    -DPython3_EXECUTABLE="$(command -v "$PYTHON_EXE")" \
    -DENABLE_SAMPLES=OFF -DENABLE_TESTS=OFF -DENABLE_TOOLS=OFF \
    -DENABLE_XGRAMMAR=OFF -DENABLE_GGUF=OFF \
    ${CMAKE_EXTRA:-}

# 'all' also builds the C API, which needs libopenvino_c (not part of the package): build explicit targets.
TARGETS="openvino_genai openvino_genai_extension"
[[ "$WITH_PYTHON" == "1" ]] && TARGETS="$TARGETS py_openvino_genai"
if [[ "$WITH_TESTS" == "1" ]]; then
    TARGETS="$TARGETS ov_genai_host_ext_tests ov_genai_host_ext_conflict_tests ov_genai_ext_tests ov_genai_flashvsr_runtime_tests ov_genai_capability_tests"
    if grep -q "^GENAI_EXT_WITH_CONVERTER:BOOL=ON" "$BUILD_DIR/CMakeCache.txt"; then
        TARGETS="$TARGETS ov_genai_torch_pickle_loader_tests"
    fi
    TARGETS="$TARGETS mock_ok mock_ok2 mock_bad_spi mock_bad_abi mock_dup_task mock_no_entry"
    TARGETS="$TARGETS mock_probe_all mock_dual mock_ov_fail mock_ov_only mock_exporter mock_exporter_dup"
fi

echo "[build] targets: $TARGETS"
# shellcheck disable=SC2086
cmake --build "$BUILD_DIR" --target $TARGETS -j "$JOBS"

if [[ "$WITH_TESTS" == "1" ]]; then
    echo "[test] ctest in $BUILD_DIR/src/extension"
    (
        set +u
        # shellcheck disable=SC1091
        source "$OV_INSTALL_DIR/setupvars.sh"
        set -u
        export LD_LIBRARY_PATH="$BUILD_DIR/openvino_genai:${LD_LIBRARY_PATH:-}"
        ctest --test-dir "$BUILD_DIR/src/extension" --output-on-failure
    )
fi
echo "[done] outputs in $BUILD_DIR/openvino_genai:"
ls -1 "$BUILD_DIR/openvino_genai/"*.so 2>/dev/null | sed 's/^/  /'
