#!/usr/bin/env bash
# 1. source the installed OpenVINO
source /home/xiping/mygithub/ov_extension/install/setupvars.sh

# 2. no -extensions needed: ov::Core auto-loads install/runtime/lib/intel64/openvino_extensions/libopenvino_runtime_extension.so
# mv install/runtime/lib/intel64/openvino_extensions ./
# mv ./openvino_extensions ./install/runtime/lib/intel64/

# 3. benchmark (ExtScaleAdd is GPU only)
/home/xiping/mygithub/ov_extension/install/samples_bin/benchmark_app \
    -m /home/xiping/mygithub/ov_extension/models/ext_scale_add.xml \
    -d GPU -hint latency -niter 1 -pc "$@"
