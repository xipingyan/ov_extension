<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO GenAI Extension 设计与执行计划 v2（FlashVSR 为第一个用例）

> **文档定位**：GenAI 侧 extension 的设计与执行计划。它在 `genai_extension_design_v1.md`（arch 方案，下称 v1）的基础上，结合 FlashVSR 的真实代码（`openvino.pipeline.mx`，下称 mx）和已完成的 OV extension（`extension_design_v5.md`）重新推导，**与 v1 有若干实质性差异**（§1.2、附录 A）。
> **范围**：只覆盖 `openvino.genai` 仓库。OV 侧已由 PR `xp/ov_extension_framework`、`xp/ov_extension_flashvsr` 完成，本文只消费它。
> **代码基线**：
> - genai：`/home/xiping/mygithub/ov_extension/openvino.genai`，master `3b877d75`（实现时新建分支，§13）。
> - OV：`/home/xiping/mygithub/ov_extension/openvino`，分支 `xp/ov_extension_flashvsr`（`7354e8713b`，OV 2027.0.0）。
> - mx（迁移源）：`/home/xiping/mygithub/modular_genai/openvino.pipeline.mx`，master `21c47776`；运行脚本 `../mx_samples_flashvsr.sh`。
> **标记约定**：🔴 = 与 v1 不同，或需要你确认；🟡 = 采纳 v1 但做了修正；✅ = 已用代码验证的事实。

---

## 0. 结论摘要

1. **依赖方向反过来**：v1 假设「genai 主干 → 扩展」（`ExtensionManager` 在 `LLMPipeline` 构造时 `dlopen` 扩展）。FlashVSR 是一种**新的** pipeline（video→video），upstream 没有任何入口需要被接管。所以第一版采用 **「扩展 → genai 公共头」** 的单向依赖：genai 主干**零行 C++ 改动、零新增符号、零 `dlopen`**。v1 的 `ExtensionManager`、`ov_genai_query_extension` 握手、指纹熔断在 FlashVSR 这个用例里**不需要**，保留为「预留 hook」（§12.2），等到真正需要接管已有 pipeline（例如 Omni）再做。
2. **目录必须放在 `openvino.genai/src/extension/`**，而不是 v1 的 `src/cpp/src/extensions/...`。✅ `src/cpp/CMakeLists.txt:5` 是 `file(GLOB_RECURSE SOURCE_FILES "src/*.cpp")`，放进 `src/cpp/src/` 下的任何 `.cpp` 都会被编进 `libopenvino_genai.so`，直接破坏「老代码不受影响」。
3. **一个独立的 `libopenvino_genai_extension.so`**，里面是 engine（YAML + DAG + 模块基类）+ 内置 model family（现在只有 FlashVSR）+ 运行时 modeling 子集。engine 和 FlashVSR **不链接 `libopenvino_genai.so`**（只用它的公共头里的词汇类型 `StreamingStatus`），也不链接任何 OV extension 的 op 类（只通过 `ov::create_op` 和 IR）。
4. **mx 的三块内容的对应关系**（核心问题，详见 §4）：

   | mx 内容 | genai extension 中的落点 |
   |---|---|
   | ① YAML + 模块基类 + FlashVSR 用到的模块 | `engine/`（通用，约 8k 行，需裁剪）+ `modules/common/`（Parameter/Result/Loop）+ `families/flashvsr/modules/`（3 个模块，**需要「扁平化」**：脱离多模型基类） |
   | ② YAML sample | `samples/config_yaml/flashvsr_v1_1_tiny/*.yaml`（与 mx **逐字相同**，可 A/B 对比）+ C++/Python sample |
   | ③ 转模型 + modeling | `families/flashvsr/modeling/`（运行时用到的 ≈ 2.7k 行）、`tools/convert/`（离线转换，其余 ≈ 5k 行 + 转换器 ≈ 1.8k 行）、`modeling_sdk/`（静态库，运行时与转换器共用） |

5. **新增一个 model 的成本**：新建 `families/<name>/` 目录 + 在 `families.yaml` 里登记一行，**不修改 engine，也不修改其他 family**（§11）。
6. **Python 与 C++ 都有**：通用接口 `Pipeline(yaml)` + FlashVSR 强类型接口 `FlashVSRPipeline(model_dir, device)`；Python 用 numpy 零拷贝交换张量，**不跨模块传 `ov.Tensor`**，规避 pybind11 内部版本冲突（v1 风险 F）。

---

## 1. 事实基线与对 v1 的审视

### 1.1 已验证的事实

| # | 事实 | 证据 |
|---|---|---|
| F1 | genai 的 `libopenvino_genai.so` 源码是 `src/cpp/src/**/*.cpp` 的递归 glob | `openvino.genai/src/cpp/CMakeLists.txt:5` |
| F2 | genai 已有 `ov::genai::extensions(...)` 属性，含义是**往 `ov::Core` 里加 OV 的 `ov::Extension`**（如 openvino_tokenizers），与「genai extension」不是一回事，命名要避免混淆 | `include/openvino/genai/extensions.hpp`、`utils::singleton_core()` |
| F3 | genai 的 CMake 先找 `OpenVINODeveloperPackage`，找不到再 `find_package(OpenVINO)` | `openvino.genai/CMakeLists.txt:56-64` |
| F4 | genai Python 绑定是 `pybind11_add_module(py_openvino_genai ${python_sources})`；wheel 的 install component 是 `wheel_genai` | `src/python/CMakeLists.txt:30、89` |
| F5 | genai 已有 video generation（LTX-Video、LTX2），**没有 video super-resolution** | `include/openvino/genai/video_generation/` |
| F6 | OV extension 只通过 `core.add_extension(path)` 显式加载，**没有自动发现**（review round 4 已改为 explicit-only） | `openvino/src/extension/README.md`「Use」 |
| F7 | OV extension 的 op 类头文件是内部头文件，外部只能通过 IR 或 dev API `ov::create_op(core, type, version, inputs, attrs)` 获得算子 | `README.md`、`extension_design_v5.md` §7.4 |
| F8 | `ov::create_op` 在 dev API（`openvino::runtime::dev`）里；`install/` 目录**没有**任何头文件，要用 `openvino/build` 下的 `OpenVINODeveloperPackage`（含 `transformations/include`，所以 `ov_ops/rms.hpp` 可用） | `openvino/build/openvino_developer_package_targets.cmake`；`ls install/runtime/include` 不存在 |
| F9 | `libopenvino.so.2700` 导出 `ov::op::internal::RMS`（28 个符号）和 `RoPE`，modeling 里直接 `make_shared<RMS/RoPE>` 在 out-of-tree 可行 | `nm -D` |
| F10 | mx 的 FlashVSR modeling 用 `std::make_shared<ov::op::internal::BlockSparseAttention>` / `DraftBlockMask` 构图（fork 内部类）；denoiser 用 `core->add_extension<ov::op::internal::BlockSparseAttention>()` 读 IR；还用到静态函数 `get_packed_cache_last_dim` | `modeling_flashvsr_dit.cpp:1026、1089、1629`；`denoiser_loop_module/models/flashvsr.cpp:173` |
| F11 | mx 里 FlashVSR 三个模块是**多模型基类的特化**：`DenoiserLoopModule` / `VAEDecoderModule` / `VideoPreprocessModule` 的 `models/flashvsr.*`，通过 `ModelSpecializations<Base>` 表按 `model_type` 派发。这些基类的头文件还拖进 Wan21、MiniMax-H3、Z-Image、Qwen3-VL 处理 | `engine/registry/model_specialization.hpp`；对 FlashVSR 入口做 `#include` 传递闭包：238 个文件、≈48k 行 |
| F12 | FlashVSR 运行时对 genai 的依赖只有 `openvino/genai/streamer_base.hpp`（`StreamingStatus`）；`denoiser_loop_module.hpp` 里的 `image_generation/generation_config.hpp` 来自**基类**，FlashVSR 并不需要 | 闭包分析 |
| F13 | 视频编解码在 mx 的 `samples/utils/ffmpeg_video.cpp`（外部 `ffmpeg` 进程），**不在库里**；pipeline 的输入是 `ov::Tensor`，输出通过 `VideoStreamerVariantPtr` 或 `video` 端口 | `samples/utils/`、`config.yaml` 注释 |
| F14 | mx 已有一套 out-of-tree 模块机制 `SharedModuleLoader`（入口 `pipeline_module_init`，不卸载），可作为未来 plugin family 的先例 | `doc/custom-module-guide.md` Path 3 |
| F15 | FlashVSR 运行时需要的 modeling 只有「辅助小图」：`FlashvsrTimeGather`（`flashvsr.cpp:446` 运行时构图）、`adain`、`legal_shape`、`config`、`ring_cache_manager`、`streaming_runtime`；`dit`/`lq_proj_in`/`tcdecoder`/`rope`/`attention_mask`/`dynamic_block_mask`/`original_checkpoint` 是**转模型阶段**才用 | `modeling/models/flashvsr/` 文件清单与 `#include` |

### 1.2 v1 中不适合我们真实用例的部分

| v1 的主张 | 问题 | v2 处置 |
|---|---|---|
| `ExtensionManager` 在 `LLMPipeline` 构造时加载扩展（§4.2） | 违反「老代码不能有影响」；FlashVSR 不是 LLM/VLM，没有 upstream 入口可接；每个现有 pipeline 都要打补丁 | 🔴 **不做**（§12.2 保留 hook 规格） |
| C 握手 `ov_genai_query_extension` + 指纹 + `IExtensionPipelineFactory`（§4.1） | 握手解决的是「宿主和扩展分别编译」的问题。扩展 → genai 单向依赖、且同一 CMake 一起构建时，宿主和扩展之间**没有边界**。真正有边界的是 ext ↔ OV，而这个边界 OV 已经有握手（`extension_abi.h`） | 🔴 **不做**；未来 plugin family 时参照 OV 的 `extension_abi.h` |
| 源码在 `src/cpp/src/extensions/pipeline_extension/`（§3.1） | ✅ 被 `GLOB_RECURSE` 吞进 `libopenvino_genai.so`（F1） | 🔴 改为 `src/extension/` |
| 命名空间 `ov::genai::pipeline` / `modeling` / `torch_bridge` | 命名空间主张合理 | 🟡 采纳 `ov::genai::pipeline`、`ov::genai::modeling`；`torch_bridge` 与 FlashVSR 无关，**推迟** |
| 「彻底剔除 shadow 头文件和 `genai_hidden_symbols_shim`」（风险 A、B） | 方向正确。FlashVSR 的闭包里 shadow 头 / shim 只出现在 `backend_genai_pkg`、`facade/genai_*`、`compat/` 中，这些**本来就不迁移** | ✅ 采纳，且自然满足 |
| 依赖 OV fork 的私有算子即为伪命题（风险 C） | 已由 OV extension（`ve1` ops + GPU provider）解决 | ✅ 前提已满足 |
| 显式 `register_builtin_modules()`，不用静态注册（风险 D） | 采纳，并进一步做成**按 family 的显式注册**（§6.2） | 🟡 采纳 |
| PyTorch 零链接 / DLPack 桥（§6） | FlashVSR 不需要；DLPack 与我们的 numpy 零拷贝路径不冲突，可以日后加 | 🟡 推迟，不在 v2 范围 |
| 默认关闭 `ENABLE_GENAI_EXTENSION`，CPack 独立组件 | 采纳 | ✅ |
| 契约 B（下游 C++ 工程直接链接 `openvino::genai::pipeline`） | 采纳；这是本方案**唯一**的对外 C++ 契约 | ✅ |
| Phase 1 先做 ExtensionManager 与 SPI | 不需要 | 🔴 删除 |

---

## 2. 红线与可检查规则（写入 `src/extension/AGENTS.md`）

对应 OV extension 的 R1–R10，针对 genai 的情况改写。编号加 `G` 前缀。

| 规则 | 内容 | 检查方式 |
|---|---|---|
| G1 | **genai 的 C++/Python 源码零引用 extension**。`src/extension/` 之外只允许 1 处改动：`src/CMakeLists.txt` 里受开关控制的 `add_subdirectory(extension)`（外加开关定义，同一文件）。不改 `src/cpp`、`src/python`、`tests/cpp`、`samples`（这四个目录里出现 `extension` 目录内的符号、头文件、`ov::genai::pipeline` 一律违规） | `tools/check_purity.py --genai-tree` |
| G2 | 开关 OFF 时，`libopenvino_genai.so`、`py_openvino_genai.so` 与 master **二进制一致**（`nm -D`、`readelf -d` 对比）；开关 ON 时，genai 自己的任何产物都不 `NEEDED` extension | 脚本 + CI |
| G3 | extension 只能 include：`openvino/**`（public 与 `openvino::runtime::dev` / `openvino::core::dev` 的 dev API）和 genai 的 **public 头** `openvino/genai/**`。**禁止** include `src/cpp/src/**`（genai 内部头）。**不得**调用任何 genai 的未导出符号 | `check_purity.py --ext-includes` |
| G4 | engine 与 families 对 `libopenvino_genai.so` **没有链接依赖**。需要 genai 库本身（tokenizer、LLMPipeline）的 family 必须在 `families.yaml` 里声明 `requires: [genai]`，且只有该 family 被启用时才链接 | `readelf -d` + CMake 断言 |
| G5 | `libopenvino_genai_extension.so` 默认隐藏符号（`-fvisibility=hidden`），只导出 `OV_GENAI_PIPELINE_API` 标注的公共 SDK（`ov::genai::pipeline::*` 的公共类）。`NEEDED` 只能是 `libopenvino.so.*`、系统库、C++ 运行库 | `nm -D` 白名单 + `readelf -d` |
| G6 | 对 OV extension 的 op **只通过 IR 或 `ov::create_op`**。不 include OV extension 的任何 op 类头，不链接 `libopenvino_runtime_extension.so`。构图使用的 type/version/属性名以 `openvino/src/extension/docs/ops/*.md` 为准，集中在 `families/flashvsr/modeling/ve1_ops.hpp` 一个文件里 | grep + 代码审查 |
| G7 | 不修改 mx 迁移来的算法语义；任何数值行为变化必须有 A/B 数据（§10.3） | 代码审查 + PSNR |
| G8 | 新 family 不得修改 engine 或其他 family 的文件。需要改 engine 的需求单独 commit、单独 PR | 审查 + `check_family_isolation.py`（只允许 `families/<new>/`、`families.yaml`、docs、tests、samples 变更） |
| G9 | master 上不写任何 OV / genai 版本条件编译（沿用 OV R9）。对旧 release 的适配只在 release 分支的 backport PR 中做 | grep |
| G10 | 模块、registry、pass 对象**无全局可变状态**；多个 `Pipeline` 实例、多个 `ov::Core` 可以并存。registry 是显式对象（可 per-pipeline 隔离），不是隐式静态单例（默认实例只是一个便利封装） | UT + 审查 |
| G11 | 文件头：`// Copyright (C) 2018-2026 Intel Corporation` + `// SPDX-License-Identifier: Apache-2.0`（沿用 genai 的约定；mx 的「不加 SPDX」规则不适用于 genai 仓库） | pre-commit |
| G12 | CMake 里所有源文件**显式列出**（mx 与 OV extension 的约定），不使用 `file(GLOB)`；`src/extension/` 内不放任何会被 genai 的 glob 命中的位置 | 审查 |

---

## 3. 总体架构

### 3.1 依赖方向

```mermaid
flowchart LR
    subgraph User["用户进程"]
        App["C++ 应用 / Python 脚本"]
    end
    subgraph Ext["libopenvino_genai_extension.so (src/extension/)"]
        API["公共 SDK<br/>ov::genai::pipeline::Pipeline / FlashVSRPipeline"]
        ENG["engine: YAML · DAG · IBaseModule · Registry"]
        FAM["families/flashvsr: 3 个模块 + 运行时 modeling"]
        MSDK["modeling_sdk (静态库, 链入 so)"]
    end
    subgraph GenAI["openvino.genai (不改动)"]
        GH["public 头 openvino/genai/streamer_base.hpp<br/>(仅编译期，词汇类型)"]
        GL["libopenvino_genai.so"]
    end
    subgraph OV["OpenVINO xp/ov_extension_flashvsr"]
        OVR["libopenvino.so"]
        OVX["libopenvino_runtime_extension.so<br/>(ve1: BlockSparseAttention, DraftBlockMask)"]
    end
    App --> API --> ENG --> FAM --> MSDK
    ENG -. include only .-> GH
    ENG --> OVR
    ENG -. "core.add_extension(path)" .-> OVX
    GL -. "无任何方向的依赖" .- Ext
```

要点：
- genai 主干与 extension **互相不知道对方**（G1、G2）。
- 唯一的 extension → OV extension 的运行时关系是 `core.add_extension(path)`（G6），路径解决方式见 §7。
- 转模型工具（`tools/convert`）是单独的可执行文件，才需要 dev API（`ov::create_op`、`ov_ops/rms.hpp`），**运行时库不需要 dev API**。

### 3.2 分层

| 层 | 内容 | 命名空间 | 是否对外 |
|---|---|---|---|
| L1 公共 SDK | `Pipeline`（YAML 通用入口）、`FlashVSRPipeline`（强类型）、`IBaseModule`（写自定义模块用）、`Registry`、`VideoStreamerBase` | `ov::genai::pipeline` | ✅ 头文件安装到 `openvino/genai/pipeline/` |
| L2 engine | YAML 解析、`PipelineDesc`、DAG 调度、动态权重、profiler、logger、core 工厂 | `ov::genai::pipeline::detail` | ❌ 私有 |
| L3 modules | 通用模块（Parameter/Result/Loop）+ 各 family 的模块 | `ov::genai::pipeline::modules` / `...::flashvsr` | ❌ 私有（family 的模块通过 registry 暴露） |
| L4 modeling | 图构建 SDK（`Tensor`/ops/`BuilderContext`/weights）+ family 的图 | `ov::genai::modeling` | ❌ 私有（转换器和运行时共用） |

### 3.3 为什么不拆成「engine.so + 每个 family 一个 .so」

候选方案：engine 一个 so，每个 family 是 plugin so（类似 mx 的 `SharedModuleLoader`）。**第一版不这么做**：
- 你的原则 4 是「编译出一个独立的 so，避免相互依赖」。一个 so 最简单；engine 与 family 在同一次编译里，没有 ABI 边界，不需要握手。
- 拆开会引入 engine 的 ABI 稳定性问题（mx 已经为此写了 `IBaseModule` vtable 追加规则）。
- 但接口留出：registry 是显式对象、family 通过 `register_<family>(Registry&)` 注册（§6.2）。将来 out-of-tree 的私有 family（如 mx 的 `modeling_private`）只需要把这个函数放进自己的 so，再配一个 OV 风格的握手（§12.1），engine 不用改。

---

## 4. mx 三块内容的映射（回答核心问题）

### 4.1 块 ①：YAML + 模块基类 + FlashVSR 的模块

mx 的规模（`wc -l`，仅 `src/cpp/src`）：`engine` 11.8k、`modules` 49k、`facade` 8.5k、`backend_genai_pkg` 15.4k、`adapters` 3.8k、`loaders` 2.5k、`safetensors_utils` 3.7k。

| mx 目录 | v2 处置 | 理由 |
|---|---|---|
| `engine/core`（pipeline_impl、module_base、context、dynamic_weights、logger、bounded_thread_pool、request_state…） | ✅ 迁移，裁剪 | 核心 |
| `engine/schema`（module_spec、module_desc、data_type、execution_mode） | ✅ 迁移 | YAML 校验 |
| `engine/registry` | 🟡 **重写成「按 family 注册」**，只保留 `module_factory` 与 `model_specialization` 的思想；删除 `provider_host`、`provider_module_cache`、`model_provider`（≈1.7k，是私有 modeling provider ABI，FlashVSR 不用） | §6.2 |
| `engine/utils`（profiler、tensor_utils、core_factory、yaml_utils、env_utils、tensor_dump…） | ✅ 迁移 | `core_factory` 加入 §7 的 OV extension 加载 |
| `engine/environment` | ✅ 迁移，简化 | 隔离的 registry/env |
| `engine/plugin`（SharedModuleLoader） | ❌ 第一版不迁移 | 留作 §12.1 |
| `engine/backend`（`IModelBackend`、`modeling_provider_bridge`） | ❌ 不迁移（FlashVSR 直接用 `ov::Core`） | 闭包里只有 diffusion_model_type 的一个 enum，改为 family 内部常量 |
| `facade/direct_facade` + `facade_base` | ✅ 迁移，改名为 `Pipeline` | 公共入口 |
| `facade/genai_*`（LLM/VLM/Omni/Whisper… 适配器） | ❌ 不迁移 | 这是 mx 的「drop-in 替换 genai 类」逻辑，与 v1「剔除 shadow 头」一致；FlashVSR 不用 |
| `backend_genai_pkg`、`adapters`、`compat/` | ❌ 不迁移 | 与 FlashVSR 无关 |
| `modules/io`（Parameter/Result）、`modules/utility/loop_module` | ✅ 迁移到 `modules/common/` | `config_long_video.yaml` 用 LoopModule |
| `modules/{generation,preprocess}/*/models/flashvsr*` | ✅ 迁移到 `families/flashvsr/modules/`，**并「扁平化」** | 见下 |
| 其他所有 module 与 model family | ❌ 不迁移 | |

**「扁平化」是迁移中工作量最大的一步，也是 v1 没有看到的问题**（F11）：

- mx 里 `VAEDecoderModule_FlashVSR : public VAEDecoderModule`，基类带 `AutoencoderKL / Wan21 / MiniMax-H3 / Z-Image` 的所有成员、spec 和 `#include`。如果直接搬，会把 238 个文件、≈48k 行一起拖进来，并让 FlashVSR family 依赖其他 family 的代码，违反 G8。
- v2：每个 family 的模块**直接继承 `IBaseModule`**，只带自己需要的端口、参数、`ModuleSpec`。对应关系：

  | YAML 里的 `type:` | mx 类 | v2 类（`ov::genai::pipeline::flashvsr`） | 备注 |
  |---|---|---|---|
  | `VideoPreprocessModule` | `VideoPreprocessModule` + `models/flashvsr.*` | `VideoPreprocessModule` | 基类里和 FlashVSR 无关的 `qwen3_5preprocessor` 路径丢弃 |
  | `DenoiserLoopModule` | `DenoiserLoopModule` + `models/flashvsr.*`（918+309 行） | `DenoiserLoopModule` | 基类的 UniPC/FlowMatch scheduler、MiniMax-H3 成员全部丢弃；`model_type: flashvsr` 的 `extend_spec` 并入自己的 spec |
  | `VAEDecoderModule` | `VAEDecoderModule` + `models/flashvsr.*` + `flashvsr_tc_decoder.*`（349+86+670+211 行） | `VAEDecoderModule` | 同上 |
  | `ParameterModule`/`ResultModule`/`LoopModule` | 通用 | `modules/common/` | |

- **YAML 里的 `type:` 名字不变**，注册键是 `(module_type, model_type)`（§6.2）。因此 mx 的 `flashvsr_v1_1_tiny/*.yaml` 在 genai extension 里**逐字可用**，可直接做 A/B（G7、§10.3）。

> 规模估算（待 Phase 0 的闭包脚本给出精确数字）：engine ≈ 8k（裁剪后）、`modules/common` ≈ 1k、FlashVSR 三个模块 ≈ 3.6k、运行时 modeling ≈ 2.7k、modeling SDK ≈ 5.5k、safetensors 运行时子集 ≈ 1k（+ 第三方单头 `safetensors.hh`）。合计 ≈ 22k 行运行时代码，对比朴素搬迁的 48k。

### 4.2 块 ②：YAML sample

| mx | v2 |
|---|---|
| `samples/config_yaml/flashvsr_v1_1_tiny/config*.yaml`（9 个，含 `config_long_video`、`config_dynamic`…） | `src/extension/samples/config_yaml/flashvsr_v1_1_tiny/`，**内容不改**（`model_path`、`cache_dir` 允许不同）。迁移时用脚本断言与 mx 的差异只在路径和注释（沿用 mx 的 `check_samples.py` 思路） |
| `samples/cpp/pipeline_mx/yaml_pipeline_sample.cpp` + `samples/utils/{ffmpeg_video,video_file_streamer,yaml_input_wrapper,streamer_factory}.*`（≈1.7k） | `src/extension/samples/cpp/yaml_pipeline_sample/`。ffmpeg 是外部进程（F13），**不引入链接依赖**；视频读写留在 sample，不进库 |
| （无） | 新增 `samples/cpp/flashvsr_sample.cpp` 和 `samples/python/flashvsr.py`，演示强类型 API |
| `mx_samples_flashvsr.sh` | `src/extension/samples/run_flashvsr.sh`（新增 `OV_GENAI_EXT_*` 环境变量说明） |

### 4.3 块 ③：转模型 + modeling

`modeling/models/flashvsr/` 共 25 个文件、7.3k 行，**按「运行时 / 转换时」拆开**（F15）：

| 文件 | LOC | 去向 |
|---|---|---|
| `flashvsr_streaming_runtime`（786+242）、`flashvsr_ring_cache_manager`（237+114）、`modeling_flashvsr_time_gather`（295+195）、`modeling_flashvsr_adain`（132+83）、`modeling_flashvsr_legal_shape`（140+65）、`modeling_flashvsr_config`（240+179）、`ir_stems` | ≈ 2.7k | `families/flashvsr/runtime/`（进 `libopenvino_genai_extension.so`） |
| `modeling_flashvsr_dit`（1700+739）、`lq_proj_in`（357+172）、`tcdecoder`（614+194）、`rope`（226+125）、`attention_mask`（163+79）、`dynamic_block_mask`（91+95）、`flashvsr_original_checkpoint`（536+93）≈ 5.2k | `families/flashvsr/convert/`（只进转换器可执行文件） |
| `modeling/{ops,weights,layers,utils,builder_context,module,io_names}` ≈ 5.5k | `modeling_sdk/`，**静态库 `openvino_genai_modeling`（PIC）**，同时链入运行时 so 与转换器。运行时只用到其中构造小图所需的部分（`ops/tensor`、`nn`、`shape`、`BuilderContext`），其余只被转换器用 |
| `tools/ovmx_model_convert/`（CLI + exporter 框架 + `flashvsr_exporter.cpp`，≈ 1.8k） | `tools/convert/`，可执行文件 `ov_genai_ext_convert`；exporter 按 `model_type` 在 `ConverterRegistry` 中注册（与 §6.2 对称） |
| `safetensors_utils/`（loader、weight_source、`rope_freqs.f32.safetensors` 读取；`torch_pickle_loader` 只转换用） | 运行时子集 ≈ 1k 进 so；`torch_pickle_loader` 进转换器 |
| `tests/cpp/modeling/modeling_flashvsr_*.cpp`（≈ 8.5k，含 `tests/cpp/unit/tools/test_flashvsr_original_checkpoint.cpp`） | 按上面拆分后随源码迁移 |

🔴 **转换器如何生成 OV extension 的算子**（对 mx 代码的**必须改动**，v1 没覆盖）：

1. mx 的 `make_shared<ov::op::internal::BlockSparseAttention>(...)` / `DraftBlockMask` 改为 `ov::create_op(core, "BlockSparseAttention", "ve1", inputs, attrs)`（F10、G6）。属性名与类型以 OV 的 `docs/ops/block_sparse_attention.md`、`draft_block_mask.md` 为准，包装集中在 `families/flashvsr/convert/ve1_ops.hpp`。
2. `BlockSparseAttention::get_packed_cache_last_dim(...)` 是 op 类的静态函数，op 类头不对外。v2 在 `ve1_ops.hpp` 里**重新实现这个纯函数**，并加一个单测，断言它与已转出的 `dit.xml` 里 `key_cache` Parameter 的最后一维一致（避免两边漂移）。
3. `BuilderContext`/`Module` 构图时需要一个已 `add_extension` 的 `ov::Core`，转换器启动时按 §7 加载 `libopenvino_runtime_extension.so`。
4. 转出的 IR 里 op 版本串为 `ve1`（OV 路线图里「用 `ve1` 重新导出后删除 `"extension"` 别名」这一步，在这里完成）。
5. `RMS`/`RoPE`：F9 已验证符号在 `libopenvino.so` 里，转换器用 dev API 头构图。**运行时 so 不构这两个算子**（只读 IR；读取需要的 reader 已在 OV extension 的 `extension_entry.cpp` 里，A4）。

### 4.4 其他迁移项

| 内容 | 处置 |
|---|---|
| 环境变量（`DEVICE`、`ENABLE_PROFILE`、`DUMP_YAML`、`PIPELINE_DUMP_DIR`、`PIPELINE_OV_RELEASE_DIR`…） | 统一前缀 `OV_GENAI_PIPELINE_*`，保留对照表（`docs/env.md`），不与 mx 共存时的行为冲突 |
| `engine/utils/core_factory`（创建 Core、cache_dir、`ov::cache_dir`） | 迁移，并加 §7 的 OV extension 加载策略 |
| `scripts/check_architecture.py` | 改写为 `tools/check_architecture.py`，规则：samples → public SDK；`modules` → engine，不得反向；family 之间不得互相 include |
| `tests/data/tiny_models/tiny_flashvsr_v1_1_ir` + `tests/tools/tiny_models` 生成器 | 用转换器重新生成（版本串为 `ve1`），放到 `tests/data/`（git-lfs 或生成脚本，Phase 0 确认） |

---

## 5. 目录结构

```text
openvino.genai/
├── src/
│   ├── CMakeLists.txt                  <-- 唯一改动：option + 受开关控制的 add_subdirectory(extension)（G1）
│   └── extension/
│       ├── AGENTS.md  README.md  families.yaml        # families.yaml 是 family 清单（类似 OV 的 ops.yaml）
│       ├── CMakeLists.txt                              # 双模式：in-tree / 独立构建（§8）
│       ├── cmake/{version_script.map, families.cmake.in, ...}
│       ├── docs/{architecture.md, add_new_family.md, env.md, source_ledger.md, families/flashvsr.md}
│       ├── include/openvino/genai/pipeline/            # 公共 SDK 头（安装）
│       │   ├── visibility.hpp  pipeline.hpp  module_base.hpp  registry.hpp
│       │   ├── streamer.hpp                            # VideoStreamerBase（引用 genai 的 StreamingStatus）
│       │   └── flashvsr_pipeline.hpp                   # 强类型接口
│       ├── src/
│       │   ├── engine/{core,schema,utils,environment,registry}/
│       │   ├── modules/common/{io,loop}/
│       │   ├── modeling_sdk/                           # → 静态库 openvino_genai_modeling
│       │   ├── families/
│       │   │   ├── register_families.cpp.in            # 由 families.yaml 生成：显式调用 register_<family>()
│       │   │   └── flashvsr/
│       │   │       ├── family.cmake                    # 该 family 的源码清单（显式）
│       │   │       ├── register.cpp                    # register_flashvsr(Registry&)
│       │   │       ├── modules/                        # 3 个扁平化模块
│       │   │       ├── runtime/                        # streaming_runtime / ring_cache / time_gather / adain / config
│       │   │       └── convert/                        # 仅转换器使用：dit、lq_proj_in、tcdecoder、original_checkpoint、ve1_ops.hpp
│       │   └── python/                                 # py_openvino_genai_extension（独立目录，避开 genai 的 glob）
│       ├── python/openvino_genai_extension/            # Python 包：__init__.py、*.pyi
│       ├── tools/{convert/, check_purity.py, check_family_isolation.py, check_architecture.py, closure.py}
│       ├── samples/{config_yaml/flashvsr_v1_1_tiny/, cpp/, python/, run_flashvsr.sh}
│       └── tests/{engine/, families/flashvsr/, python/, e2e/, fixtures/}
├── src/cpp/ src/python/ samples/ tests/ ...                # 完全不动
```

- 公共头安装路径 `openvino/genai/pipeline/*.hpp` 沿用 v1，来源目录是 `src/extension/include/`，**不放进 genai 的 `src/cpp/include/`**，所以不会被 genai 的安装规则带走（G1）。
- 🔴 命名提示：genai 已有 `ov::genai::extensions` 属性（F2），文档、代码里统一把本方案称为 **「genai extension」或 `ge`，不叫 `extensions`**，避免与 `ov::Extension` 混淆。

---

## 6. engine 的改造点

### 6.1 对 mx engine 的必要修改

| # | 修改 | 原因 |
|---|---|---|
| E1 | 命名空间 `ov::pipeline` → `ov::genai::pipeline`；include 路径 `pipeline/...` → `openvino/genai/pipeline/...` | v1 命名空间规范 |
| E2 | 删除 `perf_metrics.hpp` 对 `openvino/genai/perf_metrics.hpp`（需要链接 `libopenvino_genai.so`）的依赖，engine 用自己的 `PipelinePerfMetrics` | G4：engine 不链接 genai |
| E3 | `genai_streamer_types.hpp` 拆开：音频、文本流类型（Omni 用）不迁移；只保留 `VideoStreamerBase/Callback/Variant`，返回 `ov::genai::StreamingStatus`（只 include `openvino/genai/streamer_base.hpp`，无链接依赖） | F12。**Phase 0 做一个链接探针**：只 include 不链接能否通过（该头会 include `tokenizer.hpp`，但只用到枚举） |
| E4 | 去掉对 `ModelSpecializations<Base>` 多模型基类的依赖（§4.1） | F11 |
| E5 | `PIPELINE_REGISTER_MODULE*` 静态注册宏 → 显式注册（§6.2） | v1 风险 D |
| E6 | 默认可见性 hidden + `OV_GENAI_PIPELINE_API` 导出公共 SDK（mx 是 default 全导出） | G5 |
| E7 | 去掉 `SharedModuleLoader`、`provider_host`、`backend_genai_pkg`、`compat/` 相关代码与对应 CMake | §4.1 |
| E8 | `CMakeLists` 里不使用 `file(GLOB)`（mx 的 `sources.cmake` 清单机制保留） | G12 |

### 6.2 按 family 的显式注册

```cpp
// include/openvino/genai/pipeline/registry.hpp（公共）
namespace ov::genai::pipeline {
struct FamilyManifest {
    std::string name;                        // "flashvsr"
    std::vector<std::string> model_types;    // YAML global_context.model_type 或模块 param 取值
    bool requires_ov_runtime_extension;      // FlashVSR: true（§7）
};
class OV_GENAI_PIPELINE_API Registry {
public:
    static Registry& default_instance();     // 便利封装；G10：也可以 new 一个隔离的
    void register_family(FamilyManifest m);
    // 同一个 YAML type 名，不同 family 各注册各的，互不覆盖
    void register_module(const std::string& family, const std::string& module_type, ModuleCreator creator, ModuleSpec spec);
    void register_common_module(const std::string& module_type, ModuleCreator creator, ModuleSpec spec);
    // 按 (module_type, model_type) 解析；先找声明了该 model_type 的 family，再找 common
    std::shared_ptr<IBaseModule> create(const std::string& module_type, const std::string& model_type, ...) const;
};
}
// src/families/flashvsr/register.cpp
void register_flashvsr(Registry& r) {
    r.register_family({"flashvsr", {"flashvsr"}, /*requires_ov_runtime_extension=*/true});
    r.register_module("flashvsr", "VideoPreprocessModule", &flashvsr::VideoPreprocessModule::create, flashvsr::VideoPreprocessModule::spec());
    r.register_module("flashvsr", "DenoiserLoopModule",    &flashvsr::DenoiserLoopModule::create,    flashvsr::DenoiserLoopModule::spec());
    r.register_module("flashvsr", "VAEDecoderModule",      &flashvsr::VAEDecoderModule::create,      flashvsr::VAEDecoderModule::spec());
}
```

- `register_families.cpp` 由 CMake 根据 `families.yaml` + 开关（`-DGENAI_EXT_FAMILIES="flashvsr"`）**生成**，里面是显式的 `register_<name>(r)` 调用序列；`Registry::default_instance()` 首次使用时调用它。没有静态初始化，不依赖链接顺序。
- 两个 family 声明同一个 `model_type` 是配置错误，注册时就抛异常（fail-fast）。派发与注册顺序无关（对比 mx 的「按表顺序，首个匹配」）。
- `register_common_module`/`register_module` 也是公共 API，所以用户在自己的 so 或 Python 里可以注册自己的模块（沿用 mx 的 Path 2/Path 1；Python 模块注册是 `Registry` 的一个绑定）。

---

## 7. OV runtime extension 的加载策略（对应 OV extension 的 explicit-only，F6）

FlashVSR 的 IR 含 `ve1` op，必须先 `core.add_extension(".../libopenvino_runtime_extension.so")` 才能 `read_model`。OV 刻意不做自动发现（安全，review round 4），genai extension 遵守同样原则：**由 family 声明需要，由 `core_factory` 按固定顺序解析，找不到就报错，不扫描目录**。

解析顺序（`requires_ov_runtime_extension == true` 时）：
1. `Pipeline` 构造属性 `ov::genai::extensions({...})` / YAML `global_context.ov_extensions: [...]`（复用 genai 已有属性名，F2）；
2. 环境变量 `OV_GENAI_PIPELINE_OV_EXTENSION=<path>`；
3. `<libopenvino.so 所在目录>/openvino_extensions/libopenvino_runtime_extension.so`（**只接受这个固定文件名**，不扫描目录）。

找不到：抛 `ov::Exception`，信息包含已尝试的三个位置，并说明「需要与当前 OpenVINO **同一次构建**的 extension（SONAME 与握手限制，见 OV extension §5）」。握手失败的原因直接透传 OV 的异常。

约束：
- pip 的 `openvino` wheel 没有这个 .so，也不保证同 SONAME。**v2 支持的运行组合是「同一棵构建（`1_build_openvino.sh` 的 install）下的 OV + genai extension」**；Python 用户要把 `openvino_genai_extension` 与该 OV 的 python 包（或 `setupvars.sh`）配套。这写进 `README` 和 Python 的 `ImportError` 提示里。
- 一个进程内允许多个 `ov::Core`；每个 `Pipeline` 自己持有 Core 并各自 `add_extension`（OV 侧已保证 pin、幂等）。

---

## 8. 构建、产物与打包

### 8.1 genai 侧唯一的改动（G1）

```cmake
# openvino.genai/src/CMakeLists.txt（末尾追加，仅此一处）
option(ENABLE_GENAI_EXTENSION "Build the OpenVINO GenAI extension (src/extension)" OFF)
if(ENABLE_GENAI_EXTENSION)
    add_subdirectory(extension)
endif()
```

### 8.2 extension 的 CMake

| 目标 | 类型 | 链接 | 输出 |
|---|---|---|---|
| `openvino_genai_modeling` | STATIC（PIC） | `openvino::runtime`（转换器版本另外 `openvino::runtime::dev`） | 链入下面两个目标，不单独安装 |
| `openvino_genai_extension` | SHARED，`-fvisibility=hidden` | `openvino::runtime`、`yaml-cpp`、`nlohmann_json`、`openvino_genai_modeling`；**不链接 `openvino::genai`**（G4），只把 genai 的 public include 目录作为 `INTERFACE` include（`$<TARGET_PROPERTY:openvino::genai,INTERFACE_INCLUDE_DIRECTORIES>`） | `libopenvino_genai_extension.so`，输出目录与 `libopenvino_genai.so` 相同 |
| `ov_genai_ext_convert` | EXECUTABLE | `openvino_genai_modeling`、`openvino::runtime::dev`、`openvino::core::dev` | `bin/` |
| `py_openvino_genai_extension` | MODULE（pybind11） | `openvino_genai_extension` | Python 包目录 |
| `ov_genai_ext_tests` / `ov_genai_ext_unit_tests` | EXECUTABLE（gtest） | 黑盒只链接公共 SDK；白盒编译 engine/family 源码 | `bin/` |

- 版本脚本：除公共 SDK 外全部隐藏（G5）；SONAME 版本规则与 `openvino_genai` 保持一致（`VERSION ${OpenVINOGenAI_VERSION}`、`SOVERSION ${MAJOR_SUFFIX}${VERSION_MINOR}${VERSION_PATCH}`）。
- **转换器目标需要 dev package**：开关打开且 `OpenVINODeveloperPackage_FOUND` 为假时，转换器目标自动跳过并打印提示，运行时库照常构建（运行时不需要 dev API）。FlashVSR 的 ve1 构图需要 dev API，因此启用转换器时要求 `-DOpenVINODeveloperPackage_DIR=<ov>/build`（F8）。
- pybind11：优先使用已有 target；没有则沿用 genai 的 FetchContent 版本（v3.0.1）。因为 Python 接口不跨模块传 `ov.Tensor`（§9），不需要与 OV python 共享 `PYBIND11_INTERNALS_VERSION`。

### 8.3 独立构建模式（对称 OV 的 D6）

```bash
cmake -S src/extension -B build_ext \
      -DOpenVINODeveloperPackage_DIR=/home/xiping/mygithub/ov_extension/openvino/build \
      -DOpenVINOGenAI_INCLUDE_DIR=<genai>/src/cpp/include
cmake --build build_ext -j
```
engine 与 FlashVSR 不链接 genai 库，所以可以脱离 genai 的构建单独编译（用于 CI 的「模拟 release」：对已发布的 genai 头文件构建）。

### 8.4 安装与打包

- CPack 组件 `genai_extension`（运行时 so + 公共头 + Python 包）、`genai_extension_tools`（转换器）、`genai_extension_samples`；全部 `EXCLUDE_FROM_ALL`，不进 `core_genai`、`wheel_genai`。
- Python：独立 wheel `openvino-genai-extension`，包名 `openvino_genai_extension`，RPATH `$ORIGIN`（与 genai 的 wheel 同样的约定）。不放进 `py_openvino_genai`（F4 的 glob 与 wheel 组件都不碰）。
- 下游 CMake：安装 `OpenVINOGenAIPipelineConfig.cmake`，导出 `openvino::genai::pipeline`（v1 契约 B）。不修改 `OpenVINOGenAIConfig.cmake`（G1）；v1 里「在核心 Config 里 `include(... OPTIONAL)`」的做法需要改核心包文件，v2 不采用。

---

## 9. 公共 API（C++ 与 Python）

### 9.1 C++

```cpp
#include "openvino/genai/pipeline/pipeline.hpp"
#include "openvino/genai/pipeline/flashvsr_pipeline.hpp"
using namespace ov::genai::pipeline;

// A. 通用：YAML 驱动（与 mx 的 DirectFacade 对应，YAML 与 mx 通用）
Pipeline pipe("config.yaml");                          // 或 YAML 字符串
ov::AnyMap in{{"video", video_tensor /*u8 [F,H,W,3]*/}, {"seed", 0}, {"video_streamer", streamer}};
pipe.generate(in);
ov::Tensor out = pipe.get_output("video").as<ov::Tensor>();     // u8 [1,3,F,H,W]（有 streamer 时为空）

// B. 强类型：FlashVSR（内部用模板生成与 config.yaml 等价的 PipelineDesc）
FlashVSRPipeline sr(model_dir, "GPU",
                    FlashVSRPipeline::Config{.target_width = 1920, .target_height = 1152, .cache_dir = "./ov_cache"},
                    ov::genai::extensions({"/path/libopenvino_runtime_extension.so"}));
FlashVSRResult r = sr.generate(video_tensor, /*seed=*/0, /*streamer=*/video_streamer);
```

`VideoStreamerBase`（`write(const ov::Tensor& frames) -> StreamingStatus`、`end()`）与 mx 一致。异常类型统一继承 `ov::Exception`（v1 风险 E；mx 的 `PipelineException` 改为派生自它）。公共 API 不抛出裸 `std::runtime_error`。

### 9.2 Python

```python
import numpy as np
import openvino_genai_extension as ge

# A. 通用
pipe = ge.Pipeline("config.yaml")
out = pipe.generate({"video": frames_u8, "seed": 0, "video_streamer": lambda chunk: ge.StreamingStatus.RUNNING})
video = out["video"]                  # numpy，共享内存（零拷贝，持有 capsule）

# B. 强类型
sr = ge.FlashVSRPipeline(model_dir, device="GPU", target_size=(1920, 1152), cache_dir="./ov_cache")
sr.generate(frames_u8, seed=0, streamer=writer)

# C. 自定义模块（沿用 mx 的 Python 模块机制，Registry 绑定）
ge.register_python_module("MyModule", fn)
```

- **张量交换只用 numpy**（`tensor_to_numpy` 用 capsule 持有 `ov::Tensor`；`numpy_to_tensor` 按 dtype 建张量，沿用 mx 的 `py_tensor_utils.cpp` 与 `CONTRACT_numpy_conversion.md`）。接受 `openvino.Tensor` 时取 `.data`（numpy 视图）。这样不依赖跨模块的 `ov.Tensor` 类型转换，规避 v1 风险 F。
- **GIL**：`generate()` 进入前 `py::gil_scoped_release`；streamer 回调和 Python 自定义模块回调进入时 `py::gil_scoped_acquire`（v1 §6.2 契约，但这里用于 streamer，不涉及 torch）。
- 暂不提供转换器的 Python 绑定：`python -m openvino_genai_extension.convert` 调用 `ov_genai_ext_convert` 可执行文件（避免把 dev API 带进运行时 so）。

---

## 10. 测试

### 10.1 布局（全部在 `src/extension/tests/`，G1：不动 `tests/cpp`、`tests/python_tests`）

| 目录 | 内容 | 需要 GPU |
|---|---|---|
| `tests/engine/` | YAML 解析、DAG 构造与拓扑序、`Registry`（按 family 注册、重复 `model_type` 报错、隔离的 registry、与注册顺序无关）、端口类型检查、动态权重、`LoopModule`、数据路由；**用 mx 的 `tests/cpp/engine`、`tests/cpp/unit/engine` 中与保留的 engine 子集对应的用例迁移** | 否 |
| `tests/families/flashvsr/` | 白盒：geometry、legal_shape、ring_cache_manager、streaming_runtime 的 n-chunk 逻辑、time_gather / adain 小图（CPU 可跑）、config 校验、`get_packed_cache_last_dim` 与 IR 一致性、spec 校验 | 否（大部分） |
| `tests/families/flashvsr/gpu/` | 黑盒：tiny IR（`ve1`）→ `Pipeline` 端到端；`enable_dynamic_weights`；cache_dir 往返 | 是（无 GPU 时 skip，并在 CI 中显式报告） |
| `tests/python/` | pytest：`Pipeline`/`FlashVSRPipeline`、numpy 零拷贝、streamer、GIL（回调中调用 Python 对象）、`ImportError` 提示 | 部分 |
| `tests/e2e/` | 真实模型：`OV_GENAI_EXT_FLASHVSR_IR_DIR` 指向 IR bundle（对称 OV 的 `OV_EXT_FLASHVSR_IR_DIR`）；输出与 mx 的 PSNR 对比（§10.3） | 是 |
| `tests/fixtures/` | **玩具 family `demo_scale_add`**（测试专用，不安装）：只有一个 `ExtScaleAdd` 模块，证明「新增 family 不需要改 engine」（G8），也用来测 OV extension 的加载策略（§7） | 是（GPU 部分） |

### 10.2 可执行文件拆分（对称 OV 的 V3）

- `ov_genai_ext_tests`：**黑盒**，只依赖公共 SDK + OV API；
- `ov_genai_ext_unit_tests`：**白盒**，编译 engine / family 源码。

### 10.3 验收（对称 OV 的 AC）

| # | 判据 |
|---|---|
| GA1 | `mx_samples_flashvsr.sh` 的同一 YAML、同一输入（`480p-32s-monkey.mp4`，`seed=0`，`--max-frames 121`）在 genai extension 的 `yaml_pipeline_sample` 上运行成功（GPU，`ve1` IR，通过 `core.add_extension`） |
| GA2 | 精度：与 mx 输出逐帧 PSNR（skill `calc-video-psnr`）；阈值在 Phase 0 用「mx 自己跑两次」标定（含 `cache_dir` 命中与否），再定验收值 |
| GA3 | 性能：与 mx 的端到端耗时、峰值显存差距 ≤ 5%（沿用 OV AC3；显存可用 skill `dump-openvino-gpu-memory`） |
| GA4 | 隔离性：G1、G2 的检查脚本通过；`readelf -d libopenvino_genai_extension.so` 无 `libopenvino_genai.so`、无 `libopenvino_runtime_extension.so`；`nm -D` 只有公共 SDK |
| GA5 | 错误路径：没有 OV extension .so 时报错信息包含三个尝试位置；握手不匹配时透传 OV 异常；设备不支持 CM 时给出明确原因 |
| GA6 | Python：与 C++ 在同一视频上 bit-exact 相同的输出；streamer 回调可中止（`StreamingStatus.STOP`） |
| GA7 | 新增 family 演练：用 `demo_scale_add` 走一遍 §11 的 checklist，除 `families/demo_scale_add/`、`families.yaml`、docs、tests 外**没有任何文件变化** |

---

## 11. 「快速 enable 新模型」的流程（写入 `docs/add_new_family.md`）

1. 在 `families.yaml` 登记：`name`、`model_types`、`dir`、`modules`、`requires`（`ov_runtime_extension` / `genai`）、`devices`、`converter`（有/无）、`status`。
2. 新建 `src/families/<name>/`：`family.cmake`（显式源码清单）、`register.cpp`（`register_<name>(Registry&)`）、`modules/`（直接继承 `IBaseModule`，每个模块带 `ModuleSpec`；**不继承别的 family**）、`runtime/`、`convert/`（可选）。
3. 需要 OV extension 的新算子：先走 OV extension 的流程（`ops.yaml` + `docs/add_new_op.md`），本方案里只通过 `ov::create_op`（G6）。
4. 样例 YAML 放 `samples/config_yaml/<name>/`；文档放 `docs/families/<name>.md`。
5. 测试：`tests/families/<name>/`（白盒 + 黑盒），至少包含模块 spec 校验、一个 CPU 可跑的 mini 流程。
6. 运行 `check_family_isolation.py`、`check_purity.py --all`。
7. 需要 genai 库本身的 family（如带 tokenizer 的）在 `families.yaml` 里声明 `requires: [genai]`；只有被启用时才链接 `openvino::genai`（G4）。

---

## 12. 预留的扩展点（不在 v2 范围，但设计上保证不堵路）

### 12.1 out-of-tree family（私有模型）
`Registry` 已经是显式对象，`register_<family>(Registry&)` 是唯一入口。需要时参照 OV 的 `extension_abi.h`：单个 `extern "C"` 入口、ABI 版本与工具链指纹、payload 销毁回调、加载后 pin（mx 的 `SharedModuleLoader` 是先例，F14）。握手只出现在**真有二进制边界**的地方。

### 12.2 接管 upstream pipeline 的 hook（v1 的 `ExtensionManager`）
只有当需要「用户继续使用 `ov::genai::VLMPipeline(...)`，内部切换到 composable 实现」时才需要（例如 Qwen3-Omni）。届时的最小方案：
- 不在构造函数里 `dlopen`。在 `src/extension/` 提供 `ov::genai::pipeline::make_vlm(...)`，由用户显式选择；
- 如果一定要自动，用 OV 的做法：genai 里加**一个** dev API 回调注册点（不引用 extension 符号）+ 一个受开关控制的 CMake 接线；这是 genai 主干的改动，需要单独的 O 类 PR 与评审，不在 FlashVSR 的 PR 里。

### 12.3 torch 桥、C API
推迟。DLPack 与 numpy 零拷贝路径互不冲突；C API 按 genai 的 `src/c` 惯例，等有需求再做。

---

## 13. 执行计划（Phase 与 Gate）

分支（均从 genai master 新建，对称 OV 的两个 PR）：`xp/genai_extension_framework`（P1–P5）、`xp/genai_extension_flashvsr`（P6–P9）。

> 通用规则：每个 Phase 都贴出 Gate 输出，单独 commit；没有 GPU 的环境必须写「未验证」；mx 来源记录在 `docs/source_ledger.md`（mx commit `21c47776`，文件→目标文件映射、与 mx 的有意差异）。

| Phase | 内容 | Gate |
|---|---|---|
| **P0** 基线 | ① 跑通 `../mx_samples_flashvsr.sh`，记录 mx 的输出视频、耗时、峰值显存、`cache_dir` 命中与否；② 在 OV 的 install 上构建 genai（`ENABLE_GENAI_EXTENSION=OFF`），记录 `libopenvino_genai.so` 的 `nm -D`/`readelf -d`（G2 基线）；③ **链接探针**：只 include `openvino/genai/streamer_base.hpp`、不链接 `libopenvino_genai.so` 能否通过（E3）；④ 用 `closure.py` 对「扁平化后」的 FlashVSR 做精确闭包，给出文件清单与 LOC；⑤ 确认 tiny IR 的来源（转换器重新生成 + 是否进 LFS）；⑥ 用 OV 的 `1_build_openvino.sh` 产物确认 `OpenVINODeveloperPackage_DIR`（F8） | 基线与清单已记录；探针结果已写明 |
| **P1** 骨架 | `src/extension/` 目录、`AGENTS.md`、`families.yaml`、双模式 CMake、`src/CMakeLists.txt` 的两行接线、`version_script`、`check_purity.py` / `check_family_isolation.py` / `check_architecture.py`、GitHub instruction 草稿 | OFF 构建的二进制与 master 一致（G2）；ON 构建产出空的 `libopenvino_genai_extension.so`；独立构建通过；G1 检查通过 |
| **P2** engine | 迁移并裁剪 engine（E1–E8）、`modules/common`（Parameter/Result/Loop）、`Registry`（按 family）、`Pipeline` C++ API | `tests/engine` 全部通过；`nm -D` 只有公共 SDK；`NEEDED` 满足 G5；`demo_scale_add` family 在 CPU 上用一个纯 CPU 模块跑通 |
| **P3** modeling SDK | `openvino_genai_modeling` 静态库；转换器框架（`ConverterRegistry`、CLI、manifest） | modeling SDK 的单测通过；转换器 `--help` 列出（空）family |
| **P4** Python | `py_openvino_genai_extension` + Python 包 + numpy 零拷贝 + GIL + Python 模块注册 | `tests/python` 通过；wheel 可单独安装；genai 的 `py_openvino_genai` 不受影响（G2） |
| **P5** 玩具 family（GA7 演练） | `tests/fixtures/demo_scale_add` + OV extension 加载策略（§7）+ 报错路径 | GA5、GA7 通过；GPU 部分在 GPU runner 上验证 |
| **— PR 1（framework）—** | P1–P5 | |
| **P6** FlashVSR runtime | `families/flashvsr/{modules,runtime}`（扁平化）、运行时 modeling 子集、`register_flashvsr` | CPU 白盒测试全过；闭包里不含其他 family 的文件（`check_family_isolation`） |
| **P7** 转换器 | `families/flashvsr/convert/`、`ve1_ops.hpp`（`create_op` 包装、`get_packed_cache_last_dim` 重新实现 + 一致性单测）、`flashvsr_exporter`、tiny IR 生成 | 转出的 tiny IR 含 `version="ve1"`；`core.read_model` 在加载 extension 后成功；`get_packed_cache_last_dim` 单测通过 |
| **P8** samples 与强类型 API | `yaml_pipeline_sample`、`FlashVSRPipeline`（C++/Python）、`run_flashvsr.sh`、sample YAML 与 mx 一致性脚本 | tiny IR 的端到端（GPU）通过 |
| **P9** 验收 | GA1–GA6（真实模型） | 结果贴在 PR 中 |
| **— PR 2（flashvsr）—** | P6–P9 | |
| **P10** 文档与 CI | `docs/`；CI：CPU（阻断）、GPU（不阻断）、隔离性检查（阻断）；skill 草稿；`source_ledger.md` 定稿 | |

---

## 14. 风险登记

| 风险 | 缓解措施 |
|---|---|
| 「扁平化」时漏带或误改基类中 FlashVSR 实际依赖的通用行为（端口默认值、`prepare_inputs`、动态权重钩子的调用顺序） | G7 + GA2（PSNR 与 mx 对比）+ 迁移时保留 mx 的单测；`source_ledger.md` 记录每个模块与 mx 的差异 |
| ve1 构图属性名/类型与 OV extension 不一致（`create_op` 会在运行期才报错） | `ve1_ops.hpp` 集中封装，且有「构图 → 序列化 → `read_model`」的往返单测；以 OV `docs/ops/*.md` 为唯一来源 |
| `get_packed_cache_last_dim` 在两个仓库里各有一份，会漂移 | 一致性单测（与 IR 对比）；日后建议在 OV 里把它做成 dev API 或 IR 元数据，登记到 `source_ledger.md` |
| E3 链接探针失败（`streamer_base.hpp` 隐含对 `libopenvino_genai.so` 的链接依赖） | 退路：engine 自己定义 `StreamStatus` 枚举（数值与 `StreamingStatus` 相同）并在 Python/C++ 公共 API 里做一次映射 |
| 运行时依赖「同一棵构建」的 OV + extension（SONAME、握手） | §7 明确支持组合；README 与 `ImportError`/`ov::Exception` 提示；发布时用 OV 的 release 分支流程（OV extension §5.3）对应出 genai extension 的快照 |
| 转换器需要 dev package，普通用户没有 | 运行时库不依赖 dev API；转换器可单独构建、单独分发；提供预转换好的 IR |
| 迁移期间 mx 与 genai extension 两份 FlashVSR 代码漂移 | `source_ledger.md` + 约定：genai extension 稳定后，mx 删除自己的 FlashVSR 代码改为消费它（需要你确认，见 §15） |
| 公共 SDK 的 ABI：`IBaseModule` 的虚表 | 沿用 mx 的规则：新虚函数只追加在末尾；v2 不承诺跨版本二进制兼容（同一棵构建） |
| CI 里没有 GPU | GPU 测试在无 GPU 时 skip 且必须在报告中显式列出；这类 Phase 的 Gate 写「未验证」 |
| `families.yaml` 与实际代码不一致 | `check_family_isolation.py` 同时校验清单、目录、测试、样例是否齐全（对称 OV 的 `check_op_completeness.py`） |

---

## 15. 需要你确认的事项

1. 🔴 **目录与命名**：`openvino.genai/src/extension/` + `libopenvino_genai_extension.so` + 命名空间 `ov::genai::pipeline`（沿用 v1）。其中目录这一条是对 v1 的修正，原因是 F1。
2. 🔴 **不做 `ExtensionManager`/握手**：第一版是单向依赖（ext → genai 公共头）。如果你的路线图里近期要接管 `VLMPipeline`/`OmniPipeline`，需要提前做 §12.2。
3. 🔴 **YAML `type:` 名字保持与 mx 一致**，注册键为 `(module_type, model_type)`，并且样例 YAML 逐字相同。
4. 🔴 **扁平化（§4.1）**：FlashVSR 三个模块脱离多模型基类。这是迁移中工作量与风险最大的一步，需要接受「与 mx 有结构性差异」，以 PSNR 对比兜底。
5. 🔴 **转换器要使用 dev package**（`ve1` 构图需要 `ov::create_op`、`ov_ops/rms.hpp`），运行时库不需要。
6. 🔴 **强类型 `FlashVSRPipeline`** 是否进第一个 FlashVSR PR（工作量小，建议进）。
7. 🔴 **mx 与 genai extension 的长期关系**：是否在 genai extension 稳定后，让 mx 的 FlashVSR 删除自己的代码、改为消费 genai extension（这与 v1「Move-not-Copy」一致）。
8. 🟡 分支名 `xp/genai_extension_framework`、`xp/genai_extension_flashvsr`（对称 OV 的 `xp/ov_extension_framework`、`xp/ov_extension_flashvsr`）。
9. 🟡 Python 包名 `openvino_genai_extension`、wheel 名 `openvino-genai-extension`（沿用 v1）。

---

## 附录 A：v1 条目逐条处置

| v1 条目 | v2 处置 |
|---|---|
| §1 核心原则 1（单仓多目标、CPack 独立组件、默认 OFF） | ✅ 采纳（§8） |
| §1 核心原则 2（C 握手 + 纯虚 SPI） | 🔴 第一版不需要；预留（§12） |
| §1 核心原则 3（命名空间 `ov::genai::pipeline/modeling/torch_bridge`） | 🟡 采纳前两个；`torch_bridge` 推迟 |
| §1 核心原则 4（零 libtorch 链接） | ✅ 自然满足（不涉及 torch） |
| §2.1 拷问一（C vs C++） | 🟡 论证成立，但前提是存在宿主 ↔ 扩展的二进制边界；本用例没有 |
| §2.2 拷问二（in-tree） | ✅ 采纳；路径改为 `src/extension/`（F1） |
| §2.3 拷问三（命名空间） | ✅ 采纳 |
| §3.1 目录 | 🔴 修改（F1） |
| §4.1 C 握手 | 🔴 不做；OV 侧已有握手（`extension_abi.h`），本方案只在 ext ↔ OV 边界使用它 |
| §4.2 `ExtensionManager` | 🔴 不做（§12.2） |
| §4.3 显式注册 | ✅ 采纳，细化为按 family 注册（§6.2） |
| §5.1 契约 A（SPI） | 🔴 不做 |
| §5.1 契约 B（公共 C++ SDK） | ✅ 采纳，成为唯一对外契约 |
| §5.2 CMake 导出，修改 `OpenVINOGenAIConfig.cmake` | 🟡 改为独立的 `OpenVINOGenAIPipelineConfig.cmake`，不改核心 Config（G1） |
| §6 PyTorch 混合执行 | 🟡 推迟；GIL 契约用于 streamer 与 Python 模块 |
| §7 风险 A（shadow 头 ODR） | ✅ 采纳，已自然满足 |
| §7 风险 B（未导出符号、shim） | ✅ 采纳：G3 禁止使用 genai 内部符号 |
| §7 风险 C（OV fork） | ✅ 已由 OV extension 解决（G6） |
| §7 风险 D（静态初始化） | ✅ 采纳（§6.2） |
| §7 风险 E（异常穿透） | ✅ 采纳（§9.1），只在 ext ↔ OV 与 Python 边界处理 |
| §7 风险 F（pybind11 冲突） | ✅ 通过「只用 numpy 交换」规避（§9.2） |
| §7 风险 G（反向依赖腐蚀） | ✅ 采纳：G1、`check_purity.py` |
| §8 路线图 Phase 1（ExtensionManager + SPI） | 🔴 删除 |
| §8 Phase 2–4 | 🟡 重排为 §13 的 P0–P10 |

## 附录 B：与 OV extension v5 的对照

| OV extension | genai extension |
|---|---|
| `src/extension/` | `src/extension/` |
| `ENABLE_OV_RUNTIME_EXTENSION`，2 处 CMake 接线 | `ENABLE_GENAI_EXTENSION`，1 个文件内的 2 行接线 |
| 一个 `libopenvino_runtime_extension.so`，只导出 1 个符号 | 一个 `libopenvino_genai_extension.so`，只导出公共 SDK |
| `ops.yaml` | `families.yaml` |
| `ve<N>` 版本化算子 | `(module_type, model_type)` 的 family 派发 |
| `ov::create_op`（OV 不改就能加新算子） | `register_<family>`（genai 不改就能加新模型） |
| explicit-only 加载 | explicit-only 解析 OV extension 路径（§7） |
| C ABI 握手（宿主与 so 分别编译） | 不需要（同一棵构建、单向依赖）；out-of-tree family 时再引入 |
| `check_purity.py`、`check_op_completeness.py` | `check_purity.py`、`check_family_isolation.py` |
| 黑盒 / 白盒两个 gtest 可执行文件 | 同 |
| 两个 PR：framework + flashvsr | 同 |
