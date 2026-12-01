<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO GenAI Extension 终极架构设计：Composable Pipeline 与 Modeling 原生集成方案 (v1.0)

> **适用仓库**: `openvino.genai` (主干与扩展), `openvino` (底层依赖)  
> **核心组件**: `openvino_genai_extension` (动态库), `openvino_genai` (宿主主干), `openvino-genai-extension` (Python 包)  
> **状态**: Architecture Approved by @oracle  

---

## 1. Executive Summary（执行摘要与核心主张）

在生成式 AI、多模态大模型（Omni/VLM）、视频生成（Diffusion/DiT）以及具身智能（Embodied AI）快速演进的背景下，推理引擎需要兼顾**工业级发布稳定性**与**前沿复杂异构拓扑的敏捷编排与落地**。

当前，`openvino.pipeline.mx`（下文简称 `pipeline.mx`）验证了模块化声明式 Composable DAG Pipeline、多框架 Modeling（含 Native GGUF 直接构图）以及 PyTorch-OV 混合定界等核心技术。为了彻底终结“长期维护私有 Fork → 代码漂移脱管 → 重构与 Rebase 成本激增”的困境，本方案正式提出将 `pipeline.mx` 的 Pipeline 调度引擎、Experimental Modeling 及 PyTorch 混合扩展作为 **一等公民扩展 `genai_extension`** 原生集成至 upstream `openvino.genai` 仓库。

### 核心设计原则（第一性原理驱动）
1. **单仓多目标与交付物理隔离（In-Tree Monorepo + Decoupled CPack Component）**：
   `genai_extension` 源码常驻 `openvino.genai` 仓库内部，作为独立的 CMake 共享库 Target（`openvino_genai_extension`）构建；默认发布（Master Release）不包含该扩展，而针对特定客户交付时，通过 CPack 独立组件发布扩展动态库包，客户可将其直接放入 Master Release 环境实现无缝“即插即用”（Drop-in Extension）。
2. **极简 C 握手网关 + 严格 C++ 纯虚 SPI（Thin C Handshake + Disciplined Pure-Virtual SPI）**：
   在跨 DSO 边界，摒弃繁冗低效的纯 C 封装反模式，亦杜绝脆弱无约束的任意 C++ 导出；采用“单一 `extern "C"` 符号 + Standard-Layout C 结构体指纹握手（控制面）”实现 Fail-Fast 编译契约校验，配合“纯虚基类（ABC）+ 智能指针 + OpenVINO 稳定核心对象（数据面）”实现零拷贝、强类型、原生流式回调的高性能动态交互。
3. **命名空间与依赖层级绝对正交（Strict Namespace Hierarchy）**：
   坚决不使用越权的顶级 `ov::pipeline`，全面规范为 `ov::genai::pipeline`（编排引擎）、`ov::genai::modeling`（图构建）与 `ov::genai::torch_bridge`（PyTorch 桥接），根目录头文件镜像归属于 `openvino/genai/...`。
4. **PyTorch 零链接解耦（Zero Libtorch Linkage）**：
   C++ 共享库严禁静态或动态链接 `libtorch`；在 Python 编排层通过 **DLPack 规范** 实现 CPU 零拷贝与 USM 显存共享，通过独立 Python 扩展轮子与 `torch_dynamo_backends` 接入，消除编译器 ABI 与特定 PyTorch 版本的强绑定。

---

## 2. 资深架构师灵魂拷问与第一性原理深度论证

### 2.1 拷问一：接口边界选择 —— 用 C 保障 ABI 稳定，还是用 C++ 便于数据传递？

> **前提条件**：`genai_extension` 与 `genai` 保证由**相同的编译系统与工具链**构建（相同的编译器版本、CRT/libstdc++、C++17 标准以及相同的 OpenVINO 底座头文件）。

#### （1）纯 C 接口在 GenAI 领域是 Accidental Complexity（偶然复杂度反模式）
工程界常有一种机械教条：“动态库插件必须写成纯 C API”。但在以状态化、多模态、流式交互为核心的现代生成式 AI 系统中，强制纯 C 接口会引发灾难性后果：
- **数据流阻抗失配（Impedance Mismatch）**：GenAI 不仅仅传递连续 float 缓冲区，还密集交互 `ov::Tensor`、多模态特征容器、`StreamerVariant`、可打断的流式回调 `std::function<StreamingStatus(std::string)>`、`PerfMetrics`、`DecodedResults` 以及嵌套的 `ChatHistory`。
- **内存生命周期地狱**：纯 C 必须将所有复杂结构退化为不透明句柄指针（`ov_genai_tensor_t*`），为每个对象手写 `create`/`free` API。这极易因跨动态库堆分配器规则差异导致所有权混淆、内存泄露或 Double Free。
- **流式回调 Trampoline 污染**：现代 C++ 的 Lambda 闭包、捕获变量、Cancel Token 在 C 接口下必须拆解为 `void (*callback)(const char*, void* user_data)`，引入大量低效、晦涩的跳板（Trampoline）封装，全盘牺牲类型安全。
- **虚假的防御**：既然构建系统已锁定为同一编译器与标准库，纯 C 旨在防范的“跨编译器符号修饰差异”与“跨 STL 内部数据结构差异”根本不成立，反而徒增数千行极其脆弱的胶水代码。

#### （2）无约束的任意 C++ 导出同样是架构隐患
如果直接暴露带有内联（Inline）成员函数实现的具体类（Concrete Classes），或者跨动态库直接传递非虚结构体，一旦主干提交对类内私有字段做微小调整，类内存偏移量（Member Offset）即刻漂移，引发未定义行为（UB）与静默内存踩踏。

#### （3）终极解法：【C 语言入口握手网关 + 纯虚接口与智能指针（Disciplined C++ SPI）】
这正是 Linux 驱动模块、OpenVINO `ov::IPlugin` 以及 COM 接口模式的工业界最高实践：
1. **控制面（Control Plane）—— 严格 C 网关与编译指纹校验**：
   扩展库仅向外暴露唯一的 `extern "C"` 发现入口 `ov_genai_query_extension()`，其返回的是遵循 `std::is_standard_layout` 的纯 C 结构体 `ExtensionModuleInfo`。
   结构体内硬编码 `abi_major`、`abi_minor` 以及 `genai_sdk_build_fingerprint`（包含 Git SHA、Compiler Signature、CRT 标识）。在 `dlopen` 加载的第一毫秒进行字节级比对，**任何不一致直接 Fail-Fast 报错熔断**，物理封死 ABI 错配导致的内存崩溃。
2. **数据与执行面（Data Plane）—— 纯虚基类（Pure Virtual ABC）与引用计数**：
   握手通过后，双方完全通过纯虚基类指针交互（如 `std::shared_ptr<IExtensionPipeline>`）。虚函数调用（vtable）的内存布局在标准 Itanium/MSVC C++ ABI 中极其确定，各成员函数直接消费 `ov::Tensor`、`ov::AnyMap` 与 `std::function` 回调。
   - **结论**：**兼得 C 的加载安全性与 C++ 的零拷贝、强类型与高阶函数表达力。**

---

### 2.2 拷问二：代码管理形态 —— 同仓内嵌（In-Tree Monorepo）还是独立仓（Submodule）？

#### （1）Submodule 模式在工程协同上的“慢性毒药”效应
在历史开发中，使用独立仓库并挂载为 Submodule 造成了极其严重的组织内摩擦：
- **版本指针脱节与 CI 盲区**：主干 GenAI 变更了内部 Dev API，Submodule 仓库不能及时捕获破坏；扩展仓更新后，主干 CI 跑在旧指针上，形成虚假安全感。
- **Breaking Change 跨仓死锁**：演进一个核心接口需要分步跨仓提交：GenAI 提 PR 暴露 API → 等待合入发版 → 扩展仓提 PR 适配并更新 submodule → 回主干更新指针。任何一个环节受阻都会导致整条流水线停滞。
- **开发者体验恶化**：正如当前 `openvino.mx` 与 `genai.mx` 所经历的，下游开发者被迫长期维护私有 Patch，与上游主干持续漂移。

#### （2）终极解法：【`openvino.genai` 单仓内嵌，独立 CMake Target + CPack Component 物理发布隔离】
- **源码物理归属**：位于 `openvino.genai` 仓库内的 `src/cpp/src/extensions/pipeline_extension/`（或顶层 `src/cpp/src/experimental/`）。
- **独立编译目标**：定义独立的 CMake 目标 `add_library(openvino_genai_extension SHARED ...)`，受全局开关 `-DENABLE_GENAI_EXTENSION=OFF/ON` 控制（默认关闭）。
- **CPack 发布构件解耦**：
  - 官方默认 Master Release：`-DENABLE_GENAI_EXTENSION=OFF`，或者即使编译也仅打包 `COMPONENT core_genai`。
  - 扩展发布（Extension Package）：启用构建并打包 `COMPONENT genai_extension`，生成物理独立的 `libopenvino_genai_extension.so`（或 `.dll`）。
- **核心第一性原理收益**：
  1. **原子化提交（Atomic Evolution）**：内部接口变更与扩展库适配在同一个 PR 中原子完成，CI 门禁在合入前即可发现违规，根绝接口漂移。
  2. **天然同一编译环境**：完全由同一份 CMake 顶层配置驱动，自动继承相同的编译器参数、优化级别与链接选项。
  3. **零成本毕业晋升（Move-not-Copy）**：未来成熟的模块晋升为主干标准能力时，仅需同仓内做目录搬迁（`git mv`），无需繁重的跨仓历史迁移与依赖重构。

---

### 2.3 拷问三：命名空间 —— 保留 `ov::pipeline` 还是升级为 `ov::genai::pipeline`？

经与架构委员会（@oracle）深度审视与第一性原理确认：**坚决杜绝在 GenAI 仓库内使用顶级 `ov::pipeline`。**

1. **命名空间主权归属（Ownership Hierarchy）**：
   在 OpenVINO 生态中，顶级 `ov::` 命名空间所有权专属于底层推理引擎核心（`openvino` Core），其下挂接 `ov::pass`、`ov::op`、`ov::frontend` 等。上层 `openvino.genai` 仓库在顶级注入 `ov::pipeline` 属于命名空间越权（Namespace Squatting），一旦底层 OpenVINO Core 未来自行引入图级 pipeline 原语，将引发灾难性的符号污染，这在上游 PR 审查中必然且理应被否决。
2. **严禁在符号中嵌入分发模式属性（No Packaging Words in Symbol）**：
   命名空间中**不得包含** `extension` 或 `experimental`（例如严禁使用 `ov::genai::extension::pipeline`）。分发形态（打包方式）是运维属性，而不是代码领域模型（Domain Model）。当该架构未来成熟晋升为主线骨干时，若符号带了 `extension`，将破坏全量下游消费者的源码与 ABI 兼容性。成熟度由文档、CPack 组件名及显式宏标注，符号本身应直达本质。
3. **架构拆分与规范表**：

| 能力域 | C++ 命名空间 | 头文件根路径（Install Tree） | 架构职责界定 |
|---|---|---|---|
| Composable DAG 引擎与原子模块 | `ov::genai::pipeline` | `openvino/genai/pipeline/` | 声明式 DAG 调度、`IBaseModule`、张量流通道 |
| 多框架/多模态图构建 | `ov::genai::modeling` | `openvino/genai/modeling/` | Qwen3-Omni、Minimax、Native GGUF 符号图程序化重构 |
| PyTorch 桥接适配器 | `ov::genai::torch_bridge` | `openvino/genai/torch_bridge/` | DLPack 转换、PyTorch DAG Node 适配（**严禁命名为 `torch`**） |

> **规避 C++ 名字隐藏陷阱**：严禁在 `ov::genai` 下设立 `namespace torch`，否则在该命名空间内引用外部 `torch::Tensor` 时，C++ 名字查找规则会优先将其解析为局部 `ov::genai::torch`，引发静默编译中断。

---

## 3. 总体架构拓扑与目录组织

### 3.1 仓库源码拓扑（In-Tree Layout）

```text
openvino.genai/
├── src/
│   ├── cpp/
│   │   ├── include/openvino/genai/               <-- 现有核心公共头文件
│   │   │   ├── llm_pipeline.hpp
│   │   │   ├── vlm_pipeline.hpp
│   │   │   └── ...
│   │   ├── src/
│   │   │   ├── llm/
│   │   │   ├── visual_language/
│   │   │   ├── extension_manager/                 <-- [新增] 核心主干内部的扩展 SPI 动态加载器
│   │   │   │   ├── extension_manager.hpp
│   │   │   │   └── extension_manager.cpp
│   │   │   └── extensions/                        <-- [新增] 扩展源码根目录 (独立编译目标)
│   │   │       └── pipeline_extension/
│   │   │           ├── include/openvino/genai/    <-- 扩展公共头文件 (安装时发布)
│   │   │           │   ├── pipeline/
│   │   │           │   │   ├── module_base.hpp
│   │   │           │   │   ├── pipeline.hpp
│   │   │           │   │   └── ...
│   │   │           │   ├── modeling/
│   │   │           │   │   ├── model_family.hpp
│   │   │           │   │   └── ...
│   │   │           │   └── torch_bridge/
│   │   │           ├── src/
│   │   │           │   ├── engine/                <-- 承载原 pipeline.mx 的 engine 核心
│   │   │           │   ├── modules/               <-- 承载各类原子模块
│   │   │           │   ├── modeling/              <-- 承载多模态与 GGUF modeling
│   │   │           │   └── spi_entry.cpp          <-- 导出 ov_genai_query_extension C 入口
│   │   │           └── CMakeLists.txt
│   └── python/
│       ├── openvino_genai/                        <-- 主干标准 Python 包
│       └── openvino_genai_extension/              <-- 扩展 Python 包 (独立 wheel 源码)
│           ├── py_pipeline.cpp                    <-- pybind11 模块绑定
│           └── torch_bridge.py                    <-- DLPack 与 PyTorch 混合执行胶水层
```

---

## 4. 跨 DSO 交互与 SPI 规范（The SPI Protocol）

### 4.1 C 握手与指纹熔断（Wire-Level Handshake）

在扩展库 `libopenvino_genai_extension.so` 中，向外暴露唯一无修饰的 C 符号：

```cpp
// openvino/genai/pipeline/extension_abi.h
#pragma once
#include <stdint.h>

#define OV_GENAI_EXTENSION_ABI_MAJOR 1
#define OV_GENAI_EXTENSION_ABI_MINOR 0
#define OV_GENAI_EXTENSION_ENTRY_SYMBOL "ov_genai_query_extension"

#ifdef _WIN32
#  define OV_GENAI_EXTENSION_EXPORT __declspec(dllexport)
#else
#  define OV_GENAI_EXTENSION_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 标准布局 C 描述结构体
struct ExtensionModuleInfo {
    uint32_t abi_major;                 // 必须 == 宿主 MAJOR
    uint32_t abi_minor;                 // 必须 <= 宿主 MINOR
    const char* sdk_build_fingerprint;  // 编译指纹字符串 (包含 Git commit, Toolchain, CRT)
    const char* module_name;            // "openvino_genai_pipeline_extension"
    const char* module_version;         // 语义化版本号
    
    // 扩展工厂构造函数指针 (C 边界不传递异常)
    void* (*create_pipeline_factory)();
};

OV_GENAI_EXTENSION_EXPORT const struct ExtensionModuleInfo* ov_genai_query_extension();

#ifdef __cplusplus
}
#endif
```

### 4.2 运行时动态服务发现（ExtensionManager in Master GenAI）

在 `openvino_genai` 核心主干中，引入 `ExtensionManager` 单例服务，用于在运行时动态发现并挂载扩展库：

```text
┌────────────────────────────────────────────────────────────┐
│                    Master openvino_genai                   │
│                                                            │
│   ov::genai::LLMPipeline("path/to/model")                  │
│       │                                                    │
│       ▼                                                    │
│   ExtensionManager::get_instance().try_get_factory()       │
│       ├── 1. 扫描当前共享库同级目录 / LD_LIBRARY_PATH       │
│       ├── 2. dlopen("libopenvino_genai_extension.so")      │
│       ├── 3. dlsym("ov_genai_query_extension")             │
│       ├── 4. Fingerprint 严格对齐核验                       │
│       │      (不匹配 -> 打印明确日志并熔断抛出异常)         │
│       └── 5. 获得 IExtensionPipelineFactory 纯虚指针       │
└─────────────────────────────┬──────────────────────────────┘
                              │
                              ▼ [纯虚 C++ SPI 接口调用]
┌────────────────────────────────────────────────────────────┐
│           libopenvino_genai_extension.so                   │
│                                                            │
│   IExtensionPipelineFactory::create_pipeline(...)          │
│       └── 实例化 Composable Pipeline 调度引擎与内部模块     │
└────────────────────────────────────────────────────────────┘
```

### 4.3 显式初始化规避静态构造析构陷阱（Explicit Module Registration）

`pipeline.mx` 既有实现中依赖 `PIPELINE_REGISTER_MODULE` 宏展开的静态全局对象构造函数。在跨 DSO 的动态加载（`dlopen(..., RTLD_LOCAL)`）或静态归档链接场景下，静态初始化常被连接器剥离或产生不可预测的初始化顺序。

**终极重构契约**：
扩展库在 `create_pipeline_factory()` 入口被触发时，**显式调用内部引导函数** `register_builtin_modules()`，将所有内置原子模块显式注册到扩展注册表，杜绝隐式静态初始化的不确定性。

---

## 5. 公共 API、CMake 构件导出与双重契约设计

### 5.1 双重消费契约（Two Explicit Contracts）

必须在架构上明确区分两类消费路径，防止概念混淆：

1. **契约 A：GenAI 宿主核心 → 扩展库（SPI 契约）**：
   - 完全基于 `dlopen` + C 握手 + 纯虚基类接口。
   - `openvino_genai` 在**编译构建期绝对不链接** `openvino_genai_extension`，物理上禁止逆向依赖。
2. **契约 B：下游终端应用 → 扩展库（Public C++ SDK 契约）**：
   - 开发者直接在其 C++ 工程中 `#include <openvino/genai/pipeline/pipeline.hpp>`。
   - 在 CMake 中显式声明链接 `target_link_libraries(my_app PRIVATE openvino::genai::pipeline)`。
   - 享受完整的现代 C++ 强类型声明、类构建器与编译期语法检查。

### 5.2 CMake 发现与导入目标（Downstream CMake Integration）

遵循 OpenVINO 统一风格设计 CMake 导出：

```cmake
# 客户端 CMakeLists.txt 示例
find_package(OpenVINOGenAI REQUIRED COMPONENTS Pipeline)

add_executable(my_pipeline_app main.cpp)
target_link_libraries(my_pipeline_app PRIVATE 
    openvino::genai::pipeline
    openvino::genai::modeling
)
```

**实现机制**：
- 核心包安装 `OpenVINOGenAIConfig.cmake`，其中包含：
  ```cmake
  # 尝试可选加载扩展包 targets
  include("${CMAKE_CURRENT_LIST_DIR}/OpenVINOGenAIPipelineTargets.cmake" OPTIONAL)
  
  if(TARGET openvino::genai::pipeline)
      set(OpenVINOGenAI_Pipeline_FOUND TRUE)
  else()
      set(OpenVINOGenAI_Pipeline_FOUND FALSE)
  endif()
  ```
- `OpenVINOGenAIPipelineTargets.cmake` **仅由 `genai_extension` CPack 组件分发与安装**。若客户仅安装了 Master Release，`Pipeline` 组件自然报告 Not Found，逻辑完全自洽。
- 该 Targets 文件在导入时会断言 `OpenVINOGenAI_VERSION` 严格一致，防止不同版本间的混用。

---

## 6. PyTorch 混合执行与精度定界体系（PyTorch Extension Architecture）

### 6.1 Libtorch 零链接红线（Zero Libtorch Linkage Rule）

**硬性架构铁律**：**`openvino_genai_extension` 动态库中绝不包含对 `libtorch` 的任何直接符号链接。**
- PyTorch C++ 库强制绑定特定的编译器 ABI 标志（`_GLIBCXX_USE_CXX11_ABI`）及具体的 PyTorch 小版本，体积臃肿（数百 MB）。如果将其链接到 GenAI 核心库或扩展库中，将直接把整个分发体系绑定到特定 PyTorch 环境上。

### 6.2 分层架构与 DLPack 零拷贝数据交换

PyTorch 混合执行完全在 **Python 编排层** 闭环：

```text
┌─ Python 运行时环境 ────────────────────────────────────────────────────────┐
│                                                                            │
│   import torch                                                             │
│   import openvino.genai.pipeline as ov_pipe                                │
│                                                                            │
│   # 1. 混合 DAG 编排                                                       │
│   pipeline = ov_pipe.Pipeline("hybrid_pipeline.yaml")                      │
│                                                                            │
│   # 2. 注册 PyTorch 原生 Module 作为 DAG 节点                             │
│   pipeline.register_py_module("VisionBackbone", TorchVisionModule())       │
│                                                                            │
│   # 3. 边界处基于 DLPack 零拷贝数据交接 (Zero-Copy)                        │
│   #    ov::Tensor <──[DLPack / Shared Memory]──> torch.Tensor              │
└────────────────────────────────────────────────────────────────────────────┘
```

1. **张量数据交接协议**：
   - CPU 侧：通过标准的 **DLPack** 规范（`torch.from_dlpack(...)` 与 OpenVINO 的外部内存指针封装），在 Python 侧实现物理内存完全共享的零拷贝传递。
   - GPU 侧：基于 USM（Unified Shared Memory）指针在同一显存上下文中穿透，避免昂贵的 CPU-GPU 回拷。
2. **多线程与 GIL（Global Interpreter Lock）安全契约**：
   - DAG 内部工作线程在进入 Python/Torch 节点之前，**必须显式获取 GIL**（`py::gil_scoped_acquire`）。
   - C++ 原生模块并发执行与主 `pipeline.run()` 在进入等待时，**必须显式释放 GIL**（`py::gil_scoped_release`），彻底根除死锁隐患并确保原生 C++ 流水线不被 Python 解释器串行化。
3. **`torch.compile` 对接**：
   - 通过 Python 标准的 `entry_points` 机制注册 `torch_dynamo_backends`，与 OpenVINO 原生 `torch.compile` 基础设施对齐，定位在端到端复合多阶段系统的跨模型精度定界（Teacher Forcing）。

---

## 7. 潜在重大风险清障与迁移必达项（Risk Clearance Plan）

在将代码从 `openvino.pipeline.mx` 搬入 upstream `openvino.genai` 时，以下 7 个技术债务与结构性风险必须优先清除：

### 风险 A：重复头文件导致的 ODR（One Definition Rule）违规 【极高】
- **现状缺陷**：`pipeline.mx` 当前维护了 10 个“upstream-shadow”头文件（镜像覆盖了 GenAI 原有的类定义）以及 `genai_types.hpp` 等复制类型。
- **治理要求**：合入单仓后，同一工程中出现两份同名类是严重的 ODR 未定义行为。必须**全盘物理剔除所有复制的 shadow 头文件**，直接使用并包含 GenAI 原生类型；对于 GenAI 缺失的接口，通过正向 PR 为原生类扩充能力。

### 风险 B：穿透依赖 GenAI 未导出内部符号 【高】
- **现状缺陷**：Pipeline 的部分模块需要访问 GenAI 内部的 Tokenizer 辅助函数、采样器状态及内部 Pass。
- **治理要求**：在 upstream GenAI 核心中引入受限且严格记录的 `OPENVINO_GENAI_INTERNAL_API` 导出宏；或将共享辅助函数下沉至独立的纯静态辅助目标，严禁使用符号 hack 机制（如 `genai_hidden_symbols_shim.cpp` 必须彻底废弃）。

### 风险 C：依赖 OpenVINO 底层 Fork（`mx` 影子代码） 【致命】
- **现状缺陷**：如果 Modeling 内部依赖未合入上游 OpenVINO Core 的私有算子或 GPU Kernel，所谓的“直接在 Master Release 运行”即为伪命题。
- **治理要求**：所有专有块量化算子（如 Native GGUF GEMM）必须首先通过独立 PR 进入 `openvino/src/core/include/openvino/op/` 或通过标准的 `ov::Extension` 扩展机制动态注册，绝不允许将不可落地的私有底层符号作为隐性依赖。

### 风险 D：全局静态初始化的生命周期丢失 【中】
- **现状缺陷**：模块工厂通过静态全局实例的构造函数注册。
- **治理要求**：改为在 SPI 工厂创建时显式调用 `register_builtin_modules()`，杜绝符号剥离与链接顺序不确定性。

### 风险 E：跨 DSO 异常穿透导致的未定义行为 【中】
- **现状缺陷**：不同模块抛出异构异常。
- **治理要求**：`extern "C"` 发现入口严禁任何 C++ 异常越界抛出（内部用 `try-catch` 包裹并返回错误码/空指针）；C++ SPI 内部的所有工程异常统一继承自公共基类 `ov::Exception`，确保下游消费者的既有 `catch (const ov::Exception&)` 具备完全的异常捕获能力。

### 风险 F：pybind11 内部环境冲突 【中】
- **现状缺陷**：不同模块若使用不一致的 pybind11 版本构建，会导致跨模块传递 `ov.Tensor` 时出现 RTTI 类型识别失败。
- **治理要求**：在 In-Tree 构建中强制共享相同的 pybind11 依赖与 `PYBIND11_INTERNALS_VERSION`，并在自动化测试中增加跨模块张量穿透的 Smoke Test。

### 风险 G：反向依赖腐蚀防范 【低】
- **治理要求**：将既有的 `scripts/check_architecture.py` 规则移植为 upstream CI 自动化门禁，刚性验证：
  1. `openvino_genai` 核心源码绝不物理引用 `openvino/genai/pipeline/*`。
  2. 扩展库对核心库的调用只经过公共头文件和声明的 Dev API。

---

## 8. 实施路径路线图（Phase-by-Phase Roadmap）

```text
Phase 1: 基础设施与契约前置 (PR 1~2)
├── OpenVINO Core: 合入专用算子/GGUF Frontend 依赖
└── OpenVINO GenAI: 引入 ExtensionManager 与 SPI 纯虚基类定义

Phase 2: 源码内嵌与架构净化 (PR 3~4)
├── 剔除所有 upstream-shadow 头文件与 hidden symbol shim
├── 在 openvino.genai/src/cpp/src/extensions/ 下接入 pipeline 引擎与 modeling
└── 命名空间全量对齐至 ov::genai::pipeline 与 ov::genai::modeling

Phase 3: 编译系统与打包解耦 (PR 5)
├── CMakeLists.txt 增加 ENABLE_GENAI_EXTENSION 开关 (默认 OFF)
└── CPack 配置组件化分离: core_genai vs genai_extension

Phase 4: Python 扩展与 PyTorch 定界闭环 (PR 6)
├── 构建独立的 openvino-genai-extension Python wheel
├── 接入 DLPack 零拷贝数据传递机制
└── 注入 torch_dynamo_backends 扩展点
```

---

## 9. 结论

本方案摒弃了一切历史包袱与临时 Hack 手段，在架构第一性原理上实现了三个终极统一：
1. **工程治理的统一**：告别多仓 Submodule 漂移泥潭，全面归并至 upstream 单仓，通过独立构建 Target 与 CPack 构件解耦分发。
2. **接口机制的统一**：以极简的 C-Handshake 筑牢加载期 Fail-Fast 防线，以优雅纯粹的 C++ SPI 释放零拷贝与现代面向对象的多模态编排生产力。
3. **命名空间与生态的统一**：顺应 `ov::genai::pipeline` 规范，实现与 upstream OpenVINO 架构体系的天然血脉融合。
