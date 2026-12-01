<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO Runtime Extension 终极架构设计：全栈解耦扩展与 Dev API 原生集成方案 (v2.1)

> **文档定位**: 资深架构师第一性原理重构方案（彻底淘汰临时 `experimental` 宏注入路径）  
> **适用仓库**: `openvino`（底层推理运行时与硬件插件）, `openvino.genai`（上层编排与生成式引擎）  
> **核心组件**: `openvino_runtime_extension`（Runtime 扩展）, `openvino_genai_extension`（GenAI 扩展）  
> **架构状态**: Architecture Approved by @oracle (Conditional fixes fully reconciled into v2.1)  

---

## 1. Executive Summary（执行摘要与核心主张）

在复杂多模态大模型（Omni/VLM/DiT）、端到端异构加速以及前沿专有硬件指令（如 Intel GPU CM 块稀疏注意力算子、定制量化 GEMM）快速演进的背景下，OpenVINO 需要一套兼顾**工业级发布基准稳定性**与**全栈算子/硬件内核敏捷使能**的现代扩展架构。

此前在 `experimental_path_ov_rt` 分支中探索的“宏开关编译期注入方案”（`#if defined(OPENVINO_EXPERIMENTAL)` 穿透修改 `src/core/src/opsets/opset.cpp` 和 `src/plugins/intel_gpu/src/plugin.cpp`）属于阶段性工程妥协，严重违背了**开闭原则（Open-Closed Principle, OCP）**，导致核心代码与硬件插件充斥着条件编译死锁、构建依赖倒置和隐式侵入风险。

**本方案正式确立将 `experimental` 临时路径彻底淘汰，升级为面向未来的第一公民级扩展架构：【OpenVINO Runtime Extension 体系 (v2.1)】**。

### 核心架构主张（第一性原理驱动）
1. **两仓独立内嵌，物理边界绝对正交（In-Tree Monorepos with Zero Cross-Extension Linkage）**：
   - `runtime_extension` 常驻 `openvino` 仓库，是 upstream runtime 的一部分；
   - `genai_extension` 常驻 `openvino.genai` 仓库，是 upstream genai 的一部分；
   - **红线铁律**：`genai_extension` 严禁直接链接或调用 `runtime_extension`！两套扩展在物理、编译与符号层面彻底解耦。
2. **两态算子演进与 Dev API 统一暴露（Dual-State Op Definition & Dev API Exposure）**：
   - **新算子由 Runtime Extension 定义**：`runtime_extension` 不仅提供硬件内核加速，更具备**定义全新算子**（AST节点、Shape推导、Type校验、属性访问、CPU Reference）的完备能力；
   - **连接至 Runtime 并注册为 Internal Op**：当 `runtime_extension` 连接到 runtime library（In-Tree 编译链接或 DSO 动态加载）后，其定义的新算子自动注册进 Core 的 `internal op` 注册表（`InternalOpsetRegistry`）；
   - **Dev API 统一门面赋能 GenAI**：Core 通过 Dev API 将这些 `internal ops` 统一暴露给 GenAI。上层 `genai_extension` 仅依赖并消费 Core 的 Dev API，即可创建并编排新算子节点，实现“扩展增算子、Core 统发布、GenAI 零依赖调用”的终极闭环。
3. **扩展既有 `ov::Extension` 体系而非制造分裂（Extend, Don't Fork, Core's Extension System）**：
   复用核心成熟的 `ov::Extension` 根基类与 `OPENVINO_CREATE_EXTENSIONS` 动态库生命周期追踪（`ov::SoPtr`），新增 `KernelProviderExtension` 与 `PassExtension` 子类，彻底补齐历史遗留的“有图无核”致命缺陷。
4. **两阶段插件内核使能模式（Two-Level Plugin Kernel Strategy）**：
   - **Level 1（当前主线）**：对于团队自主研发的核心硬件算子（如 GPU CM SDPA），直接作为标准实现常驻 `intel_gpu` 插件内部，物理删除所有 `#ifdef`，完全基于运行期硬件能力（CM/XMX 支持）协商激活；
   - **Level 2（面向未来外部扩展）**：在插件侧提供不泄露 cldnn 内部结构的狭义内核级 SPI（源码、JIT 编译选项、参数绑定与全局线程分派），支持以 Drop-in DSO 方式注入第三方内核。
5. **Core 级自动服务发现与单例注入（Automatic Discovery & ICore Dependency Injection）**：
   上层应用与 GenAI 严禁手动链接或感知扩展动态库。通过 Core 统一扫描目录或 manifest 自动 `dlopen`，通过 `ICore` 依作用域注入硬件插件，单次绑定冻结，并发只读无锁。

---

## 2. 资深架构师灵魂拷问与第一性原理深度论证

### 2.1 拷问一：为什么必须彻底淘汰 `experimental` 宏注入？

#### （1）`#ifdef OPENVINO_EXPERIMENTAL` 是典型的架构负债
- **单一定义规则（ODR）破坏**：不同编译单元开启/关闭宏导致类内成员偏移漂移，静默造成堆破坏与未定义行为（UB）。
- **侵入式代码污染**：算子加入需要在 `src/core/src/opsets/opset.cpp` 和 `intel_gpu/src/plugin.cpp` 等多处打洞。
- **构建脆弱性与黑盒掩盖**：审查中发现的 **P0-OV-1 致命缺陷**——`kernels_db_gen.py` 在找不到头文件时静默替换为空字符串，导致宏 `REG_M` 被引用 70 次定义 0 次。由于 CI 机器缺乏 Intel GPU 硬件，单测跳过完全掩盖了崩溃缺陷。

#### （2）第一性原理裁决：开闭原则（OCP）与语义内核分离
- 算子类型是 OpenVINO 表达图的词汇表。词汇表应当是主干的核心基础能力（归入 `ov::op::internal`）。
- 硬件执行是多态实现。主干框架对外部实现的注入必须开放（纯虚 SPI），对修改关闭（零 `#ifdef`）。

---

### 2.2 拷问二：Runtime Extension 与 GenAI Extension 的边界与跨仓通信

> **硬性架构铁律**：`genai_extension` 严禁直接链接 `runtime_extension`。

#### 1. 阻断级陷阱拆解（Blocking Hazard Analysis）
如果随意允许 `genai_extension` 直接链接底层扩展动态库：
- **符号强耦合死穴**：一旦 GenAI 源码中直接 `#include <openvino/runtime/extension/...>` 并调用具体算子构造函数，GenAI 必须在 CMake 中显式声明 `target_link_libraries(... openvino_runtime_extension)`。这直接打破了“分层解耦”红线，导致底层扩展的任何小版本 ABI 变更都会向上波及 GenAI。
- **动态库加载顺序死锁**：若应用直接加载 GenAI，而 GenAI 静态依赖未初始化的底层私有扩展，极易触发跨库静态对象初始化顺序颠倒（Static Initialization Order Fiasco）。

#### 2. 终极解法：Runtime Extension 注册 Internal Op 并通过 Dev API 暴露给 GenAI
我们必须支持 **“Runtime Extension 具备定义全新算子的完备能力，且连接到 Runtime 后通过 Dev API 暴露给 GenAI”**。存在两种完美解耦的物理落地路径：

```text
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                              Repository: openvino.genai                                │
 │                                                                                        │
 │   ┌────────────────────────────────────────────────────────────────────────────────┐   │
 │   │                           openvino_genai_extension                             │   │
 │   │  • ov::genai::pipeline (Composable DAG Engine)                                 │   │
 │   │  • ov::genai::modeling (调用 Core Dev API 构图，零链接 runtime_extension!)       │   │
 │   └───────────────────────────────────────┬────────────────────────────────────────┘   │
 └───────────────────────────────────────────┼────────────────────────────────────────────┘
                                             │ 统一仅依赖与消费 Core Dev API 门面
                                             ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                                 Repository: openvino                                   │
 │                                                                                        │
 │   ┌────────────────────────────────────────────────────────────────────────────────┐   │
 │   │                 OpenVINO Core Dev API Surface (libopenvino.so)                 │   │
 │   │                                                                                │   │
 │   │   • 静态强类型入口: include/openvino/op/internal/*.hpp                         │   │
 │   │   • 动态统一门面: ov::op::internal::create_op("OpName", inputs, attrs)         │   │
 │   │   • 内部算子注册总线: ov::opset::InternalOpsetRegistry                         │   │
 │   └───────────────────────────────────────▲────────────────────────────────────────┘   │
 │                                           │ 连接至 Runtime Library 并注册              │
 │   ┌───────────────────────────────────────┴────────────────────────────────────────┐   │
 │   │                         openvino_runtime_extension                             │   │
 │   │                                                                                │   │
 │   │   • 算子定义源头: 新增 BlockSparseAttention, DraftBlockMask 语义与推导实现      │   │
 │   │   • 注册机制: 链接入 runtime 库时自注册入 internal op，或经由 OpExtension 注入   │   │
 │   │   • 硬件加速: KernelProviderExtension (GPU CM SDPA / CPU JIT 内核)             │   │
 │   └────────────────────────────────────────────────────────────────────────────────┘   │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

- **路径 A（In-Tree 编译连接至 Runtime Library）**：
  当开启 `-DENABLE_OV_RUNTIME_EXTENSION=ON` 时，`openvino_runtime_extension` 的算子源文件作为扩展模块直接连接到核心运行时库 `libopenvino.so`（或作为紧密伴侣库与其统一导出）：
  - 算子定义在 `ov::op::internal::*` 命名空间中；
  - 核心安装表面提供安装级内部算子头文件（`include/openvino/op/internal/<new_op>.hpp`）；
  - `libopenvino.so` 导出其动态符号；
  - `openvino.genai` 仅需包含该内部头文件并链接 `openvino::runtime`，即可享受完整的强类型构造与编译期类型校验，符号完全由核心库闭环，**GenAI 依然完全零链接 `openvino_runtime_extension`**！

- **路径 B（运行时动态加载独立扩展 DSO）**：
  当扩展作为独立 `.so` 动态加载（Drop-in 模式）时：
  - 扩展库通过标准的 `ov::OpExtension` 将新算子元数据与抽象节点工厂注入 Core 的 `InternalOpsetRegistry`；
  - Core Dev API 提供动态算子创建网关：`ov::op::internal::create_op("BlockSparseAttention", inputs, attrs)`；
  - GenAI Modeling 既可按动态工厂方式无感创建节点，也可通过 Dev API 的轻量代理（Proxy Node）调用，底层彻底向 GenAI 隐藏了扩展的动态库句柄。

---

### 2.3 拷问三：新算子仅有 GPU 插件实现、无 CPU Reference / evaluate 时，架构如何优雅闭环？

在硬件原生前沿优化（如 Intel GPU CM SDPA、XMX 脉动阵列核、专有量化 GEMM）中，开发者常常只编写了针对 GPU 的硬件指令实现，**并未提供、甚至物理上无法提供 CPU Reference evaluate**。

#### 1. OpenVINO 核心规范第一性原理：CPU Reference 绝非必选项
在 OpenVINO 的图计算设计中：
- 算子节点（`ov::Node` / `ov::op::Op`）的最低强制契约仅为 **图拓扑与元数据推导**（即 `validate_and_infer_types()` 与 `clone_with_new_inputs()`）。
- 主机端计算函数 `evaluate()` 与 `has_evaluate()` 在基类中**默认即为 `false`**。
- **常量折叠（Constant Folding）安全守护**：在 Core 的预编译优化 Pass 中，Pass 会首先调用 `node->can_constant_fold(...)`，检测到 `has_evaluate() == false` 时会**自动优雅跳过该节点的折叠**，保留在图拓扑中交由下游设备插件执行，绝不会触发异常崩溃。

#### 2. 设备能力协商（query_model）与设备独占调度流
当新算子仅提供 GPU 内核实现时，引擎通过标准插件生命周期进行精确定界：

```text
                                  ov::Model (包含 BlockSparseAttention)
                                                 │
                        ┌────────────────────────┴────────────────────────┐
                        ▼ compile_model(..., "GPU")                       ▼ compile_model(..., "CPU")
       ┌──────────────────────────────────────────────┐  ┌──────────────────────────────────────────────┐
       │             Intel GPU Plugin                 │  │             Intel CPU Plugin                 │
       │                                              │  │                                              │
       │  1. 查询 GpuKernelRegistry: 命中 CM 内核      │  │  1. 查询 CPU 算子映射表: 未注册              │
       │  2. query_model: 报告完全支持 (SUPPORTED)    │  │  2. query_model: 报告不支持 (UNSUPPORTED)    │
       │  3. JIT 编译并绑定显存上下文, 顺利生成执行图 │  │  3. Fail-Fast 抛出确定性诊断异常:           │
       │  4. 结果: 【GPU 编译与运行成功】              │  │     "Op 'BlockSparseAttention' is only     │
       └──────────────────────────────────────────────┘  │      supported on GPU via Runtime Extension" │
                                                         └──────────────────────────────────────────────┘
```

#### 3. 异构调度（HETERO / AUTO）的天然增益
在复杂多模型流水线或混合设备执行（如 `HETERO:GPU,CPU`）中：
- OpenVINO 的图切分引擎（Graph Subpartitioner）会自动调用各插件的 `query_model`；
- `BlockSparseAttention` 因仅在 GPU 插件中登记了内核，会被**自动切分子图并绑定至 GPU 执行**；
- 依赖其输出的其他通用算子可以透明路由至 CPU，从而无需人工干预即可在混合执行环境中达成最优拓扑编排。

---

### 2.4 拷问四：扩展既有 `ov::Extension` 还是建立第二套系统？

OpenVINO 核心已经拥有经过工业界长期检验的 `ov::Extension` 机制（`src/core/include/openvino/core/extension.hpp`）：
- 拥有 `OPENVINO_CREATE_EXTENSIONS` 动态库入口；
- 拥有完善的动态库句柄生命周期管理（`ov::SoPtr`，析构时自动递减引用计数）；
- 原生支持 `OpExtension` 与前端 `ConversionExtension`。

**第一性原理裁决：坚决拒绝在 Core 外部重复制造第二套独立的 Extension 轮子。**  
历史遗留的核心缺陷仅仅是 **“`ov::Extension` 无法将内核送达硬件插件”**。因此，最优雅、对既有代码侵入最小的做法是**扩充 `ov::Extension` 的多态类型矩阵**，新增：
1. `ov::KernelProviderExtension`：专门承载硬件执行内核提供逻辑；
2. `ov::PassExtension`：专门承载图级优化/融合变换 Pass。

而原草案中冗余的 `IFrontendProvider`（已被既有 `ConversionExtension` 覆盖）和 `IResourceProvider`（已被既有 `RemoteContext`/`RemoteTensor` 覆盖）坚决剔除，严格遵循奥卡姆剃刀原则与 YAGNI 原则。

---

## 3. 插件内核 SPI 与两阶段落地体系（Plugin Kernel Strategy）

### 3.1 为什么不能直接将 GPU 内部 Primitive 暴露为 SPI？

在初始设计中，曾设想在 SPI 中暴露 `register_primitive_factory(..., PrimitiveFactory)`：
- **致命缺陷**：`Primitive`、`cldnn::program`、`primitive_inst` 是 Intel GPU 插件高度特化的内部私有类型。
- 如果将这些类型作为 SPI 头文件暴露给扩展动态库编译，扩展动态库将直接绑定 GPU 插件的私有内存布局。一旦插件内部重构类字段，跨动态库的结构体偏移漂移将导致灾难性的内存踩踏，重新引入 ODR 风险！

### 3.2 终极两阶段策略（Two-Level Architecture）

```text
 ┌────────────────────────────────────────────────────────────────────────┐
 │ Level 1: 核心自主研发内核（当前 FlashVSR CM SDPA 生产落地）             │
 │                                                                        │
 │ • 物理归属: 源码常驻 src/plugins/intel_gpu/src/plugin/ops/             │
 │ • 无宏纯净: 彻底删除 #if defined(OPENVINO_EXPERIMENTAL)               │
 │ • 协商机制: 编译期无条件编译，运行期由 GPU DeviceCaps (CM/XMX) 动态协商 │
 └────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼ 面向未来第三方外置内核扩展演进
 ┌────────────────────────────────────────────────────────────────────────┐
 │ Level 2: 狭义硬件内核 SPI（KernelProviderExtension + GpuKernelRegistry）│
 │                                                                        │
 │ • 接口形态: 仅暴露标准类型 (ov::Tensor, ov::PartialShape, KernelSource)│
 │ • 注册语义: 纯源码/SPIR-V 注入 + JIT 构建参数 + 参数绑定索引          │
 │ • 绝对隔离: 外部动态库 0 引用 cldnn 内部私有头文件                     │
 └────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 全栈扩展核心 SPI 接口定义（The Pure-Virtual Extension SPI）

### 4.1 核心扩展类定义（基于既有 `ov::Extension` 派生）

在 `openvino/runtime/extension/kernel_provider_extension.hpp` 中新增纯虚扩展类型：

```cpp
// src/inference/dev_api/openvino/runtime/dev/kernel_provider_extension.hpp
#pragma once
#include "openvino/core/extension.hpp"
#include <string>
#include <memory>

namespace ov {

/**
 * @brief 插件内核扩展纯虚基类
 */
class OPENVINO_API KernelProviderExtension : public Extension {
public:
    OPENVINO_RTTI("KernelProviderExtension", "0", Extension);
    ~KernelProviderExtension() override = default;

    // 目标硬件设备标识 ("GPU", "CPU", "NPU")
    virtual const char* get_target_device() const noexcept = 0;

    // 通用接口查询协议 (COM-Style，彻底杜绝跨 DSO RTTI / dynamic_cast 失败)
    virtual const void* query_interface(const char* interface_id, uint32_t version) const noexcept = 0;
};

} // namespace ov
```

### 4.2 GPU 狭义内核注册接口（IGpuKernelRegistry）

```cpp
// src/plugins/intel_gpu/dev_api/openvino/runtime/gpu/gpu_kernel_registry.hpp
#pragma once
#include <stdint.h>
#include <string>

namespace ov::intel_gpu {

/**
 * @brief 插件暴露的狭义内核注册接口 (零 cldnn 私有头文件泄露)
 */
class IGpuKernelRegistry {
public:
    virtual ~IGpuKernelRegistry() = default;

    // 注册自定义 JIT 源码内核 (OpenCL / CM)
    virtual bool register_jit_kernel(
        const char* op_type_name,
        const char* kernel_entry_name,
        const char* kernel_source_code,
        const char* compilation_flags) noexcept = 0;
};

} // namespace ov::intel_gpu
```

---

### 4.3 跨 DSO 握手与生命周期守卫（Handshake & Lifetime Protocol）

动态库向外暴露的核心 C 入口采用工业级安全契约：

```cpp
// openvino/runtime/extension/extension_abi.h
#pragma once
#include <stdint.h>
#include <stddef.h>

#define OV_RUNTIME_EXTENSION_ABI_VERSION 20260101
#define OV_RUNTIME_EXTENSION_ENTRY "ov_create_runtime_extensions"

#ifdef _WIN32
#  define OV_EXT_EXPORT __declspec(dllexport)
#else
#  define OV_EXT_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 标准布局 C 握手结构体 (带结构体尺寸与所有权管理)
struct ExtensionManifest {
    uint32_t struct_size;                  // sizeof(ExtensionManifest) 守卫前向兼容
    uint32_t abi_version;                  // 必须严格与宿主一致
    const char* openvino_build_signature;  // 必须与宿主编译指纹全字节匹配 (Fail-Fast)
    
    // 扩展对象列表句柄
    void* extension_payload;
    
    // 显式销毁析构函数，杜绝跨 DSO 堆分配器混用 (Cross-Heap Free Corruption)
    void (*destroy_payload)(void* payload) noexcept;
};

OV_EXT_EXPORT int32_t ov_create_runtime_extensions(struct ExtensionManifest* out_manifest) noexcept;

#ifdef __cplusplus
}
#endif
```

---

## 5. 扩展服务发现与依作用域依赖注入（Discovery & Injection Lifecycle）

### 5.1 自动发现机制（Automatic Loading）

杜绝要求最终用户或 GenAI 手动调用 `core.add_extension()`。`ov::Core` 初始化时执行受控扫描：
1. 环境变量显式覆盖：`OV_RUNTIME_EXTENSIONS_DIR=/path/to/exts`；
2. 驱动级目录自动扫描：扫描与 `libopenvino.so` 处于同一目录下的 `openvino_extensions/` 文件夹；
3. 加载后以 `ov::SoPtr<ov::Extension>` 保存共享库 handle，确保扩展所注册虚表函数的生存期与 `ov::Core` 严格绑定，防范悬垂指针崩溃。

### 5.2 插件依作用域单次绑定与冻结（Bind-Once & Freeze Pattern）

在硬件插件被实例化时（经由 `ICore` 依赖注入）：

```cpp
// 插件初始化阶段 (单次执行，零编译期并发锁竞争)
void GPUPlugin::initialize_kernel_extensions(ov::ICore* core) {
    if (!core) return;

    auto ext_list = core->get_extensions_for_device("GPU");
    for (const auto& ext_so : ext_list) {
        auto* kernel_ext = ext_so.as<ov::KernelProviderExtension>();
        if (!kernel_ext) continue;

        auto* gpu_binder = static_cast<const IGpuKernelBinder*>(
            kernel_ext->query_interface("IGpuKernelBinder_v1", 1));
        if (gpu_binder) {
            gpu_binder->bind(m_gpu_kernel_registry);
        }
    }

    // 关键架构守卫: 注册表冻结，编译模型时纯只读无锁并发访问
    m_gpu_kernel_registry.freeze();
}
```

---

### 5.3 Internal Op 注册总线与 Core Dev API 算子暴露网关

本节展示 **Runtime Extension 新增算子定义 -> 连接至 Runtime 注册进 Internal Op -> 通过 Dev API 暴露给 GenAI Extension 消费** 的完整代码闭环：

#### 1. Runtime Extension 定义并注册新算子
```cpp
// openvino/src/extensions/runtime_extension/ops/block_sparse_attention.cpp
#include "openvino/core/node.hpp"
#include "openvino/op/op.hpp"
#include "openvino/core/dev/opset_registry.hpp"

namespace ov::op::internal {

// 1. 算子类定义 (包含完整 Shape Inference 与 CPU Reference evaluate)
class BlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttention", "internal_opset");
    // ... 输入输出校验、Shape 推导与计算实现 ...
};

// 2. 连接至 runtime 库时，自动注入 Core 的内部算子注册表
OPENVINO_REGISTER_INTERNAL_OP(BlockSparseAttention);

} // namespace ov::op::internal
```

#### 2. Core Dev API 暴露给上层的统一门面（include/openvino/core/dev/op/internal_ops.hpp）
```cpp
// openvino/src/core/dev_api/openvino/core/dev/op/internal_ops.hpp
#pragma once
#include "openvino/core/node.hpp"

namespace ov::op::internal {

// 静态强类型入口 (当开启扩展编译链接进 runtime 库时直接可用)
#if defined(OPENVINO_HAS_INTERNAL_BLOCK_SPARSE_ATTENTION)
#  include "openvino/op/internal/block_sparse_attention.hpp"
#endif

// 动态通用工厂入口 (无需链接扩展，统一由 libopenvino.so 的 Dev API 导出)
OPENVINO_API std::shared_ptr<ov::Node> create_op(
    const std::string& op_type_name,
    const ov::OutputVector& inputs,
    const ov::AnyMap& attributes = {});

} // namespace ov::op::internal
```

#### 3. GenAI Extension 仅依赖 Core Dev API 优雅构图
```cpp
// openvino.genai/src/cpp/src/extensions/pipeline_extension/src/modeling/flashvsr.cpp
#include "openvino/core/dev/op/internal_ops.hpp" // 仅消费 Core Dev API!

// 【终极解耦】：GenAI Extension 严禁 #include <openvino/runtime/extension/...>
// 【终极解耦】：CMakeLists.txt 严禁链接 openvino_runtime_extension

std::shared_ptr<ov::Node> build_flashvsr_attention(
    const ov::Output<ov::Node>& q,
    const ov::Output<ov::Node>& k,
    const ov::Output<ov::Node>& v,
    const ov::Output<ov::Node>& mask) {
    
    // 通过 Core Dev API 统一门面创建算子节点，底层自动解析 runtime_extension 注册的算子语义与硬件内核
    return ov::op::internal::create_op("BlockSparseAttention", {q, k, v, mask});
}
```

---

## 6. 构建系统与发布解耦架构（In-Tree Monorepo & CPack）

### 6.1 `openvino` 核心仓库配置

- **CMake 开关**：`-DENABLE_OV_RUNTIME_EXTENSION=ON/OFF`（默认关闭）。
- **无感 Master 发布包**：当开关为 `OFF` 时，`openvino` 仓库按照包含新上游 Internal Op 签名的标准 Master 构建，不产出扩展共享库。
- **发布解耦**：
  - `COMPONENT core_runtime`：分发核心库 `libopenvino.so` 及插件。
  - `COMPONENT runtime_extension`：分发独立的 `libopenvino_runtime_extension.so`。
  - **红线**：绝不分发扩展库的 Link Target（客户端与 GenAI 严禁在 CMake 中执行 `target_link_libraries(... openvino::runtime_extension)`）。

### 6.2 根治 P0-OV-1 代码生成漏洞门禁

针对此前审查发现的 Intel GPU 内核代码生成静默吞错漏洞（`kernels_db_gen.py` 遇到缺失头文件静默替换为空字符串），在构建系统中增设刚性门禁：

```cmake
# 根治静默吞错：后置断言门禁与无硬件依赖离线编译校验
add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
    COMMAND ${PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_kernel_sources.py
            --inc-file ${GEN_INC_FILE}
            --required-symbols "REG_M" "cm_qq_bias_mask"
            --forbidden-patterns "#include"
    COMMENT "Asserting zero unresolved includes and mandatory macro definitions in generated kernel DB"
)
```

---

## 7. 实施路线图（Phase-by-Phase Execution Plan）

为杜绝在改造过程中破坏开发分支的功能可用性（如破坏 FlashVSR 的 GPU 运行能力），重构顺序严格遵循**“先固化上游原生基底，再抽离外围扩展”**：

```text
Phase 1: 算子语义原生化与安装级头文件发布 (PR 1)
├── 将 BlockSparseAttention 与 DraftBlockMask 语义与 CPU Reference 正式移入 src/core/
├── 命名空间规范对齐至 ov::op::internal::*
└── 导出并安装内部算子头文件组件 include/openvino/op/internal/

Phase 2: GPU 插件 Level 1 原生化与宏开关清零 (PR 2)
├── 将 FlashVSR CM SDPA 内核直接接入 intel_gpu 插件作为原生实现
├── 物理清除 src/core/src/opsets/opset.cpp 中的 #if defined(OPENVINO_EXPERIMENTAL)
├── 物理清除 src/plugins/intel_gpu/src/plugin.cpp 中的 #if defined(OPENVINO_EXPERIMENTAL)
├── 增加 verify_kernel_sources.py 门禁，彻底闭环 P0-OV-1 漏洞
└── 【里程碑：此时开发分支已完全摆脱 #ifdef，FlashVSR 在纯净上游架构下直接跑通】

Phase 3: 全栈扩展 SPI 基础设施建设 (PR 3)
├── 在 src/inference/dev_api/ 引入 KernelProviderExtension 与 PassExtension 纯虚基类
├── 在 Core 中实现自动扫描发现与 ICore 依赖注入
└── 确立 IGpuKernelRegistry 狭义内核注册契约 (Level 2 预备)

Phase 4: 上层 GenAI 纯化解耦与端到端回归 (PR 4)
├── openvino.genai: 彻底回滚 tests/cpp/CMakeLists.txt 对主干单测的污染 (P0-G-1)
├── openvino.genai/modeling: 重构为直接消费安装级 ov::op::internal 算子
└── 运行自动化 Parity Gate: 验证两仓对主干零破坏、零污染、零符号泄露
```

---

## 8. 结论

本方案经由架构委员会与 `@oracle` 资深首席架构师严格对抗审查，在 v2.1 中彻底解决了早期草案的符号链接破坏、内部上下文泄露以及二次构建扩展系统的结构性隐患。

它坚决贯彻了**“算子语义归 Core、硬件内核归插件与扩展、GenAI 严禁依赖底层扩展”**的绝对红线，将 OpenVINO 的扩展架构真正推向了兼具工业级严谨度与现代面向对象优雅性的终极形态。
