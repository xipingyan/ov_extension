<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO Runtime Extension Phase 1 详细实施计划 (v1)

> **文档定位**：OpenVINO Runtime Extension 第一阶段（Phase 1）实现端无歧义工程实施计划  
> **目标仓库**：`/home/wanglei/code/openvino`（当前基线 `master`，OpenVINO `2027.0.0`）  
> **设计输入**：`extension_concept.md`、`extension_design_v2.md` 及已确认架构决策（1A / 2A / 3A+ / 4A+）  
> **评审状态**：已通过 Neon 资深架构师源码级对抗审查（全部 6 项 P0、6 项 P1 及 5 项 P2 均已闭环收敛）  
> **核心原则**：扩展既有 `ov::Extension`、零 `cldnn` 私有头泄露、Mainline 最小化侵入、端到端 OCL Kernel 与 GPU 内部 Pass 闭环验证

---

## 1. 阶段目标与架构边界

### 1.1 Phase 1 核心交付目标

Phase 1 在 OpenVINO Runtime 仓库内建立完整的基线宿主扩展基础设施与首个自包含 Runtime Extension 模块，打通从 **C ABI 安全握手 → C++ 扩展接口 → Dev API 算子构造 → GPU 插件内部 Pass 变换 → GPU OCL Kernel 编译执行** 的全链路：

1. **扩展 `ov::Extension` 体系（C 握手 + C++ 功能接口）**：
   - 新增纯 C 兼容握手头 `openvino/core/extension_abi.h`（`ov_create_runtime_extensions` + `OvRuntimeExtensionManifest`），优先于历史 `create_extensions` 探测并保留旧入口回退；
   - 建立严格的 ABI / Release 版本窗口与工具链指纹校验，确保**对接当前版本及上一版 Release（同源多靶 / 受控兼容窗口）正常工作，不支持的版本一律 Fail-Fast 拒绝**；
   - 基于 `ov::Extension` 新增 `ov::KernelProviderExtension` 及冻结的狭义 GPU SPI（`IGpuExtensionBinder_v1`、`IGpuKernelRegistry`、`IGpuPassRegistry`），零 `cldnn` 私有头文件泄露。
2. **新增 `src/extension/` 根目录模块**：
   - 承载 GPU-only 自定义 `ov::op::Op`（Node）、声明式/回调式 GPU 内核描述符（Primitive Descriptor）、GPU 插件内部图优化 Pass（`ov::pass::MatcherPass`）以及 OpenCL C `.cl` Kernel；
   - 构建产出独立动态库 `libopenvino_runtime_extension.so`（Windows 为 `openvino_runtime_extension.dll`），同时支持 In-Tree 构建与面向历史 Release SDK 的 Out-of-Tree 构建。
3. **Extension Node 注册到 OV Runtime Dev API**：
   - 在 `ov::ICore` / `ov::Core` 及 `src/inference/dev_api/` 提供 `create_op(op_type, version_id, inputs, attributes)` 统一动态构造网关；
   - 通过严格类型表 `AnyMapAttributeVisitor` 调用 `BaseOpExtension::create`，并通过 `libopenvino.so` 侧 `ExtensionNodeLifetimeGuard` + `ov::Model::m_shared_object` 提升实现绝对安全的跨 DSO 生命周期管理（多 `Core` 实例隔离、零全局状态污染、上层如 GenAI 零链接 `openvino_runtime_extension`）。
4. **Mainline 最小化改动**：
   - `src/core`、`src/inference`、`src/plugins/intel_gpu` 仅引入最小充分的扩展点与不可变快照绑定机制；
   - **不修改** `ov::pass::CommonOptimizations`（OV Core Common Pass 零侵入）；
   - **不修改** `cldnn` 核心 graph / runtime / kernel_selector 实现，直接桥接复用 GPU 插件已有 `cldnn::custom_gpu_primitive` JIT 执行引擎。
5. **端到端简单 OCL Kernel 与 GPU 内部 Pass 验证闭环**：
   - 构建无 CPU `evaluate()` 的 GPU-only 算子 `ExtScaleAdd`（`y = x * alpha + beta`）及其 pitch-safe OpenCL C kernel `ext_scale_add.cl`；
   - 构建 GPU 插件内部融合 Pass `FuseScaleAddPass`（仅运行于 GPU `TransformationsPipeline`，不运行于 OV Core Common Pass）；
   - 通过完整单元测试与端到端测试验证正/反向握手、Dev API 构造、自动发现、IR 序列化往返、GPU 精度对齐、CPU Fail-Fast 与 Pass 隔离性。

### 1.2 端到端架构总览

```mermaid
flowchart TB
    subgraph Caller["上层调用方 (GenAI / 应用 / 测试 — 零链接 runtime_extension)"]
        U1["ov::Core core (自动发现或 core.add_extension)"]
        U2["core.create_op('ExtScaleAdd', 'extension', {x}, attrs)"]
        U3["core.query_model / compile_model(model, 'GPU' | 'CPU')"]
    end

    subgraph CoreMain["OpenVINO Mainline (libopenvino.so — 最小化增量)"]
        C1["so_extension.cpp: 仅隔离符号查询探测 ov_create_runtime_extensions<br/>校验 struct_size / ABI / OV Version / Toolchain<br/>payload_owner + aliasing shared_ptr 保活"]
        C2["CoreImpl: 自动扫描 OV_RUNTIME_EXTENSIONS_DIR / openvino_extensions/<br/>按 canonical/handle 去重 + atomic m_extensions_epoch"]
        C3["ICore / Core::create_op: AnyMapAttributeVisitor -> BaseOpExtension::create<br/>ExtensionNodeLifetimeGuard + Model::m_shared_object 提升保活"]
    end

    subgraph GpuPlugin["Intel GPU Plugin (openvino_intel_gpu_plugin.so — 零 cldnn 泄露)"]
        G1["Plugin::get_extension_registry()<br/>epoch 驱动懒绑定 + 冻结不可变快照"]
        G2["TransformationsPipeline::apply<br/>PRE/POST_GPU_TRANSFORMATIONS 钩子<br/>(不改 ov::pass::CommonOptimizations)"]
        G3["ProgramBuilder::CreateSingleLayerPrimitive<br/>命中 GpuKernelDesc -> CreateExtensionGpuOp"]
        G4["现有 cldnn::custom_gpu_primitive<br/>OCL JIT 编译 & 动态 Shape & Enqueue"]
    end

    subgraph ExtDso["src/extension/ -> libopenvino_runtime_extension.so (严格导出白名单)"]
        E1["extension_entry.cpp: OPENVINO_CREATE_RUNTIME_EXTENSIONS"]
        E2["ops/ext_scale_add.cpp: ExtScaleAdd (GPU-only, has_evaluate=false)"]
        E3["gpu/primitives/ext_scale_add_primitive.cpp: GpuKernelDesc"]
        E4["gpu/passes/fuse_scale_add.cpp: FuseScaleAddPass (GPU 内部 Pass)"]
        E5["gpu/kernels/ext_scale_add.cl: Pitch-Safe OpenCL C Kernel"]
    end

    U1 --> C2 --> C1
    C1 -. "dlopen + C ABI 握手" .-> E1
    E1 --> E2 & E3 & E4
    E3 --> E5
    U2 --> C3 --> E2
    U3 --> G1
    G1 -. "ICore::get_extensions_for_device('GPU')<br/>query_interface('IGpuExtensionBinder_v1', 1)" .-> E1
    G1 --> G2 --> E4
    G1 --> G3 --> G4
    G4 -. "JIT 编译执行" .-> E5
```

### 1.3 明确的非目标（Phase 1 Out-of-Scope）

- **不修改** `ov::pass::CommonOptimizations` 或向 `src/core` 引入全局图 Pass 注入点；
- **不暴露** `cldnn::primitive`、`cldnn::program_node`、`cldnn::primitive_inst` 或任何 `intel_gpu` 私有头文件给扩展库；
- **不引入** 进程级全局可变 `InternalOpsetRegistry` 单例（所有扩展状态严格归属 `ov::Core` / `CoreImpl` 实例，天然支持多 `Core` 并发隔离）；
- **不包含** 动态 shape 自定义扩展算子的 GPU 模型二进制缓存持久化（`ov::cache_dir` / `export_model` — 因上游 `cldnn::custom_gpu_primitive::save/load` 当前未序列化 `op` 与 `globalSizeRules/localSizeRules`，归属后续阶段）；
- **不迁移** FlashVSR CM SDPA 等复杂业务算子（Phase 1 仅以 `ExtScaleAdd` 验证完整机制）；
- **不修改** `openvino.genai` 仓库代码（为后续 GenAI 接入预留稳定 Dev API 与 `Core::create_op` 契约）。

---

## 2. 核心接口规范（无歧义头文件契约）

### 2.1 C ABI 握手协议：`src/core/include/openvino/core/extension_abi.h`

该文件为**纯 C 兼容头文件**（支持 C11 / C++17），安装至 OpenVINO 公开头文件目录 `include/openvino/core/extension_abi.h`（并登记于 `src/core/include/public_headers.cmake`）。

#### 2.1.1 常量、状态码、工具链指纹与 Manifest 定义

```c
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
/* 强制拉入标准库配置头（libstdc++ <bits/c++config.h> / libc++ <__config>），
 * 确保 _GLIBCXX_USE_CXX11_ABI、_LIBCPP_VERSION、_GLIBCXX_DEBUG 与头文件包含顺序无关。 */
#    include <cstddef>
extern "C" {
#endif

/**
 * @brief Extension C ABI 握手入口符号名（所有新版 Runtime Extension 必须导出该符号）
 */
#define OV_RUNTIME_EXTENSION_ENTRY_NAME "ov_create_runtime_extensions"

/**
 * @brief Extension C ABI 协议版本
 * - MAJOR: 不兼容的 Manifest / 生命周期契约变更时递增
 * - MINOR: 仅在 Manifest 尾部追加可选字段时递增（向后兼容）
 */
#define OV_RUNTIME_EXTENSION_ABI_MAJOR 1u
#define OV_RUNTIME_EXTENSION_ABI_MINOR 0u

/**
 * @brief 宿主显式声明的「上一版 Release」跨二进制兼容窗口（可选）
 * 说明：
 * 1. 主路径（同源多靶构建）：使用目标 Release R（含上一版 N-1）的 SDK 编译 src/extension/，
 *    产物内自动写入 R 的 (MAJOR, MINOR)，挂载到 R 宿主时精确同版本匹配通过。
 * 2. 相邻兼容窗兜底：若当前宿主 N 与上一版 Release N-1 经 CI 验证保持 C++ ABI 兼容，
 *    可将以下宏设为上一版 Release 的 (MAJOR, MINOR)，使宿主 N 也能直接加载面向 N-1 构建的扩展；
 *    若存在 C++ ABI / SOVERSION 破坏则保持 0u（强制走同源多靶 SDK 构建路径）。
 */
#ifndef OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR
#    define OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR 0u
#endif
#ifndef OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MINOR
#    define OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MINOR 0u
#endif

/**
 * @brief 跨 DSO 二进制兼容性标志位（必须宿主与扩展逐位一致）
 */
enum OvRuntimeExtensionToolchainFlags {
    OV_EXT_TOOLCHAIN_CXX11_ABI_MASK = (1u << 0),  /* 1 = _GLIBCXX_USE_CXX11_ABI!=0 (或 MSVC/libc++), 0 = old libstdc++ ABI */
    OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK = (1u << 1),  /* 1 = MSVC _DEBUG CRT 或 _GLIBCXX_DEBUG, 0 = Release STL/CRT */
    OV_EXT_TOOLCHAIN_STDLIB_SHIFT   = 2u,
    OV_EXT_TOOLCHAIN_STDLIB_MASK    = (3u << 2),  /* 0=unknown, 1=libstdc++, 2=libc++, 3=MSVC STL */
    OV_EXT_TOOLCHAIN_PTR64_MASK     = (1u << 4),  /* 1 = 64-bit, 0 = 32-bit */
};

/**
 * @brief 诊断用编译器标识（不参与强拒绝，仅用于报错日志与可观测性，允许同 Itanium ABI+libstdc++ 下 GCC/Clang 互通）
 */
enum OvRuntimeExtensionCompilerId {
    OV_EXT_COMPILER_UNKNOWN = 0u,
    OV_EXT_COMPILER_GCC     = 1u,
    OV_EXT_COMPILER_CLANG   = 2u,
    OV_EXT_COMPILER_MSVC    = 3u,
};

/**
 * @brief 握手函数返回状态码（跨 C ABI 严禁抛出 C++ 异常）
 */
typedef enum OvRuntimeExtensionStatus {
    OV_EXT_STATUS_OK                    = 0,
    OV_EXT_STATUS_INVALID_ARGUMENT      = -1,
    OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL = -2,
    OV_EXT_STATUS_ABI_MISMATCH          = -3,
    OV_EXT_STATUS_OV_VERSION_MISMATCH   = -4,
    OV_EXT_STATUS_TOOLCHAIN_MISMATCH    = -5,
    OV_EXT_STATUS_ALLOC_FAILED          = -6,
    OV_EXT_STATUS_INTERNAL_ERROR        = -7,
} OvRuntimeExtensionStatus;

/**
 * @brief 从 payload 中按索引获取第 index 个 ov::Extension* 裸指针（不转移所有权，C 链接性）
 */
typedef void* (*ov_runtime_extension_get_fn)(void* payload, size_t index);

/**
 * @brief 在扩展 DSO 自身堆分配器上下文中销毁 payload 及其持有的全部 ov::Extension 实例（C 链接性）
 */
typedef void (*ov_runtime_extension_destroy_fn)(void* payload);

/**
 * @brief 跨 DSO 握手 Manifest（标准布局 C 结构体，仅允许在末尾追加字段）
 */
typedef struct OvRuntimeExtensionManifest {
    uint32_t struct_size;              /* [in/out] 宿主传入 sizeof(OvRuntimeExtensionManifest)，扩展校验并写回实际填充大小 */
    uint32_t abi_major;                /* [out] 扩展编译期 OV_RUNTIME_EXTENSION_ABI_MAJOR */
    uint32_t abi_minor;                /* [out] 扩展编译期 OV_RUNTIME_EXTENSION_ABI_MINOR */
    uint32_t ov_version_major;         /* [out] 扩展编译期 OPENVINO_VERSION_MAJOR */
    uint32_t ov_version_minor;         /* [out] 扩展编译期 OPENVINO_VERSION_MINOR */
    uint32_t ov_version_patch;         /* [out] 扩展编译期 OPENVINO_VERSION_PATCH（诊断用途） */
    uint32_t toolchain_abi_flags;      /* [out] 必须与宿主逐位一致的 ABI 标志位 */
    uint32_t compiler_id;              /* [out] 诊断用编译器标识（OvRuntimeExtensionCompilerId） */
    const char* extension_name;        /* [out] 静态生命周期 UTF-8 名称（非空） */
    const char* extension_version;     /* [out] 静态生命周期 UTF-8 语义版本（非空） */
    void* extension_payload;           /* [out] 不透明扩展集合句柄，由扩展 DSO 分配 */
    size_t extension_count;            /* [out] extension_payload 中包含的扩展对象数量 */
    ov_runtime_extension_get_fn get_extension;       /* [out] extension_count > 0 时非空 */
    ov_runtime_extension_destroy_fn destroy_payload; /* [out] extension_payload != NULL 时非空 */
} OvRuntimeExtensionManifest;

/**
 * @brief v1.0 最小合法结构体尺寸
 */
#define OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE sizeof(OvRuntimeExtensionManifest)

/**
 * @brief 扩展 DSO 入口函数指针类型
 */
typedef int32_t (*ov_create_runtime_extensions_fn)(OvRuntimeExtensionManifest* out_manifest);

#ifdef __cplusplus
/**
 * @brief C++ 编译期工具链 ABI 指纹探测（仅在 C++ TU 中可用，已包含 <cstddef> 保证与 include 顺序无关）
 */
static inline uint32_t ov_runtime_extension_current_toolchain_flags(void) noexcept {
    uint32_t flags = 0u;
#    if defined(_MSC_VER)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    flags |= (3u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#        if defined(_DEBUG)
    flags |= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#        endif
#    else
#        if defined(_LIBCPP_VERSION)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    flags |= (2u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#        else
    flags |= (1u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#            if !defined(_GLIBCXX_USE_CXX11_ABI) || (_GLIBCXX_USE_CXX11_ABI != 0)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
#            endif
#            if defined(_GLIBCXX_DEBUG)
    flags |= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#            endif
#        endif
#    endif
    if (sizeof(void*) == 8u) {
        flags |= OV_EXT_TOOLCHAIN_PTR64_MASK;
    }
    return flags;
}

static inline uint32_t ov_runtime_extension_current_compiler_id(void) noexcept {
#    if defined(_MSC_VER)
    return OV_EXT_COMPILER_MSVC;
#    elif defined(__clang__)
    return OV_EXT_COMPILER_CLANG;
#    elif defined(__GNUC__)
    return OV_EXT_COMPILER_GCC;
#    else
    return OV_EXT_COMPILER_UNKNOWN;
#    endif
}

}  // extern "C"
#endif
```

#### 2.1.2 握手校验决策矩阵与可测校验函数（保证上一版 Release 正常工作，不支持的版本一律 Fail-Fast）

在 `src/core/dev_api/openvino/core/so_extension.hpp` 中声明并由 `src/core/src/so_extension.cpp` 导出纯校验辅助函数（供运行时与单测共用，单测可直接模拟任意 `(host_major, host_minor, prev_major, prev_minor)` 组合而无需重编 `libopenvino.so`）：

```cpp
OPENVINO_API void validate_runtime_extension_manifest(
    const OvRuntimeExtensionManifest& manifest,
    uint32_t host_abi_major,
    uint32_t host_abi_minor,
    uint32_t host_ov_major,
    uint32_t host_ov_minor,
    uint32_t compat_prev_ov_major,
    uint32_t compat_prev_ov_minor,
    uint32_t expected_toolchain_flags);
```

宿主在 `ov::detail::load_extensions(std::shared_ptr<void>& so)` 中执行如下**严格有序校验**：

| 校验顺序 | 检查项 | 允许条件 | 失败行为（Fail-Fast，**绝不回退旧 `create_extensions`**） |
|---|---|---|---|
| 0 | 非空与符号探测 | `OPENVINO_ASSERT(so != nullptr)`；将 `ov::util::get_symbol(so, OV_RUNTIME_EXTENSION_ENTRY_NAME)` **单独隔离在 `try/catch (const std::runtime_error&)` 中** | 仅当新符号**不存在**时回退至旧 `create_extensions`；一旦符号存在，后续任何步骤失败均直接抛出 `ov::Exception` |
| 1 | 清零初始化与入口调用 | 宿主先零初始化 `OvRuntimeExtensionManifest manifest{}; manifest.struct_size = sizeof(manifest);`，调用 `entry(&manifest) == OV_EXT_STATUS_OK` | 直接抛 `ov::Exception`（包含返回状态码，**绝不解引用未验证的 payload**） |
| 2 | 结构体尺寸（先于任何 payload 访问） | `manifest.struct_size >= OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE` | 直接抛 `ov::Exception`（尺寸过小时禁止访问 `extension_payload`/`destroy_payload` 指针！） |
| 3 | 注册 RAII 清理守卫 | 校验步骤 2 通过后立即建立 `ScopeGuard`：若步骤 4–6 任一失败且 `manifest.extension_payload != nullptr && manifest.destroy_payload != nullptr`，在抛异常前自动调用 `manifest.destroy_payload(manifest.extension_payload)` | 杜绝握手失败时的跨 DSO 内存泄漏 |
| 4 | C ABI 主次版本 | `manifest.abi_major == host_abi_major` **且** `manifest.abi_minor <= host_abi_minor` | 触发清理守卫并抛 `ov::Exception`（打印 `ext ABI vs host ABI`） |
| 5 | 工具链 ABI 指纹 | `manifest.toolchain_abi_flags == expected_toolchain_flags` | 触发清理守卫并抛 `ov::Exception`（打印十六进制 flags 差异与 `compiler_id`） |
| 6 | OpenVINO Release 版本窗口 | 满足以下**任一**：<br>① 精确同版本：`ext.(major, minor) == host.(major, minor)`（涵盖 Master 对接 Master，以及**用上一版 Release $R=N-1$ SDK 同源构建的扩展对接 $R=N-1$ 宿主**）；<br>② 显式上一版兼容窗：`compat_prev_ov_major != 0` 且 `ext.(major, minor) == (compat_prev_ov_major, compat_prev_ov_minor)` | **所有其他版本（$N-2$ 及更早版本、$N+1$ 未来版本、不在兼容窗内的跨版本）一律 Fail-Fast**：清理 payload 后抛出含 `expected vs actual (major.minor)` 的 `ov::Exception` |
| 7 | Payload 指针完整性 | `extension_name != nullptr && extension_version != nullptr`；若 `extension_count > 0`，要求 `extension_payload != nullptr && get_extension != nullptr && destroy_payload != nullptr`，且逐项 `get_extension(payload, i) != nullptr` | 清理并抛 `ov::Exception` |

> **如何保证与「上一个 Release 版本」对接正常工作（双保险机制）**：
> 1. **构建态（主路径 — 同源多靶，符合 `extension_concept.md`）**：`src/extension/CMakeLists.txt` 支持独立 Out-of-Tree 构建（`-DOpenVINODeveloperPackage_DIR=<prev_sdk>/developer_package/cmake`）。面向已含基线 B 的上一版 Release $R = N-1$ 编译时，`extension_entry.cpp` 自动打入 $R$ SDK 的 `OPENVINO_VERSION_MAJOR/MINOR`，产物挂载到 $R$ 宿主时触发规则 ① 精确通过；
> 2. **运行态（同 ABI 窗相邻版本兜底）**：当两代相邻 Release 保持二进制 C++ ABI 兼容时，宿主配置 `OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR/MINOR` 显式放行上一版 $N-1$，同时对 $N-2$ 及 $N+1$ 严格拒绝。

#### 2.1.3 跨 DSO 生命周期与析构顺序保证（Aliasing `shared_ptr` 模式）

在 `src/core/src/so_extension.cpp` 中实现：

```cpp
// 1. 构造 payload 所有权守卫，按值捕获 so 句柄，保证 destroy_payload 严格早于 dlclose(so) 执行
std::shared_ptr<void> payload_owner(
    manifest.extension_payload,
    [so, destroy = manifest.destroy_payload](void* ptr) noexcept {
        if (ptr != nullptr && destroy != nullptr) {
            destroy(ptr);
        }
        // lambda 析构时释放 so，此时扩展 DSO 内所有 extension C++ 对象已完全析构
    });

// 2. 使用 aliasing constructor 构造每个 ov::Extension::Ptr，再包入 SOExtension
std::vector<ov::Extension::Ptr> so_extensions;
so_extensions.reserve(manifest.extension_count);
for (size_t i = 0; i < manifest.extension_count; ++i) {
    auto* raw_ext = static_cast<ov::Extension*>(manifest.get_extension(manifest.extension_payload, i));
    OPENVINO_ASSERT(raw_ext != nullptr, "Extension DSO returned null extension at index ", i);
    ov::Extension::Ptr aliased_ext(payload_owner, raw_ext);
    so_extensions.emplace_back(std::make_shared<ov::detail::SOExtension>(std::move(aliased_ext), so));
}
```

#### 2.1.4 扩展导出宏：`src/core/include/openvino/core/extension.hpp` 增量

在 `extension.hpp` 末尾追加（保留原有 `OPENVINO_CREATE_EXTENSIONS` 100% 不动；采用**可变参数宏**避免大括号初始化列表中的逗号拆分错误，且回调函数具备严格 **`extern "C"` 链接性**）：

```cpp
#include "openvino/core/extension_abi.h"
#include "openvino/core/version.hpp"

namespace ov::detail {

struct RuntimeExtensionPayload {
    std::vector<ov::Extension::Ptr> extensions;
};

}  // namespace ov::detail

#define OPENVINO_CREATE_RUNTIME_EXTENSIONS(ext_name, ext_version, ...)                                     \
    extern "C" {                                                                                           \
    static void* ov_detail_runtime_ext_get(void* payload, size_t index) noexcept {                         \
        if (!payload) {                                                                                    \
            return nullptr;                                                                                \
        }                                                                                                  \
        auto* typed = static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                        \
        if (index >= typed->extensions.size()) {                                                           \
            return nullptr;                                                                                \
        }                                                                                                  \
        return typed->extensions[index].get();                                                             \
    }                                                                                                      \
    static void ov_detail_runtime_ext_destroy(void* payload) noexcept {                                    \
        delete static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                               \
    }                                                                                                      \
    }                                                                                                      \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(                                         \
        OvRuntimeExtensionManifest* out_manifest) noexcept;                                                \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(                                         \
        OvRuntimeExtensionManifest* out_manifest) noexcept {                                               \
        if (!out_manifest) {                                                                               \
            return OV_EXT_STATUS_INVALID_ARGUMENT;                                                         \
        }                                                                                                  \
        if (out_manifest->struct_size < OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE) {                         \
            return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;                                                    \
        }                                                                                                  \
        try {                                                                                              \
            auto* payload = new ::ov::detail::RuntimeExtensionPayload{__VA_ARGS__};                        \
            out_manifest->struct_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionManifest));         \
            out_manifest->abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;                                      \
            out_manifest->abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR;                                      \
            out_manifest->ov_version_major = static_cast<uint32_t>(OPENVINO_VERSION_MAJOR);                \
            out_manifest->ov_version_minor = static_cast<uint32_t>(OPENVINO_VERSION_MINOR);                \
            out_manifest->ov_version_patch = static_cast<uint32_t>(OPENVINO_VERSION_PATCH);                \
            out_manifest->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();            \
            out_manifest->compiler_id = ov_runtime_extension_current_compiler_id();                        \
            out_manifest->extension_name = (ext_name);                                                     \
            out_manifest->extension_version = (ext_version);                                               \
            out_manifest->extension_payload = payload;                                                     \
            out_manifest->extension_count = payload->extensions.size();                                    \
            out_manifest->get_extension = &ov_detail_runtime_ext_get;                                      \
            out_manifest->destroy_payload = &ov_detail_runtime_ext_destroy;                                \
            return OV_EXT_STATUS_OK;                                                                       \
        } catch (const std::bad_alloc&) {                                                                  \
            return OV_EXT_STATUS_ALLOC_FAILED;                                                             \
        } catch (...) {                                                                                    \
            return OV_EXT_STATUS_INTERNAL_ERROR;                                                           \
        }                                                                                                  \
    }
```

---

### 2.2 C++ 数据与功能接口：`src/inference/dev_api/openvino/runtime/extension/`

所有新增 Dev API 头文件置于 `src/inference/dev_api/openvino/runtime/extension/`，由 `openvino::runtime::dev` 自动安装至 `developer_package/include/openvino/runtime/extension/`（并同步登记至 `src/cmake/openvino.cmake` 的 `dev_api_headers` 列表以通过 clang-format 与 NCC 命名检查）。

#### 2.2.1 `kernel_provider_extension.hpp`

```cpp
// src/inference/dev_api/openvino/runtime/extension/kernel_provider_extension.hpp
#pragma once

#include <cstdint>
#include <memory>

#include "openvino/core/extension.hpp"
#include "openvino/runtime/common.hpp"

namespace ov {

/**
 * @brief 设备内核与设备内部图变换扩展的统一多态基类（派生自 ov::Extension）
 * @note 采用 COM-Style query_interface 协议获取设备专属绑定器，避免跨 DSO RTTI/dynamic_cast 失效。
 */
class OPENVINO_RUNTIME_API KernelProviderExtension : public Extension {
public:
    OPENVINO_RTTI("KernelProviderExtension", "0", Extension);
    using Ptr = std::shared_ptr<KernelProviderExtension>;

    ~KernelProviderExtension() override;

    /**
     * @brief 目标设备名称（如 "GPU"、"CPU"、"NPU"），不可返回 nullptr
     */
    virtual const char* get_target_device() const noexcept = 0;

    /**
     * @brief 按字符串接口 ID 与版本号查询设备专属扩展接口（例如 "IGpuExtensionBinder_v1", 1）
     * @return 匹配时返回指向接口对象的只读指针，不支持则返回 nullptr
     */
    virtual const void* query_interface(const char* interface_id, uint32_t version) const noexcept = 0;
};

}  // namespace ov
```

#### 2.2.2 `gpu_extension_api.hpp`（狭义 GPU SPI — 零 `cldnn` 头文件泄露）

```cpp
// src/inference/dev_api/openvino/runtime/extension/gpu_extension_api.hpp
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu::ext {

inline constexpr const char* kGpuExtensionBinderV1Id = "IGpuExtensionBinder_v1";
inline constexpr uint32_t kGpuExtensionBinderV1Version = 1u;

/**
 * @brief 与 cldnn::format 解耦的狭义缓冲区布局枚举
 * @note 精确对齐 cldnn::ocl::custom_gpu_primitive_impl::add_layout_to_jit 支持的 4D 布局集合
 */
enum class GpuBufferFormat : uint32_t {
    ANY  = 0,
    BFYX = 1,
    BYXF = 2,
    YXFB = 3,
    FYXB = 4,
};

/**
 * @brief OpenCL Kernel 参数绑定类别
 */
enum class GpuKernelParamType : uint32_t {
    INPUT    = 0,
    OUTPUT   = 1,
    INTERNAL = 2,  // Scratch 临时显存缓冲
};

/**
 * @brief 单个 OpenCL Kernel 参数绑定描述符
 */
struct GpuKernelParamDesc {
    GpuKernelParamType type = GpuKernelParamType::INPUT;
    uint32_t param_index = 0;                // OpenCL __kernel 函数参数位置 (0-based)
    uint32_t port_index = 0;                 // 对应 ov::Node 的输入/输出端口索引（INTERNAL 时为 scratch 编号）
    GpuBufferFormat format = GpuBufferFormat::BFYX;
    std::string internal_size_expr;          // 仅 INTERNAL 使用，如 "INPUT0_DIMS[0]*INPUT0_DIMS[1]"
};

/**
 * @brief 将 ov::Node 属性映射为 OpenCL 编译期 #define 宏
 */
struct GpuKernelDefineDesc {
    std::string macro_name;                  // OpenCL 源码中的宏名，如 "EXT_ALPHA"
    std::string attr_name;                   // ov::Node::visit_attributes 中的属性名，如 "alpha"
    std::string default_value;               // 缺省值字符串
    std::string prefix;                      // 可选前缀
    std::string postfix;                     // 可选后缀
};

/**
 * @brief Global / Local Work Size 表达式规则（复用 GPU 插件 SimpleMathExpression 语法：B, F, Y, X）
 * @note 动态 shape 场景下建议使用 dim_source_input_index = -1（基于 output[0] 推导维度），
 *       因上游 custom_primitive.cpp 当前动态路径对 dim_source_input_index >= 0 仍传递 output shape。
 */
struct GpuWorkSizeConfig {
    int32_t dim_source_input_index = -1;     // -1 表示以 output[0] 维度计算；>=0 表示以 input[idx] 维度计算（仅建议静态 shape）
    std::vector<std::string> global_size_rules;  // 如 {"B*F*Y*X", "1", "1"}
    std::vector<std::string> local_size_rules;   // 为空表示交由 OpenCL Runtime 自动选择 LWS
};

/**
 * @brief 单个节点实例化时由可选回调动态覆盖的编译/分派参数（零 cldnn 类型）
 */
struct GpuKernelInstanceSpec {
    std::string extra_defines;               // 追加到 OpenCL 源码头部的额外 #define 文本
    std::string extra_build_options;         // 追加的 OpenCL JIT 编译选项
    std::vector<size_t> override_gws;        // 非空时覆盖 GWS（桥接层同步清空 globalSizeRules 防止被覆盖）
    std::vector<size_t> override_lws;        // 非空时覆盖 LWS（桥接层同步清空 localSizeRules 防止被覆盖）
};

using GpuKernelPrepareFn = std::function<bool(const ov::Node& op, GpuKernelInstanceSpec& out_spec)>;

/**
 * @brief 狭义 GPU Primitive / Kernel 描述符（由 GPU 插件桥接至 cldnn::custom_gpu_primitive）
 */
struct GpuKernelDesc {
    uint32_t struct_size = sizeof(GpuKernelDesc);
    std::string kernel_entry_point;          // OpenCL __kernel 入口函数名
    std::string kernel_source;               // OpenCL C 源码全文
    std::string build_options;               // OpenCL 编译选项（如 "-cl-mad-enable"）
    std::vector<GpuKernelParamDesc> params;  // 参数顺序绑定表
    std::vector<GpuKernelDefineDesc> defines;// 属性到 #define 映射表
    GpuWorkSizeConfig work_size;             // GWS/LWS 规则
    std::vector<ov::element::Type> supported_input_types;  // 空表示允许 GPU 插件默认支持的数据类型
    GpuKernelPrepareFn prepare_fn;           // 可选：按具体节点实例定制宏/选项/GWS；返回 false 表示该节点不受支持
};

/**
 * @brief GPU 插件内部图变换阶段（严格限定在 Intel GPU TransformationsPipeline 内，不涉及 OV Core Common Pass）
 */
enum class GpuPassStage : uint32_t {
    PRE_GPU_TRANSFORMATIONS  = 0,  // GPU TransformationsPipeline 开头（cm_jit_supported 解析后、QDQ_Stripping/GPU CommonOptimizations 之前）
    POST_GPU_TRANSFORMATIONS = 1,  // GPU TransformationsPipeline 末尾（ResolveNameCollisions 与 Validate 之前）
};

/**
 * @brief 传递给 GPU 扩展 Pass 注册回调的只读设备上下文（零 cldnn 头文件依赖）
 */
struct GpuPassContext {
    uint32_t struct_size = sizeof(GpuPassContext);
    ov::element::Type inference_precision = ov::element::dynamic;
    bool supports_fp16 = false;
    bool supports_bf16 = false;
    bool supports_immad = false;   // XMX / DPAS 硬件矩阵指令能力
    bool supports_cm_jit = false;  // CM JIT 能力
    const char* device_name = nullptr;
};

using GpuPassRegisterFn = std::function<void(ov::pass::Manager& manager, const GpuPassContext& ctx)>;

/**
 * @brief GPU 插件暴露给扩展的内核注册接口（初始化阶段单次绑定后冻结）
 */
class IGpuKernelRegistry {
public:
    virtual ~IGpuKernelRegistry() = default;

    /**
     * @brief 按 ov::DiscreteTypeInfo（op_type + version_id）注册 GPU Kernel 描述符
     * @return 成功返回 true；若注册表已冻结、参数非法（如空入口/源码/未知格式）或 type_info 冲突返回 false
     */
    virtual bool register_kernel(const ov::DiscreteTypeInfo& op_type, const GpuKernelDesc& desc) = 0;
};

/**
 * @brief GPU 插件暴露给扩展的内部 Pass 注册接口（初始化阶段单次绑定后冻结）
 */
class IGpuPassRegistry {
public:
    virtual ~IGpuPassRegistry() = default;

    /**
     * @brief 向指定 GPU TransformationsPipeline 阶段注册图变换回调
     * @return 成功返回 true；若注册表已冻结、pass_name 为空或重复返回 false
     */
    virtual bool register_pass(const std::string& pass_name,
                               GpuPassStage stage,
                               GpuPassRegisterFn register_fn) = 0;
};

/**
 * @brief GPU 扩展绑定器接口（由 KernelProviderExtension::query_interface("IGpuExtensionBinder_v1", 1) 返回）
 */
class IGpuExtensionBinder_v1 {
public:
    virtual ~IGpuExtensionBinder_v1() = default;

    virtual bool bind_kernels(IGpuKernelRegistry& registry) const = 0;
    virtual bool bind_passes(IGpuPassRegistry& registry) const = 0;
};

}  // namespace ov::intel_gpu::ext
```

---

### 2.3 OV Runtime Dev API 算子构造网关（2A 方案）

#### 2.3.1 `ov::ICore` 增量 (`src/inference/dev_api/openvino/runtime/icore.hpp`)

在 `icore.hpp` 顶部补充 `#include "openvino/core/extension.hpp"`，并在 `ov::ICore` 类末尾追加 3 个带默认实现的虚函数（**不破坏任何已有 `ICore` Mock 子类编译**；默认实现紧邻 `ov::ICore::~ICore() = default;` 写在 `src/inference/src/dev/core_impl.cpp:50` 附近）：

```cpp
// 新增于 class OPENVINO_RUNTIME_API ICore
virtual ov::OutputVector create_op(const std::string& op_type,
                                   const std::string& version_id,
                                   const ov::OutputVector& inputs,
                                   const ov::AnyMap& attributes = {}) const;

virtual std::vector<ov::Extension::Ptr> get_extensions_for_device(const std::string& device_name) const;

virtual uint64_t get_extensions_epoch() const;
```

默认实现：
- `ICore::create_op(...)` 默认抛出 `OPENVINO_THROW("ICore::create_op is not implemented")`；
- `ICore::get_extensions_for_device(...)` 默认返回 `{}`；
- `ICore::get_extensions_epoch()` 默认返回 `0`。

#### 2.3.2 `ov::Core` 公开入口 (`src/inference/include/openvino/runtime/core.hpp`) 与 Dev API 门面 (`op_factory.hpp`)

1. **`ov::Core` 成员方法**：
   ```cpp
   ov::OutputVector create_op(const std::string& op_type,
                              const std::string& version_id,
                              const ov::OutputVector& inputs,
                              const ov::AnyMap& attributes = {}) const;
   ```
   内部通过 `OV_CORE_CALL_STATEMENT(return _impl->create_op(op_type, version_id, inputs, attributes);)` 转发。

2. **Dev API 便捷头文件** (`src/inference/dev_api/openvino/runtime/extension/op_factory.hpp`)：
   ```cpp
   #pragma once
   #include <memory>
   #include <string>
   #include "openvino/core/any.hpp"
   #include "openvino/core/node.hpp"
   #include "openvino/runtime/core.hpp"
   #include "openvino/runtime/icore.hpp"

   namespace ov::runtime::ext {

   inline constexpr const char* kExtensionLifetimeRtInfoKey = "__ov_runtime_extension_so__";

   inline ov::OutputVector create_op(const ov::Core& core,
                                     const std::string& op_type,
                                     const std::string& version_id,
                                     const ov::OutputVector& inputs,
                                     const ov::AnyMap& attributes = {}) {
       return core.create_op(op_type, version_id, inputs, attributes);
   }

   inline std::shared_ptr<ov::Node> create_op_node(const ov::Core& core,
                                                   const std::string& op_type,
                                                   const std::string& version_id,
                                                   const ov::OutputVector& inputs,
                                                   const ov::AnyMap& attributes = {}) {
       auto outputs = core.create_op(op_type, version_id, inputs, attributes);
       OPENVINO_ASSERT(!outputs.empty(), "Extension op '", op_type, "' produced zero outputs.");
       return outputs.at(0).get_node_shared_ptr();
   }

   inline std::shared_ptr<ov::Node> create_op_node(const ov::ICore& core,
                                                   const std::string& op_type,
                                                   const std::string& version_id,
                                                   const ov::OutputVector& inputs,
                                                   const ov::AnyMap& attributes = {}) {
       auto outputs = core.create_op(op_type, version_id, inputs, attributes);
       OPENVINO_ASSERT(!outputs.empty(), "Extension op '", op_type, "' produced zero outputs.");
       return outputs.at(0).get_node_shared_ptr();
   }

   }  // namespace ov::runtime::ext
   ```

#### 2.3.3 `AnyMapAttributeVisitor` 严格类型分发契约（对齐 OpenVINO `AttributeAdapter` 实际路由）

位于 `src/inference/src/dev/extension_runtime.cpp`，实现 `ov::AttributeVisitor`，**精确对齐 OpenVINO 源码中 `attribute_adapter.hpp`、`shape.hpp`、`partial_shape.hpp`、`element_type.hpp` 的实际 `on_adapter` 分发路径**：

| `on_adapter` 重载 | 实际路由至此的 OpenVINO 属性类型 | `ov::AnyMap` 严格接受规则（不做隐式窄化/拓宽） |
|---|---|---|
| `ValueAccessor<bool>&` | `bool` | 仅接受 `any.is<bool>()` |
| `ValueAccessor<int64_t>&` | `int8_t`/`16`/`32`/`64`, `uint8_t`/`16`/`32`/`64` | 1. 若 `auto* u64 = ov::as_type<ov::AttributeAdapter<uint64_t>>(&adapter)`：仅接受 `uint64_t` 并通过 `u64->set(val)` 直写（支持 `> INT64_MAX`）；<br>2. 其他精确整型：接受对应精确类型或 `int64_t`（并检查目标位宽不溢出，严禁接受 `bool`/`float`/`double`/`std::string`） |
| `ValueAccessor<double>&` | `float`, `double`（`AttributeAdapter<float>` 继承自 `ValueAccessor<double>`） | 仅接受 `any.is<double>()` 或 `any.is<float>()`（严禁接受 `int64_t`/`bool`/`std::string`） |
| `ValueAccessor<std::string>&` | `std::string`, `ov::element::Type`（`AttributeAdapter<ov::element::Type>` 继承自 `ValueAccessor<std::string>` 且不覆写 `set_as_any`） | 1. 若 `auto* et = ov::as_type<ov::AttributeAdapter<ov::element::Type>>(&adapter)`：接受 `ov::element::Type`（调用 `et->set(val.get_type_name())`）或合法类型名 `std::string`；<br>2. 普通 `std::string`：仅接受 `std::string` 或 `const char*` |
| `ValueAccessor<std::vector<int64_t>>&` | `std::vector<int64_t>`, `ov::Shape`（`AttributeAdapter<ov::Shape>` 继承自 `IndirectVectorValueAccessor<ov::Shape, std::vector<int64_t>>`） | 若 `ov::is_type<ov::AttributeAdapter<ov::Shape>>(&adapter)`：接受 `ov::Shape`（转 `std::vector<int64_t>`）或非负 `std::vector<int64_t>`；否则仅接受 `std::vector<int64_t>` |
| `ValueAccessor<std::vector<T>>&`（其余向量） | `std::vector<int8/16/32_t>`, `uint8/16/32/64_t`, `float`, `double`, `std::string` | 仅接受对应精确 `std::vector<T>` |
| `ValueAccessor<void>&` | `ov::PartialShape`（`DirectValueAccessor<ov::PartialShape>`）等直接访问类型 | 若 `auto* ps = ov::as_type<ov::AttributeAdapter<ov::PartialShape>>(&adapter)`：仅接受 `ov::PartialShape`（或 `ov::Shape` 显式转为静态 `PartialShape`）；其他未识别类型 Fail-Fast 报错 |

**Fail-Fast 规则**：
1. 若属性名不在 `attributes` 中：保留算子默认构造函数设置的默认值；
2. 若属性名在 `attributes` 中但类型不匹配：立即抛出 `ov::Exception`（明确列出 `op_type`、`attr_name`、期望类型与实际 `any.type_info().name()`）；
3. `visit_attributes` 执行完毕后，调用 `validate_no_unused_attributes()`：若 `attributes` 中存在**未被算子消费的未知键**（如拼写错误 `"alhpa"`），立即抛出 `ov::Exception`。

#### 2.3.4 `CoreImpl::create_op` 查表与**防 `SIGSEGV` 双重生命周期保活协议**

> **为什么不能只把 `SOExtension` 存在 `Node::rt_info` 里？**  
> `OpExtension<T>::create()` 在扩展 DSO 内执行 `std::make_shared<T>()`，其控制块 `std::_Sp_counted_ptr_inplace<T>`（`_M_dispose`/`_M_destroy`）与 `~T()` 均位于扩展 DSO 的 `.text` 段。如果只依赖 `Node::m_rt_info` 持有 DSO 句柄，当 `ov::Core` 先析构、`Node` 随后析构时，`~Node()` 销毁 `m_rt_info` 会在 `~T()` 和 `_M_dispose()` 仍在调用栈上时触发 `dlclose`，导致必现 **`SIGSEGV`**！

本计划采用**双重保活协议**彻底根除该崩溃：

1. **单节点 / `OutputVector` 级保活（`libopenvino.so` 侧 `ExtensionNodeLifetimeGuard`）**：
   在 `CoreImpl::create_op` 内部（编译于 `libopenvino.so`），构造如下结构（**成员声明顺序不可颠倒**：C++ 按逆序析构，确保 `inner_node` 及其位于扩展 DSO 内的控制块先彻底销毁，随后 `owning_ext` 才释放 `payload_owner` 并最终 `dlclose`）：
   ```cpp
   struct ExtensionNodeLifetimeGuard {
       ov::Extension::Ptr owning_ext;        // 先声明 -> 后析构（dlclose 最后执行）
       std::shared_ptr<ov::Node> inner_node; // 后声明 -> 先析构（此时 DSO 仍完整映射）
   };
   ```
   `CoreImpl::create_op` 将 `op_ext->create(inputs, visitor)` 产出的 `raw_node` 写入标记 `raw_node->get_rt_info()[kExtensionLifetimeRtInfoKey] = owning_ext;`（供 `ov::Model::init()` 识别），再用 aliasing `shared_ptr` 包装返回：
   ```cpp
   auto guard = std::make_shared<ExtensionNodeLifetimeGuard>(
       ExtensionNodeLifetimeGuard{owning_ext, raw_node});
   std::shared_ptr<ov::Node> safe_node(guard, guard->inner_node.get());
   ov::OutputVector safe_outputs;
   safe_outputs.reserve(outputs.size());
   for (const auto& out : outputs) {
       safe_outputs.emplace_back(safe_node, out.get_index());
   }
   return safe_outputs;
   ```
2. **`ov::Model` 级保活（复用既有 `ov::Model::m_shared_object`）**：
   - `ov::Model`（`src/core/include/openvino/core/model.hpp:51`）已将 `std::shared_ptr<void> m_shared_object;` 声明为**第一个成员变量**（必然晚于 `m_results`/`m_parameters` 析构），且 `clone_ov_model`（`src/core/src/graph_util.cpp:264`）会自动传递 `m_shared_object`；
   - 在 `ov::Model::init()`（`src/core/src/model.cpp`）中扫描拓扑节点，若发现 `kExtensionLifetimeRtInfoKey`，将所有关联的 `ov::Extension::Ptr` 收集为一个 `std::shared_ptr<std::vector<ov::Extension::Ptr>>` 并链式挂载至 `m_shared_object`（同时保留已有 `m_shared_object` 不被覆盖）；
   - 如此无论是通过 `Core::create_op`、`Core::read_model` 还是 `ov::Model::clone()` 得到的模型，只要 `ov::Model` 或其任一节点存活，扩展 DSO 都绝不会被提前卸载，且析构顺序 100% 安全。

---

## 3. OpenVINO Mainline 最小化改造清单

下表列出对现有 OpenVINO 主干仓库的**全部修改与新增文件**（包含所有显式 CMake 清单，确保无遗漏）：

### 3.1 `src/core`（最小增量，零核心算子/Pass 修改）

| 操作 | 文件路径 | 具体改动内容 |
|---|---|---|
| **新增** | `src/core/include/openvino/core/extension_abi.h` | 定义纯 C ABI 握手结构体 `OvRuntimeExtensionManifest`、状态码、版本宏、工具链指纹及函数原型（见 §2.1） |
| **修改** | `src/core/include/public_headers.cmake` | 在 `PUBLIC_HEADERS` 中登记 `openvino/core/extension_abi.h` |
| **修改** | `src/core/include/openvino/core/extension.hpp` | 包含 `extension_abi.h` 与 `version.hpp`，在末尾新增 `ov::detail::RuntimeExtensionPayload` 与变参 `OPENVINO_CREATE_RUNTIME_EXTENSIONS` 宏（`extern "C"` 回调链接性）；原 `ov::Extension` 与 `OPENVINO_CREATE_EXTENSIONS` 100% 不动 |
| **修改** | `src/core/dev_api/openvino/core/so_extension.hpp` & `src/core/src/so_extension.cpp` | 1. 声明 `OPENVINO_API std::vector<Extension::Ptr> load_extensions(std::shared_ptr<void>& so);` 及 `OPENVINO_API void validate_runtime_extension_manifest(...)`（**必须带 `OPENVINO_API`**，避免 `-fvisibility=hidden`/Windows 下 `ov_core_threading.cpp:65` 等调用点链接失败）；<br>2. 在 `so_extension.cpp` 实现 §2.1.2 完整 7 步握手与 §2.1.3 aliasing `shared_ptr` 封装（仅将 `get_symbol(so, OV_RUNTIME_EXTENSION_ENTRY_NAME)` 隔离在 `try/catch` 中用于回退旧 `create_extensions`；一旦新符号存在，握手失败立即 Fail-Fast 抛 `ov::Exception`） |
| **修改** | `src/core/src/model.cpp` | 在 `ov::Model::init()` 中扫描节点 `rt_info` 的 `"__ov_runtime_extension_so__"`，将收集到的扩展句柄链式提升到 `ov::Model::m_shared_object`（约 15 行，确保 `Model` 及其 `clone()` 析构顺序安全） |

### 3.2 `src/inference`（最小增量，零破坏现有 API 与 Mock）

| 操作 | 文件路径 | 具体改动内容 |
|---|---|---|
| **新增** | `src/inference/dev_api/openvino/runtime/extension/kernel_provider_extension.hpp` | `ov::KernelProviderExtension` 定义（见 §2.2.1） |
| **新增** | `src/inference/dev_api/openvino/runtime/extension/gpu_extension_api.hpp` | 狭义 GPU SPI 定义（见 §2.2.2） |
| **新增** | `src/inference/dev_api/openvino/runtime/extension/op_factory.hpp` | Dev API `create_op` / `create_op_node` 便捷封装（见 §2.3.2） |
| **新增** | `src/inference/src/dev/extension_runtime.cpp` | 实现 `KernelProviderExtension::~KernelProviderExtension()`、`AnyMapAttributeVisitor`（严格按 §2.3.3 路由表）、`discover_runtime_extensions_in_dir()`；**注意兼容 `src/inference/CMakeLists.txt:97-101` 的 Unity Build + PCH（使用独立匿名命名空间/唯一辅助函数名并包含标准头）** |
| **修改** | `src/inference/sources.cmake` | 在 `OV_RUNTIME_SRCS` 中显式登记 `src/dev/extension_runtime.cpp` |
| **修改** | `src/cmake/openvino.cmake` | 在 `dev_api_headers`（第 155–195 行）中登记新增的 3 个 `dev_api/openvino/runtime/extension/*.hpp` 头文件 |
| **修改** | `src/inference/dev_api/openvino/runtime/icore.hpp` | 增加 `#include "openvino/core/extension.hpp"` 及 3 个带默认实现的虚函数：`create_op`、`get_extensions_for_device`、`get_extensions_epoch` |
| **修改** | `src/inference/include/openvino/runtime/core.hpp` & `src/inference/src/cpp/core.cpp` | 1. 新增 `Core::create_op(...)`；<br>2. 在 `Core::Core(const std::filesystem::path&)`（第 73 行 `register_compile_time_plugins()` 之后）调用 `_impl->discover_runtime_extensions()`；<br>3. 更新 `Core::add_extension(const std::filesystem::path&)`（第 188–193 行）：区分 `ov::Exception`（握手/版本校验失败时直接透传原诊断信息，不再误导性地附加 `"Cannot find entry point"` 前缀）与缺失入口的 `std::runtime_error` |
| **修改** | `src/inference/src/dev/core_impl.hpp` & `src/inference/src/dev/core_impl.cpp` | 1. 在 `core_impl.cpp:50`（紧邻 `ov::ICore::~ICore() = default;`）实现 `ICore` 的 3 个默认虚函数；<br>2. 新增 `mutable std::atomic<uint64_t> m_extensions_epoch{0}` 与已加载扩展 DSO 去重集合 `mutable std::unordered_set<const void*> m_loaded_extension_handles`（按 `SOExtension::shared_object().get()` 去重，使「自动发现 + 显式 `add_extension(同一路径)`」保持幂等，不触发重复注册报错，同时对两个不同 DSO 注册同名算子/Pass 保持冲突检测）；<br>3. 在 `add_extensions_unsafe`（第 1873 行）末尾递增 `m_extensions_epoch`；<br>4. 实现 `discover_runtime_extensions()`、`create_op(...)`（含 `ExtensionNodeLifetimeGuard`）与 `get_extensions_for_device(...)`（对 `"GPU.0"` 归一化为 `"GPU"`，返回保留 `SOExtension` 包装层的 `Extension::Ptr`） |

#### 自动发现目录规则（`CoreImpl::discover_runtime_extensions()` 精确行为）

1. **禁用开关（诊断/单测隔离用）**：若环境变量 `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS` 为 `"1"`，直接返回；
2. **目录解析优先级**：
   - 若设置了环境变量 `OV_RUNTIME_EXTENSIONS_DIR` 且非空：扫描该目录；
   - 否则扫描默认目录：`ov::util::get_ov_lib_path() / "openvino_extensions"`（目录不存在时静默返回，对未部署扩展的存量用户 0 影响）；
3. **文件过滤与顺序**：仅扫描平台动态库后缀（Linux `.so`、macOS `.dylib`、Windows `.dll`），按 `std::filesystem::weakly_canonical` 去重并按文件名**字典序**加载；
4. **Fail-Fast 语义**：目录内发现的扩展 DSO 若加载失败或 C ABI 握手校验失败，**立即抛出包含文件路径与原因的 `ov::Exception`**，绝不静默跳过。

### 3.3 `src/plugins/intel_gpu`（零 `cldnn` 核心重构，纯插件层桥接）

| 操作 | 文件路径 | 具体改动内容 |
|---|---|---|
| **新增** | `src/plugins/intel_gpu/include/intel_gpu/plugin/extension_registry.hpp`<br>`src/plugins/intel_gpu/src/plugin/extension_registry.cpp` | 1. `GpuExtensionRegistry`：实现 `IGpuKernelRegistry` + `IGpuPassRegistry`，内部持有 `std::map<ov::DiscreteTypeInfo, GpuKernelDesc>`、分阶段 Pass 列表 `std::vector<RegisteredGpuPass>`、扩展保活列表 `std::vector<ov::Extension::Ptr>` 及 `bool m_frozen = false`；提供 `freeze()`、`find_kernel(type_info)`、`run_passes(stage, model, ctx)`；<br>2. `CreateExtensionGpuOp(ProgramBuilder&, const std::shared_ptr<ov::Node>&, const GpuKernelDesc&)`：将 `GpuKernelDesc` 翻译为 `cldnn::custom_gpu_primitive`：<br>   - 校验静态秩 `<= 4`（动态秩显式抛异常使 `is_op_supported` 干净返回 `false`）；<br>   - 校验 `supported_input_types`；<br>   - 调用可选 `desc.prepare_fn(*op, spec)`（返回 `false` 则抛不支持异常）；<br>   - 当 `!spec.override_gws.empty()` 时清空 `globalSizeRules`、当 `!spec.override_lws.empty()` 时清空 `localSizeRules`（避免被 `custom_primitive.cpp:350-364` 静默忽略）；<br>   - `iidx >= 0` 时调用 `op->get_input_partial_shape(iidx)`（而非会崩溃的 `get_input_shape`）；<br>   - 使用 `op->get_output_size()` 校验输出端口（规避原 `custom.cpp:64` 缺陷）；<br>   - 浮点 `#define` 使用 `std::ostringstream` + `std::locale::classic()` + `std::setprecision(9)` 精确格式化 |
| **修改** | `src/plugins/intel_gpu/sources.cmake` | 在 `GPU_PLUGIN_CORE_SOURCES` 显式登记 `src/plugin/extension_registry.cpp` 与头文件 |
| **修改** | `src/plugins/intel_gpu/include/intel_gpu/plugin/plugin.hpp`<br>`src/plugins/intel_gpu/src/plugin/plugin.cpp` | 1. `Plugin` 新增 `mutable std::mutex m_ext_mutex;`、`mutable uint64_t m_bound_ext_epoch = UINT64_MAX;`、`mutable std::shared_ptr<const GpuExtensionRegistry> m_ext_registry;`；<br>2. 新增 `std::shared_ptr<const GpuExtensionRegistry> get_extension_registry() const`：先判 `auto core = get_core(); if (!core) return nullptr;`（兼容无 `Core` 单测）；再比对 `core->get_extensions_epoch()`，变化时构建新 `GpuExtensionRegistry`、查询 `"IGpuExtensionBinder_v1"`、执行 `bind_kernels` & `bind_passes`、`freeze()` 后原子替换；<br>3. `static` 方法 `clone_and_transform_model` 与 `transform_model`（`plugin.hpp:31,34`）增加可选参数 `std::shared_ptr<const GpuExtensionRegistry> ext_registry = nullptr`；<br>4. 在 `compile_model`（两重载）、`query_model`、`get_max_batch_size`（`plugin.cpp:1081`）与 `get_optimal_batch_size`（`plugin.cpp:1143`）中均获取并透传 `ext_registry` |
| **修改** | `src/plugins/intel_gpu/include/intel_gpu/plugin/transformations_pipeline.hpp`<br>`src/plugins/intel_gpu/src/plugin/transformations_pipeline.cpp` | 1. 构造函数增加可选参数 `std::shared_ptr<const GpuExtensionRegistry> ext_registry = nullptr`；<br>2. 在 `TransformationsPipeline::apply(func)` 中：<br>   - 第 1019 行（`cm_jit_supported` 计算之后、`QDQ_Stripping` 之前）构造只读 `GpuPassContext` 并运行 `m_ext_registry->run_passes(GpuPassStage::PRE_GPU_TRANSFORMATIONS, func, pass_ctx)`；<br>   - 第 2149 行（`PreserveSingleSelectiveSSMOutput` 之后、`ResolveNameCollisions` 之前）运行 `m_ext_registry->run_passes(GpuPassStage::POST_GPU_TRANSFORMATIONS, func, pass_ctx)`；<br>   - **不修改任何 OV Core `CommonOptimizations` 代码** |
| **修改** | `src/plugins/intel_gpu/include/intel_gpu/plugin/compiled_model.hpp` & `.cpp`<br>`src/plugins/intel_gpu/include/intel_gpu/plugin/graph.hpp` & `.cpp`<br>`src/plugins/intel_gpu/include/intel_gpu/plugin/program_builder.hpp` & `.cpp`<br>`src/plugins/intel_gpu/src/plugin/ops/condition.cpp` (`:29`)<br>`src/plugins/intel_gpu/src/plugin/ops/loop.cpp` (`:311`) | 1. 逐层透传 `std::shared_ptr<const GpuExtensionRegistry> ext_registry = nullptr`（包括 `If`/`Loop` 子图内部 `ProgramBuilder` 通过 `p.get_extension_registry()` 透传）；<br>2. **关键析构顺序要求**：在 `CompiledModel`（`compiled_model.hpp:103`）中必须将 `std::shared_ptr<const GpuExtensionRegistry> m_ext_registry;` 声明为**第一个私有成员（严格位于 `m_graphs` 之前）**，确保 `m_graphs` 中的 `cldnn::custom_gpu_primitive::op` 在 `m_ext_registry` 释放 DSO 之前全部销毁；<br>3. `ProgramBuilder::CreateSingleLayerPrimitive`（第 232 行 `while` 内、`m_custom_layers` 后、`factories_map` 前）增加 6 行命中查表调用 `CreateExtensionGpuOp`；<br>4. `ProgramBuilder::GetInputInfo`（`program_builder.cpp:275-277`）中对 `is_legacy_multiple_outputs` 判断增加 `m_ext_registry && m_ext_registry->find_kernel(prevOp->get_type_info())`，确保多输出扩展算子下游端口索引正确 |

### 3.4 根构建系统改造（2 处极小改动）

| 操作 | 文件路径 | 具体改动内容 |
|---|---|---|
| **修改** | `cmake/features.cmake` | 新增 `ov_option(ENABLE_OV_RUNTIME_EXTENSION "Enable OpenVINO Runtime Extension library" OFF)` |
| **修改** | `src/CMakeLists.txt` | 在第 27 行 `include(cmake/openvino.cmake)` 之后追加：<br>```cmake<br>if(ENABLE_OV_RUNTIME_EXTENSION)<br>    add_subdirectory(extension)<br>endif()<br>``` |

---

## 4. `src/extension/` 完整目录结构与验证 OCL Kernel 设计

### 4.1 目录布局

```text
src/extension/
├── CMakeLists.txt                              # 支持 In-Tree 与 Out-of-Tree (上一版 Release SDK) 双模式构建
├── cmake/
│   ├── embed_ocl_kernel.cmake                  # 构建期将 .cl 转为 C++ 原始字符串头，并断言无未解析 #include
│   └── version_script.map                      # Linux 符号导出白名单（仅导出 ov_create_runtime_extensions）
├── include/
│   └── ov_runtime_ext/
│       ├── ext_sdk_compat.hpp                  # 跨 Release SDK 版本宏守卫 (OV_EXT_SDK_AT_LEAST)
│       └── ops/
│           └── ext_scale_add.hpp               # ExtScaleAdd 算子契约与类声明
├── src/
│   ├── extension_entry.cpp                     # OPENVINO_CREATE_RUNTIME_EXTENSIONS + GpuRuntimeKernelExtension
│   ├── ops/
│   │   └── ext_scale_add.cpp                   # GPU-only ov::op::Op（无 CPU evaluate）
│   └── gpu/
│       ├── primitives/
│       │   ├── gpu_primitives_registry.hpp     # 汇总 src/extension 下所有 GPU primitive descriptor 注册函数
│       │   └── ext_scale_add_primitive.cpp     # ExtScaleAdd 的 GpuKernelDesc（参数/宏/GWS-LWS/类型约束）
│       ├── passes/
│       │   ├── gpu_passes_registry.hpp         # 汇总 GPU 插件内部 Pass 注册函数
│       │   ├── fuse_scale_add.hpp
│       │   └── fuse_scale_add.cpp              # GPU 插件内部融合 Pass（Mul+Add -> ExtScaleAdd）
│       └── kernels/
│           └── ext_scale_add.cl                # 验证用 Pitch-Safe OpenCL C 内核
└── tests/
    ├── CMakeLists.txt
    ├── mock_bad_ext_dso.cpp                    # 负向测试用 Mock DSO（模拟坏 ABI / N-2 / N+1 / 工具链失配）
    ├── mock_legacy_ext_dso.cpp                 # 历史仅导出 create_extensions 的回退兼容性 Mock DSO
    ├── test_c_abi_handshake.cpp                # C ABI 握手与上一版 Release / 不支持版本矩阵测试
    └── test_gpu_ext_e2e.cpp                    # 全链路 E2E（自动发现、Dev API、IR 往返、GPU OCL、CPU Fail-Fast、GPU Pass 隔离）
```

### 4.2 Extension Node：`ov::op::extension::ExtScaleAdd`

- **TypeInfo**：`OPENVINO_OP("ExtScaleAdd", "extension")`
- **数学语义**：$y_i = x_i \cdot \alpha + \beta$
- **输入/输出**：
  - Input 0：`x` — 支持 `ov::element::f32`、`ov::element::f16`，支持任意 1D–4D 静态及动态 `PartialShape`；
  - Output 0：`y` — 与 `x` 相同的 `element::Type` 和 `PartialShape`。
- **属性（`visit_attributes`）**：
  - `"alpha"`：`float`（默认 `1.0f`）
  - `"beta"`：`float`（默认 `0.0f`）
- **核心契约实现要点**：
  - `validate_and_infer_types()`：通过 `NODE_VALIDATION_CHECK` 校验 `get_input_size() == 1`、类型属于 `{f32, f16}`、静态秩 `<= 4`，调用 `set_output_type(0, get_input_element_type(0), get_input_partial_shape(0))`；
  - `clone_with_new_inputs(const ov::OutputVector& new_args)`：创建新 `ExtScaleAdd(new_args.at(0), m_alpha, m_beta)`，并复制 `rt_info`；
  - **故意不实现 `evaluate()` / `has_evaluate()`**：`has_evaluate()` 保持基类 `false`，用于真实校验 ConstantFolding 安全跳过、GPU 正常执行、CPU Fail-Fast 的 GPU-only 算子行为。

### 4.3 GPU Primitive Descriptor：`src/extension/src/gpu/primitives/ext_scale_add_primitive.cpp`

```cpp
ov::intel_gpu::ext::GpuKernelDesc make_ext_scale_add_kernel_desc() {
    using namespace ov::intel_gpu::ext;
    GpuKernelDesc desc;
    desc.kernel_entry_point = "ext_scale_add_kernel";
    desc.kernel_source = ov::runtime_ext::kernels::kExtScaleAddClSource; // 由 embed_ocl_kernel.cmake 生成
    desc.build_options = "-cl-mad-enable";

    // 参数顺序与 ext_scale_add.cl 签名严格一致: (__global const INPUT0_TYPE* src, __global OUTPUT0_TYPE* dst)
    desc.params = {
        {GpuKernelParamType::INPUT,  0u, 0u, GpuBufferFormat::BFYX, ""},
        {GpuKernelParamType::OUTPUT, 0u, 0u, GpuBufferFormat::BFYX, ""},
    };

    // 将 ExtScaleAdd 的 alpha / beta 属性注入为 OpenCL 编译期宏
    desc.defines = {
        {"EXT_ALPHA", "alpha", "1.0", "", ""},
        {"EXT_BETA",  "beta",  "0.0", "", ""},
    };

    // 按输出张量元素总数一维展开分派（兼容静态与动态 1D-4D shape）
    desc.work_size.dim_source_input_index = -1;
    desc.work_size.global_size_rules = {"B*F*Y*X", "1", "1"};
    desc.work_size.local_size_rules = {};  // 由 OpenCL 运行时自动选优 LWS

    desc.supported_input_types = {ov::element::f32, ov::element::f16};
    return desc;
}
```

### 4.4 验证用 OpenCL C Kernel：`src/extension/src/gpu/kernels/ext_scale_add.cl`

采用**标准 4D Pitch 寻址**（对齐 `custom_gpu_primitive_test.cpp:871-908` 规范），即使上游接有带 padding 或 in-place `Crop` 的张量也可保证 100% 寻址正确：

```opencl
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifdef cl_khr_fp16
#    pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

// 由 cldnn::ocl::custom_gpu_primitive_impl 自动注入的宏：
//   INPUT0_TYPE, OUTPUT0_TYPE, INPUT0_OFFSET, OUTPUT0_OFFSET,
//   INPUT0_PITCHES = (uint[]){pB, pF, pY, pX},
//   OUTPUT0_PITCHES = (uint[]){pB, pF, pY, pX},
//   OUTPUT0_DIMS = (uint[]){B, F, Y, X}
// 由 GpuKernelDesc::defines 自动注入的宏：
//   EXT_ALPHA, EXT_BETA

__kernel void ext_scale_add_kernel(
    const __global INPUT0_TYPE* restrict input0,
    __global OUTPUT0_TYPE* restrict output0) {
    const uint gid = (uint)get_global_id(0);
    const uint B = OUTPUT0_DIMS[0];
    const uint F = OUTPUT0_DIMS[1];
    const uint Y = OUTPUT0_DIMS[2];
    const uint X = OUTPUT0_DIMS[3];
    const uint total_elements = B * F * Y * X;
    if (gid >= total_elements) {
        return;
    }

    const uint x_idx = gid % X;
    const uint tmp0  = gid / X;
    const uint y_idx = tmp0 % Y;
    const uint tmp1  = tmp0 / Y;
    const uint f_idx = tmp1 % F;
    const uint b_idx = tmp1 / F;

    const uint in_offset = INPUT0_OFFSET
        + b_idx * INPUT0_PITCHES[0]
        + f_idx * INPUT0_PITCHES[1]
        + y_idx * INPUT0_PITCHES[2]
        + x_idx * INPUT0_PITCHES[3];

    const uint out_offset = OUTPUT0_OFFSET
        + b_idx * OUTPUT0_PITCHES[0]
        + f_idx * OUTPUT0_PITCHES[1]
        + y_idx * OUTPUT0_PITCHES[2]
        + x_idx * OUTPUT0_PITCHES[3];

    const float val = (float)input0[in_offset];
    const float res = val * (float)(EXT_ALPHA) + (float)(EXT_BETA);
    output0[out_offset] = (OUTPUT0_TYPE)res;
}
```

> **离线代码嵌入与构建门禁（`cmake/embed_ocl_kernel.cmake`）**：
> - 将 `ext_scale_add.cl` 转换为 C++ `constexpr const char kExtScaleAddClSource[]` 头文件；
> - 构建期强制断言：源码中**不存在未解析的 `#include`** 且包含预期入口符号 `ext_scale_add_kernel`，否则构建立即失败。

### 4.5 GPU 插件内部 Pass：`src/extension/src/gpu/passes/fuse_scale_add.cpp`

- **基类**：`ov::pass::MatcherPass`
- **注册阶段**：`GpuPassStage::PRE_GPU_TRANSFORMATIONS`（仅在 Intel GPU 插件 `TransformationsPipeline::apply` 中运行，**绝不注册进 `ov::pass::CommonOptimizations`**）
- **匹配模式**：
  - 匹配 `Add(Multiply(x, Constant_alpha), Constant_beta)`，其中：
    - `x` 为 `f32`/`f16` 且静态秩 `<= 4`；
    - `Constant_alpha` 与 `Constant_beta` 为标量（`shape_size == 1`）；
    - 为避免误伤无关模型，校验 `Add` 节点上存在 `rt_info["ov_ext_enable_scale_add_fusion"] == true`；
- **重写动作**：
  - 提取 `alpha`、`beta` 标量浮点值，构造 `std::make_shared<ov::op::extension::ExtScaleAdd>(x, alpha, beta)`，设置友好名称，`ov::copy_runtime_info({mul, add}, ext_node)` 并执行 `ov::replace_node(add, ext_node)`；
  - 因为运行在 `TransformationsPipeline::apply` 内部（`m_ext_registry` 在整个 `compile_model` / `query_model` 及后续 `CompiledModel` 生命周期内均持有 `SOExtension`），新创建的 `ExtScaleAdd` 节点在编译、克隆及推理全周期内均安全保活。

### 4.6 扩展库入口与构建隔离（`extension_entry.cpp` + `CMakeLists.txt`）

#### 4.6.1 导出符号白名单（`cmake/version_script.map`）

```text
{
    global:
        ov_create_runtime_extensions;
    local:
        *;
};
```

配合 `-fvisibility=hidden -fvisibility-inlines-hidden`（Linux）及 MSVC 显式仅导出入口符号，确保扩展库**仅导出 1 个 C 符号** `ov_create_runtime_extensions`。

#### 4.6.2 双模式 CMake 构建（支持面向「上一版 Release SDK」同源构建）

使用**标准 CMake `add_library(openvino_runtime_extension SHARED ...)`**（不依赖 OpenVINO 内部 `ov_add_target` 宏），确保 In-Tree 与 Out-of-Tree 构建零差异：

```cmake
cmake_minimum_required(VERSION 3.16)
project(openvino_runtime_extension LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # Mode 2: Out-of-Tree 构建 — 使用目标 Release R (如上一版 N-1) 已安装的 Developer Package SDK
    # OpenVINODeveloperPackageConfig.cmake 位于 <sdk>/developer_package/cmake，并自动 find_dependency(OpenVINO)
    set(OV_EXT_STANDALONE ON)
    find_package(OpenVINODeveloperPackage REQUIRED)
else()
    # Mode 1: In-Tree 构建 — 跟随 OpenVINO 主仓构建
    set(OV_EXT_STANDALONE OFF)
endif()

add_library(openvino_runtime_extension SHARED ...)
target_link_libraries(openvino_runtime_extension PRIVATE openvino::runtime openvino::runtime::dev)
set_target_properties(openvino_runtime_extension PROPERTIES
    CXX_STANDARD 17
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${OV_EXT_OUTPUT_DIR}/openvino_extensions"
    RUNTIME_OUTPUT_DIRECTORY "${OV_EXT_OUTPUT_DIR}/openvino_extensions"  # 兼容 Windows DLL
)
```

- **严禁链接 `openvino_intel_gpu_plugin` 或任何 `cldnn` 内部库**；
- CPack 安装归属独立组件 `runtime_extension`，**不导出 CMake Link Target**（物理阻断上层如 GenAI 直接链接 `openvino_runtime_extension`）。

---

## 5. 分步实施顺序与里程碑（Work Breakdown）

为保证每一步均可独立编译、回归与 Review，按以下 6 个顺序步骤推进：

| 步骤 | 名称 | 涉及文件 | 构建与阶段验收标准 |
|---|---|---|---|
| **Step 1.1** | C ABI 握手层、`so_extension` 升级与 `Model` 保活 | `extension_abi.h`、`public_headers.cmake`、`extension.hpp`、`so_extension.hpp/.cpp`、`model.cpp` | `openvino` 主库编译通过；通过 `ov_ncc_naming_style` 检查；历史 `OPENVINO_CREATE_EXTENSIONS` 单测 100% 通过 |
| **Step 1.2** | `ov::Extension` C++ SPI、自动发现与 Dev API `create_op` | `kernel_provider_extension.hpp`、`gpu_extension_api.hpp`、`op_factory.hpp`、`extension_runtime.cpp`、`sources.cmake`、`openvino.cmake`、`icore.hpp`、`core.hpp/.cpp`、`core_impl.hpp/.cpp` | `openvino` 主库（含 Unity/PCH 模式）及现有 `ov_inference_unit_tests` 全部通过（确认未破坏任何 `ICore` Mock） |
| **Step 1.3** | Intel GPU 插件桥接（`GpuExtensionRegistry` + Kernel + GPU 内部 Pass） | `extension_registry.hpp/.cpp`、`sources.cmake`、`plugin.hpp/.cpp`、`transformations_pipeline.hpp/.cpp`、`compiled_model.hpp/.cpp`、`graph.hpp/.cpp`、`program_builder.hpp/.cpp`、`condition.cpp`、`loop.cpp` | `openvino_intel_gpu_plugin` 编译通过；未加载扩展时既有 GPU 单测零回归 |
| **Step 1.4** | 创建 `src/extension/`（Node + Primitive + Pass + Pitch-Safe OCL Kernel） | `cmake/features.cmake`、`src/CMakeLists.txt` 及 `src/extension/` 全部源码与 CMake 脚本 | `-DENABLE_OV_RUNTIME_EXTENSION=ON` 编译产出 `openvino_extensions/libopenvino_runtime_extension.so`；`nm -D` 仅见 1 个导出符号 `ov_create_runtime_extensions` |
| **Step 1.5** | 编写全量测试集（C ABI 握手矩阵 + Dev API + GPU E2E + Pass 隔离） | `src/extension/tests/*` | 无 GPU 环境：UT-1、UT-2、UT-5 100% 通过；有 Intel GPU 环境：UT-1 ~ UT-5 100% 通过 |
| **Step 1.6** | 上一版 Release SDK 同源构建与符号门禁验证 | Out-of-Tree 构建验证 | 安装含 `developer_package` 组件的 SDK 后，执行 `cmake -S src/extension` 独立编译通过并完成符号闭包与跨版本拒绝门禁 |

---

## 6. 详细测试与验证矩阵（Verification Plan）

### 6.1 UT-1：C ABI 握手与版本兼容矩阵（`test_c_abi_handshake.cpp` + `mock_bad_ext_dso.cpp` + `mock_legacy_ext_dso.cpp`）

无须 GPU 硬件，在任何 CI 节点强制执行：

| 用例编号 | 场景 | 预期结果 |
|---|---|---|
| `Handshake.CurrentVersionSuccess` | 正常 `libopenvino_runtime_extension.so`（与宿主同版本） | `core.add_extension(path)` 成功 |
| `Handshake.PrevReleaseCompatWindow` | 调用 `validate_runtime_extension_manifest(...)` 传入 `compat_prev = (N-1)` 与 `manifest.ov_version = (N-1)` | 校验通过（不抛异常） |
| `Handshake.UnsupportedOlderVersionFailFast` | Mock DSO 报告 `ov_version = N-2`（不在支持窗口） | **抛出 `ov::Exception`**，报错含 `OV version mismatch` 且不带误导性 `"Cannot find entry point"` |
| `Handshake.UnsupportedNewerVersionFailFast` | Mock DSO 报告 `ov_version = N+1` | **抛出 `ov::Exception`** |
| `Handshake.AbiMajorMismatchFailFast` | Mock DSO 报告 `abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR + 1` | **抛出 `ov::Exception`**，绝不回退旧入口 |
| `Handshake.AbiMinorTooNewFailFast` | Mock DSO 报告 `abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR + 1` | **抛出 `ov::Exception`** |
| `Handshake.ToolchainMismatchFailFast` | Mock DSO 翻转 `toolchain_abi_flags` 中 `CXX11_ABI` / `DEBUG_CRT` 位 | **抛出 `ov::Exception`** |
| `Handshake.StructSizeTooSmallFailFast` | Mock DSO 返回 `struct_size = 16` | **抛出 `ov::Exception`** 且不解引用坏指针 |
| `Handshake.LegacyCreateExtensionsFallback` | `mock_legacy_ext_dso`（仅导出旧 `create_extensions`） | 正常回退并加载成功（向后兼容） |
| `Handshake.DuplicateLoadIdempotent` | 自动发现加载后再次 `core.add_extension(同一路径)` | 幂等成功，不触发重复 Kernel/Pass 注册冲突 |
| `Handshake.DestroyPayloadOrderCheck` | 统计 `destroy_payload` 回调并在 `Core` 析构后校验 | `destroy_payload` 恰好调用 1 次且早于 DSO 卸载 |

### 6.2 UT-2：Dev API `Core::create_op` 与生命周期安全（`test_gpu_ext_e2e.cpp`）

| 用例编号 | 场景 | 预期结果 |
|---|---|---|
| `DevApi.CreateOpWithAttrs` | `core.create_op("ExtScaleAdd", "extension", {param}, {{"alpha", 2.5f}, {"beta", -1.0f}})` | 成功创建节点，输出 shape/type 推导正确，`alpha/beta` 属性精确生效 |
| `DevApi.CreateOpDefaultAttrs` | 省略 `attributes` | 使用默认值 `alpha=1.0f, beta=0.0f` |
| `DevApi.CreateOpWrongAttrTypeFailFast` | 传入 `{{"alpha", std::string("bad")}}` 或 `{{"alpha", int64_t(2)}}` | **Fail-Fast 抛出 `ov::Exception`**（不做隐式类型转换） |
| `DevApi.CreateOpUnknownAttrFailFast` | 传入 `{{"alhpa", 2.0f}}`（拼写错误） | **Fail-Fast 抛出 `ov::Exception`** 指出未知属性 `alhpa` |
| `DevApi.MultiCoreIsolation` | `core1` 加载扩展、`core2` 不加载扩展（禁用自动发现） | `core1.create_op` 成功；`core2.create_op` 抛未找到异常，互不污染 |
| `DevApi.StandaloneNodeAndModelOutliveCore` | `ov::Core` 在子作用域析构，但独立 `OutputVector` 与 `ov::Model`（及其 `clone()`）仍存活并最终析构 | 借助 `ExtensionNodeLifetimeGuard` 与 `Model::m_shared_object` 保活，无段错误 / ASan 报错 |
| `DevApi.IrSerializeAndReadModelRoundTrip` | 将包含 `ExtScaleAdd` 的 `ov::Model` 用 `ov::serialize` 写出 `.xml/.bin`，再用 `core.read_model` 读回 | 读回节点类型与 `alpha/beta` 属性 100% 一致（`XmlSerializer` 安全跳过内部保活标记） |

### 6.3 UT-3：GPU 端到端 OCL Kernel 执行与异构行为（需 Intel GPU 环境）

| 用例编号 | 场景 | 预期结果 |
|---|---|---|
| `GpuE2E.ExplicitAddExtensionStaticFP32` | 禁用自动发现 -> 显式 `core.add_extension` -> `create_op("ExtScaleAdd")` -> `compile_model("GPU", {ov::hint::inference_precision(ov::element::f32)})` -> 推理 `[1, 3, 8, 8]` `f32` | 输出与参考值 $x \cdot \alpha + \beta$ 误差 `< 1e-5` |
| `GpuE2E.StaticFP16AndDefaultPrecision` | 分别以 `f16` 模型及 GPU 默认精度（`f16` 自动转换）编译推理 | 输出误差 `< 1e-2` |
| `GpuE2E.DynamicShape` | 输入 shape `[?, 4, ?, ?]`（`f32` 显式精度），连续用 `[1, 4, 5, 6]` 与 `[2, 4, 3, 7]` 推理 | 两次动态推理均成功且精度 `< 1e-5` |
| `GpuE2E.AutoDiscoveryViaEnvVar` | 设置 `OV_RUNTIME_EXTENSIONS_DIR` 指向构建输出目录，不调 `add_extension` 直接 `create_op` + `compile_model("GPU")` | 自动发现生效并推理通过 |
| `GpuE2E.AutoDiscoveryViaDefaultDir` | 不设环境变量，扩展位于 `<ov_lib_path>/openvino_extensions/` | 自动发现生效并推理通过 |
| `GpuE2E.AddExtensionAfterGetAvailableDevices` | 先调用 `core.get_available_devices()`（提前触发 GPU 插件加载），再调 `core.add_extension`，再 `compile_model("GPU")` | `m_extensions_epoch` 触发刷新，编译执行成功 |
| `GpuE2E.QueryModelGpuAndCpuFailFast` | `core.query_model(model, "GPU")` 返回 `ExtScaleAdd`；`core.compile_model(model, "CPU")` 失败 | GPU `query_model` 命中；CPU 明确 Fail-Fast 抛异常 |
| `GpuE2E.CompiledModelOutlivesCore` | `compile_model("GPU")` 后销毁 `ov::Core`，继续执行 `infer()` 并销毁 `CompiledModel` | `CompiledModel::m_ext_registry`（声明在 `m_graphs` 之前）安全保活，无崩溃 |

### 6.4 UT-4：GPU Plugin 内部 Pass 扩展与 OV Core Common Pass 隔离测试

| 用例编号 | 场景 | 预期结果 |
|---|---|---|
| `GpuPass.FuseScaleAddOnGpuOnly` | 构造**纯标准算子图** `Parameter -> Multiply(const 3.0) -> Add(const -0.5) -> Result`（在 `Add` 标注 `rt_info["ov_ext_enable_scale_add_fusion"] = true`）：<br>1. `compile_model(model, "GPU", {ov::hint::inference_precision(ov::element::f32)})` 并检查 `compiled_model.get_runtime_model()`；<br>2. `compile_model(model, "CPU")` 并推理 | 1. GPU 运行时图中出现 `"CustomGPUPrimitive"`（由 `ExtScaleAdd` 降低而来）且输出误差 `< 1e-5`；<br>2. CPU 端完全不受 GPU 扩展 Pass 影响，照常执行原始 `Multiply+Add` 且输出一致，证明 **OV Core Common Pass 零侵入** |

### 6.5 UT-5：符号卫生与 Out-of-Tree SDK 门禁

```bash
# 1. 验证 Linux 扩展动态库仅导出唯一 C 握手符号
nm -D --defined-only openvino_extensions/libopenvino_runtime_extension.so | grep ' T '
# 预期仅输出：ov_create_runtime_extensions

# 2. 验证零直接依赖 GPU 插件（DT_NEEDED 仅含 libopenvino 与系统库）
readelf -d openvino_extensions/libopenvino_runtime_extension.so | grep NEEDED
# 预期不含 libopenvino_intel_gpu_plugin.so

# 3. 安装带 developer_package 组件的目标 Release SDK（含上一版 N-1）后执行 Out-of-Tree 构建
cmake --install <ov_build_dir> --prefix <target_release_sdk>
cmake --install <ov_build_dir> --prefix <target_release_sdk> --component developer_package

cmake -S src/extension -B build_ext_standalone \
    -DOpenVINODeveloperPackage_DIR=<target_release_sdk>/developer_package/cmake
cmake --build build_ext_standalone -j
```

---

## 7. 关键风险与缓解措施

| 风险点 | 潜在后果 | 缓解措施（已纳入本计划） |
|---|---|---|
| **1. `Node` / `CompiledModel` 晚于 `ov::Core` 析构引发 `dlclose` 崩溃** | 节点析构调用栈仍在扩展 DSO `.text` 时触发 `dlclose` 导致必现 `SIGSEGV` | 三重安全析构顺序保障：① `libopenvino.so` 侧 `ExtensionNodeLifetimeGuard`（`owning_ext` 先声明后析构）；② `ov::Model::init()` 提升至首成员 `m_shared_object`；③ `CompiledModel::m_ext_registry` 声明在 `m_graphs` 之前 |
| **2. `custom_gpu_primitive` 上游约束与缺陷** | `BFZYX` 抛异常、`override_gws` 被 `globalSizeRules` 静默忽略、`custom.cpp:64` 输出索引误判、动态秩抛异常 | 枚举精确收敛为 `{ANY, BFYX, BYXF, YXFB, FYXB}`；独立函数 `CreateExtensionGpuOp` 中按 `override_gws/lws` 清空规则、按 `get_output_size()` 校验输出端口、按 `get_input_partial_shape` 处理输入并显式拒绝动态秩 |
| **3. 头文件包含顺序导致工具链 ABI 标志位误判** | `libc++` 或旧 ABI `libstdc++` 在未先包含 STL 头时宏未定义，引发自握手失败 | `extension_abi.h` 在 `#ifdef __cplusplus` 下强制 `#include <cstddef>` 并覆盖 `_GLIBCXX_DEBUG`；将 `compiler_id` 与 ABI 强校验位解耦 |
| **4. GPU 默认 `inference_precision=f16` 与 padded/cropped 张量** | FP32 测试被自动转为 FP16 导致精度不达 `< 1e-5`；扁平 `INPUT0_OFFSET + gid` 在 padded buffer 下读取错位 | `ext_scale_add.cl` 采用标准 4D `INPUT0_PITCHES`/`OUTPUT0_PITCHES` 寻址并兼容 `f32`/`f16`；FP32 精度用例显式指定 `ov::hint::inference_precision(ov::element::f32)` |
| **5. `get_available_devices()` 早于 `add_extension()` 与重复加载** | 提前冻结导致后加扩展失效；自动发现 + 显式加载同一路径触发重复注册报错 | `CoreImpl` 维护单调 `m_extensions_epoch` 触发 GPU 懒刷新不可变快照，并按 DSO 句柄对同一库重复加载做幂等去重 |
| **6. 模型缓存（`ov::cache_dir`）与动态扩展算子** | `custom_gpu_primitive::save/load` 未序列化 `op` 与动态 worksize 规则 | Phase 1 明确将其列为 Non-Goal（见 §1.3），后续阶段按需扩展 `custom_gpu_primitive` 序列化或引入专用扩展 primitive |
