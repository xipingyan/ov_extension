<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO & GenAI Extension High-Level Concept (v5.1)

> **文档定位**: 面向架构评审（Architecture Review）的 OpenVINO Runtime 与 OpenVINO GenAI 统一扩展体系高阶架构设计  
> **生效范围**: 基线版本 $B$ 合入宿主扩展基础设施后（$\text{Host} \ge B$），从 $B+1$ 周期起面向**紧邻上一个已发布版本（$N-1$）**的单步滑动兼容窗口（`master` $\rightarrow$ $N-1$）  
> **核心组件**: `openvino_runtime_extension`（`openvino` 仓） + `openvino-genai-extension`（`openvino.genai` 仓）

---

## 1. 核心目标与架构定位（Goals & Positioning）

### 1.1 五大架构目标

1. **全栈通用的算子/模型扩展与新架构/新任务使能**：扩展机制在 OpenVINO Runtime 与 GenAI 全栈保持通用（Generic across all GenAI and Runtime components），不绑定任何特定特性、特定引擎或单一文件格式——既支持增强主干既有算子、硬件内核及使能既有 16 类公开管线下的新模型与多阶段拓扑，也支持引入全新架构模块（如显式构图 Explicit Modeling 与声明式可组合流水线 Composable Pipeline）及主干尚未定义专用类的全新任务结构（如 `video2video` 等，由 `ov::genai::GenericPipeline` 承载）。基线 $B$ 就位后，后续在扩展内新增或迭代算子、内核、模型与新任务均无需修改宿主主干代码。
2. **常数级 $O(1)$ 增量验证**：将快速演进的新模型与新特性隔离在伴生扩展包中，已认证的核心发布二进制保持零改动，免除全操作系统、全硬件平台与历史模型矩阵的重复认证。
3. **单步滑动兼容窗口（`master` $\rightarrow$ $N-1$）**：同一套扩展源码在 `master` 演进，通过版本化 `extern "C"` 握手协议在源码层同时适配冻结的 $N-1$ SPI 与跟随主干演进的 `master` SPI；使用目标 $N-1$ 官方 SDK 构建专属扩展包交付客户，下一版 $N$ 可自由演进 SPI 并清理旧适配分支，零长期历史兼容包袱。
4. **对称显式加载底座与主干级开发对等**：对齐 `ov::Core::add_extension`，统一提供进程级显式加载入口 `ov::genai::add_extension(...)`（与既有 `ov::genai::extensions(...)` 属性共底兼容，不造第二套加载框架）；底层补齐内核注册、USM 零拷贝、Scratchpad 缓冲池、Cache 操作、`VariableState` 及 KV / 循环状态缓存等原语，确保扩展具备与主干一致的性能与能力上限。
5. **既有公开 API 零破坏、最小通用入口与单向受控内部接口演进**：100% 保持既有 OpenVINO Runtime 公开 API、既有 16 个 GenAI 强类型公开 Pipeline API 与 `genai-cli` 参数向后兼容；基线 $B$ 仅一次性新增与具体模型无关的两项最小通用公开入口——`ov::genai::add_extension(...)` 与 `ov::genai::GenericPipeline`（主干公开 API 保持独立演进，新任务毕业为专用强类型公开类时统一走标准 PR 评审）；主干绝不引用扩展内部特性，跨模块能力通过对受控内部接口（Runtime `ov::dev::*` 与 GenAI `IHostServices`）做**向后兼容的增量扩展**供扩展单向调用，也不破坏现有插件与主干管线实现。

### 1.2 单一产品契约下的多内部策略并存

* **通用扩展基础设施而非平行产品**：`openvino_genai_extension` 是在 `openvino.genai` 主仓统一治理（In-Tree）下的通用扩展模块，所有 Day-0 开发均在 `master` 同仓推进（随核心包还是扩展包交付属产品规划决策），统一经 `ov::genai` 公开接口访问并遵循同一套一致性测试集（Public API Conformance Suite），不暴露带 `extension::` 前缀的第二套产品接口。
* **多内部实现并存的成熟架构惯例**：在单一公开契约下并存多种内部执行实现，是全栈一贯的策略模式（Strategy Pattern）且对终端用户完全透明：
  * **GPU 算子内核层**：并存 OpenCL（`ocl_v2`）内核与 oneDNN 内核；
  * **GPU 运行时层**：并存 OpenCL Runtime（`ocl_engine`）与 Level Zero Runtime（`ze_engine`）；
  * **OpenVINO GenAI 管线层**：`LLMPipeline` 与 `VLMPipeline` 内部早已并存 Stateful KV 实现与 ContinuousBatching（PagedAttention）后端，扩展后端完全遵循同一整管线策略分发模式。

---

## 2. 总体架构蓝图与核心原则（Architecture Blueprint & Principles）

```text
+--------------------------------------------------------------------------------------+
|  User Application & CLI (100% Backward-Compatible + Minimal Generic Entry Points)    |
|  * 显式加载: ov::genai::add_extension(...) [兼容 extensions() 属性] / Core::add_ext   |
|  * 既有 16 类管线: LLM / VLM / CB / Omni / Diffusion / Video / Whisper / ASR / TTS 等 |
|  * 全新任务入口:   ov::genai::GenericPipeline (Canonical AnyMap, 0 扩展头 / 0 链接)   |
|  * CLI 导出量化:   genai-cli export -m <model> [--weight-format int4 ...] <out_dir>   |
+-------------------------------+------------------------------+-----------------------+
                                | (1) 唯一代码显式加载 +       | (2) 导出期经 entry_points
                                |     整管线确定性路由委派      |     匹配扩展 Exporter +
                                |                              |     100% 共享 NNCF 量化
                                v                              v
+--------------------------------------------------------------------------------------+
|  Repository: openvino.genai (In-Tree; 源码支持 SPI_v(N-1) 与 SPI_v(master) 双握手)   |
|  +------------------------------------+    +---------------------------------------+ |
|  | openvino_genai (Host Core, >= B)   |    | openvino_genai_extension (In-Tree)    | |
|  | * ExtensionRegistry (双通道单次加载|===>| * 既有 16 类管线扩展 (新 model_type / | |
|  |   + C 握手 + abi_tag 精确校验)     |入口|   _class_name / GGUF 与多阶段拓扑)    | |
|  | * 单一 RouteResolver (含重入护栏)  |委派| * 全新架构与新任务 (Explicit Modeling | |
|  | * GenericPipeline + CanonicalRewrap|    |   / Composable Pipeline / V2V 等)     | |
|  | * 本地 Extension*Adapter (零PImpl) |<---| * 单向复用主干 Core / Tokenizer / CB  | |
|  | * IHostServices (CB inputs_embeds  |单向|   调度器 / KV 缓存与跨阶段零拷贝原语  | |
|  |   / KV & State / RemoteContext)    |复用| * 纯 Python 导出插件轮子              | |
|  +------------------+-----------------+    +------------------+--------------------+ |
+---------------------|-----------------------------------------|----------------------+
                      | 透传宿主 singleton_core() & RemoteContext| 跨仓零直接二进制链接
                      | ov::dev::* 向后兼容增量扩展              | (共享纯头文件 Op Schema)
                      v                                         v
+--------------------------------------------------------------------------------------+
|  Repository: openvino (演进既有 ov::Extension 体系; Host >= B)                        |
|  +------------------------------------+    +---------------------------------------+ |
|  | libopenvino + Plugins (Host Core)  |    | openvino_runtime_extension (In-Tree)  | |
|  | * 向后兼容扩展 ov::dev::* (暴露新  |<-->| * 既有算子/融合模式调优内核 (`ocl_v2`) | |
|  |   内部算子 / Core->IPlugin 下发)   |内部| * OpExtension (原生支持 GPU-only 算子)| |
|  | * Core::create_op + Model 级保活   |SPI | * KernelProviderExtension: USM 零拷贝 | |
|  | * IGpuKernelRegistry (窄接口隔离)  |    |   · Scratchpad · Cache 操作 · State   | |
|  +------------------------------------+    +---------------------------------------+ |
+--------------------------------------------------------------------------------------+
```

### 六项核心架构原则

1. **In-Tree 同仓治理与单向能力依赖（仅扩展引用主干特性，主干绝不引用扩展特性）**：扩展常驻 `openvino` 与 `openvino.genai` 主仓，共享编码规范、公共类型与 CI。主干代码绝不感知、查找或反向调用扩展内部的具体特性，仅在管线构造最外层执行整管线路由委派，并通过向后兼容演进的受控内部接口（Runtime `ov::dev::*` 与 GenAI `IHostServices`）向扩展单向暴露主干基础能力；同时严禁跨 DSO 耦合插件私有头（如 `cldnn`）或 GenAI 易变私有 `PImpl` 类布局，确保主干自由重构不受阻碍。
2. **同源按版构建与双协议握手（`master` $\rightarrow$ $N-1$）**：交付产物按目标版本 SDK 分别构建（不做跨版本单二进制包）；源码层依托版本化 `extern "C"` 握手在薄绑定层同时适配冻结的 `SPI_v(N-1)` 与演进中的 `SPI_v(master)`，加载期执行精确 `spi_major/minor` 与 `abi_tag` 校验。
3. **跨仓扩展零直接链接**：`openvino_genai_extension` 不直接链接 `openvino_runtime_extension`，双方仅通过纯头文件版本化 Op Schema 与标准 IR 协同，运行期经宿主透传的 `ov::Core&` 闭环。
4. **全量 CI 验证，按需裁剪交付（Build All, Ship Slim）**：主干 CI 默认全量编译验证所有扩展模块；支持通过构建开关按客户需求裁剪仅含指定模型与算子的精简包。
5. **纯 Python 导出插件与标准产物结构**：Python 导出端采用纯 Python 轮子（不引入独立 pybind11 原生 C++ 扩展模块），经宿主构图桥接产出同源 ABI 的标准 `ov::Model` 并沿用标准默认 IR 文件名。
6. **唯一代码显式加载与零 Override 确定性路由**：动态库装载**仅由用户代码显式调用 `add_extension()`（或兼容属性 `ov::genai::extensions`）触发**，**彻底移除通过模型目录配置文件（如 `pipeline.yaml`）声明路径加载扩展的机制**；未加载扩展或属于未修改存量模型时 100% 走主干原生路径（零 Override），缺失扩展或校验失败立即 Fail-Fast 报错，绝不静默回退。

---

## 3. 宿主基线能力、显式加载接口、内部 SPI 与统一路由

### 3.1 基线版本 $B$ 核心宿主能力分工

| 所属仓库 | 宿主架构模块 | 职责与边界定义 |
| --- | --- | --- |
| `openvino` | `ov::Extension` 与向后兼容 `ov::dev::*` 扩展 | 复用 `OpExtension<T>` 算子底座；向后兼容增量扩展 `ov::dev::*` 以支持新内部算子暴露、`Core` $\rightarrow$ `IPlugin` 下发及缓存/状态对接，现有公开 API 与硬件插件零破坏 |
| `openvino` | `KernelProviderExtension` 与 `IGpuKernelRegistry` | 在插件初始化期（bind-once & freeze）通过隔离插件私有头的窄接口内部 SPI 提供内核注册、USM 零拷贝、Scratchpad、Cache 操作与 `VariableState` 支持 |
| `openvino` | `Core::create_op` 与模型级生命周期保活 | 按 `(op_type, version_id, inputs, AnyMap)` 动态实例化已注册扩展算子，并将扩展库句柄绑定至 `ov::Model` 生命周期 |
| `openvino.genai` | `ov::genai::add_extension` 与 `ExtensionRegistry` | 对称提供进程级显式加载入口（与 `ov::genai::extensions` 属性共享同一底座），单次 `dlopen` 双通道探测并注册 GenAI 扩展与 Runtime 算子扩展 |
| `openvino.genai` | 单一 `RouteResolver` 与宿主本地薄适配器 | 在全族 16 个公开 Pipeline 的 `read_model` 前执行单次整管线路由（含重入护栏 `RouteReentrancyGuard`，主干内部零扩展侵入），由本地薄 `Extension*Adapter` 隔离内部 `*ImplBase` 变化 |
| `openvino.genai` | `ov::genai::GenericPipeline` 与 `ExtensionGenericAdapter` | 承载主干尚未定义专用类的全新任务结构；通过 Canonical Value Set 校验与宿主出口浅重建（Canonical Re-wrap）保障跨 DSO / Python 类型安全与张量保活 |
| `openvino.genai` | `IHostServices`（供扩展单向复用的主干服务） | 向扩展单向注入进程级 `singleton_core()` 及按名查询服务（Tokenizer 工厂、Internal CB `inputs_embeds` API、不透明 KV / 循环状态缓冲与 `RemoteContext` 原语） |
| `openvino.genai` | `genai-cli` 插件发现与共享量化桥接 | 经 Python `entry_points` 按源权重标准架构元数据路由至扩展 Exporter，全精度 `ov::Model` 产出后 100% 共享主干 NNCF 量化管线 |

### 3.2 统一显式加载入口：`ov::genai::add_extension(...)`

为解决扩散/视频单参两阶段构造器（如 `Text2ImagePipeline(models_path)`）无 `properties` 参数导致的加载时序死锁，并统一全族管线的扩展消费，在 `openvino/genai/extensions.hpp` 新增与 `ov::Core::add_extension` 对称的自由函数（同时保留既有 `ov::genai::extensions(...)` 属性并共用同一 `ExtensionRegistry` 底座，编译前自动剥离 `"extensions"` 键防泄漏）：

```cpp
// C++ (openvino/genai/extensions.hpp)
namespace ov::genai {
OPENVINO_GENAI_EXPORTS void add_extension(const std::filesystem::path& library_path);
OPENVINO_GENAI_EXPORTS void add_extension(const std::shared_ptr<ov::Extension>& extension);
OPENVINO_GENAI_EXPORTS void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions);
}
// Python: openvino_genai.add_extension(path | ov.Extension | list[ov.Extension] | type[ov.Op]) -> None
// C API:  ov_status_e ov_genai_add_extension(const char* library_path);
```

* **单次装载双通道分流与强异常安全**：按规范化路径幂等判重后，以 `RTLD_LAZY | RTLD_LOCAL` 单次装载并同时探测 `ov_genai_query_extension`（GenAI C 握手入口）与 `create_extensions`（Runtime 算子/前端扩展入口，经 aliasing `shared_ptr` 保活注入 `singleton_core()`）；两者皆无或任一校验冲突则原子回滚并抛出 `ov::Exception`（进程级累加、不支持动态卸载，`Tokenizer` 维持独立 `ov::Core` 边界）。

### 3.3 GenAI 版本化内部 Extension SPI（单向依赖与双管线槽位）

GenAI 内部 SPI 绝不跨 DSO 暴露或冻结主干私有类（`*ImplBase`、`ContinuousBatchingScheduler`、`KVCacheManager` 等均由同仓薄适配器隔离），仅包含三个正交边界：

1. **版本化 `extern "C"` 握手与防冲突熔断 (`noexcept`)**：校验精确 `spi_major/minor` 与编译期生成的 `abi_tag`（含平台、编译器、统一动态 CRT 与目标版本），并强制拦截扩展声明的模型标识（`declared_model_ids`）、新任务名（`declared_tasks`）及模块名与主干内置模型或其他已加载扩展的任何重名冲突。
2. **单向宿主服务注入 (`IHostServices`)**：主干绝不回调扩展内部特性，而是向下注入 `singleton_core()` 与 `query_service(id)`（提供 Tokenizer、**Internal CB `inputs_embeds` API**、KV/循环状态缓冲、`RemoteContext` 零拷贝及离线构图桥接），供扩展单向组合复用（含在 `RouteReentrancyGuard` 保护下复用主干原生管线）。
3. **两类整管线能力槽位 (`IExtensionModule::query_capability`)**：
   * **`CapabilityId::PipelineProvider`**：面向既有 16 个公开 Pipeline，提供无副作用只读 `probe()` 与 `create_runner()`，返回仅含公开值类型的受控 Runner，由宿主本地 `Extension*Adapter` 桥接并双重保活 `.so`；
   * **`CapabilityId::GenericPipelineProvider`**：面向主干尚未定义专用类的全新任务结构，按 `declared_tasks()` 与只读 `probe()` 创建 `IGenericRunner`，由 `ov::genai::GenericPipeline` 统一承载。

### 3.4 确定性路由机制与四类正交工作流

宿主不在模型目录配置中读取任何库路径，也不在宿主侧对 `pipeline.yaml` 做额外版本或 ABI 检查（二进制兼容已由 `add_extension` 握手闭环，拓扑/算子错误由扩展与 Runtime 直接报错）：

```text
[路径一] 既有 16 类公开 Pipeline 构造入口 --> RouteResolver (早于 read_model，含重入护栏):
  1. 目录含显式管线配置 (如 pipeline.yaml，宿主仅判文件存在性):
       - 未显式注册任何 GenAI 扩展                   --> 立即 Fail-Fast 报错
       - 已注册 PipelineProvider 只读 probe 恰好 1 命中 --> 整管线委派扩展执行 (0 或 >=2 命中立即 Fail-Fast，绝不回退主干)
  2. 标准目录 (genai_config.json / model_index.json / GGUF):
       - 未注册扩展 或 属于主干内置已知模型           --> 100% 走主干原生路径 (零开销、零 Override)
       - 扩展 PipelineProvider 只读 probe 恰好 1 命中 --> 整管线委派扩展执行 (0 命中走主干 | >=2 冲突报错)

[路径二] 全新任务入口 ov::genai::GenericPipeline(task_type_or_empty, models_path, device, props):
  - 显式指定 task_type 或由 models_path/pipeline.yaml 的 task 声明匹配唯一已注册 GenericPipelineProvider；
  - 恰好 1 命中则绑定 ExtensionGenericAdapter 执行；未加载对应扩展 (0 命中) 或冲突 (>=2 命中) 立即 Fail-Fast。
```

由此对应四类正交端到端工作流（均以代码显式调用 `add_extension` 为唯一前提）：

1. **工作流 L0 — 纯算子/内核扩展（Runtime Extension）**：调优既有标准算子内核（如 GPU `ocl_v2`）**免重导出 IR** 直接加速主干管线；引入新 Custom Op（经 `ov::dev::*` 暴露）则重新导出含新算子的标准 IR，由主干原生管线直接运行。
2. **工作流 A — 既有 16 类管线下的无清单新模型架构（`PipelineProvider`）**：命中扩展注册的新 `model_type` / `_class_name` / GGUF 架构名，直接由标准公开 Pipeline 类在入口委派扩展执行，扩展内部单向复用主干服务。
3. **工作流 B — 既有 16 类管线下带纯拓扑配置的多阶段管线（`PipelineProvider` + `pipeline.yaml`）**：针对自定义前端编码/Tiling 或多阶段异构 DAG，模型目录附带纯拓扑 `pipeline.yaml`（零库路径、零平台锁定），应用层仍调用标准公开 Pipeline 类无感运行。
4. **工作流 C — 主干未知的全新任务管线结构（`GenericPipelineProvider` + `GenericPipeline`）**：针对 16 类管线之外的新任务（如 `video2video`），通过 `ov::genai::GenericPipeline` 以零扩展头、零扩展库链接方式动态运行。

---

## 4. OpenVINO Runtime 扩展架构（`REQ-RT`）

### 4.1 算子与硬件内核扩展能力

* **既有标准算子与融合模式的内核增强**：基于 `ov::dev::*` 下发通道、`KernelProviderExtension` 与 `IGpuKernelRegistry`（初始化期 bind-once & freeze），在不修改核心插件二进制的前提下为标准算子或融合子图注册硬件调优内核（如 GPU `ocl_v2` 内核）。
* **全新自定义算子与 GPU-Only 算子一等支持**：通过 `OpExtension<T>`、向后兼容 `ov::dev::*` 内部算子暴露及 `Core::create_op` 引入新算子（含 `ov::Model` 级句柄保活）。原生支持无 CPU `evaluate()` 的 **GPU-only 自定义算子**——编译期 `ConstantFolding` 安全跳过，调度至无对应内核的设备时在 `compile_model` 立即 Fail-Fast。

### 4.2 运行期内存、Scratchpad、Cache 与状态对等契约

1. **GPU USM 与 `ov::RemoteTensor` 零拷贝读写**：直接读写 Device / Shared / Host USM 指针与 `ov::RemoteTensor`，跨扩展与子图边界零拷贝。
2. **宿主插件 Scratchpad 内存池复用**：向宿主插件统一内存池申请并复用临时工作区缓冲，消除动态分配开销与显存碎片。
3. **Cache 操作支持**：完整对接模型/内核编译缓存（Blob Caching）及运行期 KV / 状态 Cache 缓冲区的原地读写与块级操作。
4. **跨请求持久化状态（`ov::VariableState`）**：支持每序列持久化状态张量的声明、初始化、原地更新与重置，与 `InferRequest::query_state()` / `reset_state()` 完整打通。
5. **动态 Shape 与异步执行流同步**：支持动态 Shape 推导、派遣参数运行期更新及设备异步队列/事件同步。

---

## 5. OpenVINO GenAI 扩展架构与 `GenericPipeline`（`REQ-GENAI`）

### 5.1 全新任务通用动态入口：`ov::genai::GenericPipeline` 与零耦合消费方法

为避免新任务迫使应用 `#include` 扩展头并硬链接扩展 `.so/.lib`（导致未来合入主干时命名空间与 ABI 双断裂），主干提供 `ov::genai::GenericPipeline`——**严格限定路由 `GenericPipelineProvider` 新任务，绝不代理既有 16 个主干强类型 Pipeline**，且裁剪无消费方的反射与非通用的 `reshape`/`compile` 接口（静态 shape 通过构造 `properties` 一次传入）：

```cpp
// C++: openvino/genai/generic_pipeline.hpp (均支持 ov::util::StringAny 变参属性重载)
namespace ov::genai {
class OPENVINO_GENAI_EXPORTS GenericPipeline {
public:
    GenericPipeline(const std::string& task_type, const std::filesystem::path& models_path,
                    const std::string& device, const ov::AnyMap& properties = {});
    GenericPipeline(const std::filesystem::path& models_path,  // 由 pipeline.yaml 的 task 字段推断
                    const std::string& device, const ov::AnyMap& properties = {});
    std::string task_type() const;
    ov::AnyMap generate(const ov::AnyMap& inputs);
};
}
```

* **Canonical Value Set 与宿主边界防腐保活（Canonical Re-wrap）**：严禁跨边界传递自定义 C++ `struct`（规避 Linux `RTLD_LOCAL` RTTI 失效/ODR 踩踏、`ov::Any::_so` 私有导致虚表悬空及 Python 崩溃）。入参与出参限定为**封闭规范值集**：空值、标量（`bool`/`int64_t`/`uint64_t`/`double`/`std::string`，入参自动归一化窄整型与 `float`）、**零拷贝大载荷主通道 `ov::Tensor` / `std::vector<ov::Tensor>`**（要求自持有缓冲或宿主标准 `RemoteTensor`，严禁 non-owning `host_ptr` 视图）、标量/字符串数组、递归嵌套 `ov::AnyMap` / `std::vector<ov::AnyMap>`，以及**仅限入参方向**的标准进度回调与 `StreamerVariant`。宿主 `ExtensionGenericAdapter`（`m_library` 先于 `m_runner` 声明保证逆序析构）在返回前于 `libopenvino_genai` 内浅重建 `ov::Any` 外壳，并对每个输出张量执行 `ov::Tensor(t, m_library)` 保活自定义 `Allocator`，确保销毁 `GenericPipeline` 后结果仍安全可读。
* **零扩展头文件、零链接扩展库的动态消费方法**：C++ 应用 CMake 仅链接 `openvino::genai`；Python 端通过专用规范双向转换器与 `py::gil_scoped_release` 暴露 `openvino_genai.GenericPipeline`，所有新任务零新增 pybind11 代码直通（C API 仅保留 `ov_genai_add_extension` 不做字典符号膨胀）：

```cpp
// C++ (CMake 仅 target_link_libraries(app PRIVATE openvino::genai)，零扩展头、零链接扩展库)
ov::genai::add_extension("/path/to/libopenvino_genai_extension.so");
ov::genai::GenericPipeline pipe("video2video", "/models/ltx_v2v", "GPU");
ov::AnyMap out = pipe.generate({{"video", in_video}, {"prompt", std::string("cinematic")}, {"strength", 0.7}});
ov::Tensor result_video = out.at("video").as<ov::Tensor>();  // 零数据拷贝 + 自动保活
```

```python
# Python (零独立 pybind11 轮子，字典与 ov.Tensor 零拷贝双向直通)
ov_genai.add_extension("/path/to/libopenvino_genai_extension.so")
pipe = ov_genai.GenericPipeline("video2video", "/models/ltx_v2v", "GPU")
result_video = pipe.generate(video=in_video, prompt="cinematic", strength=0.7)["video"]
```

### 5.2 单向能力复用：多模态与自定义 Embedding 的 Continuous Batching 组合

含自定义前端（视觉编码、动态 Tiling 或自定义 Embedding 子图）的扩展管线无需在主干管线内部埋设反向钩子，而是由入口整管线委派给扩展 Runner，再由扩展单向调用主干 `IHostServices` 完成组合：

```text
Public ContinuousBatchingPipeline / LLMPipeline / VLMPipeline
  --> RouteResolver 入口整管线委派 --> Host Extension*Adapter --> Extension Runner
        --> (Prefill 前端) 扩展独立执行视觉编码 / 自定义 Embedding 子图与 Tiling，在设备端产出 inputs_embeds
        --> (Schedule & Decode) 扩展经 IHostServices 单向调用主干 Internal CB inputs_embeds API，
            100% 复用主干原生 PagedAttention 批调度器与解码链路
```

### 5.3 缓存、多轮状态与跨阶段设备上下文对等契约

1. **KV Cache 与循环状态缓冲区管理**：经 `IHostServices` 不透明句柄支持分配、读写、驱逐与复用 KV Cache 及循环状态缓冲区（Recurrent / Linear-Attention / SSM State Buffers），宿主 `KVCacheManager` 保持完全封装。
2. **多轮会话状态与流式控制**：完整读写 `ChatHistory`、Tool-Calling 状态、图像与 `VideoMetadata`，驱动 `Streamer` 回调与取消信号。
3. **跨阶段 `ov::RemoteContext` 零拷贝共享**：共享进程级 `singleton_core()` 与 GPU `ov::RemoteContext`，跨子图直传设备驻留 USM / `ov::RemoteTensor` 缓冲并回填标准 `PerfMetrics`。

### 5.4 模块化无损晋升主干（Move, Not Rewrite）与混合调试

* **分层解耦无损回流**：扩展内的显式模型构建器（产出标准 `ov::Model`）、功能模块（基于 `ov::Tensor` 与 `IHostServices` 单向依赖主干）与编排胶水严格解耦，验证成熟后可直接迁入主干复用而无需重写；以 `GenericPipeline` 孵化的新任务毕业为主干专用强类型公开类时，内部实现直迁主干 PImpl，并可保留单周期 `@deprecated` 薄桥接平滑过渡动态调用方；Runtime 扩展算子晋升通过 SDK 版本宏隔离新旧构建。
* **PyTorch-OV 子模块混合调试**：纯 Python 扩展层支持基于 DLPack / USM 零拷贝的子模块级混合执行，加速单步精度定界。

---

## 6. 端到端用户获取与 `genai-cli` 共享量化导出流

### 6.1 统一的终端推理体验

无论下载社区预转换模型目录还是本地执行 `genai-cli export`，模型目录均为**平台无关的纯数据与拓扑资产**。用户安装匹配版本的伴生扩展包后，显式调用 `ov::genai::add_extension(...)`（或传入兼容的 `ov::genai::extensions` 属性），随后直接构造既有 16 类标准公开 Pipeline 或 `ov::genai::GenericPipeline` 即可运行。

### 6.2 `genai-cli` 架构元数据路由与 100% 共享 NNCF 量化流程

```text
genai-cli export -m <safetensors_dir_or_gguf_file> [--weight-format int4 ...] <out_dir>
  |
  +--> 1. 标准架构元数据匹配:
  |       读取 Safetensors config.json ("model_type" / "architectures")、
  |       Diffusers model_index.json ("_class_name") 或 GGUF ("general.architecture")，
  |       经 Python entry_points 精确路由至扩展 Exporter
  |
  +--> 2. 构建全精度标准 ov::Model:
  |       加载同版本 Runtime 扩展算子，经宿主构图桥接生成全精度标准 ov::Model（或整理 GGUF 资产）
  |
  +--> 3. 100% 零分叉共享主干 NNCF 量化管线:
  |       直接复用主干 genai-cli 原生 NNCF 权重量化（--weight-format / --group-size / --ratio / --sym / --awq）；
  |       仅当无 CPU evaluate() 的 GPU-only 自定义算子需专属量化权重打包时，执行导出后 NNCF 后处理
  |
  +--> 4. 输出纯数据化标准模型目录:
          写出标准默认名 .xml/.bin 与 tokenizer 资产；
          仅在需声明多阶段子图拓扑或新任务标识 (task) 时输出纯拓扑配置 (如 pipeline.yaml，
          绝不写入本地扩展库路径或平台 ABI/版本锁定信息)，其余模型均不生成该额外配置文件
```

---

## 7. 验证门禁、非目标与安全边界（Validation & Boundaries）

### 7.1 三道自动化增量门禁（验证成本恒定 $O(1)$）

* **G1（目标 $N-1$ SDK 编译门禁）**：使用官方 $N-1$ SDK 与匹配工具链构建，编译期阻断任何 $N-1$ 之后的新宿主符号，验证 `SPI_v(N-1)` 握手分支与 `abi_tag` 生成通过。
* **G2（符号、零链接与依赖闭包门禁）**：验证宿主仅新增 `add_extension` 与 `GenericPipeline` 公开符号（零内部 SPI 符号泄露）；验证扩展库导入符号 $\subseteq$ $N-1$ 官方导出集、内部符号隐藏且 C 入口满足 `noexcept` 与自释放错误契约；验证 `GenericPipeline` 测试应用零链接扩展 `.so/.dll`。
* **G3（端到端功能、保活与路由契约门禁）**：在官方 $N-1$ 二进制上验证导出与共享 NNCF 量化、单请求与 CB 推理精度、`GenericPipeline` 非规范类型拦截与销毁管线后的输出 `ov::Tensor` 保活（ASAN/LSAN 零 UAF），以及路由正负例契约（显式加载成功路由、未调用 `add_extension` 访问扩展目录立即 Fail-Fast、`abi_tag`/SPI 错配拒绝、注册主干已有模型或同名 `task_type` 冲突拒绝、多线程 TSAN 零竞态）。

### 7.2 明确非目标与安全信任边界

* **严格单向特性依赖边界**：主干代码绝不直接引用、查找或局部回调扩展内部的任何特定特性；主干仅在管线构造最外层执行整管线委派（`PipelineProvider` / `GenericPipelineProvider`），仅由扩展通过公开类型与 `IHostServices` 单向复用主干能力。
* **唯一代码显式激活信任边界**：动态库加载**仅由用户代码显式调用 `ov::genai::add_extension` / `ov::genai::extensions` / `ov::Core::add_extension` 触发**；不做环境变量或目录扫描，**严禁通过模型目录配置文件（如 `pipeline.yaml`）声明路径或隐式加载任何动态库**，模型目录严格视为纯被动数据输入。
* **不做跨版本单二进制包与动态卸载**：按目标版本 SDK 分别构建，SPI 仅相对紧邻上一版 $N-1$ 冻结；进程级注册不支持 `remove_extension` 动态卸载；`Tokenizer` 维持独立 `ov::Core` 边界。
* **不做运行期 Override、不做静默回退、不代理既有 16 类管线**：握手期阻断与主干内置模型重名的注册，存量模型行为 100% 不变；`GenericPipeline` 不代理既有 16 个主干强类型管线；任何缺失扩展、多扩展歧义或运行错误立即抛出可诊断 `ov::Exception`。
* **不引入插件私有 `PassExtension` 或独立 pybind11 C++ 轮子**：图变换统一走公开 `ov::pass::Manager`，Python 导出插件与 `GenericPipeline` 调用保持零独立原生 C++ 扩展轮子形态。
