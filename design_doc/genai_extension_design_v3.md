<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO GenAI Extension 设计与执行计划 v3（FlashVSR 为第一个用例）

> **文档定位**：GenAI 侧 extension 的设计与执行计划。在 `genai_extension_design_v2.md`（下称 v2）基础上，吸收 arch 的 `wanglei_extension_concept_v5.1.md`（下称 arch v5.1）——它新增了 `ov::genai::add_extension(...)` 与 `ov::genai::GenericPipeline` 两个主干公共入口——并结合 FlashVSR 的真实代码（`openvino.pipeline.mx`，下称 mx）与已完成的 OV extension（`extension_design_v5.md`，下称 OV v5）重新落地。
> **范围**：只覆盖 `openvino.genai` 仓库。OV 侧（`xp/ov_extension_framework`、`xp/ov_extension_flashvsr`）已完成，本文只消费它。
> **代码基线**：
> - genai：`/home/xiping/mygithub/ov_extension/openvino.genai`，master `3b877d75`（实现时新建分支，§14）。
> - OV：`/home/xiping/mygithub/ov_extension/openvino`，分支 `xp/ov_extension_flashvsr`（`7354e8713b`，OV 2027.0.0）。
> - mx（迁移源）：`/home/xiping/mygithub/modular_genai/openvino.pipeline.mx`，master `21c47776`；运行脚本 `../mx_samples_flashvsr.sh`。
> **标记约定**：🔴 = 与 v2 不同，或需要你/arch 确认；🟡 = 采纳 arch 但做了修正；✅ = 已用代码验证的事实。

---

## 0. 结论摘要

1. **v2 的前提被 arch v5.1 推翻了一半**：v2 主张「genai 主干零改动，扩展单向依赖 genai 公共头」，因此应用必须 `#include` 扩展头并链接 `libopenvino_genai_extension.so`。arch v5.1 要求应用**零扩展头、零扩展库链接**，只链接 `openvino::genai`，这就需要主干里有一个**很薄的宿主层**（显式加载 + 通用管线入口）。v3 采纳这个方向，并把「主干改动」严格收敛为：
   - 3 个自由函数 `ov::genai::add_extension(...)` + 1 个类 `ov::genai::GenericPipeline`（arch 要求的、与具体模型无关的唯二公共入口）；
   - 全部放进**新增的独立目录** `src/cpp/src/extension_host/`，**不修改任何现存函数体**；宿主层对现存文件的改动只有 5 处、共约 10 行；另有 `genai-cli` 的 3 处 Python 改动（`args.py` / `main.py` 纯新增语句 + 1 个新增文件，共约 135 行，§5.4）。全部列在 §4.6 白名单，可由脚本核对。
2. **只做 arch 的「路径二」（`GenericPipeline`），推迟「路径一」**：arch 的 `RouteResolver` 要在 16 个既有 Pipeline 的构造入口里注入路由，直接违反「老代码不受影响」。FlashVSR 是**新任务**（video→video），只需要 `GenericPipeline`。路径一（接管 `VLMPipeline`/`OmniPipeline` 等）留到真有需求时，作为独立 PR 做（§13）。
3. **宿主 ↔ 扩展之间现在有真正的二进制边界**，所以 v2 里「不需要握手」的结论要改：采纳 arch 的 `extern "C"` 握手（`ov_genai_query_extension`）+ 纯虚 SPI。但**裁剪到 FlashVSR 够用**：只实现 `GenericPipelineProvider` 一个能力槽位和最小 `IHostServices`（`core()` + 预留的 `query_service`），其余（`PipelineProvider`、CB `inputs_embeds`、KV/State 句柄）只预留 `CapabilityId`，不实现（§4.4）。
4. **mx 的 YAML 引擎变成 `GenericPipelineProvider` 的内部实现**：`GenericPipeline.generate(AnyMap)` 就是 mx `DirectFacade::generate(AnyMap&)` + `get_outputs()`；`pipeline.yaml` 就是 mx 的 YAML（外加 `task:` 字段）。v2 的公共 SDK（`ov::genai::pipeline::Pipeline`、`FlashVSRPipeline`、独立 Python 扩展模块 `py_openvino_genai_extension`、独立 wheel）**全部取消**——它们正是 arch 想消除的「第二套产品接口」。
5. **加载是用户显式的、两库两次**（arch 原则 6）：
   ```cpp
   ov::genai::add_extension("libopenvino_runtime_extension.so");  // OV 侧：ve1 算子 + GPU kernel provider
   ov::genai::add_extension("libopenvino_genai_extension.so");    // GenAI 侧：GenericPipelineProvider
   ```
   v2 的 §7「OV extension 路径三级解析（环境变量、相邻目录）」**删除**：不再有任何隐式查找，缺失时 fail-fast 并给出明确提示。
6. **`pipeline.yaml` 只放在模型目录里、只含拓扑**：不含任何库路径；由转换器随 IR 一起写出（`task: video_super_resolution`）；相对路径以 `pipeline.yaml` 所在目录为根（mx 已有 `config_root_path`，✅）。
7. **Python 与 C++ 都有，且都是 `GenericPipeline` / `add_extension`**：Python 绑定放进现有 `py_openvino_genai`（新增 1 个 `.cpp`，被 `GLOB` 自动收录），不再有第二个 pybind 模块（§8）。
8. **新增模型的成本**：新建 `src/extension/src/families/<name>/` + `families.yaml` 一行；**主干、engine、其他 family 都不改**。新增「任务」同理，主干不改（§12）。
9. 🔴 **需要和 arch 对齐的 3 个缺口**（§1.3）：① canonical 集合里没有「视频流回调」，FlashVSR 的长视频流式输出需要它；② 任务推断应由 provider 的 `probe()` 完成而不是宿主解析 YAML；③ `extensions()` 属性与 `add_extension` 共底，建议放在路径一的 PR 里做，不在第一个 PR 里动老代码。

---

## 1. 对 arch v5.1 的分析

### 1.1 逐条处置

| arch v5.1 条目 | v3 处置 | 理由 |
|---|---|---|
| §3.2 `ov::genai::add_extension(path / shared_ptr<Extension> / vector)` | ✅ 采纳。新增函数，放 `extension_host/`；声明追加到现有 `extensions.hpp` | 满足「零扩展头、零链接」；是纯新增符号 |
| §3.2 单次 `dlopen` 双通道（GenAI 握手入口 + OV `create_extensions` 入口） | 🟡 采纳，但「OV 通道」按 OV v5 的真实入口分流：`ov_create_runtime_extensions` / `create_extensions` → `singleton_core().add_extension(path)`（OV 自己做握手与 pin）；**genai 不重复实现 OV 的握手** | OV v5 §5.1/§6.4 已经有完整握手 + 进程级 pin，genai 不该再造一套 |
| §3.2 「两者皆无或任一校验冲突则原子回滚」 | ✅ 采纳 | fail-fast |
| §3.3 版本化 `extern "C"` 握手 + `spi_major/minor` + `abi_tag` + `declared_*` 冲突熔断 | 🟡 采纳；`abi_tag` **复用 OV 的 `ov_runtime_extension_current_toolchain_flags()`**（public 头里的 inline 函数 ✅）拼上 genai 版本，不自造指纹；`declared_model_ids` 随路径一预留，本期只用 `declared_tasks` | 对称 OV v5 §5.1，且免链接 |
| §3.3 `IHostServices`（`singleton_core()` + `query_service`） | 🟡 本期只实现 `core()`；`query_service(id, ver)` 预留且恒返回 `nullptr` | FlashVSR 不用 Tokenizer / CB / KV |
| §3.3 能力槽位 `PipelineProvider` / `GenericPipelineProvider` | 🟡 本期只实现后者；`CapabilityId::PipelineProvider` 保留枚举值 | 路径一推迟 |
| §3.4 路径一 `RouteResolver`（16 个 Pipeline 构造入口） | 🔴 **推迟**（§13） | 违反「老代码不受影响」；FlashVSR 不需要 |
| §3.4 路径二 `GenericPipeline` 路由（显式 `task_type`，或由 `pipeline.yaml` 的 `task` 推断） | 🟡 采纳，但「推断」改为**问各 provider 的 `probe(models_path)`**，宿主不解析 YAML | 宿主不引 yaml-cpp，不懂 YAML 格式；任何 provider 自己定义「什么目录是我的」（§4.3） |
| §5.1 `GenericPipeline` 接口 | ✅ 原样采纳；🔴 `generate` 之外**不加任何接口** | 与 arch 一致；`reshape/compile` 不需要 |
| §5.1 Canonical Value Set + Canonical Re-wrap | ✅ 采纳；🔴 **补一个缺口**：入参方向增加「流式回调」`GenericStreamerCallback`（§1.3-①） | FlashVSR 流式输出必需 |
| §5.1 `ExtensionGenericAdapter`（`m_library` 先于 `m_runner` 声明）+ `ov::Tensor(t, m_library)` 保活 | ✅ 采纳 | 保证销毁 `GenericPipeline` 后输出仍可读 |
| §5.1 Python：专用规范双向转换器 + `py::gil_scoped_release`，不新增 pybind 轮子 | ✅ 采纳；绑定进 `py_openvino_genai`，复用 `py_utils` 的 `py_object_to_any_map / any_map_to_py_object` ✅ | 取消 v2 的独立 Python 模块 |
| §5.1 C API 只保留 `ov_genai_add_extension` | 🟡 推迟，不在 FlashVSR 的 PR 里 | 无消费者 |
| §6.2 `genai-cli export` + 扩展 Exporter + 共享 NNCF | 🟡 **采纳并接入 FlashVSR（§5.4、§5.5）**：不用 Python `entry_points` 隐式发现，改为用户显式 `genai-cli export --extension <so>` 加载扩展（与「显式加载」原则一致），扩展经 SPI 1.1 的可选能力 `ModelExporter` 声明它转换的 `model_type`，并在**进程内**用自己的 modeling 完成转换（一个函数，不是独立 app）；扩展没声明的模型由 `genai-cli` 自己转。FlashVSR 的 modeling 是 C++（≈ 8k 行 + 5k 行 SDK），重写成 Python 不现实，所以由扩展 so 导出转换函数（迁自 mx 的 `ovmx_model_convert`），Python 只做调用。权重压缩：转换完成后，由 `genai-cli` 的 Python 按**扩展声明的逐 IR 压缩策略**调用共享 NNCF（§5.5）；KV-cache 精度是图结构选项，不属于权重压缩 | 现实约束；用户要求 `genai-cli` 能转模型，调用时带扩展 so |
| §2/§7 「唯一代码显式加载」，**取消 `pipeline.yaml` 里声明库路径** | ✅ 强采纳。同时**删除 mx 的 `model_provider_paths` / `SharedModuleLoader`**（v2 已不迁移） | 安全边界 |
| §3.4 「宿主不对 `pipeline.yaml` 做额外版本/ABI 检查」 | ✅ 采纳 | 二进制兼容已由握手闭环 |
| §7.1 G1/G2/G3 门禁 | ✅ 采纳并改写为 §2、§11 | |
| §2 原则 3「跨仓扩展零直接链接」 | ✅ 已满足（G6） | |
| §1.1 目标 3「`master → N-1` 单步滑动窗口」 | 🟡 **本期不做双握手**。同源构建 + release 分支 backport（沿用 OV v5 §5.3）。`spi_major/minor` 字段与校验已有，将来要加 `SPI_v(N-1)` 适配分支时不改接口 | 第一个 PR 不背兼容包袱 |

### 1.2 对 v2 的影响

| v2 内容 | v3 |
|---|---|
| G1「genai 零改动」 | 🔴 改为「只增不改，且改动白名单化」（§2 G1） |
| §3.1 依赖方向（ext → genai 公共头；两者互不知道） | 🔴 改为：**宿主在运行期 `dlopen` 扩展，但不引用任何扩展符号**；扩展在编译期只依赖 SPI 头 + OV。仍然是单向依赖 |
| §3.2 L1 公共 SDK（`Pipeline`、`FlashVSRPipeline`、`IBaseModule` 安装头） | 🔴 取消。`IBaseModule` 等只作为扩展作者的内部头，**不安装** |
| §7 OV extension 路径三级解析 | 🔴 删除，改为用户显式 `add_extension`（§7） |
| §8.4 `openvino-genai-extension` 独立 wheel、`py_openvino_genai_extension` | 🔴 取消 |
| §9 C++/Python 公共 API | 🔴 替换为 `GenericPipeline`（§8） |
| §4 mx 三块的映射、§6 engine 改造点、§10 测试、§11 新增 family | ✅ 大体保留，局部调整（§5、§11、§12） |
| 「扁平化」模块、`ve1` 转换器、family 注册、`demo_scale_add` | ✅ 保留 |

### 1.3 需要与 arch 对齐的缺口

**① canonical 集合缺「视频流回调」**。arch 的入参 canonical 集合只含「标准进度回调与 `StreamerVariant`」（文本流）。FlashVSR 的核心使用方式是**流式输出**（`config.yaml` 头注释：不流式则 `u8 [1,3,F,H,W]` 全部驻留，长视频 O(F) 内存）。mx 里对应的是端口类型 `VideoStreamerVariantPtr`（`write(frames)` + `end()`），这是一个自定义 C++ 类，被 arch 的「严禁跨边界传递自定义类型」排除。

建议在 canonical 入参集合里增加**一种仅入参的、完全由标准类型构成的回调**：

```cpp
// openvino/genai/generic_pipeline.hpp
using GenericStreamerCallback = std::function<StreamingStatus(const ov::AnyMap& chunk)>;
// chunk 是 canonical AnyMap：write 时 {"video": ov::Tensor(u8 [1,3,f,H,W])}；结束时 {"end": true}
// 回调返回 StreamingStatus::STOP / CANCEL 时终止生成。只在 generate() 调用期间有效，扩展不得保存。
```
`std::function<StreamingStatus(const AnyMap&)>` 只含标准类型，跨 DSO 的 typeid 比较可靠（libstdc++ 按名字比较，且 `abi_tag` 已保证同工具链）；Python 端把 callable 包成该类型（回调内 `gil_scoped_acquire`）。扩展侧的 adapter 在绑定端口时，把它转成 mx 的 `VideoStreamerVariantPtr`。如果 arch 不接受，退路是 `generate()` 不支持流式，仅返回整段视频（FlashVSR 的 4K/长视频场景不可用）——因此建议接受。

**② 任务推断由 provider 完成**。arch：「由 `pipeline.yaml` 的 `task` 字段推断」。宿主解析 YAML 要么引入 yaml-cpp，要么写脆弱的行扫描。v3：宿主对每个已注册 provider 调用只读的 `probe(models_path, requested_task)`，provider 返回命中的 task 名（空串=不是我的）；**恰好 1 个命中**才绑定，0 个 / ≥2 个 fail-fast（与 arch 的冲突规则相同）。YAML 格式因此完全属于扩展。

**③ `ov::genai::extensions(...)` 属性与 `add_extension` 共底**：arch 要求「共用同一 `ExtensionRegistry`」。现有 `utils::extract_extensions_to_core` 直接调用 `singleton_core().add_extension`。改它 = 动老代码。v3 在 PR0 里**不改**：新增函数独立工作，对既有属性路径零影响；两者统一放到路径一的 PR（§13）。副作用（已知并写入文档）：genai 扩展库不能通过 `extensions` 属性加载（它没有 `create_extensions` 入口，会得到 OV 的「找不到入口」错误）。

---

## 2. 红线与可检查规则（写入 `src/extension/AGENTS.md`，并为主干新增文件加 `extension_host/AGENTS.md`）

| 规则 | 内容 | 检查方式 |
|---|---|---|
| G1 | **对现存文件只允许 §4.6 白名单内的改动**（宿主 5 个文件约 10 行 + `genai-cli` 3 个 Python 文件（两个现有文件约 25 行纯新增语句 + 1 个新增文件），且只增不改）。`src/cpp/src/**` 里**没有任何现存函数体被改**（`genai-cli` 的 2 个现存 Python 函数只追加语句，§5.4）。主干中**不得出现**扩展的符号、头文件、库名 | `tools/check_purity.py --genai-tree`（对 master 做 `git diff` 白名单核对） |
| G2 | `libopenvino_genai.so` 相对 master 的导出符号差集**恰好** = `add_extension` ×3 + `GenericPipeline` 的成员；`readelf -d` 的 `NEEDED` 不变；genai 的任何产物都不 `NEEDED` 扩展库 | 脚本（`nm -D` diff + `readelf -d`）+ CI |
| G3 | `extension_host/` 只允许 include：`openvino/**`、genai 的 public 头、`utils.hpp`（仅为取 `singleton_core()`）。**不得**依赖任何 `*ImplBase` / 调度器等内部类。`extension_host/` 之外的现存代码**不得 include 它** | grep + `check_purity.py` |
| G4 | **扩展不链接 `libopenvino_genai.so`**，也不链接 `libopenvino_runtime_extension.so`；`NEEDED` 只含 `libopenvino.so.*`、系统库、C++ 运行库（沿用 v2 G4/G5） | `readelf -d` + CMake 断言 |
| G5 | 扩展库默认隐藏符号；只导出 C 入口 `ov_genai_query_extension`（1 个符号） | `nm -D` 白名单 |
| G6 | 对 OV extension 的 op **只通过 IR 或 `ov::create_op`**（沿用 v2 G6） | grep + 审查 |
| G7 | 不改变 mx 迁移来的算法语义；数值行为变化必须有 A/B 数据 | PSNR（§11.3） |
| G8 | 新 family / 新 task 不得修改 engine、其他 family 或主干 | `check_family_isolation.py` |
| G9 | master 上不写任何 OV/genai **版本条件编译**（沿用 OV R9） | grep |
| G10 | 扩展内**无全局可变状态**；**不得对宿主传入的 `ov::Core` 调用 `set_property`**（它是进程级 `singleton_core()`，会污染其他管线；`cache_dir` 等一律作为 per-`compile_model` 属性传入）。Registry 是显式对象 | UT + grep `set_property` |
| G11 | 文件头 `// Copyright (C) 2018-2026 Intel Corporation` + `// SPDX-License-Identifier: Apache-2.0` | pre-commit |
| G12 | 扩展目录内 CMake 源文件**显式列出**，不用 `file(GLOB)`；扩展目录**不得**放在会被 genai `GLOB_RECURSE` 命中的位置（`src/cpp/src/` 下，`extension_host/` 除外——它是**有意**被收录的宿主代码） | 审查 |
| G13 | **跨 DSO 边界只传 canonical 值集**（§4.2）：不传自定义 `struct`/`class`（回调类型除外且只含标准类型）；`IGenericRunner` 返回的张量必须自持有缓冲；扩展不得保存入参张量或回调超出 `generate()` | host 测试（§11）+ 审查 |
| G14 | 宿主**不读**模型目录里的任何文件内容（不解析 YAML）；动态库只由用户代码显式 `add_extension` 加载 | 审查 + 测试 |
| G16 | 转换代码（构图 + 原始 checkpoint 加载器）**只能经 `ModelExporter` 入口触发**；torch pickle 解析器必须是受限解析器（不构造任意对象，沿用 mx `torch_pickle_loader` 的设计），且只在转换入口可达；转换代码仅在 `GENAI_EXT_WITH_CONVERTER`（有 dev 头文件）时编译，关闭时 so 不声明 `ModelExporter`；运行时与转换**共用同一份 modeling 定义** | 单测（恶意 pickle 拒绝）+ `nm`/CMake 断言 + 审查 |

---

## 3. 总体架构

### 3.1 依赖方向与进程内布局

```mermaid
flowchart LR
    subgraph App["用户进程：C++ 应用 / Python 脚本"]
        U["仅链接 openvino::genai<br/>(Python: import openvino_genai)"]
    end
    subgraph Host["libopenvino_genai.so (宿主，主干)"]
        AE["add_extension()<br/>ExtensionRegistry (dlopen + 握手)"]
        GP["GenericPipeline<br/>+ Canonical 校验/Re-wrap<br/>+ ExtensionGenericAdapter"]
        SPI["extension_spi.hpp (公共，纯接口)"]
        SC["singleton_core()"]
    end
    subgraph GExt["libopenvino_genai_extension.so (src/extension/)"]
        ENT["extern C: ov_genai_query_extension"]
        PRV["GenericPipelineProvider<br/>(probe / create_runner)"]
        ENG["engine: YAML · DAG · IBaseModule · Registry"]
        FAM["families/flashvsr: 3 模块 + 运行时 modeling"]
    end
    subgraph OVX["libopenvino_runtime_extension.so (OV 仓)"]
        OPS["ve1 算子 + GPU kernel provider"]
    end
    subgraph OV["libopenvino.so"]
        CORE["ov::Core / GPU plugin"]
    end
    U --> AE
    U --> GP
    AE -- "① dlopen + 握手" --> ENT
    AE -- "② core.add_extension(path)" --> OPS
    GP -- "probe/create_runner/generate" --> PRV
    PRV --> ENG --> FAM
    ENG -- "host.core()" --> SC
    SC --> CORE
    OPS -. "OV 自带握手 + pin" .-> CORE
    GExt -. "编译期只 include" .-> SPI
```

- 宿主**不引用扩展的任何符号**：只通过 `dlsym("ov_genai_query_extension")` 拿到纯虚接口。
- 扩展**不链接宿主**：编译期只用 SPI 头（pure C++ interface）和 OV；运行期宿主把 `ov::Core&` 递给它（OV 是共享库，`libopenvino.so` 全进程唯一）。
- genai 扩展 与 OV 扩展 之间**没有直接依赖**：只通过标准 IR 和 `ov::create_op`（G6）。

### 3.2 分层

| 层 | 内容 | 命名空间 | 对外 |
|---|---|---|---|
| H 宿主 | `add_extension`、`ExtensionRegistry`、`GenericPipeline`、canonical、adapter、SPI 头 | `ov::genai`、`ov::genai::spi`（SPI）、`ov::genai::detail`（宿主私有） | ✅ 只有 `add_extension`/`GenericPipeline`/SPI 头 |
| E1 provider | 握手入口 + `GenericPipelineProvider`（把 `GenericPipeline` 调用翻译成 engine 调用） | `ov::genai::pipeline::ext` | ❌ |
| E2 engine | YAML 解析、`PipelineDesc`、DAG 调度、动态权重、profiler | `ov::genai::pipeline::detail` | ❌ |
| E3 modules | 通用模块（Parameter/Result/Loop）+ family 模块 | `ov::genai::pipeline::modules` / `...::flashvsr` | ❌ |
| E4 modeling | 图构建 SDK + family 的图 | `ov::genai::modeling` | ❌ |

### 3.3 为什么仍然是「一个扩展 so」

沿用 v2 §3.3：engine + family 编进同一个 `libopenvino_genai_extension.so`，没有 engine↔family 的 ABI 边界。唯一的二进制边界是**宿主 ↔ 扩展**（SPI，§4.4）和**扩展 ↔ OV**（OV 的握手）。将来 out-of-tree 私有 family 时，让它自己做一个符合 SPI 的 so，`add_extension` 加载即可——这正是 arch 的「多扩展并存 + 声明冲突熔断」要解决的。

---

## 4. 宿主层（主干，`src/cpp/src/extension_host/`）

> 本章是 v3 相对 v2 的核心新增，也是对「老代码不受影响」风险最大的部分，因此做成**自成一体的目录 + 最小接口 + 白名单改动**。

### 4.1 公共 API（`openvino/genai/extensions.hpp` 追加 + 新增 `generic_pipeline.hpp`）

```cpp
// extensions.hpp（追加；现有内容不动）
namespace ov::genai {
OPENVINO_GENAI_EXPORTS void add_extension(const std::filesystem::path& library_path);
OPENVINO_GENAI_EXPORTS void add_extension(const std::shared_ptr<ov::Extension>& extension);
OPENVINO_GENAI_EXPORTS void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions);
}

// generic_pipeline.hpp（新增）
namespace ov::genai {
using GenericStreamerCallback = std::function<StreamingStatus(const ov::AnyMap& chunk)>;   // §1.3-①

class OPENVINO_GENAI_EXPORTS GenericPipeline {
public:
    GenericPipeline(const std::string& task_type, const std::filesystem::path& models_path,
                    const std::string& device, const ov::AnyMap& properties = {});
    GenericPipeline(const std::filesystem::path& models_path,  // task 由各 provider 的 probe() 决定
                    const std::string& device, const ov::AnyMap& properties = {});
    ~GenericPipeline();
    std::string task_type() const;
    ov::AnyMap generate(const ov::AnyMap& inputs);
private:
    class Impl;
    std::shared_ptr<Impl> m_impl;                        // 仅此一个成员，隐藏 adapter / library / runner
};
}
```

- 与 arch 的签名一致，仅内部实现细节写明（`Impl` 持有 `ExtensionGenericAdapter`）。
- 同样提供 `ov::util::StringAny` 变参属性重载（沿用 genai 其他 Pipeline 的惯例，参见 `llm_pipeline.hpp`）。
- 对应 Python / 可选 C API 见 §8。

### 4.2 Canonical Value Set 与跨边界保活

只允许下列类型穿过宿主 ↔ 扩展边界（入参与出参同一套，除特别标注）：

| 类别 | 类型 | 备注 |
|---|---|---|
| 空/标量 | `monostate`、`bool`、`int64_t`、`uint64_t`、`double`、`std::string` | 宿主入口把 `int/int32_t/float/...` 归一化（窄整型→`int64_t`，`float`→`double`） |
| 张量 | `ov::Tensor`、`std::vector<ov::Tensor>` | **出参必须自持有缓冲**（或标准 `RemoteTensor`）；入参允许借用调用方内存（例如 numpy 视图），扩展不得在 `generate()` 返回后保存 |
| 数组 | `vector<bool/int64_t/uint64_t/double/string>` | |
| 嵌套 | `ov::AnyMap`、`std::vector<ov::AnyMap>` | 递归校验 |
| 回调（**仅入参**） | `GenericStreamerCallback`；（arch）进度回调、`StreamerVariant` | 只含标准类型；只在 `generate()` 期间有效 |

- **入参校验**：宿主在调用扩展之前递归校验并归一化；遇到非 canonical 类型抛 `ov::Exception`，错误信息带键路径（如 `inputs.video_streamer: unsupported type 'MyStreamer'`）。
- **出参 Re-wrap**：`ExtensionGenericAdapter::generate` 返回前，在宿主 DSO 内**重新构造** `ov::Any` 外壳（避免扩展侧 `ov::Any::_so` 私有导致的虚表悬空与 Python 崩溃），并对每个输出张量做 `ov::Tensor(t, m_library)`（✅ 该构造是 `tensor.hpp` 的公共 API）保活扩展内的自定义 `Allocator`。
- **析构顺序**：`ExtensionGenericAdapter` 先声明 `std::shared_ptr<void> m_library`，再声明 `std::unique_ptr<IGenericRunner> m_runner`，保证逆序析构时 `.so` 最后卸载（实际上 so 被进程 pin，不会 `dlclose`，这是双保险）。
- **空张量**：流式模式下 mx 的 `video` 输出为空 `ov::Tensor`；canonical 视为合法（宿主把空张量从返回的 `AnyMap` 里**丢弃该键**，避免 Python 侧收到无效张量）。
- **异常**：`generate` / `create_runner` / `probe` 的 C++ 异常在宿主 adapter 里 catch 后以 `ov::Exception` 重新抛出（保留 `what()`）；握手入口是 `noexcept` C 函数，不抛异常。

### 4.3 `ExtensionRegistry` 与路由（`GenericPipeline` 的构造）

```text
add_extension(path):
  1. canonical = weakly_canonical(path)；已加载过 → 直接返回（幂等）
  2. 持有 registry 互斥锁；dlopen(path, RTLD_LAZY | RTLD_LOCAL) —— 用 ov::util::load_shared_object
  3. 探测两个入口：
       a) ov_genai_query_extension              → GenAI 通道
       b) ov_create_runtime_extensions
          或 create_extensions                  → OV 通道
  4. 两者皆无 → 回滚（释放句柄）+ 抛 ov::Exception("not an OpenVINO / GenAI extension: <path>")
  5. GenAI 通道：握手（§4.4）→ 通过后把 {library, module, declared_tasks} 记入 registry
     冲突检查：declared_tasks 与已加载扩展重名 → 回滚 + 抛异常
  6. OV 通道：singleton_core().add_extension(path)   // OV 自己做握手、校验、pin
  7. 任何一步失败，按已完成步骤原子回滚（GenAI 通道的注册项移除）；两通道都成功才提交
  进程级累加；不支持卸载。

GenericPipeline(task?, models_path, device, props):
  1. props 里的 "extensions" 键被剥离（兼容 ov::genai::extensions；不加载，仅防泄漏）
  2. 遍历 registry 里所有 GenericPipelineProvider：
       - 显式 task：筛选 declared_tasks 含该 task 的 provider，再对其调 probe(models_path, task)
       - 未给 task：对全部 provider 调 probe(models_path, "")
  3. 恰好 1 个命中 → create_runner(task, models_path, device, canonical_props) → 绑定 adapter
     0 个命中 → 抛异常："no registered extension handles <models_path> (task='...'). Call ov::genai::add_extension(...) first."
     ≥2 个命中 → 抛异常，列出冲突的扩展名与 task
```

- `probe()` **只读、无副作用**（不 `read_model`、不分配设备资源），只看目录里的文件（FlashVSR provider：存在 `pipeline.yaml` 且其 `task` 属于自己）。
- 加载顺序无关：`add_extension` 两个库的先后不限，只需在构造 `GenericPipeline` 之前完成。

### 4.4 SPI（`openvino/genai/extension/extension_spi.hpp`，公共 + 安装）

> **位置说明**：SPI 头必须被宿主（`src/cpp/src/extension_host`）和扩展（`src/extension`）共同 include。放在扩展目录里会让主干依赖扩展目录（违反方向）；放在 `src/cpp/src/` 里扩展 include 不到。因此放进 `src/cpp/include/openvino/genai/extension/`，由现有 `install(DIRECTORY include/)` ✅ 自动安装，不需要改 CMake。它**只含纯接口与 C 结构**，不暴露任何主干内部类（G3）。

```cpp
// 摘要（完整草案见附录 C）
#define OV_GENAI_EXTENSION_SPI_MAJOR 1u
#define OV_GENAI_EXTENSION_SPI_MINOR 0u

namespace ov::genai::spi {
enum class CapabilityId : uint32_t { GenericPipelineProvider = 1, PipelineProvider = 2 /*保留*/ };

class IHostServices {                               // 宿主 → 扩展（单向注入）
public:
    virtual ~IHostServices() = default;
    virtual ov::Core& core() = 0;                   // = utils::singleton_core()
    virtual const void* query_service(const char* id, uint32_t version) = 0;   // 预留，本期恒 nullptr
};

class IGenericRunner {                              // 一个已构造好的管线实例
public:
    virtual ~IGenericRunner() = default;
    virtual ov::AnyMap generate(const ov::AnyMap& canonical_inputs) = 0;
};

class IGenericPipelineProvider {
public:
    virtual ~IGenericPipelineProvider() = default;
    virtual std::vector<std::string> declared_tasks() const = 0;
    virtual std::string probe(const std::filesystem::path& models_path,
                              const std::string& requested_task) const = 0;     // 返回命中的 task，空串=不是我的
    virtual std::unique_ptr<IGenericRunner> create_runner(const std::string& task,
                              const std::filesystem::path& models_path,
                              const std::string& device, const ov::AnyMap& canonical_props) = 0;
};

class IExtensionModule {
public:
    virtual ~IExtensionModule() = default;
    virtual const char* name() const noexcept = 0;
    virtual void* query_capability(CapabilityId id) noexcept = 0;   // 返回对应接口指针或 nullptr
};
}

extern "C" {
typedef struct OvGenaiExtensionHostInfo {
    uint32_t struct_size, spi_major, spi_minor;
    uint32_t toolchain_abi_flags;                   // = ov_runtime_extension_current_toolchain_flags()
    const char* genai_version;
    ov::genai::spi::IHostServices* services;
} OvGenaiExtensionHostInfo;

typedef struct OvGenaiExtensionManifest {
    uint32_t struct_size, spi_major, spi_minor;
    uint32_t toolchain_abi_flags;
    const char* name; const char* version;
    ov::genai::spi::IExtensionModule* module;       // 由扩展分配
    void (*destroy)(ov::genai::spi::IExtensionModule*);   // 扩展提供，进程退出前才可能调用
} OvGenaiExtensionManifest;

// 扩展导出的唯一符号；noexcept，不得抛异常
int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host, OvGenaiExtensionManifest* out) noexcept;
}
```

握手校验顺序（对称 OV v5 §5.1）：符号探测 → 调用 → `struct_size` → RAII 清理守卫 → `spi_major` 相等且 `spi_minor` ≤ 宿主 → `toolchain_abi_flags` 逐位相等 → `module` 非空 → `query_capability(GenericPipelineProvider)` 非空 → `declared_tasks()` 非空且不与已有重名 → 提交。任何失败都带上路径与原因抛 `ov::Exception`。

> 接口里用了 `std::string`、`std::filesystem::path`、`std::vector`、`ov::AnyMap`：这些跨 DSO 传递只在「同工具链」前提下安全，这也正是 `toolchain_abi_flags` 逐位校验与「按目标版本 SDK 分别构建」的原因（arch 原则 2）。

### 4.5 宿主文件清单（全部新增）

```text
openvino.genai/src/cpp/include/openvino/genai/
├── generic_pipeline.hpp                          # 新增（公共）
└── extension/extension_spi.hpp                   # 新增（公共，纯接口）
openvino.genai/src/cpp/src/extension_host/        # 新增目录；被 src/cpp/CMakeLists.txt 的 GLOB_RECURSE 自动收录
├── AGENTS.md                                     # G1/G3/G14 的说明
├── extension_registry.{hpp,cpp}                  # dlopen、双通道、握手、冲突熔断、回滚
├── add_extension.cpp                             # 3 个自由函数
├── canonical_value.{hpp,cpp}                     # 递归校验 / 归一化 / Re-wrap
├── generic_adapter.{hpp,cpp}                     # ExtensionGenericAdapter
└── generic_pipeline.cpp                          # GenericPipeline（路由 + 转发）
openvino.genai/src/python/
└── py_generic_pipeline.cpp                       # 新增；被 python CMake 的 GLOB 自动收录
```

### 4.6 对现存文件的改动白名单（G1）

| # | 文件 | 改动 | 行数 |
|---|---|---|---|
| 1 | `src/cpp/include/openvino/genai/extensions.hpp` | 末尾追加 3 个 `add_extension` 声明 | ≈ 5 |
| 2 | `src/python/py_openvino_genai.cpp` | 1 行前置声明 `void init_generic_pipeline(py::module_& m);` + 1 行调用 | 2 |
| 3 | `src/python/openvino_genai/__init__.py` | `from .py_openvino_genai import GenericPipeline, add_extension` + `from .py_openvino_genai import get_extension_export_command`（新增一行，§5.4） | ≈ 3 |
| 4 | `src/CMakeLists.txt` | `option(ENABLE_GENAI_EXTENSION ... OFF)` + `if(...) add_subdirectory(extension)` | ≈ 4 |
| 5 | `src/python/openvino_genai/py_openvino_genai.pyi` | 由构建生成（`compare_pyi.cmake` 校验），随绑定更新 | 生成 |
| 6 | `src/python/openvino_genai/_cli/args.py` | `export` 子命令新增 `--extension LIBRARY`（可重复，§5.4） | 9 |
| 7 | `src/python/openvino_genai/_cli/main.py` | `main()`：给了 `--extension` 时先让扩展认领（在 `[export]` 依赖检查之前），认领了就直接返回；转发给 optimum 的 argv 去掉 `--extension`；纯新增语句，不改原有行 | ≈ 15 |
| 8 | `src/python/openvino_genai/_cli/extension_export.py`（**新增文件**） | 加载 `--extension` 库、调用宿主的 `export_model_with_extensions`、原子替换输出（§5.4） | ≈ 80 |

- 不改：`src/cpp/CMakeLists.txt`（GLOB 已覆盖）、`src/python/CMakeLists.txt`（GLOB 已覆盖）、`utils.cpp`（`extract_extensions_to_core` 不动，§1.3-③）、所有既有 Pipeline、`tests/cpp`、`tests/python_tests`、`samples/`。
- 宿主层**始终编译**（不受 `ENABLE_GENAI_EXTENSION` 控制）：它是 arch 定义的「基线 B 能力」，体积可忽略；开关只控制 `src/extension/`。
- 🔴 这是 v2 G1 的放宽。若你更倾向于「宿主层也可开关」，可在 `src/cpp/CMakeLists.txt` 加 1 行 `list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/extension_host/.*")`（受开关控制）；代价是主干 CMake 再多 1 处改动，且公共头声明的符号会变成未定义。**建议不这么做**。

---

## 5. mx 三块内容在 v3 中的映射

> v2 §4 的映射表整体仍然成立（engine 裁剪、扁平化、modeling 运行时/转换时拆分、转换器 ve1 改造）。下面只列 v3 的变化与新增。

### 5.1 块 ①：YAML + 模块基类 + FlashVSR 模块

| mx | v3 |
|---|---|
| `facade/direct_facade` + `facade_base`（`generate(AnyMap&)`、`get_outputs()`、`init_from_yaml_node(node, root_path)`） | ✅ 保留为扩展内部的 `PipelineRunner`（只含「构造 + generate + get_outputs」）；**不再是公共 `Pipeline` 类** |
| `facade/facade_base` 里的 request-mode（`add_request/step/...`）、`start_chat/finish_chat` | ❌ 不迁移（FlashVSR 不用；Canonical 集合也没有 chat 类型） |
| `engine/utils/core_factory`（自建 `ov::Core`、设 `cache_dir`） | 🔴 改为使用 `IHostServices::core()`；`cache_dir` 改为**每次 `compile_model` 的属性**（G10）。需在 P2 审计 engine 里所有 `core.set_property` |
| `engine/registry` 的 `provider_host`、`model_provider`、`model_provider_paths`、`SharedModuleLoader` | ❌ 不迁移（YAML 不得声明库路径，G14） |
| 3 个 FlashVSR 模块、扁平化、`(module_type, model_type)` 注册 | ✅ 同 v2 §4.1、§6.2 |
| `VideoStreamerVariantPtr` 端口 | 🔴 保留为引擎内部端口类型；runner 在绑定 `video_streamer` 输入时，把 canonical 的 `GenericStreamerCallback` 包成 `VideoStreamerBase`（`write()`→回调 `{"video": t}`；`end()`→回调 `{"end": true}`） |
| 公共 SDK 头（`IBaseModule`、`Registry`…） | 🔴 **不安装**；仅作扩展作者内部头（`src/extension/src/engine/include/`） |

### 5.2 块 ②：YAML sample 与应用 sample

| mx | v3 |
|---|---|
| `samples/config_yaml/flashvsr_v1_1_tiny/config*.yaml`（9 个） | 变成 **IR bundle 内的 `pipeline*.yaml`**（§6）。逐字保留 mx 的 YAML 内容，仅做三处机械变换：① 顶层加 `task:`；② `model_path`/`cache_dir` 改为相对 bundle 目录；③ 模块 `device: GPU` → `device: ${device}`（§6.2）。一致性脚本断言「除这三处外与 mx 相同」 |
| `yaml_pipeline_sample.cpp` + `ffmpeg_video` 等 | 🔴 改写为 `generic_pipeline_sample.cpp`：只链接 `openvino::genai`；视频解码/编码仍用外部 `ffmpeg` 进程（不进库）；`video_streamer` 令牌映射到 `GenericStreamerCallback` |
| 新增 | Python sample `generic_pipeline.py`（同样流程），`run_flashvsr.sh`（对应 `mx_samples_flashvsr.sh`） |

### 5.3 块 ③：转模型 + modeling

同 v2 §4.3，但**转换器不再是独立 exe**：运行时（≈ 2.7k 行）与转换（DiT/LQ-proj/TCDecoder 构图 ≈ 5.2k 行 + 原始 checkpoint 加载器）**同在扩展 so**，转换以 `ModelExporter` 函数导出（§5.4）；`modeling_sdk` 静态库；`ve1` 经 `ov::create_op`（需要 dev 头文件，`GENAI_EXT_WITH_CONVERTER`）；`get_packed_cache_last_dim` 运行时与转换**同一份定义**，不再需要「双份一致性单测」。v3 的变化：

1. **转换器额外写出 `pipeline.yaml`**（arch §6.2 第 4 步：「仅在需声明多阶段子图拓扑或新任务标识时输出」）。内容由 family 的模板生成，与 IR 一起放入 bundle：
   ```text
   flashvsr_v1_1_tiny/            # 一个 bundle = 一个 models_path
   ├── pipeline.yaml              # 新增：task + 拓扑（默认 1920x1152）
   ├── pipeline_720p.yaml ...     # 可选变体（通过属性 pipeline_config 选择，§6.3）
   ├── dit.xml/.bin  lq_proj_in.xml/.bin  tc_decoder.xml/.bin
   ├── tcdecoder_layers.json  config.json  rope_freqs.f32.safetensors
   ```
2. 转换是扩展 so 里的函数 `export_model`（§5.4），用宿主的 `IHostServices::core()` 构图。**加载 OV 扩展不再解析路径**：用户必须显式 `--extension libopenvino_runtime_extension.so`（或代码里 `add_extension`），构图时 `ve1` 算子不可用就报错并提示——与应用侧同一原则。
3. `genai-cli export --extension <库>` 经 SPI 1.1 新增的可选能力 `ModelExporter` 接入（§5.4）：扩展声明它转换的 `model_type`，并在进程内完成转换；扩展没声明的模型由 `genai-cli` 自己转。

### 5.4 `genai-cli export` 接入（转模型的用户入口）

**mx 现状（✅ 已读源码）**：`ovmx_model_convert`（`openvino.pipeline.mx/src/cpp/tools/ovmx_model_convert/`，用法见 `samples/config_yaml/flashvsr_v1_1_tiny/my_cvt_ir.sh`）直接调用 modeling 代码从 checkpoint 构图并写出 IR，不经 PyTorch/ONNX/optimum：

- 命令行：`ovmx_model_convert --model-dir <ckpt> --output-dir <out> [--target cpu_gpu] [--submodels k1,k2] [--skip-existing] [--dry-run] [-D KEY=VALUE | 各 family 的专用 flag]`。family 由 `<ckpt>/config.json` 的 `model_type` + `--target` 选定。
- FlashVSR exporter 的选项（`flashvsr_exporter.cpp`）：`attention_mode`（block_sparse/dense）、`block_mask_backend`（cm_kernel/host_f32）、`cache_precision`（int8/fp16，默认 int8 KV cache）、`key_cache_quant_mode`（by_channel/by_token）、`ffn_token_splits`（1/2/4/8，默认 4）、`weight_precision`（fp16/fp32）、`prompt_path`。非法组合在 `plan()` / `--dry-run` 阶段报错，不读权重。
- 输入是原始 FlashVSR-v1.1 release 目录（`diffusion_pytorch_model_streaming_dmd.safetensors` + `LQ_proj_in.ckpt` + `TCDecoder.ckpt`）。`posi_prompt.pth` **不在 HF 仓库里**（✅ 仓库文件列表），由 `--prompt` 指定或放在 `--model-dir` / `prompt_tensor/` / 上一级目录。
- 输出：`dit` / `lq_proj_in` / `tc_decoder` 的 IR + `config.json` + `tcdecoder_layers.json` + `rope_freqs.f32.safetensors`。**不写 `pipeline.yaml`**（v3 要求新增，§5.3-1）。
- 注意：`my_cvt_ir.sh` 里的有效行用位置参数、注释里的 `--kv-cache-dtype` / `--k-cache-dtype` 等已不在当前源码的 CLI 中（源码只认 `--model-dir` / `--output-dir` 和上面的 family flag），以源码为准，迁移时不照搬脚本。
- NNCF 权重压缩是另一个后置脚本（`python/quantize_with_nncf.py`，用于其他 family），FlashVSR 不用。genai 侧的压缩设计见 §5.5。

**`genai-cli` 现状（✅ 已读源码，`src/python/openvino_genai/_cli/`）**：`genai-cli export -m <id|path> [optimum 同名选项] <output>`；`main.py` 先检查 `openvino-genai[export]` 的依赖，再读 `config.json` 的 `model_type`，经 `exporters.get_native_exporter(model_type, library)` 查**进程内**注册表（目前只有 molmo2）；未命中则回退 optimum-intel（`export` 之后的 argv 原样转发）。参数表与 `optimum-cli export openvino` 一一对应。

**目标行为（你的要求）**：对扩展已支持的模型，也用 `genai-cli` 这一个工具转，调用时显式带上扩展的 so；扩展自动认领它支持的模型，不支持的还给 `genai-cli` 自己转。

```text
genai-cli export -m <FlashVSR-v1.1 本地目录> [--weight-format fp16|fp32] \
    --extension libopenvino_runtime_extension.so --extension libopenvino_genai_extension.so <out_dir>
  1. 对每个 --extension 调 openvino_genai.add_extension(path)       # 已有：握手 / ABI 校验 / 回滚都复用
  2. 读 config.json -> model_type（FlashVSR-v1.1 的 config.json 就是 {"model_type": "flashvsr"}，✅）
  3. export_model_with_extensions(model_type, model_dir, <out>.tmp, 用户设置过的选项, dry_run=True)   # 认领检查 + 选项校验，不读不写
     export_model_with_extensions(model_type, model_dir, <out>.tmp, 用户设置过的选项)                 # 真正转换
       -> None（没有扩展声明）：继续原有流程（依赖检查 -> 内置表 -> optimum 回退），行为不变
       -> 抛错（扩展拒绝某选项 / 转换失败）：用法错误，退出码 2，**不回退** optimum（optimum 不认识 flashvsr）
       -> 报告（dict）：扩展已在**本进程内**用自己的 modeling 读原始模型、构图，把完整 bundle 写进 <out>.tmp，并在报告里列出每个 IR 的压缩配置
  4. 对报告里带压缩配置的 IR：调共享 NNCF（§5.5）；然后 genai-cli 把 <out>.tmp 原子替换为 <out>，失败清理
```

**SPI 1.1：可选能力 `ModelExporter`（`extension_spi.hpp`）**——转换是扩展导出的一个**函数**，由调用方在进程内同步调用（不是独立 app）：

- `declared_model_types()`：扩展转换的 `model_type`（即认领的过滤条件）；
- `export_model(request)`：同步、进程内。扩展用自己的 modeling 读 `request["model_dir"]` 里的**原始模型**（safetensors、torch `.ckpt/.pth`），构图，把完整 bundle（IR、`config.json` 等 assets、`pipeline*.yaml`）写进 `request["output_dir"]`。request 是 canonical `AnyMap`：`model_type`、`model_dir`、`output_dir` 以及用户设置过的 `genai-cli` 选项（长名，`-` 换成 `_`，如 `weight_format`）。不支持的选项、转换失败直接抛异常；选项在读权重之前先校验。成功时返回**报告**（canonical `AnyMap`）：`submodels` 列出写出的 IR（`file`）及其最终压缩配置 `compression`（§5.5；没有则省略）。扩展用 `IHostServices::core()`：用户用 `--extension` 加载的 OV 扩展（`ve1` 算子）已经注册在这个 Core 上，所以不再有 `--ov-extension` 这类参数，也不再有「定位转换器」「版本一致性检查」「子进程环境」。
- 宿主：握手时可选查询该能力（`spi_minor >= 1`），跨扩展的 `model_type` 重复声明在 `add_extension` 时拒绝（与 task 重复同一规则，原子回滚）；新增一个公共函数 `std::optional<ov::AnyMap> ov::genai::export_model_with_extensions(model_type, model_dir, output_dir, options, dry_run = false)`（`extensions.hpp`；`dry_run` 只认领和校验选项、不读不写；返回转换报告，没有扩展声明该 `model_type` 时返回 nullopt）和同名 Python 绑定（释放 GIL，返回 dict 或 None）。🔴 这是 arch G2「宿主只新增 `add_extension` 与 `GenericPipeline`」之外的第 3 个公共符号，需要与 arch 对齐；`check_purity.py` 的 G2 白名单已加入它。
- 扩展：`ComposableModelExporter` 把各 family 的 `export_model` 聚合起来（`families.yaml` 的 `model_types` + `converter` 驱动，`converter: none` 的 family 不声明）；FlashVSR 的实现在 `families/flashvsr/convert/`。

**架构决策：转换是扩展 so 里的函数，不是独立 app**（读原始模型仍用 modeling，只是 modeling 以函数形式被 `genai-cli` 调用）。比较过的方案：

| 方案 | 结论 |
|---|---|
| A 独立可执行文件 `ov_genai_ext_convert`，`genai-cli` 起子进程（之前的设计） | ✗ 要另行发布、定位、与 `openvino` 对 ABI；modeling 在运行时和转换器里是两份产物，`get_packed_cache_last_dim` 等要靠一致性单测防漂移；要传 `--ov-extension`、设 `LD_LIBRARY_PATH`；握手的 ABI 校验管不到它。它唯一站得住的理由是「需要 dev package」，但只需要 dev **头文件**（`ov::create_op`），且独立构建模式本来就要 `OpenVINODeveloperPackage_DIR`；「内存/崩溃隔离」不成立（`genai-cli export` 本身就是只做转换的进程） |
| **B 扩展 so 导出 `ModelExporter::export_model`，`genai-cli` 经宿主函数进程内调用（采纳）** | ✓ 运行时与转换**同一份 modeling、同一个产物、同一次握手**；用宿主 `core()`，用户加载的 OV 扩展已就位；包布局最简单；与「显式 `--extension`、认领、回落」的用户模型完全一致 |
| C 扩展只返回全精度 `ov::Model`，交给 `genai-cli`（Python）保存/量化（arch §6.2 的字面流程） | ✗ 本期不做：genai 的 Python 绑定没有 `ov::Model` 的跨模块转换；FlashVSR 的 bundle 布局（assets、`pipeline.yaml`）只有 family 自己知道，保存必须由扩展负责；压缩改由「报告里的逐 IR 压缩配置 + genai-cli Python 执行」实现（§5.5），不需要把 `ov::Model` 交出来；真有需要时可在 SPI 上加返回模型的变体，不影响本方案 |
| D 把转换拆到独立的「转换库」so（用户多传一个 `--extension`） | 备选，不是现在：若部署策略要求推理 so 不含转换代码，再拆；SPI 里能力彼此独立，只需放宽握手对 `GenericPipelineProvider` 的强制要求（§13.3 ④） |

**B 的代价与处理**：① so 变大（转换 ≈ 5.2k 行 + 加载器）；② 推理 so 里带有 pickle 解析器——必须是受限解析器且只在转换入口可达（G16）；③ 转换需要 dev 头文件，`GENAI_EXT_WITH_CONVERTER` 关闭时 so 不声明 `ModelExporter`；④ 长时间阻塞的同步调用，Python 里 Ctrl-C 要在转换期间恢复默认 SIGINT；⑤ 权重约 5.7 GB，子模型逐个构建、保存、释放（沿用 mx 的 `SubModelSpec`）。

**参数处理（FlashVSR；原则：`genai-cli` 有的参数传下去，没有的用转换器当前默认值）**：

| `genai-cli` 参数 | 默认 | FlashVSR 处理 |
|---|---|---|
| `-m` / `output` | 必填 | 本地原始 torch 目录（`diffusion_pytorch_model_streaming_dmd.safetensors` + `LQ_proj_in.ckpt` + `TCDecoder.ckpt`，`posi_prompt.pth` 放在目录里或其上一级/`prompt_tensor/`）。Hub id 报错：当前以本地原始模型为准（HF 仓库没有 `posi_prompt.pth`） |
| `--weight-format` | 缺省 `None`（`genai-cli` 对 >1B 权重的子模型自动 int8） | 缺省 = `fp16`（推荐，**不**沿用 genai-cli 的自动 int8）；`fp16` / `fp32` 是 IR 的权重存储精度（映射为 `-D weight_precision=`）；`int8` / `int4` 等压缩格式由逐 IR 压缩策略决定（§5.5）：策略允许的 IR 按用户参数压缩，策略不允许的格式报错并提示用 fp16 或 fp32，不静默替换 |
| `--task` | `auto` | `auto` 或 `video-super-resolution`，其他报错 |
| `--framework`、`--library` | `pt`、`None` | 只接受 `pt` / `transformers` |
| `--cache_dir`、`--trust-remote-code`、`--disable-convert-tokenizer` | — | 不影响导出，忽略 |
| `--ratio`、`--group-size`、`--sym`、`--backup-precision`、`--group-size-fallback`、`--all-layers` | `None` | 压缩参数：由扩展按策略解析成每个 IR 的最终配置（§5.5），策略不允许的组合报错 |
| `--quant-mode`、`--awq`、`--scale-estimation`、`--gptq`、`--lora-correction`、`--dataset`、`--sensitivity-metric`、`--model-kwargs`…（其余所有） | `None` | 设置了就报错（数据感知压缩需要 CPU 推理，`ve1` 的 GPU-only 算子没有 `evaluate()`，§5.5；其余不支持，且不静默忽略） |
| （genai-cli 没有）`attention_mode`、`block_mask_backend`、`cache_precision`、`key_cache_quant_mode`、`ffn_token_splits`、`--target` | — | 不暴露，不传；用转换器当前默认（即 mx `ovmx_model_convert` 的默认：`block_sparse`、`cm_kernel`、`int8` KV cache、`by_channel`、`4`、`cpu_gpu`），转换器侧保持与 mx 一致 |

**主干（genai-cli）侧的改动**即 §4.6 的 #6–#8（`__init__.py` 一行 + `args.py` / `main.py` 纯新增语句 + 一个新增文件）：

- 给了 `--extension` 才走新路径；没给时 `genai-cli` 行为不变。认领检查放在 `[export]` 依赖检查**之前**（FlashVSR 不用 torch / transformers / nncf / uv），没认领就继续原有流程。
- `--extension` 必须在转发给 optimum 之前剥掉（`strip_extension_args`）。
- 🔴 `main.py` 是对现有函数追加语句，不是纯新增文件，需要 genai-cli 的 owner 评审。
- 扩展库的冲突/校验规则全部沿用 `add_extension`：加载失败 -> 用法错误，不会留下半加载状态。

**扩展侧的转换代码（P8，已实现，与下面的原计划有出入处见「实现状态」）**——自 mx 的 `ovmx_model_convert`（≈ 1.8k 行）和 FlashVSR 的 modeling（构图 + 原始 checkpoint 加载）迁移，**去掉命令行和进程边界**，保留 exporter 框架：

- `src/convert/core/`：`ExportPlan` / `SubModelSpec` / `ExportAsset` / exporter 注册表（迁自 `model_exporter.*`、`export_pipeline.*`、`manifest.*`）；选项来自 `request`，不再解析 argv；`plan()` 先校验非法组合，不读权重。
- `src/convert/loaders/`：safetensors 读取、**受限** torch pickle 解析（`.ckpt` / `.pth`，G16）、bf16→f16 权重源。
- `families/flashvsr/convert/`：`flashvsr_exporter`（选项与**默认值与 mx 完全一致**：`attention_mode=block_sparse`、`block_mask_backend=cm_kernel`、`cache_precision=int8`、`key_cache_quant_mode=by_channel`、`ffn_token_splits=4`、`weight_precision=fp16`；genai-cli 只能覆盖 `weight_precision`）、三个构图函数（`create_flashvsr_dit_model`、`lq_proj_in`、`tc_decoder`）、原始 checkpoint 的权重装载、`export_model` 入口、写出 `pipeline*.yaml`（从 `pipeline_templates/` 复制）。运行时与转换共用 `modeling_flashvsr_*` 里同一份几何/ring cache/`get_packed_cache_last_dim` 定义。
- 构建：`GENAI_EXT_WITH_CONVERTER`（有 dev 头文件时默认开）；关闭时这些源文件不编译，so 的 `query_capability(ModelExporter)` 返回 nullptr。fp16 压缩用公共的 `ov::save_model(model, path, true)`；mx 的「不克隆」序列化只是内存优化，按峰值内存验收（GA9）后再决定是否引入。

**P8 实现状态（偏离上面原计划之处）**：
- 没有通用的 `convert/core`（`ExportPlan`/`SubModelSpec`/注册表/manifest/skip-existing）：目前只有一个 family 有转换器，`families/flashvsr/convert/flashvsr_converter.cpp` 直接「建图 → 存 IR → 释放」逐个子模型执行，选项来自 `FlashvsrExportPlan`（`flashvsr_export_plan.cpp`，defaults 与 mx 一致）。第二个 family 需要转换器时再抽公共部分。
- 加载器与构图公共件在 `src/modeling_sdk/`：`modeling/`（含完整 `ops.*`，去掉 MoE）、`weights/dense_weight_finalizer.*`（无量化的 finalizer；量化由 genai-cli 的 NNCF 做）、`safetensors_utils/`、`loaders/`。构图在 `families/flashvsr/convert/graph/`，与运行时共用 `runtime/modeling_flashvsr_*.hpp` 里的常量和 IO 名（唯一定义，图构造头不再复制）。
- `ve1` 算子：`graph/ve1_ops.*` 经 `ov::create_op(core, type, "ve1", ...)` 创建（`OpContext::core()`），`BlockSparseAttention::get_packed_cache_last_dim` 用 `ve1_packed_cache_last_dim` 复刻（与算子校验同一公式）。Core 是宿主的 Core（`IHostServices::core()` -> `export_model(Core&, request)`），所以 `--extension libopenvino_runtime_extension.so` 加载的 OV 扩展即其算子来源。ve1 不可用的报错来自首次创建 ve1 算子（构建 `dit` 时），带「传 `--extension` 的运行时扩展库」提示，而不是转换开始前的预检（OV 没有「列出已注册算子」的 API）。
- 构建：`GENAI_EXT_WITH_CONVERTER` + `GENAI_EXT_OV_SOURCE_DIR`（OpenVINO 源码树，取 `src/inference/dev_api`、`src/core/dev_api`、`src/common/transformations/include` 头文件；符号来自 libopenvino）。`build_genai.sh` 默认传 `<root>/openvino`。关闭时不编译转换源码、so 不声明 `ModelExporter`（G16）。
- `pipeline*.yaml` 模板在构建时嵌入 so（`family.cmake` 生成 `flashvsr_pipeline_templates.cpp`），转换时写出。
- fp16 存盘沿用 mx 的「不克隆」序列（`compress_model_to_f16(postponed)` + `FusedNamesCleanup` + `ov::serialize`）。
- 验证：同一原始 checkpoint（FlashVSR-v1.1）用 `convert_flashvsr.sh`（约 38 s）与 mx `ovmx_model_convert` 的输出比较：`config.json`、`tcdecoder_layers.json`、`rope_freqs.f32.safetensors` 字节一致；三个 IR 的 xml 结构一致（仅常量偏移不同——新 OV 序列化器按元素对齐——以及新 OV 版本给 RMS/RoPE 节点多写的属性），bin 大小相差只有对齐填充。恶意 pickle 单测：`ov_genai_torch_pickle_loader_tests`。
- 未验证：`--weight-format int8` 对真实 IR 的 NNCF 路径（环境里没有与本构建匹配的 OpenVINO Python 包，探针 C 无法在此执行）、GPU 上跑转换产物（GA9）、Windows。

**进程内约束**：G10（不对宿主 `ov::Core` 调 `set_property`）照常；`export_model` 开始前检查 `ve1` 算子可创建，不可用就报错并提示「同时传 `--extension libopenvino_runtime_extension.so`」；只写 `<out>.tmp`，原子替换由 `genai-cli` 负责；转换期间释放 GIL。

**已知限制**：给了 `--extension` 时认领检查在 `[export]` 依赖检查之前，所以扩展认领的模型不需要 torch / transformers / nncf / uv；但读 `config.json`（Hub id 时需要 `huggingface_hub`）失败时会当作未认领。目前 FlashVSR 只支持本地原始 torch 目录。

### 5.5 权重压缩（NNCF）：策略在扩展，调用在 genai-cli

**思路**（转换完成后，针对模型里不同的 IR 用不同压缩参数再调 NNCF）方向成立，且与 genai-cli 现有 native exporter 的做法一致（`common.save_submodel(model, path, weight_format, compression)`，逐子模型选配置）。分工如下：

- **扮演「决定」的是扩展（数据，在 so 里）**：`export_model` 收到用户的压缩参数（`weight_format`、`ratio`、`group_size`、`sym` …），用 family 自己的策略在读权重之前校验，并为**每个 IR** 解出最终配置，写进报告的 `submodels[i].compression`（`mode`、`ratio`、`group_size`、`backup_precision`、`group_size_fallback`…，和 `WeightCompressionConfig` 同字段）。
- **扮演「执行」的是 genai-cli 的 Python（主干，已有代码）**：对报告里带 `compression` 的 IR：`core = ov.Core(); core.add_extension(<--extension 里带 OV 入口的库>)` -> `core.read_model(xml)` -> `WeightCompressionConfig(**compression).compress(model)` -> `ov.save_model(...)` 覆盖写回，逐个读取、压缩、保存、释放。这段代码**不知道 FlashVSR**，任何 family 都可以复用。

**为什么 NNCF 的调用不写在扩展里（哪怕写成 Python）**：

1. 扩展是一个 so，没有 Python 代码的分发和发现机制；为它再引入 `entry_points` 或让 `--extension` 接受 `.py`，就把刚刚去掉的隐式发现又加回来，还要执行用户路径下的任意 Python。
2. NNCF 的 API 随 `openvino-genai[export]` 的 `nncf` 版本变化，调用代码放在一处（主干）维护，而不是每个 family 各写一份。
3. arch §6.2 要求「100% 零分叉共享主干 NNCF」，只有「无 CPU `evaluate()` 的 GPU-only 自定义算子需要专属量化权重打包」时才做导出后处理。FlashVSR 的权重是标准 MatMul / Conv 常量，不属于这个例外。
4. 策略本质上是数据（哪个 IR 压、用什么参数、允许什么），经 canonical `AnyMap` 跨 SPI 即可，不需要跨边界传代码。

若将来某个 family 真的需要「有代码的压缩后处理」（arch 的例外情况），再设计显式加载的 Python 扩展点（与 `--extension` 同一原则），不在本期。

**FlashVSR 的初始策略**（默认不压缩，与 mx 一致；压缩是显式选择）：

| IR | 默认 | 允许（用户显式 `--weight-format` 时） | 说明 |
|---|---|---|---|
| `dit` | 不压缩（fp16） | `int8_sym` / `int8_asym`；`int4*` 待 PSNR 验收后再放开 | 权重主体（≈ 5.7 GB） |
| `lq_proj_in`、`tc_decoder` | 不压缩 | 无（用户压缩参数对它们不生效，日志中说明） | 以卷积为主；NNCF `compress_weights` 主要处理 MatMul / Gather，卷积是否处理以 NNCF 版本为准（验收项） |

**约束与验收**：

- 只做数据无关压缩；AWQ / scale estimation / GPTQ / LoRA correction / 数据集需要 CPU 推理，`ve1` 的 GPU-only 算子没有 `evaluate()`，由策略拒绝。
- 🔴 **探针 C（P0 追加）**：Python `openvino.Core` 能否 `add_extension` OV 扩展后读写带 `ve1` 算子的 IR（`BlockSparseAttention`、`DraftBlockMask` 等），以及 `nncf.compress_weights` 的数据无关模式能否穿过这些算子。失败退路：策略声明所有 IR 不可压缩（即现状：只接受 fp16 / fp32）。
- 内存：逐 IR 读取、压缩、保存、释放（峰值约 DiT 的 2 倍）。
- 质量：压缩后与 fp16 基线的 PSNR 比较（技能 `calc-video-psnr`），写入 GA10；通过前策略只放 `int8`。
- 测试：策略解析（允许/拒绝矩阵、在读权重之前报错）是扩展侧单测；Python 执行器用假报告测（不需要 FlashVSR）；端到端用 tiny IR。

---

## 6. 模型目录契约：`pipeline.yaml`

### 6.1 规则

1. 文件名 `pipeline.yaml`（mx 的 `find_yaml_in_directory` 的第一优先名 ✅）。顶层新增 `task:`，其余字段是 mx 原有 schema：
   ```yaml
   task: video_super_resolution        # 新增；provider 的 probe() 据此认领
   global_context:
     model_type: flashvsr              # 由 engine 在 (module_type, model_type) 上派发
   pipeline_modules:
     pipeline_params: { type: ParameterModule, outputs: [video, seed, video_streamer] }
     video_preprocess: { type: VideoPreprocessModule, device: ${device}, ... }
     denoiser_loop:    { type: DenoiserLoopModule, device: ${device}, params: { model_path: ".", cache_dir: "./ov_cache/denoiser_loop", ... } }
     vae_decoder:      { type: VAEDecoderModule,   device: ${device}, params: { model_path: ".", ... } }
     pipeline_result:  { type: ResultModule, inputs: [{name: video, source: vae_decoder.video}] }
   ```
2. **YAML 中不得出现任何动态库路径**（无 `model_provider_paths`，无 `plugin`）；宿主不读、扩展的 engine 遇到这些键直接拒绝（G14）。
3. **相对路径以 `pipeline.yaml` 所在目录为根**——mx 的 `config_root_path` / `model_path_resolver` 已实现 ✅；`GenericPipeline(models_path, ...)` 的 `models_path` 即该目录。

### 6.2 `device` 与 `properties` 的注入

`GenericPipeline(models_path, device, properties)` 的 `device` / `properties` 需要进入 YAML：

| 来源 | 作用 |
|---|---|
| `device` 实参 | 替换 YAML 中**字面量** `${device}`；YAML 里写死的 `device: CPU`/`GPU` 保持不变（允许混合设备拓扑） |
| `properties["pipeline_config"]` | 选 bundle 内的另一个 YAML（如 `pipeline_720p.yaml`），默认 `pipeline.yaml`；解决 mx 现有 9 个 YAML 变体（分辨率、长视频、动态权重）而不引入表达式语言 |
| `properties["<module>.<param>"]` | 覆盖该模块的 `params`（标量/字符串），如 `{"denoiser_loop.cache_dir": "/tmp/c"}` |
| `properties["cache_dir"]` | 简写：覆盖所有声明了 `cache_dir` 的模块的前缀目录（`<cache_dir>/<module>`） |
| 其他键 | 报错（未知属性），避免拼写错误被静默吞掉 |

> 🟡 FlashVSR 的 `target_video_width/height` 是由 `target_width/height` 向下取整到 `size_multiple` 得到的**派生值**（mx YAML 里是手写重复的）。本期不做表达式；变体 YAML 里写死。如果后面要「一个 YAML 任意分辨率」，由 family 提供 `resolve_properties()` 钩子（扩展内部，不改主干），列入 §13.4。

### 6.3 输入 / 输出契约（FlashVSR）

| 键 | 方向 | 类型 | 说明 |
|---|---|---|---|
| `video` | in | `ov::Tensor` u8 `[F,H,W,3]` | 低清视频 |
| `seed` | in | `int64_t` | 与 mx 的 `Int` 端口对应（宿主归一化 `int`→`int64_t`，runner 转 `int`） |
| `video_streamer` | in（可选） | `GenericStreamerCallback` | 有则流式输出，`video` 输出为空并被丢弃 |
| `video` | out | `ov::Tensor` u8 `[1,3,F,H,W]` | 无 streamer 时才有 |
| `perf` | out（可选） | `ov::AnyMap` | 每个模块的 `{init_ms, run_ms}`（mx `get_performance_metrics()` 的 canonical 化） |

---

## 7. 加载流程与用户可见行为

### 7.1 用户代码（唯一入口）

```cpp
// C++：CMake 仅 target_link_libraries(app PRIVATE openvino::genai)，零扩展头、零扩展库链接
ov::genai::add_extension("/opt/ov/runtime/lib/intel64/libopenvino_runtime_extension.so");  // ve1 算子 + GPU provider
ov::genai::add_extension("/opt/ov/genai/lib/libopenvino_genai_extension.so");              // GenericPipelineProvider
ov::genai::GenericPipeline pipe("/models/flashvsr_v1_1_tiny", "GPU", {{"cache_dir", "./ov_cache"}});
ov::AnyMap out = pipe.generate({{"video", in_video}, {"seed", 0}, {"video_streamer", ov::genai::GenericStreamerCallback(on_chunk)}});
```

### 7.2 行为矩阵

| 情形 | 行为 |
|---|---|
| 没调用 `add_extension(genai ext)` 就构造 `GenericPipeline` | 抛异常："no registered extension handles ... Call ov::genai::add_extension(...) first."（Fail-Fast，无任何回退） |
| 没加载 `libopenvino_runtime_extension.so` | genai ext 的 `create_runner` 在 `read_model`/首次构图前就能检查（`ov::create_op` 探测或捕获 OV 的 unsupported opset 异常），抛异常：「FlashVSR 需要 OV runtime extension（ve1 算子），请先 `add_extension(<path>/libopenvino_runtime_extension.so)`」。**不自动加载** |
| 重复 `add_extension` 同一路径 | 幂等 |
| 扩展 ABI / SPI 不匹配 | 抛 `ov::Exception`（带路径、双方 flags、spi 版本），已加载状态回滚 |
| 两个扩展声明同名 task | 后加载者失败并回滚 |
| `pipeline.yaml` 里有库路径键 | 拒绝，指向 G14 说明 |
| 销毁 `GenericPipeline` 后使用 `generate()` 返回的张量 | 安全（Re-wrap 保活） |

### 7.3 与 OV v5 加载的关系

- OV 通道的加载，等价于用户自己调用 `ov::Core::add_extension`（OV v5 §6：explicit-only ✅，没有自动发现）。genai 只是把同一个 `singleton_core()` 作为注册目标。
- GPU provider 绑定采用 OV 的 epoch 懒绑定（OV v5 §8.3），在 `singleton_core()` 上**先加载、后构造 `GenericPipeline`** 是推荐顺序；若 GPU 插件已被创建后才加载，由 OV 的 epoch 机制处理（P0 验证，§14）。
- 所有 OV extension 要求「与当前 OV 同一次构建」（SONAME、握手）：支持矩阵沿用 v2 §7 的约束，写入 README。

---

## 8. 公共 API 与 Python

### 8.1 C++
见 §4.1 与 §7.1。无任何扩展头。

### 8.2 Python（`openvino_genai`）

```python
import numpy as np
import openvino_genai as ov_genai

ov_genai.add_extension("/opt/ov/runtime/lib/intel64/libopenvino_runtime_extension.so")
ov_genai.add_extension("/opt/ov/genai/lib/libopenvino_genai_extension.so")

pipe = ov_genai.GenericPipeline("/models/flashvsr_v1_1_tiny", "GPU", cache_dir="./ov_cache")
print(pipe.task_type())                                     # "video_super_resolution"

def on_chunk(chunk: dict) -> ov_genai.StreamingStatus:      # chunk["video"]: numpy u8 [1,3,f,H,W] | {"end": True}
    return ov_genai.StreamingStatus.RUNNING

out = pipe.generate(video=frames_u8, seed=0, video_streamer=on_chunk)    # 也接受 pipe.generate({"video": ...})
```

- 重载：`GenericPipeline(task_type, models_path, device, **props)` 与 `GenericPipeline(models_path, device, **props)`。
- 入参转换：复用 `py_utils` 的 `py_object_to_any_map`，在其上加 **canonical 校验**；`numpy.ndarray` / `openvino.Tensor` → `ov::Tensor`（借用，调用期内有效）；`callable` → `GenericStreamerCallback`（回调内 `py::gil_scoped_acquire`）。
- 出参转换：复用 `any_map_to_py_object`；`ov::Tensor` → numpy，**用 capsule 持有 `ov::Tensor`（零拷贝 + 保活）**。
- `generate()` 入口 `py::gil_scoped_release`。
- `add_extension(path | openvino.Extension | list[openvino.Extension])`；`type[ov.Op]` 重载 arch 提到，本期不做。

### 8.3 取消 / 推迟

- C API `ov_genai_add_extension`：推迟（无消费者）。
- v2 的 `FlashVSRPipeline` 强类型接口、带 pybind 的 `openvino_genai_extension` 推理 Python 模块：**取消**（同名的纯 Python 包现在只承载 `genai-cli` Exporter，§5.4，不含任何推理 API）（arch：不暴露带 `extension::` 前缀的第二套产品接口）。如需要「编辑器友好的 FlashVSR 参数」，可在 `samples/` 里提供一个 20 行的 Python helper，不属于产品 API。

---

## 9. 目录结构

```text
openvino.genai/
├── src/
│   ├── CMakeLists.txt                        # 白名单改动 #4
│   ├── cpp/
│   │   ├── include/openvino/genai/
│   │   │   ├── extensions.hpp                # 白名单改动 #1
│   │   │   ├── generic_pipeline.hpp          # 新增
│   │   │   └── extension/extension_spi.hpp   # 新增
│   │   └── src/extension_host/               # 新增（宿主层，§4.5）
│   ├── python/
│   │   ├── py_generic_pipeline.cpp           # 新增
│   │   ├── openvino_genai/__init__.py        # 白名单改动 #3
│   │   └── openvino_genai/_cli/{args.py, main.py, extension_export.py}   # 白名单改动 #6–#8（§5.4）
│   └── extension/                            # 全部新增；独立目录
│       ├── AGENTS.md  README.md  families.yaml
│       ├── CMakeLists.txt                    # 双模式：in-tree / 独立构建
│       ├── cmake/{version_script.map, families.cmake.in}
│       ├── docs/{architecture.md, add_new_family.md, add_new_task.md, pipeline_yaml.md, source_ledger.md, families/flashvsr.md}
│       ├── src/
│       │   ├── entry/                        # ov_genai_query_extension + GenericPipelineProvider + PipelineRunner
│       │   ├── engine/{core,schema,utils,environment,registry}/
│       │   ├── modules/common/{io,loop}/
│       │   ├── modeling_sdk/                 # → 静态库 openvino_genai_modeling
│       │   └── families/
│       │       ├── register_families.cpp.in  # 由 families.yaml 生成
│       │       └── flashvsr/{family.cmake, register.cpp, modules/, runtime/, convert/, pipeline_templates/}
│       ├── src/{entry/model_exporter.*, convert/{core,loaders}/}   # SPI ModelExporter + 转换框架（迁自 mx ovmx_model_convert，§5.4）
│       ├── tools/{check_purity.py, check_family_isolation.py, check_architecture.py, closure.py}
│       ├── samples/{cpp/generic_pipeline_sample/, python/generic_pipeline.py, run_flashvsr.sh}
│       └── tests/{host/, engine/, families/flashvsr/, python/, e2e/, fixtures/}
```

- `src/extension/` 里**没有** `include/` 公共头目录（取消公共 SDK）；provider 与 engine 的头都是私有的。
- 目录里**唯一**会被主干编译的东西是 `extension_host/`（有意为之，且在 `src/cpp/src/` 之外的所有扩展代码都不会被 `GLOB_RECURSE` 命中，G12）。

---

## 10. 构建与打包

### 10.1 目标

| 目标 | 类型 | 链接 | 说明 |
|---|---|---|---|
| `openvino_genai`（已有） | SHARED | — | 自动含 `extension_host/` |
| `py_openvino_genai`（已有） | MODULE | — | 自动含 `py_generic_pipeline.cpp` |
| `openvino_genai_modeling` | STATIC（PIC） | `openvino::runtime`；`GENAI_EXT_WITH_CONVERTER=ON` 时另加 dev 头文件（`ov::create_op`） | 链入 `openvino_genai_extension`（运行时与转换共用） |
| `openvino_genai_extension` | SHARED，`-fvisibility=hidden` + version script | `openvino::runtime`、`yaml-cpp`、`nlohmann_json`、`openvino_genai_modeling`；**不链接 `openvino::genai`**；只把 genai 的 public include 目录作为 include（取 SPI 头） | 唯一导出 `ov_genai_query_extension` |
| `generic_pipeline_sample` | EXECUTABLE | `openvino::genai` | **零扩展链接**，CI 用 `readelf -d` / `ldd` 断言 |
| `ov_genai_host_ext_tests`（黑盒·宿主） | gtest | `openvino::genai`（+ fixture 扩展库，运行期 `add_extension`） | §11 |
| `ov_genai_ext_tests` / `ov_genai_ext_unit_tests` | gtest | 黑盒：只经 `GenericPipeline`；白盒：编译 engine/family 源码 | §11 |

- 取消 v2 的 `py_openvino_genai_extension` 目标与 wheel。
- 扩展库 SONAME/版本沿用 v2 §8.2；输出到与 `libopenvino_genai.so` 相同目录。
- **独立构建模式**（对称 OV 的 D6）：`cmake -S src/extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ov>/build -DOpenVINOGenAI_INCLUDE_DIR=<genai>/src/cpp/include`，只需要 genai 的**头文件**（SPI），可对已发布的 genai 构建（CI 模拟 release）。
- 转换（`GENAI_EXT_WITH_CONVERTER`，有 dev package 时默认开）需要 dev **头文件**（`ov::create_op`），不增加 `NEEDED`；无 dev package 时转换代码不编译，so 不声明 `ModelExporter`，推理部分照常。不再有独立的转换器可执行文件。

### 10.2 打包

- 随 genai 现有 CPack：宿主层随 `libopenvino_genai.so`、头文件随 `install(DIRECTORY include/)`。
- 新 CPack 组件 `genai_extension`（`libopenvino_genai_extension.so`）、`genai_extension_samples`，全部 `EXCLUDE_FROM_ALL`，不进 `core_genai`、`wheel_genai`。
- Python：**不新增 wheel**。`GenericPipeline` / `add_extension` 随现有 `openvino_genai` wheel。扩展 so 的分发形式（独立 pip 包 / 压缩包）由产品规划决定，不影响本设计。
- `genai-cli export --extension`（§5.4）不新增 Python 包、wheel 或可执行文件：`ModelExporter` 和转换代码都在扩展 so 里，用户用 `--extension` 显式加载。不带 `--extension` 时 `genai-cli` 的行为与现在完全相同。

---

## 11. 测试（全部在 `src/extension/tests/`；G1：不动 `tests/cpp`、`tests/python_tests`）

### 11.1 布局

| 目录 | 内容 | 需 GPU |
|---|---|---|
| `tests/fixtures/mock_extension/` | **宿主测试用的最小扩展**：实现握手 + 一个 `ext_echo` task 的 provider（回显输入，造出自持有张量 / 回调调用 / 可控抛异常）。通过 CMake 变体产出 `mock_ok`、`mock_bad_spi`、`mock_bad_abi`、`mock_dup_task`、`mock_no_entry`、`mock_probe_all`（探针冲突）等 so | 否 |
| `tests/host/`（`ov_genai_host_ext_tests`） | 宿主层：`add_extension` 幂等 / 回滚 / 冲突熔断 / 双通道分流（含一个同时导出 OV `create_extensions` 的 fixture）/ 线程安全（TSAN）；`GenericPipeline` 路由（0 / 1 / ≥2 命中）；canonical 校验（拒绝自定义类型、窄整型归一化、嵌套递归、键路径报错）；**输出张量在销毁 pipeline 后可读**（ASAN/LSAN）；回调 `STOP`/`CANCEL`；异常翻译；`extensions` 键剥离 | 否 |
| `tests/engine/` | YAML 解析、DAG、Registry（按 family 注册、重复 `model_type`）、端口类型检查、动态权重、`LoopModule`；迁移 mx `tests/cpp/engine`、`tests/cpp/unit/engine` 中保留的子集 | 否 |
| `tests/families/flashvsr/` | 白盒：geometry、legal_shape、ring_cache、streaming_runtime、time_gather/adain 小图（CPU 可跑）、构图与运行时共用的 `get_packed_cache_last_dim` 等（同一份定义）、spec 校验、`pipeline.yaml` 模板与 mx YAML 的一致性（仅允许 §5.2 的三处差异） | 否（多数） |
| `tests/families/flashvsr/gpu/` | 黑盒：tiny IR（`ve1`）→ `GenericPipeline` 端到端；`enable_dynamic_weights`；`cache_dir` 往返；缺失 OV extension 的报错 | 是 |
| `tests/python/` | pytest：`add_extension`、`GenericPipeline`（用 mock 扩展）、numpy 零拷贝与保活、回调 + GIL、非 canonical 入参报错 | 否（mock）/ 是（FlashVSR） |
| `tests/python/test_genai_cli_export.py`（+ 宿主 gtest 的 `mock_exporter`） | §5.4：宿主 gtest 用 `mock_exporter` / `mock_exporter_dup` 验证能力查询、未声明返回空、扩展拒绝选项、跨扩展 `model_type` 重复拒绝并回滚；Python 测试用真实 `libopenvino_genai_extension.so` + 桩转换器验证：FlashVSR 默认 `weight_precision=fp16` 且不传其他转换器选项、`--weight-format fp32`、int8/int4 与其余量化选项报错（退出码 2）、非 FlashVSR 模型返回 `None`、转换失败返回其退出码并清理、输出非空/转换器缺失报错、`main()` 在 `[export]` 依赖检查之前完成转换、`--extension` 不转发给 optimum | 否 |
| `tests/e2e/` | 真实模型：`OV_GENAI_EXT_FLASHVSR_IR_DIR` 指向 bundle；PSNR 与 mx 对比 | 是 |
| `tests/fixtures/demo_scale_add/` | **玩具 family**（测试专用，不安装）：证明「新增 family 不改 engine/主干」（G8） | 部分 |

### 11.2 门禁（对应 arch §7.1 G1–G3，改写为本方案）

| # | 门禁 | 内容 |
|---|---|---|
| H-G1 | 白名单 | `check_purity.py --genai-tree`：对 master 的 diff，非 `src/extension/` 且非 `extension_host/` 的改动必须落在 §4.6 白名单；`src/cpp/src/**` 现存文件 0 行改动 |
| H-G2 | 符号与链接 | 导出符号差集（§2 G2）；扩展库 `nm -D` 仅 `ov_genai_query_extension`、`readelf -d` 无 genai/OV-ext；`generic_pipeline_sample` 无扩展库依赖 |
| H-G3 | 行为 | 路由正负例、保活（ASAN/LSAN 零 UAF）、TSAN 零竞态、缺失扩展 Fail-Fast |
| H-G4 | 回归 | 现有 genai C++/Python 测试的**抽样冒烟**（`LLMPipeline` 构造 + generate）与 master 结果一致 |

### 11.3 验收

| # | 判据 |
|---|---|
| GA1 | 与 `mx_samples_flashvsr.sh` **同一输入**（`480p-32s-monkey.mp4`，`seed=0`，`--max-frames 121`），在 `generic_pipeline_sample` 上通过 `GenericPipeline` 运行成功（GPU、`ve1` IR、两次显式 `add_extension`） |
| GA2 | 精度：与 mx 输出逐帧 PSNR（skill `calc-video-psnr`）；阈值先用「mx 自己跑两次」标定 |
| GA3 | 性能：端到端耗时、峰值显存与 mx 差距 ≤ 5%（显存用 skill `dump-openvino-gpu-memory`）；流式输出下 host 峰值内存不随帧数增长 |
| GA4 | 隔离性：H-G1、H-G2 通过 |
| GA5 | 错误路径：未加载 genai ext / 未加载 OV ext / ABI 错配 / 设备不支持 CM，均有明确原因 |
| GA6 | Python 与 C++ 在同一视频上输出 bit-exact；`StreamingStatus.STOP` 能中止 |
| GA7 | 新增 family 演练：用 `demo_scale_add` 走 §12.1 checklist，除 `families/demo_scale_add/`、`families.yaml`、docs、tests 外**无任何文件变化** |
| GA8 | 新增「任务」演练：`mock_extension` 声明新 `ext_echo` task，主干与 engine **零改动**即可被 `GenericPipeline` 路由 |
| GA9 | 转模型：`genai-cli export -m <FlashVSR-v1.1 本地原始目录> --extension <OV 扩展 so> --extension <GenAI 扩展 so> <out>` 产出的 bundle 含全部 IR / assets 与 `pipeline*.yaml`，IR 含 `version="ve1"`，并能被 `GenericPipeline` 加载运行；与 mx 的 `ovmx_model_convert` 用同一 checkpoint 导出的 IR 做结构对比（子模型计划 + 节点/常量比对）与 tiny 输入数值对比；转换峰值内存不高于 mx 的 5% |
| GA10 | 权重压缩（§5.5）：`genai-cli export ... --weight-format int8 --extension ...` 只压缩策略允许的 IR（`dit`），其余 IR 保持 fp16；不允许的格式/数据感知选项在读权重之前报错；压缩后与 fp16 基线的 PSNR 差在商定阈值内，峰值内存与体积写入 PR |

---

## 12. 「快速 enable 新模型 / 新任务」流程

### 12.1 新模型（已有 task 或复用 YAML 引擎）

1. `families.yaml` 登记：`name`、`model_types`、`tasks`、`requires`（`ov_runtime_extension`/`genai`）、`devices`、`converter`、`status`。
2. 新建 `src/extension/src/families/<name>/`：`family.cmake`、`register.cpp`（`register_<name>(Registry&)`）、`modules/`（直接继承 `IBaseModule`，不继承别的 family）、`runtime/`、`convert/`（可选）、`pipeline_templates/`。
3. 需要新 OV 算子：先走 OV extension 流程（`ops.yaml`、`ve<N>`）；本仓只通过 `ov::create_op`（G6）。
4. 转换器写出 `pipeline.yaml`（`task: <t>`）；样例与文档放 `samples/`、`docs/families/`。
5. 测试 `tests/families/<name>/`；跑 `check_family_isolation.py`、`check_purity.py --all`。
6. **主干零改动、`libopenvino_genai_extension.so` 的唯一导出符号不变**，用户代码不变（只是换 `models_path`）。

### 12.2 新任务（主干和 engine 都未知的任务结构）

1. 在扩展里（或另起一个 out-of-tree 扩展 so）提供 `IGenericPipelineProvider`，`declared_tasks()` 返回新 task 名；`probe()` 认领目录。
2. 用户 `add_extension(that.so)`，`GenericPipeline("new_task", path, device)` 即可，**宿主零改动**（GA8）。
3. 当任务成熟、需要强类型公共 API 时，按 arch §5.4 毕业为主干专用 Pipeline 类，扩展里的实现直接迁入。

---

## 13. 推迟项与预留 hook

### 13.1 路径一：接管既有 16 类 Pipeline（`RouteResolver` + `PipelineProvider`）
需要的主干改动：在各 Pipeline 构造入口做一次只读路由（重入护栏），这是 O 类（对老代码有影响）改动，必须单独 PR + 评审，且应让 `extensions()` 属性与 `add_extension` 共底（§1.3-③）。SPI 已预留 `CapabilityId::PipelineProvider`，本期的握手/registry 不需要改接口。触发条件：Omni / VLM 等需要无感替换时。

### 13.2 `IHostServices::query_service`
本期恒返回 `nullptr`。随路径一增加：Tokenizer 工厂、Internal CB `inputs_embeds` API、KV/State 句柄、`RemoteContext`。服务 id 带版本号，沿用 OV 的 `query_interface` 思路，只做向后兼容的增量。

### 13.3 导出：`genai-cli` 的剩余推迟项
`genai-cli` 接入已纳入本期（§5.4）。仍推迟的：① 数据感知压缩（AWQ / scale estimation / GPTQ / 校准数据集）：需要 CPU 推理，`ve1` 的 GPU-only 算子不支持，本期只做数据无关压缩（§5.5）；② 按 Diffusers `model_index.json` 的 `_class_name` / GGUF `general.architecture` 路由（当前只按 `config.json` 的 `model_type`，`genai-cli` 本身也只读它）；③ 把 `[export]` 依赖检查延后到路由之后；④ 若部署策略要求推理 so 不含转换代码（体积、解析器的攻击面），把 `ModelExporter` 拆成独立的「转换库」（SPI 里能力彼此独立，握手放宽「必须有 GenericPipelineProvider」即可，用户多传一个 `--extension`）；⑤ 扩展把全精度 `ov::Model` 交给主干做共享量化（需要 Python 侧的 `ov::Model` 跨模块转换，当前 genai 绑定没有）。

### 13.4 YAML 属性表达式 / `resolve_properties()` 钩子
让一个 `pipeline.yaml` 支持任意目标分辨率（派生 `target_video_*`），由 family 内部实现，不改主干（§6.2）。

### 13.5 其他
C API `ov_genai_add_extension`、`type[ov.Op]` 重载、`SPI_v(N-1)` 双握手、PyTorch/DLPack 桥——均与 FlashVSR 无关，推迟。

---

## 14. 执行计划

### 14.1 分支与 PR

| PR | 分支（均从 genai master 新建） | 内容 |
|---|---|---|
| PR0 宿主层 | `xp/genai_extension_host` | §4 全部 + `mock_extension` 夹具 + 宿主测试 + Python 绑定。**不含 `src/extension/` 本体**；可独立评审，也是 arch 的「基线 B」 |
| PR1 扩展框架 | `xp/genai_extension_framework` | `src/extension/` 骨架、engine、provider、`demo_scale_add`、modeling SDK、检查脚本 |
| PR2 FlashVSR | `xp/genai_extension_flashvsr` | FlashVSR family、转换器、sample、验收 |

> PR1 依赖 PR0；PR2 依赖 PR1。三个分支线性叠加（对称 OV 的两个 PR，另加宿主层）。

### 14.2 Phase 与 Gate

> 通用规则：每个 Phase 贴出 Gate 输出、单独 commit；没有 GPU 的环境写「未验证」；mx 来源记录在 `docs/source_ledger.md`（mx commit `21c47776`，文件映射与有意差异）。

| Phase | 内容 | Gate |
|---|---|---|
| **P0** 基线与探针 | ① 跑通 `../mx_samples_flashvsr.sh`，记录输出视频/耗时/峰值显存/cache 命中；② 在 OV install 上构建 genai master，记录 `libopenvino_genai.so` 的 `nm -D` / `readelf -d`（G2 基线）；③ **探针 A**：在 `singleton_core()` 上先创建 GPU 插件再 `add_extension(runtime_extension)`，验证 `ve1` 的 `read_model` 与 GPU provider 绑定是否生效（OV epoch 懒绑定）；④ **探针 B**：`std::function<StreamingStatus(const AnyMap&)>` 经 `ov::Any` 在 `RTLD_LOCAL` 的 so 里 `as<>()` 是否成功；⑤ `closure.py` 对「扁平化后」的 FlashVSR 做精确闭包；⑥ tiny IR 来源；⑦ 确认 `OpenVINODeveloperPackage_DIR` | 基线、探针结论与清单已记录；探针 A/B 失败则触发 §15 的退路 |
| **P1** 宿主 API 与 SPI | `generic_pipeline.hpp`、`extension_spi.hpp`、`extensions.hpp` 追加、`extension_host/` 空实现可编译 | 白名单检查通过；G2 符号差集符合预期 |
| **P2** 宿主实现 | `ExtensionRegistry`（双通道、握手、回滚、冲突）、`canonical_value`、`generic_adapter`、`GenericPipeline` | `tests/host` 用 `mock_extension` 全绿（含 ASAN/TSAN） |
| **P3** Python 绑定 | `py_generic_pipeline.cpp`、`__init__.py`、`.pyi` | `tests/python`（mock）通过；现有 Python 测试抽样不变（H-G4） |
| **P3b** `genai-cli` 与 SPI 1.1 | SPI `ModelExporter` 能力、宿主 `export_model_with_extensions`（+ Python 绑定）、白名单 #6–#8（§5.4）：`--extension`、认领检查、原子替换输出；宿主 gtest（`mock_exporter`）与 Python 测试 | 不带 `--extension` 时 `genai-cli export` 行为不变（现有 CLI 测试通过）；重复 `model_type` 被拒绝并回滚；H-G1 通过 |
| **— PR0 —** | P1–P3b | |
| **P4** 扩展骨架与 engine | `src/extension/` 目录、CMake（双模式）、检查脚本；迁移裁剪 engine（v2 E1–E8，另加 `core` 改为 `IHostServices::core()`、审计 `set_property`）；`modules/common`；`Registry`；`entry/`（握手入口 + provider + `PipelineRunner`） | `tests/engine` 通过；`nm -D` 仅 `ov_genai_query_extension`；`NEEDED` 满足 G4；用 `GenericPipeline` 经 `demo_scale_add`（CPU 模块）跑通 |
| **P5** modeling SDK 与转换框架 | `openvino_genai_modeling`；`src/convert/core`（exporter 注册表、`ExportPlan`；无 CLI） | 单测通过；`plan()` 校验非法组合且不读权重 |
| **P6** GA7/GA8 演练 | `demo_scale_add` family + 新 task 演练 + OV extension 缺失的报错路径 | GA5、GA7、GA8 通过 |
| **— PR1 —** | P4–P6 | |
| **P7** FlashVSR runtime | `families/flashvsr/{modules,runtime}`（扁平化）、运行时 modeling 子集、`register_flashvsr`、`pipeline_templates/` | CPU 白盒全过；`check_family_isolation` 通过 |
| **P8** 转换（`ModelExporter::export_model`） | 把 SPI 的 `export_command` 改为 `export_model`（宿主函数 `export_model_with_extensions`、Python 胶水去掉 subprocess）；`src/convert/{core,loaders}/`（自 mx `ovmx_model_convert`、safetensors/受限 torch pickle 加载器迁移）；`families/flashvsr/convert/`（exporter、三个构图函数、权重装载、写 `pipeline*.yaml`、tiny IR 生成）；`ve1_ops.hpp`（`create_op` 包装）；`GENAI_EXT_WITH_CONVERTER` | tiny IR 含 `version="ve1"`；显式加载 OV 扩展后 `read_model` 成功；恶意 pickle 被拒（G16）；与 mx 同一 checkpoint 的 IR 结构一致；`tests/python/test_genai_cli_export.py` 用真实转换通过；GA9（有 GPU 时）|
| **P8b** 权重压缩（§5.5） | 报告里的逐 IR `compression`；扩展侧策略解析；`genai-cli` Python 执行器（`ov.Core` + `add_extension` + `WeightCompressionConfig.compress` + 覆盖保存）；探针 C | 探针 C 通过（否则策略声明不可压缩）；策略单测、执行器假报告测试；GA10 |
| **P9** samples 与端到端 | `generic_pipeline_sample`（C++）、`generic_pipeline.py`、`run_flashvsr.sh`、YAML 一致性脚本 | tiny IR 端到端（GPU）通过 |
| **P10** 验收 | GA1–GA6（真实模型） | 结果贴在 PR |
| **— PR2 —** | P7–P10 | |
| **P11** 文档与 CI | `docs/`；CI：CPU（阻断）、GPU（不阻断）、H-G1/H-G2（阻断）；skill 草稿；`source_ledger.md` 定稿 | |

---

## 15. 风险登记

| 风险 | 缓解 |
|---|---|
| **主干改动被视为「影响老代码」** | 改动白名单化（§4.6）、全部为新增、脚本可核对；`utils.cpp` 不动；宿主层独立目录 + `AGENTS.md`；PR0 独立评审 |
| **`singleton_core()` 是进程级共享，扩展 `set_property` 会污染其他管线** | G10：禁止；`cache_dir` 等走 per-compile 属性；P4 审计 + grep 门禁 |
| 流式回调不被 arch 接受 | 退路：`generate()` 返回整段视频（无流式）。这会损失 4K/长视频的内存特性，需要你和 arch 明确取舍（§1.3-①） |
| 探针 B 失败（`std::function` 经 `ov::Any` 跨 so 的 `as<>`） | 退路：回调包成 `std::shared_ptr<GenericStreamerBase>`（宿主定义的虚基类，类型在宿主 DSO 内、`visibility default`），或走 C 函数指针 + `void* user_data` |
| 探针 A 失败（GPU 插件已创建后再加载 OV 扩展，`ve1` 的 provider 未绑定） | 退路：文档要求「先 `add_extension` 再做任何 GPU 推理」，并在 `GenericPipeline` 构造时检测并报错 |
| 「扁平化」漏带/误改基类的通用行为 | G7 + GA2 PSNR + 迁移保留 mx 单测 + `source_ledger.md` |
| ve1 构图属性名与 OV extension 不一致 | `ve1_ops.hpp` 集中封装 + 构图→序列化→`read_model` 往返单测；以 OV `docs/ops/*.md` 为准 |
| `get_packed_cache_last_dim` 双份漂移 | 已消除：运行时与转换同在扩展 so，同一份定义（§5.4） |
| 工具链 / SONAME：扩展必须与宿主同构建 | README + 握手报错；release 分支模型沿用 OV v5 §5.3 |
| `std::string`/`filesystem::path`/`AnyMap` 在 SPI 上跨 DSO | `toolchain_abi_flags` 逐位校验；Windows 要求统一动态 CRT（写入 `abi_tag` 校验项）；P0 记录 Windows 暂不验证 |
| CI 没有 GPU | GPU 测试无 GPU 时 skip 且显式列出；Gate 写「未验证」 |
| mx 与 genai extension 两份 FlashVSR 漂移 | `source_ledger.md`；稳定后 mx 改为消费（§16-6） |
| `extensions()` 属性与新函数暂时并存两条路径 | 文档说明；路径一的 PR 统一（§13.1） |
| `genai-cli` 改动被视为影响现有导出 | 只在内置表未命中时才加载插件；未装插件行为不变（P3b Gate）；重名沿用现有重复注册报错；退路见 §5.4 |
| 转换与 `genai-cli` 所用 `openvino` ABI 不一致 | 已消除：转换在同一进程里，ABI 由 `add_extension` 握手校验；OV 扩展与 GenAI 扩展版本不匹配由各自握手拒绝 |
| 推理 so 里带有原始 checkpoint 解析器和转换代码 | G16：受限 pickle 解析器（不构造任意对象）、仅 `ModelExporter` 可达、有 dev 头文件才编译；将来可拆成独立转换库（§13.3 ④） |
| 转换是长时间阻塞的同步调用，Python 里 Ctrl-C 无响应 | 转换期间把 SIGINT 设回默认；`<out>.tmp` 在下次运行开头清理 |
| 转换峰值内存（权重约 5.7 GB） | 子模型逐个构建、保存、释放（沿用 mx 的 `SubModelSpec`）；与 mx 比较峰值作为验收项（GA9） |
| `posi_prompt.pth` 不在 HF 仓库，用户不知道怎么提供 | 当前只支持本地原始 torch 目录（`posi_prompt.pth` 放在目录里或上一级/`prompt_tensor/`）；Hub id 报错说明；转换器缺失时的报错写明搜索位置 |
| mx 的 `my_cvt_ir.sh` 与源码 CLI 不一致 | 迁移以 `cli_options.cpp` / `flashvsr_exporter.cpp` 为准；在 `source_ledger.md` 记录脚本中已失效的 flag |

---

## 16. 需要你确认的事项

1. 🔴 **宿主层放进主干**（`extension_host/` + 5 处宿主白名单改动，另有 `genai-cli` 3 处，§4.6）。这是对 v2 G1 的放宽，由 arch v5.1 驱动。若不接受，只剩 v2 方案（应用需 include/链接扩展头）。
2. 🔴 **只做路径二（`GenericPipeline`），推迟路径一（`RouteResolver`）**（§13.1）。
3. 🔴 **向 arch 提出 3 个缺口**（§1.3）：流式回调、`probe()` 任务推断、`extensions()` 共底的时机。其中 ① 影响 FlashVSR 的核心能力，建议尽快对齐。
4. 🔴 **取消** v2 的公共 SDK（`Pipeline`、`FlashVSRPipeline`、安装头、`py_openvino_genai_extension`、独立 wheel）（§1.2）。
5. 🔴 **OV 扩展路径解析（v2 §7）删除**，统一用户显式 `add_extension`（两库两次）。
6. 🔴 `pipeline.yaml` 随 IR bundle 由转换器写出；mx 的 YAML 做三处机械变换（§5.2）；属性覆盖用 `pipeline_config` + `<module>.<param>`（§6.2），不做表达式。
7. 🔴 **三个 PR**（宿主 / 框架 / FlashVSR）与分支名 `xp/genai_extension_host`、`xp/genai_extension_framework`、`xp/genai_extension_flashvsr`。
8. 🔴 mx 与 genai extension 的长期关系：稳定后 mx 的 FlashVSR 是否改为消费 genai extension。
9. 🔴 **转换是扩展 so 里的函数，不是独立 app，经 `genai-cli export --extension` 在进程内调用**（§5.4）：SPI 升到 1.1（新增可选能力 `ModelExporter::export_model`）、宿主新增第 3 个公共符号 `export_model_with_extensions`（需与 arch 对齐，arch G2）、`genai-cli` 3 处白名单改动（§4.6 #6–#8，owner 评审）、新增 G16（受限解析器、转换入口唯一）。权重压缩按 §5.5（策略在扩展、NNCF 调用在 genai-cli Python，默认不压缩）；数据感知压缩与「转换库拆分」推迟（§13.3）。
10. 🟡 task 名：`video_super_resolution`（FlashVSR）；`model_type: flashvsr` 继续作为 engine 内部派发键。

---

## 附录 A：v2 → v3 变更对照

| 主题 | v2 | v3 |
|---|---|---|
| 主干改动 | 0（仅 `src/CMakeLists.txt` 2 行） | 5 处宿主白名单改动 + `genai-cli` 3 处 + 新增 `extension_host/`（只增不改） |
| 应用链接 | 扩展头 + `libopenvino_genai_extension.so` | 仅 `openvino::genai` |
| 加载 | 构造 `Pipeline` 时由扩展解析 OV 扩展路径（三级） | 用户显式 `add_extension` ×2，无隐式查找 |
| 宿主↔扩展边界 | 无（编译期同树） | `extern "C"` 握手 + 纯虚 SPI + canonical 值集 |
| 公共 API | `Pipeline`、`FlashVSRPipeline`、`Registry`、`IBaseModule` | `add_extension`、`GenericPipeline`（+ SPI 头） |
| Python | 独立 pybind 模块 + wheel | 绑定进 `py_openvino_genai` |
| YAML | 外部文件，含 `model_path` 等 | 模型目录内 `pipeline.yaml` + `task:`，禁止库路径 |
| 任务路由 | 无 | `probe()` + 恰好 1 命中 |
| 流式输出 | 公共 `VideoStreamerBase` | `GenericStreamerCallback`（canonical 回调） |
| Core | 每个 `Pipeline` 自建 | 宿主 `singleton_core()`（G10 禁止 `set_property`） |
| 测试 | engine/family/e2e | 另加宿主测试 + `mock_extension` 夹具，仍全在 `src/extension/tests/` |
| PR | 2 个 | 3 个 |

## 附录 B：arch v5.1 的未采纳 / 推迟项一览

| 条目 | 状态 | 原因 |
|---|---|---|
| 路径一 `RouteResolver`、`RouteReentrancyGuard`、`Extension*Adapter`（16 类） | 推迟 | 影响老代码；FlashVSR 不需要 |
| `PipelineProvider` 能力实现、CB `inputs_embeds`、KV/State、`RemoteContext` 服务 | 推迟（预留 id） | 同上 |
| `ov::genai::extensions` 属性共底 | 推迟到路径一 PR | 不动老代码 |
| `declared_model_ids` 冲突校验 | 推迟 | 无既有模型被接管 |
| C API `ov_genai_add_extension` | 推迟 | 无消费者 |
| `SPI_v(N-1)` 双握手 | 推迟 | 同源构建 + release 分支 backport |
| 数据感知压缩（校准数据集、AWQ、GPTQ） | 推迟 | `ve1` 的 GPU-only 算子没有 CPU `evaluate()`（数据无关压缩已纳入，§5.5） |
| `type[ov.Op]` 的 Python `add_extension` 重载 | 推迟 | 无用例 |

## 附录 C：SPI 完整草案与扩展入口示例

```cpp
// src/extension/src/entry/extension_entry.cpp（示意）
#include "openvino/genai/extension/extension_spi.hpp"
#include "openvino/core/extension_abi.h"          // 仅用 ov_runtime_extension_current_toolchain_flags()

namespace {
class GenAIExtensionModule final : public ov::genai::spi::IExtensionModule {
public:
    explicit GenAIExtensionModule(ov::genai::spi::IHostServices* host)
        : m_provider(std::make_unique<ComposablePipelineProvider>(host, make_default_registry())) {}
    const char* name() const noexcept override { return "openvino_genai_extension"; }
    void* query_capability(ov::genai::spi::CapabilityId id) noexcept override {
        return id == ov::genai::spi::CapabilityId::GenericPipelineProvider ? m_provider.get() : nullptr;
    }
private:
    std::unique_ptr<ComposablePipelineProvider> m_provider;   // declared_tasks = families.yaml 中各 family 的 tasks 之并集
};
}  // namespace

extern "C" OV_GENAI_EXTENSION_EXPORT
int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host, OvGenaiExtensionManifest* out) noexcept {
    if (!host || !out || host->struct_size < sizeof(OvGenaiExtensionHostInfo)) return OV_GENAI_EXT_ERR_BAD_ARGS;
    out->struct_size = sizeof(OvGenaiExtensionManifest);
    out->spi_major = OV_GENAI_EXTENSION_SPI_MAJOR;
    out->spi_minor = OV_GENAI_EXTENSION_SPI_MINOR;
    out->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    out->name = "openvino_genai_extension";
    out->version = OV_GENAI_EXT_VERSION_STR;
    try {                                                     // noexcept 入口：内部异常转为状态码
        out->module = new GenAIExtensionModule(host->services);
    } catch (...) { return OV_GENAI_EXT_ERR_INTERNAL; }
    out->destroy = [](ov::genai::spi::IExtensionModule* m) { delete m; };
    return OV_GENAI_EXT_OK;
}
```

`ComposablePipelineProvider::probe(models_path, requested_task)`：读取 `models_path/pipeline.yaml`（或属性指定的变体）的顶层 `task`；属于 `families.yaml` 声明的 task 集合且（若 `requested_task` 非空）相等则返回该 task，否则返回空串。**不构造任何 `ov::Model`、不创建设备资源**。

`create_runner`：解析 YAML（`root_path = models_path`）→ 替换 `${device}` → 应用 `<module>.<param>` 覆盖 → 检查 family 的 `requires_ov_runtime_extension` → 构造 `PipelineRunner`（持有 engine 与 `host->core()` 引用）。
