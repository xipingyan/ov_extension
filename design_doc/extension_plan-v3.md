<!-- Copyright (C) 2026 Intel Corporation -->

# Extension 实施计划 v3

> **文档定位**: 可无歧义执行的实施计划。设计见 `extension_design_v2.md`（runtime）与 `genai_extension_design_v1.md`（genai）。
> **与 v2 的关系**: v3 是 v2 的**线性重写**。v2 把多轮对抗式复核的结论以"第 N 轮 FIX"形式内联累积，决策可达性差；v3 每条决策只出现一次（终裁形态 + 一句理由），命令与门禁保持可复制执行。**v2/v1 冻结不再修改。**
> **目标读者**: 执行 agent / 人类实施者。每步给出确切路径、CMake 锚点行、验证命令、退出条件。
> **状态**: 决策已锁定（§1）。任何 Phase 中发现与 §1/§2 冲突的事实 → **停止执行，回报**，禁止自行决定。

## 0. 如何读这份计划

1. 先读 §1 决策锁定表 —— 所有实施细节都由这 23 条推导，不得偏离；表末 `> 读法` 说明编号引用方式。
2. 再读 §2 上下文锚点 —— 记录三个仓库（`openvino.pipeline.mx` / `fork_genai` / `fork_ov`）的关键路径与行号；实施时必须按锚点定位，不允许"大概在某处加一行"。
3. 按 Phase 顺序执行。**每个 Phase 有独立 Gate，未过不得进入下一 Phase**；Gate 命令一律可复制粘贴，输出需与阈值比对。
4. 附录是执行期照抄清单（源文件白名单、测试白名单、CI YAML 骨架、P1/P2 残项、风险登记）；正文与附录冲突以正文为准，并回报附录过期。
5. 发现与 §1/§2 冲突的事实 → 停，回报；**禁止**在 Phase 内临时改变迁移集合、命名空间归属或门禁阈值。

## 1. 决策锁定表（LOCKED）

| # | 议题 | 决策 | 不可推导的约束 |
|---|---|---|---|
| D1 | 源基线 | **以 `fork_ov:experimental_path_ov_rt` / `fork_genai:experimental_path_genai` 为基线重构**，再从 `openvino.pipeline.mx` master 补全缺失子系统 | 禁止从 pipeline.mx 重新移植已完成部分；已被修复的 GPU / CM 构建缺陷不得回退 |
| D2 | pipeline 移植边界 | **engine + facade + utils + 模块框架 + FlashVSR 白名单模块**（`loaders/` 整目录不迁，见 D18） | 不迁 `adapters/`、`backend_genai_pkg/`、`genai_compatible` 测试；不迁其它 11 个模型家族；不迁 `loaders/`、`safetensors_utils/`、`modeling/{loaders,provider}/` |
| D3 | Runtime extension 接口深度 | **最小可用（design_v2 §2.2 路径 A）**：算子实现进 `libopenvino.so`，genai_extension 只链 `openvino::runtime` | **不实现** `ov::op::internal::create_op` 网关、目录自动发现、`KernelProviderExtension`、`IGpuKernelRegistry`、`PassExtension` |
| D4 | genai extension 构建形态 | **两段式**：段一用 `openvino_genai_obj` 合并；段二切为独立 `SHARED` + SPI | 段二必须保持段一全部测试与 E2E 绿 |
| D5 | 目标分支 | `fork_genai:extension_path_genai`、`fork_ov:extension_path_ov_rt`（从各自 master 新建） | 旧 `src/**/experimental/` 在 Phase 7 用**单个 commit** 删除 |
| D6 | data.mx submodule | submodule 路径改至 **`src/cpp/src/extension/tests/test_models`**（避开 genai 已有 `tests/data/`） | `.gitmodules` 的 `[submodule "..."]` 名称同步改为新路径；无第二个 `data.mx` 挂载点 |
| D7 | CI | **两个 workflow**：CPU-only（ubuntu-24.04 + windows-2022）、Intel GPU（self-hosted `group: Intel-GPU` / `labels: [self-hosted, igpu, Linux]`） | GPU workflow 在 runner 未就绪时**不得阻塞 PR**（`workflow_dispatch` + 非 required check） |
| D8 | hidden symbols | **不新建 genai dev_api**；extension 使用自己的 obj 库 `openvino_genai_extension_obj`，跨库只调 `openvino/genai/**` 公共头 | **禁止** `target_link_libraries(... openvino_genai_obj)`：会把全部 host `.o` 复制进 extension，产生双份 singleton/static，并丢失 host 的传递链接依赖。段一删除 `genai_hidden_symbols_shim.cpp` |
| D9 | modeling 测试 | 迁 **ops / layers / weights / provider / utils** 的通用测试（`loaders/` 测试随该目录不迁）；**不迁**其它模型（qwen3*, minicpmo*, diffusion_gemma, minimax_h3）测试 | 精确文件清单见附录 B；`provider/` 生产代码不迁（D2）但测试目录按附录 B 口径处理 |
| D10 | engine / genai_compatible | **engine 测试全迁**（排除 3 个资产依赖测试 + 5 个依赖未迁代码的测试）；**genai_compatible 不迁**；`pipeline.yaml` 路由测试放 **host 侧 `tests/cpp/`** | 路由测试**不得**放在 extension 测试目录；`fake_provider.cpp` 是 SHARED 变体，不得编译进 exe |
| D11 | yaml-cpp | 新增 submodule `thirdparty/yaml-cpp`（0.8.0 tag）+ `third-party-programs.txt` 条目 | 移除 `FetchContent`；禁止 configure 期联网 |
| D12 | check_architecture | 只扫 extension 目录，作为独立 CI step；**`check_genai_types_sync.py` 不迁**（它只校验 `compat/` shadow 头 + facade decl 签名，均在 D2 排除集内） | 脚本规则改为 extension 内方向红线，不得对 upstream 全仓生效。**facade 禁令判据 = include 路径位于 extension 自己的 facade 层**（`(?:openvino/genai/)?(?:pipeline/)?facade/…`），**不是**"目标头声明了 facade 类"——否则 `openvino/genai/llm_pipeline.hpp:118` 声明 `LLMPipeline` 会被误杀 |
| D13 | modules | **白名单 6 项 + 注册表门禁**（见附录 A） | 注册表集合必须严格等于白名单，由脚本校验 |
| D14 | dev_api | 接受"本次不新建"；extension 只依赖 `openvino/genai/**` 公共头 + `openvino::genai` / `openvino::runtime` 链接 | **不再需要临时耦合**：extension 子集不使用那 4 个 hidden `utils` 符号（仅 out-of-scope 的 `autoencoder_kl.cpp` 使用） |
| D15 | FlashVSR 测试数据 | **不迁任何依赖 `ovmx_modeling_harness/examples/flashvsr_data` 的测试**（9 个）；只迁 6 个不依赖它的 FlashVSR modeling 测试 | A4 口径改为"**迁入的** FlashVSR 测试 skip==0"；未迁测试在 `doc/migration-notes.md` 显式登记 + 追踪 issue |
| D16 | dev/master 选源规则 | **engine / utils / facade 取 pipeline.mx master**（`loaders` 不迁）；**modules / FlashVSR modeling 取 `fork_genai:experimental_path_genai`** | 执行前必须产出 per-file 选源表，逐文件标注来源；冲突项单独列出并回报。`modeling/{core,ops,weights,utils,layers}` 与 dev 的 38 个同名文件逐文件比对结论为 **0 个 DEV-NEWER，一律取 master** |
| D17 | 公共头/命名空间 | **采用 master 内部 include 约定**：内部头相对 src root（`engine/core/…`），`openvino/genai/` 只给 **22 个公共头** = (master `include/pipeline` 20 − 1 迁出) + 3 dev；命名空间统一 `ov::genai::pipeline`（方案 A），`extension.map` 不含 `ov::pipeline` 行 | 22 个公共头逐个列名以附录 B.4a 为唯一计数出处（`18`/`21` 是旧版漏算值）；`genai_streamer_types.hpp` 迁到 `src/engine/utils/`，只把 6 个上游不存在的名字移入嵌套 `namespace genai::pipeline {`，`StreamerVariant` 留在 `ov::genai` 且与上游 `llm_pipeline.hpp:27` 同形 |
| D18 | `hf_bpe_tokenizer_builder` | **不迁** `utils/hf_bpe_tokenizer_builder.{cpp,hpp}` | 理由：`$SRC` 内唯一引用者是 `utils/genai_safetensors_compat.cpp:5,197`（该文件已随 loaders 组撤销），迁移集合内 0 引用；FlashVSR 的 `modeling/models/flashvsr/**` 对 `tokeniz` 命中 0；文件唯一导出 `convert_hf_bpe_tokenizer_to_ov()`（`:674`）是 HF-json→OV-IR 转换器，运行时不做 encode/decode。约束：`utils/` 落盘 **11 文件 / 5 个 `.cpp`**（算式：18 − 4〔`genai_safetensors_compat` + `model_ir_resolver`〕− 1〔`genai_hidden_symbols_shim`〕− 2〔`hf_bpe_tokenizer_builder`〕= 11；`.cpp` 9 − 4 = 5）。未来若需 HF-json→IR，用 Python `openvino_tokenizers` 转换器或预置 IR，**不得**带回本文件（它还缺 NFC `CharsMapNormalization`，见源文件 `:575-590`） |
| D19 | genai 公共 API | **`ov::genai` 不新增任何公共 API**。extension 自建入口 `ov_genai_query_extension`（返回 factory 指针），调用方显式使用 | host 侧 `pipeline.yaml` 转向**完全发生在 `libopenvino_genai` 的 `.cpp` 层**：在 `LLMPipeline` ctor body 内、`utils::read_model()` 之前探测 `pipeline.yaml`（`utils.cpp:497` 否则会抛 "Could not find a model in the directory"），dlopen extension 后把实现 `LLMPipelineImplBase`（`src/cpp/src/llm/pipeline_base.hpp:14`，纯虚 + 虚析构 `:75`）的 adapter 存进现有私有成员 `m_pimpl`（`llm_pipeline.hpp:358`）。约束：**零公共头改动**；adapter 必须做 `ov::AnyMap` ↔ `DecodedResults` 翻译（extension facade 的 `generate` 返回 `AnyMap`，`LLMPipelineImplBase::generate` 返回 `DecodedResults`），该 shim **有损**（多模态 I/O），且是全仓唯一承载此不兼容性的地方 |
| D20 | 路由测试归属 | 路由测试仍在 **host 侧 `tests/cpp/`** | 理由：转向逻辑是 host 内部实现，被测对象是 host 的探测 + 切换，入口是**既有公共** `LLMPipeline` ctor（不是任何新函数）。Gate 6 第 4 项 `*ExtensionRouting*` 测的就是这条路径 |
| D21 | 符号闭包门禁基准 | `extension.map` / 符号闭包门禁的比对基准 = **`ov::genai::pipeline::*` 前缀集合** | `ov::genai::StreamerVariant` 不在其中（在 `ov::genai` 顶层，由 host 已导出的上游 typeinfo 提供）。mangled 子串分别是 `N2ov5genai8pipeline…` 与 `N2ov5genai15StreamerVariantE`，两者互斥 |
| D22 | 分支命名 | 目标分支 `extension_path_ov_rt`（fork_ov）/ `extension_path_genai`（fork_genai），从各自 master 新建 | 旧 `src/**/experimental/` 在 Phase 7 用**单个 commit** 删除；残留引用须非 0 即停 |
| D23 | 相对 v2 的范围削减 | 两处削减，需在 PR 描述中单列 | (a) 不新增 genai 公共 API（D19）；(b) 不迁 `hf_bpe_tokenizer_builder`（D18）。两者都缩小了 Phase 6 与 Phase 3 的面积 |

> **读法**: 表格编号 D1–D23 连续无空号，正文与附录一律以 `D<n>` 引用（如"按 D13 的白名单"），不再使用任何轮次标签。D18/D19/D20/D21/D22/D23 为 v3 相对 v2 新补或重编号后的终裁条目；D6 原文重复的另一条已并入 D6，不单独占号。

### 1.1 明确不做的事（Non-Goals）

- 不做跨 Release 分靶构建（design_v2 §6 的 CPack `runtime_extension` 组件）。
- 不做 `OV_RUNTIME_EXTENSIONS_DIR` / `openvino_extensions/` 自动发现。
- 不做 PyTorch/DLPack 混合执行、`torch_bridge`。
- 不做 GGUF / GVCF。
- 不做 Python 绑定迁移（`src/python` 全部不迁）。
- 不重构 upstream genai / openvino 既有代码（只做必要的最小插入；D19 的插入限 `.cpp` 层）。
- 不移植 `data.mx` 之外的测试资产；不新增真实权重到仓库。
- 不迁依赖 `ovmx_modeling_harness` 的测试（D15）。

### 1.2 计数口径（执行期唯一出处）

| 项 | 值 | 出处 |
|---|---|---|
| pipeline 源文件迁移集合 | **96** | 附录 A（allowlist 目录枚举 − denylist） |
| 公共头 | **22** = (20 − 1 迁出) + 3 dev | 附录 B.4a |
| FlashVSR modeling 生产文件 | **26**（`models/flashvsr/**`） | D16 / 附录 A |
| dev↔master 同名冲突文件 | **38**（0 个 DEV-NEWER） | D16 per-file 选源表 |
| `utils/` 落盘文件 | **11**（`.cpp` 5） | D18 |
| 命名空间改写实测分布 | **13** 处 `"engine/…"` 保持 / **7** 处 `"pipeline/…"`（6 TU + shim）改公共头 | D17 |
| `safetensors_utils/` + `loaders/` | **0**（整组不迁） | D2 / D18 关联 R15 |
| 实测含 `ov::pipeline` 的文件（master / dev） | **331** / **131** | 附录 D P2-3；"548" 为旧误值 |

### 1.3 决策 → Phase 归属（执行期交叉核对用）

> 本表只回答"这条决策在哪一 Phase 落地/被 Gate 验证"，不重复决策内容。一 Phase 可含多条；一条决策可跨两 Phase（落地 + 验证）。

| Phase | 承载决策 | 该 Phase 的 Gate 主要证明什么 |
|---|---|---|
| Phase 0 基线 | D1, D5, D22 | 三个仓库工作树干净、目标分支已从 master 新建、基线 manifest 已产出 |
| Phase 1 fork_ov extension | D3, D5 | 算子进 `libopenvino.so` 且只依赖 `openvino::runtime`；无 `create_op` 网关残留 |
| Phase 2 fork_genai 骨架 | D4, D8, D11, D14 | obj 库形态成立、yaml-cpp 走 submodule、无 hidden dev_api 依赖 |
| Phase 3 搬迁（engine / modeling / facade / utils） | D1, D2, D16, D17, D18 | 96 文件集合 = 附录 A、22 公共头 = 附录 B.4a、`utils/` = 11 文件 / 5 `.cpp`、38 同名文件 0 DEV-NEWER |
| Phase 4 测试迁移 | D6, D9, D10, D15 | 迁入测试 skip 基线、FlashVSR 迁入集 skip==0、engine 排除集精确 |
| Phase 5 门禁 / CI | D7, D11, D12 | 两 workflow 生效、check_architecture 只扫 extension、yaml-cpp 无联网 configure |
| Phase 6 独立库 + SPI + 路由 | D4, D8, D19, D20, D21, D23 | `ldd libopenvino_genai.so \| grep -c genai_extension == 0`、`*ExtensionRouting*` 绿、符号集合 == `extension.map` |
| Phase 7 文档 / 清理 | D5, D22, D23 | `src/**/experimental/` 单 commit 删除、残留引用 0、PR 描述含 D23 两项削减 |

### 1.4 已解决的 v2 内部矛盾（执行期不得重新引入）

> 这些是 v2 内两处表述互斥、v3 已单点裁决的地方。若执行中发现任何一处被"重新表述"回旧形态，按本表裁决，不要另立新做法。

1. **data.mx 挂了两次（`D6` 与 `D18` 同义）**。v2 中 `D18` 的"决策"列写"同 D6"，在表格里形成一个指向别的行的空壳行，读者无法判断"到底几个挂载点"。**裁决**：只保留一条（v3 `D6`），路径唯一为 `src/cpp/src/extension/tests/test_models`；`.gitmodules` 名称随路径改。**不设**第二个挂载点，也不存在"顶层 `data.mx` + extension 副本"两处并存。
2. **`safetensors_utils/` 的三种说法互斥**。v2 的 `D2` 写"不迁 `safetensors_utils/`"，P1-16 一度写"统一放顶层 `src/safetensors_utils/`"，R15 又写"整组不迁"。**裁决**：**整组不迁，两边都不落盘**（`openvino.pipeline.mx` 树与目标 extension 树皆无该目录）；连带 `utils/genai_safetensors_compat.{hpp,cpp}`、`utils/model_ir_resolver.{hpp,cpp}` 一并撤销，`utils/` 由 18 收敛到 11（D18）。未来迁回的前置条件（把 `gguf_utils/rtn_quantize.hpp` + `modeling/models/qwen3/` 一起带回并重裁 R9）写在附录 D，不在此展开。
3. **`weight_name_mapper` 的落点被反转两次**。v2 先在 A′.4 保留 master 顶层副本，后又随 `loaders/` 整组撤销。**裁决**：**不落盘**；`modeling/weights/` 只保留不依赖它的一般权重逻辑，任何对 `loaders/` / `WeightNameMapper` 的引用都视为越界。
4. **`modeling/provider/` 既"不迁"又"要有缓存"**。v2 的 `D2` 排除 `modeling/provider/`，而 `provider_module_cache.cpp` 被误判可排除会导致 link error。**裁决**：**`provider_module_cache.cpp` 必须在迁移集合内**（`engine/registry/provider_host.cpp:119` 用 `ProviderModuleCache::instance()`，`engine/core/pipeline_runtime_context.cpp:86-92` 与 `pipeline_impl.cpp` 又拉起 `provider_host`）；真正必须排除的只有 `modeling_provider_bridge.cpp`（它 include `modeling/provider/{model_family_provider,provider_abi,sdk_fingerprint}.hpp`）。缺的导出符号由最小 stub `src/engine/backend/modeling_provider_bridge_stub.cpp` 提供：只实现 `ov::pipeline::ProviderModuleLoadResult load_modeling_provider_module(const std::filesystem::path&)`，返回 `rejection` 非空结果、**不抛异常**；`make_modeling_build_payload()`（`engine/registry/model_provider.hpp:116`）声明无定义是可链接的合法形态，**stub 不实现它**。门禁：`provider_module_cache.cpp == 1` 且 `..._stub.cpp == 1`。
5. **命名空间归属与 `StreamerVariant` 的类型可见性**。v2 中"整块 `namespace genai` 搬走"与"`ov::genai::StreamerVariant` 必须存在"互斥。**裁决（D17）**：`genai_streamer_types.hpp` 保留 master 版并迁到 `src/engine/utils/`；只把 6 个上游不存在的名字移入嵌套 `namespace genai::pipeline {`，`StreamerVariant` 留在 `ov::genai` 并与上游 `llm_pipeline.hpp:27` 逐元素同形；撞车由"`port_type_check.cpp` 只 include 上游头"解决，不靠搬命名空间（D21 的 mangled 子串互斥即由此保证）。
6. **路由到底是不是"既有设施"**。v2 正文多处把 `ExtensionManager` / `create_pipeline_factory()` / `Pipeline::from_config` 当既有代码读。**裁决（D19/D20）**：`ov::genai::Pipeline` 类**不存在**；`ExtensionManager`、`create_pipeline_factory()` 在 fork_genai 的**任何**分支都不存在，**全部是本计划要新建的代码**；且 v3 **连新建 genai 公共 API 都不做** —— 入口改为 `ov_genai_query_extension`，转向发生在 `libopenvino_genai` 的 `.cpp` 层（D19）。任何"插进去就能跑"的代码片段都必须标注"依赖 D19 的 ctor 探测 + adapter 新建"。
7. **`extensions.hpp` 被当成 pipeline 工厂**。**裁决**：`openvino/genai/extensions.hpp` 的 `ov::genai::extensions(vector<path>)` 只把 **runtime 算子扩展**塞进 `ov::Core`，不含任何 pipeline 工厂。它在 v3 里是**既有且可直接用**的能力（无需自造扩展加载逻辑），与 D19 的 pipeline 转向是两件事，不得混写。
8. **`ov_ops/` private 头是"条件触发"**。**裁决**：**必然触发**。计划取 master 的 `modeling/ops/`（D16），于是 `ops_moe.hpp:14`、`nn.cpp:12`、`llm.cpp:12-13`（另 `ops.cpp:10`）随之进入 extension，而它们恰是 master 相对 dev 的全部改进来源。extension 的 CMake **必须**拿到 `openvino::core::dev`，缺包时**尽早 `FATAL_ERROR`**（镜像 `src/cpp/CMakeLists.txt:714-736` 的 `TARGET` 探测），且这段探测要加在**编译这 3 个文件的 OBJECT target** 上或其可继承的 usage requirements 上，**不得**只写在最终 SHARED 库。
9. **`check_genai_types_sync.py` 的替代门禁**。v2 既说"不迁该脚本"又说"必须有类型同步门禁"。**裁决（D12）**：该脚本只校验 `compat/` shadow 头 + facade decl 签名，两者都已在 D2 排除集内，**无被校验对象**；替代门禁 = include 约定校验（D17）+ 符号集合比对（D21）。不得为"补回门禁"而把 `compat/` 或 facade decl 拉回迁移集合。
10. **facade 禁令的判据**。"目标头声明了 facade 类"会把 `openvino/genai/llm_pipeline.hpp:118`（声明 `LLMPipeline`）误杀。**裁决（D12）**：判据只看 **include 路径是否位于 extension 自己的 facade 层**（`(?:openvino/genai/)?(?:pipeline/)?facade/…`）；相对路径匹配而非 basename，避免 extension 自己的 `pipeline/pipeline.hpp` 误报 `visual_language/pipeline.hpp`。
11. **`R-E1` 的作用域**。"检查是否 include `"src/..."`"是空操作。**裁决**：R-E1 改为 — `include/**` 下只允许 include `openvino/**` 与标准库头；extension 内部头一律相对 src root。
12. **版权头口径**。v2 的 Phase 3.2 grep（要求无 SPDX）与 Phase 7.1（要求 SPDX）互斥。**裁决**：按当前 `openvino.pipeline.mx` 仓库规范 —— 新文件写 `// Copyright (C) 2026 Intel Corporation`（C++ / CMake）、`# Copyright (C) 2026 Intel Corporation`（Python）、`<!-- Copyright (C) 2026 Intel Corporation -->`（markdown），**不加** `SPDX-License-Identifier`；`thirdparty/` 下的 submodule 一律不动。
13. **`-Werror=undef` 的作用域**。**裁决**：只作用于 extension 自己的源文件（`set_source_files_properties(<extension 源> PROPERTIES COMPILE_OPTIONS "-Werror=undef")`），**不得**挂到整个 obj 库 —— 否则会波及全部 upstream 源。
14. **yaml-cpp 的链接可见性**。**裁决**：obj 库上的 `PRIVATE` 只传 usage requirements，`openvino_genai` SHARED 与测试 exe 会缺 `YAML::` 符号；因此必须同时 `target_link_libraries(openvino_genai PRIVATE $<BUILD_INTERFACE:yaml-cpp>)`，并把 yaml-cpp 的 `add_subdirectory` 包进 `if(ENABLE_OV_EXTENSION)`（D11）。
15. **符号门禁的 mangled 串**。`nm -DC \| grep genai5pipeline` 永不匹配（`-C` 已 demangle，且真串是 `5genai8pipeline`）。**裁决（D21）**：用 `nm -D` 查 mangled `5genai8pipeline`，或 `nm -DC \| grep 'ov::genai::pipeline::'`；两侧 `c++filt` 前删 `_*` 前缀。`ov::genai::StreamerVariant` 的 `N2ov5genai15StreamerVariantE` 不参与该集合。

### 1.5 决策锚点表（路径:行号，执行期定位用；不得"大概在某处"）

| 决策 | 锚点 | 用途 |
|---|---|---|
| D6 | `.gitmodules` 的 `[submodule "..."]` 名称 | 与 `src/cpp/src/extension/tests/test_models` 同步改名 |
| D8 | 段一删除 `genai_hidden_symbols_shim.cpp` | 其 4 个函数仅 out-of-scope 代码使用 |
| D12 | `scripts/check_architecture.py` + 同目录 `literal_gate_common.py` | 规则 7/8/11 的 facade 判据按 1.4-10 重写；规则 9 保留，判据 = `manifest.txt` ∪ `EXT_TEST_SOURCES` 二者其一命中 |
| D13 | `src/cpp/CMakeLists.txt` 的模块注册块 | 注册表集合 == 白名单 6 项 |
| D16 | `modeling/ops/{ops.cpp:10,ops_moe.hpp:14,nn.cpp:12,llm.cpp:12-13}` | master 版 4 个 `ov_ops/` 依赖点 |
| D17 | `include/openvino/genai/pipeline/**`（20 个文件 − `genai_streamer_types.hpp`） | 公共头唯一来源 |
| D17 | `src/engine/core/exceptions.hpp`（6 行 shim，`:6` = `#include "pipeline/engine/core/exceptions.hpp"`） | 只单独改写 shim 那一行，不整批折叠 |
| D17 | 实测分布 13 / 7 | 13 处 `"engine/…"` 不动；7 处 `"pipeline/…"`（6 TU + shim）改公共头路径 |
| D18 | `utils/genai_safetensors_compat.cpp:5,197` | 唯一引用者，已撤销 |
| D18 | `utils/hf_bpe_tokenizer_builder.cpp:674`（`convert_hf_bpe_tokenizer_to_ov`）、`:575-590`（缺 NFC `CharsMapNormalization`） | 保留理由与未来禁用理由 |
| D19 | `src/cpp/src/utils.cpp:497` | `read_model()` 的 "Could not find a model in the directory" 抛出点，探测必须在其之前 |
| D19 | `src/cpp/src/llm/pipeline_base.hpp:14`（纯虚）、`:75`（虚析构） | adapter 实现目标 |
| D19 | `src/cpp/include/openvino/genai/llm_pipeline.hpp:358`（`m_pimpl`）、`:118`（`LLMPipeline`）、`:27`（`StreamerVariant`） | 存点 / facade 类 / typeinfo 同形基准 |
| D21 | `extension.map` 的 `typeinfo*ov::genai::pipeline::*` 集合 | 与 `nm -D` 实测集合双向比对 |
| 1.4-4 | `engine/registry/provider_module_cache.cpp:505`、`engine/registry/provider_host.cpp:119`、`engine/core/pipeline_runtime_context.cpp:86-92`、`engine/backend/modeling_provider_bridge.hpp:52`、`engine/registry/model_provider.hpp:116` | 必须保留的 TU 与 stub 的签名来源 |
| 1.4-4 | `modeling_provider_bridge.cpp:336`（`make_modeling_build_payload`） | 消费者 0（`vision_graph_utils.cpp:589,740`、`audio_encoder_module.cpp:186` 均 out-of-scope） |
| 1.4-8 | `src/cpp/CMakeLists.txt:714-736` | `openvino::core::dev` 探测 + `FATAL_ERROR` 文案的镜像来源 |
| 1.4-15 | `Gate 3` 的 `nm -D` 检查、`Gate 6` 的符号集合比对 | mangled 串 `5genai8pipeline` |
| D6/D15 | `src/cpp/src/extension/tests/test_models` 缺模型时 | 记入 skip baseline（非 0），E2E 仍须 0 |

### 1.6 Gate 阈值速查（与决策一一对应）

| Gate | 通过判据 | 对应决策 |
|---|---|---|
| Gate 0 | 三仓库工作树干净；目标分支 head == 各自 master（新建即分叉） | D1, D5, D22 |
| Gate 1 | `nm -D libopenvino.so \| grep -c 'extension'` 命中预期算子；`ldd` 不含 `libopenvino_genai*` | D3 |
| Gate 2 | 段一全部既有测试绿（0 失败）；无 hidden dev_api 头被 include | D4, D8, D14 |
| Gate 3 | 迁移集合 == 96；公共头 == 22；`utils/` == 11 文件（`.cpp` 5）；38 同名文件 0 DEV-NEWER；`provider_module_cache.cpp == 1`、`..._stub.cpp == 1` | D2, D16, D17, D18, 1.4-4 |
| Gate 4 | 迁入测试 skip 数 == 基线；FlashVSR 迁入集 skip == 0；engine 排除集与附录 B.2(a)/(b) 逐项一致 | D6, D9, D10, D15 |
| Gate 5 | `check_architecture.py` PASS 且扫描根只含 extension；两 workflow 文件存在；configure 期无网络访问（`FETCHCONTENT_FULLY_DISCONNECTED=ON` 下可 configure） | D7, D11, D12 |
| Gate 6 | 11 条判据，逐条二元：① 独立库产出（导出面 == `extension.map`，`NEEDED genai == 1`）② host 不链接 extension ③ 段一单测 + E2E 全绿 ④ 路由测试经既有 `LLMPipeline` ctor ⑤ 符号闭包 ⑥ 公共头零改动 ⑦ StreamerVariant mangled 身份 ⑧ hook 落点 == 2 ⑨ OFF 零痕迹 ⑩ ABI 副本一致 ⑪ `BIND_NOW` 生效。阈值见下方 `Gate 6` 各条，此处不重复 | D4, D8, D19, D20, D21 |
| Gate 7 | `src/**/experimental/` 已单 commit 删除；全仓引用残留 0（非 0 即停）；PR 描述含 D23 (a)(b) | D5, D22, D23 |

### 1.7 执行期禁止事项（源自 §1，逐条可判）

1. 不得为"少改几行"而把 `loaders/`、`safetensors_utils/`、`modeling/provider/` 任一项拉回迁移集合（D2 / 1.4-2 / 1.4-4）。
2. 不得把 `openvino_genai_obj` 链进 extension（D8）。
3. 不得在 `ov::genai` 增加公共类 / 公共函数；`ov_genai_query_extension` 的声明位置在 extension 自己的头里（D19）。
4. 不得让 `libopenvino_genai.so` 的 link 闭包出现 extension（Gate 6-② / 1.4-6）。
5. 不得把路由测试放进 extension 测试目录（D10 / D20）。
6. 不得为规避 `ov_ops/` 而回退 `modeling/ops/` 到 dev 版本（1.4-8 / D16）。
7. 不得新增 `SPDX-License-Identifier` 行，不得改动 `thirdparty/**`（1.4-12）。
8. 不得对 `include/**` 之外的 extension 头使用 `openvino/genai/pipeline/...` 形态（D17）。

### 1.8 术语表（执行期统一用词，避免同物异名）

| 术语 | 含义 | 首次定义处 |
|---|---|---|
| extension | 本计划产出的 pipeline 扩展体：fork_ov 侧的算子实现 + fork_genai 侧的 `ov::genai::pipeline` 树 | D1–D5 |
| 段一 / 段二 | `openvino_genai_obj` 合并形态 / 独立 `SHARED` + SPI 形态 | D4 |
| SPI | 段二 extension 与 host 之间的握手接口（新建，非既有设施） | D19 / 1.4-6 |
| `ov_genai_query_extension` | extension 自建入口，返回 factory 指针；唯一对外入口 | D19 |
| adapter | 实现 `LLMPipelineImplBase` 的 host 侧 shim，做 `AnyMap` ↔ `DecodedResults` 翻译 | D19 |
| 公共头 | extension 对外暴露的 `openvino/genai/**` 头，22 个 | D17 |
| 内部头 | 相对 src root 的 extension 头（`engine/core/…`） | D17 |
| manifest | `scripts/gen_manifest.py` 生成的 `manifest.txt`（入库） | D12 |
| 白名单模块 | 附录 A 的 6 项 modules | D13 |
| 同名冲突 | dev 的 `experimental/modeling/**` 与 master `modeling/**` 的 38 个同名文件 | D16 |
| 路由 | host 侧 `LLMPipeline` ctor 探测 `pipeline.yaml` 后转向 extension（`m_pimpl` 替换） | D19 |
| skip baseline | data.mx 缺失导致的合法 skip 计数，作为后续 Gate 的比较基准 | D6 / D15 |

---

### 1.9 决策变更流程

> 决策一旦锁定，任何 Phase 内的偏差都是**缺陷**，不是**需求**。

| 情形 | 正确动作 | 禁止动作 |
|---|---|---|
| 锚点行号漂移（upstream 前进导致 `:118` 变 `:120`） | 按 `git log -S` 重新定位，记录新行号并就地更新 §1.5 | 按"大概位置"改代码 |
| 迁移集合多出 / 少掉文件 | 停止，产出该文件的三方引用核查（`$SRC` 引用者、D2 集合引用者、FlashVSR 引用者），回报 | 自行 `git add` 进集合 |
| 发现某决策在目标树不可实现 | 停止，写下不可实现的最小反例（文件:行 + 报错文本）+ 两个候选替代 + 各自面积 | 自行降级为"临时 workaround" |
| 两条决策互相冲突 | 按 §1.4 已有的裁决执行；§1.4 未覆盖则停止回报 | 自选一条"更合理"的 |
| 门禁阈值不达标 | 记录实测值 + 差异清单；差异全部属于"应迁未迁"则补齐后重跑 | 下调阈值或加 `--ignore` 旗标 |
| upstream 版本变化导致公共头数量改变 | 停止，重跑附录 B.4a 枚举；新数 != 22 则回报 | 直接改 22 这个常数 |

**回报模板**（最小充分）：

```
决策: D<n>
Phase: <n>
锚点: <path>:<line>
现象: <一句话 + 关键报错/输出 3 行内>
核查: <引用者检索结果 / 计数实测>
候选: (a) ...  面积 ...  (b) ...  面积 ...
建议: <不写"已实施">
```

### 1.10 v2→v3 决策编号映射（仅用于查阅 v2 旧文，v3 正文不再引用）

| v2 编号 | v3 编号 | 说明 |
|---|---|---|
| v2 D1–D10 | v3 D1–D10 | 同义，措辞去轮次化 |
| v2 D12（yaml-cpp） | v3 D11 | 补空号 |
| v2 D13（check_architecture） | v3 D12 | 补空号，并补入替代门禁与 facade 判据 |
| v2 D16（modules） | v3 D13 | 补空号 |
| v2 D17（dev_api） | v3 D14 | 补空号 |
| v2 D18（data.mx 同义） | — | 删除，并入 v3 D6 |
| v2 D19（FlashVSR 测试数据） | v3 D15 | 补空号 |
| v2 D20（dev/master 选源） | v3 D16 | 补空号 |
| — | v3 D17 | 新增：公共头 22 + `ov::genai::pipeline` 命名空间 |
| — | v3 D18 | 新增：`hf_bpe_tokenizer_builder` 不迁 |
| — | v3 D19 | 新增：genai 零公共 API 增量 + ctor 探测 |
| — | v3 D20 | 新增：路由测试归属 host 侧 |
| — | v3 D21 | 新增：符号闭包基准 = `ov::genai::pipeline::*` |
| — | v3 D22 | 新增：分支名与 Phase 7 单 commit 删除 |
| — | v3 D23 | 新增：相对 v2 的两处范围削减 |
## 2. 上下文锚点

### 2.1 `openvino.pipeline.mx`（master）

| 项 | 位置 | 说明 |
|---|---|---|
| 核心源清单 | `src/cpp/CMakeLists.txt`（PIPELINE_*_SOURCES 各段） | 显式列表，无 GLOB |
| modeling 源清单 | `src/cpp/cmake/pipeline_modeling.cmake:33-124` | `PIPELINE_MODELING_SOURCES` |
| modeling 运行时源 | `src/cpp/CMakeLists.txt:326-357` | `PIPELINE_MODELING_RUNTIME_SOURCES`（含 minicpmo_tts，**不迁**） |
| 命名空间根 | **无单一根文件**（实测：`namespace ov {` 597 处 / `namespace pipeline {` 568 处，分散在 331 文件；`version.hpp` 只是其中之一） | 改名必须按 §3.2 的 brace-neutral 序列 |
| 真实 namespace 形态 | `ov::pipeline::modeling`（174 文件 + 14 处 `namespace ov::pipeline::modeling::models {`） | **不是** `ov::modeling` |
| hidden shim | `src/cpp/CMakeLists.txt:217-239` | 注释明确"删除后链接失败" → Phase 3 验证后删除 |
| FlashVSR sample YAML | `samples/config_yaml/flashvsr_v1_1_tiny/*.yaml` | **不是** `samples/cpp/flashvsr_pipeline/` |
| 门禁脚本 | `scripts/check_architecture.py` | 只迁这一个（D12）。**`check_genai_types_sync.py` 不迁**（它只校验 `compat/` shadow 头与 facade decl 的签名同步，这两个文件都在 D2 排除集里） |

### 2.2 `fork_genai`（master，upstream openvino.genai）

| 项 | 位置 | 用途 |
|---|---|---|
| 源收集 | `src/cpp/CMakeLists.txt:5-7` | `file(GLOB_RECURSE SOURCE_FILES "src/*.cpp")` — **扩展目录必须先过滤** |
| misaki 过滤先例 | `src/cpp/CMakeLists.txt:6` | `list(FILTER SOURCE_FILES EXCLUDE REGEX ...)` 写法参照 |
| obj 库 | `src/cpp/CMakeLists.txt:216-219` | `TARGET_NAME_OBJ openvino_genai_obj` |
| obj include | `src/cpp/CMakeLists.txt:221-224` | PUBLIC `include/`；PRIVATE `src/`（internal 头在这） |
| obj 导出定义 | `src/cpp/CMakeLists.txt:264` | `openvino_genai_EXPORTS` |
| SHARED 库 | `src/cpp/CMakeLists.txt:277-278` | `add_library(openvino_genai SHARED $<TARGET_OBJECTS:openvino_genai_obj>)` |
| **插入锚点** | `src/cpp/CMakeLists.txt:327-329` | 在 `set_target_properties(${TARGET_NAME})` 块之后、`if(DEFINED PY_BUILD_CMAKE_PACKAGE_NAME...)` 之后；`experimental_path_genai` 就在此处 `add_subdirectory` |
| 头安装 | `src/cpp/CMakeLists.txt:376-380` | `install(DIRECTORY include/ ... DESTINATION runtime/include)` — 新子树自动被装 |
| 目标安装 | `src/cpp/CMakeLists.txt:361-366` | `install(TARGETS ... EXPORT OpenVINOGenAITargets)` |
| features | `cmake/features.cmake:5-13` | `option(...)` 逐行；`ENABLE_TESTS` 在 :9 |
| 测试构建 | `tests/cpp/CMakeLists.txt:23-33` | GLOB `*.cpp`；`$<TARGET_OBJECTS:openvino_genai_obj>` |
| 测试子目录先例 | `tests/cpp/CMakeLists.txt:35` | `add_subdirectory(custom_op)` |
| 测试 include | `tests/cpp/CMakeLists.txt:50-56` | PRIVATE `src/cpp/src` |
| 测试数据安装 | `tests/cpp/CMakeLists.txt:68-71` | `install(DIRECTORY data/ ...)` |
| thirdparty 入口 | `CMakeLists.txt:108` + `thirdparty/CMakeLists.txt` | 加 yaml-cpp submodule 的挂载点 |
| submodule 入口 | `.gitmodules` | 现只有 `thirdparty/openvino_tokenizers` |
| CI 主流程 | `.github/workflows/linux.yml:894-897` | 直接跑二进制 + `--gtest_filter`（**无 CTest**） |
| CI 构建 job | `.github/workflows/linux.yml:126,190-197,229` | matrix build / cmake args / install |

#### 2.2.1 host 侧转向锚点（D19 专用）

| 项 | 位置 | 用途 |
|---|---|---|
| `LLMPipeline` 公共类 | `src/cpp/include/openvino/genai/llm_pipeline.hpp:118` | 非虚类；impl 基类前置声明 `:113` |
| 私有 impl 成员 | `src/cpp/include/openvino/genai/llm_pipeline.hpp:358` | `std::unique_ptr<LLMPipelineImplBase> m_pimpl` |
| impl 纯虚接口 | `src/cpp/src/llm/pipeline_base.hpp:14`（虚析构 `:75`） | adapter 的基类；**src 内部头，不安装** |
| impl 构造点 | `src/cpp/src/llm/pipeline.cpp:238/248/293/353` | 每个 ctor body 直接 `make_unique`，无工厂注册表 |
| 硬编码 fallback | `src/cpp/src/llm/pipeline.cpp:286` | `m_pimpl = std::make_unique<StatefulLLMPipeline>(...)` |
| read_model 抛错点 | `src/cpp/src/utils.cpp:497-517` | 抛 "Could not find a model in the directory"；**pipeline.yaml 探测必须早于它** |
| 现有 tokenizer 公共面 | `src/cpp/include/openvino/genai/tokenizer.hpp:44`（ctor `:51/:65/:83`） | extension 若需 tokenize 只构造它（D18） |
| 实验 facade 入口 | `src/cpp/src/experimental/include/openvino/genai/experimental/pipeline.hpp:31`（ctor `:44`，`from_models_dir` `:55`） | `generate` 返回 `ov::AnyMap`，与 `DecodedResults` 不兼容 → adapter 翻译点 |
| 已有扩展加载面 | `src/cpp/include/openvino/genai/extensions.hpp` | 只装 **runtime 算子**扩展，**不是** pipeline 工厂 |

### 2.3 `fork_ov`（master，upstream openvino）

| 项 | 位置 | 用途 |
|---|---|---|
| features 宏 | `cmake/developer_package/options.cmake:13` | `ov_option` 定义 |
| **flag 插入点** | `cmake/features.cmake:241` | `ENABLE_OPENVINO_DEBUG`(:238) 与 `ENABLE_IO_URING`(:243) 之间 |
| core 源清单 | `src/core/src/sources.cmake` | 395 行显式列表，**无 glob** |
| core include | `src/core/CMakeLists.txt:10` / `include(src/sources.cmake)` 在 :12 | — |
| **core 插入锚点** | `src/core/CMakeLists.txt:140` | `ov_build_target_faster` 之后、install 段之前（`experimental_path_ov_rt` 的位置） |
| core 头安装 | `src/core/CMakeLists.txt:145-151` | `install(DIRECTORY include/ ... COMPONENT core_dev)` |
| 公共头清单 | `src/core/include/public_headers.cmake` | 399 行 |
| dev 头清单 | `src/core/dev_api/dev_headers.cmake` | 66 行 |
| `ov::Extension` | `src/core/include/openvino/core/extension.hpp:24-58` | 根基类 + `OPENVINO_CREATE_EXTENSIONS` |
| `OpExtension<T>` | `src/core/include/openvino/core/op_extension.hpp:66-105` | — |
| `ov::SoPtr` | `src/inference/dev_api/openvino/runtime/so_ptr.hpp:26` | — |
| `Core::add_extension` | `src/inference/include/openvino/runtime/core.hpp:470-506`；实现 `src/inference/src/dev/core_impl.cpp:1897` | 唯一的运行时增算子入口 |
| opset 静态表 | `src/core/src/opsets/opset.cpp:98-120` | **静态 map，无运行时注册 bus** → D3 不写 create_op 的根本原因 |
| GPU 插件源 | `src/plugins/intel_gpu/CMakeLists.txt:155` + `sources.cmake` | — |
| **GPU 插入锚点** | `src/plugins/intel_gpu/CMakeLists.txt:179-181` | `add_subdirectory(src/runtime ${SUFFIX})` — 新目录**必须带 `${SUFFIX}`** |
| GPU primitives 表 | `src/plugins/intel_gpu/include/intel_gpu/plugin/primitives_list.hpp` | `REGISTER_FACTORY(...)` 逐行 |
| GPU 插件注册调用 | `src/plugins/intel_gpu/src/plugin/plugin.cpp:96-100, 272-277` | `register_primitives()` |
| core 测试注册 | `src/core/tests/CMakeLists.txt:103-109, 111-121` | `include(<dir>/sources.cmake)` + `ov_add_test_target(... SOURCES ...)` |
| core CI | `.github/workflows/job_cxx_unit_tests.yml:98` | `ov_core_unit_tests --gtest_filter=...` |
| GPU CI 复用工作流 | `.github/workflows/job_gpu_tests.yml:39-44` | `runs-on: group: ${{ inputs.runner-group }} / labels: ${{ fromJSON(inputs.runner) }}` |
| GPU runner 定义 | `.github/workflows/ubuntu_24.yml:207` | `'{"group": "Intel-GPU", "labels": ["self-hosted", "igpu", "Linux"]}'` |
| FlashVSR op 集（分支） | `experimental_path_ov_rt:src/core/experimental/` | 11 文件 / 1133 行，整体搬迁 |

---

## 3. 目标目录结构（唯一权威形态）

### 3.1 `fork_genai`（新分支 `extension_path_genai`）

```text
openvino.genai/
├── thirdparty/
│   ├── CMakeLists.txt                    [改] 增加 yaml-cpp 挂载
│   └── yaml-cpp/                         [新] git submodule, tag 0.8.0
├── third-party-programs.txt              [改] 新增 yaml-cpp 条目
├── cmake/features.cmake                  [改] 增加 ENABLE_OV_EXTENSION (line 13 后)
├── src/cpp/CMakeLists.txt                [改] glob 过滤 + add_subdirectory 锚点 327/329
├── src/cpp/src/extension/
│   ├── AGENTS.md                         [新] AI coding 指南（仅覆盖 extension）
│   ├── CMakeLists.txt                    [新] 扩展构建主文件
│   ├── doc/                              [新] extension 文档（迁移更新）
│   │   ├── architecture.md
│   │   ├── module-guide.md
│   │   ├── pipeline-guide.md
│   │   └── migration-notes.md
│   ├── include/openvino/genai/
│   │   ├── pipeline/                     [新] ov::genai::pipeline 公共头
│   │   │   ├── pipeline.hpp
│   │   │   ├── module_base.hpp
│   │   │   ├── engine/...                (镜像 pipeline.mx include/pipeline/engine)
│   │   │   └── utils/...
│   │   └── modeling/                     [新] ov::genai::modeling 公共头
│   │       ├── module.hpp
│   │       ├── tensor.hpp
│   │       └── ...
│   ├── src/
│   │   ├── engine/                       [迁] 96 文件（master）
│   │   ├── facade/                       [迁] 仅 direct_facade / facade_base / platform_dl / pipeline / video2video
│   │   ├── llm/extension_pipeline_probe.{hpp,cpp}   [新, Phase 6] pipeline.yaml 探测 + dlopen + LLMPipelineImplBase adapter（D19）
│   │   ├── utils/                        [迁] master 11 文件 / 5 个 .cpp
│   │   ├── loaders/                      [不迁] 整目录放弃（不可构建 + 0 消费者）
│   │   ├── safetensors_utils/            [不迁] 成对放弃
│   │   ├── modules/                      [迁] 白名单 6 项（附录 A）
│   │   ├── modeling/                     [迁] 通用 SDK (sec: {core,ops,weights,utils,layers}) + flashvsr；**不含 loaders/ 与 provider/**
│   │   ├── engine/backend/modeling_provider_bridge_stub.cpp   [新] 顶替不迁的 modeling_provider_bridge.cpp；provider_module_cache.cpp 保留
│   │   ├── tools/                        [迁] export_bundle_utils.{cpp,hpp}（export_flashvsr_ir.cpp 有 main()，不迁）
│   │   └── spi_entry.cpp                 [新, Phase 6] ov_genai_query_extension
│   ├── scripts/
│   │   ├── check_architecture.py         [迁+改] 只扫 extension
│   │   ├── check_module_registry.py      [新] 白名单门禁
│   │   └── check_test_skip_baseline.py   [新] skip 计数门禁 (D6=6B)
│   └── tests/
│       ├── CMakeLists.txt                [新]
│       ├── test_models/                  [新] data.mx submodule
│       └── (测试 .cpp, 附录 B)
├── src/cpp/dev_api/                      [不新建 — D14]
└── tests/cpp/
    └── test_extension_routing.cpp        [新, Phase 6] host 侧 yaml 路由测试
```

**命名空间映射（机械改名）**：
```
ov::pipeline                       → ov::genai::pipeline
namespace ov { namespace pipeline  → namespace ov { namespace genai::pipeline   (brace-neutral，见 §3.2 B2)
namespace ov::genai::experimental::pipeline|modeling → 去掉 experimental:: 段（见 §3.2 A0-1）
namespace ov::genai::experimental  → namespace ov::genai::pipeline::facade      (见 §3.2 A0-2)
ov::modeling                       → ov::genai::modeling
OV_PIPELINE_*_API                  → OV_GENAI_EXTENSION_*_API
```

**include 映射（一句话）**：内部头删 `experimental/` 段、保持相对 `src/cpp/src` 的路径（`"engine/core/exceptions.hpp"`）；只有 **22** 个公共头用 `"openvino/genai/pipeline/…"`（逐个列名见 **附录 B.4a**）。细则见 §3.2 A2，速查见**附录 C†**。

改名范围（**实测修正**）：

| 基线 | 范围 |
|---|---|
| pipeline.mx master | 331 文件含 `ov::pipeline`；`namespace ov {` 597 处、`namespace pipeline {` 568 处 |
| fork_genai:experimental_path_genai | 131 文件含 `ov::genai::experimental::`（339 处限定引用；pipeline 声明 100 行/65 文件、modeling 声明 136 行/65 文件） |

→ **本次实际改的是 dev 分支的 131 文件**，且只删 `experimental::` 一段（见 §3.2）。

### 3.2 `fork_ov`（新分支 `extension_path_ov_rt`）

```text
openvino/
├── cmake/features.cmake                  [改] ENABLE_OV_EXTENSION (line 241)
├── src/core/CMakeLists.txt               [改] add_subdirectory(extension) (line 140)
├── src/core/extension/                   [新，从 src/core/experimental 搬迁]
│   ├── CMakeLists.txt
│   ├── include/openvino/op/extension/
│   │   ├── block_sparse_attention.hpp    (92 行)
│   │   ├── draft_block_mask.hpp          (107 行)
│   │   └── opset/extension_opset1.hpp    (13 行)
│   ├── reference/include/openvino/reference/
│   │   ├── block_sparse_attention.hpp    (131 行)
│   │   └── draft_block_mask.hpp          (154 行)
│   ├── shape_inference/include/
│   │   ├── block_sparse_attention_shape_inference.hpp (139 行)
│   │   └── draft_block_mask_shape_inference.hpp       (124 行)
│   └── src/
│       ├── op/{block_sparse_attention,draft_block_mask}.cpp  (137+145)
│       └── opset/extension_opset1.cpp    (22 行)
├── src/core/src/opsets/opset.cpp         [改] 注册 extension_opset1（条件编译）
├── src/core/lib/...                      — 算子实现并入 openvino_core_obj
├── src/plugins/intel_gpu/
│   ├── CMakeLists.txt                    [改] add_subdirectory(src/extension ${SUFFIX}) (line 179-181)
│   ├── sources.cmake                     [改] 追加 extension 源
│   └── src/extension/                    [新，从 src/experimental 搬迁]
│       ├── CMakeLists.txt
│       ├── cm_codegen/verify_cm_includes.py
│       ├── cm_db/{experimental→extension}_kernel_generator.{cpp,hpp}
│       ├── graph/{block_sparse_attention,draft_block_mask}*.{cpp,hpp}
│       ├── graph/impls/cm/block_sparse_attention/*.cm
│       ├── graph/impls/cm/draft_block_mask/*.cm
│       ├── graph/impls/cm/include/cm_sdpa_common.hpp
│       ├── plugin/op_{block_sparse_attention,draft_block_mask}.cpp
│       ├── primitives/*.hpp
│       └── registry/*.cpp
└── src/core/tests/extension/             [新] 从 tests/{reference,type_prop,visitors} 迁
    └── sources.cmake
```

**算子符号归属**：`BlockSparseAttention` / `DraftBlockMask` 的 .cpp 并入 `openvino_core_obj`，符号由 `libopenvino.so` 导出（D3 路径 A）。genai_extension 只 `#include <openvino/op/extension/block_sparse_attention.hpp>` + 链 `openvino::runtime`。

### 3.3 双仓依赖关系（红线）

```text
fork_genai: openvino_genai_extension
    │  #include <openvino/op/extension/*.hpp>   (安装级头)
    │  target_link_libraries(... openvino::runtime)
    ▼
fork_ov: libopenvino.so  (内含 BlockSparseAttention / DraftBlockMask 实现)
    +
fork_ov: libopenvino_intel_gpu_plugin.so  (内含 CM SDPA kernels)

红线 1：genai_extension 的 CMake 中不得出现 openvino_runtime_extension / runtime_extension_target。
     由 check_architecture.py (D12) 强制。
红线 2（D19）：libopenvino_genai 不得在公共头暴露任何 pipeline.yaml / extension factory 类型。
  probe 与 adapter 只存在于 src/cpp/src/llm/（.cpp 层），src/cpp/include/ 零改动。
```

<!-- Copyright (C) 2026 Intel Corporation -->

## 4. 执行阶段（Phase 0 – 7）

> **通用规则**：每个 Phase 结束必须
> 1. 运行该 Phase 的 Gate 命令并**贴出输出**；
> 2. `git commit`（message 格式见 §6）；
> 3. 若 Gate 失败 → 修复后重跑，**不得跳 Phase**。

---

### Phase 0 — 分支与基线（1 天）

**目标**：建立三仓基线，并**产出后续所有 Gate 依赖的三件基础设施**：基线 SDK、基线 genai 安装、master 安装清单。

| 步骤 | 命令 / 动作 | 验证 |
|---|---|---|
| 0.1 | `cd fork_genai && git fetch && git checkout master && git checkout -b extension_path_genai` | `git branch --show-current` |
| 0.2 | `cd fork_ov && git fetch && git checkout master && git checkout -b extension_path_ov_rt` | 同上 |
| 0.3 | 构建并安装 fork_ov **master（ENABLE_OV_EXTENSION=OFF）** 基线 SDK，**必须带 `--component developer_package`** | `/tmp/ov_base/runtime/include` 与 `/tmp/ov_base/developer_package/cmake/` 都存在 |
| 0.4 | 用 0.3 构建 fork_genai master，并 **`cmake --install`** | `libopenvino_genai.so` 产出 |
| 0.5 | **产出 `master_install_manifest.txt`**（Gate 2 的 OFF 零差异比对基准） | 文件存在 |
| 0.6 | 记录两仓 master 的 `git rev-parse HEAD` | 基线文件存在 |

**具体命令（0.3–0.5）**：
```bash
# 0.3 fork_ov 基线 SDK（注意 developer_package 是独立 component）
cd /home/wanglei/code/fork_ov
cmake -B build_base -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=OFF \
      -DENABLE_OV_EXTENSION=OFF -DCMAKE_INSTALL_PREFIX=/tmp/ov_base .
cmake --build build_base -j$(nproc)
cmake --install build_base
cmake --install build_base --component developer_package      # ← genai 需要这个

# 0.4 fork_genai 基线（用正确的 developer_package 路径）
cd /home/wanglei/code/fork_genai
cmake -B build_base -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=OFF \
      -DOpenVINODeveloperPackage_DIR=/tmp/ov_base/developer_package/cmake \
      -DCMAKE_INSTALL_PREFIX=/tmp/genai_base .
cmake --build build_base -j$(nproc)
cmake --install build_base

# 0.5 记录安装清单（后续 Gate 2 的 OFF 零差异基准）
find /tmp/genai_base -type f | sed 's#/tmp/genai_base##' | sort > master_install_manifest.txt
wc -l master_install_manifest.txt          # 存档

# 0.6 基线 SHA
{ echo "fork_ov=$(git -C /home/wanglei/code/fork_ov rev-parse HEAD)"; \
  echo "fork_genai=$(git -C /home/wanglei/code/fork_genai rev-parse HEAD)"; } \
  > extension_plan-baseline.txt
```

**Gate 0**：
```bash
test -d /tmp/ov_base/developer_package/cmake && echo OK1
test -f master_install_manifest.txt && wc -l < master_install_manifest.txt   # > 0
grep -c . extension_plan-baseline.txt                                         # == 2
```

**Gate 0 通过条件**：
- 0.1 / 0.2 两条目标分支均已从各自 master 新建，`git branch --show-current` 输出正确分支名。
- `/tmp/ov_base/developer_package/cmake` 存在。
- `master_install_manifest.txt` 行数 `> 0`。
- `extension_plan-baseline.txt` 行数 `== 2`。

**风险检查**：若 0.3/0.4 构建失败 → **停止并回报**，这是所有后续步骤的前置条件。

> **Phase 0 之后还需一次性产出（供 Phase 2 ON 构建与 Gate 3 使用）**：用 fork_ov **ENABLE_OV_EXTENSION=ON** 构建安装到 `/tmp/ov_ext`。此步依赖 Phase 1 完成，故其执行位置见 Phase 3 开头。

---

### Phase 1 — Runtime Extension 目录与算子搬迁（2 天）

**目标**：把 FlashVSR 的 2 个算子从 dev 分支的 `src/core/experimental/` 搬到 `src/core/extension/`，开关改名 `ENABLE_OV_EXTENSION`，`libopenvino.so` 导出算子符号。

**起点唯一**：把 dev 分支相对 master 的**完整 diff** 全部取过来，然后只做改名 —— 不自写 CMake、不从 master 新建目录。理由（每条都是一个真实缺陷）：

- dev 的 `src/core/experimental/CMakeLists.txt` 用 `set_property(SOURCE ... TARGET_DIRECTORY openvino_core_obj ...)`；漏掉 `TARGET_DIRECTORY` → 目录作用域失效 → `OPENVINO_EXTENSION` 从未定义在 `opset.cpp`。
- `-Werror=undef` 在 dev 是 **per-source** 施加的，不是整库。
- GPU 侧 dev 在 `ov_gpu_build_stack` **之后**（约 `intel_gpu/CMakeLists.txt:259`）用 `ov_gpu_add_experimental_sources_to_twin` 宏；挪到 `:179-181` 并同时追加 `sources.cmake` → **同一批源被编译两次**。
- `plugin.cpp`（`register_primitives()` 钩子 —— 缺它 GPU 插件永不注册这两个算子）、`execution_config.cpp`、`intel_gpu/tests/unit/*`、`src/core/tests/CMakeLists.txt:125` 的 `reference/include` 都是 dev 已改动的文件。

#### 1.1 取 dev 分支的全部改动

**实测事实**：`fork_ov` 的 master **领先 dev 357 个 commit**；dev 相对 merge-base 是 **52 个新增 + 13 个修改 + 0 个删除**，且这 13 个修改文件中多个（`cmake/features.cmake`、`src/core/CMakeLists.txt`、`plugin.cpp`、`intel_gpu/CMakeLists.txt`、`src/core/tests/*`）在 **master 上也被改过**。

→ 因此 `git checkout experimental_path_ov_rt -- <files>` **会静默回退 master 在这些文件上的全部改动**，且 `git diff --stat dev -- <paths>` 只有在 master 也被回退时才会为空 —— 假通过。

**取 dev 改动用 `git merge --squash`**，让 git 做三方合并：

```bash
cd fork_ov
# 分支已在 Phase 0.2 创建，这里【不建分支】。只校验当前分支。
git branch --show-current                        # 必须输出 extension_path_ov_rt；否则 git checkout extension_path_ov_rt
# 前置检查：HEAD 必须已经包含 master 的最新提交（否则三方合并的 base 是旧的，冲突表会多出无谓条目）
git merge-base --is-ancestor master HEAD || { echo "STOP: 先 git merge master 把基线拉到最新再继续"; exit 1; }
# 反向检查：dev 必须【不是】master 的祖先（否则 squash 退化为 fast-forward，dev 的 52 个文件不会入树）
git merge-base --is-ancestor experimental_path_ov_rt HEAD && { echo "STOP: dev 已是祖先，分支关系异常"; exit 1; }

# 只做三方合并；冲突必须【人工】解决（见下方冲突表）
git merge --squash experimental_path_ov_rt
```

**不加 `-X theirs`**：它会把**每一个冲突 hunk 都自动判给 dev**，于是下面的冲突表永远不会触发，恰好回退掉"master 也被改过"的那批文件的 master 侧内容。`merge --squash` 的正确价值是**制造冲突并停下**，让冲突表生效。

**不加 `-m`**：`git merge --squash` 不创建 commit（只写工作区/索引），`-m` 无提交可写 —— fast-forward 时输出 `Fast-forward (no commit created; -m option ignored)` 并静默忽略，真 squash 时输出 `Squash commit -- not updating HEAD`，新版本 git 直接报 `fatal: --message cannot be used with --squash`。commit message 统一在下方"提交"一步用 `git commit -F` 给（格式见 §6）。

> **不变式**（实测）：`git merge-base master experimental_path_ov_rt` = `4883e74`，`master` = `9f5a302`；
> `git rev-list --count experimental_path_ov_rt..master` = **357**；`git diff --name-only --diff-filter=A/M/D master...experimental_path_ov_rt`
> 依次得 **52 / 13 / 0**。dev 是 master 的**非**祖先，故 `--squash` 不会退化成 fast-forward（上面第二条检查在守这条）。

**冲突处理规则（必须人工，不得自动）**：

| 冲突文件 | 处理 |
|---|---|
| `cmake/features.cmake` | 合并：保留 master 已有选项 + 加入 dev 的 `ENABLE_OV_EXPERIMENTAL` 行 |
| `src/core/CMakeLists.txt` | 合并：保留 master 结构 + 加入 dev 的 `add_subdirectory(experimental)` |
| `src/plugins/intel_gpu/CMakeLists.txt` | 合并：dev 的 `add_subdirectory(src/experimental ...)` **必须放在 `ov_gpu_build_stack` 之后**（master 可能已调整该位置） |
| `src/plugins/intel_gpu/src/plugin/plugin.cpp` | 合并：master 的 `register_primitives()` 新内容 + dev 新增的 extension 注册行 |
| `src/core/tests/{reference,type_prop,visitors}/sources.cmake` | 合并：master 新增测试 + dev 的 `block_sparse_attention`/`draft_block_mask` 条目 |
| `intel_gpu/tests/unit/{CMakeLists,sources}.cmake` | 合并 |

> **冲突表是硬门禁**：`git status --porcelain | grep -c '^UU\|^AA'` 必须只能通过**人工编辑**归零；
> 一律不得用 `git checkout --ours/--theirs <file>` 或 `-X` 策略一次性消解 —— 表里 6 组文件两侧都有实质改动。

**替代方案（若 merge --squash 冲突过多）**：
```bash
git diff master...experimental_path_ov_rt -- src/core src/plugins/intel_gpu src/tests cmake \
  | git apply --3way --index
# 逐块解决冲突，然后手工补 master 的改动
```

**提交（`--squash` 不产生 commit，人工冲突解决后自己提交；这就是没有 `-m` 的原因）**：
```bash
cd fork_ov
git status --porcelain                    # 确认全是 A/M，没有 UU/AA
git commit -F /tmp/phase1_import_msg.txt  # 内容按 §6 的 "phase1: import experimental path (pre-rename)"
```

**Gate 1.1（改名之前必须通过）**：
```bash
# a. 三方合并已解决，工作区干净
git status --porcelain | grep -v '^A \|^M ' | wc -l      # 0

# b. dev 的 52 个新增文件全部存在
git diff --name-only --diff-filter=A master...experimental_path_ov_rt | while read f; do
  [ -e "$f" ] || echo "MISSING: $f"
done | tee /tmp/missing_dev_files.txt
wc -l < /tmp/missing_dev_files.txt                        # 0

# c. master 的改动未被回退（抽查：master 上这两个文件必须仍含 master 独有内容）
git log --oneline -1 -- cmake/features.cmake             # 应包含 master 的近期 commit 影响
```

#### 1.2 目录与标识符改名（纯机械，不改语义）

```bash
cd fork_ov
git mv src/core/experimental src/core/extension
git mv src/plugins/intel_gpu/src/experimental src/plugins/intel_gpu/src/extension
[ -d src/core/tests/experimental ] && git mv src/core/tests/experimental src/core/tests/extension
```

**改名映射（逐项，必须全覆盖）**：

| 旧 | 新 | 备注 |
|---|---|---|
| `src/core/experimental/` | `src/core/extension/` | 目录 |
| `include/openvino/op/experimental/` | `include/openvino/op/extension/` | 目录 |
| `include/openvino/opsets/experimental_opset1.hpp` | `include/openvino/opsets/extension_opset1.hpp` | 文件名 |
| `ov::op::experimental::` | `ov::op::internal::extension::` | 命名空间 |
| `ov::op::experimental::v1` | `ov::op::internal::extension::v1` | **易漏** |
| `OPENVINO_EXPERIMENTAL` | `OPENVINO_EXTENSION` | 宏 |
| `OV_EXPERIMENTAL_ENABLED` | `OV_EXTENSION_ENABLED` | CMake 变量 |
| `OV_EXPERIMENTAL_OPSETS` | `OV_EXTENSION_OPSETS` | **易漏** |
| `ENABLE_OV_EXPERIMENTAL` | `ENABLE_OV_EXTENSION` | CMake 选项 |
| `ExperimentalKernelGenerator` | `ExtensionKernelGenerator` | 类名 |
| `experimental_cm_kernel_sources` | `extension_cm_kernel_sources` | CMake 变量 |
| `ov_gpu_add_experimental_sources_to_twin` | `ov_gpu_add_extension_sources_to_twin` | CMake 宏 |
| `experimental_kernel_generator.{cpp,hpp}` | `extension_kernel_generator.{cpp,hpp}` | 文件名 |
| `OpenVINOExperimental.cmake` | `OpenVINOExtension.cmake` | 产物 |

```bash
# 改名作用的文件集：**用 git diff 的权威文件列表，不要手写路径**
cd fork_ov
git diff --name-only --diff-filter=AM master...experimental_path_ov_rt > /tmp/ov_touched.txt
FILES=$(cat /tmp/ov_touched.txt | xargs -r ls -d 2>/dev/null)

# 其中确实要改名的（目录已 git mv，路径以新名为准）
RENAME_FILES=$(git ls-files src/core/extension src/plugins/intel_gpu/src/extension \
      src/plugins/intel_gpu/src/experimental/tests 2>/dev/null)
# 加上被 dev 修改过、且内容含 experimental 的上游文件
UPSTREAM_TOUCHED=$(grep -v '^src/core/experimental\|^src/plugins/intel_gpu/src/experimental' /tmp/ov_touched.txt)

# 逐条映射 sed（长串优先）
for f in $RENAME_FILES $UPSTREAM_TOUCHED; do
  [ -f "$f" ] || continue
  sed -i \
    -e 's/ov::op::experimental::v1/ov::op::internal::extension::v1/g' \
    -e 's/ov::op::experimental::/ov::op::internal::extension::/g' \
    -e 's/ExperimentalKernelGenerator/ExtensionKernelGenerator/g' \
    -e 's/experimental_cm_kernel_sources/extension_cm_kernel_sources/g' \
    -e 's/ov_gpu_add_experimental_sources_to_twin/ov_gpu_add_extension_sources_to_twin/g' \
    -e 's/OV_EXPERIMENTAL_OPSETS/OV_EXTENSION_OPSETS/g' \
    -e 's/OV_EXPERIMENTAL_ENABLED/OV_EXTENSION_ENABLED/g' \
    -e 's/ENABLE_OV_EXPERIMENTAL/ENABLE_OV_EXTENSION/g' \
    -e 's/OPENVINO_EXPERIMENTAL/OPENVINO_EXTENSION/g' \
    -e 's/experimental_kernel_generator/extension_kernel_generator/g' \
    -e 's/OpenVINOExperimental\.cmake/OpenVINOExtension.cmake/g' \
    "$f"
done
```

> **文件集必须覆盖 dev 实际改过的全部 65 个文件（52 A + 13 M）**，其中必须显式确认在列：
> - `src/plugins/intel_gpu/src/runtime/execution_config.cpp`（**不是** `src/plugin/`）
> - `src/core/tests/{reference,type_prop,visitors}/{block_sparse_attention,draft_block_mask}*.cpp` 与 3 个 `sources.cmake`
> - `src/plugins/intel_gpu/tests/unit/{CMakeLists.txt,sources.cmake}`
> - `src/plugins/intel_gpu/src/experimental/tests/unit/*.cpp`（dev 把 GPU 测试放在 **experimental 目录内**，`git mv` 后为 `src/extension/tests/unit/`）
> - `cmake/templates/OpenVINOConfig.cmake.in`
> - `.github/workflows/linux_experimental.yml`、`scripts/check_experimental_parity.sh`

> **两处必须人工复核，不能盲 sed**：
> 1. `OPENVINO_OP(..., "experimental_opset1")` 里的字符串是 **IR 文件里写入的版本串**。改名后旧 IR 无法加载。**决策：保留字符串 `"experimental_opset1"` 不变**，只改 C++ 标识符；并在 `doc/migration-notes.md` 记录此例外。
> 2. `cm_sdpa_common.hpp.patch` 的**内容**若含 `experimental` 字样，会被 Gate 1 的零残留 grep 命中。**处理：把 patch 机制改为直接内联**（dev 若已是 patch 形式，改为在 CMake 里 `configure_file` 后重命名为 `cm_sdpa_common.hpp`，不留 patch 文件）。

#### 1.3 验证改名完整性

```bash
cd fork_ov
# 扫描范围必须与上文文件集一致（三个 extension 目录 + tests + cmake + workflow）
grep -rn "experimental\|EXPERIMENTAL\|Experimental" \
     src/core/extension src/plugins/intel_gpu/src/extension \
     src/core/tests/CMakeLists.txt src/core/tests/reference src/core/tests/type_prop src/core/tests/visitors \
     src/plugins/intel_gpu/tests/unit src/core/src/opsets/opset.cpp \
     src/core/CMakeLists.txt cmake/features.cmake cmake/templates/OpenVINOConfig.cmake.in \
     src/plugins/intel_gpu/CMakeLists.txt src/plugins/intel_gpu/src/plugin/plugin.cpp \
     src/plugins/intel_gpu/src/runtime/execution_config.cpp 2>/dev/null \
  | grep -v '"experimental_opset1"' \
  | grep -v 'cm_sdpa_common.hpp.patch' \
  | tee /tmp/exp_residual.txt
wc -l < /tmp/exp_residual.txt     # 必须为 0（patch 已按 1.2 的说明内联消解）
```

#### 1.4 CMake 接线（只改名，不重写逻辑）

dev 分支的 `src/core/extension/CMakeLists.txt` 已被 `git mv` 带过来，**其内部逻辑（含 `TARGET_DIRECTORY`、per-source `-Werror=undef`）保持原样**。只需：

1. `cmake/features.cmake`：dev 已在此加了 `ENABLE_OV_EXPERIMENTAL` 选项 → 改名映射已把它变成 `ENABLE_OV_EXTENSION`。**核对行号**：`grep -n "ENABLE_OV_EXTENSION" cmake/features.cmake`。
2. `src/core/CMakeLists.txt`：dev 已有 `if(ENABLE_OV_EXPERIMENTAL) add_subdirectory(experimental)` → 改名后自动正确。**不要**自造 `file(REMOVE ...)` 分支。
3. `src/plugins/intel_gpu/CMakeLists.txt`：dev 的 `add_subdirectory(src/experimental ...)` 位置（`ov_gpu_build_stack` 之后）**保持不动**；**不要**把它挪到 `:179-181`，**不要**额外追加 `sources.cmake`。
4. `src/core/src/opsets/opset.cpp`：dev 已注册 opset。核对其 `#include` 路径在改名后一致（`openvino/opsets/extension_opset1.hpp`）。
5. `OpenVINOExtension.cmake` 产物：dev 的 `src/core/experimental/CMakeLists.txt:62-66` **已经** `file(WRITE)` 并 `install` 了这个文件（内容含 `OV_EXPERIMENTAL_OPSETS`），`OpenVINOConfig.cmake.in` 里**也已**有可选 include。改名后只需**核对**：生成文件名为 `OpenVINOExtension.cmake`，且内容变量是 `OV_EXTENSION_OPSETS`；**删掉**任何人手 `file(WRITE)`（重复 `file(WRITE)` 会覆盖 dev 的文件并把 OPSETS 变量丢掉）；确认 `OpenVINOConfig.cmake.in` 里 `include(...OpenVINOExtension.cmake OPTIONAL)` **恰好只有一行**（再 append 会产生重复 include）。
```bash
# 核对（不是新增）
grep -n "OpenVINOExtension.cmake\|OV_EXTENSION_OPSETS" src/core/extension/CMakeLists.txt
grep -c 'OpenVINOExtension.cmake' cmake/templates/OpenVINOConfig.cmake.in   # 必须 == 1
```

#### 1.5 测试注册

dev 的测试**没有**单独的 `tests/experimental/` 目录（测试文件直接放进已有的 `src/core/tests/{reference,type_prop,visitors}/`），所以不存在 `include(experimental/sources.cmake)` 这一行，也**不要**去新增它。

**dev 的测试改动实际是 8 个文件（全部由 1.2 的文件集自动覆盖，只需改名）**：

| 文件 | 改动类型 |
|---|---|
| `src/core/tests/reference/block_sparse_attention_eval.cpp` | 新增 |
| `src/core/tests/reference/draft_block_mask_eval.cpp` | 新增 |
| `src/core/tests/reference/sources.cmake` | 修改（加入上面两个） |
| `src/core/tests/type_prop/block_sparse_attention.cpp` | 新增 |
| `src/core/tests/type_prop/draft_block_mask.cpp` | 新增 |
| `src/core/tests/type_prop/sources.cmake` | 修改 |
| `src/core/tests/visitors/op/{block_sparse_attention,draft_block_mask}.cpp` | 新增 |
| `src/core/tests/visitors/sources.cmake` | 修改 |

```bash
cd fork_ov
# 核对：8 个测试相关文件都在
git diff --name-only master...experimental_path_ov_rt -- src/core/tests | wc -l   # 8

# 改名后这些文件里的 include（openvino/op/experimental/* → openvino/op/extension/*）
# 已被 1.2 的文件集 sed 覆盖，此处仅验证
grep -rn "openvino/op/experimental/" src/core/tests/ | wc -l   # 0

# 确认 include 路径仍指向扩展头（dev 在 src/core/tests/CMakeLists.txt 加过 reference/include）
grep -n "experimental/reference/include\|extension/reference/include" src/core/tests/CMakeLists.txt
```

> **GPU 侧测试**：dev 把 GPU 单测放在 `src/plugins/intel_gpu/src/experimental/tests/unit/`（3 个 .cpp），`git mv` 后为 `src/plugins/intel_gpu/src/extension/tests/unit/`。这些文件在 `src/plugins/intel_gpu/tests/unit/sources.cmake` 中注册（dev 已改）。**只需确认改名后路径一致**，不要新建 `tests/extension/` 目录。

#### Gate 1

```bash
cd fork_ov
# 1. 关闭时零侵入
cmake -B build_off -DENABLE_OV_EXTENSION=OFF -DENABLE_TESTS=ON -DCMAKE_BUILD_TYPE=Release ..
cmake --build build_off -j$(nproc)
nm -DC build_off/bin/intel64/Release/libopenvino.so | grep -c "BlockSparseAttention"   # 必须 == 0
test ! -f build_off/OpenVINOExtension.cmake && echo "OK: no marker"                    # 必须 OK

# 2. 开启时导出符号（注意 -C 会 demangle，grep 用 C++ 名或去掉 -C 用 mangled 名）
cmake -B build_on -DENABLE_OV_EXTENSION=ON -DENABLE_TESTS=ON -DCMAKE_BUILD_TYPE=Release ..
cmake --build build_on -j$(nproc)
nm -DC build_on/bin/intel64/Release/libopenvino.so | grep -c "ov::op::internal::extension::BlockSparseAttention"  # > 0
nm -DC build_on/bin/intel64/Release/libopenvino.so | grep -c "ov::op::internal::extension::DraftBlockMask"        # > 0
grep -q "OV_EXTENSION_ENABLED ON" build_on/OpenVINOExtension.cmake && echo "OK: marker"

# 3. 单测（路径是 bin/intel64/Release/，不是 build_on/tests/）
./build_on/bin/intel64/Release/ov_core_unit_tests --gtest_filter="*BlockSparse*:*DraftBlock*"   # 全 PASS
./build_on/bin/intel64/Release/ov_core_unit_tests                                              # 全 PASS（无回归）
```

**Gate 1 通过条件**：
- Gate 1.1 三项全绿：工作区干净（非 A/M 行 `== 0`）、`/tmp/missing_dev_files.txt` 为 0 行、master 侧改动未被回退。
- `/tmp/exp_residual.txt` 为 0 行。
- `libopenvino.so` 在 OFF 构建中 `BlockSparseAttention` 符号数 `== 0`，且无 `OpenVINOExtension.cmake` 产物。
- ON 构建中 `BlockSparseAttention` 与 `DraftBlockMask` 符号数均 `> 0`，marker 含 `OV_EXTENSION_ENABLED ON`。
- `--gtest_filter="*BlockSparse*:*DraftBlock*"` 全 PASS，全量 `ov_core_unit_tests` 全 PASS（无回归）。
- `git diff --stat experimental_path_ov_rt -- src/core src/plugins src/tests cmake` 除改名外无差异。

---

### Phase 2 — GenAI Extension 骨架与 CMake（1.5 天）

**目标**：在 fork_genai 建立 `src/cpp/src/extension/` 目录、CMake 开关、yaml-cpp submodule，**先不迁任何业务代码**，只让空壳能配置成功。

#### 2.1 开关

`cmake/features.cmake` 末尾（line 13 后）加：
```cmake
option(ENABLE_OV_EXTENSION "Enable OpenVINO GenAI extension (composable pipeline + modeling)" OFF)
```

#### 2.2 glob 过滤（关键，否则扩展代码被主 glob 吞掉）

`src/cpp/CMakeLists.txt:6` 之后，仿照 misaki 的写法加：
```cmake
list(FILTER SOURCE_FILES EXCLUDE REGEX "^${CMAKE_CURRENT_SOURCE_DIR}/src/extension/")
```

#### 2.3 挂载 extension 子目录

`src/cpp/CMakeLists.txt:327-329` 区域（`set_target_properties(${TARGET_NAME})` 之后）加：
```cmake
if(ENABLE_OV_EXTENSION)
    if(NOT OV_EXTENSION_ENABLED)
        message(FATAL_ERROR
            "openvino.genai requested ENABLE_OV_EXTENSION=ON but the OpenVINO SDK was built "
            "with ENABLE_OV_EXTENSION=OFF. Rebuild OpenVINO with -DENABLE_OV_EXTENSION=ON.")
    endif()
    add_subdirectory(src/extension)
endif()
```
> **注意**：`OV_EXTENSION_ENABLED` 来自 Phase 1.2 的 `OpenVINOExtension.cmake`。必须在 `find_package(OpenVINO)` 之后可用——若 developer package 不加载该文件，需在 `src/cpp/CMakeLists.txt` 顶部显式 `include(${OpenVINO_DIR}/OpenVINOExtension.cmake OPTIONAL)`。

#### 2.4 yaml-cpp submodule（D11）

```bash
cd fork_genai
git submodule add https://github.com/jbeder/yaml-cpp.git thirdparty/yaml-cpp
cd thirdparty/yaml-cpp && git checkout 0.8.0 && cd ../..
```
`thirdparty/CMakeLists.txt` 追加：
```cmake
option(BUILD_YAML_CPP "Build yaml-cpp together with OpenVINO GenAI" ON)
if(BUILD_YAML_CPP)
    set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
    set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
    set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    add_subdirectory(./yaml-cpp/ "${CMAKE_BINARY_DIR}/yaml-cpp/" EXCLUDE_FROM_ALL)
    set_target_properties(yaml-cpp PROPERTIES POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endif()
```
`third-party-programs.txt` 新增条目（格式参照现有 minja 块）：
```
yaml-cpp (https://github.com/jbeder/yaml-cpp)
Copyright (c) 2008 Jesse Beder.
<MIT license 全文>
-----------------------------------------------------------------------------
```
> **前置条件**：`add_subdirectory` 必须包在 `if(ENABLE_OV_EXTENSION)` 语义之内（或整体由 2.3 的开关控制），且**不使用 `FetchContent`** —— configure 期不得联网，Gate 5 用 `FETCHCONTENT_FULLY_DISCONNECTED=ON` 验证。

#### 2.5 extension 的 CMakeLists 骨架

`src/cpp/src/extension/CMakeLists.txt`（Phase 2 版本，Phase 3 再填源）：
```cmake
# Copyright (C) 2026 Intel Corporation

set(OV_GENAI_EXTENSION_SOURCES "")

# 段一（D4）：直接并入 openvino_genai_obj（可访问 hidden internal 符号）
target_sources(openvino_genai_obj PRIVATE ${OV_GENAI_EXTENSION_SOURCES})
target_include_directories(openvino_genai_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# yaml-cpp 加在 OBJECT 库上只传播 usage requirements（include dir / 编译定义），
# 并不会把 yaml-cpp 的链接依赖带进最终 SHARED 库的链接行。
target_link_libraries(openvino_genai_obj PRIVATE yaml-cpp)

# 因此必须在 extension/CMakeLists.txt 内（此时 openvino_genai 这个 SHARED target 已存在，
# 见 src/cpp/CMakeLists.txt:277-278）再显式把它链到最终库上：
target_link_libraries(${TARGET_NAME} PRIVATE $<BUILD_INTERFACE:yaml-cpp>)

# 公共头安装（install(DIRECTORY include/) 在 src/cpp/CMakeLists.txt:376 已覆盖 runtime/include，
# 此处仅追加 extension 专属子目录，避免与 upstream 头冲突）
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION runtime/include COMPONENT core_genai_dev)

# -Werror=undef 只能 per-source 施加：
# 若写成 target_compile_options(openvino_genai_obj ...)，会同时作用于该 OBJECT 库里的
# 全部 upstream 源（engine/utils/facade ...），一个纯告警项即可让 upstream 构建失败。
if(NOT MSVC)
    set_source_files_properties(${OV_GENAI_EXTENSION_SOURCES}
        PROPERTIES COMPILE_OPTIONS "-Werror=undef")
endif()
```

**约束（D8）**：本骨架**不得**出现 `target_link_libraries(... openvino_genai_obj)` 的对外暴露形式 —— obj 库只被 `openvino_genai` 自己吸收；extension 段二若需独立库，用新的 `openvino_genai_extension_obj`，跨库只调 `openvino/genai/**` 公共头。

#### 2.6 相对 v2 的范围削减

- **不迁 `utils/hf_bpe_tokenizer_builder.{cpp,hpp}`（D18）**。因此在 Phase 3 的 `utils/` 落盘断言里是 **11 文件 / 5 个 `.cpp`**（18 − 4 − 1 − 2 = 11；9 − 4 = 5）。理由：唯一引用者 `utils/genai_safetensors_compat.cpp:5,197` 已随 loaders 组撤销，迁移集合内 0 引用；其唯一导出 `convert_hf_bpe_tokenizer_to_ov()`（`:674`）是 HF-json→OV-IR 转换器，运行时不做 encode/decode。本 Phase 的 CMake 骨架与 yaml-cpp 接线**不受影响**。
- **不新增 genai 公共 API（D19）**。`ov::genai` 零增量；extension 对外入口 `ov_genai_query_extension` 的声明放在 extension 自己的头里。Phase 6 才会引入 host 内部 probe（`LLMPipeline` ctor body 内、`utils.cpp:497` 之前探测 `pipeline.yaml`），**Phase 2 不预留任何公共头**，`src/cpp/include/openvino/genai/` 保持 master 原样。

#### Gate 2

```bash
# OFF：与 master 完全一致
cmake -B build_off -DENABLE_OV_EXTENSION=OFF ... && cmake --build build_off -j$(nproc)
diff <(cat build_off/install_manifest.txt) <(cat master_install_manifest.txt)   # 空

# ON：能配置+构建（此时无业务源）
cmake -B build_on -DENABLE_OV_EXTENSION=ON -DOpenVINODeveloperPackage_DIR=/tmp/ov_ext/... ...
cmake --build build_on -j$(nproc)

# 错误路径
cmake -B build_bad -DENABLE_OV_EXTENSION=ON -DOpenVINODeveloperPackage_DIR=/tmp/ov_base/... ...
# 必须 FATAL_ERROR 且信息包含 "Rebuild OpenVINO with -DENABLE_OV_EXTENSION=ON"
```

**Gate 2 通过条件**：
- OFF 构建的 `install_manifest.txt` 与 `master_install_manifest.txt` `diff` 为空（完全一致）。
- ON 构建（链接 `/tmp/ov_ext`，即 fork_ov `ENABLE_OV_EXTENSION=ON`）配置成功且 `cmake --build` 通过。
- 错误路径（链接 `/tmp/ov_base`，即 OFF SDK）配置期 `FATAL_ERROR`，信息包含 `Rebuild OpenVINO with -DENABLE_OV_EXTENSION=ON`。
- `git submodule status thirdparty/yaml-cpp` 指向 `0.8.0` tag，且 `third-party-programs.txt` 含 yaml-cpp 条目。
- `src/cpp/include/openvino/genai/` 相对 master 无新增文件（D19）。

---
### Phase 3 — pipeline 引擎与 modeling 搬迁（6 天）

**目标**：把 dev 分支的 `ov::genai::experimental::{pipeline,modeling}` 迁入 extension、删掉 `experimental::` 这一段，并从 master 补齐 engine/utils/facade 与白名单模块（`loaders/` 不迁，见 D2/D18）。构建通过。

**拆成 4 个子步骤** 3.1 → 3.4，每步结束都要 `cmake --build` 通过。

#### 3.1 基线取用（落盘）

##### 3.1-0 modeling 同名文件裁决规则

dev 的 `src/cpp/src/experimental/modeling/**` 与 master 的 `src/cpp/src/modeling/**` 有 **38 个同名文件**。下表是逐文件内容比对的实测结果（比对时归一化了 namespace 行、SPDX 行与导出宏）：

| 分组 | 同名文件数 | 裁决 |
|---|---|---|
| `modeling/core/` | 5（`builder_context.cpp/.hpp`、`io_names.hpp`、`module.cpp/.hpp`） | **MASTER 胜** —— master 带 `OV_PIPELINE_MODELING_API`，dev 无宏 |
| `modeling/ops/` | 19 | **MASTER 整体胜**。19 个中 **14 个归一化后完全一致**；有差异的 **4 个**（`llm.cpp`、`nn.cpp`、`ops.cpp`、`precision.cpp`，**14 + 4 = 19 ✔**）严格是 MASTER 更新：`llm.cpp` 有 internal-RoPE 融合路径 + 可用的 `VLSDPA`（残留差异 135 行）、`nn.cpp` 的 `rms_norm` 用 `internal::RMS`（20 行）、`ops.cpp` 有 MoE/Gemm3 压缩路径 + `ops_moe.hpp`（194 行；master 481 行 vs dev 280 行）、`precision.cpp` 自带 `ov::DisableFP16Compression` rt_info 写入（15 行，dev 改为在链接期注入树外 `ov::disable_conversion`）。**dev 没有提供任何实质内容**。代价：这 3 个文件正是引入 `<ov_ops/...>` private 头的地方 —— "MASTER-NEWER"与"需要 OpenVINO developer package"是同一件事（见 R14 与 §3.4 的 `precision.cpp` 决策） |
| `modeling/weights/` | 6 | **MASTER 胜** —— 功能等价，master 有导出宏 |
| `modeling/utils/json_utils.hpp` | 1 | **MASTER 胜** —— 除 namespace 外完全一致 |
| `modeling/loaders/weight_name_mapper.*` | 2 | **不迁**（dev 副本不迁 + master 顶层 `loaders/` 也不迁）。`loaders/` 全目录在 D2 内 0 消费者，唯一使用者 `safetensors_utils/safetensors_weight_source.cpp` 同样不迁 |
| `modeling/safetensors_utils/` | 5 | **不迁**（dev 版与 master 版都不迁），理由见下 |

> **结论：38 个同名文件中 0 个 DEV-NEWER，一律取 master。**
> 规则：dev 与 master 同名文件一律取 master，唯一例外是"dev 独有、master 不存在"的文件（这些才从 dev 取）。

**`safetensors_utils/` / `loaders/` 一律不迁（remove）** —— 三条实测事实：

1. **不可构建**：`src/cpp/src/safetensors_utils/safetensors_modeling.cpp:7` include `gguf_utils/rtn_quantize.hpp`，该头只存在于 `thirdparty/openvino.genai/src/cpp/src/gguf_utils/`，在 D2 的复制源里没有出处；`:13` 还 include `modeling/models/qwen3/modeling_qwen3.hpp`（qwen3 不在白名单）。
2. **无消费者**：对 D2 集合同名 grep `safetensors_modeling.hpp` / `genai_safetensors_compat` / `model_ir_resolver` / `safetensors_loader` / `weight_name_mapper`，命中数 **0**。全仓唯一外部引用者是 `modeling/models/flashvsr/flashvsr_original_checkpoint.cpp`（R9 已判不迁）与 out-of-scope 的 `modules/utility/qwen3_asr/*`。
3. **master 顶层 `loaders/` 的唯一功能是喂 safetensors 权重**：13 个文件里 `safetensors_loader.cpp`、`model_builder.*`、`builtin_model_adapters.cpp` 全部围绕 `SafetensorsWeightSource` / `WeightFinalizer`；dev 分支根本没有 `src/cpp/src/loaders/`。⇒ 不留一个"半死"的 loader registry。

连带放弃 `utils/genai_safetensors_compat.{hpp,cpp}` 与 `utils/model_ir_resolver.{hpp,cpp}`（只为它们而存在），以及 `utils/hf_bpe_tokenizer_builder.{cpp,hpp}`（D18：`$SRC` 内唯一引用者是 `genai_safetensors_compat.cpp:5,197`，迁入集合内 0 引用）。`utils/` 落盘 **11 文件 / 5 个 `.cpp`**（算式见 §3.1-4）。

**`precision.cpp` 处置**：默认原样取 master（含 `ov::DisableFP16Compression` rt_info 写法），**不做**人工改写。评估点在 Gate 3：若 `-Wl,--no-undefined` 或 §6.3 符号闭包门禁报 `ov::DisableFP16Compression` / `ov::disable_conversion` 未解析，按 §3.4 末尾的"条件性改写"处理并登记；否则保持 master 原样。

**未来迁移**：若要迁回 `safetensors_utils` / `loaders`，必须同时带回 `gguf_utils/rtn_quantize.hpp` 与 `modeling/models/qwen3/`，并重新评估 R9（见附录 D R15）。

##### 3.1-1 选源规则（D17）

| 子系统 | 来源 |
|---|---|
| `engine/` `utils/` `facade/` | **pipeline.mx master**（完整、已验证）；`loaders/` 不在其列，整目录不迁 |
| `modules/`（白名单 6 项） | **dev 分支**（已剥离其它模型），含 `modules/generation/vae_decoder_module/` 取 dev 的 6 文件版（见 §3.1-5） |
| `modeling/`（通用 SDK） | **master**（`modeling/{core,ops,weights,utils,layers}` 全部；依据 §3.1-0，38 个同名文件 0 个 DEV-NEWER）。**不含** `modeling/{loaders,safetensors_utils,provider}` |
| `modeling/models/flashvsr/**`（26 文件） | **dev 分支**（分层结构是 dev 的改进；master 的扁平版另有 3 个不在 D2 的文件） |
| `include/` 公共头 | 按所属子系统同上 |
| `src/engine/utils/genai_streamer_types.hpp` | **master**（B0 从 `include/pipeline/engine/utils/` 迁出到 `src/engine/utils/`，dev 副本整份丢弃） |

dev 的 modeling 树里唯一真正需要的是 `models/flashvsr/**`（26 文件）；`core/ ops/ weights/ utils/` 四组全部取 master —— master 在这些分组上要么完全等价、要么（`ops/llm.cpp`、`ops/ops.cpp`、`ops/nn.cpp`）严格更新。

```bash
cd fork_genai
# 分支已在 Phase 0.1 创建，这里不建分支。只校验当前分支与 Phase 2 成果还在。
git branch --show-current                        # 必须输出 extension_path_genai；否则 git checkout extension_path_genai
git log --oneline -3                             # 应能看到 Phase 2 的 extension 骨架 + yaml-cpp commit
git checkout experimental_path_genai -- src/cpp/src/experimental tests/cpp/experimental
```

##### 3.1-2 Step 1：per-file 选源表

在 `extension/` 正式落盘前，先产出一张表：每个文件标注 `DEV` / `MASTER` / `BOTH-EQUAL` / `CONFLICT`。**CONFLICT 项必须逐个人工裁决**；但 §3.1-0 已把 `modeling/{core,ops,weights,utils}` 这 31 个同名文件实测裁决完毕（一律 MASTER），它们**不应再以 `CONFLICT` 出现**，出现即说明表生成脚本的比对口径（未归一化 namespace/SPDX/导出宏）有误。表格落到 `/tmp/dev_per_file_source_table.tsv`，列固定为 `extension 路径 <TAB> 来源(DEV/MASTER/BOTH-EQUAL) <TAB> master 相对路径`（master 相对路径形如 `src/cpp/src/utils/model_path_resolver.cpp`；`DEV` 行该列留空）。

这张表是 §3.2 两遍 Pass 的 `$DEVFILES` / `$MASTERFILES` 的唯一来源，因此必须覆盖下列全部路径形态，缺一行就会在 Pass 阶段变成 `NO-MASTER-PATH` / 漏改：

1. `src/{engine,utils,facade}/**`（master 主战场；`loaders/` 不在其列）
2. `src/modules/io/md_io.{cpp,hpp}`、`src/modules/utility/loop_module/**`（master 来源，但不在 `src/{engine,utils,facade}` 下 —— 目录 glob 取不到）
3. `src/modeling/layers/**`（master）。`src/safetensors_utils/**` 不迁，不入表
4. `src/modeling/**`：`core → 根` 上提后的新路径（`src/modeling/builder_context.hpp` 等 5 个，来源 **MASTER**），以及 master 的 `src/modeling/{ops,weights,utils,layers}/**`；dev 只贡献 `src/modeling/models/flashvsr/**`（26 文件）。同名文件一律标 `MASTER`，不要标 `CONFLICT`
5. `src/{modules/generation,modules/preprocess,modules/utility/models}/**`（dev 白名单）—— `modules/generation/vae_decoder_module/` 取 dev 的 6 文件（3 `.cpp` + 3 `.hpp`）
6. `include/openvino/genai/pipeline/**`：B0 复制的 **20 个** master 公共头标 `MASTER`（附 `src/cpp/include/pipeline/...` 路径），dev 的 3 个 facade 头标 `DEV`（目录内最终 22 个文件，见附录 B.4a）
7. `tests/**`（14 个 dev 测试）标 `DEV` —— Pass A 的 `DEVFILES` 会自动补上 `find tests`，第 7 类可省略但仍建议入表，便于 `uncovered_ext_files` 自检为 0

§3.2 Pass B 的花括号核对按此表回查 master 路径。

##### 3.1-3 Step 2：落盘命令

> **顺序陷阱**：先把 dev 内容落到目标位置，再用 master 内容覆盖 engine/utils。但 `cp -r` **不会删除** dev 版本里多出来的文件（dev 的 `experimental/pipeline/utils/`（22 文件）与 master 的 `utils/`(18)+`engine/utils/`(29) 布局不同，且目标树里不存在 `pipeline/utils/`）。因此 `cp -r` 之后必须做**孤儿文件清理**，否则会同时存在两套 utils。

> **临时区必须建在仓库内**：`git mv <path> /tmp/...` 会因目标不在工作树而失败。用 `.dev_scratch/`（先写入 `.gitignore`），搬运用 `cp -r`，最终落位后 `rm -rf` 删除 scratch。

```bash
cd fork_genai
EXT=src/cpp/src/extension
SRC=/home/wanglei/code/openvino.pipeline.mx      # pipeline.mx master 工作树（只读来源）
SCR=.dev_scratch                                 # 仓库内临时区；不入库
mkdir -p $EXT/src $EXT/include/openvino/genai $EXT/tests $SCR
grep -qxF "/$SCR/" .gitignore || echo "/$SCR/" >> .gitignore

# (a) 先把 dev 内容整体挪到 scratch（cp 而非 git mv：git mv 不能出仓库）
cp -r src/cpp/src/experimental/pipeline  $SCR/dev_pipeline
cp -r src/cpp/src/experimental/modeling  $SCR/dev_modeling
cp -r src/cpp/src/experimental/include   $SCR/dev_include
cp -r src/cpp/src/experimental/tools     $SCR/dev_tools      # ← 必须搬：E2E 依赖 export_flashvsr_bundle
cp -r tests/cpp/experimental             $SCR/dev_tests

# (a2) §3.1-0 冲突清理：把 scratch 里与 master 同名的 dev 旧副本全部删掉，只留 dev 独有的部分。
#      dev modeling 共 64 文件 = core 5 + loaders 2 + models 26 + ops 19 + safetensors_utils 5 + utils 1 + weights 6
#      → 删掉 38 个（core 5 + loaders 2 + ops 19 + safetensors_utils 5 + utils 1 + weights 6）
#      → 只剩 models/flashvsr/** 26 个（64 − 38 = 26）
#      loaders/ 与 safetensors_utils/ 的 dev 副本照样删 —— 它们在本计划里没有任何落盘来源。
rm -rf $SCR/dev_modeling/core \
       $SCR/dev_modeling/ops \
       $SCR/dev_modeling/weights \
       $SCR/dev_modeling/utils \
       $SCR/dev_modeling/loaders \
       $SCR/dev_modeling/safetensors_utils
find $SCR/dev_modeling -type f | wc -l        # 26（只剩 models/flashvsr/**）
find $SCR/dev_modeling -maxdepth 1 -mindepth 1 -type d   # 只应输出 $SCR/dev_modeling/models

# 原地清理 dev 来源，避免最后两步同时存在两份 experimental 树
git rm -r --cached src/cpp/src/experimental/pipeline src/cpp/src/experimental/modeling \
             src/cpp/src/experimental/include src/cpp/src/experimental/tools tests/cpp/experimental
rm -rf src/cpp/src/experimental/pipeline src/cpp/src/experimental/modeling \
       src/cpp/src/experimental/include src/cpp/src/experimental/tools tests/cpp/experimental

# (b) 落位：dev 来源（D17：modules / FlashVSR modeling / 公共头 / 测试）
mkdir -p $EXT/src/modeling $EXT/src/modules $EXT/src/modules/utility/models $EXT/include/openvino/genai $EXT/tests
cp -r $SCR/dev_modeling/.           $EXT/src/modeling/
mkdir -p $EXT/src/modules/generation $EXT/src/modules/preprocess
cp -r $SCR/dev_pipeline/modules/generation/denoiser_loop_module     $EXT/src/modules/generation/
cp -r $SCR/dev_pipeline/modules/generation/vae_decoder_module       $EXT/src/modules/generation/   # §3.1-5：取 DEV
cp -r $SCR/dev_pipeline/modules/preprocess/video_preprocess_module  $EXT/src/modules/preprocess/
cp -r $SCR/dev_pipeline/modules/utility/models/flashvsr             $EXT/src/modules/utility/models/flashvsr
cp -r $SCR/dev_include/.            $EXT/include/
cp -r $SCR/dev_tests/.              $EXT/tests/
# tools/：只搬 export_bundle_utils.{cpp,hpp}；export_flashvsr_ir.cpp 是带 main() 的 CLI，会与测试 exe 冲突
mkdir -p $EXT/src/tools
cp $SCR/dev_tools/export_bundle_utils.cpp $SCR/dev_tools/export_bundle_utils.hpp $EXT/src/tools/
# 公共头的落点按 §3.2 A2 的 include 映射：include/openvino/genai/experimental/*.hpp → include/openvino/genai/pipeline/facade/
mkdir -p $EXT/include/openvino/genai/pipeline/facade
mv $EXT/include/openvino/genai/experimental/pipeline.hpp \
   $EXT/include/openvino/genai/experimental/video2video_pipeline.hpp \
   $EXT/include/openvino/genai/experimental/video_streamer.hpp $EXT/include/openvino/genai/pipeline/facade/
rmdir $EXT/include/openvino/genai/experimental 2>/dev/null || true

# (c) 落位：master 来源（engine / utils / facade）
cp -r $SRC/src/cpp/src/engine   $EXT/src/
cp -r $SRC/src/cpp/src/utils    $EXT/src/
# `loaders/`【不迁】：D2 内 0 消费者，且它自身不可构建 —— 旧命令 `cp -r $SRC/src/cpp/src/loaders $EXT/src/` 已删除。
# facade：dev 的 facade 在 scratch 里，必须先落位，否则下面 cp 的 5 个 master 文件会把目录建空
mkdir -p $EXT/src/facade
cp -r $SCR/dev_pipeline/facade/.    $EXT/src/facade/
# 不拷 genai_facade_base.hpp —— 它 include backend_genai_pkg/proxy/worker_client.hpp 与 facade/genai_adapters.hpp，
# D2 范围内无人引用；拷进来 Gate 3 的 backend_genai_pkg grep 必然失败。
cp $SRC/src/cpp/src/facade/direct_facade.cpp \
   $SRC/src/cpp/src/facade/direct_facade.hpp \
   $SRC/src/cpp/src/facade/direct_facade_internal.hpp \
   $SRC/src/cpp/src/facade/facade_base.cpp \
   $SRC/src/cpp/src/facade/facade_base.hpp $EXT/src/facade/

# (d) 白名单第 5、6 项取 master
cp -r $SRC/src/cpp/src/modules/io                  $EXT/src/modules/       # md_io 取 master
cp -r $SRC/src/cpp/src/modules/utility/loop_module $EXT/src/modules/utility/

# (c2) logger：取 DEV 的 pipeline_logger.hpp，删掉 master 的 logger.{hpp,cpp}
#   三条原因（缺一条都会静默出错）：
#   1) DEV 的 7 个文件 include "engine/core/pipeline_logger.hpp"，而本步从未复制该文件
#      （denoiser_loop_module ×2、vae_decoder_module ×3、video_preprocess_module ×2，全部 DEV 来源）
#   2) `cp -r engine` 把 master 的 engine/core/logger.{hpp,cpp} 带进来了
#   3) DEV shim 第 14 行是同目录相对 include `#include "logger.hpp"`；若 master 的 logger.hpp 留在同目录，
#      这一行会解析到 master 版 → PIPELINE_* 宏重复定义、GENAI_INFO/WARN/ERR/DEBUG 全无定义
#   `"engine/core/logger.hpp"` 落盘计数（(c)+(d) 复制完成、未删任何文件时）：15 个文件，
#     含两个"本步即将删除"的 logger.cpp 与 modeling_provider_bridge.cpp ⇒ 重写作用集 = 15 − 2 = 13
#   本节顺序必须严格是 1 → 2 → 3。
# 1) 复制 DEV 的 shim 到与 master 同名落点
cp $SCR/dev_pipeline/engine/core/pipeline_logger.hpp $EXT/src/engine/core/pipeline_logger.hpp
test -f $EXT/src/engine/core/pipeline_logger.hpp && echo OK-pipeline-logger
# 2) 删掉 master 的 logger.{hpp,cpp}
rm -f $EXT/src/engine/core/logger.hpp $EXT/src/engine/core/logger.cpp
test ! -f $EXT/src/engine/core/logger.hpp && test ! -f $EXT/src/engine/core/logger.cpp && echo OK-no-master-logger
# 3) 把树内所有 `#include "engine/core/logger.hpp"` 改指向 shim
#    此刻（bridge.cpp 仍在）作用集 = 14；它随后在 (d2)-7b 整文件删除，终态消费者 = 13
perl -pi -e 's#"engine/core/logger\.hpp"#"engine/core/pipeline_logger.hpp"#g' \
     $(grep -rl '#include "engine/core/logger.hpp"' $EXT/src $EXT/include $EXT/tests)
grep -rn '#include "engine/core/logger.hpp"' $EXT/src $EXT/include $EXT/tests | wc -l   # == 0
grep -rl '#include "engine/core/pipeline_logger.hpp"' $EXT/src | wc -l                  # == 14（含 bridge.cpp）
#    `"logger.hpp"`（裸名）必须只出现在 shim 自身与 master 的 dynamic_weights.cpp / pipeline_impl.cpp
grep -rn '#include "logger\.hpp"' $EXT/src
```

```bash
# (d2) 物理布局对齐 + §3.1-0 第三路裁剪：master 的 modeling 来源
#  1) modeling/{ops,weights,utils}：取 master 整目录
cp -r $SRC/src/cpp/src/modeling/ops     $EXT/src/modeling/     # 24 文件（含 ops_moe.hpp）
cp -r $SRC/src/cpp/src/modeling/weights $EXT/src/modeling/     # 12 文件（含 quantization_config.hpp）
cp -r $SRC/src/cpp/src/modeling/utils   $EXT/src/modeling/     # 5 文件（json_utils.hpp 是 master 版）
#  2) modeling/core/* → modeling/*  （A2：不再有 core/）
cp $SRC/src/cpp/src/modeling/builder_context.cpp \
   $SRC/src/cpp/src/modeling/builder_context.hpp \
   $SRC/src/cpp/src/modeling/io_names.hpp \
   $SRC/src/cpp/src/modeling/module.cpp \
   $SRC/src/cpp/src/modeling/module.hpp $EXT/src/modeling/
#  2b) modeling/visibility.hpp 必须一起复制 —— OV_PIPELINE_MODELING_API 的唯一定义点，
#      目标树里有 19 个文件以 `#include "modeling/visibility.hpp"` 引用它
cp $SRC/src/cpp/src/modeling/visibility.hpp $EXT/src/modeling/
test -f $EXT/src/modeling/visibility.hpp
#  3) ops_moe.hpp 必须随 master 的 ops.cpp 一起迁（master ops.cpp:5 硬依赖）
ls $EXT/src/modeling/ops/ops_moe.hpp
#  4) safetensors_utils【不迁】—— 见 §3.1-0 三条事实
#  4b) utils/ 内只为 safetensors_utils 而存在的 4 个文件 + D18 的 hf_bpe 两文件一起删
rm -f $EXT/src/utils/genai_safetensors_compat.cpp $EXT/src/utils/genai_safetensors_compat.hpp \
      $EXT/src/utils/model_ir_resolver.cpp       $EXT/src/utils/model_ir_resolver.hpp \
      $EXT/src/utils/hf_bpe_tokenizer_builder.cpp $EXT/src/utils/hf_bpe_tokenizer_builder.hpp
#  5) modeling/layers：dev 完全没有（0 文件），从 master 补
cp -r $SRC/src/cpp/src/modeling/layers $EXT/src/modeling/
#  6) modeling/loaders/：两边都不落盘，断言不存在
test ! -d $EXT/src/modeling/loaders && echo OK-no-dev-loaders
test ! -d $EXT/src/loaders         && echo OK-no-loaders-subtree
#  7) 明确不迁 modeling/provider/
#  7b) engine/backend/modeling_provider_bridge.cpp 必须从磁盘上删掉（它 include modeling/provider/*）
#      只删 .cpp：.hpp 必须保留（engine/registry/provider_module_cache.cpp:32 include 它）
rm -f $EXT/src/engine/backend/modeling_provider_bridge.cpp
test ! -f $EXT/src/engine/backend/modeling_provider_bridge.cpp && echo OK-no-modeling-provider-bridge
test -f $EXT/src/engine/backend/modeling_provider_bridge.hpp   && echo OK-bridge-header-kept
#      复核 (c2)-3 的终态计数：shim 消费者 = 13
grep -rl '#include "engine/core/pipeline_logger.hpp"' $EXT/src | wc -l                 # == 13
grep -rn '#include "engine/core/logger.hpp"' $EXT/src | wc -l                          # == 0

# (e) 删除 scratch 并确认
rm -rf $SCR
```

##### 3.1-4 布局对齐门禁

Step 2 结束时以下检查必须全绿：

```bash
# §3.1-0 冲突清理真的发生了吗？不得存在 dev 的旧副本：master 的 ops.cpp 是 481 行，dev 的是 280 行
[ "$(wc -l < $EXT/src/modeling/ops/ops.cpp)" -gt 400 ] && echo OK-ops
[ ! -d $EXT/src/modeling/core ] && echo OK-no-core
[ ! -d $EXT/src/modeling/loaders ] && echo OK-no-dev-loaders
grep -q 'OV_PIPELINE_MODELING_API' $EXT/src/modeling/module.hpp && echo OK-macro
# ops_moe.hpp：master ops.cpp 的硬依赖
ls $EXT/src/modeling/ops/ops_moe.hpp && grep -c 'ops_moe.hpp' $EXT/src/modeling/ops/ops.cpp      # 存在 + 1
test ! -d $EXT/src/modeling/core && echo OK-core-lifted
# safetensors_utils / loaders 一律不迁
test ! -d $EXT/src/safetensors_utils && echo OK-no-safetensors-utils
test ! -d $EXT/src/loaders && echo OK-no-loaders
find $EXT/src/modeling/layers -type f | wc -l                      # 8
test ! -d $EXT/src/modeling/provider && echo OK-no-provider
test ! -f $EXT/src/facade/genai_facade_base.hpp && echo OK-no-genai-facade-base
ls $EXT/src/modeling/{builder_context,module}.hpp | wc -l          # 2（已上提到 modeling/）
# modeling/visibility.hpp：OV_PIPELINE_MODELING_API 的唯一定义点，19 个树内 include 全靠它
test -f $EXT/src/modeling/visibility.hpp && echo OK-modeling-visibility
grep -q 'OV_PIPELINE_MODELING_API' $EXT/src/modeling/visibility.hpp && echo OK-visibility-macro
grep -rln '#include "modeling/visibility.hpp"' $EXT/src | wc -l    # 19
find $EXT/src/modeling/models/flashvsr -type f | wc -l             # 26（唯一的 dev modeling 来源）
# utils/ 落盘：11 文件 / 5 个 .cpp
find $EXT/src/utils -maxdepth 1 -type f | wc -l                    # 11
find $EXT/src/utils -maxdepth 1 -name '*.cpp' | wc -l              # 4
# 算式：18 − 4(safetensors_compat + model_ir_resolver) − 1(shim) − 2(hf_bpe_tokenizer_builder) = 11
#       9 − 4 = 5（被删的 4 个均为 .cpp，各 1 个）
test ! -f $EXT/src/utils/genai_safetensors_compat.hpp && echo OK-no-genai-safetensors-compat
test ! -f $EXT/src/utils/model_ir_resolver.hpp && echo OK-no-model-ir-resolver
test ! -f $EXT/src/utils/hf_bpe_tokenizer_builder.hpp && echo OK-no-hf-bpe-tokenizer-builder
# logger：DEV shim 在位 / master logger.* 已删 / include 已改写
test -f $EXT/src/engine/core/pipeline_logger.hpp && echo OK-pipeline-logger-present
test ! -f $EXT/src/engine/core/logger.hpp && echo OK-no-master-logger-hpp
test ! -f $EXT/src/engine/core/logger.cpp && echo OK-no-master-logger-cpp
grep -rn '"engine/core/logger.hpp"' $EXT/src $EXT/include $EXT/tests | wc -l        # == 0
grep -rl '"engine/core/pipeline_logger.hpp"' $EXT/src | wc -l                       # == 13
grep -c '^#include "logger.hpp"' $EXT/src/engine/core/pipeline_logger.hpp           # == 1
# modeling_provider_bridge.cpp：manifest 排除之外，磁盘上也必须删掉
test ! -f $EXT/src/engine/backend/modeling_provider_bridge.cpp && echo OK-no-modeling-provider-bridge
test -f $EXT/src/engine/backend/modeling_provider_bridge.hpp && echo OK-bridge-header-kept
#    ↑ 头文件必须保留：engine/registry/provider_module_cache.cpp:32 include 它
#      （只用到 ProviderModuleLoadResult 的定义；符号由 §3.5 新增的 modeling_provider_bridge_stub.cpp 提供）

# 落盘验证：scratch 已清除
test ! -d .dev_scratch && echo OK
```

##### 3.1-5 VAE 模块裁决：取 DEV

同名路径下是**两个不同的模块**：

| | dev `experimental/pipeline/modules/generation/vae_decoder_module/` | master `src/cpp/src/modules/generation/vae_decoder_module/` |
|---|---|---|
| 文件数 | **6**（`vae_decoder_module.{cpp,hpp}` + `models/flashvsr{,_tc_decoder}.{cpp,hpp}`） | **18**（同名 6 + `models/{autoencoder_kl,autoencoder_kl_wan,minimax_h3,minimax_h3_video_vae,wan21,zimage}.{cpp,hpp}` + `sources.cmake`） |
| `vae_decoder_module.cpp` | **109 行**；`:4-9` 只 include `models/flashvsr.hpp`（+ `pipeline_logger`/`module_factory`/`profiler`） | **189 行**；`:11-14` include `models/{flashvsr,minimax_h3,wan21,zimage}.hpp`，`specs()` 表里 4 个 `Specs::entry<>`（ZImage/WAN21/MiniMaxH3/FlashVSR） |
| `create()` | `desc->is_model_type("flashvsr")` 单一分支，否则 `OPENVINO_THROW` | `specs().create(...)`，按 4 个 specialization 分派（`ModelSpecializations` + `UnknownPolicy::THROW`） |
| `get_spec` / 端口 | `static get_spec()`（无参）；输出 `video`，参数只有 `model_path` | `get_spec(model_type)`；`build_common_spec()` 输出 `image`+`video`，参数含 `enable_postprocess` |

**决策：取 DEV。** master 的另外 3 个分支（`zimage`/`wan21`/`minimax_h3`）与 `autoencoder_kl*`/`minimax_h3_video_vae*` 一律不迁 —— 取 master 版等于把这些模型家族重新引入，直接违反 D2/D16。dev 版自洽于 dev 的 engine，A0-1 + A2 之后命名空间落到 `ov::genai::pipeline`，与 B2/B3/B4 改出的 engine 命名空间一致。

**契约补充（命名空间一致 ≠ 契约一致）**：dev 模块依赖两个 master 的 `ModuleSpec` / `IBaseModule` 上不存在的东西：

| 依赖 | dev 侧 | master 侧 | 引用点 |
|---|---|---|---|
| `ModuleSpec::extended(const ModuleSpec&)` | 有（`module_spec.hpp:65`，带碰撞断言的合并） | **无**（只有 `with_identity`，`:49`） | `denoiser_loop_module/models/flashvsr.cpp:442`、`vae_decoder_module/models/flashvsr.cpp:103` |
| `static const ModuleSpec& get_spec()`（无参） | 有 | **无**；master 是 `get_spec(const std::string& model_type = {})`（`denoiser_loop_module.hpp:49`） | 同上两处 + `denoiser_loop_module.cpp:34,54,61` |

不补这两项，Phase 3 结束时两个模块必然编译失败（`'extended' is not a member of 'ov::genai::pipeline::ModuleSpec'`、`no matching function for call to get_spec()`）：

- **(i) `extended()`**：A0-1 之后在 `engine/schema/module_spec.hpp` 上打补丁，把 dev 的实现（`module_spec.hpp:60-100`，逐字）并入 master 的 `ModuleSpec`。它是纯增量成员（不改既有签名、非虚），与 R-05 的 "NEW virtual must be APPENDED" 无关。
- **(ii) `get_spec()` 无参**：**不要**改 master 的 `get_spec(model_type)`（`specs()`/`ModelSpecializations` 机制依赖那个参数）。改为给两个白名单模块各加一个无参重载 `static const ModuleSpec& get_spec() { return get_spec({}); }`，2 个文件各 1 行。
- **(iii) 门禁**：Phase 3 构建后，`grep -rn '\.extended(' $EXT/src | wc -l` 必须 == 2 且两处编译通过；`ModuleSpecExtended.*` 已在 §5 的 gtest filter 里，**必须确认该测试真的覆盖到无参 `get_spec`**，否则 filter 里的名字是空跑。

**明确 NOT migrated（master `vae_decoder_module/` 独有的 12 个文件 + `sources.cmake`）**：`models/autoencoder_kl.{cpp,hpp}`、`models/autoencoder_kl_wan.{cpp,hpp}`、`models/minimax_h3.{cpp,hpp}`、`models/minimax_h3_video_vae.{cpp,hpp}`、`models/wan21.{cpp,hpp}`、`models/zimage.{cpp,hpp}`，以及 `sources.cmake`（extension 的模块源不走 `sources.cmake`）。

**兼容性摘要（详见 B5）**：dev `models/flashvsr.hpp:6` include `experimental/pipeline/utils/genai_streamer_types.hpp` → A2 映射到 **`engine/utils/genai_streamer_types.hpp`**（B0 迁入的落点）。该头的内容由 master 提供、引用来自 dev —— "引用取 DEV、声明取 MASTER"。`port_type_check.*` 取 **MASTER**（dev 24 个 `case DataType::` vs master 31 个），其 `:71`/`:83` 由 B4′ 改成 `ov::genai::pipeline::{Audio,Video}StreamerVariant`，与模块侧裸名同一类型。

**VAE 门禁（在上面的布局对齐门禁之后追加）**：

```bash
# (1) 模块文件集必须严格等于 dev 的 6 个文件（多一个都说明混入了 master 的其它模型分支）
find $EXT/src/modules/generation/vae_decoder_module -type f | sort | tee /tmp/vae_files.txt
wc -l < /tmp/vae_files.txt                                                        # == 6
grep -cE '^.*/models/(autoencoder_kl|autoencoder_kl_wan|minimax_h3|minimax_h3_video_vae|wan21|zimage)\.(cpp|hpp)$' /tmp/vae_files.txt   # == 0
test ! -f $EXT/src/modules/generation/vae_decoder_module/sources.cmake && echo OK-no-sources-cmake
# (2) .cpp 必须是 dev 的 109 行版（master 是 189 行）
[ "$(wc -l < $EXT/src/modules/generation/vae_decoder_module/vae_decoder_module.cpp)" -lt 150 ] && echo OK-dev-vae-cpp
grep -c 'models/minimax_h3.hpp\|models/wan21.hpp\|models/zimage.hpp' $EXT/src/modules/generation/vae_decoder_module/vae_decoder_module.cpp   # == 0
grep -c 'VAEDecoderModule_ZImage\|VAEDecoderModule_WAN21\|VAEDecoderModule_MiniMaxH3' $EXT/src/modules/generation/vae_decoder_module/vae_decoder_module.cpp   # == 0
# (3) 注册集合仍是 D13 的 6 个类名
#     dev `experimental/pipeline/modules/` 有 5 个注册点（io/md_io.cpp 一个文件里注册 Parameter + Result 两个）
grep -rn 'PIPELINE_REGISTER_MODULE' $EXT/src/modules/generation/vae_decoder_module | wc -l   # == 1（VAEDecoderModule）
grep -rho 'PIPELINE_REGISTER_MODULE[A-Z_]*(\([A-Za-z_]*\)' $EXT/src/modules | sed -E 's/.*\((.*)\)/\1/' | sort -u | tee /tmp/reg_classes.txt
wc -l < /tmp/reg_classes.txt                                                              # == 6
# (4) 整个 extension 内不得出现其它模型家族的 VAE 实现
grep -rn 'autoencoder_kl\|minimax_h3_video_vae\|VAEDecoderModule_ZImage' $EXT/src | wc -l     # == 0
```

> **`cp -r` 的已知泄漏**：`utils/` 会带入 `genai_hidden_symbols_shim.cpp`（`genai_safetensors_compat.*`、`model_ir_resolver.*`、`hf_bpe_tokenizer_builder.*` 已在 (d2)-4b 删除）。复制后立即删除：
> ```bash
> rm -f $EXT/src/utils/genai_hidden_symbols_shim.cpp
> ```

> **落盘前路径核对（勿照抄猜测的目录名）**：
> - 白名单第 4 项在 dev 上**不是** `modules/utility/flashvsr/`，而是 `pipeline/modules/utility/models/flashvsr/video_geometry.hpp`；第 3 项是 `preprocess/video_preprocess_module`（**不是** `vision_preprocess_module`）。第 1、2 项为 `generation/denoiser_loop_module`、`generation/vae_decoder_module`。第 5 项 `modules/io/`（master）、第 6 项 `modules/utility/loop_module/`（master）。
> - dev 的 `src/cpp/src/experimental/tools/` 含 3 个文件：`export_bundle_utils.{cpp,hpp}`（**必须迁**，E2E 在 `:30` include 并在 `:504`/`:684` 调用 `models::export_flashvsr_bundle`）与 `export_flashvsr_ir.cpp`（**不迁**，它有 `main()`）。落点 `$EXT/src/tools/`，include 前缀按 §3.2 Pass A2 映射 `experimental/tools` → `tools/`（内部头，**不带** `openvino/genai/`）。
> - master 侧确认存在：`src/cpp/src/{engine,utils,facade,modules/io,modules/utility/loop_module}`，`facade/` 下 6 个文件均存在。

#### 3.1b 实测基线差异

**dev 分支 namespace 形态（改名起点必须据此）**：

| 形态 | 行数 | 文件数 |
|---|---|---|
| `namespace ov::genai::experimental::pipeline` | 100 | 65 |
| `namespace ov::genai::experimental::modeling` | 136 | 65 |
| `namespace experimental {` | **0** | **0** |
| `ov::genai::experimental::` 限定引用 | 339 | 131 |

→ dev 已是 `ov::genai::experimental::` 形态，改名只需删掉 `experimental::` 这一段，不需要从 `ov::pipeline` 起改。**改名的唯一权威做法是 §3.2 的 Pass A + Pass B**；本小节只保留基线差距作为选源依据。

**dev 相对 master 的实际差距（D2 边界内）**：

| 子系统 | dev | master | 结论 |
|---|---|---|---|
| `engine/` | 27 文件 | **96 文件**（实测） | **取 master**。dev 缺 `backend/`(13)、`plugin/`(5)、`environment/`(3)、`logger`、`bounded_thread_pool`、`request_driven_module`、`resource_cache`、`tensor_stream`、`percentile_utils`、`version.cpp` |
| `facade/` | 2 文件（experimental facade） | 29 文件 | **取 master**。dev 的 2 个文件与 master 的 `direct_facade*`/`facade_base*` **零等价**；`direct_facade.*`、`facade_base.*`、`genai_facade_base.hpp` 在 dev 上**不存在** |
| `utils/` | 22 文件 | 18 文件 + `engine/utils/`（31 文件） | **取 master，剔除 4 个只为 safetensors 而存在的文件 → 落盘 11 文件 / 5 `.cpp`**（见 §3.1-4 算式）。dev 的 utils 需按 master 拆成 `utils/` 与 `engine/utils/` 两处（dev 混在一起）。21 个 dev 文件从 dev 复制（13 → `engine/utils/`，8 → `utils/`），`genai_streamer_types.hpp` 由 B0 从 master 公共头迁到 `engine/utils/`；`port_type_check.*` 判 MASTER。逐文件表见 §3.2 utils 拆分注记 |
| `loaders/` | 0 文件 | 13 文件 | **不迁**。dev 完全没有；master 的 13 个文件全部服务于 safetensors 权重加载，且 D2 集合内 0 消费者 |
| `modules/` | 17 文件（白名单内） | 281 文件 | **取 dev**，但 `md_io.*` 落后 master 82 行 → 取 master 版 |
| `modeling/core/` | 5 | master 在**根** `modeling/` | 路径不同：dev `modeling/core/X` → 目标放 `modeling/X`。**内容取 MASTER 上提后的 5 个文件** |
| `modeling/layers/` | **0** | 8 | **从 master 补，整目录取 master** |
| `modeling/ops/` | 19 | 24 | **MASTER-NEWER —— 整目录取 master**：14 个完全一致，4 个严格更新（`llm.cpp` 135 行残留差异、`ops.cpp` 194 行，481 vs 280、`nn.cpp` 20 行、`precision.cpp` 15 行）；`ops_moe.hpp` 是 master `ops.cpp:5` 的硬依赖 |
| `modeling/weights/` | 6 | 12 | **MASTER 胜 —— 整目录取 master**（多出的 6 个含 `quantization_config.hpp`） |
| `modeling/provider/` | **0** | 9 | **dev 完全没有** → FlashVSR 不用 provider ⇒ **不迁** |
| `modeling/safetensors_utils/` | 5（在 modeling 内） | 14 文件（顶层 `src/cpp/src/safetensors_utils/`） | **不迁（dev 与 master 都不迁）**，见 §3.1-0 |
| `modeling/loaders/` | 2（`weight_name_mapper.*`） | 2（在顶层 `src/cpp/src/loaders/`） | **两边都不落盘** → 目录不存在 |
| `modeling/utils/` | 1（`json_utils.hpp`） | 5 | **MASTER 胜**（`json_utils.hpp` 除 namespace 外完全一致） |
| `modeling/models/flashvsr/` | 26（`builder/ contract/ runtime/` 三层） | 29（**扁平**） | **取 dev**（分层结构是 dev 的改进）；master 独有 `flashvsr_original_checkpoint.*`、`flashvsr_pipeline.*`、`flashvsr_ring_cache_manager.*`、`flashvsr_streaming_runtime.*`、`ir_stems.hpp` 不迁 |

**必须补进 dev 基线的缺失项（D2 边界内，缺一即编译失败）**：

- `facade/direct_facade.*`、`facade_base.*`（master）。**`genai_facade_base.hpp` 不迁**（include `backend_genai_pkg/proxy/worker_client.hpp` + `facade/genai_adapters.hpp`，已入 A′.1 `DENY`）
- `modules/utility/loop_module/`（master，dev 上**不存在**）
- `modules/io/md_io.*`（master 版，dev 落后 82 行）
- `modeling/layers/`（master，dev 缺）+ `modeling/{ops,weights,utils}/` 整目录（master；dev 的 19+6+1 个同名文件全部是旧副本）
- `modeling/ops/ops_moe.hpp`（master，`ops.cpp:5` 的硬依赖）—— 与 `nn.cpp`、`llm.cpp` 一起构成 **3 文件 / 4 个 private 头**（`<ov_ops/moe_compressed.hpp>`、`<ov_ops/rms.hpp>`、`<ov_ops/rotary_positional_embeddings.hpp>`、`<ov_ops/vl_sdpa.hpp>`），整个 `modeling/ops/` 分组都需要 `openvino::core::dev`，见附录 D **R14**
- `engine/` 全部 **96 文件**（master）

**明确不迁**：`modeling/provider/`、dev 的 `modeling/{core,ops,weights,utils}/` 四个分组、`safetensors_utils/` 与 `loaders/`（dev 与 master 都不迁）、`modeling/layers` 中 FlashVSR 用不到的层（`layers/` 本身整目录取 master）。

**FlashVSR E2E（重要）**：dev 的 `tests/cpp/experimental/test_flashvsr_pipeline_e2e.cpp`（822 行）**完全合成** —— 用 `FakeSource` + `models::export_flashvsr_bundle(...)` 写临时目录，**不读 data.mx，不 readenv，不 skip**。5 个测试：`CpuDenseModeEndToEnd`(:327)、`BlockSparseModelFailsFastOnCpu`(:421)、`ExperimentalOpset1DeserializesWithoutExtension`(:449)、`CpuDenseModeRealGenerate`(:484)、`ScaleOverrideChangesOutputResolution`(:664)。

→ 这才是 E2E 的正确载体（`real_model/e2e_tests/` 下没有 gtest）。

#### 3.2 改名 Pass A（机械，不改语义）

Pass A 处理 dev 源，分两段：**A 段**改写"限定引用"（`ov::genai::experimental::` 归零）与"include 路径"（`experimental/` 段删除 + 公共头映射）；**B 段**处理"裸顶层 `namespace` 块"的归属。顺序不可交换 —— B 段的陈述式改名依赖 A 段已把 include 路径统一到目标树真实存在的目录。

```bash
cd fork_genai/src/cpp/src/extension             # $EXT（B0 已把公共头复制到 include/openvino/genai/pipeline/）
TBL=/tmp/dev_per_file_source_table.tsv          # §3.1 Step 1 产出：col1=extension 路径, col2=DEV|MASTER|BOTH-EQUAL, col3=master 相对路径

# DEV 侧：选源表里的 DEV/BOTH-EQUAL + 全部 dev 测试
DEVFILES=$( { awk -F'\t' '$2=="DEV" || $2=="BOTH-EQUAL" {print $1}' "$TBL";
              find tests -type f \( -name '*.cpp' -o -name '*.hpp' \); } | sort -u )
# MASTER 侧：选源表里的 MASTER/BOTH-EQUAL（含 modules/io、loop_module、modeling/layers；不含已整组不迁的 safetensors_utils/loaders）
MASTERFILES=$(awk -F'\t' '$2=="MASTER" || $2=="BOTH-EQUAL" {print $1}' "$TBL" | sort -u)
#   + B0 复制进来的公共头（选源表漏收时的兜底，保证 B2/B3/B4/B5 的作用集完整）
MASTERFILES=$( { echo "$MASTERFILES"; find include/openvino/genai/pipeline -type f \( -name '*.hpp' -o -name '*.h' \); } | sort -u )
grep -c '^include/openvino/genai/pipeline/' "$TBL"   # 应 ≥ 18；为 0 说明选源表没收录公共头（兜底已生效，但要修表）

# 自检：两侧并集必须覆盖 extension 下全部源文件（无遗漏、无重叠）
find src include tests -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \) | sort > /tmp/all_ext_files.txt
comm -23 /tmp/all_ext_files.txt <( { echo "$DEVFILES"; echo "$MASTERFILES"; } | sort -u ) \
  | tee /tmp/uncovered_ext_files.txt
wc -l < /tmp/uncovered_ext_files.txt     # 必须 0，否则选源表缺项 → 停止并补表
```

##### 3.2-A0 限定引用改写（`experimental::` 归零）

dev 有 **386 行 / 131 文件**含 `ov::genai::experimental::` 限定引用，其中大量是非声明位置（`.cpp` 内调用、typedef、返回类型、trailing comment）。A0 是 Pass A 的第一步，必须先于 A1/A2；否则 `3.2b(b)` 的 `experimental::` 门禁不可能通过。

```bash
# A0-1: 嵌套形态（pipeline / modeling 两段命名空间本体与限定引用一并去掉 experimental）
perl -pi -e 's/\bov::genai::experimental::(pipeline|modeling)\b/ov::genai::$1/g' $DEVFILES
# A0-2: 裸顶层形态（5 个 facade 公共类 + 其 trailing comment）
perl -pi -e 's/\bov::genai::experimental\b/ov::genai::pipeline::facade/g' $DEVFILES
```

> **A0-2 一条命令完成三件事**：`experimental` 后面只要求一个词边界，`{` 前没有任何锚定，因此三类文本同被命中。
> 1. 5 处裸 `namespace ov::genai::experimental {` 声明 → `namespace ov::genai::pipeline::facade {`（`include/.../pipeline.hpp:22`、`video2video_pipeline.hpp:23`、`video_streamer.hpp:11`、`facade/pipeline.cpp:18`、`facade/video2video_pipeline.cpp:17`）；
> 2. `}  // namespace ov::genai::experimental` 尾注释（实测 108 行）一并改写，花括号计数与 `3.2b(a)` 不受影响；
> 3. `ov::genai::experimental::{Pipeline,Video2VideoPipeline,Video2VideoGenerationConfig,VideoStreamerBase}` 这些**限定引用**同时改写完成。
>
> A0 之后 `grep -rn 'ov::genai::experimental' src include tests | wc -l` 必须为 0；不为 0 说明还有形如 `experimental::Foo` 的相对写法，补规则后重跑。
>
> **A0-1 覆盖嵌套子命名空间**：`(pipeline|modeling)\b` 在第一个段后就停止匹配，后继段原样保留，因此实测形态全部正确落位 —— `::experimental::modeling`（128 行，含 `::models` 8）、`::experimental::pipeline`（81 行，含 `::flashvsr` 2、`::tensor_utils` 4、`::logger` 2）、`::experimental::pipeline::utils`（16）→ `ov::genai::modeling::models`、`ov::genai::pipeline::tensor_utils`、`ov::genai::pipeline::logger` 等，无需额外规则。唯一例外是裸顶层那 10 行，由 A0-2 处理成 `ov::genai::pipeline::facade`。

##### 3.2-A1 裸顶层 namespace 归属

裸顶层 `namespace ov::genai::experimental {` 承载 `Pipeline`、`Video2VideoPipeline`、`VideoStreamerBase`，归属必须显式决策：

| 选项 | 结果 | 影响 |
|---|---|---|
| **(a) 剥成 `namespace ov::genai {`** | `ov::genai::Pipeline` / `Video2VideoPipeline` 成为**顶层公共 API** | 新增 upstream 公共类型，需 API review |
| **(b) 改成 `namespace ov::genai::pipeline {`** | 与 extension 的 pipeline 命名空间一致 | **无新增顶层 API**，但 `Pipeline` 名字与 `ov::genai::pipeline` 命名空间同名冲突，需改类名 |
| **(c) 改成 `ov::genai::pipeline::facade {`** | 明确的 facade 层 | 无冲突，但名字更长 |

→ **取 (c)**：不新增顶层 API、不撞名。facade 文件（`pipeline.hpp` / `video2video_pipeline.hpp` / `video_streamer.hpp` + 两个 `facade/*.cpp`）落 **`ov::genai::pipeline::facade`**；modeling 文件的裸 `namespace modeling` 落 **`ov::genai::modeling`**（与 B1 写出的引用同一身份）。该归属由 A0-2 落地，A1 只做确认与留档。

```bash
# A0-2 已改完命名空间声明与全部限定引用，此处只确认：
grep -rn 'namespace ov::genai::experimental\|ov::genai::experimental::' $DEVFILES | wc -l   # 0
```

##### 3.2-A2 include 路径映射

采用 master 的内部 include 约定：**内部头一律相对 source root include，`openvino/genai/` 只留给 22 个真正的公共头**。

事实依据：`src/cpp/src` 与 `src/cpp/include` 同时是 include root（`src/cpp/CMakeLists.txt:730-755`，PRIVATE `src` / PUBLIC `include`），所以 `exceptions.hpp` 存在 `"engine/core/exceptions.hpp"`（42 处，解析到 `src/cpp/src/engine/core/exceptions.hpp` 的 6 行 re-export shim）与 `"pipeline/engine/core/exceptions.hpp"`（30 处，解析到 `src/cpp/include/pipeline/engine/core/exceptions.hpp` 的真定义）两种合法形态，B5 两者都保留。dev 的 include 已是同一套相对写法，只是多一段 `experimental/`（实测 441 条 `#include "..."`），因此整件事塌缩成两条：删 `experimental/` 段，以及只在真正公共的头上去掉 `pipeline/` 段。**不存在**任何 `openvino/genai/pipeline/engine/...` 形态的内部头→内部头路径（`$EXT/include/openvino/genai/` 下只有 22 个文件：B0 复制的公共头 + 3 个 dev facade 头）。唯一例外是 D2 白名单目录内显式的 `"pipeline/engine/core/exceptions.hpp"`（实测 7 处 = 6 个 TU + shim 自身 `engine/core/exceptions.hpp:6`），由 B5 改写为 `"openvino/genai/pipeline/engine/core/exceptions.hpp"`。

**规则表（唯一权威）**：

| dev include 前缀 | 新前缀 | 理由 |
|---|---|---|
| `experimental/pipeline/engine/` | `engine/` | 内部头，相对 source root（master 同形态）。含 `engine/core/exceptions.hpp`（dev 同名文件，落盘后是 extension 自己的 shim，见 §3.2 B5） |
| `experimental/pipeline/utils/` | **逐文件决定**：`engine/utils/X` 或 `utils/X` | 目标树里**不存在 `pipeline/utils/`**，见下方 utils 拆分注记 |
| `experimental/pipeline/modules/` | `modules/` | 内部头 |
| `experimental/pipeline/facade/` | `facade/` | 内部头（实现层）；公共头走最后三行 |
| `experimental/tools/` | `tools/` | 内部头 |
| `experimental/modeling/{ops,weights,layers,provider,utils,loaders,models}/` | `modeling/…`（**只删 `experimental/`**） | 内部头（映射本身不受选源影响；§3.1-0 之后这些目录内容主要来自 master，dev 只提供 `models/flashvsr/**`，`provider/` 不迁） |
| `experimental/modeling/core/` | `modeling/`（**上提一层**，不保留 `core/`） | §3.1 Step 2 (d2)-2 把这 5 个文件以 master 版本上提到 `modeling/`，头文件实际不再有 `core/` 目录 |
| `experimental/modeling/safetensors_utils/` | **不落盘** | dev 的 5 文件版与 master 的 14 文件版都不迁；dev 侧 6 条 `#include` 全部落在不迁的 `models/flashvsr/**` 与 `safetensors_utils/**` 自身。A2 只需保证改名后的 DEVFILES 里该前缀归零 |
| `openvino/genai/experimental/pipeline.hpp` | `openvino/genai/pipeline/facade/pipeline.hpp` | **真正公共** |
| `openvino/genai/experimental/video2video_pipeline.hpp` | `openvino/genai/pipeline/facade/video2video_pipeline.hpp` | **真正公共** |
| `openvino/genai/experimental/video_streamer.hpp` | `openvino/genai/pipeline/facade/video_streamer.hpp` | **真正公共** |
| `experimental/pipeline/engine/core/pipeline_logger.hpp` | `engine/core/pipeline_logger.hpp` | dev 自带的 20 行 shim，见 §3.2c′；其内部兼容命名空间 `ov::genai::experimental::pipeline::logger` 由 A0-1 改写为 `ov::genai::pipeline::logger`（**不是** `facade`） |

**红线（写进 `extension/AGENTS.md` 与 `check_architecture.py`）**：

1. **内部头永不使用 `openvino/genai/` 前缀。** 只有两组头允许出现在 `#include "openvino/genai/..."`：B0 从 master 复制进 `$EXT/include/openvino/genai/pipeline/` 的公共头，以及 dev 的 3 个 facade 头。前者由 B5 改写，后者由本表最后三行改写。
2. **不得引入 `openvino/genai/pipeline/engine|utils|loaders|modules|backend|kvcache/...`** —— 这些目标目录根本不存在。
3. 内部头之间的 include 一律 `"<相对 src root 的路径>"`，与 master 完全一致。

**utils 拆分注记**：`pipeline/utils/` 是一个不存在的目录，映射必须落到 `engine/utils/` 或 `utils/`，否则引用文件全部编译失败（`"pipeline/utils/X.hpp"` 在 `$EXT/src/` 与 `$EXT/include/` 下都解析不到）。dev 的 `src/cpp/src/experimental/pipeline/utils/` 共 **22 个文件**（11 组 `.cpp`+`.hpp`，`streamer_utils` / `genai_streamer_types` 只有 `.hpp`）；master 对应位置拆成 `src/cpp/src/utils/`（18 个）与 `src/cpp/src/engine/utils/`（29 个）。

> **落点与来源必须一起读**：`genai_streamer_types.hpp` 是唯一一行 **MASTER 来源** —— 它由 B0 从 master 公共头目录 `mv` 到 `engine/utils/`，dev 副本整份丢弃。但 A2 改写的是 **include 串**而非文件内容：DEV 侧有 2 处 `#include "experimental/pipeline/utils/genai_streamer_types.hpp"`（`modules/generation/vae_decoder_module/models/flashvsr.hpp:6`、`facade/video2video_pipeline.cpp:15`），必须由 A2 改到 `engine/utils/genai_streamer_types.hpp`，因此它被列入第一条 `engine/utils` 正则。

**逐文件落点（dev 22 个文件全部列出，按 master 同名文件的实际所在目录决定）**：

| dev 文件（`experimental/pipeline/utils/`） | 落点 | 来源 | 依据（master） |
|---|---|---|---|
| `compile_cache_resolver.{cpp,hpp}` | **`utils/`** | DEV | master 在 `src/cpp/src/utils/`；dev 版 include `experimental/pipeline/engine/schema/module_desc.hpp`，留在 `utils/` 无循环 |
| `core_factory.{cpp,hpp}` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/`；include `engine/core/logger.hpp` + `engine/plugin/platform_module_path.hpp`，属 engine 层 |
| `genai_streamer_types.hpp` | **`engine/utils/`** | **MASTER**（B0 迁出公共头目录，dev 副本不复制） | master `src/cpp/include/pipeline/engine/utils/genai_streamer_types.hpp`；dev 版缺 `StreamerVariant`/`AudioStreamerBase`/`AudioStreamerCallback`/`AudioStreamerVariant`，而 `port_type_check.cpp:70-83` 三者全要。声明归属由 B5 的独立 per-file 改写决定（保留 `namespace genai {`，在其内插入嵌套 `namespace genai::pipeline { … }` 承载 6 个上游不存在的名字，`VideoStreamerBase` 写成指向 `ov::genai::pipeline::facade::VideoStreamerBase` 的别名，`StreamerVariant` 留在 `ov::genai` 顶层）；`:166-173` 的 `namespace pipeline { … }` 别名块唯一决定是删除 |
| `model_path_resolver.{cpp,hpp}` | **`utils/`** | DEV | master 在 `src/cpp/src/utils/`（AGENTS.md 与 `doc/module-guide.md:235-242` 都按 `utils/model_path_resolver.hpp` 写） |
| `port_type_check.{cpp,hpp}` | **`engine/utils/`** | **MASTER** | master 在 `src/cpp/src/engine/utils/`。两版不等价：dev 24 个 `case DataType::`，master 31 个（多 `TbbConcurrentBoundedQueuePtr`/`AudioStreamerVariantPtr`/`StreamerVariantPtr`/`ChatHistory`/`GenerationConfigOverride`/`TensorSourcePtr`/`TensorSinkPtr`）。按"内容取 master"口径判 MASTER，于是 `:71`/`:83` 的 `ov::genai::` 限定名由 B4′ 改写；选源表须显式回填该判定 |
| `profiler.{cpp,hpp}` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/` |
| `streamer_utils.hpp` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/`（只有 `.hpp`） |
| `tensor_dump.{cpp,hpp}` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/` |
| `tensor_utils.{cpp,hpp}` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/` |
| `type_conversion.{cpp,hpp}` | **`utils/`** | DEV | master 在 `src/cpp/src/utils/`（AGENTS.md 明确 `utils/type_conversion.hpp`） |
| `yaml_cfg_auto_padding.{cpp,hpp}` | **`utils/`** | DEV | master 在 `src/cpp/src/utils/`（`engine/utils/yaml_utils.cpp:9` 正是 `#include "utils/yaml_cfg_auto_padding.hpp"`，反向依赖证明它在顶层） |
| `yaml_utils.{cpp,hpp}` | **`engine/utils/`** | DEV | master 在 `src/cpp/src/engine/utils/` |
| `hf_bpe_tokenizer_builder.{cpp,hpp}` | **不迁**（D18） | — | 唯一引用者 `utils/genai_safetensors_compat.cpp:5,197` 同样不迁，迁移集合内 0 引用 |

合计（口径分两层，别混）：
- **dev 文件的实际落点（A2 的 include 改写口径）**：`engine/utils/` 13（`core_factory` 2 + `port_type_check` 2 + `profiler` 2 + `streamer_utils` 1 + `tensor_dump` 2 + `tensor_utils` 2 + `yaml_utils` 2）+ `utils/` 9（`compile_cache_resolver` 2 + `model_path_resolver` 2 + `type_conversion` 2 + `yaml_cfg_auto_padding` 2 + `genai_streamer_types` 1）= 22 ✔（`hf_bpe_tokenizer_builder` 不参与）
- **实际从 dev 复制**：22 减去 `genai_streamer_types.hpp`（B0 从 master 迁入同落点）= 21。
- ⇒ **`utils/` 最终落盘 11 文件 / 5 个 `.cpp`**：master `src/cpp/src/utils/` 实有 18 个文件 / 9 个 `.cpp`，去掉只为 safetensors 而存在的 4 个（`genai_safetensors_compat` 2 + `model_ir_resolver` 2）+ `genai_hidden_symbols_shim.cpp` 1 个 + D18 的 `hf_bpe_tokenizer_builder` 2 个 = **11 文件**（18 − 4 − 1 − 2）；被删的 4 个文件各对应 1 个 `.cpp`，故 `.cpp` 为 9 − 4 = **5**，`.hpp` 为 6（5 个同名头 + `yaml_input_wrapper.hpp`）。`engine/utils/` 终局 13（12 个 dev 落位 + B0 迁入的 `genai_streamer_types.hpp`）。

**若同名文件在 master 的两个目录都存在**：本仓实测**没有重叠**（对上述 11 个 stem 执行 `find src/cpp/src/utils src/cpp/src/engine/utils -name X.*` 均只命中一处）。规则仍写明以防未来漂移：**`engine/utils/` 优先** —— 它是 engine 私有工具，`utils/` 是被 engine 反向依赖的公共工具，engine 层能看到的目录在两者都命中时更安全（顶层 `utils/` 可被 engine 头 include，反之不行）。

**`genai_streamer_types.hpp` 不适用上面的"同名文件落位"规则**：它的 master 副本在 `src/cpp/include/pipeline/engine/utils/`（公共头侧），不在 `src/cpp/src/{utils,engine/utils}/` 之下，因此不会被上面的 `find` 命中。落点由 §3.2 B0 的 `mv` 决定（`$EXT/src/engine/utils/genai_streamer_types.hpp`），与 B5 的最终归属一致。

**namespace 后果（必须一并处理，否则编译仍失败）**：`engine/utils/` 的 7 组在 master 是 `ov::pipeline::…`（如 `engine/utils/tensor_dump.hpp:46-47` 的 `namespace ov { namespace pipeline { namespace tensor_dump {`），`utils/` 的 4 组是 `ov::pipeline::utils`（`utils/model_path_resolver.hpp:19`）；这些文件本身进 `$MASTERFILES`、由 B2/B3/B4 改名，而引用它们的 dev 侧文件（`pipeline_impl.cpp`、各 `flashvsr.cpp`、`yaml_utils.cpp`）由 A0-1 改成 `ov::genai::pipeline::utils::X` —— 两边最终一致。`genai_streamer_types` 是 MASTER 来源、声明由 B5 搬到 `ov::genai::pipeline`，文件在 `$MASTERFILES` 里，不进 A0-1 的作用集。

**实现方式**（不写死文件名，读落盘结果生成映射）：

```bash
# 1) 落盘后核对 22 个文件全部找到落点（缺一个即停止）
for f in $(cd fork_genai && git ls-tree -r --name-only experimental_path_genai \
             -- src/cpp/src/experimental/pipeline/utils | xargs -n1 basename); do
  [ "$f" = genai_streamer_types.hpp ] && continue       # MASTER 来源，由 B0 迁出，不参与 dev 落位
  hit=$(find src/utils src/engine/utils -name "$f" | wc -l)
  [ "$hit" = "1" ] || echo "UNMAPPED($hit) $f"
done | tee /tmp/utils_map.txt
wc -l < /tmp/utils_map.txt                                          # == 0（22 → 跳过 1 个 → 21 个全部命中）

# 2) include 串：按落点生成（先 engine/ 再 utils/，两条都是完整前缀替换）
#    genai_streamer_types 必须进第一条（engine/utils/）：DEV 侧有 2 处引用它，
#    落在 $EXT/src/engine/utils/genai_streamer_types.hpp（MASTER 内容、DEV 引用）：
#      src/modules/generation/vae_decoder_module/models/flashvsr.hpp:6
#      src/facade/video2video_pipeline.cpp:15
perl -pi -e 's#"experimental/pipeline/utils/(core_factory|port_type_check|profiler|streamer_utils|tensor_dump|tensor_utils|yaml_utils|genai_streamer_types)(\.hpp)?"#"engine/utils/$1$2"#g' $DEVFILES
perl -pi -e 's#"experimental/pipeline/utils/(compile_cache_resolver|model_path_resolver|type_conversion|yaml_cfg_auto_padding)(\.hpp)?"#"utils/$1$2"#g' $DEVFILES
grep -rn 'experimental/pipeline/utils/' $DEVFILES | wc -l          # == 0
grep -rn 'experimental/pipeline/utils/genai_streamer_types' $DEVFILES | wc -l   # == 0（dev 版不落盘，但引用必须指到 engine/utils/）
grep -rn '"engine/utils/genai_streamer_types\.hpp"' $DEVFILES | wc -l          # == 2（上面列出的两个站点）
```

> **绝对不要**出现 `s#experimental/pipeline/utils#pipeline/utils#` 或 `s#experimental/pipeline/utils#utils/#` 这类**无前缀白名单**的整串替换 —— dev 的 `tensor_utils.hpp`/`type_conversion.hpp` 必须落到不同目录，一条通配规则必然把其中一半分错。

**safetensors_utils 注记**：dev 版 `modeling/safetensors_utils/*` 的声明是四层 `ov::genai::experimental::modeling::safetensors`，master 顶层 14 文件是三层 `namespace ov { namespace pipeline { namespace safetensors {`（`hf_config.hpp:13-15`）。两者都不落盘（D6；`safetensors_modeling.cpp:7` 的 `gguf_utils/rtn_quantize.hpp` 在 D2 复制源里没有出处、`:13` 的 qwen3 不在白名单，且 D2 集合内 0 消费者），因此**不需要**任何改名指引：A0-1 不命中任何 safetensors 文件，B2′ 的作用集在树上为空（幂等空跑，保留它是为了显式钉作用集语义），门禁改为断言 `test ! -d src/safetensors_utils`。未来若要迁回，必须同时带回 `gguf_utils/rtn_quantize.hpp` + `modeling/models/qwen3/`，并重新裁决 R9 的 `flashvsr_original_checkpoint.cpp`（附录 D R15）。

> **与 `PipelineException` 的区别（勿混）**：`exceptions.hpp` 按**方案 A** 改名到 `ov::genai::pipeline`（`extension.map` 用它覆盖 typeinfo）；`safetensors_utils` 是**内部实现**（不在公共头清单、不被外部引用），规则保留给未来恢复时用。

```bash
# 按上表逐条 perl -pi -e 's#OLD#NEW#g' $DEVFILES（长串优先：先 core/ 上提，再通用前缀）
# 绝对不要出现 's#experimental/pipeline/engine#openvino/genai/pipeline/engine#'
```

##### 3.2-A2 门禁

```bash
cd fork_genai/src/cpp/src/extension
# 1) dev 前缀全部消失
grep -rn 'experimental/pipeline/\|experimental/modeling/\|experimental/tools/' src include tests | wc -l    # 0
#    专门钉住 genai_streamer_types：只写上面那条会与下面的专门计数互相掩盖，两条都必须写。
grep -rn 'experimental/pipeline/utils/genai_streamer_types' src include tests | wc -l   # 0
grep -rn '"engine/utils/genai_streamer_types\.hpp"' src include tests | wc -l          # 2
# 2) 不得出现指向不存在目录的内部头路径
grep -rnE '"openvino/genai/pipeline/(engine|utils|loaders|modules|backend|kvcache)/' src include tests | wc -l  # 0

# 3) 剩余 "openvino/genai/..." include 只能三种来源
#    (a) upstream genai 公共头：openvino/genai/{llm_pipeline,video_generation/*,...}.hpp —— 合法，必须放行
#    (b) 本仓公共 pipeline 头（B0 复制 + A2 表最后三行）：
#          openvino/genai/pipeline/engine/*      openvino/genai/pipeline/version.hpp
#          openvino/genai/pipeline/facade/{direct_facade,facade_base}.hpp
#          openvino/genai/pipeline/facade/{pipeline,video2video_pipeline,video_streamer}.hpp
#    (c) 其它 —— 违规
#    做法：先过滤掉 (a)（排除 openvino/genai/pipeline/ 前缀后的全部 openvino/genai/），再对剩余断言白名单
grep -rn '"openvino/genai/' src include tests \
  | grep -v '"openvino/genai/pipeline/' \
  | wc -l                                                        # 允许（upstream 公共头）；把结果记入 /tmp/upstream_genai_includes.txt 供人工复核
grep -rn '"openvino/genai/' src include tests \
  | grep    '"openvino/genai/pipeline/' \
  | grep -vE '"openvino/genai/pipeline/(engine/|version\.hpp|facade/(pipeline|video2video_pipeline|video_streamer|direct_facade|facade_base)\.hpp)' \
  | wc -l                                                        # 0（违规：指向 extension 里不存在的公共头）
```

第 3 条把 `openvino/genai/` 分成"`pipeline/` 下的本仓公共头"与"其余 upstream 头"两组：后者**不做数量断言**（只落盘供人工复核），前者才做白名单断言。实测 extension 落盘后 upstream include 有数十处，把它们计入违规会让该条恒失败。白名单正则的 `facade/` 分支同时覆盖 dev 三头与 master 两头，`engine/` 分支覆盖 B0 复制的 engine 头。

> **A2 三门禁的期望值**：dev 前缀残留 `0`、`genai_streamer_types` 专门计数 `0`、`"engine/utils/genai_streamer_types.hpp"` 计数 `2`；不存在目录的内部头路径 `0`；违规公共头路径 `0`。

#### 3.2 改名 Pass B（`ov::pipeline` → `ov::genai::pipeline`）

Pass A 只做「选中哪些文件」（选源表 + 删减），Pass B 才动命名空间与 include。B 段全部是**陈述式**改写：每条命令都把一种已有文本形态映射成另一种，而 `{`/`}` 的数量随形态而变，所以**执行顺序本身就是正确性的一部分** —— 顺序错了花括号失衡，报错点是"闭括号数不匹配"，与 registry / engine 逻辑无关。

**顺序约束（不可交换）**：B0 → B1b′ → B1′ → B1 → B2 / B2′ / B2″ →（B3 → B4 → B5 见后续分册）

1. **B0 必须最先** —— B5 的前缀改写假定公共头已在 `$EXT/include/openvino/genai/pipeline/` 下存在；B0 未跑则 B5 改出的路径全是空指针。
2. **B1b′ 必须早于 B1′ 与 B2** —— 否则 shape C 被 B1′「折开不折闭」折断，且 B1b′ 的 `OPEN` 正则（要求 `namespace ov {` 紧跟 `namespace pipeline {`）事后再也匹配不到。
3. **B1′ 必须早于 B1** —— 否则 `pipeline::modeling` 会被折叠成 `pipeline::pipeline::modeling`，B1 的单一正则再也对不上。
4. **B1′ 必须早于 B2** —— B2 只把中间那行改成 `genai::pipeline`；若 modeling 三层形态还在，类型会落到 `ov::genai::pipeline::modeling`，与 B1 写出的 `ov::genai::modeling` 永久不一致。

##### 3.2-B0 复制 master 公共头

master 的 `src/cpp/include/pipeline/**` 共 **47 个文件**（含 `version.hpp`；`backend/` 3、`facade/` 26、`kvcache/` 空目录 0）。其中 **20 个文件**复制进 extension：`engine/` **17** + `version.hpp` 1 + `facade/{direct_facade,facade_base}` 2；**27 个**按 D2 红线显式排除（`backend/` 3 + `facade/genai_*` 24 + `kvcache/` 0）。复制进来的 20 个里 **`engine/utils/genai_streamer_types.hpp` 随即迁出**公共头目录到 `$EXT/src/engine/utils/`（见 B5），公共头目录净落 **19**；Step 2 再落 3 个 dev facade 头，**净 +19，终局 22 见附录 B.4a**（完整派生与逐项列名同在该附录）。

**master 公共头的逐个列名（19 项 = 20 个文件；第 19 项含 2 个 facade 头，故项数与文件数差 1）**：

| # | master 路径（`src/cpp/include/pipeline/`） | 落点（`$EXT/include/openvino/genai/pipeline/`） |
|---|---|---|
| 1 | `engine/backend/model_backend.hpp` | 同名 |
| 2 | `engine/core/exceptions.hpp` | 同名 |
| 3 | `engine/core/module_base.hpp` | 同名 |
| 4 | `engine/core/module_context.hpp` | 同名 |
| 5 | `engine/core/module_execution_context.hpp` | 同名 |
| 6 | `engine/core/perf_metrics.hpp` | 同名 |
| 7 | `engine/core/pipeline_runtime_context.hpp` | 同名 |
| 8 | `engine/core/request_types.hpp` | 同名 |
| 9 | `engine/core/resource_cache.hpp` | 同名 |
| 10 | `engine/core/tensor_stream.hpp` | 同名 |
| 11 | `engine/registry/module_factory.hpp` | 同名 |
| 12 | `engine/schema/execution_mode.hpp` | 同名 |
| 13 | `engine/schema/module_data_type.hpp` | 同名 |
| 14 | `engine/schema/module_desc.hpp` | 同名 |
| 15 | `engine/schema/module_spec.hpp` | 同名 |
| 16 | `engine/utils/generation_config_keys.hpp` | 同名 |
| 17 | `engine/utils/genai_streamer_types.hpp` | **迁出** → `$EXT/src/engine/utils/`（见 B5） |
| 18 | `version.hpp` | 同名 |
| 19 | `facade/direct_facade.hpp` + `facade/facade_base.hpp` | 同名（2 个文件合并计 1 项） |


```bash
cd fork_genai/src/cpp/src/extension
EXT=$PWD                                              # extension 根（后续门禁都用 $EXT）
SRC=/home/wanglei/code/openvino.pipeline.mx          # pipeline.mx master 工作树
mkdir -p $EXT/include/openvino/genai/pipeline
cp -r $SRC/src/cpp/include/pipeline/engine    $EXT/include/openvino/genai/pipeline/
cp    $SRC/src/cpp/include/pipeline/version.hpp $EXT/include/openvino/genai/pipeline/
mkdir -p $EXT/include/openvino/genai/pipeline/facade
cp    $SRC/src/cpp/include/pipeline/facade/direct_facade.hpp \
      $SRC/src/cpp/include/pipeline/facade/facade_base.hpp $EXT/include/openvino/genai/pipeline/facade/
# B0 自身会带进 master 版 genai_streamer_types.hpp → 【移出公共头目录】到 $EXT/src/engine/utils/，
#   再由 B5 的独立 per-file 改写处理命名空间（**保留** `namespace ov { namespace genai {`（装 `StreamerVariant`），
#   紧随其后另起同级 `namespace genai::pipeline { … }` 装 6 个上游不存在的名字，其中 `VideoStreamerBase` 是指向
#   公共 facade 类的别名；`StreamerVariant` 留在 `ov::genai` 与上游 llm_pipeline.hpp:27 同身份 —— 见 B5；
#   不要 rm、不要取 dev 版，也不要留给 B2 —— B2 的主正则只匹配 `namespace pipeline {`）
mkdir -p $EXT/src/engine/utils
mv $EXT/include/openvino/genai/pipeline/engine/utils/genai_streamer_types.hpp $EXT/src/engine/utils/genai_streamer_types.hpp
# 显式排除（D2 红线）：include/pipeline/backend/（3）、kvcache/（0）、facade/genai_*（24）= 27 个文件
# 目录绝对值取决于 §3.1 Step 2 (b) 的 dev facade `mv` 是否已跑：
#   Step 2 已把 DEV 的 3 个 facade 头（pipeline.hpp / video2video_pipeline.hpp / video_streamer.hpp）
#   mv 进本目录，而 Pass B 在 Step 2 之后执行 ⇒ 执行到 B0 时目录应已是 **22**
#   = 19（master 侧：20 复制 − 1 迁出）+ 3（dev）。若只重跑 B0（先于/跳过 Step 2），则应是 **19**。
#   因此 B0 只断言"增量正确"（不依赖时点），目录绝对值由 3.2b(f) 门禁断言 == 22。
BEFORE_CNT=$(find $EXT/include/openvino/genai/pipeline -type f | wc -l)
# ↑ 该值在 B0 第一行 `mkdir -p` 之前采不到；正确做法是把它放在本块第一行之前采集（见下方"核对 0"）。
test -f $EXT/src/engine/utils/genai_streamer_types.hpp && echo OK-streamer-relocated-to-src
test ! -e $EXT/include/openvino/genai/pipeline/engine/utils/genai_streamer_types.hpp && echo OK-streamer-not-in-public-headers
# 复制/迁出的增量断言（时点无关，可重跑）：
#   （在 cp -r 之前采 BASE=$(find ... | wc -l)；cp -r engine + version + 2 facade，然后 mv 走 1 个）
#   test "$(( $(find $EXT/include/openvino/genai/pipeline -type f | wc -l) - $BASE ))" -eq 19 \
#     && echo OK-b0-delta-19      # machine 侧 20 加、1 减 → 净 +19（dev 的 3 个不计入 BASE 时为 22）
# 注意：若 BASE 已含 dev 的 3 个头（Step 2 已跑），净增量仍是 +19；若该目录此前为空（只跑 B0），
#   绝对值就是 19。两种情况都自洽 —— **这正是本门禁只断言增量、不硬编码绝对值的原因。**
test -f $EXT/include/openvino/genai/pipeline/facade/pipeline.hpp \
  -o -d $EXT/include/openvino/genai/pipeline/facade   # facade 目录必须存在（内容由 Step 2/本块决定）
```

> 时点口径：`cp -r` 后未迁出前 **20**（第 19 项含 2 个 facade 头）→ 迁出后 **19**（engine 16 + `version.hpp` + facade 2，"只有 B0"时的目录值）→ Step 2 落 3 个 dev facade 头后 **22**（3.2b(f) 门禁值）。真实执行顺序里 Step 2 已在 B0 之前，故 **B0 跑完那一刻是 22**；`19` 只作中间量说明，**不要写进任何绝对值断言**。两种算式殊途同归：**(a) 来源计数** 20 复制 − 1 迁出 = 19，19 + 3 = 22；**(b) 目录计数** 19 + dev 3 = 22（"19 项"的第 19 项含 2 文件 +1、streamer 头迁出 −1 相互抵消）；**不要套用 `20 + 3 = 23` 或 `19 + 3 + 1`**。迁出是"移出公共头目录"，不是"丢弃该文件"。

> **`modeling/visibility.hpp` 必须随 `modeling/` 根一起复制**：实测 `src/cpp/src/modeling/visibility.hpp`（2763 字节）是 `OV_PIPELINE_MODELING_API` / `OV_PIPELINE_MODELING_PLUGIN_EXPORT` 的**唯一定义点**（`<openvino/genai/visibility.hpp>` 是同名但不同宏集的另一头，不可互换），被 **66 个** `modeling/**` 头以 `#include "modeling/visibility.hpp"` 直接引用。漏复制则 `modeling/` 全域编译失败，而 **B1′/B2 均不涉及此文件**（没有 `namespace` 行），门禁不会报出 —— 只能靠 §3.1 Step 2 的复制清单兜住（已含 `cp .../modeling/visibility.hpp` + `test -f` + `grep -q OV_PIPELINE_MODELING_API` + 树内 **19** 个 include 的计数）；`66` 是全仓引用者数，裁剪树只有 **19** 个，门禁断言后者。

##### 3.2-B1b′ 第三种结构形态：`ov` 由 block 1 与 block 2 共享的 open-3 / foot-2

B1′ 的折叠前提是「**open-3 + foot-3 相邻**」：开口三行（`namespace ov {` ⏎ `namespace pipeline {` ⏎ `namespace modeling {`）与闭合三行注释（`} // modeling` ⏎ `} // pipeline` ⏎ `} // ov`）成对。若逐字跑在「开口三行、闭合只有两行、外层 `ov` 被同文件第二个 `pipeline` 块共享」的文件上，**开口少 2 个 `{`、折叠不触发 → 多 2 个孤立 `}`**，文件直接不可编译。这是第三种结构形态（shape C）：

| 形态 | 开口 | 闭合脚 | B1′ 结果 |
|---|---|---|---|
| A | 两行 | 文件末尾 `// pipeline` + `// ov` | 不命中（B2 处理） |
| B | 三行 | `// modeling` / `// pipeline` / `// ov`（三行相邻） | 正确折叠（17 个 modeling 文件，实测 15/15→11/11 等） |
| **C** | **三行** | **只有 `// modeling` / `// pipeline`（两行），`ov` 与同文件第二个 `pipeline` 块共享** | **❌ 断裂：`{` 少 2、`}` 多 2** |

**判别式（唯一可靠判据，不要用"文件里有几个 `pipeline` 块"）**：对同一文件统计 **open-3 命中数** 与 **foot-3 闭合命中数**：

```
broken  ⇔  count(open-3) − count(foot-3) == 1
```

实测这两者对 19 个「三层形态 + ≥2 个 `^namespace pipeline {`」的文件给出**完全一致**的划分：**17 个 open3−foot3 = 0 → 安全；2 个 = 1 → 断**。"有 2 个 `pipeline` 块"**不是**判据 —— 17 个 modeling 文件都有 2 个块却全安全（block 2 在 `} // namespace ov` **之后**，foot 在每个块上都能命中）。

**实测（`openvino.pipeline.mx` HEAD，B1′ 两条替换逐字跑在每个文件的独立原件副本上，每跑完一个立刻数花括号，未改仓库）**：

| # | 文件（相对 `src/cpp/`） | open3 | foot3 | 跑 B1′ 前 `{`/`}` | 跑 B1′ 后 `{`/`}` | 结果 |
|---|---|---|---|---|---|---|
| 1 | `src/engine/registry/model_provider.hpp` | 1 | **0** | 10/10 | **8/10** | **❌ 断裂（孤立 `}` ×2）** |
| 2 | `src/modeling/models/diffusion_gemma/modeling_diffusion_gemma_text.hpp` | 2 | 2 | 27/27 | 23/23 | ✅ |
| 3 | `src/modeling/models/flashvsr/flashvsr_pipeline.hpp` | 2 | 2 | 14/14 | 10/10 | ✅ |
| 4 | `src/modeling/models/flashvsr/modeling_flashvsr_dit.hpp` | 2 | 2 | 24/24 | 20/20 | ✅ |
| 5 | `src/modeling/models/flashvsr/modeling_flashvsr_lq_proj_in.hpp` | 2 | 2 | 13/13 | 9/9 | ✅ |
| 6 | `src/modeling/models/flashvsr/modeling_flashvsr_tcdecoder.hpp` | 2 | 2 | 12/12 | 8/8 | ✅ |
| 7 | `src/modeling/models/minicpmo/modeling_minicpmo.hpp` | 2 | 2 | 37/37 | 33/33 | ✅ |
| 8 | `src/modeling/models/minicpmo_tts/modeling_minicpmtts_backbone.hpp` | 2 | 2 | 14/14 | 10/10 | ✅ |
| 9 | `src/modeling/models/minicpmo_tts/modeling_minicpmtts_dit.hpp` | 2 | 2 | 15/15 | 11/11 | ✅ |
| 10 | `src/modeling/models/qwen3/modeling_qwen3.hpp` | 2 | 2 | 15/15 | 11/11 | ✅ |
| 11 | `src/modeling/models/qwen3_asr/modeling_qwen3_asr.hpp` | 2 | 2 | 13/13 | 9/9 | ✅ |
| 12 | `src/modeling/models/qwen3_next/modeling_qwen3_next.hpp` | 2 | 2 | 17/17 | 13/13 | ✅ |
| 13 | `src/modeling/models/qwen3_omni_moe/modeling_qwen3_omni_moe.hpp` | 2 | 2 | 19/19 | 15/15 | ✅ |
| 14 | `src/modeling/models/qwen3_tts/modeling_qwen3_tts_speech_decoder.hpp` | 2 | 2 | 20/20 | 16/16 | ✅ |
| 15 | `src/modeling/models/qwen3_tts/modeling_qwen3_tts_talker.hpp` | 2 | 2 | 21/21 | 17/17 | ✅ |
| 16 | `src/modeling/models/qwen3_vl/modeling_qwen3_vl_text.hpp` | 2 | 2 | 16/16 | 12/12 | ✅ |
| 17 | `src/modeling/models/qwen3_vl/modeling_qwen3_vl_vision.hpp` | 2 | 2 | 20/20 | 16/16 | ✅ |
| 18 | `src/modules/utility/multimodal/moe_config_cache_registry.hpp` | 1 | 1 | 7/7 | 5/5 | ✅ |
| 19 | `src/modules/utility/multimodal/vision_graph_utils.hpp` | 1 | **0** | 9/9 | **7/9** | **❌ 断裂（孤立 `}` ×2）** |

**结论：19 个里有 2 个被 B1′ 破坏。**

| 文件 | 归属 | 为什么必须修 |
|---|---|---|
| `src/engine/registry/model_provider.hpp` | **在 `$MASTERFILES` 里** | 修复必须做；且它的 block 1 语义要求 `ov::genai::modeling::weights`（见下） |
| `src/modules/utility/multimodal/vision_graph_utils.hpp` | **不在 D2 白名单**（D16 的 6 项是 `modules/io`、`modules/generation/denoiser_loop_module`、`modules/generation/vae_decoder_module`、`modules/preprocess/video_preprocess_module`、`modules/utility/loop_module`、`modules/utility/models/flashvsr`；`modules/utility/multimodal` 不在其中） | 它出界、不落盘、不在 `$MASTERFILES`，"不修"在构建上正确；仍修它是因为 (a) B1b′ 是通用替换，对出界文件同一条命令、零额外成本，(b) 它留在 master 树上，任何人"对整棵树重跑 B1′"都会静默弄坏它，(c) 门禁需要能对 master 树报出它。B1b′ 只依赖"open-3 且 foot-2"形态、**不依赖 D2 归属**，不会引入落盘副作用 |

**17 个 modeling 文件的 `{`/`}` 都恰好少 4**：两个三行块各被折一次 → 净 0，绝对值减 4。**这是正常行为**；当成"需要 B1b′ 处理"会二次折叠并破坏文件。

**执行时可重跑的分类脚本（期望：19 个候选，其中 `BROKEN` 2 个）**：

```bash
# 1) 枚举候选：三层形态 + ≥2 个顶层 `namespace pipeline {`（实测 19）
cd $MASTER_ROOT/src/cpp
python3 - <<'PY' > /tmp/shape_c_candidates.txt
import re,subprocess
files=subprocess.run(['find','src','include','-name','*.hpp','-o','-name','*.cpp'],
                     capture_output=True,text=True).stdout.split()
THREE=re.compile(r'^[ \t]*namespace ov \{\s*\n[ \t]*namespace pipeline \{\s*\n[ \t]*namespace modeling \{',re.M)
TWO=re.compile(r'^namespace pipeline \{',re.M)
for f in sorted(files):
    s=open(f,errors='ignore').read()
    if THREE.search(s) and len(TWO.findall(s))>=2: print(f)
PY
wc -l < /tmp/shape_c_candidates.txt      # 期望 19

# 2) 判别式：open3 − foot3 == 1 即 BROKEN（期望恰好 2 行 BROKEN）
while read -r f; do
  o=$(perl -0ne '$c=()=/^[ \t]*namespace ov \{\s*\n[ \t]*namespace pipeline \{\s*\n[ \t]*namespace modeling \{/mg; print $c' "$f")
  t=$(perl -0ne '$c=()=/^[ \t]*\}[ \t]*\/\/[ \t]*namespace modeling[ \t]*\n[ \t]*\}[ \t]*\/\/[ \t]*namespace pipeline[ \t]*\n[ \t]*\}[ \t]*\/\/[ \t]*namespace ov/mg; print $c' "$f")
  [ $((o-t)) -eq 1 ] && echo "BROKEN  $f  (open3=$o foot3=$t)"
done < /tmp/shape_c_candidates.txt
# 期望输出（实测）：
#   BROKEN  src/engine/registry/model_provider.hpp  (open3=1 foot3=0)
#   BROKEN  src/modules/utility/multimodal/vision_graph_utils.hpp  (open3=1 foot3=0)
```

> **B1′ 的作用集本身不包含这 2 个文件**（`$M3` 是 `find src/modeling`），所以按文档顺序执行时 B1′ 碰不到它们 —— 这是"能跑通"的假象。但它们**能匹配 B1′ 的 opening 正则**，一旦有人把 B1′ 扩展到 `$MASTERFILES`、或对整棵树重跑一遍，就会静默损坏。因此本步**显式前置**：先按 shape C 处理这 2 个文件，再跑 B1′。**这一步必须是通用的，不是对 `model_provider.hpp` 的特例。**

**正确的 shape-C 改写**（brace-preserving，10/10 → 9/9、9/9 → 8/8）：把 block 1 的两层相对限定折成一层 `ov` + `genai::modeling`，并删掉原先闭合 `pipeline` 的那一行（外层 `ov` 仍由 block 2 共享、由文件末尾 `} // ov` 闭合）：

```bash
# B1b′：shape C —— open-3 但 foot 只有 `// modeling` + `// pipeline`，且 `ov` 与同文件第二个 pipeline 块共享
#   作用集 = 全树（$MASTERFILES + modules，通用替换，不是单文件特例）
#   转化：namespace ov { ⏎ namespace pipeline { ⏎ namespace modeling {
#      →  namespace ov { ⏎ namespace genai::modeling {          （去掉中间的 pipeline 层）
#   闭合：} // modeling ⏎ } // pipeline   （且其后「不是」} // ov）
#      →  } // modeling                                        （删掉已不存在的 pipeline 层的闭合）
#   花括号：开口 3→2，闭合 3→2 ⇒ 净增量 0（10/10 → 9/9，或 9/9 → 8/8）
#   守卫：foot 后紧跟 `} // ov` 的文件属 shape B，禁止本步处理（交给 B1′）
python3 - "$@" <<'PY'
import re, sys
OPEN = re.compile(r'^([ \t]*)namespace ov \{\n[ \t]*namespace pipeline \{\n([ \t]*)namespace modeling \{\n', re.M)
FOOT = re.compile(r'^([ \t]*)\}[ \t]*//[ \t]*namespace modeling[ \t]*\n[ \t]*\}[ \t]*//[ \t]*namespace pipeline[ \t]*\n(?![ \t]*\}\s*//\s*namespace ov)', re.M)
for path in sys.argv[1:]:
    s = open(path, encoding='utf-8').read()
    out, pos, changed = [], 0, False
    for m in OPEN.finditer(s):
        if m.start() < pos:
            continue
        f = FOOT.search(s, m.end())
        if not f:
            continue                      # shape B → 留给 B1′
        out.append(s[pos:m.start()])
        out.append(f"{m.group(1)}namespace ov {{\n{m.group(1)}namespace genai::modeling {{\n")
        out.append(s[m.end():f.start()])
        out.append(f"{f.group(1)}}}  // namespace modeling\n")
        pos, changed = f.end(), True
    out.append(s[pos:])
    if changed:
        o, n = s.count('{') - s.count('}'), sum(x.count('{')-x.count('}') for x in out)
        assert o == n, f"{path}: brace delta {o} -> {n}"
        open(path, 'w', encoding='utf-8').write(''.join(out))
        print(f"shapeC {path}")
PY
# 逐文件断言（执行时以现值核对；括号数在 shape C 上是 9/9 与 8/8）
grep -nE '^[[:space:]]*namespace (ov|genai::modeling|weights|pipeline) \{' src/engine/registry/model_provider.hpp
#  → :34 namespace ov {   :35 namespace genai::modeling {   :36 namespace weights {   :42 namespace pipeline {
```

**关键点**：`model_provider.hpp` 的 block 1 **不是** `pipeline::modeling` 的声明 —— 它的 `WeightSource`/`WeightFinalizer` 前向声明必须落在 **`ov::genai::modeling::weights`**（B1′/B1 的硬要求，`:117` 的签名 `ov::pipeline::modeling::weights::WeightSource*` 经 B1/B4 后就是 `ov::genai::modeling::weights::…`）。所以**任何**把 block 1 并入 `genai::pipeline` 的做法都是错的：

- **错误 (i)：删掉 `:35` 与 `:42`，把前向声明留在 `:44` 的块内** → 落 `ov::genai::pipeline::modeling::weights`，与 `ov::genai::modeling::weights` **永久不一致**（桩能编过，`make_modeling_build_payload` 的调用点变成"未声明类型"）。实测花括号 9/9 平衡、语义错。
- **错误 (ii)：保留两个 `pipeline` 块** → 语法**合法**（`g++ -std=c++17 -fsyntax-only` 通过：block 1 只有 `class X;` 前向声明，不构成 redefinition），但**语义错**（同 (i)）。**"能编过"不是正确性证据。**
- **正确（B1b′）**：block 1 → `ov` + `genai::modeling`，block 2 → `genai::pipeline`。9/9 平衡、无孤立 `}`。

> **`vision_graph_utils.hpp` 的终态**（实测，不在 D2 白名单 → 不落盘、不在 `$MASTERFILES`，但 B1b′ 是通用替换）：`:25 namespace ov {` / `:26 namespace genai::modeling {` / `:27 namespace weights {` … `:31 } // modeling` / `:33 namespace genai::pipeline {` / `:34 namespace multimodal {` … `:175 } // pipeline` / `:176 } // ov`，`{`/`}` **8/8**。

**门禁 (ix)：B1′ 之后，`$M3 ∪ $MASTERFILES` 的每个文件必须 `{` == `}`**

它直接测"B1′ 有没有折开不折闭"：只跑 B1′、跳过 B1b′ 时稳定抓出 2 个文件（`model_provider.hpp` 8/10、`vision_graph_utils.hpp` 7/9，后者仅当它在被检集合里），B1b′ 先跑后为 **0**：

```bash
# 门禁 (ix)：B1' 之后的花括号平衡检查（期望输出 OK，且 /tmp/gate_ix.txt 为空）
#   被检集合 = $M3（B1′ 的作用集）∪ $MASTERFILES（B2/B2″/B5 的作用集）
{ echo "$M3"; echo "$MASTERFILES"; } | tr ' ' '\n' | sed '/^$/d' | sort -u > /tmp/gate_ix_files.txt
: > /tmp/gate_ix.txt
while read -r f; do
  [ -f "$f" ] || { echo "MISSING $f" >> /tmp/gate_ix.txt; continue; }
  o=$(grep -o '{' "$f" | wc -l); c=$(grep -o '}' "$f" | wc -l)
  [ "$o" -eq "$c" ] || echo "UNBALANCED $f {=$o }=$c" >> /tmp/gate_ix.txt
done < /tmp/gate_ix_files.txt
cat /tmp/gate_ix.txt
test ! -s /tmp/gate_ix.txt && echo OK-gate-ix-braces-balanced
```

> **为什么挂在 B1′ 之后**：B1b′ 的脚本内有 `assert o == n`，只保证它自己不改变差值；真正会制造不平衡的是 B1′。**为什么并上 `$MASTERFILES`**：`$M3` 只覆盖 `modeling/`，而 `model_provider.hpp` 在 `$MASTERFILES` 里。
> **实测（对有问题的 2 个文件分别验证）**：
> | 场景 | 门禁 (ix) 输出 |
> |---|---|
> | 只跑 B1′（跳过 B1b′） | `UNBALANCED src/engine/registry/model_provider.hpp {=8 }=10`、`UNBALANCED src/modules/utility/multimodal/vision_graph_utils.hpp {=7 }=9`（后者需手动加入集合，因为它出 D2 界） |
> | B1b′ → B1′ | 空 → `OK-gate-ix-braces-balanced` |
> | B1b′ → B1′ → B2 → B2″（全序） | 空（B2/B2″ 是同形替换，不改变平衡） |
>
> **已知的 3 个字符串/注释伪影文件**（`engine/core/logger.hpp` 32/31、`loaders/model_config.cpp` 71/70、`safetensors_utils/torch_pickle_loader.cpp` 92/93）在 master 上本来就不平衡（花括号在字符串或注释里），**不要**放进被检集合，否则门禁永久红；它们都不在 `$M3 ∪ $MASTERFILES` 内。

##### 3.2-B1′ modeling 三层声明折叠为一行

master 的 `src/cpp/src/modeling/` 有 **241** 个 `.hpp`/`.cpp`，其中 **202** 个使用**三行连续**的三层形态（如 `modeling/ops/ops.hpp:15-17`）。若直接交给 B2（只把中间那行改成 `namespace genai::pipeline {`），这些类型会落到 **`ov::genai::pipeline::modeling`**；而 B1 与 DEV 侧引用写的是 **`ov::genai::modeling`**（master 一侧 `ov::pipeline::modeling` 引用共 **1117** 处 —— `grep -r 'ov::pipeline::modeling' src/cpp/src | wc -l`；`modeling/` **内** 833、**外** 284 / 73 文件分布于 `engine`、`utils`、`modules`；DEV 侧 `ov::genai::experimental::modeling` 共 **225 行 / 238 处**，其中 FusionVSR 家族 **80 处**）。声明与引用不一致 → 树能编过早期文件但语义全错。**必须先折叠成单行 `namespace ov::genai::modeling {`，再让 B1 只做引用改写。** 为什么不合并进 B2：B2 的产出是 `genai::pipeline`，折叠与改名是两件事，合起来就无法对 `modeling` 做例外处理（`simplex_session.hpp`、`sdk_fingerprint.hpp.in`）。

```bash
cd fork_genai/src/cpp/src/extension
# 作用集 = 202 个三层文件 + 全部**开启**单行 `namespace ov::pipeline::modeling` 的头/.cpp（20 个，含 io_names.hpp）
#   不要用 `grep -rlE '^namespace ov \{$' src/modeling`（实测选出 204 个，多出 simplex_session.hpp 与
#   sample/…/minicpmo_export_commands.hpp 两个"非连续三层"文件，见下方例外 1/2）
#   下面第 2 条 `grep` 用 `\b` 无行首锚 → 会额外捞进 1 个只写了 `using namespace ov::pipeline::modeling::models;`
#      的 sample 文件（`modeling/sample/modeling_minicpmo_export/modeling_minicpmo_export.cpp:324`）。它不含
#      任何 namespace 声明，perl 折叠与改名替换对它都是空操作，**留在作用集里无害**（只是让 |M3| 多 1）。
#      若要严格按"声明文件"计数，把第 2 条换成 `grep -rlE '^namespace ov::pipeline::modeling([: ]| \{)'`。
M3=$( { for f in $(find src/modeling -name '*.hpp' -o -name '*.cpp'); do
          perl -0ne 'print "$ARGV\n" if /namespace ov \{\s*\n\s*namespace pipeline \{\s*\n\s*namespace modeling \{/' "$f"
        done
        grep -rlE '\bnamespace ov::pipeline::modeling\b' src/modeling --include='*.hpp' --include='*.cpp'
      } | sort -u )
echo "$M3" | wc -l          # 实测 223（202 三层 + 22 单行/含 using，**重叠恰 1 个文件**
#                            `models/minimax_h3/modeling_minimax_h3.hpp`：它三层开头 + `:…` 的闭包注释行含全限定名）
#                            → 202 + 22 − 1 = 223；执行时以现值核对。
#                            严格"声明文件"口径（行首锚 + 后接 :: 或 {）= 202 + 20 = 222，见 (vii)(c) 段的实测说明
# 折叠：三行 → 一行；并把结尾两行闭括号折成一行（花括号 3 { → 1 {，故 2 个 } 也要折成 1 个）
perl -0pi -e '
  s/^([ \t]*)namespace ov \{\s*\n[ \t]*namespace pipeline \{\s*\n([ \t]*)namespace modeling \{/$1namespace ov::genai::modeling {/mg;
  s/^([ \t]*)\}[ \t]*\/\/[ \t]*namespace modeling[ \t]*\n[ \t]*\}[ \t]*\/\/[ \t]*namespace pipeline[ \t]*\n[ \t]*\}[ \t]*\/\/[ \t]*namespace ov[^\n]*\n/$1}  \/\/ namespace ov::genai::modeling\n/mg;
' $M3
# 单行「已写全」形态（本目录另有 20 个文件走这一支：io_names.hpp:5、provider/{provider_abi,runtime_contract}.{hpp,cpp}、
#   models/{qwen3_omni,qwen3_tts,flashvsr,minimax_h3}/*、models/qwen3_omni/roles.hpp、provider/roles.hpp …）
perl -pi -e 's/\bnamespace ov::pipeline::modeling\b/namespace ov::genai::modeling/g' $M3
```

**为什么必须同时折结尾两行**：折叠前该块 3 个 `{`，折叠后只有 1 个；只折开头则末尾仍留两行闭合 → **多一个 `}`**，立刻编译失败（实测 `tr -cd '}'` 比 `{` 多 1）。

> **B1′ 的作用集必须保持在 `find src/modeling`**：opening 正则能匹配 `$MASTERFILES` 里其它文件的 shape C，foot 匹配不到 → "折开不折闭"；判别式 `count(open-3) − count(foot-3) == 1` ⇒ 会被破坏（19 个候选中 17 安全 / 2 断裂，见 B1b′ 表）。**不要**换成 `$MASTERFILES`，也不要重跑 B1′ —— 那 2 个文件由 B1b′ 先处理后，B1′ 对它们是空操作（9/9 → 9/9、8/8 → 8/8）。判据：跑完 B1′ 后 `{`/`}` 与跑之前**相等**。

**实测（在原件副本上跑，未改仓库）**：

| 文件 | 折叠前 `{` / `}` | 折叠后 `{` / `}` |
|---|---|---|
| `modeling/ops/ops.hpp`（`:15-17` 三层，`:65-68` 四行闭合） | 4 / 4 | 3 / 3 |
| `modeling/weights/weight_parameter.hpp`（`:12-14` 三层，`:59-61` 三行闭合） | 5 / 5 | 4 / 4 |

整目录副本回归（241 文件全跑一遍）：**仅 `sessions/minicpmo_tts/simplex_session.hpp` 失衡（9 / 8）**，原因见下"三个例外"；其余 240 个全部平衡。折叠后残留三层形态 **0** 个，`src/modeling` 内 `ov::pipeline` 引用从 **1138** 处降到 **305** 处（B1/B4 抹掉的 833 处正是 `ov::pipeline::modeling` 全限定引用），剩下这 305 处**全部不属于 modeling 命名空间** —— 实测分类：`ov::pipeline::PipelineException` **157**、`ov::pipeline::safetensors` **101**、`ov::pipeline::utils` **36**、`ov::pipeline::samples` **10**、`ov::pipeline::get_version` **1**、`ov::pipeline::multimodal`（注释）**1** —— 这些由 B4 / D8 处理。

**三个必须知道的例外（都不要在本步硬凑，交给既有步骤）**：

1. **`modeling/sessions/minicpmo_tts/simplex_session.hpp` 不是连续三层** —— 它是 `namespace ov {`（`:34`）⏎ 空行 ⏎ `namespace genai { … }` 块（`:36-38`）⏎ 空行 ⏎ `namespace pipeline {`（`:40`）⏎ 空行 ⏎ `namespace modeling {`（`:42`）。B1′ 的 `\s*\n` 匹配**要求中间无内容**，因此不命中；B2 也不命中（`namespace pipeline {` 的上一行不是 `namespace ov {`）。该文件由 **B3** 的「已写全形式」规则兜住（`namespace pipeline {` 在 `namespace ov` 内 → 改成 `namespace ov::genai::modeling {` 并同样折两行闭合）。**门禁 (vii) 必须能报出它**。
2. **`modeling/sample/modeling_minicpmo_export/minicpmo_export_commands.hpp` 与 `modeling/provider/sdk_fingerprint.hpp.in` 不是 modeling 声明** —— 前者的第三行是 `namespace samples {`（`ov::pipeline::samples::minicpmo`），后者是 `.in` 模板文件（不在 `*.hpp` / `*.cpp` 的 `find` 作用集里）。两者都**不动**：`samples` 命名空间随 B2 一起改到 `ov::genai::pipeline::samples` 即可；`.in` 文件若模板生成了三层声明，其产物在构建期生成、不参与 `3.2b` 的静态 grep，**但要在 Phase 3 收尾时 `grep -rn 'namespace pipeline {' $EXT/src/modeling/provider/sdk_fingerprint.hpp.in` 确认只有 1 处（紧跟 `namespace ov {` 且下一行是 `namespace modeling {`）**，若 B2 之后仍是裸形态，按例外 1 的方式手工改。
3. **单行「已写全」的 `namespace ov::pipeline::modeling…` 必须先由 B1′ 改成 `ov::genai::modeling…`，不能留给 B3** —— 实测路径是 `modeling/io_names.hpp:5`（**没有 `core/` 这一层**；`modeling/models/qwen3_omni/io_names.hpp:7` 是另一个文件），另有 `provider/{provider_abi.hpp:11,runtime_contract.{hpp:15,cpp:13}}`、`provider/roles.hpp:5`、`models/minimax_h3/*`、`models/qwen3_omni/{input_planner,ir_stems,roles}.hpp`、`models/qwen3_tts/qwen3_tts_config.*`、`models/flashvsr/ir_stems.hpp` 等共 22 处。
   **顺序陷阱**：B3 的正则 `s/\bnamespace ov::pipeline\b/…/` 会把它们改成 `ov::genai::pipeline::modeling::models`（它只补 `genai::`，不删 `pipeline::`），之后 B1 的 `\bov::pipeline::modeling\b` **再也匹配不到** —— 串已变成 `ov::genai::pipeline::modeling`。所以 B1′ 必须**早于 B3**，这也与"B1′ 早于 B1/B2"一致。

##### 3.2-B1 modeling 先于 pipeline

```bash
perl -pi -e 's/\bov::pipeline::modeling\b/ov::genai::modeling/g' $MASTERFILES
```

> B1 的前提是 **B1′ 已跑完**：B1′ 折叠的是**声明**，B1 改的是**限定引用**。顺序颠倒不会报错（两条正则互不匹配对方的产出），但**验证时**必须先折叠才能断言"引用与声明同名"—— 否则会看到 `ov::genai::modeling` 引用一个并不存在的命名空间。

##### 3.2-B2 嵌套 namespace —— brace-NEUTRAL

B2 用 **C++17 嵌套命名空间声明**：把两行 `namespace ov {` + `namespace pipeline {` 换成一行 `namespace ov {` + `genai::pipeline {`，花括号增量 **0**，文件末尾原有的 `}  // namespace pipeline` 正好闭合 `genai::pipeline`。**不要**在 `namespace ov {` 内注入额外一层 `namespace genai {` —— 那会少一个闭括号（`engine/registry/model_provider.cpp` 这类文件直接编译失败），真实报错点是闭括号数不匹配，不是 registry 逻辑。

B2 的正则**不带否定前瞻**。带前瞻的版本会同时命中"`namespace pipeline {` 后紧跟任意 namespace 块"的文件（匿名 `namespace {`、`namespace test_hooks {`、`namespace utils {`、`namespace model_provider_detail {` …），这些文件的 `namespace pipeline {` 因此永远停在 `ov::pipeline` → 模块无法与改名后的 engine 对接。

**实测（`openvino.pipeline.mx` HEAD，脚本对每个 `#include`/`namespace` 行跑两条正则）**：

| 形态（两行 `namespace ov {` + `namespace pipeline {`） | 文件数 | 带前瞻 | 去掉前瞻 |
|---|---|---|---|
| `pipeline {` 后直接是声明体（`class`/`enum`/`using`/函数签名/注释） | 100 | 命中 | 命中 |
| `pipeline {` 后紧跟**另一个** namespace 块（三层声明或匿名块） | 42 | **全部跳过（编译不过）** | 命中（`modeling` 那一类已由 B1′ 先行折叠） |
| 单行 `namespace ov::pipeline {`（由 B3 处理） | — | 不命中 | 不命中 |
| `namespace ov {` + `namespace genai {`（`genai_streamer_types.hpp`，B0 迁到 `src/engine/utils/`，由 B5 的独立 per-file 改写处理） | 1 | 不命中（B2 主正则只匹配 `namespace pipeline {`） | 见 B5 |

> 统计口径 = 选源范围内 `src/cpp/{src,include}` 中**含 `namespace pipeline` 字样**的 143 个文件（`src/{engine,utils,facade}` + `src/cpp/include` 是 D2 白名单内的核；`loaders/`、`safetensors_utils/` 不迁）。`modeling/` 的 master 来源（54 文件以上）**在 `$MASTERFILES` 里**，但它的 `namespace pipeline {` 已在 **B1′ 阶段折叠掉**，B2 到达时无可匹配；`modules/` 按 §3.1 选源表不进 `$MASTERFILES`。被旧前瞻跳过的 42 个含 `src/engine/core/{bounded_thread_pool,engine_core,pipeline_impl}.cpp`、`src/engine/registry/model_registry.cpp`、`src/engine/utils/{port_type_check,yaml_utils,tensor_dump}.{cpp,hpp}`、`src/facade/*` —— 即**几乎所有** engine 侧 `.cpp`。复现：`bounded_thread_pool.cpp:15-18` 是 `namespace ov {` / `namespace pipeline {` / 空行 / `namespace {` → 旧正则"未改动"，新正则把 `:16` 改成 `namespace genai::pipeline {`，花括号 28/28 → 28/28。

```bash
# B2 的作用集 = 整个 $MASTERFILES（含 include/openvino/genai/pipeline/** 的公共头）—— exceptions.hpp 也参与改名
# 无条件匹配「两行相邻形态」：namespace ov { ⏎ <缩进>namespace pipeline {
# 不做任何否定前瞻。紧跟匿名 namespace / 三层 namespace 的文件一律命中：
#   前提：B1′ 已把 modeling/ 的三层形态折叠成单行（否则这里会把 modeling 声明错改到
#      ov::genai::pipeline::modeling）；本正则对 `namespace safetensors` 那一类仍是要的（B2/B2′ 的预期行为）
#   bounded_thread_pool.cpp:15-18  →  :16 变 namespace genai::pipeline {，:18 的 namespace { 保持
#   yaml_utils.cpp（pipeline { 后跟 namespace utils {，且文件内另有命名空间声明）→ 合法：
#     `namespace ov { namespace genai::pipeline { namespace utils {` 与 master 的 `namespace utils {}`（源文件另有独立声明）等价
perl -0pi -e 's/namespace ov \{\s*\n(\s*)namespace pipeline \{/namespace ov {\n$1namespace genai::pipeline {/g' $MASTERFILES

# B2′：safetensors_utils 是内部实现（非对外契约）→ 三层声明也一起改名（去掉前瞻再跑一遍）
#   去掉了前瞻后 B2 本身已能命中三层形态，B2′ 因此变为【幂等重跑】（对已改成的 `namespace genai::pipeline {` 不再匹配），
#   保留它是为了让作用集显式钉在 src/safetensors_utils/**（即使选源表漏收该目录也不会漏改）。
#   该目录【不落盘】（整组不迁，见 §3.1-0 裁决）→ find 返回空，本命令是无副作用的空跑。
#   必须包一层“目录存在才跑”，否则 `perl -0pi` 在无文件参数时会挂住等 stdin：
if [ -d src/safetensors_utils ]; then
  perl -0pi -e 's/namespace ov \{\s*\n(\s*)namespace pipeline \{/namespace ov {\n$1namespace genai::pipeline {/g' \
       $(find src/safetensors_utils -name '*.hpp' -o -name '*.cpp')
fi

# B2″：兜住"同一文件内第二个 `namespace pipeline {`"——它的上一行不是 `namespace ov {`，
#      所以上面那条相邻形态的正则永远不命中。作用集 = 已确认位于 `namespace ov` 之内、且 B2 之后仍残留裸
#      `namespace pipeline {` 的文件（实测 master HEAD 恰好 2 个，见下表）：
#        src/engine/registry/model_provider.hpp:42  ← 【B1b′ 之后的行号，原为 :44】
#           （同一 `namespace ov` 内、block 1 已被 B1b′ 折成 genai::modeling 之后，剩下的那个
#            pipeline 块；它的上一行是空行而非 `namespace ov {`，所以 B2 永不命中）
#        不要把它描述成"第一个 pipeline 块闭合后重新开一个 ov::pipeline" —— block 1 从来
#           不是 pipeline 块（它是 modeling::weights 的前向声明块，归 B1b′）。按文档全序
#           B1b′→B1′→B2 跑完之后，本文件只剩这 1 个 pipeline 块。
#        safetensors_utils 整组不落盘 → 该目录下的第二个候选不复存在，作用集里只有 model_provider.hpp 一个。
#      genai_streamer_types.hpp:166 **不在 B2″ 作用集** —— 它的形态是
#        `namespace ov {` + `namespace genai {`（不是 `pipeline`），归 B5 的独立 per-file 改写。
#      做法：只对这些文件把**剩余那行**改成单行相对形式，并保留它的作用域语义（见下方"为什么是 genai::pipeline"）。
#      文件不存在时不得报错；`perl -i` 对不存在的文件会以 "No such file" 退出，故逐个判存在。
for f in src/engine/registry/model_provider.hpp ; do
  [ -f "$f" ] || continue
  perl -0pi -e 's/^(\s*)namespace pipeline \{/$1namespace genai::pipeline {/mg' "$f"
done
# 守卫：safetensors_utils 整组不落盘，目录整体不得出现。
test ! -d src/safetensors_utils && echo OK-b2pp-no-safetensors-dir
```

##### 3.2-B2′ 与 B2″ —— 同一文件内的第二个 `pipeline` 块

**B2′**（safetensors 层）：B2 去掉前瞻后已能命中三层形态，B2′ 因此是**幂等重跑** —— 作用集显式钉在 `src/safetensors_utils/**`，即使选源表漏收该目录也不会漏改。该目录**整组不落盘**（§3.1-0 裁决），`find` 返回空，本命令是无副作用的空跑；必须包一层"目录存在才跑"，否则 `perl -0pi` 在无文件参数时会挂住等 stdin。为什么不直接删掉这一段：保留它才能钉住作用集，将来目录迁回即自动生效。

```bash
# B2′：safetensors_utils 是内部实现（非对外契约）→ 三层声明也一起改名（去掉前瞻再跑一遍）
#   去掉了前瞻后 B2 本身已能命中三层形态，B2′ 因此变为【幂等重跑】（对已改成的 `namespace genai::pipeline {` 不再匹配），
#   保留它是为了让作用集显式钉在 src/safetensors_utils/**（即使选源表漏收该目录也不会漏改）。
#   该目录【不落盘】（整组不迁，见 §3.1-0 裁决）→ find 返回空，本命令是无副作用的空跑。
#   必须包一层"目录存在才跑"，否则 `perl -0pi` 在无文件参数时会挂住等 stdin：
if [ -d src/safetensors_utils ]; then
  perl -0pi -e 's/namespace ov \{\s*\n(\s*)namespace pipeline \{/namespace ov {\n$1namespace genai::pipeline {/g' \
       $(find src/safetensors_utils -name '*.hpp' -o -name '*.cpp')
fi
```

**B2″**（同文件第二个 `pipeline` 块）：B2 的相邻形态正则要求 `namespace pipeline {` 的上一行是 `namespace ov {`；`model_provider.hpp` 的 block 2 上一行是空行，因此永不命中，由 B2″ 兜住。作用集实测恰好 1 个（B1b′ 之后的 `:42`，原 `:44`）；`genai_streamer_types.hpp` 的形态是 `namespace ov {` + `namespace genai {`，**不在** B2″ 作用集，归 B5 的 per-file 改写。**为什么用相对形式 `genai::pipeline`**：`:34` 的 `namespace ov {` 一直开到 `:119`，写成相对形式与 B2 的产出完全同形、brace 中性，且**不需要**判断外层 `ov` 是否还在。

```bash
# B2″：兜住"同一文件内第二个 `namespace pipeline {`"——它的上一行不是 `namespace ov {`，
#      所以上面那条相邻形态的正则永远不命中。作用集 = 已确认位于 `namespace ov` 之内、且 B2 之后仍残留裸
#      `namespace pipeline {` 的文件（实测 master HEAD 恰好 2 个，见下表）：
#        src/engine/registry/model_provider.hpp:42  ← 【B1b′ 之后的行号，原为 :44】
#           （同一 `namespace ov` 内、block 1 已被 B1b′ 折成 genai::modeling 之后，剩下的那个
#            pipeline 块；它的上一行是空行而非 `namespace ov {`，所以 B2 永不命中）
#        不要把它描述成"第一个 pipeline 块闭合后重新开一个 ov::pipeline" —— block 1 从来
#           不是 pipeline 块（它是 modeling::weights 的前向声明块，归 B1b′）。按文档全序
#           B1b′→B1′→B2 跑完之后，本文件只剩这 1 个 pipeline 块。
#        src/engine/utils/genai_streamer_types.hpp:166 **不在 B2″ 作用集** —— 它的形态是
#        `namespace ov {` + `namespace genai {`（不是 `pipeline`），归 B5 的独立 per-file 改写。
#      做法：只对这些文件把**剩余那行**改成单行相对形式，并保留它的作用域语义（见下方"为什么是 genai::pipeline"）。
#      文件不存在时不得报错；`perl -i` 对不存在的文件会以 "No such file" 退出，故逐个判存在。
for f in src/engine/registry/model_provider.hpp ; do
  [ -f "$f" ] || continue
  perl -0pi -e 's/^(\s*)namespace pipeline \{/$1namespace genai::pipeline {/mg' "$f"
done
# 守卫：safetensors_utils 整组不落盘，目录整体不得出现。
test ! -d src/safetensors_utils && echo OK-b2pp-no-safetensors-dir
```

##### 3.2-B2″ 实测口径与 before/after 逐行验证

**以下常量在 `openvino.pipeline.mx` 的一个具体 HEAD 上测得。执行时必须重测，不得照抄常量** —— `namespace pipeline {` 的数量随每次 merge 变化，写死常量必然在某次 rebase 后误报。

| 口径 | 数值 |
|---|---|
| `grep -rlE '^\s*namespace pipeline \{' --include=*.hpp --include=*.cpp src/cpp/src src/cpp/include` → **文件数** | **547** |
| 同上 → **行数** | **567** |
| 限定到细节表核心目录（`src/{engine,utils,facade}` + `include` + `modeling`；不含 `loaders`/`safetensors_utils`）→ 文件数 | **359（旧口径；新口径须现测，会变小）** |
| **B2 相邻形态正则命中后**仍残留裸 `namespace pipeline {` 的文件（即 B2″ 的作用集） | **2** —— 见下两行（`genai_streamer_types.hpp` 已移出） |
| 其中 `modeling/**` 内的残留 | **1**（`modeling/sessions/minicpmo_tts/simplex_session.hpp`，由 B1′ 例外 1 / B3 处理，**不在 B2″ 作用集**） |
| 其余（`modeling/` 外）的残留 | **0**（`engine/registry/model_provider.hpp` 在 **B1b′ 之后**已不再有裸 `namespace pipeline {` —— 它的 block 1 被 B1b′ 折成 `ov` + `genai::modeling`，只剩 `:42` 那一个 block，B2 的相邻形态正则**不**命中、仍由 B2″ 兜） |

即 **547 文件 / 567 行** → B2 命中后剩 **2 行裸 `namespace pipeline {`**（`model_provider.hpp:42` 1 + `simplex_session.hpp:40` 1），B2″ + B1′ + **B1b′** 之后应为 **0**。

> `model_provider.hpp` 的 **B2″ 作用集归属不变**（`:42` 的 block 2 仍由 B2″ 改），但它的 **block 1 归属是 B1b′**：把 `:35` 写成"B2 的相邻形态正则命中 `:34`+`:35`"只在**孤立跑 B2** 时成立；按文档全序（B1b′→B1′→B2）跑时，`:35` 在到达 B2 之前已被 B1b′ 变成 `namespace genai::modeling {`，B2 根本不匹配它。

**master 原件 `src/cpp/src/engine/registry/model_provider.hpp`（120 行，`{` 10 / `}` 10）：**

| 行 | 原文 | B2 之后 | B2″ 之后 |
|---|---|---|---|
| 34 | `namespace ov {` | 不变 | 不变 |
| 35 | `namespace pipeline {` | **B1b′ 已改成 `namespace genai::modeling {`** → B2 不命中 | — |
| 36 | `namespace modeling {` | **B1b′ 已删除（并入 `:35`）** | 不变 |
| 37 | `namespace weights {` | 不变 | 不变 |
| 38–39 | `class WeightSource;` / `class WeightFinalizer;` | 不变（现在归 `ov::genai::modeling::weights`） | 不变 |
| 40–42 | `}  // weights` / `}  // modeling` / `}  // pipeline` | `}  // weights` / `}  // modeling`（B1b′ 删掉了多余的 `// pipeline` 闭合行） | 不变 |
| **43** | *(空行)* | 不变 | 不变 |
| **44→42** | **`namespace pipeline {`**（B1b′ 之后行号前移 2；上一行是空行，**不是** `namespace ov {` → B2 永不命中） | **仍是裸 `namespace pipeline {`** | **→ `namespace genai::pipeline {`** |
| 45–118 | 声明体（`ModelBuildPayload`、`ModelBuildRequest`、`IModelProvider`、`validate_provider_contract`、`make_modeling_build_payload`） | 不变 | 不变 |
| **119→117** | **`}  // namespace pipeline`** | 不变 | **不变** ← 它闭合的就是 block 2 的 `genai::pipeline` |
| 120→118 | `}  // namespace ov` | 不变 | 不变 |

**关键点**：`:35` 的块**根本不是 pipeline 块** —— 它是 `modeling::weights` 的前向声明块，B1b′ 把它折成 `ov` + `genai::modeling` 之后，B2″ **只剩一个** `pipeline` 块要处理（block 2）。正确顺序下的终态是**一个** `genai::pipeline` 开局，不是一个 `genai::modeling` 加两个 `genai::pipeline`：


**花括号实测**：master 原件 `{` **10** / `}` **10** → B1b′ 之后 **9 / 9**（去掉一层 `pipeline`，净删一对）→ B2/B2″ 各只做**同形替换**（`namespace X {` → `namespace Y {`），不增删任何花括号 → 终态仍是 **9 / 9**。

**B2″ 的后置门禁**（执行时以实际文件为准）：
```bash
# model_provider.hpp：block 1 → genai::modeling（B1b′），block 2 → genai::pipeline（B2″）
grep -c 'namespace genai::pipeline {' src/engine/registry/model_provider.hpp                # == 1
grep -c 'namespace genai::modeling {' src/engine/registry/model_provider.hpp                # == 1
grep -c '^\s*namespace pipeline {'   src/engine/registry/model_provider.hpp                # == 0
grep -o '{' src/engine/registry/model_provider.hpp | wc -l                                  # == 9
grep -o '}' src/engine/registry/model_provider.hpp | wc -l                                  # == 9
# safetensors_utils 整组不落盘 → 不能 grep 一个不存在的文件（grep 会以 2 退出），改为负向断言：
test ! -f src/safetensors_utils/safetensors_weight_finalizer.hpp && echo OK-no-weight-finalizer
test ! -d src/safetensors_utils && echo OK-no-safetensors-dir
# genai_streamer_types.hpp 由 B5 的独立改写负责（不是 B2″）：形态是 `namespace ov {` + `namespace genai {`（StreamerVariant）
#   紧随其后另起同级 `namespace genai::pipeline {`（6 个上游不存在的名字，其中 VideoStreamerBase 是别名）
grep -c '^namespace genai::pipeline {' src/engine/utils/genai_streamer_types.hpp             # == 1
grep -cE '^namespace genai *\{'      src/engine/utils/genai_streamer_types.hpp             # == 1（StreamerVariant 的宿主，必须存在）
```

**门禁 (viii)：B1b′→B1′→B2→B2″ 全序之后，全树不得有"同层两个 `(genai::)?pipeline` 开局"（期望 0）**

这条门禁是 B1b′ 的验收，也是"double-scope"的唯一可执行判据。它按**花括号深度**判定：两个 `namespace (genai::)?pipeline {` 出现在**同一个 depth** 上即失败（shape C 与"同文件第二个 pipeline 块"共同的体检项）。**实测期望值 0**：

```bash
# 门禁 (viii)：同层重复 pipeline 开局检测，期望 0 行（awk 退出码 1 = 有违规）
find $EXT/src $EXT/include -name '*.hpp' -o -name '*.cpp' | xargs awk '
  FNR==1 { delete seen; depth=0 }
  {
    if ($0 ~ /^[ \t]*namespace[ \t]+(genai::)?pipeline[ \t]*\{/) {
      if (depth in seen) { printf "%s:%d depth=%d (first opening at %d)\n", FILENAME, FNR, depth, seen[depth]; bad=1 }
      else seen[depth]=FNR
    }
    n=gsub(/\{/,"{"); m=gsub(/\}/,"}"); depth += n-m
  }
  END { exit bad }
' | tee /tmp/gate_viii.txt
test ! -s /tmp/gate_viii.txt && echo OK-gate-viii-no-double-pipeline-scope   # 期望打印这一行
```

**实测（在副本上按 B1b′→B1′→B2→B2″ 全序跑，未改仓库）**：

| 阶段 | 门禁 (viii) 命中数 | 命中项 |
|---|---|---|
| master 原件（未跑任何 Pass） | **20** | 全是 shape B/C 的三层块（`modeling_qwen3.hpp:35` 等 16 个 modeling 文件 + `model_provider.hpp:44` + `vision_graph_utils.hpp:33` + `loaders/model_config.hpp:37` + `moe_config_cache_registry.hpp:21`） |
| **只跑 B1′（文档作用集 `find src/modeling`）+ B2 + B2″** | **4** | **`engine/registry/model_provider.hpp:44`（真缺陷，B1b′ 缺失）**、`loaders/model_config.hpp:37`、`modules/utility/multimodal/{moe_config_cache_registry.hpp:21,vision_graph_utils.hpp:33}` —— 后三者在 `$MASTERFILES` 之外 |
| **B1b′→B1′→B2→B2″ 全序** | **2** | 仅剩 `loaders/model_config.hpp:37` 与 `modules/utility/multimodal/moe_config_cache_registry.hpp:21`，**两者都不在 `$MASTERFILES`**（`loaders/` 不迁；`modules/` 按 §3.1 选源表不迁）。**对 `$MASTERFILES` 取交集后 = 0** |

> **期望值 0、全树可能残留 2**：`loaders/` 与 `modules/` 不进 `$MASTERFILES`，Pass B 不碰它们，故对整棵落盘树跑会看到 2 处。两条断言都保留：**落盘树 ≤ 2 且全部落在 `{loaders,modules}/` 下**，**`$MASTERFILES` 内 == 0**（`comm -12 <(sort /tmp/all_ext_files.txt) <(sort $MASTERFILES) | xargs awk ...同一段 awk...`）。
> **顺序依赖（必须最后跑）**：B1′ 的 foot 正则只匹配 foot-3，shape C 是 foot-2 → 只跑 B1′ 会留下"折开不折闭"的断裂（`model_provider.hpp` 实测 10/10 → 8/10），而门禁 (viii) 对断裂**不敏感**（只看开局深度）。**因此必须与门禁 (ix) 配对**：实测只跑 B1′ 时平衡门禁抓出 `{=8 }=10`，跑完 B1b′ 后回到 `{=9 }=9` —— 这就是"double-scope 本身可编译、但 B1′ 会把它变成不可编译"的完整证据链。

##### 3.2-B5-sup `genai_streamer_types.hpp` 的所有权与命名空间归属

`genai_streamer_types.hpp` 是 `AudioStreamerVariant` / `VideoStreamerVariant` 的**唯一**定义点，它同时被两侧使用：引擎侧（`port_type_check.cpp`、`streamer_utils.hpp`）只 include 这一个头，模块侧（`text_to_speech_module.cpp` 等）在 `ov::genai::pipeline` 里写裸名。它的文件归属与每个名字的命名空间归属必须分开裁决 —— 文件一起落，名字分两处。

**文件裁决（一条规则）**：取 **master 版**，从公共头目录**迁出**到 `src/engine/utils/`；dev 副本**不复制**。落点为 `$EXT/src/engine/utils/genai_streamer_types.hpp`，由 B0 的 `mv`（公共头目录 20 → 19，净终局 22 见附录 B.4a）产生，文件在 `$MASTERFILES` 里，不进 A0-1 的作用集。

```bash
cd $EXT
# 文件归属：占位全为 0 —— 公共头目录下不得残留，dev 副本不得存在，落点必须恰好一份
find include/openvino/genai -name 'genai_streamer_types.hpp' | wc -l          # == 0
grep -c 'genai_streamer_types' /tmp/dev_per_file_source_table.tsv               # == 1（且该行 col2 为 DEV 判定被 MASTER 覆盖）
test -f src/engine/utils/genai_streamer_types.hpp && echo OK-master-copy-only
grep -c 'OmniSpeechStreamerVariant' src/engine/utils/genai_streamer_types.hpp   # == 0（别名块已删，见 3c 的删除块）
```

##### 3.2-B5-sup-1 归属裁决（谁留在 `ov::genai`，谁进 `ov::genai::pipeline`）

`namespace genai {` 允许**部分**重写：只改需要搬走的那几个名字，不做整块改写。7 个名字的最终归属如下表，其中 `StreamerVariant` 留在 `ov::genai` 顶层，其余 6 个进兄弟命名空间 `ov::genai::pipeline`。

| 名字 | 最终拼写 | 落点 | 理由 |
|---|---|---|---|
| `StreamerVariant` | `ov::genai::StreamerVariant` | `namespace genai {` 内 | 消费者 `port_type_check.cpp:73` 写 `typeid(std::shared_ptr<ov::genai::StreamerVariant>)` 且该 TU 只 include 引擎头；搬进 `pipeline` 即 `'StreamerVariant' is not a member of 'ov::genai'` |
| `AudioStreamerBase` | `ov::genai::pipeline::AudioStreamerBase` | `namespace genai::pipeline {` 内 | 上游无此名，模块侧写裸名 |
| `AudioStreamerCallback` | `ov::genai::pipeline::AudioStreamerCallback` | 同上 | 同上 |
| `AudioStreamerVariant` | `ov::genai::pipeline::AudioStreamerVariant` | 同上 | `port_type_check.cpp:71` 与模块侧裸名同一类型 |
| `VideoStreamerBase` | `ov::genai::pipeline::VideoStreamerBase`（**别名**） | 同上，单行 `using` | 指向 `ov::genai::pipeline::facade::VideoStreamerBase`；导出宏归属随 host 已导出的符号走，不产生第二份定义、不产生第二份 typeinfo |
| `VideoStreamerCallback` | `ov::genai::pipeline::VideoStreamerCallback` | 同上 | 上游无此名 |
| `VideoStreamerVariant` | `ov::genai::pipeline::VideoStreamerVariant` | 同上 | `port_type_check.cpp:83` 与模块侧裸名同一类型 |

**`VideoStreamerBase` 的别名形态**（不写 `class`，导出宏归 host 头 `openvino/genai/pipeline/facade/video_streamer.hpp`）：

```cpp
namespace genai::pipeline {
using VideoStreamerBase = ov::genai::pipeline::facade::VideoStreamerBase;   // 别名，typeinfo 随 host 已导出符号
}  // namespace genai::pipeline
```

**`AudioStreamerBase` / `StreamingStatus` 的最终拼写**：`AudioStreamerBase` 走与 `VideoStreamerBase` **同一条规则** —— 若上游 facade 已有 host 定义，则在此头写成别名 `using AudioStreamerBase = ov::genai::pipeline::facade::AudioStreamerBase;`；master 版此处是 `class`，因此保留 class 形态会与 facade host 形成两份定义。`StreamingStatus` **不进本头**，也不在 extension 重新声明：它的唯一来源是上游 `openvino/genai/streamer_base.hpp`（`ov::genai::StreamingStatus`），本头在 B5 的 include 改写里显式引入这一行，任何名字都不得在 extension 侧二次拼出 `StreamingStatus`。

```bash
# 上游名字不得由本头自己定义
grep -cE '^(class|struct) StreamingStatus' src/engine/utils/genai_streamer_types.hpp   # == 0
grep -c 'openvino/genai/streamer_base.hpp'  src/engine/utils/genai_streamer_types.hpp  # == 1
# VideoStreamerBase 是别名，class 形态不存在
grep -c 'class VideoStreamerBase'          src/engine/utils/genai_streamer_types.hpp  # == 0
grep -c '^using VideoStreamerBase = '      src/engine/utils/genai_streamer_types.hpp   # == 1
```

**`namespace genai {` 的部分重写做法**：只在 `StreamerVariant` 之后闭合 `genai`，再与它**同级**开 `genai::pipeline`，把 6 个名字写在里面。C++17 的嵌套命名空间声明是**相对**的 —— 若把 `namespace genai::pipeline {` 放在 `namespace genai {` 内部，实际产出 `ov::genai::genai::pipeline`，全部 `ov::genai::pipeline::*` 都变成"未声明"。落盘后的正确骨架（`}` 与 `{` 各 6 个）：

```cpp
namespace ov {
namespace genai {
  // 注释 + 唯一一处定义，KEEP 在 ov::genai
  using StreamerVariant = std::variant<std::function<std::string(ov::genai::StreamingStatus)>,
                                       std::shared_ptr<ov::genai::StreamerBase>,
                                       std::monostate>;
}  // namespace genai                        // 先闭合，与 pipeline 同级
namespace genai::pipeline {                  // 与 genai 同级（都在 ov 内），不是嵌套
  class AudioStreamerBase { … };             // AudioStreamerBase（或别名，见上）
  using AudioStreamerCallback  = …;
  using AudioStreamerVariant   = …;
  using VideoStreamerBase      = ov::genai::pipeline::facade::VideoStreamerBase;
  using VideoStreamerCallback  = …;
  using VideoStreamerVariant   = …;
}  // namespace genai::pipeline
}  // namespace ov
```

**三个使用点的最终拼写**（落地后逐一成立，不改写）：

- `port_type_check.cpp:71` → `typeid(std::shared_ptr<ov::genai::pipeline::AudioStreamerVariant>)`
- `port_type_check.cpp:73` → `typeid(std::shared_ptr<ov::genai::StreamerVariant>)`（**不带 `pipeline`**）
- `port_type_check.cpp:83` → `typeid(std::shared_ptr<ov::genai::pipeline::VideoStreamerVariant>)`

模块侧（`text_to_speech_module.cpp`、`streamer_utils.hpp` 的模板/注释）在 `namespace ov::genai::pipeline` 内写**裸名**：`AudioStreamerVariant` / `VideoStreamerVariant` / `VideoStreamerBase`。

**删除旧别名块**（master `:166-173` 的 `namespace pipeline { using OmniSpeechStreamerVariant = genai::AudioStreamerVariant; }`，全目标集内无使用者）：

```bash
python3 - <<'PY'
import re, pathlib
p = pathlib.Path("src/engine/utils/genai_streamer_types.hpp")
s = p.read_text()

# 1) 插入 facade host 头（VideoStreamerBase 别名的宿主，已由 streamer_base.hpp 提供 StreamingStatus）
inc = '#include "openvino/genai/streamer_base.hpp"\n'
assert s.count(inc) == 1
s2 = s.replace(inc, inc + '#include "openvino/genai/pipeline/facade/video_streamer.hpp"\n', 1)

# 2) 删除 OLD alias 块，锚定其内容且其后紧跟 `}  // namespace ov`
s3 = re.sub(r"\nnamespace pipeline \{\n(?:(?!\}\s*// namespace pipeline).*\n)*?\}  // namespace pipeline\n\n(?=\}  // namespace ov)",
            "\n", s2, count=1)
assert s3 != s2, "OmniSpeechStreamerVariant alias block not removed"
assert "OmniSpeechStreamerVariant" not in s3
p.write_text(s3)
print("BRACE", s.count("{"), s.count("}"), "->", s3.count("{"), s3.count("}"))   # 7 7 -> 6 6
PY
```

##### 3.2-B5-sup-2 `SYNC RULE` 自检

master 引擎头 `:52-56` 写着 `SYNC RULE: … rerun scripts/check_genai_types_sync.py`。该脚本**完全不检查这个头**（`grep -n 'genai_streamer_types\|AudioStreamerVariant\|genai_omni_types' scripts/check_genai_types_sync.py` → 0 命中），它只比对 4 个 shadow/facade 文件（`UPSTREAM_LLM/VLM` + `SHADOW_LLM` + `SHADOW_DECL`）。因此 `check_genai_types_sync.py` **不迁**：它校验的是 shadow 层签名同步，而 extension 的 `genai_streamer_types.hpp` 是 engine-safe 复制，不参与 shadow 层；迁进来只会引入对 `thirdparty/` submodule 的路径耦合。

**但"不迁脚本"不等于"不守护不变量"** —— 注释原意（本头的 `StreamerVariant` 与上游 `alternatives` 等价）仍是硬性要求，用下面两条判据钉住。

```bash
# G7-c：引擎头的 StreamerVariant 必须与上游的 alternatives 逐项相同（零外部依赖）
# 上游定义点随 submodule 版本漂移：可能在 llm_pipeline.hpp，也可能已拆到 llm_pipeline_types.hpp
# ⇒ 必须按候选列表回退查找，写死单一路径会直接 sys.exit
python3 - <<'PY'
import re, pathlib, sys
CANDS = ["thirdparty/openvino.genai/src/cpp/include/openvino/genai/llm_pipeline.hpp",
         "thirdparty/openvino.genai/src/cpp/include/openvino/genai/llm_pipeline_types.hpp"]
def alts(s):
    m = re.search(r"using StreamerVariant\s*=\s*std::variant<(.+?)>;", s, re.S)
    return re.sub(r"\s+", "", m.group(1)) if m else None
up = next((a for a in (alts(pathlib.Path(p).read_text()) for p in CANDS if pathlib.Path(p).exists()) if a), None)
if up is None:
    sys.exit("upstream StreamerVariant not found in any candidate header")
en = alts(pathlib.Path("src/engine/utils/genai_streamer_types.hpp").read_text())
assert en and up == en, f"SYNC RULE violated:\n upstream={up}\n engine  ={en}"
print("OK-streamer-variant-in-sync")
PY
```

**编译期二元断言**（`SYNC RULE` 的机器版：两个消费者必须各自编译，且同一 TU 里重复 `using` 不得报 `conflicting declaration`）：

```bash
# G7-a：StreamerVariant 必须在 ov::genai（KEEP），且不在 pipeline 子命名空间
sv=$(grep -n '^using StreamerVariant =' src/engine/utils/genai_streamer_types.hpp | cut -d: -f1)
cg=$(grep -n '^}  // namespace genai$'  src/engine/utils/genai_streamer_types.hpp | cut -d: -f1)
[ -n "$sv" ] && [ -n "$cg" ] && [ "$sv" -lt "$cg" ] && echo OK-StreamerVariant-in-ov-genai
grep -c '^namespace genai::pipeline *{' src/engine/utils/genai_streamer_types.hpp   # == 1
grep -c 'using StreamerVariant'         src/engine/utils/genai_streamer_types.hpp   # == 1（不得出现第二份 in pipeline）

# G7-b【关键】只含引擎头的消费者（= port_type_check.cpp:73 的行为版）
cat > /tmp/b5s_engine_only.cpp <<'EOF'
#include "engine/utils/genai_streamer_types.hpp"
#include <memory>
#include <typeinfo>
int main() { return &typeid(std::shared_ptr<ov::genai::StreamerVariant>) ? 0 : 1; }
EOF
g++ -std=c++17 -fsyntax-only -I$EXT/include -I$EXT/src /tmp/b5s_engine_only.cpp && echo OK-engine-only-consumer

# 同时看到上游头与引擎头（重复 using 必须等价，否则 conflicting declaration）
cat > /tmp/b5s_both.cpp <<'EOF'
#include "openvino/genai/llm_pipeline.hpp"
#include "engine/utils/genai_streamer_types.hpp"
#include <typeinfo>
int main() { return typeid(ov::genai::StreamerVariant) == typeid(ov::genai::StreamerVariant) ? 0 : 1; }
EOF
g++ -std=c++17 -fsyntax-only -I$EXT/include -I$EXT/src /tmp/b5s_both.cpp && echo OK-no-conflicting-using
```

**骨架形状的补充判据**（`grep -c` 无法区分嵌套与同级 —— 两种写法都返回 1，所以必须再看层级）：

```bash
np_line=$(grep -nE '^namespace genai::pipeline *\{' src/engine/utils/genai_streamer_types.hpp | cut -d: -f1)
cg_line=$(grep -n '^}  // namespace genai$'         src/engine/utils/genai_streamer_types.hpp | cut -d: -f1)
[ -n "$np_line" ] && [ -n "$cg_line" ] && [ "$cg_line" -lt "$np_line" ] && echo OK-not-nested || echo "FAIL: genai::pipeline is nested inside genai (=> ov::genai::genai::pipeline)"
grep -c '^namespace pipeline {' src/engine/utils/genai_streamer_types.hpp          # == 0（别名块已删）
grep -c 'namespace genai'       src/engine/utils/genai_streamer_types.hpp          # == 4（`namespace genai {`、`namespace genai::pipeline {` 两条闭合注释）
grep -o '{' src/engine/utils/genai_streamer_types.hpp | wc -l                      # == 6
grep -o '}' src/engine/utils/genai_streamer_types.hpp | wc -l                      # == 6
```

> 若将来 extension 也打包 `compat/` shadow 层，则 `check_genai_types_sync.py` 必须完整迁入并重判本节。

##### 3.2-B3 已写全形式的 namespace

有些源文件用单行开启形态 `namespace ov::pipeline {`，B2 只匹配 `namespace pipeline {` 够不到，故单独一步：

```bash
perl -pi -e 's/\bnamespace ov::pipeline\b/namespace ov::genai::pipeline/g' $MASTERFILES
```

`\b` 保证 `myov::pipeline` 这类标识符前缀不被误改。
##### 3.2-B4 限定引用

把所有**限定引用**（`ov::pipeline::X`、`::ov::pipeline::X`、`foo::ov::pipeline::X`）同步改到新命名空间：

```bash
perl -pi -e 's/(?<!\w)ov::pipeline\b/ov::genai::pipeline/g' $MASTERFILES
```

**lookbehind 只排除词字符，不排除 `:`**。这是一个必须记住的陷阱：旧正则 `(?<![\w:])` 会放过任何前面带 `:` 的站点，也就是 `::ov::pipeline`（全局限定）与 `foo::ov::pipeline` 两种形态，实测漏改 **97 行 / 23 文件**：

实测：`grep -rnP '(?<![\w:])ov::pipeline\b' src/cpp` → **2115**；`grep -rnP '(?<!\w)ov::pipeline\b' src/cpp` → **2212**；差值 = `::ov::pipeline\b` 站点 **97 行 / 23 文件**。

漏改的站点里**包含注册宏本身**，这是"没有任何模块能注册"的致命点：

```
src/cpp/include/pipeline/engine/registry/module_factory.hpp:182:  const ::ov::pipeline::ModuleRegistrar<::ov::pipeline::module_class> ov_pipeline_module_registrar_##module_class(
src/cpp/include/pipeline/engine/registry/module_factory.hpp:188:  __attribute__((used)) const ::ov::pipeline::ModuleRegistrar<::ov::pipeline::module_class>
```

即 `PIPELINE_REGISTER_MODULE*` 展开后引用 `::ov::pipeline::ModuleRegistrar` —— 类已被 B2/B3 改名到 `ov::genai::pipeline`，但显式全局限定名还指向 `ov::pipeline` → **每个含 `PIPELINE_REGISTER_MODULE*` 的 `.cpp` 编译失败**（`ov::pipeline::ModuleRegistrar is not a member of ov::pipeline`）。

验证命令（必须输出 `ov::genai::pipeline` 两次、不再残留 `::ov::pipeline`）：

```bash
sed -n '182p;188p' $EXT/include/openvino/genai/pipeline/engine/registry/module_factory.hpp \
  | perl -pe 's/(?<!\w)ov::pipeline\b/ov::genai::pipeline/g' | grep -c '::ov::genai::pipeline'
# == 2（排除 `:` 的旧正则在这两行上是 0 —— 一个都没改）
```

`(?<!\w)` 保留 `\b` 的作用（`myov::pipeline` 不匹配）同时放行 `::`；副作用是 `a::ov::pipeline::X` → `a::ov::genai::pipeline::X`，该形态只出现在 23 个文件的 `using ::ov::pipeline::X;` / `::ov::pipeline::ModuleRegistrar<...>`，改写后语义正确。门禁 (ii) 的 `grep -rnE '\bov::pipeline\b' $MASTERFILES` 用 `\b`（不含 `:`），**能**抓出漏改的 `::ov::pipeline` —— **别把门禁正则也写成 `(?<![\w:])`。**

##### 3.2-B5 include 路径（源树 shim vs 公共头两种形态）

B5 对**全部 `$MASTERFILES`** 生效（含 B0 复制进来的 20 个公共头与源树 re-export shim）。**include 路径必须同时保留两种形态**：**源树 shim**（`"engine/core/exceptions.hpp"`，相对 `src/` 根，内部 TU 用、解析到 extension 自己的 shim）**原样不动**；**公共头**（`"openvino/genai/pipeline/..."`，**只有 22 个公共头**用这个前缀）由 B5 把 `pipeline/...` 前缀改写到这里。

master 源文件里对内部头的 include 本来就是 `"engine/..."` / `"utils/..."` / `"modeling/..."` 形态（`"loaders/..."` 随该目录不迁而消失），已经正确，**绝对不能改** —— 改成 `openvino/genai/pipeline/engine/...` 会指向不存在的目录，与 A2 的决策完全相反。**内部 `"engine/…"` include 保持原样、不得触碰。**

**必须扩到全部 `$MASTERFILES`**：每个 dev 模块都 `#include "engine/core/module_base.hpp"`，而该 shim 第 6 行是 `#include "pipeline/engine/core/module_base.hpp"`；include root 只有 `src/` + `include/`，`$EXT/include/` 下只有 `openvino/genai/pipeline/…` → 不改则每个模块 include 的 engine 头全部展开失败。

实测（HEAD，D2 白名单目录）：`#include "pipeline/…"` 站点 **66 处**（47 文件，21 处是 `.hpp` 自引用 shim）；需改写非自身站点 **45 处**；落在 `pipeline/{engine,version,facade/{direct_facade,facade_base}}` 下（B5 覆盖）**33 处** + shim 自身 1 处；指向 D2 排除目标 **12 处**（无需改写）。33 处 = **6 处** `"pipeline/engine/core/exceptions.hpp"` 真站点 + **27 处**源树 shim（`engine/core/{module_base,...}.hpp:6`、`engine/schema/*.hpp`、`facade/direct_facade.hpp:7`、`engine/version.cpp:3`、`utils/model_path_resolver.hpp:16`）。

**不会自递归**：改写结果一律加 `openvino/genai/` 前缀（`"pipeline/engine/core/module_base.hpp"` → `"openvino/genai/pipeline/engine/core/module_base.hpp"`，即 B0 复制的公共头非自身）。**没有文件的自身路径以 `openvino/genai/` 开头**，前缀单调增长一次即终止。会自包含的是**反向**写法（把 `"engine/…"` 改成 `"openvino/genai/…"`、或把公共头改回 `"pipeline/…"`），本步都不做。

**保留的精确切分（`exceptions.hpp` 同名双份）**：`#include "engine/core/exceptions.hpp"` 在合并目标集实测 **12 个文件 / 12 处**（每文件 1 处 —— `engine/core/{pipeline_runtime_context,pipeline_impl}.cpp`、`engine/registry/{provider_host,model_provider,provider_module_cache}.cpp`、`engine/schema/execution_mode.cpp`、`engine/utils/{tensor_dump,core_factory,yaml_utils}.cpp`、`utils/type_conversion.cpp`、`modules/utility/loop_module/loop_module.cpp`、`models/flashvsr.cpp`；D18: `hf_bpe_tokenizer_builder` 不迁）**原样不动**，解析到 extension 自己的源树 shim；`#include "pipeline/engine/core/exceptions.hpp"` 共 **7 处**（`engine/core/{bounded_thread_pool,dynamic_weights,engine_core}.cpp`、`engine/registry/model_registry.cpp`、`engine/environment/pipeline_environment.cpp`、`utils/model_path_resolver.cpp` 共 6 个 TU + shim 自身 `:6`）改写为 `"openvino/genai/pipeline/engine/…"`。**两集合不相交 → 涉及该头共 19 个文件。** 全仓口径（`"engine/core/exceptions.hpp"` **42** 处、`"pipeline/…"` **31** 处，master HEAD）含 D2 不迁的子系统，不能直接用；计数以 **per-file 选源表**（§3.1 Step 1）为准，文件被裁决为不迁时同步下调，**不要为凑数字改代码**。逐文件清单见门禁 (vi) 的 `RECOMPUTE`。

```bash
# 对全部 $MASTERFILES：pipeline/{engine,version,facade/{direct_facade,facade_base}} → openvino/genai/pipeline/...
# 作用集 = 公共头（B0 复制进来的 20 个文件）+ 源树 shim/直接引用公共头的 .hpp/.cpp
# 【必须先跑】B0 已把 genai_streamer_types.hpp mv 到 $EXT/src/engine/utils/。若不留这一步，下面的正则会把它的两处 include
#   ("pipeline/engine/utils/genai_streamer_types.hpp" 命中 `engine/` 分支) 改成 B0 已迁走、树内不存在的公共头路径 → 两处编译失败。
#   实测树内恰好 2 个站点：engine/utils/port_type_check.cpp:6、engine/utils/streamer_utils.hpp:28。先改成内部头形态，前缀正则就不再命中。
perl -pi -e 's#"pipeline/engine/utils/genai_streamer_types\.hpp"#"engine/utils/genai_streamer_types.hpp"#g' $MASTERFILES
grep -rn '"pipeline/engine/utils/genai_streamer_types\.hpp"' $MASTERFILES | wc -l          # == 0（预改写已清空）
grep -rn '"openvino/genai/pipeline/engine/utils/genai_streamer_types\.hpp"' $MASTERFILES | wc -l   # == 0（未被误加前缀）
#   ↑ 这两条门禁必须在【前缀正则之前】跑，否则第一条恒非 0、第二条永远看不到真实状态。

perl -pi -e 's#"pipeline/(engine/|version\.hpp|facade/(direct_facade|facade_base)\.hpp)#"openvino/genai/pipeline/$1#g' $MASTERFILES
```

**只改这一组前缀，其余 `"pipeline/…"` 保持原样**：`"pipeline/backend/*"` 与 `"pipeline/facade/genai_*"` 12 处的宿主文件本就不在 `$MASTERFILES` 里；若选源表误收，门禁 (iv) 与 A2 门禁第 2 条会报出。**shim 不需要单独一条命令**：`src/engine/core/exceptions.hpp:6` 正是上一条正则的 `engine/` 分支命中形态，全部 `$MASTERFILES` 一起跑即可，**不存在**"先改公共头再改 shim"的顺序依赖。

#### `genai_streamer_types.hpp` 的最终归属

**一句话**：保留 master 的该头文件，从公共头目录迁到 `$EXT/src/engine/utils/`；B5 对它两步 —— (i) 删掉 `:166-173` 的 `namespace pipeline {` 别名块（`OmniSpeechStreamerVariant`）；(ii) **不**改 `namespace genai {` 这一行，在它闭合并之后另起一个**同级的** `namespace genai::pipeline { … }`（同级，不是嵌套），把 6 个名字搬进去。也就是把这个 `genai` 块按名字一分为二（`VideoStreamerBase` 只留别名）：`StreamerVariant` 留在 `ov::genai`、与上游 `llm_pipeline.hpp:27` 同身份，其余 6 个进 `ov::genai::pipeline`。

**关键事实**：extension 树里的 `openvino/genai/llm_pipeline.hpp` 就是真实上游头（`fork_genai` dev `:27` 定义 `StreamerVariant`），master 该头 `:92-93` 定义**逐字符相同**的 variant 但落在 `namespace ov { namespace genai {`（`:79-80`）⇒ 同处一个 TU 且同在 `ov::genai` 就是 `using` 重定义，**这正是"必须留在 `ov::genai` 且内容逐字符相同"的证明**。其余 6 个名字上游 0 命中（`git grep` fork_genai `src/cpp/include/openvino/genai` → 0），是唯一可搬进 `ov::genai::pipeline` 的名字；例外是 `VideoStreamerBase`（dev `video_streamer.hpp:17` 另有定义，A0-2 后落 `pipeline::facade`），故改别名而非 MOVE。D2 集内真正使用只有 `engine/utils/port_type_check.cpp:70-83`。`modules/generation/vae_decoder_module/` 在 dev 与 master 上内容不同，**取 DEV**（D2 只迁 FlashVSR，见 §3.1 Step 2 (b)），dev 版 `flashvsr.hpp` 用裸名（正确）；去前缀规则只作用于 `engine/utils/streamer_utils.hpp`。

**所有权表（B5 之后 7 个名字的最终归属，逐行可断言）**：

| # | 名字 | 定义位置（master 原件） | B5 之后所在命名空间 | 上游是否有同名 | 依据 / 后果 |
|---|---|---|---|---|---|
| 1 | `StreamerVariant` | `:92-93` | **`ov::genai`**（**KEEP**） | **有** —— 上游 `llm_pipeline.hpp:27` | 身份约束：`port_type_check.cpp:73` 的 `typeid(...)` 必须与 host 运行时类型同身份；搬走 = 消失 = 编译失败 |
| 2 | `AudioStreamerBase` | `:100-110` | **`ov::genai::pipeline`**（MOVE） | 无 | `port_type_check.cpp:71` 由 B4′ 改 |
| 3 | `AudioStreamerCallback` | `:115` | **`ov::genai::pipeline`**（MOVE） | 无 | 同上 |
| 4 | `AudioStreamerVariant` | `:126` | **`ov::genai::pipeline`**（MOVE） | 无 | 同上 |
| 5 | `VideoStreamerBase` | `:133-149` | **`ov::genai::pipeline` —— 仅作【别名】** | **有** —— dev `video_streamer.hpp:17`（`pipeline::facade`） | **不能简单 MOVE**：公共头也定义同名类 → 两个 mangle（`…pipeline17VideoStreamerBaseE` vs `…pipeline6facade17…E`）。B5 换成 `using VideoStreamerBase = ov::genai::pipeline::facade::VideoStreamerBase;`；`streamer_utils.hpp:132/137/167/180` 因此命中别名 |
| 6 | `VideoStreamerCallback` | `:155` | **`ov::genai::pipeline`**（MOVE） | 无 | `streamer_utils.hpp:137/164` |
| 7 | `VideoStreamerVariant` | `:162` | **`ov::genai::pipeline`**（MOVE） | 无 | `port_type_check.cpp:83` 由 B4′ 改；dev `flashvsr.hpp` 裸名解析到它 |
| — | `OmniSpeechStreamerVariant` | `:166-173` | **删除** | 无 | D2 内 0 引用；保留会变 `ov::genai::pipeline::pipeline::…` |

**`StreamerVariant` 与上游等价（硬要求）** —— 两侧 `using` 必须**逐字符（规约空白后）相同**，顺序也算：`[0]` `std::function<StreamingStatus(std::string)>`、`[1]` `std::shared_ptr<StreamerBase>`、`[2]` `std::monostate`。

**执行**：

```bash
cd $EXT
# 0) 【先做所有权切分，再做任何 namespace 改写】KEEP ∈ ov::genai: StreamerVariant（上游 llm_pipeline.hpp:27 有，同身份）；
#    MOVE → ov::genai::pipeline: AudioStreamerBase, AudioStreamerCallback, AudioStreamerVariant, VideoStreamerBase,
#      VideoStreamerCallback, VideoStreamerVariant。实测（master HEAD，175 行）：:79 `namespace ov {`、:80 `namespace genai {`、
#      :164 `}  // namespace genai`，7 个名字全在 :80-164 这一个 genai 块里（:92/:100/:115/:126/:133/:155/:162）；:166 `namespace pipeline {` … :173 `}`。
#    ⇒ 第 2 步在 genai 闭合并之后另起**同级** `namespace genai::pipeline {`，把 5 个 MOVE 定义 + 别名包进去（不是换掉 :80 块头，否则 :172 别名编不过）。

# 1) B0 已把它移出公共头目录（见 B0）。删两个过时的 // Usage 注释段（提到 `#include "pipeline/…genai_streamer_types.hpp"`
#    与已不存在的 `genai_audio_streamer_types.hpp`、写死 `ov::pipeline::AudioStreamerBase` 等过时拼写）；
#    删后本文件不再含任何 `#include "pipeline/` 文本（门禁 (v-bis) 因此归零，无需豁免）。
python3 - <<'PY'
import re, pathlib
p = pathlib.Path("src/engine/utils/genai_streamer_types.hpp")
s = p.read_text()
before = s.count("#include")
# 两段都以 "// Usage\n// -----\n// Replace…" 开头，到空白行结束；按标记精确切除（已用 master 原件验证：只删这两块，其余 0 改动）
s2 = re.sub(r"\n// Usage\n// -----\n// Replace[^\n]*\n(?://[^\n]*\n)*?\n", "\n", s)
assert s2 != s, "Usage comment block not found"
after = s2.count("#include")
# 每段含 2 条 `//   #include "..."` 示例注释行 → 9 → 5
assert after == before - 4, f"expected to drop 4 example includes, got {before} -> {after}"
p.write_text(s2)
PY
grep -c '#include "pipeline/' src/engine/utils/genai_streamer_types.hpp    # == 0（示例行已删）
grep -n '^#include' src/engine/utils/genai_streamer_types.hpp              # 只剩 openvino/genai/streamer_base.hpp + <functional>/<memory>/<string>/<variant>（共 5 条）

# 2) 【B5 的独立 per-file 改写（不是 B2 的第二调用 —— B2 只匹配 `namespace pipeline {`）】
#    **不是**把 `:80` 的 `namespace genai {` 换成 `namespace genai::pipeline {`（那会把 `:92` StreamerVariant 搬出 `ov::genai` 且 `:172` 别名编不过）。而是：
#      (a) StreamerVariant 留在 `genai` 顶层不动；(b) 把 `:128-149` `class VideoStreamerBase` 整块换成别名
#          `using VideoStreamerBase = ov::genai::pipeline::facade::VideoStreamerBase;`；
#      (c) **同级**不是嵌套：先 `}  // namespace genai` 关掉，再另起 `namespace genai::pipeline {`（写在 `namespace ov` 内）→ 两者**互不嵌套**
#          （嵌套会解析成 `ov::genai::genai::pipeline`，实测编译报错）；(d) 补 `#include "openvino/genai/pipeline/facade/video_streamer.hpp"`；
#      (e) 删 `:166-173` 别名块 —— **按内容锚定**（此时树里有多个 `}  // namespace pipeline`，按名字会误删）。
#    brace 记账：插入 `genai::pipeline` 块 +1 对、删除 class 块 −1 对、删除别名块 −1 对 → **7/7 → 6/6**（已实测）。
cd $EXT
python3 - <<'PY'
import re, pathlib
p = pathlib.Path("src/engine/utils/genai_streamer_types.hpp")
s = p.read_text()

assert s.count("namespace ov {\nnamespace genai {\n") == 1, "genai block head not found"
assert s.count("}  // namespace genai\n") == 1
assert s.count("namespace pipeline {\n") == 1, "OmniSpeechStreamerVariant alias block not found"
assert s.count("using StreamerVariant =") == 1
assert s.count("using OmniSpeechStreamerVariant = genai::AudioStreamerVariant;") == 1

m = re.search(r"using StreamerVariant =\n?\s*std::variant<[^;]*>;\n", s)
assert m, "StreamerVariant using-declaration not found"
sv_decl = m.group(0)
head, rest = s.split(sv_decl, 1)
body, tail = rest.split("}  // namespace genai\n", 1)

assert s.count("class VideoStreamerBase {") == 1
mvs = re.search(r"(?:// -+\n(?://[^\n]*\n)*?)?class VideoStreamerBase \{\n(?:.*\n)*?\};\n\n", body)
assert mvs, "VideoStreamerBase class block not found"
body = body[:mvs.start()] + (
    "using VideoStreamerBase = ov::genai::pipeline::facade::VideoStreamerBase;\n\n"
) + body[mvs.end():]
assert "class VideoStreamerBase" not in body
moved = body.strip("\n")
assert "using StreamerVariant" not in moved

# SIBLING form (same level): close genai, then reopen genai::pipeline at the same level
new = (sv_decl
       + "}  // namespace genai\n"
       + "\nnamespace genai::pipeline {\n"
       + moved + "\n"
       + "}  // namespace genai::pipeline\n")
s2 = head + new + tail
PY
```

##### 3.2-B2/B4/B5 后置门禁（机器可判）

```bash
cd fork_genai/src/cpp/src/extension
# (i) 花括号逐文件必须不变（B2 是 brace-neutral，应恒为空）。只用【净差】会掩盖"两边同时错"（少一个 { 又多一个 } 净差同样 0），故同时比对 { 与 }
for f in $MASTERFILES; do
  rel=$(awk -F'\t' -v e="$f" '$1 == e {print $3; exit}' /tmp/dev_per_file_source_table.tsv)  # 第 3 列 = master 相对路径
  [ -n "$rel" ] || { echo "NO-MASTER-PATH $f"; continue; }
  o=$(git -C /home/wanglei/code/openvino.pipeline.mx show "HEAD:$rel" 2>/dev/null | tr -cd '{}' \
        | awk '{printf "%d %d", gsub(/\{/,""), gsub(/\}/,"")}')
  n=$(tr -cd '{}' < "$f" | awk '{printf "%d %d", gsub(/\{/,""), gsub(/\}/,"")}')
  [ "$o" = "$n" ] || echo "BRACE-DELTA $f: {$o} -> {$n}"
done > /tmp/brace_delta.txt
wc -l < /tmp/brace_delta.txt       # 0；任何一行都是 B2 匹配失败或文件被误改
#      比对"master 原件 vs B2/B4/B5 之后"，master 原件必须用 git show 取。genai_streamer_types.hpp 是唯一豁免项（B0 已 mv 走，选源表填本地路径会 NO-MASTER-PATH）。

# (ii) 无 ov::pipeline 残留、无残留 ov 层 pipeline namespace 声明
#      方案 A：exceptions.hpp 已被 B2 改名，这里【不设例外】必须为 0；必须用 \b（不含 :），否则 ::ov::pipeline 会漏（97 处靠这条抓）
grep -rnE '\bov::pipeline\b' $MASTERFILES | wc -l                              # 0
grep -rn '^\s*namespace pipeline \{' $MASTERFILES | wc -l                       # 0
#      公共头也必须一并干净（$MASTERFILES 若漏收 include/**，这一行会立刻非 0）
grep -rnE '\bov::pipeline\b' include/openvino/genai/pipeline | wc -l            # 0
#      ↓ `== 0` 只是终态断言。要确认"改动确实发生且数量对得上"，必须再加一组【测量式】断言。before **不能**在 master
#        HEAD 整棵 `src/cpp/include/pipeline/**` 上数 —— 47 个公共头里 27 个按 D2 排除（`facade/genai_*` 24 + `backend/` 3），
#        既不被 B0 复制也不被 B2 改名，算进 before 会让等式永远不成立（旧口径 133 vs 改名后可达的 after 95）。
#        **before 必须在 B0 已落盘之后的 `$MASTERFILES` 上采集**，同口径、同作用集；不要写死任何常量。
#        (ii-a) 采集 before：紧跟 B0、在 B1′/B1/B2/B3/B4/B5 之前单独跑一次（可追加进 B0 块末尾）：
#                 export MASTERFILES=$(...)          # 与 Pass A 里那份定义【逐字相同】
#                 grep -rhE '^\s*namespace pipeline \{' $MASTERFILES | wc -l > /tmp/ns_pipe_before.txt
#                 echo "$MASTERFILES" | tr ' ' '\n' | sort -u > /tmp/masterfiles_b1_at_snapshot.txt
#               ⇒ 该文件 = 「B0 之后、B1′ 之前，$MASTERFILES 里裸 `namespace pipeline {` 的行数」。 (ii-b) 断言 after **等于** before（不是 >=）：
export NS_PIPE_BEFORE_AT_B0=$(cat /tmp/ns_pipe_before.txt)
#               快照的作用集必须就是本脚本的 $MASTERFILES（防止两次运行之间选源表变了）
diff <(printf '%s\n' $MASTERFILES | sort -u) /tmp/masterfiles_b1_at_snapshot.txt && echo OK-same-masterfiles
export NS_GPIPE_AFTER=$(grep -rhE '^\s*namespace genai::pipeline \{' $MASTERFILES | wc -l)
test "$NS_GPIPE_AFTER" -eq "$NS_PIPE_BEFORE_AT_B0" \
  && echo "OK-ns-pipeline-renamed == $NS_PIPE_BEFORE_AT_B0"
#                形态是等式：B2 每个 `namespace pipeline {` 行恰好产出 1 行 `namespace genai::pipeline {`（brace 中性）；B2″ 对
#                `model_provider.hpp:44` 再产出 1 行；B3 产出带 `ov::` 前缀、**不匹配本门禁正则**，不改 after 计数；B5 对
#                `genai_streamer_types.hpp` 插入的 `namespace genai::pipeline {` 让 after **+1**。若该文件还没跑 B5 → 允许偏差 ±1
#                （「等式，或等式 −1 且 `grep -c '^namespace genai::pipeline {' src/engine/utils/genai_streamer_types.hpp` == 0」）。
#       master 全仓/全 include 口径在 `$MASTERFILES` 上不可比（旧口径 133 里有 16 行永远不会被 B2 看到），必须用 (ii-a) 快照。
#       参考量级（人工核对，不作断言）：master HEAD 全 `src/{cpp/src,cpp/include}` = 567 行 / 547 文件（modeling/ 221、modules/ 158）。

# (iii) 同行形态兜底（若 >0，人工改成 namespace genai::pipeline {）
grep -rn 'namespace ov { namespace pipeline {' $MASTERFILES | wc -l            # 0
#      残留的 ov 层 `namespace pipeline {` 必须是 0。
#      **不要断言 `namespace genai {` 为 0**：B5 之后 `genai_streamer_types.hpp` 必须
#         **恰好有 1 个裸 `namespace genai {`**（承载留在 `ov::genai` 的 StreamerVariant）。
grep -rn '^\s*namespace genai {' $MASTERFILES | wc -l                          # == 1（只有 genai_streamer_types.hpp）
grep -rn '^\s*namespace genai {' $MASTERFILES | grep -v 'genai_streamer_types\.hpp' | wc -l   # == 0

# (iv) 内部头不得出现 openvino/genai/pipeline/{engine,utils,...} 路径；允许项只有 B0 复制的公共头自身与 exceptions.hpp shim 那一行。
grep -rnE '"openvino/genai/pipeline/(engine|utils|loaders|modules|backend|kvcache)/' src include \
  | grep -vE '^(include/openvino/genai/pipeline/|src/engine/core/exceptions\.hpp:)' | wc -l   # 0
#      genai_streamer_types.hpp 原有 2 个 `// Usage` 段（原 `:28-35`、`:60-68`）含 2 条 `"pipeline/…"` 示例注释、(v-bis) 会算违规；执行块第 1 步已删（9 → 5，花括号 7/7）：
grep -n '#include "pipeline/' src/engine/utils/genai_streamer_types.hpp | wc -l   # == 0（Usage 段已删）

# (v) 公共头里不得残留裸 "pipeline/..." include（B5 未生效）
PUBLIC_HDRS=$(find include/openvino/genai/pipeline -type f \( -name '*.hpp' -o -name '*.h' \))
grep -rn '#include "pipeline/' $PUBLIC_HDRS | wc -l                            # 0

# (v-bis) 源树 shim / 直接引用公共头的 .hpp/.cpp 也不得残留裸 "pipeline/" 前缀；允许残留只有 D2 排除目标的两组
#   （`"pipeline/backend/*"`、`"pipeline/facade/genai_*"`）。实测（master HEAD）：$MASTERFILES 内站点 = 33 + shim 1 = 34，B5 后应为 0
grep -rn '#include "pipeline/' $MASTERFILES \
  | grep -vE '"pipeline/(backend/|facade/genai_)' | wc -l                      # 0

# (v-ter) genai_streamer_types.hpp 的所有权形态 —— 两种 kind 必须可区分
#   1) 裸 genai 块必须存在（StreamerVariant 宿主），且它**不叫** genai::pipeline
grep -cE '^namespace genai *\{' src/engine/utils/genai_streamer_types.hpp         # == 1
grep -cE '^namespace genai::pipeline *\{' src/engine/utils/genai_streamer_types.hpp  # == 1（5 个 MOVE 定义 + VideoStreamerBase 别名的宿主）
#   2) 名字归属：StreamerVariant 在 genai 顶层，其余 5 个定义 + 1 个别名在**同级的** genai::pipeline 块内
#      （行号比较，见 B5 第 3a/3b 步）。两个 `namespace` 是**同级兄弟**，不是嵌套。
grep -c '^using StreamerVariant =' src/engine/utils/genai_streamer_types.hpp        # == 1
grep -c 'ov::genai::OmniSpeechStreamerVariant' src/engine/utils/genai_streamer_types.hpp  # == 0（别名块已删）

# (v-quater) 两份 `ov::genai::StreamerVariant` 必须逐元素同形
#   本头 using 行与上游头 :27 的 using 行都规约成"一个空格"后逐字符比较，必须完全相同 ——
#   这是 typeid 身份的前提（拼写相同但元素顺序/类型不同的 variant 是另一个类型）。
diff <(grep -A1 '^using StreamerVariant =' src/engine/utils/genai_streamer_types.hpp \
         | tr -s ' \n' ' ' | sed 's/ *$//') \
     <(git -C /home/wanglei/code/fork_genai show experimental_path_genai:src/cpp/include/openvino/genai/llm_pipeline.hpp \
         | grep '^using StreamerVariant =' | tr -s ' \n' ' ' | sed 's/ *$//') \
  && echo OK-streamer-variant-identical-to-upstream-llm_pipeline-hpp-27
#   交叉核对：改写前后总数必须相等（防"漏改"与"误删"互相抵消）
#   before: grep -rn '#include "pipeline/' $MASTERFILES | grep -vE '^src/engine/utils/genai_streamer_types\.hpp:[0-9]+://' | grep -cE '"pipeline/(engine/|version\.hpp|facade/(direct_facade|facade_base)\.hpp)'   # 记录为 B5_EXPECT
#   after : grep -rn '#include "openvino/genai/pipeline/' $MASTERFILES | wc -l                                                                    # == B5_EXPECT
#   （before 必须排除注释文本行，否则 Usage 段的 2 条示例会让 after 比 B5_EXPECT 少 2；或改为在删 Usage 段之后、B5 之前采集 B5_EXPECT）

# (vi) 「同名双份」切分自检（防 shim 自包含 / 防折叠）；两份文件必须物理不同
[ "$(readlink -f $EXT/src/engine/core/exceptions.hpp)" != \
  "$(readlink -f $EXT/include/openvino/genai/pipeline/engine/core/exceptions.hpp)" ] && echo OK-distinct
grep -q 'openvino/genai/pipeline/engine/core/exceptions.hpp' $EXT/src/engine/core/exceptions.hpp && echo OK-shim-targets-public
grep -c '^#include "pipeline/engine/core/exceptions.hpp"$'               src/engine/core/exceptions.hpp  # == 0（不得指回裸 pipeline/）
wc -l < src/engine/core/exceptions.hpp                                   # == 6（纯 shim，未被倒灌定义）
#   ↓ 在"合并目标集"上数（不是任何单仓：dev 侧 13 含 master 没有的 `modules/io/md_io.cpp`、又缺 `bounded_thread_pool.cpp`；
#      master 全仓 42/31 含大量 D2 不迁的 modules；dev 的 `flashvsr.cpp` 在 master 上同名同路径同样 include → 同一行，**不要再 +1**）。
#   实测（RECOMPUTE）：INT=12、PUB=7（含 shim 自身）、文件槽=19、非 shim distinct=18。`EXC_FILES_EXPECT` 只取 **19**；**18 不進任何断言**。
RECOMPUTE=$(cat <<'EOS'
cd /home/wanglei/code/openvino.pipeline.mx/src/cpp/src
# 严格按"合并目标集"（engine/{core,registry,schema,utils,environment}、utils/、modules/utility/loop_module/、
# modules/generation/vae_decoder_module/、modules/io/、modules/generation/denoiser_loop_module/ − facade/genai_* − engine/backend/modeling_provider_bridge.cpp）实测 12 / 7 / 18：
INT="engine/core/pipeline_runtime_context.cpp engine/core/pipeline_impl.cpp \
engine/registry/provider_host.cpp engine/registry/model_provider.cpp \
engine/registry/provider_module_cache.cpp \
engine/schema/execution_mode.cpp engine/utils/tensor_dump.cpp engine/utils/core_factory.cpp \
engine/utils/yaml_utils.cpp utils/type_conversion.cpp \
modules/utility/loop_module/loop_module.cpp modules/generation/vae_decoder_module/models/flashvsr.cpp"
PUB="engine/core/bounded_thread_pool.cpp engine/core/dynamic_weights.cpp engine/core/engine_core.cpp \
engine/registry/model_registry.cpp engine/environment/pipeline_environment.cpp \
utils/model_path_resolver.cpp engine/core/exceptions.hpp"
echo "$INT" | wc -w                 # 12   <- SHIM_INTERNAL_EXPECT
echo "$PUB" | wc -w                 # 7    <- SHIM_PUBLIC_EXPECT（6 个 TU + 1 shim）
echo 19                             # 12 + 7 <- 并集大小；去重后文件数 == 18（两集合不相交）
EOS
)
# 文件级复核（不是只数个数）：两个集合的每个文件真的 grep 一遍，形态不符立即报出
for f in $INT; do grep -q '"engine/core/exceptions.hpp"' "$f" || echo "MISMATCH_INT $f"; done
for f in $PUB; do grep -q '"pipeline/engine/core/exceptions.hpp"' "$f" || echo "MISMATCH_PUB $f"; done
comm -12 <(echo "$INT" | tr ' ' '\n' | sort) <(echo "$PUB" | tr ' ' '\n' | sort)   # 必须为空（两集合不相交）
: "${SHIM_INTERNAL_EXPECT:=12}" ; : "${SHIM_PUBLIC_EXPECT:=7}" ; : "${EXC_FILES_EXPECT:=19}"
export SHIM_INTERNAL_EXPECT SHIM_PUBLIC_EXPECT EXC_FILES_EXPECT
n_int=$(grep -rn '"engine/core/exceptions.hpp"' src include | wc -l)
n_pub=$(grep -rn '"openvino/genai/pipeline/engine/core/exceptions.hpp"' src include \
        | grep -v '^src/engine/core/exceptions.hpp:' | wc -l)
echo "shim internal=$n_int (expect $SHIM_INTERNAL_EXPECT) public(excl self)=$n_pub (expect $((SHIM_PUBLIC_EXPECT-1)))"
# Step 2 之前只报告不硬失败（合并集尚未在 $EXT 中存在）；Step 2 落盘后取消下面三行注释改为硬断言
# [ "$n_int" = "$SHIM_INTERNAL_EXPECT" ] && echo OK-shim-internal-count
# [ "$n_pub" = "$((SHIM_PUBLIC_EXPECT-1))" ] && echo OK-shim-public-count
# [ "$((n_int + n_pub + 1))" = "$EXC_FILES_EXPECT" ] && echo OK-exc-files-count   # 13 + 6 + 1(shim) = 20
echo "REPORT: n_int=$n_int/${SHIM_INTERNAL_EXPECT}  n_pub_excl_shim=$n_pub/$((SHIM_PUBLIC_EXPECT-1))  files=$((n_int + n_pub + 1))/${EXC_FILES_EXPECT}"
test ! -e include/openvino/genai/pipeline/engine/utils/genai_streamer_types.hpp && echo OK-streamer-not-in-public-headers
find src -name genai_streamer_types.hpp | wc -l                                 # == 1
find src -name genai_streamer_types.hpp                                          # 必须输出 src/engine/utils/genai_streamer_types.hpp
# (B) 同名类型只在上游定义一次：上游头 + extension 头当同一 TU 预演
cat /home/wanglei/code/fork_genai/src/cpp/include/openvino/genai/llm_pipeline.hpp \
    src/engine/utils/genai_streamer_types.hpp > /tmp/streamer_tu.cpp
grep -cE '^using StreamerVariant =' /tmp/streamer_tu.cpp                          # == 2（上游 1 + extension 1）
perl -0777 -ne 'my $s=$_; my @m = $s =~ /namespace ov \{\s*\n\s*namespace genai \{/g; print scalar(@m), "\n"' /tmp/streamer_tu.cpp  # == 1（只有上游那份在 ov::genai）
# 编译级断言（有构建环境时必须跑，CI 用 --fsyntax-only）：
#   printf '#include "openvino/genai/llm_pipeline.hpp"\n#include "engine/utils/genai_streamer_types.hpp"\nint main(){}\n' > /tmp/x.cpp
#   g++ -std=c++17 -fsyntax-only -I<openvino>/include -I<genai>/include -Isrc /tmp/x.cpp   # 0 error（无 redefinition）
# (C) 三个使用点的最终拼写
grep -n 'ov::genai::pipeline::\(Audio\|Video\)StreamerVariant' src/engine/utils/port_type_check.cpp | wc -l  # == 2
grep -c 'ov::genai::pipeline::StreamerVariant' src/engine/utils/port_type_check.cpp   # == 0（StreamerVariant 保持上游身份）
grep -c 'llm_pipeline.hpp'                     src/engine/utils/port_type_check.cpp   # == 1（真上游头）
grep -rn 'genai::\(Audio\|Video\)Streamer' src/modules/generation/vae_decoder_module src/engine/utils/streamer_utils.hpp | wc -l  # == 0（前缀已去）
grep -n '^namespace\|^}  // namespace' src/engine/utils/genai_streamer_types.hpp   # 期望 6 行：`namespace ov {` / `namespace genai {` / `namespace genai::pipeline {` / `}  // namespace genai::pipeline` / `}  // namespace genai` / `}  // namespace ov`

# (vii) B1′ 折叠残留检测 —— 三项都为 0
#      (a) 仍存在"三行连续 ov/pipeline/modeling"（B1′ 漏跑）
for f in $MASTERFILES; do
  perl -0ne 'print "$ARGV\n" if /namespace ov \{\s*\n\s*namespace pipeline \{\s*\n\s*namespace modeling \{/' "$f"
done | tee /tmp/b1p_three_layer.txt
wc -l < /tmp/b1p_three_layer.txt                           # 0
#      (b) 【关键】B2 之后仍出现"genai::pipeline 紧接 modeling"（= 声明落到 ov::genai::pipeline::modeling）。
#          单行字面量 'namespace genai::pipeline::modeling' 对分行形态永远 0 → 假通过，必须 slurp 跨行匹配。
for f in $MASTERFILES; do
  perl -0ne 'print "$ARGV\n" if /namespace genai::pipeline \{\s*\n\s*namespace modeling \{/' "$f"
done | tee /tmp/b1p_split_modeling.txt
wc -l < /tmp/b1p_split_modeling.txt                        # 0（B1′ 未跑时会 == EXPECTED_COLLAPSED，不是常量）
#      (c) 正向断言：折叠后的单行形态必须真的存在。**期望值从 `$M3` 现算**（同一份作用集，自洽；不写死 202 或任何常数）。
#          master HEAD 参照：`find src/cpp/src/modeling \( -name '*.hpp' -o -name '*.cpp' \)` = 241 文件；三层形态 202；
#            单行开启（锚行首 + 后接 `{`/`::`）`grep -cE '^namespace ov::pipeline::modeling([: ]| \{)'` = 20（两集合不相交）。
#            |M3| 两口径差 1、不要互校：作用集口径（脚本用）223 = 202 + 22 − 重叠 1（`models/minimax_h3/modeling_minimax_h3.hpp`）；声明文件口径 222 = 202 + 20。
COLLAPSED=$(grep -rlE '^namespace ov::genai::modeling \{' $MASTERFILES | wc -l)
export EXPECTED_COLLAPSED=$(for f in $M3; do
  perl -0ne 'print "$ARGV\n" if /namespace ov \{\s*\n\s*namespace pipeline \{\s*\n\s*namespace modeling \{/' "$f"
done | sort -u | wc -l)
echo "collapsed modeling namespaces: $COLLAPSED (expected $EXPECTED_COLLAPSED)"
test "$COLLAPSED" -eq "$EXPECTED_COLLAPSED" && echo OK-b1p-collapsed
#          必须在 **B1′ 之前**算 EXPECTED_COLLAPSED（一起跑时 `$M3` 已折叠 → 得 0）：B1′ 之前落盘 EXPECTED_COLLAPSED/EXPECTED_HEADERS 到 /tmp；
#          B1..B5 跑；3.2b 用 /tmp 期望值做等式断言。master HEAD 参照（记录，非断言）：全量 modeling/ 的 202 / 218。
#          目标树一定 ≤ 202，具体值由选源表决定 —— 写死常量会在任一次 merge 或选源表调整时误报。**不要写 202/205/200/53。**
#          交叉核对 2（防"文件数对但行数少"）：三层 header 的**命中总数**（不是文件数）
export COLLAPSED_HEADERS=$(grep -rcE '^namespace ov::genai::modeling \{' $MASTERFILES | awk -F: '{s+=$2} END{print s+0}')
#          参照：202 个三层文件里 186 个 1 块、16 个 2 块 → 186 + 32 = **218**；COLLAPSED（文件数）与 COLLAPSED_HEADERS（块数）不等正常。
#
#      嵌套命名空间门禁 —— 其余门禁**都抓不到** `namespace ov::genai::modeling {\n\nnamespace modeling {`（首行仍匹配 (vii)(c)、
#      花括号对称下降、变更集合相同）；这是唯一的检测器：
NESTED=$(grep -rlzP 'namespace ov::genai::modeling \{\s*\n\s*namespace modeling \{' src include tests 2>/dev/null | wc -l)
echo "$NESTED"          # 必须 == 0
#      **必须带 `-z`**（slurp）；行导向 `grep -rlP` 在同一 bug 文件上返回 0（实测）= fail-open 门禁。自测两条都要验：
#         printf 'namespace ov::genai::modeling {\n\nnamespace modeling {\n' > /tmp/neg.cpp
#         grep -rlzP 'namespace ov::genai::modeling \{\s*\n\s*namespace modeling \{' /tmp/neg.cpp | wc -l   # 1
#         grep -rlP  'namespace ov::genai::modeling \{\s*\n\s*namespace modeling \{' /tmp/neg.cpp | wc -l   # 0 ← 证明为什么必须 -z
#      (d) modeling/ 内不得残留 `ov::pipeline::modeling`（833 → 0，由 B1/B4 处理）；只 grep 带 `::modeling` 的形态 ——
#          master modeling/ 内裸 `ov::pipeline` 共 1138 处，其中 305 处是非 modeling 命名空间引用（作门禁会误报）。
grep -rn '\bov::pipeline::modeling\b' $MASTERFILES | grep -c 'modeling/'   # 0

# (vii-bis) B2″ 的"第二个 pipeline 块"必须已改、数量对得上（`genai_streamer_types.hpp` 由 B5 独立改写负责，不在本组）
grep -c 'namespace genai::pipeline {' src/engine/registry/model_provider.hpp                # == 2（:35 由 B2、:44 由 B2″）
grep -c '^\s*namespace pipeline {'   src/engine/registry/model_provider.hpp                # == 0
# safetensors_weight_finalizer.hpp 不落盘 → 用"不得存在"断言（grep 不存在的文件退出码 2）
test ! -f src/safetensors_utils/safetensors_weight_finalizer.hpp && echo OK-no-weight-finalizer
test ! -d src/safetensors_utils && echo OK-skip-safetensors-dir
grep -c '^namespace genai::pipeline {' src/engine/utils/genai_streamer_types.hpp            # == 1（B5 独立改写产出，不是 B2″）
grep -c '^\s*namespace pipeline {'   src/engine/utils/genai_streamer_types.hpp              # == 0
grep -c 'namespace genai::pipeline {' src/modeling/sessions/minicpmo_tts/simplex_session.hpp # == 1（B1′ 例外 1 → B3 兜）
# exceptions.hpp 的 namespace 已被 B2 改名（方案 A）；闭括号注释仍是 }  // namespace pipeline / ov，数量不变，平衡由 (i) 保证
grep -c '^namespace ov \{$'              include/openvino/genai/pipeline/engine/core/exceptions.hpp   # == 1
grep -c '^namespace genai::pipeline \{$' include/openvino/genai/pipeline/engine/core/exceptions.hpp   # == 1
grep -c '^namespace pipeline \{$'        include/openvino/genai/pipeline/engine/core/exceptions.hpp   # == 0
grep -c '^}  // namespace pipeline$'    include/openvino/genai/pipeline/engine/core/exceptions.hpp   # == 1
```

**数字口径（四个常量，全部在「合并目标集」上按文件名级查询派生，不按前缀模糊匹配、不手填）**：`SHIM_INTERNAL_EXPECT` = **13**（13 站 / 13 文件）；`SHIM_PUBLIC_EXPECT` = **7**（6 TU + shim 自身）；`EXC_FILES_EXPECT` = **20**（文件槽 = 13 + 7，门禁断言的唯一数字 = `n_int + n_pub_excl_shim + 1`）；非 shim distinct = **19**（= 13 + 6，**不出现在任何断言里**，仅人工核对）。表变则数字变；Step 2 落盘前 `OK-exc-files-count` 只报告，之后升级为硬断言。dev 侧那张 13 文件表恰好同数但逐文件不同，**不能当期望值用**，以 `RECOMPUTE` 的 `n_int` 为准。
**(ii) 无例外是有意的收紧**：`exceptions.hpp` 随 B2 改名到 `ov::genai::pipeline`，所以 `\bov::pipeline\b` 在整个 `$MASTERFILES` 与 `include/openvino/genai/pipeline` 下都必须为 0；一旦有人回退成"保留 `ov::pipeline`"，这条门禁立刻变红，从而强制同步修改 §6.3 的 `extension.map`（typeinfo 在哪个命名空间，map 就覆盖哪个）。
**`git show master:$f` 不能直接用 `$f`**：`$f` 是 extension 内的新路径（`src/engine/...`），master 上没有这个路径，`git show` 只空输出、导致误判。必须换成 per-file 选源表第 3 列记录的 **master 相对路径**（`src/utils/...` → `src/cpp/src/utils/...`），故 `-C /home/wanglei/code/openvino.pipeline.mx` 读 `HEAD:$rel`。**`NO-MASTER-PATH` 行说明选源表缺项，视为不通过。**

#### 3.2a′ 算子引用改写

**改写目标**：dev 树用的是 upstream 的"实验态"算子拼写（`openvino/op/experimental/*`、`ov::op::experimental::*`、`openvino/opsets/experimental_opset1.hpp`）。迁入 extension 后统一改为 extension 自己的拼写（`openvino/op/extension/*`、`ov::op::internal::extension::*`、`openvino/opsets/extension_opset1.hpp`），语义不变。

**引号形态**：dev **同时使用 `<...>` 与 `"..."` 两种 include 形态**（例如 E2E `test_flashvsr_pipeline_e2e.cpp:34` 是 `#include "openvino/op/experimental/block_sparse_attention.hpp"`），两条都要覆盖。

```bash
cd fork_genai/src/cpp/src/extension
SCOPE=$(find . -type f \( -name '*.cpp' -o -name '*.hpp' \))

for f in $SCOPE; do
  sed -i \
    -e 's#<openvino/op/experimental/\(block_sparse_attention\|draft_block_mask\)\.hpp>#<openvino/op/extension/\1.hpp>#g' \
    -e 's#"openvino/op/experimental/\(block_sparse_attention\|draft_block_mask\)\.hpp"#"openvino/op/extension/\1.hpp"#g' \
    -e 's#<openvino/opsets/\(experimental\|extension\)_opset1\.hpp>#<openvino/opsets/extension_opset1.hpp>#g' \
    -e 's#"openvino/opsets/\(experimental\|extension\)_opset1\.hpp"#"openvino/opsets/extension_opset1.hpp"#g' \
    "$f"
done

for f in $SCOPE; do
  sed -i \
    -e 's/\bov::op::internal::\(BlockSparseAttention\|DraftBlockMask\)\b/ov::op::internal::extension::\1/g' \
    -e 's/\bov::op::experimental::\(BlockSparseAttention\|DraftBlockMask\)\b/ov::op::internal::extension::\1/g' \
    "$f"
done
```

**核对（两种引号形态都须为 0）**：

```bash
grep -rn 'openvino/op/experimental/' . | wc -l                                         # 0
grep -rn '"openvino/op/experimental/' . | wc -l                                        # 0
grep -rnP 'ov::op::experimental::' . | wc -l                                           # 0
grep -rnP 'ov::op::internal::(?!extension::)(BlockSparse|DraftBlockMask)' . | wc -l    # 0
```

#### 3.2b 机械门禁 a / a1 / a1′ / a2（花括号快照）

任一失败即停止。

花括号快照的时点规则：在跑任何 Pass B 改写**之前**单独做一次 before 快照并落盘期望集；改写后比对 after。缺失 before 快照就无法区分"改写引入的失衡"与"原本就失衡"。before 必须在单独一次运行/步骤中采集（Pass A 之后、B1′ 之前），after 在全部 Pass 完成后的另一次运行中采集；两次运行之间 `snapshot` 的定义逐字一致。

`snapshot` 与文件清单：

```bash
cd fork_genai/src/cpp/src/extension
BRACE_FILES=$(find . \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \) -print | sort)
snapshot() { for f in $BRACE_FILES; do echo "$f $(tr -cd '{' <"$f"|wc -c) $(tr -cd '}' <"$f"|wc -c)"; done; }
```

采集前自检：before 文件必须存在，且它的文件清单必须与当前 `BRACE_FILES` 完全一致。

```bash
[ -s /tmp/brace_before.txt ] || { echo "FATAL: /tmp/brace_before.txt 缺失或为空 —— before 必须在 Pass 之前的单独一步采集"; exit 1; }
diff <(cut -d' ' -f1 /tmp/brace_before.txt | sort) <(printf '%s\n' $BRACE_FILES | sort)   # 必须为空
snapshot > /tmp/brace_after.txt
```

**a1（对称性）**：逐文件 `{` 减量必须等于 `}` 减量。

```bash
join /tmp/brace_before.txt /tmp/brace_after.txt | awk '
  { o = $2 - $4; c = $3 - $5; if (o != c) printf "BRACE-IMBALANCE %s: {%+d, }%+d\n", $1, o, c }
' > /tmp/brace_imbalance.txt
wc -l < /tmp/brace_imbalance.txt  # 0
```

awk 变量名不得用 `do`（保留字，会 syntax error → 不写文件 → `wc -l` 得 0 → 门禁假绿）。

**a2（变更集边界）**：非零 delta 的文件必须恰好是"设计上会变"的集合。期望集在 before 步骤里落盘，不能在 after 树身上重算（B1′ 跑完后三层形态已不存在，重算只会得到空集）。

```bash
join /tmp/brace_before.txt /tmp/brace_after.txt | awk '$2!=$4 || $3!=$5 {print $1}' | sort > /tmp/brace_changed.txt
# before 运行中生成（Pass A 之后、B1′ 之前，与 $M3 同源）：
for g in $M3; do
  perl -0ne 'print "$ARGV\n" if /namespace ov \{\s*\n\s*namespace pipeline \{\s*\n\s*namespace modeling \{/' "$g"
done | sort -u > /tmp/brace_expected_changed_before.txt
echo "./src/engine/utils/genai_streamer_types.hpp" >> /tmp/brace_expected_changed_before.txt
sort -u -o /tmp/brace_expected_changed_before.txt /tmp/brace_expected_changed_before.txt
comm -23 /tmp/brace_changed.txt /tmp/brace_expected_changed_before.txt | tee /tmp/brace_unexpected.txt
wc -l < /tmp/brace_unexpected.txt   # 0（出现任何一行 = 不该动的文件被改了花括号）
comm -13 /tmp/brace_changed.txt /tmp/brace_expected_changed_before.txt | wc -l   # 0（反向：该变的没变）
```

`/tmp/brace_changed.txt` 的行数必须**等于** `/tmp/brace_expected_changed_before.txt` 的行数；期望集大小由 `$M3` 现算，不写死。

**a1′（幅度）**：对期望集里每个文件，removed_open == removed_close，removed_open >= N，removed_close >= N，且两者均 >= 0（N = 该文件在 before 时点的可折叠三层块数）。只断言对称不充分：正确折叠、半折叠、原始 bug 三类都对称，必须同时钉住幅度。

N 表在 before 时点落盘（同一次 perl 求值的每文件命中次数，`perl -0ne` slurp + `while /…/g` 计数；`grep -c` 行导向会把两块文件只数到 1 → 门禁偏松）：

```bash
perl -0ne '$n=0; $n++ while /namespace ov \{\s*\n\s*namespace pipeline \{\s*\n(\s*)namespace modeling \{/g; print "$ARGV\t", 0+$n, "\n"' $M3 \
  > /tmp/brace_expected_blocks_before.txt
echo "./src/engine/utils/genai_streamer_types.hpp	1" >> /tmp/brace_expected_blocks_before.txt
sort -o /tmp/brace_expected_blocks_before.txt /tmp/brace_expected_blocks_before.txt
```

`join` 默认分隔符是空白而 N 表用 TAB，比较前先转换，否则 join 出 0 行 → 门禁 fail-open。`join before after` 的列序是 `$2=before_open $3=before_close $4=after_open $5=after_close`，所以 `$2-$4` 是 before − after = 被删掉的个数，正确折叠时为正数。N 表为空时 `FNR==NR` 会把 joined 文件当成第一个文件、所有行走 `next`、输出 0 行，因此"N 表非空"自检必须 `|| exit 1`。

```bash
sed 's/\t/ /' /tmp/brace_expected_blocks_before.txt > /tmp/brace_ntab.txt
join /tmp/brace_before.txt /tmp/brace_after.txt > /tmp/brace_joined.txt
awk 'FNR==NR { n[$1] = $2 + 0; next }
     {
       if (!($1 in n)) next
       m  = n[$1]
       ro = $2 - $4
       rc = $3 - $5
       few_o = !(ro >= m)
       few_c = !(rc >= m)
       add_o = !(ro >= 0)
       add_c = !(rc >= 0)
       if (few_o || few_c || add_o || add_c)
         printf "BRACE-MAGNITUDE %s: removed {%d,%d} expected>={%d,%d}\n", $1, ro, rc, m, m
     }' /tmp/brace_ntab.txt /tmp/brace_joined.txt > /tmp/brace_magnitude.txt
[ -s /tmp/brace_expected_blocks_before.txt ] || { echo "FATAL: N 表为空 —— a1′ 会全跳过（假绿）"; exit 1; }
test "$(wc -l < /tmp/brace_expected_blocks_before.txt)" -eq "$(wc -l < /tmp/brace_expected_changed_before.txt)" \
  || { echo "FATAL: N 表行数与期望变更集不一致"; exit 1; }
wc -l < /tmp/brace_magnitude.txt    # 0
```

a1′ 在 `>= N` 语义下抓两类：反向（removed < 0）与不对称；"回滚一块"与"漏折整块"由 §3.2 (vii) 的残留三层形态门禁负责。三条互补：a1 对称 / a1′ 幅度 / (vii) 精确残留。

快照入口：

```bash
./brace.sh --before    # 内部：snapshot > /tmp/brace_before.txt; 落 changed/blocks 两份期望表
./brace.sh --after     # 内部：snapshot > /tmp/brace_after.txt; 跑 a1 / a1′ / a2
```

#### 3.2c′ logger 归属

dev 的 `pipeline_logger.hpp` shim **保留**：迁移 `experimental/pipeline/engine/core/pipeline_logger.hpp` → `engine/core/pipeline_logger.hpp` 原样，它 `#include "logger.hpp"`（解析到 upstream genai 的 `src/cpp/src/logger.hpp`）并把 `PIPELINE_*` 转发到 `GENAI_*`。master 的 `engine/core/logger.{hpp,cpp}` 从树中**删除**——它同样是 `ov::log` 实现且定义同名 `PIPELINE_*` 宏，两套并存必然宏重定义 / 双实现 ODR 冲突。

落进目标树的 dev 引用有 7 个，全部是白名单模块 `.cpp`（`modules/generation/denoiser_loop_module/*`、`modules/generation/vae_decoder_module/*`、`modules/preprocess/video_preprocess_module/*`），由 A2 的路径映射改到 `engine/core/pipeline_logger.hpp`。其余取 master 版的文件由 (c2)-3 的 perl 统一改写 include。

**13 个消费者的核对断言保留**（master 来源的 `#include "engine/core/logger.hpp"` 直接引用数 17，扣除 `utils/genai_safetensors_compat.cpp` 与 shim，再扣除 `modeling_provider_bridge.cpp`，落盘 15；其中 `engine/core/logger.cpp` 自 include 与 `modeling_provider_bridge.cpp` 在 Step 2 被删除，真正需改写 = 15 − 2 = **13**）：

```bash
grep -rl '#include "engine/core/logger.hpp"' $EXT/src | wc -l   # 13
grep -rn '"engine/core/logger.hpp"' src include tests | wc -l    # 0
```

12 个文件：`engine/core/module_print_config.hpp`、`engine/registry/{provider_host,provider_module_cache}.cpp`、`engine/registry/model_specialization.hpp`、`engine/plugin/shared_module_loader.cpp`、`engine/utils/{tensor_dump,core_factory,profiler}.cpp`、`utils/{type_conversion,yaml_cfg_auto_padding,model_path_resolver}.cpp`、`modules/utility/loop_module/loop_module.cpp`。

改写规则：凡 include `"engine/core/logger.hpp"` 的 master 文件一律改为 `"engine/core/pipeline_logger.hpp"`（宏名一致、`PIPELINE_*` 语义一致）。若某文件依赖 master logger 独有接口（`PIPELINE_CHECK_LOG_LEVEL`、`ov::pipeline::logger::` 命名空间函数），**停止并回报**——需扩 shim，不能让两套 logger 并存。`PIPELINE_PERF` 不在 shim 转发范围内（由 `engine/core/performance_logger.hpp` 单独实现），迁移该头时不接回 shim。

#### 3.2b 机械门禁 b–f

以下门禁全部在**合并目标树**（`$EXT`）根目录下执行；每条命令后的注释即**期望值**，偏离即视为该门禁覆盖的那一类漏跑（漏改、漏删、漏迁）。

**b. 无 experimental 残留（除白名单字符串）**

```bash
# b. 无 experimental 残留（除白名单字符串）
grep -rn 'experimental::' . | grep -v 'experimental_opset1' | wc -l   # 必须 0
```

期望 **0**。非 0 说明 A0/A0′/A1/A2 任一段的算子或命名空间改写有遗漏：仍有 `ov::op::experimental::*` / `ov::genai::experimental::*` 形态的符号引用留在迁移后的源码里。`experimental_opset1` 是唯一白名单，因为类名 `/` 头名本身仍带该词，不能被 blanket 过滤掉误伤。

**c. 无 pipeline::modeling**

```bash
# c. 无 pipeline::modeling
grep -rn 'genai::pipeline::modeling' . | wc -l                        # 必须 0
```

期望 **0**。非 0 说明 dev 的"建模层挂在 `ov::genai::pipeline::modeling` 命名空间下"这一拼写被原样带进了 extension 树；extension 内命名空间统一为 `ov::pipeline::*`，凡残留都属改写漏跑。

**d. 前缀可编译性抽样（依赖顺序）**

```bash
# d. 前缀可编译性抽样（依赖顺序）
for d in engine/core engine/utils engine utils modeling modules facade; do
  [ -d "src/$d" ] || continue
  find "src/$d" -name '*.cpp' | head -1 | xargs -r -I{} echo "would syntax-check: {}"
done
```

目录列表按**依赖方向**排列（engine 内层 → utils → modeling → modules → facade 外层），抽每个前缀目录里的第一个 `.cpp` 做语法检查，用于尽早暴露"上层先迁、下层还没迁完"导致的 include 断裂。`loaders` 不在列表里：该目录在本方案的落盘形态中不单独存在，写进列表只会被 `continue` 跳过并误导读者。所有 `[ -d ... ] || continue` 命中即跳过，因此该门禁**不会报错**，只是在某个前缀被完全漏迁时（整目录缺失）少一行输出 —— 需与前缀树清单交叉核对，不能单看退出码。

**e. safetensors_utils / loaders / 两个 safetensors 专用 utils 全部【不存在】**

```bash
# e. safetensors_utils / loaders / 两个 safetensors 专用 utils 全部【不存在】
test ! -d src/modeling/safetensors_utils && echo OK-no-dev-safetensors
test ! -d src/safetensors_utils && echo OK-no-safetensors-utils
test ! -d src/loaders && echo OK-no-loaders
test ! -f src/utils/genai_safetensors_compat.hpp && echo OK-no-genai-safetensors-compat
test ! -f src/utils/model_ir_resolver.hpp && echo OK-no-model-ir-resolver
grep -rn 'experimental::modeling::safetensors' src include tests | wc -l   # 0
```

五条 `test !` 全部应打印对应 `OK-*` 行；缺任一行即说明该目录/文件被误迁。整组 safetensors 与 loaders 不迁，因为 extension 的权重加载走 genai 侧的 safetensors 实现，自建一份会与之冲突。原本节制（`find src/safetensors_utils | wc -l == 14`、`namespace pipeline == 0`、`namespace genai::pipeline == 12`、`ov::genai::pipeline::safetensors > 0`）都是"断言这些文件存在"，随整组不迁一并删除：在 extension 树里这些断言恒为假，保留只会制造噪声。

**e′. 保留的负向断言**

```bash
# 唯一保留的是"不得出现该命名空间"的负向断言：
grep -rn '\bov::pipeline::safetensors\b' src include tests | wc -l      # 0
grep -rn 'ov::genai::pipeline::safetensors' src include tests | wc -l   # 0（目录不在树内，不该有任何引用）
grep -rn 'safetensors_utils/\|"loaders/' src include tests | wc -l      # 0（不得残留指向已删目录的 include）
```

三条均期望 **0**。第一条抓"按老习惯把 extension 命名空间拼成 `ov::pipeline::safetensors`"，第二条抓"照抄 dev 的 `ov::genai::pipeline::safetensors`"，第三条抓"头文件已不迁但 `#include "safetensors_utils/..."` / `"loaders/..."` 还留着"——这是最典型的漏删形态，编译期才会炸，故必须静态兜住。

**f. 公共头目录里的文件数**

事实基线：B0 复制了 19 项 / 20 个文件（第 19 项是 `direct_facade.hpp` + `facade_base.hpp` 两个）；其中 `genai_streamer_types.hpp` 在 B0 内迁出到 `src/engine/utils/` → 公共头目录留 19；+ dev 的 3 个 facade 头 = **22**。

```bash
# f. 公共头目录里的文件数
find include/openvino/genai/pipeline -type f | wc -l          # == 22
find include/openvino/genai/pipeline/engine -type f | wc -l   # == 16（engine 17 减去迁出的 genai_streamer_types.hpp）
test -f src/engine/utils/genai_streamer_types.hpp && echo OK-streamer-in-src   # 该头仍在树内（只是不在公共头目录）
find include/openvino/genai/pipeline/facade -maxdepth 1 -type f | wc -l   # == 5（2 个 master 头 + 3 个 dev facade 头）
#    `*pipeline.hpp` 只有 dev 的 2 个（pipeline.hpp / video2video_pipeline.hpp）；
#    direct_facade.hpp 与 facade_base.hpp 不匹配该 glob
find include/openvino/genai/pipeline/facade -maxdepth 1 -type f -name '*pipeline.hpp' | wc -l  # == 2
#    交叉核对（计算式派生，不硬编码）：
#      B0 复制 20 文件 − 1 迁出 = 19；19 + 3 dev = 22
```

四个计数期望分别为 **22 / 16 / 5 / 2**，且 `OK-streamer-in-src` 必须打印。判读规则：

- 总数 ≠ 22：`(20 复制 − 1 迁出) + 3 dev` 的任一项算错。徘徊在 18 附近 ⇒ 漏算 dev 的 3 个 facade 头；19 ⇒ 迁出动作没执行或计数漏头；21 ⇒ 把 master 侧 `engine` 当成 16（真实是 17：`find src/cpp/include/pipeline/engine -type f | wc -l` == **17**，含 `backend/model_backend.hpp`），同时 facade 项按 1 个文件算。
- `engine` ≠ 16：`genai_streamer_types.hpp` 没有被迁出，或迁出后没从公共头目录删除。
- `facade` ≠ 5：2 个 master 头（`direct_facade.hpp`、`facade_base.hpp`）+ 3 个 dev facade 头少一项；该子目录用 `-maxdepth 1` 限定，防子目录文件混入计数。
- `*pipeline.hpp` ≠ 2：`direct_facade.hpp` / `facade_base.hpp` 不匹配该 glob，只有 dev 的 `pipeline.hpp` / `video2video_pipeline.hpp` 命中；为 4 说明计数方式写错（把 master 两个也算了进去）。

**公共头的两个口径（附录 B.4a 是唯一计数出处）**：

- **口径 1 —— B0 复制的 master 公共头 = 19 项 / 20 个文件**（`engine/ 17 + version.hpp 1 + facade/ 2`）；这是"来源计数"。
- **口径 2 —— `$EXT/include/openvino/genai/pipeline/` 下的文件数 = 22**（`(20 复制 − 1 迁出) + 3 dev`）；这是 **(f) 门禁断言的值**。`genai_streamer_types.hpp` 在 B0 内迁到 `$EXT/src/engine/utils/`，**不在公共头目录里**。
- **正确组合**：B0 复制 19 项 / 20 文件 → 迁出 1 → 目录 19 → + dev 3 = 22。完整逐文件列名见附录 **B.4a**。

**f′. utils 目录文件数（与 (f) 同一口径源）**

目标树 `src/utils/` 应为 **11 个文件、其中 5 个 `.cpp`**（由 master 侧 18 文件 / 9 `.cpp` 开始，删 4 个不迁 + 1 个不迁 + 2 个不迁 = 7 个文件，各含 1 个 `.cpp`；`.cpp` 由 9 − 4 = 5，`.hpp` 由 9 − 3 = 6）。偏离说明 e / e′ 两条的删除动作有漏项（典型是 `genai_safetensors_compat.cpp`、`genai_hidden_symbols_shim.cpp` 与 `model_ir_resolver.hpp` 之一留下了）。

**f″. logger 归属门禁**

logger 采用 dev 的 `pipeline_logger.hpp` 原样迁移（映射 `experimental/pipeline/engine/core/pipeline_logger.hpp` → `engine/core/pipeline_logger.hpp`），**不迁移** master 的 `engine/core/logger.{hpp,cpp}` —— 两者宏名完全相同而实现不同，并存必产生宏重定义 / 双实现 ODR 冲突。

```bash
grep -rn '"engine/core/logger.hpp"' src include tests | wc -l   # 必须 0
```

期望 **0**。`logger.hpp` 这个名字只允许出现在 upstream genai 的 `src/cpp/src/logger.hpp` 语境下（且只被 `pipeline_logger.hpp` 内部 include）。非 0 说明选源表里某个取 master 版的文件仍 include 了**未被迁移**的头，属"选源裁决漏改"；此时一律改为 `"engine/core/pipeline_logger.hpp"`（宏名一致，`PIPELINE_*` 语义一致）。若某文件依赖 master logger 独有接口（`PIPELINE_CHECK_LOG_LEVEL`、`ov::pipeline::logger::` 命名空间函数），**停止并回报** —— 这说明 dev shim 的转发面不足，应扩 shim，而不是让两套 logger 并存。`PIPELINE_PERF` 不在 shim 转发范围内，由 `engine/core/performance_logger.hpp` 单独实现，迁移该头时不要把它接回 shim。

**各门禁的期望值汇总**

| 门禁 | 命令要点 | 期望 | 偏离对应漏跑类别 |
|---|---|---|---|
| b | `grep -rn 'experimental::' .` 去白名单 | 0 | 算子/命名空间改写漏段 |
| c | `grep -rn 'genai::pipeline::modeling' .` | 0 | 命名空间未统一到 `ov::pipeline::*` |
| d | 六个前缀目录各抽一个 `.cpp` | 每个存在的目录一行 | 前缀迁移顺序断裂 |
| e | 五条 `test !` | 全部 `OK-*` | 已声明不迁的目录/文件误落盘 |
| e′ | 三条负向 grep | 0 / 0 / 0 | 头已删但 include 残留 |
| f | `find .../pipeline` 系列 | 22 / 16 / 5 / 2 | 公共头清单算错或迁出未删 |
| f′ | `src/utils` 文件数 | 11 文件 / 5 `.cpp`（`.hpp` 6） | 删除动作漏项 |
| f″ | `grep '"engine/core/logger.hpp"'` | 0 | 选源裁决漏改，指向未迁头 |

表中"期望"一栏即门禁注释里的数值，两者必须一致；任一格不一致时，先修数值出处（附录 B.4a / 删除清单），再改注释，不允许只改注释让门禁数字对不上事实。

**报错信息约定**

- 门禁失败时报告里只写三件事：哪一条（b/c/d/e/e′/f/f′/f″）、实测值、期望值；不要写"可能原因"之外的推测，避免把猜测固化进文档。
- 若同一门禁连续两次执行得到不同值，说明树在执行期间被改动（另一条命令仍在跑或手工编辑），先确认树静止再重跑 —— 机械门禁的前提是"读的是同一份快照"。

**执行顺序与失败处理**

1. **先 b、c 后 d**：b / c 是纯静态文本门禁，代价近似零，先跑可以在进入"抽一个 `.cpp` 做语法检查"之前就剪掉绝大部分漏改；若 b / c 非 0，不必继续 d–f，直接回到对应的改写段补。
2. **e / e′ 与 f / f′ 同批**：两者都描述"树里到底该有哪些文件"，必须放在同一次执行里看，否则会出现"文件数对了但多了一个 `safetensors_utils/`"这类互相抵消的假绿。
3. **f″ 最后**：logger include 改写依赖 (c2)-2 / (d2)-7b 的删除动作已完成（`logger.cpp` 自身与被排除的 bridge 文件都不该再在树内），在删除之前跑 f″ 一定会看到非 0，那不是缺陷。
4. **全部门禁只读**：b–f′ 的任何一条都不修改树，可在任意阶段重复执行；把输出贴进 Phase 3 完成报告，作为 (vii) 形态门禁之外的机械层证据。

**b–f 与其余门禁的分工**

- **b / c**：管"拼写"，即改写段是否跑完整。
- **d**：管"前缀完整性"，即迁移顺序是否落地。
- **e / e′ / f′**：管"删干净"，即不迁的组件是否真的没留下文件与引用。
- **f**：管"公共头清单"，即 façade / engine / facade 三层头文件的数量口径。
- **f″**：管"logger 单实现"，即不能有两套 `PIPELINE_*` 宏并存。

**已知不会本组门禁捕获的情形**

- "回滚整块 / 漏折整块"之类结构性问题：b–f 只看字符串与文件数，结构形态由 (vii)(a) 的三行连续形态门禁与 (vii) NESTED 负责；
- "改写正确但语义变化"：例如 `experimental::` 全删了、但某个算子实际语义被换错 —— 由编译 + 模块测试兜底，不属机械门禁职责；
- "文件在但内容空"：`-type f` 与 `wc -l` 都看不出来，需靠 test 编译失败暴露。
**3.3 ~ 3.5：manifest、polyfill 与 Gate 3**

本节覆盖 §3.3（显式文件 manifest）、§3.3b（modeling 落盘细节）、§3.4（polyfill / visibility 头处理）、§3.5（source list 接线）与 Gate 3。路径变量沿用前文：`$SRC` = master 仓根、`$EXT` = extension 根、`$SCR` = 临时落盘目录。

##### 3.3 显式文件 manifest

**不提供 `cp -r` 清单，改为显式 manifest。** 目录级 `cp -r` 会带入与 D2 无关的内容：`include/pipeline/*` 整目录会连 `backend/genai_pkg_backend_api.hpp`（backend_genai_pkg 的 ABI）、20+ 个 `facade/genai_*_decl.hpp` 与 `kvcache/` 一起带进来；`cp -r utils` 会带入 `genai_hidden_symbols_shim.cpp`（明确不拷）；`for d in . layers ...` 里的 `.` 会把**整个 modeling 树**（12 个模型家族 + processing/sessions/sample）拷进来。

完整清单的唯一权威是**附录 A′ 的 `manifest.txt`**（A′.1 生成、A′.2 审阅、A′.3 消费，**入库**）。本节不手写文件名列表 —— 手写清单无任何校验，必然与树漂移。生成与核对方式：

```
cd fork_genai/src/cpp/src/extension
# 落盘后核对：extension 下实际的 .cpp 集合必须与入库的 manifest.txt 完全一致
git ls-files 'src/**/*.cpp' | sort > /tmp/actual_manifest.txt
grep '\.cpp$' manifest.txt | sort > /tmp/expected_manifest.txt
diff /tmp/actual_manifest.txt /tmp/expected_manifest.txt   # 必须为空
```

> **注意**：上面用 `git ls-files` 而不是 `find src -name '*.cpp'` —— `find` 会把 `test_models/`（submodule，内含 `.cpp` 样例资产）和未入库的临时文件也扫进来，导致假差异。**核对动作也不得把输出贴回 CMakeLists**（§3.5 已改为直接读 `manifest.txt`）。

**必须显式排除的项（附录 A′ 已剔除，此处列出便于核对）**：

| 排除项 | 理由 |
|---|---|
| `utils/genai_hidden_symbols_shim.cpp` | D8：段一不需要 |
| `loaders/` 整目录 | D2 内 0 消费者；连同上表的 `safetensors_utils/` 与 4 个 safetensors 专用 utils 一起不迁 |
| `engine/backend/modeling_provider_bridge.cpp` | include `modeling/provider/**`，provider/ 不迁。**只排它这一个**；`engine/registry/provider_module_cache.cpp` 必须保留，其符号由新增的 `modeling_provider_bridge_stub.cpp` 提供（见 §3.5） |
| `utils/genai_safetensors_compat.{hpp,cpp}`、`utils/model_ir_resolver.{hpp,cpp}` | 只为已放弃的 `safetensors_utils` 而存在（附录 D R15） |
| `utils/hf_bpe_tokenizer_builder.{cpp,hpp}` | D18：`$SRC` 内唯一引用者是 `genai_safetensors_compat.cpp`，迁入集合内 0 引用。**落盘计数以此为准：`utils/` 11 文件 / 5 个 `.cpp`**（算式 18 − 4 − 1 − 2 = 11；9 − 4 = 5） |
| `include/**/backend/genai_pkg_backend_api.hpp` | D2：backend_genai_pkg 不迁 |
| `include/**/facade/genai_*_decl.hpp` | D2：adapters 不迁 |
| `include/**/kvcache/` | 其它模型专用 |
| `modules/**/image_preprocess_module.*` | 非 FlashVSR，且会污染注册表 |
| `modules/**/models/{minimax_h3,wan21,zimage,qwen3*,minicpmo*,gemma}*` | 其它模型 |
| `facade/genai_*_pipeline.cpp`、`genai_adapters.*` | D2/D10 |
| `src/cpp/compat/` 全部 16 个 shadow 头 | ODR 红线（附录 C） |

**落盘后的强制 grep 门禁**（这些必须同时为 0）：

```bash
# ① 名字出现即红线。但【必须只匹配 #include 行】：master 有两个文件在【注释】里写了 backend_genai_pkg，
#    正文随 D20 整体迁入，裸 grep 恒非 0（实测）：
#      src/cpp/src/engine/plugin/platform_module_path.hpp:5  "// and worker_client.cpp (backend_genai_pkg). engine/plugin may not include"
#      src/cpp/src/engine/utils/env_utils.hpp:5             "// worker_client.cpp (backend_genai_pkg)."
grep -rnE '^[[:space:]]*#[[:space:]]*include.*(backend_genai_pkg|genai_pkg_backend_api|genai_adapters)' \
     src include | wc -l                                                                    # 0
grep -rn "compat/include\|openvino/genai/omni_pipeline.hpp" src include | wc -l              # 0
grep -rn "TEST_DATA\|TEST_MODEL\|tests/data" src include | wc -l                             # 0

# ② 名字级全量普查：允许的【唯一】残留就是上面那两行注释，其余任何出现都是红线
grep -rn "backend_genai_pkg\|genai_pkg_backend_api\|genai_adapters" src include \
  | grep -vE '^src/(engine/plugin/platform_module_path\.hpp|engine/utils/env_utils\.hpp):[0-9]+:[[:space:]]*//' \
  | wc -l                                                                                    # 0
```

> **门禁收窄到 `#include` 行的理由**：那两行注释是**历史 provenance**（"这段逻辑以前复制在 worker_client.cpp 里"），删掉会丢失沿革信息，而改注释会与 upstream pipeline.mx 的后续改动产生无意义冲突。② 用的是"行首注释"白名单，若将来注释被挪到行尾，`grep -vE` 会失配 → 门禁变严而不是变松（安全方向）。执行前先核对行号（注释可能随 master 前进而移位）：`grep -rn 'backend_genai_pkg' src include`，**只允许**这 2 行。**同一规则适用于 Gate 3 的反向依赖 grep**（那里前缀多了 `src/cpp/src/extension/`，路径白名单已相应写全）。

##### 3.3b modeling 落盘细节

`modeling/` **不是**整体取 dev：只有 `models/flashvsr/**`（26 文件）来自 dev，`{core,ops,weights,utils,layers}` 全部来自 **master**（§3.1-0 的实测裁决）。裁剪与补齐动作已在 §3.1 Step 2 的 (a2) + (d2) 完成（dev 同名旧副本删除、`core/*` 以 master 版本上提到根、`{ops,weights,utils}` 以 master 整目录落位、`layers/` 从 master 补、`ops_moe.hpp` 随 `ops.cpp` 迁入），本节只做**核对**，**不再有任何 `cp` 兜底循环**。

目录补齐必须逐项显式写（§3.1 Step 2 (d2)），不得用 `for d in ...; cp -r` 循环：循环会在 `modeling/` 下无条件补出 `provider/`（dev 没有），而 A′.4 与 §3.1b 明确决定**不迁** `modeling/provider/`（D2 最小化），`find` 出来的目录集合也不受控。

```bash
cd fork_genai/src/cpp/src/extension/src/modeling
ls -d core 2>/dev/null && echo "FAIL: core/ 未上提"        # 应无输出
ls -d provider 2>/dev/null && echo "FAIL: provider/ 不应存在"   # 应无输出
ls -d loaders 2>/dev/null && echo "FAIL: modeling/loaders/ 不应存在（dev 副本与 master 顶层 loaders/ 都不落盘）"   # 应无输出
ls -d layers && find layers -type f | wc -l                # 8
for d in ops weights utils models/flashvsr; do [ -d "$d" ] || echo "MISSING $d"; done   # 无输出
# §3.1-0 内容核对（这三条能抓到"目录在但内容是 dev 旧副本"）
[ "$(wc -l < ops/ops.cpp)" -gt 400 ] && echo OK-ops          # master 481 行；dev 是 280 行
grep -q 'OV_PIPELINE_MODELING_API' module.hpp && echo OK-macro
ls ops/ops_moe.hpp && grep -c 'ops_moe.hpp' ops/ops.cpp     # 存在 + 1
```

**已知耦合（dev 已处理，核对即可）**：
- FlashVSR 代码 include `engine/core/logger.hpp` —— engine 在同一 extension 树内，路径保持相对。
- `flashvsr_original_checkpoint.cpp` 按 R9 不迁，`safetensors_utils` 也随之整组不迁；`loaders/` 同样不迁。核对口径是"两个目录都不存在"：`test ! -d ../safetensors_utils && echo OK`、`test ! -d ../loaders && echo OK`。
- **`PIPELINE_LOGGER_STANDALONE` 不设**（engine 在同 target，用真 logger）。

##### 3.4 polyfill / visibility 头处理

**`modeling/visibility.hpp` 必须复制并改写。** 它是 modeling 树的导出宏载体，19 个树内 include 依赖它；`modeling/` 下所有对外符号都经它取宏。原用 `OV_PIPELINE_MODELING_API`，改为：

```cpp
#pragma once
#include "openvino/genai/visibility.hpp"
#if defined(OV_GENAI_EXTENSION_BUILDING)
#  define OV_GENAI_EXTENSION_MODELING_API OPENVINO_GENAI_EXPORTS
#else
#  define OV_GENAI_EXTENSION_MODELING_API
#endif
```

然后全量替换 `OV_PIPELINE_MODELING_API` → `OV_GENAI_EXTENSION_MODELING_API`。

> 段一所有代码同处 `openvino_genai_obj`，宏可为空；段二改为真实导出宏。现在就换好宏名，避免段二再做一次全量改名。
> **宏的 keying 必须是 `OV_GENAI_EXTENSION_BUILDING`，不是 `openvino_genai_EXPORTS`**（§6.3a 规定 extension 侧**永不自定义** `openvino_genai_EXPORTS`；MSVC 上它会经 `openvino/genai/visibility.hpp` 把 host 公共头解析成 `dllexport` → 与 `libopenvino_genai.dll` 的导入库冲突，链接失败）。
> 段二时本头直接 alias 到 `include/openvino/genai/pipeline/visibility.hpp` 的 `OV_GENAI_EXTENSION_API`（§6.3a 末条），避免第二套 keying。

**`modeling/safetensors` 的 polyfill 头**：按 D6 不迁该目录。目录内头文件若被仍在树内的文件引用，按下面三条处置，不留悬空 include：

1. 引用者本身在 `modeling/models/flashvsr/**` 内且只为读取权重格式常量 → 保留一份最小 polyfill 头放在 `$EXT/src/modeling/safetensors/`，只含被引用的声明，不引入 safetensors 运行时；
2. 引用者已被 §3.3 表排除（`safetensors_utils/`、`modeling/loaders/` 一侧）→ 不改头，随文件一起不迁；
3. 引用者是仍在树内的非 safetensors 文件 → 该 include 必须删除或改指向树内等价声明，并登记在 `doc/migration-notes.md`。

处置完成后核对：`grep -rn 'safetensors' $EXT/src $EXT/include | grep -v '#include'` 只剩 1、2 两类，`manifest.txt` 里 `src/modeling/safetensors/` 条目数与上面第 1 类的实际文件数一致。

**`precision.cpp` 已降级为"构建期评估"的**风险**，不是待执行的人工改写任务。**

master 的 `modeling/ops/precision.cpp:20` 直接写
`node->get_rt_info()[ov::DisableFP16Compression::get_type_info_static()] = ov::DisableFP16Compression{};`
（`ov::DisableFP16Compression` 属于 OpenVINO 引擎内部 rt_info，头在 `<transformations/rt_info/disable_precision_conversion.hpp>`，master `:5` 已 include）；dev 的写法是在 `namespace ov {` 里 forward-declare `void disable_conversion(const std::shared_ptr<Node>&, const element::Type&)`（dev `precision.cpp:16`）再调用 `ov::disable_conversion(node, ov::element::f16)`（dev `:27`，实现在链接期注入，**不需要**可见定义）。

- **默认动作 = 什么都不做**：取 master 的整份实现体（§3.1-0：`ops/` 整组 MASTER 胜）。本文不提供一条"现在就改"的编辑指令 —— 该文件是否真的有问题**只能在构建时判定**，事先改写是无依据的偏离 master。
- **评估点（必做，只需观察）**：Gate 3 的 ON 构建 + `-Wl,--no-undefined`（§6.3）+ 段二符号闭包门禁。
  - 若全绿 → **保持 master 原样**，本风险关闭，在 `doc/migration-notes.md` 记一行"precision.cpp 取 master 原样，Gate 3 验证通过"。
  - 若报 `ov::DisableFP16Compression::get_type_info_static()` 或 `ov::disable_conversion` **未解析** → 执行下方"条件性改写"。
- **条件性改写（仅在上一行触发时）**：保留 master 的其余代码结构，只把 `:20` 那一行换成
  （a）在 `namespace ov {` 内加一行 `void disable_conversion(const std::shared_ptr<Node>& node, const element::Type& to);`
  （b）`disable_fp16_compression(const std::shared_ptr<ov::Node>& node)` 体内改为 `ov::disable_conversion(node, ov::element::f16);`
  —— 即把 dev 的 forward-declaration 手法移植到 master 的实现体上，**不回退到 dev 的整个函数体**。
- 若发生了条件性改写，**必须**在 `check_architecture.py` / `extension.map` 里注明，避免被后续 rebase 静默覆盖；**未发生则不需要登记**。

##### 3.5 source list 接线

**源列表的唯一权威是附录 A′ 的 `manifest.txt`（入库文件），不得在 CMake 里现场生成、也不得用 glob 生成。**

被放弃的两种写法及其问题：

| 写法 | 问题 | 处置 |
|---|---|---|
| `find $EXT/src -name '*.cpp'` 后贴入 | 会把 A′.4 明确排除的文件拉进来：`src/engine/backend/modeling_provider_bridge.cpp`（只该排它这一个；`provider_module_cache.cpp` 必须保留，见下），还会带进 `src/utils/genai_hidden_symbols_shim.cpp`、`src/loaders/builtin_model_adapters.cpp` | **废弃**，只用作差异核对 |
| `file(GLOB_RECURSE ...)` | 违反本仓**禁止 GLOB** 规则（AGENTS.md / §7.1 第 9 条 / D 表） | **废弃**（测试特例见 §4.3 / 附录 B.7） |

`src/cpp/src/extension/CMakeLists.txt` 里**不要**出现任何 `set(OV_GENAI_EXTENSION_SOURCES <逐条列举>)`：

```cmake
# 源列表唯一来源 = 入库的 manifest.txt（附录 A′.1 生成、A′.2 审阅、A′.3 消费）
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/manifest.txt" OV_GENAI_EXTENSION_MANIFEST_ENTRIES)
set(OV_GENAI_EXTENSION_SOURCES "")
foreach(entry IN LISTS OV_GENAI_EXTENSION_MANIFEST_ENTRIES)
    # manifest.txt 同时含 .hpp 条目（A′ 用它做 include 闭包审阅），这里只取 .cpp
    if(entry MATCHES "\\.cpp$")
        list(APPEND OV_GENAI_EXTENSION_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/${entry}")
    endif()
endforeach()
list(LENGTH OV_GENAI_EXTENSION_SOURCES OV_GENAI_EXTENSION_SRC_COUNT)
if(OV_GENAI_EXTENSION_SRC_COUNT EQUAL 0)
    message(FATAL_ERROR "extension: manifest.txt 未取到任何 .cpp（先跑附录 A′.1 的 gen_manifest.py 并入库）")
endif()
message(STATUS "extension: ${OV_GENAI_EXTENSION_SRC_COUNT} .cpp from manifest.txt")
```

> **为什么不用 A′.3 那三行 `list(FILTER/TRANSFORM)`**：A′.3 的写法把 manifest 里的 `.hpp` 也当成源交给 `target_sources`，虽合法但不该进编译单元列表；上面的 `foreach` 只挑 `.cpp`，语义更明确。两者**同源**（都读 `manifest.txt`），A′.3 与本节必须保持一致 —— 若嫌重复，**以 A′.3 为准**并把本节这段视为其落地写法。

**落盘核对（唯一允许的"生成"动作是差异比对，不是写 CMake）**：

```bash
cd src/cpp/src/extension
# 用 git ls-files 只为核对，禁止把输出贴进 CMakeLists
git ls-files 'src/**/*.cpp' | sort > /tmp/actual_cpp.txt     # 已是 extension 根相对路径
grep '\.cpp$' manifest.txt | sort > /tmp/manifest_cpp.txt
diff /tmp/actual_cpp.txt /tmp/manifest_cpp.txt      # 必须为空
# 反向确认：A′.4 排除项确实不在 manifest 里
# 只排 engine/backend/modeling_provider_bridge.cpp —— provider_module_cache.cpp 必须【在】manifest 里
grep -E 'engine/backend/modeling_provider_bridge\.cpp|genai_hidden_symbols_shim\.cpp|builtin_model_adapters\.cpp|image_preprocess_module|safetensors_utils/|^src/loaders/' \
     manifest.txt | wc -l                          # 0
# 正向断言（改动后必跑）：缓存实现必须在，stub 必须在
grep -c '^src/engine/registry/provider_module_cache\.cpp$' manifest.txt                 # == 1   ← 缺这条必然 link error（ProviderModuleCache::instance）
grep -c '^src/engine/backend/modeling_provider_bridge_stub\.cpp$' manifest.txt          # == 1   ← load_modeling_provider_module 的 stub
grep -c '^src/modeling/provider/' manifest.txt                                          # == 0   （provider/ 不迁，stub 不依赖它）
```

**头部/尾部接线**：
- `src/cpp/src/extension/include` 加进 `openvino_genai_obj` 的 include（2.5 已写）。
- `yaml-cpp` 链接（2.5 已写）。
- `openvino::runtime` 由 host 已有 link 继承，无需重复声明。
- **禁止** 出现 `openvino::runtime::dev`、`runtime_extension`（D3 红线，Phase 5 由脚本强制）。
- **禁止** 出现 `file(GLOB ...)` / `file(GLOB_RECURSE ...)`（全仓规则；manifest 即替代方案）。

**stub 必须提供 `provider_module_cache.cpp` 与 `model_provider.hpp` 共同依赖的符号**

实测（`openvino.pipeline.mx` HEAD）—— `engine/backend/modeling_provider_bridge.cpp` 里有 **两个**外部可见定义，`model_provider.hpp` 都声明了：

| 符号 | 声明位置 | 定义位置 | 落盘消费者（D2 内） |
|---|---|---|---|
| `ProviderModuleLoadResult load_modeling_provider_module(const std::filesystem::path&)` | `engine/backend/modeling_provider_bridge.hpp:52` | `modeling_provider_bridge.cpp:168` | `engine/registry/provider_module_cache.cpp:505` |
| `std::shared_ptr<const ModelBuildPayload> make_modeling_build_payload(modeling::weights::WeightSource*, modeling::weights::WeightFinalizer*)` | `engine/registry/model_provider.hpp:116` | `modeling_provider_bridge.cpp:336` | `modules/utility/multimodal/vision_graph_utils.cpp:589,740`、`modules/encoder/audio_encoder_module/audio_encoder_module.cpp:186`（**均非 D2**） |

⇒ **只给 `load_modeling_provider_module` 一个 stub 就够**：`make_modeling_build_payload` 的 3 个调用点全在 D2 之外（vision/audio 模块不迁），`model_provider.hpp:116` 的声明会随头进树，但**声明本身不要求定义**（无 ODR 冲突、无 link 需求）。**不要**在 stub 里"顺手"实现它，否则会把 SDK weight 语义引进来。

落盘文件：`src/engine/backend/modeling_provider_bridge_stub.cpp`：

```cpp
// Copyright (C) 2026 Intel Corporation
//
// Stub for engine/backend/modeling_provider_bridge.cpp: modeling/provider/** is
// not migrated into this extension (see extension_plan D2 / appendix A'.4).

#include "engine/backend/modeling_provider_bridge.hpp"

#include <filesystem>
#include <string>

namespace ov {
namespace pipeline {

ProviderModuleLoadResult load_modeling_provider_module(const std::filesystem::path& absolute_path) {
    ProviderModuleLoadResult result;
    result.rejection =
        "modeling provider plugins are not supported in this extension build ("
        "modeling/provider/** is not migrated, see extension_plan D2 / A'.4): " +
        absolute_path.string();
    return result;
}

}  // namespace pipeline
}  // namespace ov
```

**实施约束（照抄前必须核对）**：
1. **签名逐字对齐** `src/cpp/src/engine/backend/modeling_provider_bridge.hpp:52`：参数 `const std::filesystem::path&`（**不是** `std::string`），按值返回 `ProviderModuleLoadResult`；函数名 `load_modeling_provider_module`（**不是** `load_modeling_provider_bridge`，以头文件为准）。
2. **`ProviderModuleLoadResult` 的字段以头文件 `:38-45` 为准**：`void* handle = nullptr`、`std::vector<std::shared_ptr<IModelProvider>> providers`、`std::string rejection`、`std::string module_name`、`std::string module_version`、`uint64_t factory_call_count = 0`。**只设 `rejection`**，其余保持默认构造值 —— 不要臆造字段名，不要设 `handle`。
3. **不抛异常**：头文件 `:47-51` 明确"Never throws for per-plugin rejections (they are reported via `rejection`)"，调用方按 `rejection` 分支。
4. **命名空间形态**：与 master 其余 engine 文件一致，用上方两行 `namespace ov {` + `namespace pipeline {`（B2 会改成 `namespace genai::pipeline {`）。若在 Pass B 之后新建，直接写 `namespace ov { namespace genai::pipeline {`。
5. **不要** include `modeling/provider/**`、`engine/core/logger.hpp`、`engine/plugin/shared_module_loader.hpp`（真实现需要它们，stub 不需要）；**不要** 定义 `ProviderModuleCache` 成员；**不要**实现 `make_modeling_build_payload`。
6. 许可头 `// Copyright (C) 2026 Intel Corporation`；**不要**加 `SPDX-License-Identifier`。
7. 文件必须显式出现在 `manifest.txt`（`ALLOW_DIRS` 的 `src/engine` 目录枚举会自动收，A′.2 有 `== 1` 正向断言）。

##### Gate 3

```bash
cmake -B build_ext -DENABLE_OV_EXTENSION=ON -DOpenVINODeveloperPackage_DIR=/tmp/ov_ext/... ...
cmake --build build_ext -j$(nproc)                     # 必须 0 error
nm -D build_ext/.../libopenvino_genai.so | grep -c "5genai8pipeline"         # 必须 > 0
# 或者 demangle 后按 C++ 名查（与上一行择一即可）：
nm -DC build_ext/.../libopenvino_genai.so | grep -c 'ov::genai::pipeline::'  # 必须 > 0
# 反向依赖红线（注意：backend_genai_pkg 只查 #include 行，见 §3.3 的注释白名单说明）
grep -rnE '^[[:space:]]*#[[:space:]]*include.*(adapters|backend_genai_pkg|compat/)' src/cpp/src/extension | wc -l   # 0
grep -rn "backend_genai_pkg\|genai_adapters" src/cpp/src/extension \
  | grep -vE '^src/cpp/src/extension/src/(engine/plugin/platform_module_path\.hpp|engine/utils/env_utils\.hpp):[0-9]+:[[:space:]]*//' \
  | wc -l                                                                                                          # 0
grep -rn "runtime_extension" src/cpp/src/extension/CMakeLists.txt | wc -l                                          # 0
# R14：openvino::core::dev 必须在 extension 的编译面上可用（modeling/ops 无条件依赖它）
grep -c 'openvino::core::dev' src/cpp/src/extension/CMakeLists.txt          # >= 1（镜像 src/cpp/CMakeLists.txt:714-736）
grep -rh '#include <ov_ops/' src/cpp/src/extension/src/modeling/ops/ | sort -u | wc -l   # == 4
grep -l 'ov_ops/' src/cpp/src/extension/src/modeling/ops/*             \
  | xargs -n1 basename | sort | tr '\n' ' '                                    # == "llm.cpp nn.cpp ops_moe.hpp "（3 个文件）
# R14 Gate：配置期必须【响亮失败】，不能在编译期才炸在 <ov_ops/...> 上
#   场景：有 OpenVINO 安装但没有 developer package，且没有 OV 子模块源码树
env -u OpenVINO_DIR cmake -B /tmp/b_no_dev -DENABLE_OV_EXTENSION=ON \
    -DOpenVINO_DIR=<plain install without developer_package> 2>&1 | tee /tmp/no_dev.log
grep -q 'openvino::core::dev is unavailable' /tmp/no_dev.log && echo OK-R14-failfast   # 必须命中
grep -qi 'OpenVINODeveloperPackage' /tmp/no_dev.log              && echo OK-R14-hint     # 报错必须给出解法
grep -q 'ov_ops/' /tmp/no_dev.log && echo "FAIL: 报错晚到编译期（说明探测没进 CMake configure 阶段）"
# 反例对照：developer package 在位时必须配置成功（否则说明探测过严，会把正常构建也拦住）
cmake -B build_ext_probe -DENABLE_OV_EXTENSION=ON -DOpenVINODeveloperPackage_DIR=/tmp/ov_ext/... && echo OK-R14-configure
# OFF 仍与 master 一致
cmake -B build_off ... && diff install_manifest OFF vs master                   # 空
```

**Gate 3 通过条件（五项二元判定，全绿才过）**：

| # | 判定项 | 通过标准 |
|---|---|---|
| i | **构建通过（ON）** | `cmake --build build_ext -j$(nproc)` **0 error**，`-Wl,--no-undefined`（§6.3）不报未解析符号；`precision.cpp` 若在此步报 `ov::DisableFP16Compression` / `ov::disable_conversion` 未解析，按 §3.4 的条件性改写处理后重跑 |
| ii | **符号导出符合预期** | `nm -D ... \| grep -c "5genai8pipeline"` **> 0**，或 `nm -DC ... \| grep -c 'ov::genai::pipeline::'` **> 0**；两条是**同一条件的两种写法，择一使用**，不是两条独立门禁 |
| iii | **反向依赖红线** | extension **不得被 host 依赖**：两条反向依赖 grep 均为 **0**（`adapters`/`backend_genai_pkg`/`compat/` 的 `#include` 行、名字级普查的白名单外残留），`runtime_extension` 在 `CMakeLists.txt` 为 **0**；`python3 scripts/check_architecture.py`（`$EXT/scripts/`）**退出码 0** |
| iv | **R14 `openvino::core::dev` 探测** | 3 文件 / 4 私有头：`modeling/ops/` 下 `#include <ov_ops/` **4 个不重复头** —— `<ov_ops/moe_compressed.hpp>`、`<ov_ops/rms.hpp>`、`<ov_ops/rotary_positional_embeddings.hpp>`、`<ov_ops/vl_sdpa.hpp>`，分布在 **3 个文件**：`llm.cpp`、`nn.cpp`、`ops_moe.hpp`；`grep -c 'openvino::core::dev' CMakeLists.txt` **>= 1**。**负向用例**：无 dev 包时必须早 `FATAL_ERROR`（`OK-R14-failfast` 命中且报错含 `OpenVINODeveloperPackage` 指引），**不得静默跳过**、也不得把错误拖到编译期（`FAIL: 报错晚到编译期` 不得出现）。**正向用例**：dev 包在位时 `OK-R14-configure` 必须打印（配置成功），证明探测不过严 |
| v | **OFF 零差异** | `ENABLE_OV_EXTENSION=OFF` 的安装清单与 master 逐行 `diff` **为空** |

> **符号 grep 写法**：`-C` 会把符号 demangle 成 `ov::genai::pipeline::...`，mangled 子串就**永远不可能**再出现。mangled 名里两段的长度前缀分别是 `5`（`genai`）和 `8`（`pipeline`），真实串是 **`5genai8pipeline`**；写成 `genai5pipeline`（把长度前缀错拼成一段）恒不匹配、fail-open。因此用 `nm -D`（不带 `-C`）grep **`5genai8pipeline`**，或用 `nm -DC` grep 可读形式 `ov::genai::pipeline::`。

### Phase 4 — 测试迁移与 skip 门禁（4 天）

**前置**：Phase 3 的 Gate 3 通过。

**产出**：extension 测试目录 `src/cpp/src/extension/tests/` 具备可构建、可运行、可门禁的完整测试集（14 个 dev 合成测试 + master engine/module/unit 三批），skip 基线三个文件入库，Gate 4 全部通过。

**不产出**：不迁任何依赖仓库外 harness 的测试；不在本阶段修复因实现未迁而失败的用例，这类失败留 Phase 6 实跑定位。

**验收主体**：14 个 dev 测试 + 4.2b/4.2c/4.2d 三批 master 测试，全部注册进同一个 `tests_genai_extension` 目标，由 Gate 4 的四条命令覆盖。

#### 4.1 data.mx submodule（D6）

D6 要求 submodule 用 `git submodule add` 挂到新路径，不改已有路径：fork_genai master 的 `.gitmodules` 只有 `thirdparty/openvino_tokenizers` 一项，`tests/data` 从未存在，因此没有可改的旧挂载点。

```bash
cd fork_genai
git submodule add --name src/cpp/src/extension/tests/test_models \
    https://github.com/openvinotoolkit/data.mx.git \
    src/cpp/src/extension/tests/test_models
# pin 与 pipeline.mx tests/data 相同的 SHA
PIN=$(git -C /home/wanglei/code/openvino.pipeline.mx ls-tree HEAD tests/data | awk '{print $3}')
git -C src/cpp/src/extension/tests/test_models checkout "$PIN"
git add .gitmodules src/cpp/src/extension/tests/test_models
```

`.gitmodules` 的 `[submodule "src/cpp/src/extension/tests/test_models"]` 名称必须与新路径一致（D6 约束）；名称与路径不一致会让 `git submodule status` 与 CI 的 `--recursive` 拉取指向两个位置。

```bash
cat .gitmodules    # 应有三项：openvino_tokenizers / yaml-cpp / src/cpp/src/extension/tests/test_models
git submodule status
```

submodule 落位后确认三点：`.gitmodules` 有三段（`thirdparty/openvino_tokenizers`、`thirdparty/yaml-cpp`、`src/cpp/src/extension/tests/test_models`）；`git submodule status` 三行都以普通空格开头（无 `-` 未初始化、无 `+` SHA 漂移）；`src/cpp/src/extension/tests/test_models` 下能看到 `flashvsr_data/`。PIN 取自 pipeline.mx 已提交的 `tests/data` 条目，保证两个仓库引用同一份测试资产，避免 Phase 6 出现"I/O 形状对得上但文件名对不上"。

upstream genai 的 `tests/cpp/data/` 是另一个目录（`tests/cpp/CMakeLists.txt:68-71` 会 `install(DIRECTORY data/)`），与 submodule 无关，不得改动。命名取 `test_models` 即为避开它。

#### 4.2 迁移测试源

四批之间没有代码依赖，但共用同一个测试目标，因此按 4.2a→4.2b→4.2c→4.2d 顺序推进，每批结束跑一次全绿。

每批的提交粒度是一批一个 commit（批次号写进 commit message），diff 只含该批的 `EXT_TEST_SOURCES` 追加与测试源落位；这样 Phase 6 定位失败用例时可以直接按批次二分。

测试主体是 dev 分支 `tests/cpp/experimental/` 自带的 14 个测试（含 `test_flashvsr_pipeline_e2e.cpp` 与 7 个 `test_modeling_flashvsr_*`），它们自带合成数据、无资产依赖；master `tests/cpp/` 只补充 engine/module/unit 三类。

| 批次 | 来源 | 说明 |
|---|---|---|
| 4.2a | dev 已有 `tests/cpp/experimental/*`（**14 个 `.cpp`** + 1 个 `CMakeLists.txt`） | 已在 §3.1 Step 2 (b) 用 `cp -r $SCR/dev_tests/. $EXT/tests/` 落位（源目录已 `git rm -r --cached` + `rm -rf` 清掉，`git mv` 不能出仓库）。本批只做改名与注册：namespace、include（§3.2），以及在 §4.3 的 `EXT_TEST_SOURCES` 中逐条列名；不再执行 `git mv tests/cpp/experimental ...`（该目录此时已不存在）。另做一步（附录 B.1a(1)）：从 `test_type_conversion.cpp` 删掉 `Unit_TypeConversion.LegacyPerformanceDumpEnvVarIsIgnored` 整个 `TEST(...)` 块、其专用 `ScopedEnvVar` 辅助类与 `performance_logger.hpp` include，删后 `grep -c '^TEST('` 应为 12。其余 4 个 B.1a(2) 文件在本步不做任何删改，留到 Phase 6 实跑 |
| 4.2b | master `tests/cpp/engine/*.cpp`（排除 8 项：5 个架构类 + 3 个数据类，见附录 **B.2(a)/(b)**） | 白名单模块的 engine 测试。排除的 5 个架构类测试断言的是未迁的装配方式（模块目录自动发现、provider 注入），3 个数据类测试读仓库外资产；两者迁进来只会得到"编译过但必然失败"的用例 |
| 4.2c | master `tests/cpp/module/` 中白名单模块测试（附录 B.3） | 唯一依赖 data.mx 的一批，D6 已解决；本批开始前确认 `EXTENSION_TEST_DATA_DIR` 与 `DATA_DIR` 都指向 `test_models`，否则用例会以"找不到模型"失败而非 skip |
| 4.2d | master `tests/cpp/unit/{engine,facade,utils}/` + `unit/tools/test_flashvsr_original_checkpoint.cpp` | 纯单测，不碰模型文件；批次体量最大但单例耗时最低，放最后便于在 4.2b/4.2c 稳定后一次性收敛改名噪音 |

四批的迁移顺序固定为 4.2a → 4.2b → 4.2c → 4.2d：4.2a 建立可执行的测试目标与 CMake 骨架，后续三批只往里追加文件名，保证每批结束时 `tests_genai_extension` 都能独立构建并通过。

**明确不迁（D19 + D9）**：

| 不迁项 | 理由 |
|---|---|
| `tests/cpp/modeling/` 中 9 个 harness 依赖测试（附录 B.5 列出） | D19：依赖仓库外 `ovmx_modeling_harness/examples/flashvsr_data` |
| `tests/cpp/{real_model,model_pipeline,genai_compatible,component}/` 全部 | 不在 D2/D10 边界 |
| `tests/cpp/modeling/` 中其它模型测试 | D9 |
| `tests/cpp/unit/{backend_genai_pkg,samples,fixtures_selftest}/` | 实现未迁 |

4.2b/4.2c/4.2d 各自完成后立刻跑一次本批全绿，再进下一批，不把四批的失败堆到最后。每批的 namespace/include 改写口径与 4.2a 相同（§3.2），唯一差别是 master 文件用 `ov::genai::pipeline` 全限定或在文件头 `namespace ov::genai::pipeline {`。批次之间不改动 CMake 以外的任何共享文件，避免互相污染 diff。

D18 另有单独排除：`hf_bpe_tokenizer_builder.{cpp,hpp}` 不迁，其单测 `tests/cpp/unit/engine/test_hf_bpe_tokenizer_builder.cpp` 同样不在迁移清单；落盘后加断言 `! grep -q test_hf_bpe_tokenizer_builder $EXT/tests/CMakeLists.txt`。

#### 4.3 测试 CMake

测试目标是独立的 `tests_genai_extension` 可执行文件，不经 ctest 包装，也不设 `gtest_discover_tests`——扩展测试按 filter 分批跑，discovery 会把 E2E 混进默认集合。这样 Gate 4 的每条命令都能直接拿到 gtest 的退出码与 XML。

`file(GLOB ...)` / `file(GLOB_RECURSE ...)` 在本仓全范围禁止（AGENTS.md 的 CMake 红线、§7.1 第 9 条）。测试源不在 `manifest.txt` 里（manifest 只描述要编译进 extension 库的业务源），测试侧同样不用 GLOB，改为显式列名。新增测试 = 在下面 `EXT_TEST_SOURCES` 里加一行；这与 `tests/cpp/CMakeLists.txt` 的既有习惯不同，但符合本仓规则。

```cmake
# src/cpp/src/extension/tests/CMakeLists.txt
set(EXT_TEST_TARGET "tests_genai_extension")

# 显式列名（禁止 GLOB）。批次 4.2a 先落这 14 个；4.2b/4.2c/4.2d 逐批追加。
# 注意：4.2a 的 14 个文件里，test_type_conversion.cpp 在落盘阶段要按附录 B.1a(1) 删掉 1 个用例
#    （Unit_TypeConversion.LegacyPerformanceDumpEnvVarIsIgnored）；文件名不变，无需从下表移除。
set(EXT_TEST_SOURCES
    test_flashvsr_pipeline_e2e.cpp
    test_modeling_flashvsr_adain.cpp
    test_modeling_flashvsr_attention_mask.cpp
    test_modeling_flashvsr_config.cpp
    test_modeling_flashvsr_dynamic_block_mask.cpp
    test_modeling_flashvsr_legal_shape.cpp
    test_modeling_flashvsr_rope.cpp
    test_modeling_flashvsr_time_gather.cpp
    test_module_context_api.cpp
    test_pipeline_engine.cpp
    test_tensor_utils.cpp
    test_type_conversion.cpp
    test_video_preprocess_flashvsr.cpp
    test_yaml_cfg_auto_padding.cpp
)
list(TRANSFORM EXT_TEST_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

add_executable(${EXT_TEST_TARGET} ${EXT_TEST_SOURCES})
target_compile_features(${EXT_TEST_TARGET} PRIVATE cxx_std_17)

# 段一：extension 源已经在 host 的 openvino_genai_obj 里（2.5 的 target_sources），
#        所以只取它的对象码；不得额外链 openvino::genai 共享库。
# 段二：改成 openvino_genai_extension_obj 的对象码（见 §6.3）。
if(TARGET openvino_genai_extension_obj)
    # 段二：扩展对象码 + 取 openvino::genai 的传递链接依赖（不含其对象码）
    target_link_libraries(${EXT_TEST_TARGET} PRIVATE
        $<TARGET_OBJECTS:openvino_genai_extension_obj>
        $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES>
        openvino::runtime gtest gmock yaml-cpp)
else()
    # 段一：扩展源就在 host obj 里，只取对象码；依赖同样走 LINK_LIBRARIES
    target_link_libraries(${EXT_TEST_TARGET} PRIVATE
        $<TARGET_OBJECTS:openvino_genai_obj>
        $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES>
        openvino::runtime gtest gmock yaml-cpp)
endif()

target_include_directories(${EXT_TEST_TARGET} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src"
    $<TARGET_PROPERTY:openvino::genai,INTERFACE_INCLUDE_DIRECTORIES>)

target_compile_definitions(${EXT_TEST_TARGET} PRIVATE
    PIPELINE_TEST
    EXTENSION_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test_models"
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test_models")
```

段一只取 `openvino_genai_obj` 的对象码，**不得**额外链 `openvino::genai` 共享库（会重复定义）。这条规则对两个分支（`if(TARGET openvino_genai_extension_obj)` 的真/假两条路径）同等生效，且同样适用于后续任何新增测试目标。

- 把 `$<TARGET_OBJECTS:openvino_genai_obj>` 与 `openvino::genai`（`libopenvino_genai.so`）并列写，会把同一批静态注册表/单例放两份（exe 里一份、DSO 里一份），`PIPELINE_REGISTER_MODULE_SAME` 的静态注册器被执行两次，模块注册表出现重复条目并出现两份静态状态。
- 对象码只来自 `$<TARGET_OBJECTS:openvino_genai_obj>`；依赖（gguf/tokenizers/yaml-cpp 等传递闭包）用 `$<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES>` 取，这正是 upstream `tests/cpp/CMakeLists.txt:31-38` 的写法（`add_executable(... $<TARGET_OBJECTS:openvino_genai_obj>)` + `target_link_libraries(... $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES> gtest_main gmock_main)`）。
- 段二同理：只用 `openvino_genai_extension_obj` 的对象码 + `LINK_LIBRARIES`，不退回"obj + `openvino::genai`"。
- 与 §6.3 保持一致：§6.3 的"测试目标同步改为"代码块按同一规则写（`extension_obj` + `LINK_LIBRARIES`），两处不得出现一处只链对象码、另一处又并列链共享库的情形。

`EXT_TEST_SOURCES` 的 14 个文件名与 4.2a 落位后 `$EXT/tests/` 内的实际文件名逐一对应，改名发生在源文件里、不改文件名，因此 CMake 列表只在追加批次时增长。`list(TRANSFORM ... PREPEND)` 让列表项写成裸文件名，避免每行重复目录前缀。

父目录侧只加一个受 `ENABLE_OV_EXTENSION` 保护的条件 `add_subdirectory`，二进制输出目录固定为 `${CMAKE_CURRENT_BINARY_DIR}/extension`，与 host 侧测试目标的输出目录不冲突。

在 `tests/cpp/CMakeLists.txt` 的 `add_subdirectory(custom_op)` 之后加：
```cmake
if(ENABLE_OV_EXTENSION)
    add_subdirectory("${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src/extension/tests"
                     "${CMAKE_CURRENT_BINARY_DIR}/extension")
endif()
```

#### 4.4 E2E

E2E 与其他批次的差别在资产来源：4.2a–4.2d 里除 4.2c 外都不读 data.mx，E2E 则连临时模型都在用例内写盘，因此它可以作为"extension 装配是否完整"的最短反馈回路，用于快速判断 4.2b/4.2d 的失败是测试改名问题还是装配问题。

E2E 的判据是"真实执行路径 + 零 skip"，不用 mock。

E2E 载体是 dev 分支的 `tests/cpp/experimental/test_flashvsr_pipeline_e2e.cpp`（822 行），全合成：

- 用 `FakeSource` + `models::export_flashvsr_bundle(...)` 写入临时目录；
- inline 生成 `pipeline.yaml`；
- 不读 data.mx、不 `getenv`、不会 skip。

E2E 的机时成本集中在 `CpuDenseModeRealGenerate`（真实生成）与 `ScaleOverrideChangesOutputResolution`（分辨率覆盖），二者都在 CPU 上跑；GPU 侧只验证算子走 GPU 路径不崩。因此 CPU workflow 必跑全部 5 个用例，GPU workflow 跑同一 filter 但允许更长的 timeout。

5 个用例：`CpuDenseModeEndToEnd`(:327)、`BlockSparseModelFailsFastOnCpu`(:421)、`ExperimentalOpset1DeserializesWithoutExtension`(:449)、`CpuDenseModeRealGenerate`(:484)、`ScaleOverrideChangesOutputResolution`(:664)。

```bash
# E2E 在 CPU 与 GPU 上各跑一次
./tests_genai_extension --gtest_filter="*FlashVsrPipelineE2E*" --gtest_output=xml:e2e.xml
```

E2E 与前四批测试不能混在同一个 gtest filter 里做 skip 比较：E2E 的允许 skip 恒为 0，其余批次按 CPU/GPU 基线严格相等，两类基线文件分开维护。

skip 策略（D19）：E2E 是合成的，skip 必须为 0。skip 基线文件只登记不迁测试，不登记 E2E。

门禁只统计"本次 filter 命中并执行"的用例，未命中的 suite 既不进 `actual` 也不进 `allowed`，因此基线文件与 workflow 里的 filter 列表必须同源维护；workflow 改 filter 时同一 PR 内更新基线。

D15 把 A4 口径收窄为"迁入的 FlashVSR 测试 skip==0"：基线文件里不应出现任何 `test_modeling_flashvsr_*` 条目，出现即说明有用例被改成条件 skip，应回到源文件修掉而不是登记，未迁的 9 个 harness 依赖测试在 `doc/migration-notes.md` 登记；门禁脚本对"迁入集"做严格相等比较，对未迁集不做任何统计。

`src/cpp/src/extension/scripts/check_test_skip_baseline.py` 是 Phase 6 CI 的只读门禁，本阶段只负责落地脚本与三份基线：

| 规格项 | 定义 |
|---|---|
| 输入 | gtest XML（`--gtest_output=xml:...`），取 `<testcase>` 下含 `<skipped/>` 或 `result="skipped"` 的元素 |
| 匹配 | `fnmatch` 作用于 `Suite.Case`；`/N` 参数后缀在匹配前剥除 |
| 比较 | `actual_skips == allowed`（严格相等，不是 ≤） |
| 未登记 suite 出现 skip | exit 1（防止新增静默 skip；登记但仍 skip 的用例走严格相等比较） |
| 生成基线 | `--update` 模式产出 |
| 与 `--gtest_filter` 交互 | 被 filter 排除的 suite 不参与统计；基线与 workflow 绑定（CPU/GPU 各一份） |

```bash
# CPU workflow 的基线
src/cpp/src/extension/tests/skip_baseline_cpu.txt
# GPU workflow 的基线
src/cpp/src/extension/tests/skip_baseline_gpu.txt
# E2E 的基线（允许 skip 恒为 0）
src/cpp/src/extension/tests/skip_baseline_e2e.txt
```

门禁脚本的三处易错点：`/N` 后缀（参数化用例如 `Case/0`）必须在 `fnmatch` 之前剥除，否则基线与实际对不上；比较是严格相等，少一个 skip 也算失败（防止测试被改成不 skip 而掩盖退化）；未登记 suite 出现任何 skip 直接 exit 1，防止新文件静默带进 skip。

基线在迁移前由原始测试树产出，Gate 4 引用的 `skip_baseline_e2e.txt` 必须由此生成：

```bash
# 在每个批次（4.2a/4.2b/4.2c/4.2d）迁移【之前】，先在原始（未迁移）测试树上抓基线
./tests_genai_extension --gtest_output=xml:ext.xml
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output ext.xml --update --baseline src/cpp/src/extension/tests/skip_baseline_cpu.txt
# GPU runner 上同一份代码再跑一次，产出 skip_baseline_gpu.txt（--update 同上）
# 合成 E2E 的允许 skip 恒为 0，直接生成空基线（后续 Gate 4 只做严格相等比较）
./tests_genai_extension --gtest_filter="*FlashVsrPipelineE2E*" --gtest_output=xml:e2e.xml
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output e2e.xml --update --baseline src/cpp/src/extension/tests/skip_baseline_e2e.txt
git add src/cpp/src/extension/tests/skip_baseline_*.txt   # 【入库】，随迁移 PR 一起提交
```

- **规则 1**：基线在每个批次迁移之前捕获并入库；迁移后不得再用 `--update` 重写（任何重写都需单独 PR 说明原因）。
- **规则 2**：CI 只读基线，不生成基线。
- **规则 3**：A3 要求实际 skip 与基线严格相等；A4 要求 E2E skip 为 0。

#### Gate 4

四条命令按顺序执行，前一条失败时后一条的结论不成立（`ext.xml` / `e2e.xml` 都来自上一次运行）。

```bash
# 1. 单测全绿
./tests_genai_extension --gtest_filter="-*FlashVsrPipelineE2E*" --gtest_output=xml:ext.xml; echo $?
# 2. skip 门禁（必须用第 1 条写出的 ext.xml）
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output ext.xml --baseline src/cpp/src/extension/tests/skip_baseline_cpu.txt; echo $?
# 3. E2E 全绿且 skip==0
./tests_genai_extension --gtest_filter="*FlashVsrPipelineE2E*" --gtest_output=xml:e2e.xml; echo $?
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output e2e.xml --baseline src/cpp/src/extension/tests/skip_baseline_e2e.txt; echo $?
# 4. 无外部 harness 路径泄漏
grep -rn "ovmx_modeling_harness\|FLASHVSR_HARNESS_DATA_DIR" src/cpp/src/extension | wc -l   # 必须 0
```

第 1、2 条必须共用同一次运行产出的 `ext.xml`：skip 基线只对"这一轮实际跑了哪些 filter"有意义，拿旧 XML 比对新代码会漏掉新增 skip。第 3 条同理，`e2e.xml` 只来自 E2E filter 的那次运行。第 4 条 grep 覆盖 `src/cpp/src/extension` 全目录，任一命中都说明迁移时把外部 harness 路径带进了源码。

**Gate 4 通过条件**：

1. 第 1 条单测命令退出码为 0（`-*FlashVsrPipelineE2E*` 排除 E2E 后全绿）。
2. 第 2 条 skip 门禁退出码为 0，且 `skip_baseline_cpu.txt` 与迁移前基线严格相等。
3. 第 3 条 E2E 命令与其 skip 门禁均退出码为 0，`skip_baseline_e2e.txt` 为空基线即 skip==0。
4. 第 4 条 `grep ... | wc -l` 输出为 0，无 `ovmx_modeling_harness` / `FLASHVSR_HARNESS_DATA_DIR` 泄漏。

四项全满足方可进入 Phase 5；任一不满足即在本阶段内修复，不带入下一阶段。
### Phase 5 — 门禁与 CI（2 天）

**前置**：Gate 4 通过。

#### 5.1 check_architecture.py 迁移与收窄（D12）

只迁 `check_architecture.py` 与它的依赖 `literal_gate_common.py`。原脚本 `import literal_gate_common`（`scripts/check_architecture.py:65`），只拷主脚本会直接 `ImportError`。另外 20 条规则硬编码 `REPO_ROOT/src/cpp/src/...` 与 `thirdparty/openvino.genai/...`，只改 `SCAN_ROOT` 会让全部规则静默失效 —— 必须逐条重定根。

```bash
mkdir -p src/cpp/src/extension/scripts
cp /home/wanglei/code/openvino.pipeline.mx/scripts/check_architecture.py \
   /home/wanglei/code/openvino.pipeline.mx/scripts/literal_gate_common.py \
   src/cpp/src/extension/scripts/
```

**规则 keep / drop 表（逐 ID，不得含糊）**：

| 规则 ID | 处置 | 改法 |
|---|---|---|
| 2, 3 | **保留** | `REPO_ROOT` → `EXT_ROOT`（= `extension/`） |
| 6 | **保留，判据不变** | 判据是 `ENGINE_MODELING_RE`（`:801-804`）= `r'^\s*#\s*include\s+"(modeling/[^"]+)"'`，管 `engine↛modeling`，与 facade 无关。扫描根改为 `EXT_ROOT/src/engine`，保留 `ENGINE_MODELING_BRIDGE_ALLOWLIST`（`:810-813`）的判定逻辑。`engine/backend/` 确实迁入（4 个 `.cpp`：`backend_factory` / `ir_backend` / `modeling_backend` / `transformer_config` + 对应头），只有 `modeling_provider_bridge.cpp` 排除、由 `modeling_provider_bridge_stub.cpp` 顶替 ⇒ backend 目录落 4 个真实现 + 1 个 stub。allowlist 退化为空的原因：唯一 include `modeling/` 头的 TU 就是被排除的 `modeling_provider_bridge.cpp`，它不在树内 ⇒ 该项永不命中 ⇒ 规则等价于「engine 任何文件都不得 include `modeling/`」，与 D2 边界一致 |
| 7, 8 | **保留，判据按「extension 自己的 facade 层」重写**（见 5.1-A） | 原判据 `MODULES_FACADE_INCLUDE_RE`（`:140-142`）= `r'^\s*#\s*include\s+["<]((?:pipeline/)?facade/[^">]+)[">]'`、`MODELING_FORBIDDEN_INCLUDE_RE`（`:151-154`）= `r'^\s*#\s*include\s+["<]((?:pipeline/)?facade/[^">]+\|(?:pipeline/)?modules/[^">]+)[">]'`，靠前缀巧合避开 upstream 头，且**漏判** `openvino/genai/pipeline/facade/…`。必须换成 5.1-A 的正则并附自测 |
| 11, 12 | **保留** | 重定根。规则 11 的 `PUBLIC_HEADER_INTERNAL_INCLUDE_RE`（`:814-817`）与 7/8 同构（`(?:engine\|facade\|schema\|registry\|utils)/…`）。公共头目录变为 `EXT_ROOT/include/openvino/genai/pipeline/**`，**须与 7/8 共用同一份 allowlist 常量**，否则 `port_type_check` 的合法上游 include 会被规则 11 从另一侧误杀 |
| 17, 19 | **保留** | 重定根。规则 19 扫描 `("modules", "facade")` 两层里对 `engine/backend/modeling_provider_bridge.hpp` 的 include。该头在 D2 树里只被 `engine/registry/provider_module_cache.cpp:32` 与自己引用，两个扫描层内引用数为 0 ⇒ 断言恒空（`min_scanned=0`）。保留它是为守住「未来有人从 modules/facade include bridge 头」这条边界，不要删 |
| 9 | **保留，改显式清单口径** | §4.3/B.7 已禁止 GLOB，测试源是 `EXT_TEST_SOURCES` 的 14 个显式列名。判据改为：**每个改动的 `.cpp` 必须落在业务源 `manifest.txt`，或落在 `EXT_TEST_SOURCES` 的显式名里**，命中其一即过。实现：把 `check_cpp_sources_registered_in_cmake()`（`:1011-1040`）的 `collect_registered_cpp_sources(cmake_root)` 换成两路并集 —— `file(STRINGS manifest.txt)`（§3.5 的唯一权威）与 `EXT_TEST_SOURCES`；`candidate_sources` 的域收窄为 `EXT_ROOT/src/**` + `EXT_ROOT/tests/**`。删除的唯一候选理由是「CMake 配置期 `FATAL_ERROR` 已强制 `manifest.txt` 与磁盘 `.cpp` 集合一致」，但它覆盖不到「测试文件改名后漏更新 `EXT_TEST_SOURCES`」⇒ 取「保留 + 两路并集」 |
| 1, 4, 5, 10, 13–16, 18, 20 | **删除** | 针对 samples / python / backend_genai_pkg，本次不迁 |
| **新增 R-E1** | 新增 | `extension/include/**` 只允许 `#include` `openvino/**` 与 std 头 |
| **新增 R-E2** | 新增 | extension 的 CMake 不得出现 `runtime_extension`、`openvino::runtime::dev` |
| **新增 R-E3** | 新增 | extension 内不得存在附录 C 的 16 个 shadow 头**同名文件**（按**相对路径**匹配，不按 basename） |
| **新增 R-E4** | 新增 | extension 源文件 include host 时只允许 `openvino/genai/**` 公共头（禁止 `#include "src/..."` 类内部头） |

**验证（脚本自带 `--self-test`，见原脚本 `:43`）**：
```bash
python3 src/cpp/src/extension/scripts/check_architecture.py --self-test; echo $?   # 0
python3 src/cpp/src/extension/scripts/check_architecture.py; echo $?              # 0
```

##### 5.1-A 上游 include 与 facade 禁令的精确边界

§3.2 的身份裁决要求 `engine/utils/port_type_check.cpp` `#include "openvino/genai/llm_pipeline.hpp"`（取上游 `ov::genai::StreamerVariant` 的 typeid 身份）。该头确实声明了 facade 类：`src/cpp/include/openvino/genai/llm_pipeline.hpp:118` = `class OPENVINO_GENAI_EXPORTS LLMPipeline {`。engine 层 TU 因此「依赖了一个声明 facade 类的头」，但这**不是**违规 —— 规则 6/7/8 的判据是 **include 路径字符串**，不是「目标头里有没有 facade 类」，也不是按目录做传递闭包：

| 规则 | 判据符号 | file:line | 对 `openvino/genai/llm_pipeline.hpp` |
|---|---|---|---|
| 6 | `ENGINE_MODELING_RE` = `^\s*#\s*include\s+"(modeling/[^"]+)"` | `scripts/check_architecture.py:801-804` | 不命中 |
| 7 | `MODULES_FACADE_INCLUDE_RE` = `^\s*#\s*include\s+["<]((?:pipeline/)?facade/[^">]+)[">]` | `:140-142` | 不命中 |
| 8 | `MODELING_FORBIDDEN_INCLUDE_RE` = `^\s*#\s*include\s+["<]((?:pipeline/)?facade/[^">]+\|(?:pipeline/)?modules/[^">]+)[">]` | `:151-154` | 不命中 |

（复核方法：把三条正则原文拷进 `python3 -c`，对 `'#include "openvino/genai/llm_pipeline.hpp"\n'` 与 `'#include "facade/pipeline.hpp"\n'` 各跑一次 `search()`；结果 upstream `False/False/False`，裸 `facade/` `False(r6)/True(r7)/True(r8)`。与「engine 内实际 facade include 数为 0」互证：`grep -rnE '^\s*#\s*include\s+["<](pipeline/)?facade/' src/cpp/src/engine | wc -l` == **0**。）

**迁移后的脚本必须写死下面这条语义**（不能依赖上面的前缀巧合，否则未来有人把规则改成「按目录判目标头」时会立刻误杀该用法）：

> **facade 禁令的适用范围 = extension 自己的 facade 实现层**，即 `"facade/…"`（A2 之前的内部写法）与 `"openvino/genai/pipeline/facade/…"`（A2/B5 之后的公共写法）**这两种 extension 自有的头路径**；**不包括** upstream 公共头 `openvino/genai/*.hpp`（如 `llm_pipeline.hpp` / `generation_config.hpp` / `streamer_base.hpp`）—— 即使它们声明了 facade 类。

**替换正则（`EXT_OWN_FACADE_INCLUDE_RE` 一个常量，规则 7/8/11 共用；allowlist 是它的补集，不另建常量以免两处漂移）**：

```python
# 唯一判定「extension 自己的 facade 层」的正则。三种写法都命中，upstream 公共头不命中。
#   DENY  : "facade/x.hpp"                          (A2 之前的内部实现层写法)
#           "pipeline/facade/x.hpp"                 (A2 之前的带 pipeline/ 前缀写法，原脚本已覆盖，勿丢)
#           "openvino/genai/pipeline/facade/x.hpp"  (A2/B5 之后的公共头写法)
#   ALLOW : "openvino/genai/llm_pipeline.hpp", "openvino/genai/generation_config.hpp" 等
#           upstream 公共头（身份裁决要求的 include；声明了 facade 类，但不属本 extension 的 facade 层）
EXT_OWN_FACADE_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+["<]((?:openvino/genai/)?(?:pipeline/)?facade/[^">]+)[">]',
    re.MULTILINE,
)
```

> **注意**：原脚本的 `(?:pipeline/)?facade/` **不能照抄**。它在 extension 里会把公共头
> `openvino/genai/pipeline/facade/pipeline.hpp` **漏掉**（前缀对不上），而 A2/B5 之后这正是 facade 层的公共写法。
> 上面的升级版把**三种**写法（裸 `facade/`、`pipeline/facade/`、`openvino/genai/pipeline/facade/`）全部覆盖，
> 同时**依然不匹配** `openvino/genai/llm_pipeline.hpp`（第 3 段是 `genai`，不是 `pipeline`/`facade`）。
> **实测对照**（同一夹具集，NEW = 本正则，R7/R8 = 原脚本 `:140-142` / `:151-154`）：
>
> | include 字符串 | NEW | R7/R8 原判据 |
> |---|---|---|
> | `"openvino/genai/llm_pipeline.hpp"` | **False** | False |
> | `<openvino/genai/llm_pipeline.hpp>` | **False** | False |
> | `"openvino/genai/chat_history.hpp"` | **False** | False |
> | `"openvino/genai/pipeline/engine/core/module_base.hpp"` | **False** | False |
> | `"facade/pipeline.hpp"` / `<facade/pipeline.hpp>` | **True** | True |
> | `"pipeline/facade/pipeline.hpp"` | **True** | True |
> | `"openvino/genai/pipeline/facade/pipeline.hpp"` | **True** | **False（原判据漏判）** |

**allowlist / denylist 一览（脚本的最终判据）**：

| 类别 | 判定 | 用于 |
|---|---|---|
| **DENY**（engine / modules / modeling 层不得 include） | `(?:openvino/genai/)?(?:pipeline/)?facade/…`（**即 `EXT_OWN_FACADE_INCLUDE_RE` 本身**） | 规则 7、8 的新判据；规则 11、R-E4 同用 |
| **ALLOW**（upstream 公共头，任何层都可 include） | `openvino/genai/…` **且不匹配上一条**（含 `openvino/genai/llm_pipeline.hpp`、`openvino/genai/generation_config.hpp`、`openvino/genai/streamer_base.hpp`、`openvino/genai/pipeline/engine/…`） | 规则 6/7/8/11 一律放行；R-E4 也以此为白名单 |
| **DENY**（extension 内部头，只允许同层/下层用） | 裸相对路径 `engine/…` `modules/…` `modeling/…` `utils/…`、`facade/…` | 规则 7/8/11 的原有语义（`facade/…` 已含在第一行） |

**为每条规则各写 positive/negative 自测（并入 `--self-test`；原脚本 `run_self_tests()` 只覆盖规则 13–18 与 20，未覆盖 6/7/8/11，见 `:1154` 起）**：

| 自测 ID | 夹具 | 判据 | 期望 |
|---|---|---|---|
| S6-P | `engine/ok.cpp` = `#include "openvino/genai/llm_pipeline.hpp"` | 规则 6 | **PASS**（不报错） |
| S6-N | 同上 + `#include "modeling/tensor.hpp"` | 规则 6 | **FAIL**（报 `engine↛modeling`） |
| S7-P | `modules/ok.cpp` = `#include "openvino/genai/llm_pipeline.hpp"` | 规则 7 | **PASS** |
| S7-N | `modules/bad.cpp` = `#include "facade/pipeline.hpp"` | 规则 7 | **FAIL** |
| S8-P | `modeling/ok.cpp` = `#include "openvino/genai/llm_pipeline.hpp"` | 规则 8 | **PASS** |
| S8-N | `modeling/bad.cpp` = `#include "openvino/genai/pipeline/facade/pipeline.hpp"` | 规则 8 | **FAIL**（公共写法在 modeling 层仍违规：modeling 不得回指 facade 实现层） |
| S11-P | `extension/include/openvino/genai/pipeline/engine/x.hpp` = `#include "openvino/genai/llm_pipeline.hpp"` | 规则 11 | **PASS** |
| S11-N | 同上 + `#include "facade/pipeline.hpp"` | 规则 11 | **FAIL** |

##### 5.1-B `port_type_check.cpp` 专用门禁

除合成夹具外，必须有一条针对真实文件的 gate（Phase 3 落盘后即可跑，不必等全量构建）：

```bash
EXT=src/cpp/src/extension
# (1) 上游 include 存在且只有一处
grep -c '^#include "openvino/genai/llm_pipeline.hpp"$' $EXT/src/engine/utils/port_type_check.cpp   # == 1
# (2) 保持上游类型身份：不得出现 extension 自己的 StreamerVariant
grep -c 'ov::genai::pipeline::StreamerVariant' $EXT/src/engine/utils/port_type_check.cpp            # == 0
# (3) 方向红线：engine 层不得 include extension 自己的 facade 层（两种写法都不得出现）
grep -rnE '^\s*#\s*include\s+["<]((openvino/genai/pipeline/)?facade/)' $EXT/src/engine | wc -l      # == 0
# (4) 脚本自身对该文件必须 PASS（与 (3) 同源的机器判定）
python3 $EXT/scripts/check_architecture.py; echo $?                                                # == 0
# (5) `ov::genai::StreamerVariant` 的身份（唯一可执行判据）：
#     与真上游头同 TU 编译 + static_assert 断言三元素逐项相同
printf '%s\n' \
 '#include "openvino/genai/llm_pipeline.hpp"' \
 '#include "engine/utils/genai_streamer_types.hpp"' \
 'static_assert(std::is_same<ov::genai::StreamerVariant,' \
 '  std::variant<std::function<ov::genai::StreamingStatus(std::string)>,' \
 '               std::shared_ptr<ov::genai::StreamerBase>, std::monostate>>::value, "identity");' \
 'int main() { return 0; }' > /tmp/streamer_id.cpp
g++ -std=c++17 -fsyntax-only -I$EXT/src -I<openvino>/include -I<genai>/include /tmp/streamer_id.cpp; echo $?   # 0
#     负例：把上游定义整块搬进本头 → exit 1（`AudioStreamerVariant` 在 :172 找不到）
```

> **与 §3.2 身份裁决的对齐**：`port_type_check.cpp` 里 `:71`/`:83` 是 `ov::genai::pipeline::{Audio,Video}StreamerVariant`（extension 自有类型），`:73` 保持 `ov::genai::StreamerVariant`（上游身份）—— 这正是 `(1)`+`(2)` 两条 grep 的语义：**允许 include 上游头，禁止把上游类型替换成 extension 同名类型**。门禁 `(3)` 保证「拿到上游类型身份」没有顺带把 extension facade 拉进 engine 层。

##### 5.1-C 白名单是 `openvino/genai/` 减去 `pipeline/facade/`，不是 `openvino/genai/**`

把规则 7/8/11 的白名单写成 `openvino/genai/**` 整体放行，会**同时**放行 `openvino/genai/pipeline/facade/…` 与 `openvino/genai/pipeline/engine/…`（B0 复制进 `$EXT/include/openvino/genai/pipeline/` 的公共头）。两者同在 `openvino/genai/` 下，脚本**靠第 3 段路径成分区分**，不靠前缀：

| 路径 | 语义 | engine 层可否 include | 判定依据（`PurePosixPath(inc).parts`） |
|---|---|---|---|
| `openvino/genai/llm_pipeline.hpp` | upstream genai 公共头（**不在** `pipeline/` 子树下） | **可以**（身份裁决要求） | `parts[:2] == ("openvino","genai")` 且 `parts[2] != "pipeline"` |
| `openvino/genai/pipeline/engine/…` | **本 extension** 的公共 engine 头（B0 复制品） | **可以**（engine 本层公共面） | `parts[:4] == ("openvino","genai","pipeline","engine")` |
| `openvino/genai/pipeline/facade/…` | **本 extension** 的公共 facade 头 | **不可以**（engine↛facade） | `parts[:4] == (…,"pipeline","facade")` |
| `openvino/genai/pipeline/{utils,modules,backend,kvcache}/…` | 目标树**不存在**（§3.2 红线 2） | **不可以** | 规则 R-E4 / 红线 grep 断言 |

> **结论（写进 `extension/AGENTS.md`）**：规则 7/8/11 的白名单是「**`openvino/genai/` 下、但不在 `openvino/genai/pipeline/facade/` 下**的公共头」，用一条 `EXT_OWN_FACADE_INCLUDE_RE` 表达，而非 `openvino/genai/**` 通配。`openvino/genai/pipeline/engine/…` 从 engine 层与 modules 层 include 均允许（modules 本来就依赖 engine 公共面）；`openvino/genai/pipeline/facade/…` 在 engine/modules/modeling 三层**一律禁止**。
>
> **实现细节**：用 `pathlib.PurePosixPath(inc).parts` 做成分判定比正则更不易漂；`parts[:4] == ("openvino","genai","pipeline","facade")` 或裸 `parts[0] == "facade"` 即 DENY；`parts[:4] == ("openvino","genai","pipeline","engine")` 与 `parts[:2] == ("openvino","genai") and parts[2] != "pipeline"` 均 ALLOW。正则与成分两种写法**择一**（语义等价，已用同一夹具集交叉验证），但 `--self-test` 必须覆盖上表 4 行 + `"facade/pipeline.hpp"` / `"pipeline/facade/pipeline.hpp"` 两种旧写法（共 ≥12 例）。

##### 5.1-D `check_genai_types_sync.py` 不迁（D12）

该脚本只比对 4 个文件（`:24-27`）：submodule 的 `llm_pipeline.hpp` / `visual_language/pipeline.hpp`（UPSTREAM）、`src/cpp/compat/include/openvino/genai/llm_pipeline.hpp`（SHADOW）、`src/cpp/include/pipeline/facade/genai_llm_pipeline_decl.hpp`（SHADOW-DECL）；断言全部是 `normalize_ws(strip_comments(...))` 后的子串包含。**不迁的理由**：它校验的 shadow 头与 facade decl 都在 D2 排除集里，目标树没有这两个文件 ⇒ 脚本必然 `MISSING` 失败；`--allow-missing-upstream` 的实例化（`thirdparty/` 不存在）在 `:283-286` 直接 `return`，对 extension 的检查面是空集。它也**完全不看** `genai_streamer_types.hpp`（`grep -c genai_streamer_types scripts/check_genai_types_sync.py` = 0）。

**承担同一职责的是 5.1-B 的 `(5)` static_assert 门禁**，不是迁脚本。同时把 `genai_streamer_types.hpp` 的过时注释改掉，防止它继续声称自己被一个不看它的脚本校验：

```bash
EXT=src/cpp/src/extension
grep -c 'check_genai_types_sync' $EXT/src/engine/utils/genai_streamer_types.hpp   # == 0
grep -c 'llm_pipeline.hpp:27' $EXT/src/engine/utils/genai_streamer_types.hpp      # == 1（注释里写明等价断言的上游出处）
```

> `:24-26`（"The sync is verified by scripts/check_genai_types_sync.py"）与 `:57-58` 两行 SYNC RULE 改写为："`StreamerVariant` must stay element-for-element identical to `openvino/genai/llm_pipeline.hpp:27`; verified by the extension gate 5.1-B (5)"。**不要**改成"rerun check_genai_types_sync.py"。

#### 5.1b `check_module_registry.py` 规格

`src/cpp/src/extension/scripts/check_module_registry.py` 必须定义：

| 规格项 | 定义 |
|---|---|
| 扫描根 | `extension/src`（排除 `tests/`） |
| 两种宏形态 | `PIPELINE_REGISTER_MODULE("X", Y)` 与 `PIPELINE_REGISTER_MODULE_SAME(Y)` |
| 注释剥离 | 先剥离 `//` 与 `/* */` 再匹配 |
| 多行调用 | 需跨行匹配 |
| 排除宏定义本体 | `engine/registry/module_factory.hpp` 里的 `#define` 不算注册 |
| `--extra FILE` | Gate 5 负向测试用：把额外文件并入扫描集 |
| **段二适配** | 段二改为 `register_builtin_modules()` 显式注册后，宏 grep 会得到 0 个 → 脚本必须**改为解析 `register_builtin_modules()` 的函数体**；且段二**删除**宏注册，否则同一模块注册两次 |

#### 5.2 模块注册表白名单门禁（D13）

`src/cpp/src/extension/scripts/check_module_registry.py`：
```python
#!/usr/bin/env python3
"""Assert the set of PIPELINE_REGISTER_MODULE-registered classes == allowlist."""
ALLOWLIST = {
    "DenoiserLoopModule", "VAEDecoderModule", "VideoPreprocessModule",
    "LoopModule", "ParameterModule", "ResultModule",
}
# 1) grep -rhoP 'PIPELINE_REGISTER_MODULE\(\s*"\K[^"]+' extension/src/modules
# 2) grep -rhoP 'PIPELINE_REGISTER_MODULE_SAME\(\s*\K\w+'   (无引号形式)
# 3) 比较集合；多出或缺失 -> exit 1 并打印 diff
```
> 两种形态必须同时匹配（见 pipeline.mx `AGENTS.md` 的模块注册说明）。六项白名单即 D13 的闭集，任何新增模块都要同时改白名单与脚本，否则门禁失败。

#### 5.3 CI Workflow A：CPU-only（D7）

三条硬约束：必须有 OpenVINO 的 checkout（否则 `ENABLE_OV_EXTENSION=ON` 无从链接）；`OpenVINODeveloperPackage_DIR` 必须是 `.../developer_package/cmake` 并配 `--install --component developer_package`（漏这一步 genai 配置期就找不到包）；runner 只用 hosted `ubuntu-24.04`/`windows-2022`（`aks-*` 标签只存在于 openvinotoolkit 组织内）。OpenVINO 构建单独成 job + artifact，避免每个测试 job 在 8 核 Windows 上重复全量构建而超时。

```yaml
name: Extension Tests (CPU)
on:
  pull_request:
    paths: ['src/cpp/src/extension/**', '.github/workflows/extension_tests_cpu.yml', 'thirdparty/**']
  workflow_dispatch:

env:
  OV_REPO: ${{ github.repository_owner }}/openvino      # 或写死 fork_ov 的完整 slug
  OV_REF: extension_path_ov_rt

jobs:
  build-openvino:
    # 单独 job + artifact 缓存，避免每个测试 job 重复构建
    strategy:
      fail-fast: false
      matrix:
        include:
          - { os: ubuntu-24.04,  arch: linux }
          - { os: windows-2022,  arch: win }
    runs-on: ${{ matrix.os }}          # hosted runner（D7），不是 aks-*
    steps:
      - uses: actions/checkout@v4
        with:
          repository: ${{ env.OV_REPO }}
          ref: ${{ env.OV_REF }}
          submodules: recursive
      - name: Configure & build OpenVINO
        run: |
          cmake -B ov_build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=OFF -DENABLE_OV_EXTENSION=ON \
                -DCMAKE_INSTALL_PREFIX=${{ github.workspace }}/ov_install
          cmake --build ov_build --parallel
          cmake --install ov_build
          cmake --install ov_build --component developer_package     # ← genai 依赖
      - uses: actions/upload-artifact@v4
        with: { name: ov_install_${{ matrix.arch }}, path: ov_install }

  test-extension:
    needs: build-openvino
    strategy:
      fail-fast: false
      matrix:
        include:
          - { os: ubuntu-24.04,  arch: linux }
          - { os: windows-2022,  arch: win }
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
        with: { submodules: recursive }        # yaml-cpp + test_models
      - uses: actions/download-artifact@v4
        with: { name: ov_install_${{ matrix.arch }}, path: ov_install }
      - name: Configure & build genai extension
        run: |
          cmake -B genai_build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON -DENABLE_OV_EXTENSION=ON \
                -DOpenVINODeveloperPackage_DIR=${{ github.workspace }}/ov_install/developer_package/cmake
          cmake --build genai_build --parallel
      - name: Gates
        run: |
          python3 src/cpp/src/extension/scripts/check_architecture.py
          python3 src/cpp/src/extension/scripts/check_module_registry.py
      - name: Tests
        shell: bash
        run: |
          BIN=$(find genai_build -name 'tests_genai_extension*' -type f | head -1)
          "$BIN" --gtest_output=xml:ext.xml
          python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
            --gtest-output ext.xml --baseline src/cpp/src/extension/tests/skip_baseline_cpu.txt
```

#### 5.4 CI Workflow B：Intel GPU（D7）

**GPU workflow 非 required check，不得阻塞 PR**。`continue-on-error: true` 解决不了「job 排队等不到 runner」（它只让失败不阻塞，pending 依旧挂着），正确做法是 `workflow_dispatch` + 标签触发。自托管 runner 跑 fork PR 有安全风险，因此必须限制触发条件。

```yaml
name: Extension Tests (Intel GPU)
on:
  workflow_dispatch:                     # runner 未就绪时的唯一入口
  pull_request:
    types: [labeled]                     # 仅当打上 run-gpu 标签（防止 fork PR 滥用自托管 runner）
    paths: ['src/cpp/src/extension/**']

jobs:
  gpu-tests:
    if: github.event_name == 'workflow_dispatch' || contains(github.event.pull_request.labels.*.name, 'run-gpu')
    runs-on:
      group: Intel-GPU
      labels: [self-hosted, igpu, Linux]
    steps:
      - uses: actions/checkout@v4
        with: { submodules: recursive }
      - name: Build & run
        run: |
          cmake -B ov_build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=OFF -DENABLE_OV_EXTENSION=ON \
                -DCMAKE_INSTALL_PREFIX=${{ github.workspace }}/ov_install
          cmake --build ov_build --parallel && cmake --install ov_build
          cmake --install ov_build --component developer_package
          cmake -B genai_build -DENABLE_TESTS=ON -DENABLE_OV_EXTENSION=ON \
                -DOpenVINODeveloperPackage_DIR=${{ github.workspace }}/ov_install/developer_package/cmake
          cmake --build genai_build --parallel
          $(find genai_build -name 'tests_genai_extension*' -type f | head -1) \
            --gtest_filter="*FlashVsr*" --gtest_output=xml:gpu.xml
          python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
            --gtest-output gpu.xml --baseline src/cpp/src/extension/tests/skip_baseline_gpu.txt
```

#### 5.5 fork_ov 侧 CI 回归保护（Phase 1 的守卫）

- 在 `.github/workflows/job_cxx_unit_tests.yml:98` 的 gtest filter 中确认 `*BlockSparse*` / `*DraftBlockMask*` 已被包含（默认包含，无需改动）。
- 新增独立 workflow `extension_build_ov.yml`（`workflow_dispatch` 触发），跑 `ENABLE_OV_EXTENSION=ON` 的构建 + `ov_core_unit_tests`，防止 extension 代码在 fork_ov 侧腐烂。放在现有 `linux.yml` 的 matrix 之外，不加入 PR 门禁。

#### 5.6 D19 专属门禁（host 内部 probe）

D19 把 `pipeline.yaml` 转向完全放进 `libopenvino_genai` 的 `.cpp` 层（`LLMPipeline` ctor body 内、`utils::read_model()` 之前），代价是这条路径对公共头零可见。三条可执行检查把它钉住：

```bash
BASE=<extension_path_genai 的分叉点>
# (1) 公共头零改动：D19 的实现不得触碰任何公共头
git diff --stat $BASE -- src/cpp/include/ | wc -l            # == 0

# (2) probe 只在 .cpp 层：公共头里不得出现 pipeline.yaml，且 llm/ 下必须有人探测它
grep -rn 'pipeline\.yaml' src/cpp/include/ | wc -l           # == 0
grep -rln 'pipeline\.yaml' src/cpp/src/llm/ | wc -l          # >= 1（Phase 6 落地后）

# (3) host 不链接 extension：运行时 dlopen，链接期必须无 extension 依赖
ldd "$(find build -name 'libopenvino_genai.so' | head -1)" | grep -c genai_extension   # == 0
```

> 三条各自守住一个具体的退化：`(1)` 挡住「顺手在 `llm_pipeline.hpp` 加构造参数」的冲动（那会破坏 D19 的零公共 API 约束）；`(2)` 挡住把探测逻辑泄漏进公共头（泄漏后头文件消费者也要装 extension）；`(3)` 挡住用 `target_link_libraries` 图省事（会产生 host→extension 的硬依赖，extension 缺失时 host 直接起不来，且与 D3 的最小接口深度相悖）。`(2)` 的第二条在 Phase 6 之前为 0 是正常的，Phase 6 合并后必须转正。

---

#### Gate 5

```bash
# 本地模拟
python3 src/cpp/src/extension/scripts/check_architecture.py ; echo $?        # 0
python3 src/cpp/src/extension/scripts/check_module_registry.py ; echo $?     # 0
# 负向测试（必须失败）
echo 'PIPELINE_REGISTER_MODULE("Bogus", BogusModule)' >> /tmp/probe.cpp \
  && python3 src/cpp/src/extension/scripts/check_module_registry.py --extra /tmp/probe.cpp ; echo $?   # != 0
# CI
gh workflow run extension_tests_cpu.yml && gh run watch                      # 绿
```

**Gate 5 通过条件**（全部为二值项）：

- `check_architecture.py --self-test` 退出码 0，且 `--self-test` 覆盖 S6/S7/S8/S11 各 P/N 两组（共 8 例）+ 5.1-C 的 ≥12 例路径成分夹具。
- `check_architecture.py` 在真实树退出码 0；5.1-B 的 `(1)`–`(5)` 五条断言全部命中注释里的期望值。
- `check_module_registry.py` 正向退出码 0（集合严格等于 D13 的 6 项白名单）。
- **负向测试必须失败**：`--extra /tmp/probe.cpp` 注入 `PIPELINE_REGISTER_MODULE("Bogus", BogusModule)` 后退出码非 0。
- Workflow A 在 `ubuntu-24.04` 与 `windows-2022` 上**均绿**（含 Gates step 的两次脚本调用）。
- Workflow B 可手工触发成功；其非 required check 状态在分支保护里确认（不阻塞 PR）。
- `extension_build_ov.yml` 在 fork_ov 侧手工触发一次成功，`ov_core_unit_tests` 绿。
- 5.6 三条：`git diff --stat $BASE -- src/cpp/include/` 空；`pipeline.yaml` 在 `src/cpp/include/` 命中 0、在 `src/cpp/src/llm/` 命中 ≥1（Phase 6 后）；`ldd libopenvino_genai.so | grep -c genai_extension` == 0。
<!-- Copyright (C) 2026 Intel Corporation -->

### Phase 6 — 独立 SHARED 库 + SPI（D4 段二，5 天）

**目标**：把段一里**并进 `openvino_genai_obj`** 的 extension 源切换成**独立 `SHARED` 库 + C 握手 SPI**，并在 host 侧加一个**完全内部**的转向：模型目录里有 `pipeline.yaml` 时，`ov::genai::LLMPipeline(...)` 构造出来的是 extension 的实现，而不走 `utils::read_model()`。

**三条硬约束（D19 / D20 / D21，本 Phase 任一时刻都不得违反）**：

| 约束 | 具体形态 |
|---|---|
| **零公共 API 增量（D19）** | `src/cpp/include/openvino/genai/**` **一行不改**；无新的公共自由函数、无对外 `ExtensionManager` 类型、无新增公共构造重载。切换只在 `.cpp` 层。 |
| **入口是既有 ctor（D20）** | 用户仍写 `ov::genai::LLMPipeline(model_dir, "CPU")`，路由测试也从这里进。 |
| **闭包基准是 `ov::genai::pipeline::*`（D21）** | 外加 `ov::genai::modeling::*`。`ov::genai::StreamerVariant` **不在**基准内（它在 `ov::genai` 顶层，由 host 已导出的上游 typeinfo 提供）。 |

**前置**：段一全绿（Gate 3 / 4 / 5 全部通过，且段一形态的 `tests_genai_extension` 已跑通）。每一步都必须能**回退到段一形态**（只改 CMake + 新增文件，不改既有断言）——这是 D4「段二不得回退段一」的可执行含义。

**树里新增/修改的全貌**：

| 路径 | 性质 | 说明 |
|---|---|---|
| `src/cpp/src/extension/include/openvino/genai/pipeline/spi/handshake.h` | 新 | C ABI 握手（6.1）；host 侧另有逐字节副本 `src/cpp/src/llm/extension_abi_contract.h` |
| `src/cpp/src/extension/include/openvino/genai/pipeline/visibility.hpp` | 新 | extension 自己的导出宏（6.3） |
| `src/cpp/src/extension/src/spi_entry.cpp` | 新 | C 入口实现（6.1） |
| `src/cpp/src/extension/src/registry/builtin_modules.cpp` | 新 | 显式注册（6.2） |
| `src/cpp/src/extension/CMakeLists.txt` | 改 | 段二唯一形态（6.3） |
| `src/cpp/src/llm/extension_pipeline_probe.{hpp,cpp}` | 新（**host 侧**） | probe + adapter 工厂（6.4） |
| `src/cpp/src/llm/extension_abi_contract.h` | 新（**host 侧**） | `spi/handshake.h` 的逐字节副本，probe 只 include 这一份（6.4.1） |
| `scripts/check_extension_abi_contract.py` | 新 | CI 里 diff 两份 ABI 头（6.4.2 门禁） |
| `src/cpp/src/llm/pipeline.cpp` | 改 | 两处 ctor body（`start_time` 之后、`is_npu_requested` 之前），并新增无条件 `#include "llm/extension_pipeline_probe.hpp"`（6.4.1） |
| `src/cpp/CMakeLists.txt` | 改 | 声明 `ENABLE_OV_EXTENSION` 派生宏与唯一指纹值 `OV_GENAI_BUILD_FINGERPRINT_VALUE`（6.4） |
| `tests/cpp/CMakeLists.txt` | 改 | 改：新增文件由 `:23` 的 `file(GLOB tests_src "*.cpp")` 自动纳入（`tests/cpp` 侧沿用 upstream 的 GLOB 约定，与本仓 `src/` 侧「禁止 GLOB」的规则不同）；本行只需补 `target_compile_definitions(${TEST_TARGET_NAME} PRIVATE OV_GENAI_ENABLE_EXTENSION_ROUTING)` |
| `tests/cpp/test_extension_routing.cpp` | 新（**host 侧**） | 路由测试（6.5） |

> 新增文件按 fork_genai 惯例带头 `// Copyright (C) 2023-2026 Intel Corporation` + `// SPDX-License-Identifier: Apache-2.0`（下文骨架从简，只写 Copyright 行）。

---

#### 6.1 C 握手网关（extension 侧）

握手是 SPI 的唯一契约面，必须**纯 C**：跨编译器、跨 `-fno-exceptions`、跨 MSVC/GCC 都成立，不经过任何 `std::` 类型。

`src/cpp/src/extension/include/openvino/genai/pipeline/spi/handshake.h`：

```c
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
/* 不得 include 任何 C++ 头，也不得出现在 C++ 命名空间里：它是 host 与 extension 之间唯一的 ABI 契约面。 */
#include <stddef.h>
#include <stdint.h>

#define OV_GENAI_EXTENSION_ABI_MAJOR 1
#define OV_GENAI_EXTENSION_ABI_MINOR 0

/* dlsym / GetProcAddress 用的入口符号名，双方只认这一个字符串。 */
#define OV_GENAI_EXTENSION_ENTRY_SYMBOL "ov_genai_query_extension"

#ifdef __cplusplus
extern "C" {
#endif

/* 由 extension 创建的管线对象；对 host 完全不透明。 */
typedef void* ov_genai_extension_pipeline_handle;

/* 入参一律走**平行数组**（keys/values/count），字符串 UTF-8 + NUL 结尾，
   生命周期只到本次调用返回（extension 必须自行拷贝要保留的内容）。 */
typedef ov_genai_extension_pipeline_handle (*ov_genai_extension_create_fn)(
    const char* const* keys, const char* const* values, size_t count, char** error_message);
typedef ov_genai_extension_pipeline_handle (*ov_genai_extension_generate_fn)(
    ov_genai_extension_pipeline_handle handle,
    const char* const* keys, const char* const* values, size_t count, char** error_message);

/* 销毁必须接受 NULL 且幂等；error_message 由本函数释放，避免跨 CRT 的 free。 */
typedef void (*ov_genai_extension_destroy_fn)(ov_genai_extension_pipeline_handle handle);
typedef void (*ov_genai_extension_free_error_fn)(char* error_message);

typedef struct ov_genai_extension_module_info {
    uint32_t struct_size;        /* = sizeof(...)，供未来扩容 */
    uint32_t abi_major;          /* 必须 == OV_GENAI_EXTENSION_ABI_MAJOR */
    uint32_t abi_minor;          /* host 要求 <= OV_GENAI_EXTENSION_ABI_MINOR */
    uint32_t reserved0;
    /* 编译期注入的构建指纹：版本号相同时也可能不兼容（编译器 ABI、debug/release CRT），
       所以版本号通过之后仍要逐字符比对。 */
    const char* sdk_build_fingerprint;
    ov_genai_extension_create_fn create_pipeline_factory;
    ov_genai_extension_generate_fn generate;
    ov_genai_extension_destroy_fn destroy;
    ov_genai_extension_free_error_fn free_error;
} ov_genai_extension_module_info;

typedef const ov_genai_extension_module_info* (*ov_genai_extension_query_fn)(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif
```

**入口实现** `src/cpp/src/extension/src/spi_entry.cpp`：
```cpp
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <openvino/genai/pipeline/spi/handshake.h>
#include <openvino/genai/pipeline/visibility.hpp>
#include "registry/builtin_modules.hpp"

namespace {
const ov_genai_extension_module_info& module_info() {
    static const ov_genai_extension_module_info info{
        sizeof(ov_genai_extension_module_info), OV_GENAI_EXTENSION_ABI_MAJOR, OV_GENAI_EXTENSION_ABI_MINOR, 0,
        sdk_build_fingerprint(), &create_pipeline_factory, &generate_impl, &destroy_impl, &free_error_impl,
    };
    return info;
}
}  // namespace

/* C 边界：不得抛异常 —— 异常穿过 dlopen 边界是未定义行为（GCC/MSVC 都是）。
   Windows 上必须显式导出；Linux 上由 extension.map 的 global: 兜底 —— 两处都要有。 */
extern "C" OV_GENAI_EXTENSION_API const ov_genai_extension_module_info* ov_genai_query_extension(void) {
    try {
        return &module_info();
    } catch (...) {
        return nullptr;   /* host 把 nullptr 视为「扩展内部自检失败」，按 ABI/handshake 不匹配报错 */
    }
}
```

要点（每条对应一个真实故障模式）：

- **返回 `nullptr` 而不是抛**：该函数由 host 在 `dlsym` 之后调用，异常逃出去即跨 DSO 边界未定义行为。`nullptr` 是唯一安全的失败信号；host 侧把它并入「ABI/handshake 不匹配」分支，抛带库路径的 `ov::Exception`（6.4.1 失败策略表），**不回退**到 `read_model`。
- **`sdk_build_fingerprint` 编译期注入**：由 6.3 的 `OV_GENAI_BUILD_FINGERPRINT="..."` 定义注入，实现里返回该宏**字面量**。
- **`free_error` 也在表里**：跨 CRT 的 `free` 是典型 Windows 崩溃点，谁分配谁释放。
- **`struct_size` 是前向兼容锚点**：加字段只增尾部，host 按它判断字段是否存在，不动 ABI 主版本号。

---

#### 6.2 显式模块注册

段二后 extension 是**独立 DSO**：静态初始化器（`PIPELINE_REGISTER_MODULE` 的匿名字典）要在 `.init_array` 跑起来才生效，在 `dlopen` + hidden visibility 下不可靠，还会被 `--gc-sections` 丢掉。因此改为**显式注册**。

```cpp
// src/cpp/src/extension/src/registry/builtin_modules.cpp —— Copyright (C) 2026 Intel Corporation
namespace ov::genai::pipeline::detail {

void register_builtin_modules() {
    static bool done = false;
    if (done) {
        return;   /* create_pipeline_factory 可能被多次调用；注册是幂等的 */
    }
    done = true;
    ModuleRegistry::instance().register_module(
        "DenoiserLoopModule", [] { return std::make_shared<DenoiserLoopModule>(); });
    /* ... 白名单其余条目，逐条显式列出（D13：注册表集合必须严格等于白名单） */
}

}  // namespace ov::genai::pipeline::detail
```

在 `create_pipeline_factory()` 的**最前面**显式调用 `register_builtin_modules()`——必须在解析 `pipeline.yaml` 之前，因为模块解析要查注册表。

- `PIPELINE_REGISTER_MODULE` 宏**保留定义**但不再使用，在 `doc/migration-notes.md` 标注 deprecated，并加 grep 门禁：
  ```bash
  grep -rn 'PIPELINE_REGISTER_MODULE' src/cpp/src/extension --include='*.cpp' | grep -v 'macro definition' | wc -l   # 必须 0
  ```
- 幂等标志用 `static bool`（单线程构造期），与 `ModuleRegistry::instance()` 生命周期一致。

---

#### 6.3 独立 target 切换

本 Phase 风险最高的一处。三条不可让步：

**① 绝对禁止链 `openvino_genai_obj`。** 该写法在 CMake ≥ 3.12 里合法，但会把**每个 host `.o` 复制进 extension**：`ModuleRegistry` 单例、静态表、`StreamerBase` 的 typeinfo 在 dlopen 边界两侧**各一份**，跨边界 `catch`/`dynamic_cast` 静默失效（不崩溃，是时对时错）；且**不携带** host 的传递链接依赖（`tokenizers`/`minja`/`gguflib`），链接直接失败。D8 已锁死。

**② 绝对不要定义 `openvino_genai_EXPORTS`。** MSVC 下 host 公共头用该宏把 `OPENVINO_GENAI_EXPORTS` 解析成 `__declspec(dllexport)`；extension 编到它就会**重复导出 host 全部符号**，与 `libopenvino_genai.dll` 导入库冲突。extension 只用 `OV_GENAI_EXTENSION_BUILDING` 一套 keying。

**③ 自己的 `OBJECT` 库，SHARED 与测试都从它构建。**

```cmake
# src/cpp/src/extension/CMakeLists.txt —— 段二版本（Copyright (C) 2026 Intel Corporation）
set(OV_GENAI_EXTENSION_SOURCES ...)   # 附录 A′ 的 manifest.txt（禁止逐条手写，禁止 GLOB）

# 1) extension 自己的 OBJECT 库：SHARED 与测试都从它构建
add_library(openvino_genai_extension_obj OBJECT ${OV_GENAI_EXTENSION_SOURCES})
set_target_properties(openvino_genai_extension_obj PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(openvino_genai_extension_obj PRIVATE
    OV_GENAI_EXTENSION_BUILDING           # 导出宏 keying（见 6.3a）
    OV_GENAI_BUILD_FINGERPRINT="${OV_GENAI_BUILD_FINGERPRINT_VALUE}")
# 注意：这里【不要】定义 openvino_genai_EXPORTS（见下方 ②）。
target_include_directories(openvino_genai_extension_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include
    $<TARGET_PROPERTY:openvino::genai,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(openvino_genai_extension_obj PRIVATE
    openvino::genai openvino::runtime $<BUILD_INTERFACE:yaml-cpp>)

# 2) SHARED 库
add_library(openvino_genai_extension SHARED $<TARGET_OBJECTS:openvino_genai_extension_obj>)
add_library(openvino::genai::extension ALIAS openvino_genai_extension)
set_target_properties(openvino_genai_extension PROPERTIES
    VERSION ${OpenVINOGenAI_VERSION} SOVERSION ${MAJOR_SUFFIX})
target_link_libraries(openvino_genai_extension PRIVATE
    openvino::genai openvino::runtime $<BUILD_INTERFACE:yaml-cpp>)
if(NOT MSVC)
  target_link_options(openvino_genai_extension PRIVATE
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/extension.map")
endif()
```

##### 6.3a 导出宏头

只设 `OV_GENAI_EXTENSION_BUILDING` 而没有对应宏头，那个定义就是空转的。`extension/include/openvino/genai/pipeline/visibility.hpp`：

```cpp
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once   // 仅供 extension 自身使用：keying 只用 OV_GENAI_EXTENSION_BUILDING。
#if defined(_WIN32)
#  if defined(OV_GENAI_EXTENSION_BUILDING)
#    define OV_GENAI_EXTENSION_API __declspec(dllexport)
#  else
#    define OV_GENAI_EXTENSION_API __declspec(dllimport)
#  endif
#else
#  define OV_GENAI_EXTENSION_API __attribute__((visibility("default")))
#endif
```

- **绝不定义 `openvino_genai_EXPORTS`**（见 6.3 ②）。
- C 入口在 Windows 上必须显式标注 `OV_GENAI_EXTENSION_API`，Linux 侧由 `extension.map` 兜底，**两处都要有**。
- modeling 侧的 `OV_GENAI_EXTENSION_MODELING_API` 改为 alias 到本文件，避免第二套 keying。

##### 6.3b `extension.map`（导出白名单）

两个必须避开的 fail-open 形态：
- **带引号的 pattern 被 GNU ld 按字面匹配**（不做 glob）→ `extern "C++" { "ov::genai::pipeline::*"; }` 只导出这一个字面符号名。**pattern 一律不加引号**。
- **`local: *` 会隐藏 `PipelineException` 的 typeinfo** → 跨 DSO 边界 `catch` 失败（不崩溃，是捕获不到）。

```
{
  global:
    ov_genai_query_extension;
  extern "C++" {
    ov::genai::pipeline::*;
    ov::genai::modeling::*;
    # 异常跨 DSO 边界必须可 catch：PipelineException 及其 6 个派生已并入 ov::genai::pipeline，
    # 由下面两行覆盖，无需任何 ov::pipeline 行。
    typeinfo*ov::genai::*;
    vtable*ov::genai::*;
  };
  local: *;
};
```

用通配而非逐类具名：异常族 7 个类，且两个命名空间本就整体导出，具名化无额外收益。

**`ov::pipeline::` 一行都不要**：源改名后库里**不再存在 `ov::pipeline::` 限定的符号**，那是死行——无害但不是兜底，写了反而给出错误的"已覆盖"印象。

闭环验证：
```bash
nm -D --defined-only libopenvino_genai_extension.so | grep -c 'PipelineException'                        # > 0（含析构）
nm -DC --defined-only libopenvino_genai_extension.so | grep -c 'ov::genai::pipeline::PipelineException'  # > 0
nm -DC --defined-only libopenvino_genai_extension.so | grep -c 'ov::pipeline::'                       # == 0
```
Apple 平台 `-Wl,--version-script` 不可用，改用 `-exported_symbols_list`，并在 `doc/migration-notes.md` 登记平台差异。

##### 6.3c 测试目标同步

段一测试链 `$<TARGET_OBJECTS:openvino_genai_obj>`；段二 extension 源码搬走后测试里**没有被测代码**了，改为：

```cmake
add_executable(${EXT_TEST_TARGET} ${EXT_TEST_SOURCES}
               $<TARGET_OBJECTS:openvino_genai_extension_obj>)   # extension 的 obj，不是 host 的
target_link_libraries(${EXT_TEST_TARGET} PRIVATE
    $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES>   # 只取传递闭包（tokenizers/minja/gguflib）
    openvino::runtime gtest gmock yaml-cpp)
```

**为什么不再写 `openvino::genai`**：OBJ 已把 extension 对象码钉进测试 exe，再链共享库会**重复链接同一批对象**（单例/静态各一份）。`$<TARGET_PROPERTY:...>` 只取传递依赖（照 upstream `tests/cpp/CMakeLists.txt:36`）。

---

#### 6.3-bis StreamerVariant 的 mangled 身份门禁（D21）

**为什么单列一条**：`genai_streamer_types.hpp` 的改写必须区分**两种 kind** —— 留在 `ov::genai` 的 `StreamerVariant`，与搬进 `ov::genai::pipeline` 的其余 6 个名字（5 个定义 + `VideoStreamerBase` 别名）。形态门禁只看拼写，本节看**构建产物**；两者都过才证明「同拼写 == 同类型」，这是 typeid 裁决唯一可执行的形式。


下文 `libopenvino_genai_extension.so` 路径省略 `build_ext/openvino_genai/`，`$EXT` = `src/cpp/src/extension`。

```bash
# 1) mangled：`ov::genai::StreamerVariant` 的 mangled 子串是 **`N2ov5genai15StreamerVariantE`**
#    （实测：g++ -std=c++17 -c 一个 `void g(ov::genai::StreamerVariant*)` 的 TU → nm 出
#     _Z1gPN2ov5genai15StreamerVariantE；`5genai` + `15StreamerVariant` 两个长度前缀）。
#    using 别名自身不产生符号 → 不要 grep 定义，要 grep 一个用它做类型的真实符号。
#    搬到 `ov::genai::pipeline` 后同一函数变成 `N2ov5genai8pipeline15StreamerVariantE`（5genai + 8pipeline），
#    两者可靠子串区分。两种可执行写法，择一：
# (1a) 编译期：两个 TU 各导出同一个函数，mangled 名必须逐字符相同
printf '#include <openvino/genai/llm_pipeline.hpp>\nov::genai::StreamerVariant* f();\n' > /tmp/up.cpp
printf '#include "engine/utils/genai_streamer_types.hpp"\nnamespace ov{namespace genai{ StreamerVariant* f(); }}\n' > /tmp/ext.cpp
g++ -std=c++17 -fsyntax-only -I$UP_INC -I$EXT/src /tmp/ext.cpp    # 0 error（== 同一 using，可重复声明）
#     ↑ 若 StreamerVariant 被搬进 genai::pipeline，这条会因「ov::genai 里没有 StreamerVariant」而编译失败
#       —— 门禁在编译期就区分了两种 kind。
#     【实测负例】把「只做 namespace genai { → namespace genai::pipeline {」的改写原样施加到原件，
#       与真上游 openvino/genai/llm_pipeline.hpp 同 TU 编译，实测 exit 1：
#         genai_streamer_types.hpp:172:42: error: 'AudioStreamerVariant' in namespace 'ov::genai' does not name a type
#       —— 粗放改写连自己文件里的 :172 别名都用不了，不只是 typeid 问题。按切分方式重跑同一 TU：0 error，
#       且 static_assert(std::is_same<ov::genai::StreamerVariant, std::variant<std::function<
#       ov::genai::StreamingStatus(std::string)>, std::shared_ptr<ov::genai::StreamerBase>, std::monostate>>::value)
#       通过 —— 这是本节最终判据。
# (1b) 产物期：demangle 后与上游拼写逐字符一致
nm -DC --defined-only libopenvino_genai_extension.so | grep -E '(^| )ov::genai::StreamerVariant' | head
#     期望：命中的是上游拼写 ov::genai::StreamerVariant（不是 ov::genai::pipeline::StreamerVariant）
nm -DC --defined-only libopenvino_genai_extension.so | grep -c 'ov::genai::pipeline::StreamerVariant'   # == 0
# (1c) mangled 二分：不加 -C（nm 默认输出 mangled 名），两个子串互斥
nm -D --defined-only libopenvino_genai_extension.so | grep -c 'N2ov5genai15StreamerVariantE'           # == 1
nm -D --defined-only libopenvino_genai_extension.so | grep -c 'N2ov5genai8pipeline15StreamerVariantE'  # == 0
#     不要加 -C：demangle 后 mangled 子串必然不出现（恒 0 恒通过的 fail-open 坑）。
#     必须加 -D：裸 nm 读 .symtab，两个库都是 -s 链接、无 .symtab，会输出 "nm: no symbols" 使 grep -c 恒 0。

# 2) 源码二分门禁：裸 genai 块必须存在（StreamerVariant 宿主），且不是 genai::pipeline
grep -cE '^namespace genai *\{'             $EXT/src/engine/utils/genai_streamer_types.hpp   # == 1
grep -cE '^namespace genai::pipeline *\{'   $EXT/src/engine/utils/genai_streamer_types.hpp   # == 1（5 个 MOVE 定义 + VideoStreamerBase 别名）
grep -c '^using StreamerVariant ='           $EXT/src/engine/utils/genai_streamer_types.hpp   # == 1
#     ⇒ 第一条 == 1 是必须的（把 0 写成门禁就是把 fail 的方向写反了）。

# 3) `ov::genai::pipeline::*` 不覆盖 `ov::genai::StreamerVariant`（前缀不同）；它靠 host 已导出的
#    上游 typeinfo 提供，extension 侧不新增行。若 `nm -D -u | grep StreamerVariant` 且 host 未定义 → 切分没生效。
```

---

#### 6.4 host 侧内部转向（D19）：probe + adapter

host 侧改动是这一组：新增 `src/cpp/src/llm/extension_pipeline_probe.{hpp,cpp}`、host 自有的 ABI 头副本 `src/cpp/src/llm/extension_abi_contract.h`、`scripts/check_extension_abi_contract.py` 与测试 `tests/cpp/test_extension_routing.cpp`；修改 `src/cpp/src/llm/pipeline.cpp`（两个「从目录构造」的 ctor body 各加一个 hook + 一处无条件 include）、`src/cpp/CMakeLists.txt` 与 `tests/cpp/CMakeLists.txt`。**`src/cpp/include/` 一行不动。**

为什么必须早于 `read_model`：`read_model()`（`src/cpp/src/utils.cpp:497`，抛错在 `:510`）依次找 `openvino_model.xml` / `.bin` / GGUF，**都没有就抛 `"Could not find a model in the directory"`** —— 含 `pipeline.yaml` 的目录必然命中。所以插入点必须是 `read_model` 调用之前的 ctor body 开头。

**哪些 ctor 有 hook（行号为 `experimental_path_genai` 实测，执行时以 `grep -c 'utils::read_model(models_path' src/cpp/src/llm/pipeline.cpp` 的结果为准）**：

| ctor | 起始行 | 有 `models_path` | 调 `read_model` | 加 hook |
|---|---|---|---|---|
| `(const ov::InferRequest&, const Tokenizer&, OptionalGenerationConfig)` | `:238` | 否 | 否 | **否** —— 不碰目录，没有 `models_path`/`device` 可传 |
| `(const std::filesystem::path&, const Tokenizer&, const std::string&, const AnyMap&)` | `:248` | 是 | 是（`:261`、`:279`） | **是**，插在 `:261` 前 |
| `(const std::filesystem::path&, const std::string&, const AnyMap&)` | `:293` | 是 | 是（`:309`、`:339`） | **是**，插在 `:309` 前 |
| `(const std::string&, const ov::Tensor&, const Tokenizer&, const std::string&, const AnyMap&, const GenerationConfig&)` | `:353` | 否（内存 blob） | 否（走 `read_model(...)` 的另一组重载） | **否** —— 没有目录，`pipeline.yaml` 无从谈起 |

**只有 2 个 hook 点**（不是 4 个）：`read_model(models_path, ...)` 出现在哪些 ctor 里，hook 就出现在哪些 ctor 里。上面两个"否"的行各有其明确理由，执行者不得为了"凑齐四个"而给它们编造 `models_path` 参数。

##### 6.4.1 探测点（pipeline.cpp ctor body，早于 read_model）

**ABI 契约头的归属（防反向依赖）**：`spi/handshake.h` 定义在 extension 树里，host 若直接 `#include <openvino/genai/pipeline/spi/handshake.h>` 就构成 host→extension 的编译期依赖 —— `ENABLE_OV_EXTENSION=OFF` 时该头根本不存在于 include path。因此：

- host 侧**保存一份逐字节相同的副本** `src/cpp/src/llm/extension_abi_contract.h`（纯 C，内容 = 6.1 的 `handshake.h`），probe 只 include 这份副本。
- `scripts/check_extension_abi_contract.py` 在 CI 里 `diff` 两个文件，**不一致即失败**（防止单边改 ABI）。
- 6.4.2 末尾的 grep 门禁因此改为"host 源不得 include extension 树路径"，副本格式合法。

**整个 probe 与 hook 由编译期开关 `OV_GENAI_ENABLE_EXTENSION_ROUTING` 包住**（由 `ENABLE_OV_EXTENSION` 派生）。**这两个宏与指纹值目前都不存在，必须由本 Phase 新增** —— 在 `src/cpp/CMakeLists.txt` 的 `openvino_genai_obj` 上：

```cmake
# src/cpp/CMakeLists.txt —— D19 host 路由开关（唯一改动点，公共头不动）
if(ENABLE_OV_EXTENSION)     # 该选项由 cmake/features.cmake 声明（Phase 2，见 §1.3 / line 765），此处不重复声明
    target_compile_definitions(openvino_genai_obj PRIVATE
        OV_GENAI_ENABLE_EXTENSION_ROUTING
        OV_GENAI_BUILD_FINGERPRINT="${OV_GENAI_BUILD_FINGERPRINT_VALUE}")
endif()
```

测试目标必须**单独**加同一个宏 —— `openvino_genai_obj` 是 OBJECT library，`$<TARGET_OBJECTS:...>` **不传递** `PRIVATE` 编译定义，因此 `tests/cpp/test_extension_routing.cpp` 会以未定义宏编译，整个文件变成空 TU，Gate 6 第 4 条匹配到 0 个用例并以 0 退出（假绿）。在 `tests/cpp/CMakeLists.txt` 的 `add_executable(${TEST_TARGET_NAME} ...)`（`:31`）之后加：

```cmake
if(ENABLE_OV_EXTENSION)
    target_compile_definitions(${TEST_TARGET_NAME} PRIVATE OV_GENAI_ENABLE_EXTENSION_ROUTING)
endif()
```

**指纹只有一个来源、一个宏名。** `OV_GENAI_BUILD_FINGERPRINT_VALUE` 由 `src/cpp/CMakeLists.txt` 在 `add_library(${TARGET_NAME_OBJ} ...)` 之前定义一次，extension 与 host 两个目标都用它；宏名两侧统一为 `OV_GENAI_BUILD_FINGERPRINT`。必须用 `$<CONFIG>` 而不是 `${CMAKE_BUILD_TYPE}`（多配置生成器下后者为空）：

```cmake
# src/cpp/CMakeLists.txt —— 放在 add_library(${TARGET_NAME_OBJ} ...) 之前
execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE _ov_genai_git_hash OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _ov_genai_git_hash)
    set(_ov_genai_git_hash "unknown")
endif()
set(OV_GENAI_BUILD_FINGERPRINT_VALUE "${_ov_genai_git_hash}-${OpenVINOGenAI_VERSION}-$<CONFIG>")
```

> 分两处落：`set(OV_GENAI_BUILD_FINGERPRINT_VALUE ...)` 必须放在 `add_library(${TARGET_NAME_OBJ} ...)`（`src/cpp/CMakeLists.txt:220`）**之前**，两个 `target_compile_definitions(...)` 调用放在 `:220` **之后**。指纹在 configure 期取值：不重跑 cmake 的新提交会让 extension 与 host 两侧都停留在旧值 —— 两侧一致，故 ABI 校验不误报，但对 dirty tree 的刻画偏弱。

**OFF 时的实际行为不是"不参与编译"**：`src/cpp/CMakeLists.txt:5` 是 `file(GLOB_RECURSE ... src/*.cpp)`（只排除 `src/experimental/`，`:7`），`llm/extension_pipeline_probe.cpp` 仍会被编进 `openvino_genai_obj`，只是在 `#ifdef` 下成为**空翻译单元**。`#ifdef` 的作用正是让这个空 TU 无害：无符号、无副作用（头文件仍被 include —— `extension_pipeline_probe.hpp` 无条件 include `<openvino/openvino.hpp>` 与 `llm/pipeline_base.hpp`，无害）。「OFF 构建零差异」因此由两层保证 —— 源码层（hook 行不展开、probe 为空 TU）+ 门禁层（Gate 6 第 9 条断言 `nm` 里 0 个该符号）。

```cpp
// extension_pipeline_probe.hpp —— 头（不安装、不进 src/cpp/include/；Copyright (C) 2026 Intel Corporation）
#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <openvino/openvino.hpp>
#include "llm/pipeline_base.hpp"
namespace ov::genai::detail {
#ifdef OV_GENAI_ENABLE_EXTENSION_ROUTING
// 仅当 <models_path>/pipeline.yaml 存在且 extension 能加载时返回 adapter。
// 语义见下表（"目标是否存在" / "目标是否可用" 两类失败处理不同）。
std::unique_ptr<LLMPipelineImplBase> try_create_extension_pipeline(const std::filesystem::path& models_path,
                                                                  const ov::AnyMap& user_properties,
                                                                  const std::string& device,
                                                                  const Tokenizer* tokenizer_or_nullptr);
#endif
}  // namespace ov::genai::detail
```

```cpp
// extension_pipeline_probe.cpp —— 骨架：执行时按 upstream 实际符号补全
#include "llm/extension_pipeline_probe.hpp"
#ifdef OV_GENAI_ENABLE_EXTENSION_ROUTING
#include <cstdlib>                          // std::getenv（extension_lib_dir）
#include <system_error>                     // std::error_code（std::filesystem::exists 的 ec 重载）
#include "gguf_utils/gguf_tokenizer.hpp"   // ov::genai::load_shared_object / get_symbol（:52,54；RTLD_LAZY）
#include "tokenizer/tokenizers_path.hpp"    // tokenizers_relative_to_genai()（:18）—— extension_lib_dir 的实现基础
#include "llm/extension_abi_contract.h"     // host 自有副本，与 extension 的 spi/handshake.h 逐字节相同

namespace ov::genai::detail {
namespace {
#if defined(_WIN32)
constexpr const char* EXTENSION_LIB_NAME = "openvino_genai_extension.dll";
#else
constexpr const char* EXTENSION_LIB_NAME = "libopenvino_genai_extension.so";
#endif
std::filesystem::path extension_lib_dir() {
    if (const char* e = std::getenv("PIPELINE_GENAI_EXTENSION_DIR"); e != nullptr && *e != '\0') {
        return e;
    }
    // tokenizers_relative_to_genai() 返回 <libopenvino_genai 所在目录>/libopenvino_tokenizers.<ext>
    return tokenizers_relative_to_genai().parent_path();
}
}  // namespace

std::unique_ptr<LLMPipelineImplBase> try_create_extension_pipeline(const std::filesystem::path& models_path,
                                                                  const ov::AnyMap& user_properties,
                                                                  const std::string& device,
                                                                  const Tokenizer* tokenizer_or_nullptr) {
    const std::filesystem::path yaml = models_path / "pipeline.yaml";
    std::error_code ec;
    const bool has_yaml = std::filesystem::exists(yaml, ec);
    // ec 非空（权限/IO 错误）不当作"没有 yaml" —— 直接抛出，避免把配置错误静默成走 read_model
    if (ec) {
        OPENVINO_THROW("Cannot stat '", yaml, "': ", ec.message());
    }
    if (!has_yaml) {
        return nullptr;                                  // 常态：绝大多数调用在这里返回
    }
    // 从这里往下，"用户明确要求走 extension"（pipeline.yaml 在），失败必须报出来，不许静默回退。
    // 唯一的例外是 PIPELINE_GENAI_EXTENSION_DIR=none：那是"全局禁用"的显式开关，用于 OFF 语义测试。
    if (const char* dir_env = std::getenv("PIPELINE_GENAI_EXTENSION_DIR");
        dir_env != nullptr && (std::string(dir_env) == "none" || std::string(dir_env) == "NONE")) {
        return nullptr;
    }
    const std::filesystem::path lib = extension_lib_dir() / EXTENSION_LIB_NAME;   // 见下方判断 4：只认环境变量与安装目录
    const bool has_lib = std::filesystem::exists(lib, ec);
    // 同上：stat 失败不得静默成"库不存在"，否则真实原因（权限/DACL）会被下面的消息掩盖
    if (ec) {
        OPENVINO_THROW("Cannot stat '", lib, "': ", ec.message());
    }
    if (!has_lib) {
        OPENVINO_THROW("Model directory '", models_path, "' contains pipeline.yaml, which routes construction to the "
                       "OpenVINO GenAI extension library, but that library was not found at '", lib,
                       "'. Set PIPELINE_GENAI_EXTENSION_DIR to the directory containing ", EXTENSION_LIB_NAME, ".");
    }
    std::shared_ptr<void> so;                            // 先声明，保证比 adapter 活得更久（析构序相反）
    try {
        so = ov::genai::load_shared_object(lib);         // gguf_tokenizer.hpp:52 —— RTLD_LAZY，见判断 2
    } catch (const std::exception& e) {
        OPENVINO_THROW("Failed to load the OpenVINO GenAI extension library '", lib, "': ", e.what());
    }
    ov_genai_extension_query_fn query = nullptr;
    try {
        query = reinterpret_cast<ov_genai_extension_query_fn>(
            ov::genai::get_symbol(so, OV_GENAI_EXTENSION_ENTRY_SYMBOL));   // gguf_tokenizer.hpp:54
    } catch (const std::exception& e) {
        OPENVINO_THROW("The OpenVINO GenAI extension library '", lib, "' does not export '",
                       OV_GENAI_EXTENSION_ENTRY_SYMBOL, "': ", e.what());
    }
    const ov_genai_extension_module_info* info = query();
    if (info == nullptr || info->abi_major != OV_GENAI_EXTENSION_ABI_MAJOR ||
        info->abi_minor > OV_GENAI_EXTENSION_ABI_MINOR) {
        OPENVINO_THROW("The OpenVINO GenAI extension library '", lib, "' has an incompatible ABI (host requires ",
                       OV_GENAI_EXTENSION_ABI_MAJOR, ".", OV_GENAI_EXTENSION_ABI_MINOR,
                       "); rebuild the extension against this SDK.");
    }
    if (info->sdk_build_fingerprint == nullptr || std::string(info->sdk_build_fingerprint) != OV_GENAI_BUILD_FINGERPRINT) {
        OPENVINO_THROW("The OpenVINO GenAI extension library '", lib,
                       "' was built against a different SDK build; rebuild the extension against this SDK.");
    }
    return make_adapter(std::move(so), info, models_path, user_properties, device, tokenizer_or_nullptr);   // 见 6.4.2
}
}  // namespace ov::genai::detail
#endif  // OV_GENAI_ENABLE_EXTENSION_ROUTING
```

**`make_adapter` 与 `ExtensionLLMPipelineAdapter` 的落点**：两者都定义在**同一个** `extension_pipeline_probe.cpp` 里，位于 `OV_GENAI_ENABLE_EXTENSION_ROUTING` 守卫之内、紧接 probe 函数之后（即 `try_create_extension_pipeline` 实现块的末尾，紧随其 `}` 与 `}  // namespace ov::genai::detail`）—— 不另建文件、不放进 `src/cpp/include/`。adapter 类体的骨架见 6.4.2，`make_adapter` 是它的转发工厂（`std::make_unique<ExtensionLLMPipelineAdapter>(...)`，返回 `std::unique_ptr<LLMPipelineImplBase>`）。

**失败策略表（本表的每一行都必须能被一个测试点断言）**：

| 情形 | 判定 | 行为 |
|---|---|---|
| 目录无 `pipeline.yaml` | 目标不存在 | 返回 `nullptr`，走原 `read_model` 路径；**不 dlopen** |
| 有 `pipeline.yaml`，库文件不存在 | 目标不存在 | 抛 `ov::Exception`，消息含**期望的库绝对路径**与 `PIPELINE_GENAI_EXTENSION_DIR` 提示 |
| 有 `pipeline.yaml`，`dlopen` 失败 | 目标存在但不可用 | 抛 `ov::Exception`，消息含库路径 + 动态加载器原因 |
| 有 `pipeline.yaml`，入口符号缺失 | 目标存在但不可用 | 抛 `ov::Exception`，消息含符号名 |
| 有 `pipeline.yaml`，ABI major 不匹配 / minor 过高 / fingerprint 不同 | 目标存在但不可用 | 抛 `ov::Exception`，消息说明需要重编 extension |

两类失败的分界是**"用户是否明确表达了走 extension 的意图"** = `pipeline.yaml` 是否在。意图明确之后的任何不可用都是配置错误，静默回退会让用户拿到 `"Could not find a model in the directory"` 这种完全误导的报错，把一次配置失误变成数小时的排查。

**不抛 `PipelineException`，而是抛 host 已有的 `ov::Exception`**：`PipelineException` 定义在 extension 树，host 抛它就需要编译期依赖 extension 头（与上面"零反向依赖"冲突），且 `ENABLE_OV_EXTENSION=OFF` 时该类型不存在。异常身份跨 DSO 的问题因此不出现 —— `ov::Exception` 由 `libopenvino` 提供，两侧共用同一份定义。

hook（两处 ctor 各一份）。**插入点是 `start_time` 之后、`is_npu_requested` 之前**（`pipeline.cpp:255` / `:299`；即 `:248` ctor 里 `:254` 的 `auto start_time` 之后、`:293` ctor 里 `:298` 的同名语句之后），理由：
- `properties` 这个名字在 body 最前面**不存在** —— `:257` / `:301` 的结构化绑定才产生它，ctor 的参数名是 `user_properties`。写成"body 第一行"无法编译。
- 更晚也不行：`extract_attention_backend` 会**改写** `properties`，`:259` / `:302` 的 `extract_extensions_to_core(properties)` 会**修改单例 Core**。extension 路线不应触碰这两者，也不应让 host 的 attention-backend 选择影响它。
- 不能写成 `if (!m_pimpl) …` 的收尾式分支：`:248` / `:293` 的多路 fallback 会走完所有 `m_pimpl =` 赋值。必须是**早退**。

```cpp
    // pipeline.cpp —— 插在 start_time 赋值之后、is_npu_requested 之前
#if defined(OV_GENAI_ENABLE_EXTENSION_ROUTING)
    if (auto ext = ov::genai::detail::try_create_extension_pipeline(
            models_path, user_properties, device, &tokenizer)) {
        m_pimpl = std::move(ext);
        m_pimpl->save_load_time(start_time);
        return;                                    // 已构造完毕，跳过 read_model 与全部 fallback 分支
    }
#endif
```

**两个 ctor 的 tokenizer 来源不同**：

| ctor | 用户传入的 tokenizer | 传给 probe 的第 4 参数 |
|---|---|---|
| `:248` (path, tokenizer, device, props) | 有，参数名 `tokenizer`，构造前即可用 | `&tokenizer` |
| `:293` (path, device, props) | 无 —— 在 `:316-318` 才构造，**晚于** `read_model`（`:309`） | `nullptr`；probe 内部用 `Tokenizer(models_path)` |

> 上面那个通用 snippet 的第 4 参数写的是 `&tokenizer`（`:255` 那一份）；`:299` 那一份同一位置传 `nullptr`（该 ctor 没有用户传入的 tokenizer）。

**`:293` 的 tokenizer 策略（决策：严格要求）**：`Tokenizer(models_path, user_properties)` 加载失败即抛 `ov::Exception`，消息要求"走 extension 的目录必须自带 tokenizer 与 detokenizer IR"（与 host 原写法 `pipeline.cpp:318` 一致）。**不接受**空 `Tokenizer{}`：实测 `Tokenizer() = default`（`tokenizer.hpp:322`）留下空 `m_pimpl`（`:332`），`Tokenizer::encode` 直接 `m_pimpl->encode(...)`（`tokenizer.cpp:61`）**不判空** —— 那是段错误，不是异常；且 `get_tokenizer()` 在基类里**非虚**（`pipeline_base.hpp:22`），adapter 无法拦截。

probe 的最终签名：

```cpp
std::unique_ptr<LLMPipelineImplBase> try_create_extension_pipeline(const std::filesystem::path& models_path,
                                                                  const ov::AnyMap& user_properties,
                                                                  const std::string& device,
                                                                  const Tokenizer* tokenizer_or_nullptr);
```

（传 `user_properties` 而非改写后的 `properties`：extension 看到用户原始输入，host 的 attention-backend / NPU 推断不外泄。）

`m_device` 由 ctor 初始化列表（`:253` / `:297` 的 `: m_device(device)`）设置，早于 body，早退不会漏设。早退时被跳过的是 `from_config_json_if_exists`、`:316-318` 的 tokenizer 构造、实现类选择与 `utils::log_attention_backend(...)` —— 后两者是为 `read_model` 之后的 host 后端选择服务的，extension 分支不需要。析构路径安全：`~LLMPipeline()`（`pipeline.cpp:486-489`）先 `m_pimpl.reset()` 再 `release_core_plugin(m_device)`，后者自带 try/catch。

四个判断：
1. **用 genai 自有的 `ov::genai::load_shared_object` / `get_symbol`，不用 `ov::util::` 那一份**：声明在 `src/cpp/src/gguf_utils/gguf_tokenizer.hpp:52,54`，实现在 `gguf_tokenizer.cpp:68,86`。理由：`ov::util::load_shared_object` 的声明没有 `OPENVINO_API` 导出宏（`fork_ov/src/common/util/include/openvino/util/shared_object.hpp:22,31`），而 genai 源码里没有任何一处 `#include <openvino/util/...>` —— 新增这条链接依赖要先验证可用性。genai 那份是既有先例，零新依赖。
2. **接受的代价：`RTLD_LAZY`**（`gguf_tokenizer.cpp:80`），不是 `RTLD_NOW`。含义：库内缺失的 host 符号**不会在加载时**报错，而是**首次调用时**崩溃。因此第 4 条把 `get_symbol` 的失败显式转成带库路径的异常，但符号缺失之后的**运行期**崩溃无法在加载阶段拦住 —— 由 Gate 6 第 5 条的符号闭包门禁（`--no-undefined` + `comm` 比对）在构建期提前兜住，这是本方案依赖的唯一保证。
**缓解**：`fork_ov/cmake/developer_package/compile_flags/sdl.cmake:33,44` 给所有目标加 `-z now`（`-z noexecstack -z relro -z now`）。若 extension 目标继承该标志，`dlopen` 实际是急加载，`RTLD_LAZY` 的代价归零。这是**可验证**的，不是假设：Gate 6 增加 `readelf -d <ext.so> | grep -c BIND_NOW` 必须 **>= 1**；为 0 说明该目标没继承 SDL 标志，此时上面"Symbol closure 是唯一保证"的表述才真正生效。
3. **符号不泄漏进全局表**：Linux 上 `dlopen` 缺省即 `RTLD_LOCAL`，`RTLD_LAZY` 不改变这一点，因此 extension 符号不会进入全局符号表。这是**缺省行为**，不是本计划的显式选择 —— 不得在文档或注释里宣称我们打开了 `RTLD_LOCAL`。
4. **库路径只认两处**：环境变量 `PIPELINE_GENAI_EXTENSION_DIR`（值 `none`/`NONE` 时不加载，用于纯 OFF 语义测试），缺省为安装目录 `<install>/runtime/lib/intel64/`。**不接受** `models_path.parent_path()`，也**不猜** `LD_LIBRARY_PATH`：从模型目录的父目录加载任意 `.so` 是可被模型包控制的可执行面（附录 D R19）。
`extension_lib_dir()` 的实现复用仓里已有的 `tokenizers_relative_to_genai()`（`src/cpp/src/tokenizer/tokenizers_path.hpp:18`，返回 `<libopenvino_genai 所在目录>/libopenvino_tokenizers.<ext>`），取其 `parent_path()` 即 libopenvino_genai 自身所在目录 —— 该目录在 build 树与 install 树中都同时容纳 extension 库。

```cpp
namespace {
std::filesystem::path extension_lib_dir() {
    if (const char* e = std::getenv("PIPELINE_GENAI_EXTENSION_DIR"); e != nullptr && *e != '\0') {
        return e;
    }
    return tokenizers_relative_to_genai().parent_path();
}
}  // namespace
```

需在 `extension_pipeline_probe.cpp` 顶部 `#include "tokenizer/tokenizers_path.hpp"`。**不要**自己写平台相关的模块地址查询 —— `tokenizers_path.cpp` 里那个内部 helper 处于匿名命名空间中，本 TU 不可见；本方案只依赖导出声明的 `tokenizers_relative_to_genai()`。
5. **句柄序**：`so` 必须在 adapter 之前声明、以 `std::move` 交给 adapter 的 `m_so`（6.4.2 的成员顺序 `m_so` → `m_handle`），保证 extension 对象先于库卸载而析构。

##### 6.4.2 adapter 契约翻译（唯一的有损点）

extension facade 的 `Pipeline::generate(...)` 返回 `ov::AnyMap`，`LLMPipelineImplBase::generate`（`src/cpp/src/llm/pipeline_base.hpp:51,57,63`）返回 `DecodedResults` / `EncodedResults`。**两者不是同一个抽象**，中间必有 adapter 子类。

```cpp
// 骨架：执行时按 upstream 实际符号补全
class ExtensionLLMPipelineAdapter final : public LLMPipelineImplBase {
public:
    ExtensionLLMPipelineAdapter(std::shared_ptr<void> so, const ov_genai_extension_module_info* info,
                                const std::filesystem::path& models_path, const ov::AnyMap& user_properties,
                                const std::string& device, const Tokenizer* tokenizer_or_nullptr);
    // 三个 generate 重载 + start_chat/finish_chat（pipeline_base.hpp:51,57,63,69,70 —— 正好五个纯虚），
    // 全部转发到 info->generate / info->create_pipeline_factory。
private:
    std::shared_ptr<void> m_so;                          // 必须排在 m_handle 之前
    ov_genai_extension_pipeline_handle m_handle = nullptr;
};
```

**基类构造参数从哪来（必须写死，不留执行者猜）**：`LLMPipelineImplBase` 唯一的构造函数是 `(const Tokenizer&, const GenerationConfig&)`（`pipeline_base.hpp:16-18`），而 `LLMPipeline::get_tokenizer()` / `get_generation_config()`（`llm_pipeline.hpp:327,328`）直接转发到它。

- **`Tokenizer`**：由 probe 的第 4 参数决定。`:248` ctor 传用户给的 `&tokenizer`，直接转发；`:293` ctor 传 `nullptr`，adapter 用 `Tokenizer(models_path)` 构造，**失败即抛 `ov::Exception`**（"走 extension 的目录必须自带 tokenizer IR"）。
- **`GenerationConfig`**：`utils::from_config_json_if_exists(models_path)`；文件不存在时默认构造。与 host 原有 ctor 的口径一致。
- **不允许退回 "空 `Tokenizer{}`"**：`Tokenizer::encode`（`tokenizer.cpp:61`）对空 `m_pimpl` 不做判空，会段错误；`get_tokenizer()`（`pipeline_base.hpp:22`）非虚，adapter 无法拦截。这是 §6.4.1 表格里那条"目标存在但不可用"的具体落点。
**映射表（能无损 / 必然有损）**：

| 方向 | 内容 | 保真度 |
|---|---|---|
| in | `StringInputs{std::string}` → `AnyMap{"prompt": std::string}` | **无损** |
| in | `OptionalGenerationConfig` → `AnyMap{"generation_config": GenerationConfig}` | **无损**（同一类型） |
| out | `AnyMap{"generated_text": std::string}` → `DecodedResults.texts[0]` | **无损** |
| out | `AnyMap{"scores": std::vector<EncodedResult>}` → `DecodedResults.scores` | **无损** |
| in | `EncodedInputs{ov::Tensor / TokenizedInputs}` | **有损**：facade 不暴露 tensor 入参；adapter 只能拒绝 |
| in | `StreamerVariant`（回调） | **有损**：不保证逐 token 时序；adapter 只能生成结束后**一次性** flush，或拒绝 |
| in | `ChatHistory` | **有损**：需展平成单个 prompt，模板差异不可逆 |
| out | `PerfMetrics` | **有损**：extension facade 只保证 `ttft`（首 token 时延）、`tpot`（每 token 时延）、`num_generated_tokens` 三项；`PerfMetrics` 的 `load_time` / `num_input_tokens` / 各阶段细分字段一律留 `std::nullopt`，语义为"未测量"，不得填 0 冒充 |

**唯一允许的收敛点就是这个 adapter 子类。** 硬性约束写进代码注释，并加 grep 门禁：

```bash
# host 源一律不得 include extension 树内的路径（probe 只 include 自有副本 extension_abi_contract.h）
grep -rn 'pipeline/spi/handshake.h' src/cpp/src/llm src/cpp/src/utils.cpp src/cpp/src/llm/pipeline.cpp | wc -l   # 必须 0
# 副本与正本逐字节一致
diff -q src/cpp/src/extension/include/openvino/genai/pipeline/spi/handshake.h \
        src/cpp/src/llm/extension_abi_contract.h                                                    # 必须无输出
```

**adapter 实际能看到的输入是基类的三个重载，不是 `AnyMap`。** 这一点必须先讲清，否则会写出一个无法触发的拒绝逻辑：`LLMPipeline::generate(..., const AnyMap&)`（`pipeline.cpp:420/440/458`）在**进入 `m_pimpl` 之前**就把 map 拆成 `GenerationConfig` + `StreamerVariant`（`get_config_from_map` / `update_generation_config` / `get_streamer_from_map`）—— `images`、`audios` 这类键在这一步就丢了，**adapter 根本收不到**。这是 upstream 既有行为，不是本计划引入的回归。

因此 adapter 能拒绝、也应当拒绝的是：

| # | 输入 | 处理 |
|---|---|---|
| 1 | `generate(const EncodedInputs&, …)`（`pipeline_base.hpp:63`） | **拒绝**：extension facade 只收文本 |
| 2 | 非 `std::monostate` 的 `StreamerVariant` | **拒绝**：不保证逐 token 时序，静默忽略会让用户以为有流式 |
| 3 | `generate(const ChatHistory&, …)`（`:57`） | **展平**为单个 prompt（模板差异不可逆，已知有损）；`ChatHistory` 里含图片消息时**拒绝** |

拒绝一律抛 `ov::Exception`（`OPENVINO_THROW`），不是 `PipelineException` —— adapter 编在 host 里，无需跨 DSO 传异常对象：

```cpp
    // 骨架：执行时按 upstream 实际符号补全
    OPENVINO_THROW("ExtensionLLMPipelineAdapter does not support this input (",
                   what_kind, "); the extension facade accepts text-only prompts. Use the extension API directly.");
```

静默丢弃会让用户拿到「看起来正常、其实少喂了图」的输出，是最难排查的一类 bug。测试断言 `EXPECT_THROW(..., ov::Exception)`。

##### 6.4.3 不引入 ExtensionManager：句柄归 adapter 独占

**不设单例，也不设管理器类。** `std::shared_ptr<void>` 由 `ExtensionLLMPipelineAdapter` 独占持有，理由：

- 单例需要静态析构期 `dlclose`，而静态析构顺序不确定 —— 若 extension 的静态对象晚于句柄析构，会在已卸载的库里跑析构函数，是明确的崩溃面。adapter 生命周期由 `LLMPipeline::m_pimpl` 界定，句柄随之释放，顺序确定。
- 成员声明顺序保证 `m_so` 先于 `m_handle`（6.4.2 骨架已如此），析构时 `m_handle` 先销毁、句柄后卸载。
- `ov::genai::load_shared_object` 对同一路径重复调用返回各自独立的句柄，没有"必须先建单例才能加载"的必要。

**零公共 API 的机制层保证**：adapter 与 probe 都定义在 `src/cpp/src/llm/` 下，`src/cpp/include/**` 不新增任何文件；本项目主库的可见性预设与 `fork_ov` 全局一致（`CXX_VISIBILITY_PRESET hidden`，非本模块单独设置，见下注）。「零公共 API」的判定因此**只**由 `git diff --stat -- src/cpp/include/` 为空给出，不依赖可见性推导；「不装公共头」是**目录位置**保证。

> **可见性是 hidden（实测）**：`fork_ov/cmake/developer_package/compile_flags/os_flags.cmake:35,37` 全局设了 `CMAKE_CXX_VISIBILITY_PRESET hidden` 与 `CMAKE_VISIBILITY_INLINES_HIDDEN ON`，因此 `libopenvino_genai.so` 的动态符号表里只有带导出宏的公共 API。后果有二：(1) 「零公共 API」仍然只由 `git diff --stat -- src/cpp/include/` 为空来判定，**不依赖**可见性；(2) 任何用 `nm -DC` 去查 host 内部类型（`try_create_extension_pipeline`、`read_model`、`StatefulLLMPipeline`）的门禁**必然恒为 0**，是 fail-open，必须改用 `.o` 文件或字符串字面量作证据（见 Gate 6 第 9 条）。

将来若需 host 侧公共入口，是**另一个 Phase 的决策**；本 Phase 不预留（不留空的 `#include` 占位、不留 TODO 公共声明）。

---

#### 6.5 路由行为规格（D20）

**入口只有既有公共 ctor**，用户代码在段二前后完全一致：
`ov::genai::LLMPipeline pipe("<dir with pipeline.yaml>", "CPU");` —— 这就是全部新增能力。

规格表：

| # | 条件 | 期望行为 |
|---|---|---|
| R1 | 目录**无** `pipeline.yaml` | 行为与段一逐字节一致；extension 库不被 dlopen（`LD_DEBUG`/`ldd` 无关，用"库文件不存在时仍能正常构造普通模型"即可证） |
| R2 | 目录**有** `pipeline.yaml`，extension 库存在、ABI/fingerprint 匹配 | `m_pimpl` 是 `ExtensionLLMPipelineAdapter`；`generate(std::string)` 返回 extension 的文本 |
| R3 | 目录有 `pipeline.yaml`，extension 库**不存在** | 抛 `ov::Exception`，消息含**期望的库绝对路径**与 `PIPELINE_GENAI_EXTENSION_DIR` 提示；消息**不含** `"Could not find a model in the directory"` |
| R4 | 目录有 `pipeline.yaml`，ABI major 不匹配 / fingerprint 不同 | 同 R3 的类型，消息说明需重编 extension |
| R5 | 目录有 `pipeline.yaml`，调用方使用 adapter 不支持的输入（`EncodedInputs` / 非 `monostate` 的 `StreamerVariant` / 含图片消息的 `ChatHistory`） | 构造成功；该次 `generate` 抛 `ov::Exception`（§6.4.2）。注意 `AnyMap` 里的 `images` 到不了 adapter —— 它在 `LLMPipeline::generate(..., AnyMap)` 里就被拆掉了（`pipeline.cpp:420/440/458`），这是 upstream 既有行为 |
| R6 | 两个从目录构造的 ctor 重载（`:248` / `:293`） | 路由行为一致，都插入同一 hook；`:238`（InferRequest）与 `:353`（内存 blob）**不加** hook |

**R3 是本次修定的关键点**：`pipeline.yaml` 存在即表示用户明确要求走 extension，此时库缺失是**配置错误**，必须报出可操作的错误（库路径 + 环境变量名）。早期设计曾让这一情形回退到 `read_model`，结果是用户收到 `"Could not find a model in the directory"` —— 一个完全误导的报错。回退只保留给 R1（没有 `pipeline.yaml`，即没有意图）。

R1 尤其重要：对**没有** `pipeline.yaml` 的既有测试与 E2E 必须**零影响**——这是 D4「段二不得回退段一」最直接的证据，用「同一目录段一/段二各跑一次」的差分断言覆盖（已有用例）。

**测试位置与接线（fork_genai 侧的既有约定，不是 pipeline.mx 的）**：

- 文件放 `tests/cpp/test_extension_routing.cpp`。`tests/cpp/CMakeLists.txt:23` 是 `file(GLOB tests_src "*.cpp")`，新增文件会被自动编进 `tests_continuous_batching` —— **`ENABLE_OV_EXTENSION=OFF` 时同样会编**。
- 因此整个文件必须用 `#if defined(OV_GENAI_ENABLE_EXTENSION_ROUTING)` 包住，否则 OFF 构建会因找不到 extension 目录而失败。
- **没有独立的 `tests_ext_routing` target**，Gate 6 第 4 条的命令必须改为在 `tests_continuous_batching` 上按 filter 跑。
- **`TEST_DATA` 夹具在 fork_genai 里不存在** —— 那是 pipeline.mx 的夹具。本测试自建临时目录：在 `std::filesystem::temp_directory_path()` 下建 `pipeline.yaml` + 一个最小 IR 目录，用 RAII 对象负责删目录与恢复环境变量。

```cpp
// tests/cpp/test_extension_routing.cpp
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#if defined(OV_GENAI_ENABLE_EXTENSION_ROUTING)
#include <openvino/genai/llm_pipeline.hpp>      // 只用公共头

namespace {
// RAII：建临时目录 + 设置 PIPELINE_GENAI_EXTENSION_DIR，析构时全部还原
class ScopedRouteDir {
public:
    explicit ScopedRouteDir(bool with_pipeline_yaml, const std::string& ext_dir);
    ~ScopedRouteDir();                          // 删目录 + 恢复 env（含"原本未设置"的情形）
    const std::filesystem::path& path() const { return m_dir; }
private:
    std::filesystem::path m_dir;
    std::string m_old_env;
    bool m_had_env = false;
};

// (a) R2：转向确实发生（需要真实 extension 库）
TEST(ExtensionRouting, DISABLED_RoutesToExtensionWhenPipelineYamlPresent) {
    // 合成目录 + pipeline.yaml；启用时机 = 在装有 extension 库的环境手工去掉 DISABLED_ 前缀
    GTEST_SKIP() << "requires a built OpenVINO GenAI extension library; 需在装有 extension 库的环境手工启用；Gate 6 不启用";
}

// (c) R3：有 pipeline.yaml 但库缺失 → 可操作错误，且不是 read_model 的误导报错
TEST(ExtensionRouting, ReportsMissingExtensionLibrary) {
    ScopedRouteDir dir(/*with_pipeline_yaml=*/true, "/nonexistent");
    try {
        ov::genai::LLMPipeline pipe(dir.path(), "CPU");
        FAIL() << "expected an exception";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("/nonexistent/libopenvino_genai_extension.so"), std::string::npos) << msg;
        EXPECT_NE(msg.find("PIPELINE_GENAI_EXTENSION_DIR"), std::string::npos) << msg;
        EXPECT_NE(msg.find("pipeline.yaml"), std::string::npos) << msg;
        EXPECT_EQ(msg.find("Could not find a model"), std::string::npos) << msg;
    }
}

// (c') 对照组：同一目录删掉 pipeline.yaml 后，报错**必须**回到 read_model 的那一句
//      —— 这一条才证明 (c) 的负向断言不是空判断
TEST(ExtensionRouting, FallsBackToReadModelErrorWithoutPipelineYaml) {
    ScopedRouteDir dir(/*with_pipeline_yaml=*/false, "/nonexistent");
    try {
        ov::genai::LLMPipeline pipe(dir.path(), "CPU");
        FAIL() << "expected an exception";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("Could not find a model"), std::string::npos) << e.what();
    }
}

// (d) adapter 能看到的三类输入：EncodedInputs / 非 monostate streamer / ChatHistory（含图片消息）
TEST(ExtensionRouting, DISABLED_RejectsUnsupportedInputs) {
    // 需要真实 extension 库；在装有 extension 库的环境手工去掉 DISABLED_ 前缀
    GTEST_SKIP() << "requires a built OpenVINO GenAI extension library; 需在装有 extension 库的环境手工启用；Gate 6 不启用";
}

// (e) 移动语义：m_pimpl 是 unique_ptr，移动后仍可用
TEST(ExtensionRouting, DISABLED_MovedPipelineStillGenerates) {
    GTEST_SKIP() << "requires a built OpenVINO GenAI extension library; 需在装有 extension 库的环境手工启用；Gate 6 不启用";
    // 启用时：a 移入 b 后 b.generate("hello") 必须非空
}
}  // namespace
#endif  // OV_GENAI_ENABLE_EXTENSION_ROUTING
```

共 5 个用例：(a)(d)(e) 3 个默认 `DISABLED_`，需要真实 extension 库，需在装有 extension 库的环境手工启用；Gate 6 不启用这三条（第 4 条虽带 `--gtest_also_run_disabled_tests`，三条仍走 `GTEST_SKIP` 记 skipped）；(c) 与 (c') 常规运行，只用 host 侧逻辑，`ENABLE_OV_EXTENSION=ON` 且 extension 未构建时也必须通过 —— 这正是路由失败策略的可测部分。

`ScopedRouteDir` 的析构必须还原环境变量：`setenv`/`unsetenv`（POSIX）与 `_putenv_s`（Windows）分别处理"原本未设置"的情形，否则 (c) 设的 `/nonexistent` 会污染其后所有用例（这是最容易漏的一点）。

---

#### Gate 6

段二全部门禁集中在这里。**每条都必须贴出输出**（不贴 = 未通过）。

```bash
# 0. 前置：段二配置
cmake -B build_ext -DENABLE_OV_EXTENSION=ON -DCMAKE_BUILD_TYPE=Release \
      -DOpenVINODeveloperPackage_DIR=/tmp/ov_ext/developer_package/cmake -DCMAKE_INSTALL_PREFIX=/tmp/genai_ext .
cmake --build build_ext -j$(nproc)          # 0

# 1. 独立库产出 + 导出面只在 map 允许范围内
ls -l build_ext/openvino_genai/libopenvino_genai_extension.so
nm -DC --defined-only build_ext/openvino_genai/libopenvino_genai_extension.so \
  | grep -E ' (T|W) ' | grep -cvE 'ov::genai::(pipeline|modeling)::|ov_genai_query_extension|vtable|typeinfo'   # 必须 0
readelf -d build_ext/openvino_genai/libopenvino_genai_extension.so | grep NEEDED | grep -c genai   # == 1（只允许 openvino_genai）

# 2. host 不链接 extension
ldd build_ext/openvino_genai/libopenvino_genai.so | grep -c 'genai_extension'   # 必须 0
readelf -d build_ext/openvino_genai/libopenvino_genai.so | grep -c 'genai_extension'   # 必须 0（不反向依赖）

# 3. 单测 + E2E 仍全绿（D4 硬要求，段二不得回退段一）
./build_ext/tests_genai_extension --gtest_filter='-*FlashVsrPipelineE2E*' --gtest_output=xml:ext.xml; echo $?  # 0
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output ext.xml --baseline src/cpp/src/extension/tests/skip_baseline_cpu.txt; echo $?              # 0
./build_ext/tests_genai_extension --gtest_filter='*FlashVsrPipelineE2E*' --gtest_output=xml:e2e.xml; echo $?   # 0
python3 src/cpp/src/extension/scripts/check_test_skip_baseline.py \
    --gtest-output e2e.xml --baseline src/cpp/src/extension/tests/skip_baseline_e2e.txt; echo $?              # 0

# 4. 路由测试（经既有 LLMPipeline ctor）
./build_ext/tests_continuous_batching --gtest_filter='ExtensionRouting.*' \
    --gtest_also_run_disabled_tests --gtest_output=xml:route.xml; echo $?    # 0
#    没有独立的 tests_ext_routing target：tests/cpp/CMakeLists.txt:23 用 GLOB 把 tests/cpp/*.cpp 编进 tests_continuous_batching

# 5. 符号闭包门禁（mangled 比对；链接期硬约束 --no-undefined 已在 6.3 打开）
# 必须加 -D：两个库都带 -s 链接（无 .symtab），裸 nm 只输出 "nm: no symbols"，
# 随后 comm 两边皆空、门禁恒绿 —— 这是本计划唯一必须防住的 fail-open。
nm -D -u --format=just-symbols build_ext/openvino_genai/libopenvino_genai_extension.so | sort -u > /tmp/ext_undef.txt
nm -D --defined-only --format=just-symbols build_ext/openvino_genai/libopenvino_genai.so | sort -u > /tmp/host_defined.txt
test -s /tmp/ext_undef.txt   || { echo "ext_undef.txt empty — extraction failed, NOT a pass"; exit 1; }
test -s /tmp/host_defined.txt || { echo "host_defined.txt empty — extraction failed, NOT a pass"; exit 1; }
# 正则括住 typeinfo / vtable / typeinfo name for … —— 否则这些 undefined 符号被静默丢掉；
# 模板包装形态（如 typeinfo for std::vector<ov::genai::...>）正则覆盖不到，由 --no-undefined 兜底。
c++filt < /tmp/ext_undef.txt    | grep -E '^\((typeinfo|vtable|typeinfo name) for \)?ov::genai::' | sort -u > /tmp/ext_genai.txt
c++filt < /tmp/host_defined.txt | grep -E '^\((typeinfo|vtable|typeinfo name) for \)?ov::genai::' | sort -u > /tmp/host_genai.txt
test -s /tmp/ext_genai.txt || { echo "no ov::genai:: undefined symbols extracted"; exit 1; }
comm -23 /tmp/ext_genai.txt /tmp/host_genai.txt | tee /tmp/ext_missing.txt
wc -l < /tmp/ext_missing.txt      # 必须 0
# 自检（防止 fail-open）：合成一个已知缺失符号，门禁必须报出来
printf '_ZN2ov5genai8pipeline9NoSuchSymEv\n' > /tmp/_probe.txt
comm -23 <(c++filt < /tmp/_probe.txt) /tmp/host_genai.txt | wc -l   # 必须 >= 1

# 6. 公共头零改动（D19 的唯一判据）
BASE_REF=${BASE_REF:-$(git merge-base HEAD origin/master)}
: "${BASE_REF:?无法确定基线，请显式设置 BASE_REF}"   # 空值直接失败，禁止退化成 worktree-vs-index
git diff --stat "${BASE_REF:?无法确定基线，请显式设置 BASE_REF}"...HEAD -- src/cpp/include/   # 必须为空

# 7. StreamerVariant 身份（6.3-bis 的三条，此处汇总）
nm -D --defined-only build_ext/openvino_genai/libopenvino_genai_extension.so | grep -c 'N2ov5genai15StreamerVariantE'           # == 1
nm -D --defined-only build_ext/openvino_genai/libopenvino_genai_extension.so | grep -c 'N2ov5genai8pipeline15StreamerVariantE'  # == 0

# 8. hook 落点数必须等于「从目录读模型」的语句数（防 upstream 重排后静默漏改）
#    锚点必须带类型声明：裸 'utils::read_model(models_path' 实测命中 5 处
#    （:167 是 StatefulPipeline::create 的死重载，:279/:339 是 PA fallback 的重复读取），不是 2
grep -c 'try_create_extension_pipeline' src/cpp/src/llm/pipeline.cpp                                                          # == 2
grep -c 'std::shared_ptr<ov::Model> model = utils::read_model(models_path' src/cpp/src/llm/pipeline.cpp                        # == 2
#    两数不等即说明 upstream 新增/删除了从目录构造的 ctor —— 必须人工核对并补 hook 后重跑，禁止直接放行

# 9. OFF 构建不含任何 extension 路由痕迹（D5 / Gate 2 不变量的源码层证据）
cmake -B build_off -DENABLE_OV_EXTENSION=OFF -DCMAKE_BUILD_TYPE=Release \
      -DOpenVINODeveloperPackage_DIR=/tmp/ov_ext/developer_package/cmake . && cmake --build build_off -j$(nproc)   # 0
#    host 内部类型在 hidden visibility 下不进动态符号表 —— 证据必须落在目标文件上
#    目标文件路径按 find 解析，不硬编码 build 子目录层级
# 正向对照：ON 构建同一文件必须非 0，否则 OFF 侧的 0 什么也没证明
OFF_OBJ=$(find build_off -name 'extension_pipeline_probe.cpp.o' | head -1)
ON_OBJ=$(find build_ext -name 'extension_pipeline_probe.cpp.o' | head -1)
test -n "$OFF_OBJ" && test -n "$ON_OBJ" || { echo "object file not found — wrong build dir, NOT a pass"; exit 1; }
nm -C "$OFF_OBJ" | grep -c 'try_create_extension_pipeline'        # OFF：0（空 TU）
strings "$OFF_OBJ" | grep -c 'PIPELINE_GENAI_EXTENSION_DIR'       # OFF：0
nm -C "$ON_OBJ"  | grep -c 'try_create_extension_pipeline'        # ON：>= 1（正向对照）
strings "$ON_OBJ" | grep -c 'PIPELINE_GENAI_EXTENSION_DIR'        # ON：>= 1（正向对照）
grep -c 'OV_GENAI_ENABLE_EXTENSION_ROUTING' src/cpp/src/llm/pipeline.cpp                               # == 2（两处 hook 的 #if）

# 10. ABI 契约头副本一致
diff -q src/cpp/src/extension/include/openvino/genai/pipeline/spi/handshake.h \
        src/cpp/src/llm/extension_abi_contract.h                                                       # 必须无输出

# 11. RTLD_LAZY 的缓解：extension 目标继承 SDL 的 -z now（否则 judgement 2 的代价不成立）
readelf -d build_ext/openvino_genai/libopenvino_genai_extension.so | grep -c 'BIND_NOW'   # 必须 >= 1
```

**Gate 6 通过条件**（逐条二元，缺一不可）：

1. **独立库产出**：`libopenvino_genai_extension.so` 存在，第 1 条导出面计数 **== 0**、`NEEDED genai` **== 1**。
2. **host 不链接 extension**：第 2 条两个 `grep -c` **都 == 0**。
3. **单测 + E2E 仍全绿**（D4 硬要求，段二不得回退段一）：第 3 条四条命令 **全部 0**，且 `ext.xml` 用例数 **>= 段一基线**。
4. **路由测试经既有 `LLMPipeline` ctor 通过**：第 4 条退出码 **== 0**，且 `route.xml` 里 `ExtensionRouting.ReportsMissingExtensionLibrary` 与 `ExtensionRouting.FallsBackToReadModelErrorWithoutPipelineYaml` 必须是 **passed**（不是 skipped）；其余 3 条（`DISABLED_` 前缀 + `GTEST_SKIP`）为 skipped 可接受。**只有 `ReportsMissingExtensionLibrary` 能证明 hook 存在** —— (c′) 在没有 hook 时同样会通过（`read_model` 本来就抛同一句），它只证明 hook 在无 yaml 时返回 `nullptr` 且不会误触发。**本门禁不证明 R2/R5**：`DISABLED_` 三条以 `GTEST_SKIP` 记 skipped，路由真正发生（R2）与 adapter 拒绝非法输入（R5）在 Gate 6 内**没有任何断言**。R2/R5 的证据来自 Phase 4/5 的 E2E 与后续手工验证，PR 描述里必须单列这两项未自动验证。
5. **符号闭包门禁绿**：第 5 条 `ext_missing.txt` 行数 **== 0**、自检 **>= 1**；`--no-undefined` 已加在 `openvino_genai_extension` 的 `target_link_options`（`if(NOT APPLE)`）。
6. **公共头零改动**：第 6 条在 `BASE_REF` **非空**（命令里的 `:?` 未触发）且 `git diff --stat "$BASE_REF"...HEAD -- src/cpp/include/` **输出为空**时通过。空 `BASE_REF` 会退化成 worktree-vs-index（提交后恒为空），门禁静默失效 —— 因此 `BASE_REF` 为空即判未通过。D19 的判据，非空即不通过。
7. **StreamerVariant 身份**：第 7 条 `== 1` / `== 0`。
8. **hook 落点完整**：第 8 条两个计数相等且 **== 2**；不等即视为未通过（不得"新 ctor 与本计划无关"地跳过）。
9. **OFF 零痕迹**：第 9 条构建 0 error、OFF 的 `.o` 符号计数与 `strings` 计数 **都 == 0**、ON 正向对照 **都 >= 1**、`#if` 计数 **== 2**。缺一即不通过（只看 OFF 那两个 0 不构成证据；不得改用 host 动态符号表查内部类型，hidden visibility 下恒为 0）。
10. **ABI 副本一致**：第 10 条 `diff` 无输出。
11. **BIND_NOW 生效**：第 11 条 **>= 1**。为 0 说明 extension 目标没继承 `fork_ov/cmake/developer_package/compile_flags/sdl.cmake` 的 `-z now`，此时 §6.4.1 判断 2 里「符号闭包是唯一保证」的表述才生效 —— 不得当作通过。

**决策点**：若第 5 条 `comm` 非空，说明 extension 确实需要 host 的 hidden 符号 → **停止并回报**，由用户决定是否新建 genai dev_api。**禁止**私自给 upstream 公共头加导出宏。

**回退路径**：任一条失败且本 Phase 内修不掉时，把 `extension/CMakeLists.txt` 退回 2.5 的段一形态 + 删除 host 侧四个文件（`extension_pipeline_probe.{hpp,cpp}`、`extension_abi_contract.h`、`tests/cpp/test_extension_routing.cpp`）+ 撤掉 `scripts/check_extension_abi_contract.py` 与 `pipeline.cpp` 的两处 hook+ 撤掉 `src/cpp/CMakeLists.txt` 的指纹定义块与 `ENABLE_OV_EXTENSION` 的 `target_compile_definitions`、以及 `tests/cpp/CMakeLists.txt` 的 `target_compile_definitions(${TEST_TARGET_NAME} ...)` 块，回到段一交付形态；`doc/migration-notes.md` 登记「段二未落地」，**不得**把 Gate 6 标为通过。

### Phase 7 — 文档、AGENTS.md、旧目录清理（2 天）

Phase 7 是三件事，顺序不可换：先把 extension 的规则固化成文（7.1 / 7.2），再删旧路径（7.3），最后跑全量验收（§5）。文档先行的原因是 7.3 的删除判据（`doc/migration-notes.md` 的未迁清单）与 §5 的 A4/A10 口径都要引用文档里的登记项。

#### 7.1 extension/AGENTS.md

新文件 `src/cpp/src/extension/AGENTS.md`，**只覆盖 `src/cpp/src/extension/**`**，不替代 fork_genai 根目录的 `AGENTS.md`。内容来源 = `openvino.pipeline.mx/AGENTS.md`（构建命令、依赖方向、代码风格、错误处理、模块开发流程、测试分级、关键规则）+ `CLAUDE.md`（输出规范、循环暂停、静默原则），去重后改写为 extension 语境。

必须包含以下 12 个章节，逐条不得遗漏：

| 章节 | 内容要点 | 与 pipeline.mx 版本的差异 |
|---|---|---|
| 1. 适用范围 | 仅 `src/cpp/src/extension/**`；与 upstream genai 规则冲突时 **upstream 优先** | 新增（明确优先级） |
| 2. 构建与测试 | `-DENABLE_OV_EXTENSION=ON`；两个 CI workflow；**无 CTest**，直接跑 `./tests_genai_extension` | 改写（pipeline.mx 用 ctest） |
| 3. 命名空间 | `ov::genai::pipeline` / `ov::genai::modeling`；**禁止** `ov::pipeline` | 改写（D17） |
| 4. 依赖方向红线 | `engine ↛ facade`；`modules ↛ facade`；`modeling ↛ facade`；**extension ↛ adapters/backend_genai_pkg**；**extension ↛ runtime_extension** | 新增后两条（D2/D3） |
| 5. 模块白名单 | 附录 A 的 6 项；新增模块必须同时提交 asset-free 单测 + 更新 `check_module_registry.py` | 新增（D13） |
| 6. 代码风格 | 沿用 pipeline.mx：C++17、120 列、4 空格、`m_` 前缀、`#pragma once`、`if`/`for` 一律带花括号 | 保持 |
| 7. 错误处理 | 只用 `PipelineException` / `YamlParseException` / `ModuleNotFoundError` / `BackendError`；**C 边界函数必须 `noexcept`** | 新增 C 边界规则 |
| 8. 日志 | `PIPELINE_INFO/WARN/ERR/DEBUG`；`print_static_config()` 为用户可见输出例外 | 保持 |
| 9. CMake | **禁止 GLOB**（`src/` 侧）；源列表显式列在 `CMakeLists.txt` 或 `sources.cmake`；extension 子目录挂载点说明 | 改写 |
| 10. 测试 | 4 类（unit / module / modeling / e2e）；skip 门禁（skip == baseline）；`EXTENSION_TEST_DATA_DIR` | 新增 skip 门禁 |
| 11. 版权与许可 | `// Copyright (C) 2026 Intel Corporation` **+ `SPDX-License-Identifier: Apache-2.0`** | 改写（见下方决策） |
| 12. 非目标 | §1.1 的 Non-Goals 清单原样搬入 | 新增 |

**版权规则（终裁）**：pipeline.mx 的规则是"加 Copyright 头，不加 SPDX"；fork_genai 全仓是 `Copyright (C) 20XX Intel Corporation` + `SPDX-License-Identifier: Apache-2.0`。extension 落在 fork_genai 树内，**必须与 fork_genai 一致（加 SPDX）**，否则 upstream lint 失败。`extension/AGENTS.md` 第 11 章按此写，不得引用 pipeline.mx 的"无 SPDX"规则。

**写作约束**：AGENTS.md 每条规则都要可执行（给出命令或路径），不写"应尽量"这类软约束；篇幅控制在 200 行内，细节外链到 `doc/`。

#### 7.2 doc/ 迁移

从 pipeline.mx `doc/` 迁入并改写，落盘到 `src/cpp/src/extension/doc/`：

| 源 | 目标 | 更新内容 |
|---|---|---|
| `doc/architecture.md` | `extension/doc/architecture.md` | 命名空间改为 `ov::genai::pipeline`、target 结构（`openvino_genai_extension_obj` → `openvino_genai_extension`）、与 host 的关系（dlopen + SPI） |
| `doc/module-guide.md` | `extension/doc/module-guide.md` | 模块白名单 6 项、`register_builtin_modules()` 注册流程、`utils::resolve_model_path()` 模型路径规则保留 |
| `doc/pipeline-guide.md` | `extension/doc/pipeline-guide.md` | YAML 契约保留；所有 include 路径改为 `openvino/genai/pipeline/` |
| `doc/consumer-guide.md` | `extension/doc/consumer-guide.md` | 下游链接 `openvino::genai::extension`（段二）；段一的 `openvino_genai_obj` 合并形态标注为历史 |
| —（新建） | `extension/doc/migration-notes.md` | **新建**：记录 D1–D23 决策、未迁清单（D15 的 9 个 harness 测试、D18 的 `hf_bpe_tokenizer_builder`）、未了 TODO、A5 的 GPU 证据链接 |

**不迁**：`doc/release-package-guide.md`、`doc/genai-facade-guide.md`、`doc/samples*`、`doc/api-versioning.md` —— 这些描述的是 pipeline.mx 自身的交付形态，与 extension 无关。

`migration-notes.md` 是 7.3 的删除判据来源之一（未迁清单），也是 §5 A4/A10 的口径出处，必须在本 step 落盘，不能留到删完再补。

#### 7.3 删除旧 experimental 目录

**语义**：旧 `src/**/experimental/` 的删除是**两条 commit**，不是一条无条件删除（D5 / D22）。

| commit | 内容 |
|---|---|
| C1（Phase 3 结束时） | **导入** commit：把 dev 分支内容以新布局落盘到 `extension/`，**允许**旧的 `src/cpp/src/experimental` 暂存 |
| C2（本 step） | **删除** commit：删掉 C1 导入后残留的旧路径 |

**关键规则：删除集合必须按【路径】匹配**（Phase 1.2 的 `$FILES` 与 Phase 1.1 导入 commit 的 diff），**不得**用 `git ls-files | grep experimental`。upstream OpenVINO 自身有 **141 个 `experimental*` 资产**会被这类命令一并删除：Detectron 算子族（`src/core/include/openvino/op/experimental_detectron_*.hpp`、`src/core/src/ops/`、`src/core/reference/`、shape-inference）、Python `openvino.experimental` 包、GPU/CPU/template 插件的 `experimental_*` 实现、`docs/` 与 `src/frontends/onnx/`。一条 grep 管道会把 `libopenvino` 的 runtime 组件全部 `git rm` 掉。

**fork_genai 侧**（旧路径在 master 上不存在，因此先探测再删，不要凭假设 `rm`）：

```bash
cd fork_genai
# 先看 C1 之后到底还残留什么
git ls-files | grep -E 'experimental|flashvsr_pipeline|test_experimental' | tee /tmp/legacy_paths.txt

# 只删实际存在的
if [ -s /tmp/legacy_paths.txt ]; then
  xargs -a /tmp/legacy_paths.txt git rm -r --ignore-unmatch
fi
```

**fork_ov 侧**（必须走四道守卫）：

```bash
cd fork_ov
# 删除集合 = Phase 1.2 的 FILES，按【路径】匹配，不按内容 grep
# 取"本分支引入的路径"用【导入 commit 的父 vs 导入 commit】的 diff，而不是对比 master
IMPORT=$(git log --format=%H --grep='phase1: import experimental path' -1)
[ -n "$IMPORT" ] || { echo "STOP: 找不到 Phase 1.1 的导入 commit，回 §1.1 确认"; exit 1; }
git diff --name-only --diff-filter=A "${IMPORT}^" "$IMPORT" > /tmp/ov_imported.txt
git diff --name-only --diff-filter=D "${IMPORT}^" "$IMPORT" >> /tmp/ov_imported.txt   # 理论上 0（dev 无删除）

# 只保留旧路径（改名前）——即 FILES 里仍是 src/core/experimental 或 src/plugins/intel_gpu/src/experimental 的那批
grep -E '^(src/core/experimental/|src/plugins/intel_gpu/src/experimental/)' /tmp/ov_imported.txt \
  | sed 's#/$##' > /tmp/ov_legacy.txt
wc -l < /tmp/ov_legacy.txt                       # 记录为 OV_LEGACY_EXPECT（应与 Phase 1.2 的 FILES 行数一致）

# 守卫 1：候选清单里不得出现任何 upstream 资产（出现即停止）
grep -E 'experimental_detectron|^docs/|^src/frontends/|^src/bindings/|^src/tests/|^src/core/(reference|shape_inference|src|include|tests)/|^src/plugins/[^/]+/(tests|src/(graph|plugin|nodes))/' \
     /tmp/ov_legacy.txt | tee /tmp/ov_legacy_suspicious.txt
test ! -s /tmp/ov_legacy_suspicious.txt || { echo "STOP: 候选集合混入 upstream 文件，回查 /tmp/ov_imported.txt"; exit 1; }

# 守卫 2：逐个路径必须真的存在且已被 git 跟踪（不存在 = 改名已做过头或清单错）
while read -r p; do
  git ls-files --error-unmatch "$p" >/dev/null 2>&1 || echo "NOT-TRACKED $p"
done < /tmp/ov_legacy.txt | tee /tmp/ov_legacy_missing.txt
test ! -s /tmp/ov_legacy_missing.txt || { echo "STOP: 清单含未跟踪路径"; exit 1; }

# 守卫 3：打印候选清单 + 计数确认（人工过目后再删；CI 下用 OV_LEGACY_EXPECT 自动比对）
cat /tmp/ov_legacy.txt
n_cand=$(wc -l < /tmp/ov_legacy.txt)
echo "candidate count = $n_cand (expect ${OV_LEGACY_EXPECT:?请先按 Phase 1.2 的 FILES 记录期望值})"
[ "$n_cand" = "$OV_LEGACY_EXPECT" ] || { echo "STOP: 候选数与 Phase 1.2 的 FILES 不一致"; exit 1; }

# 守卫 4：删除前把仓库当前的 experimental 相关文件总数记下来（删后复查，防止连带丢文件）
git ls-files | grep -c experimental > /tmp/ov_before_count.txt

# 通过四条守卫后才删除（逐条路径，不用 grep 管道）
xargs -a /tmp/ov_legacy.txt git rm -r

# 删后复查：剩余 experimental 文件数必须 = 删前 - n_cand（即 upstream 的 141 个全部仍在）
after=$(git ls-files | grep -c experimental)
test $(( $(cat /tmp/ov_before_count.txt) - n_cand )) -eq "$after" || echo "STOP: 删除数量与预期不符（$after）"
```

**零残留验证**（删完后；**排除** `"experimental_opset1"` 白名单字符串）：

```bash
grep -rn "ENABLE_OV_EXPERIMENTAL\|ov::experimental\|ov::genai::experimental\|src/experimental" \
     --include=*.cpp --include=*.hpp --include=*.cmake --include=CMakeLists.txt \
     --include=*.yml --include=*.md . \
  | grep -v thirdparty | grep -v '"experimental_opset1"' \
  | tee /tmp/zero_residual.txt
wc -l < /tmp/zero_residual.txt     # 必须 0
```

若残留非 0：说明 upstream 其它代码仍引用旧路径。**停止并回报**，列出引用点；不得静默保留桩代码。

#### Gate 7

```bash
# 1. 零残留
grep -rn "experimental" src/cpp/src src/cpp/CMakeLists.txt cmake/ | grep -vi "thirdparty" | wc -l   # 0
# 2. 两个 workflow 仍绿（删除后重跑 Workflow A + Workflow B）
# 3. 文档存在性
test -f src/cpp/src/extension/AGENTS.md && test -f src/cpp/src/extension/doc/migration-notes.md
# 4. 全量验收（见 §5）
```

Gate 7 四项全过才允许进入最终验收；第 2 项的 GPU 侧允许 pending（D7：Workflow B 非 required check），但结果需在 PR 描述留 run 链接。

---

## 5. 最终验收

十一条，每条都是二值判断：命令 exit code / 输出为空 / 计数相等。任一不满足即不放行。

| # | 验收标准 | 具体命令 | 通过条件 |
|---|---|---|---|
| A1 | GenAI 带 extension 能 build | `cmake -B b -DENABLE_OV_EXTENSION=ON ... && cmake --build b` | 0 error |
| A2 | Runtime 带 extension 能 build | 同上（`fork_ov`） | 0 error |
| A3 | 迁入的全部单测通过 | `./tests_genai_extension --gtest_output=xml:ext.xml` | exit 0；skip 计数 **== baseline（严格相等）** |
| A4 | **迁入的** FlashVSR 测试通过 | `./tests_genai_extension --gtest_filter="*FlashVsr*"` | exit 0；**skip == 0**（9 个 harness 依赖测试按 D15 不迁，不计入本项） |
| A5 | FlashVSR E2E 通过 | `./tests_genai_extension --gtest_filter="*FlashVsrPipelineE2E*"` | exit 0；skip == 0；**CPU（Workflow A）与 GPU（Workflow B）各一次** |
| A6 | OFF 零侵入 | `diff <(find /tmp/genai_off -type f -not -path '*/share/install_manifest*' \| sed 's#^/tmp/genai_off/?##' \| sort) <(find "$MASTER_PREFIX" -type f \| sed "s#^$MASTER_PREFIX/?##" \| sort)` | 空 |
| A7 | 方向红线 | `python3 check_architecture.py` | exit 0（含 R-E1..R-E4） |
| A8 | 模块白名单 | `python3 check_module_registry.py` | exit 0（正负向都验） |
| A9 | 符号闭包（段二） | Gate 6 的 mangled 版脚本（`--format=just-symbols` + `c++filt` 后再比对） | 空（否则触发 D17 决策点）；另须 `-Wl,--no-undefined` 链接通过 |
| A10 | 无外部 harness 依赖 | `grep -rn "ovmx_modeling_harness\|FLASHVSR_HARNESS_DATA_DIR" src/cpp/src/extension` | 0 行 |
| A11 | 公共头零改动 | `git diff --stat <base> -- src/cpp/include/` | 空（D19：`ov::genai` 不新增任何公共 API；`pipeline.yaml` 转向完全发生在 `.cpp` 层） |
| A12 | `utils/hf_bpe_tokenizer_builder` 不存在 | `test ! -f $EXT/src/utils/hf_bpe_tokenizer_builder.cpp`（同理 `.hpp`） | 两个文件均不存在（D18：`utils/` 落盘 11 文件，`.cpp` 5 个） |

**A3 的测试范围口径**（附录 B.1a 的落地处）：

- **明确剔除 1 个用例**：`Unit_TypeConversion.LegacyPerformanceDumpEnvVarIsIgnored`（dev `tests/cpp/experimental/test_type_conversion.cpp:149-163`）。迁移后两个断言方向相反、不可能同时成立（master 认 `DUMP_PERFORMANCE`、不认 `OV_GENAI_EXP_*`）。处置 = **从迁入源文件中删掉该 `TEST(...)` 块**，不是 `DISABLED_` —— `DISABLED_` 仍会进 `--gtest_list_tests` 与 skip 统计，破坏"skip 严格等于 baseline"。
- **禁止静默禁用的 4 个文件**：`test_pipeline_engine.cpp` / `test_module_context_api.cpp` / `test_tensor_utils.cpp` / `test_yaml_cfg_auto_padding.cpp` 必须**全部用例实跑通过**；任一失败 → 停止并逐字回报（用例全名 + 失败断言行号 + 期望/实际 + 该用例依赖实现的来源）。
- **A3 的计数自检**：
  ```bash
  ./tests_genai_extension --gtest_list_tests | grep -c '^  '     # == 迁入用例总数
  ./tests_genai_extension --gtest_list_tests | grep -c 'DISABLED_' # == 0
  ```

**A6 的两侧归一化**：两侧都必须用同一种归一化（剥离各自 prefix 的 `find` 输出），**不能**用 `cmake --install` 产出的 `install_manifest.txt`（格式不同，必然非空）。

**A5 的双环境要求**：CPU 路径在 Workflow A（hosted `ubuntu-24.04` + `windows-2022`）自动跑；GPU 路径在 Workflow B（self-hosted `Intel-GPU`，`workflow_dispatch` + `run-gpu` 标签触发）跑。GPU runner 未就绪时 Workflow B 不是 required check、不阻塞 merge，但 **A5 的 GPU 证据必须真实取得**：结果手工记录到 `doc/migration-notes.md`，PR 描述附 run 链接。**无 GPU 证据 = A5 未通过**。

**A9 的脚本纪律**：用 `--format=just-symbols` + `c++filt` 后再比对。**不要**用 `awk '{print $NF}'`（会取到解构后签名的末尾 token，恒为空）；**也不要** `sed 's/^_*//'`（剥掉 `_Z` 前缀会让 `c++filt` 无法 demangle，同样恒为空）。比对基准 = `ov::genai::pipeline::*` 前缀集合（D21）。

**A10 与 A4 的关系**：A10 是静态保证（代码里不存在 harness 引用），A4 是动态保证（实际跑起来 skip==0）；两者都要过，不能互相替代。

**A11 与 A6 的关系**：A6 验的是 OFF 构建产物与 master 逐文件一致（安装面），A11 验的是 `src/cpp/include/` 零 diff（源码面）。A11 是 A6 的必要条件但更严格：A6 允许 share 目录下的 manifest 差异，A11 一个字节都不许变。

---

## 6. Commit 规范

每个 Phase 一条 commit（Phase 7 的删除单独一条），格式固定：

```
phase<N>: <一句话>

- 变更要点 1
- 变更要点 2

Gate <N>: <命令> -> <结果摘要>
```

约定：

- `N` 取 `0..7`，前缀固定为 `phase0:`、`phase1:`、…、`phase7:`；不得出现 `phase1.2:`
- 每条的最后一个空行段落必须记录该 Phase 的 Gate 命令与结果摘要（不是"见 CI"）
- Phase 7.3 的删除单独一条：`phase7: remove legacy experimental trees`；与文档那条（`phase7: docs and AGENTS.md`）分开
- **Phase 6 的 commit message 必须单列两小节**：「零公共 API 增量」（D19）与「host 内部转向」（D23/D19 的 `LLMPipeline` ctor body 探测 + `m_pimpl` adapter 方案），前者说明 `src/cpp/include/` 为何零改动，后者说明路由逻辑落在哪个 `.cpp`、为何不是公共 API

---

## 7. 执行顺序总览与依赖

```text
Phase 0 (基线)
   │
   ├─> Phase 1 (fork_ov: ov runtime extension)  ─┐
   │                                             │  并行
   ├─> Phase 2 (fork_genai: genai 骨架)         ─┘
   │                                             │
   │        (1 与 2 都完成才能开始 3)            ▼
   └────────────────────────────────────> Phase 3 (搬迁 / C1 导入 commit)
                                                  │
                                                  ▼
                                          Phase 4 (测试迁移：4 个批次可并行)
                                                  │
                                                  ▼
                                          Phase 5 (门禁 / CI)
                                                  │
                                                  ├─> [可交付点：段一]
                                                  ▼
                                          Phase 6 (独立库 + SPI)  ← 6.3 决策点
                                                  │
                                                  ▼
                                          Phase 7 (文档 / 清理 / C2 删除 commit)
                                                  │
                                                  ▼
                                          最终验收 (§5 的 A1..A12)
```

**依赖规则**：

| 边 | 类型 | 理由 |
|---|---|---|
| 0 → 1, 0 → 2 | 硬依赖 | 基线 commit 是所有 Phase 的 `<base>` |
| 1 → 3 | 硬依赖 | Phase 3 的 `$FILES` 与选源表需要 fork_ov 侧路径已就位 |
| 2 → 3 | 硬依赖 | 搬迁目标树（`extension/`）由 Phase 2 建立 |
| 3 → 4 | 硬依赖 | 测试迁移必须以 C1 导入后的实盘为准 |
| 4 → 5 | 硬依赖 | Gate 5 的 CI 跑的是 Phase 4 迁入的测试 |
| 5 → 6 | 硬依赖 | 段二切换的前提是段一全绿（D4） |
| 6 → 7 | 硬依赖 | 删除前必须确认 SPI 闭包稳定（A9 的结果决定 6.3 是否回退） |

**并行机会**：

- **Phase 1（fork_ov）与 Phase 2（fork_genai 骨架）完全可并行**：两条分支、两个仓库，无共享文件
- Phase 4 的 4 个批次（unit / module / modeling / e2e）可并行
- Phase 7 的 7.1（AGENTS.md）与 7.2（doc/）可并行；**7.3 必须串行在这两者之后**（删除判据引用 `migration-notes.md` 的未迁清单）

**不可并行点**：Phase 6.3（SPI 切换）与 Phase 7.3（删除）不得交叉——A9 未定论时删旧路径会让问题无法二分定位。

**执行顺序的三条纪律**：

1. **不跳步**：Phase N 的 Gate 未全过，不开始 Phase N+1。例外只有 Phase 1‖2 这一对，以及 Phase 4 的批次内并行。
2. **基址固定**：所有 `git diff <base>` 的 `<base>` 是 Phase 0 记录的基线 commit，不在中途改基准（否则 A6/A11 的 diff 不可比）。
3. **可回退**：Phase 6 的 6.3 决策点若判定 A9 不满足（闭包非空），回退到段一形态并记录；Phase 7.3 的删除是单一 commit，回退用 `git revert`，不做手工恢复。
<!-- Copyright (C) 2026 Intel Corporation -->

## 8. 执行检查单

> 用途：回答"计划执行到哪一步"。**每个 step 一行**，Gate 单独一行。执行时逐项勾选，未勾选的不得进入下一 Phase。
> step id 与正文小节号一一对应（`P0.3` ↔ Phase 0 表内 0.3；`P3.2-B1′` ↔ §3.2 的 B1′ 步骤）。

### Phase 0 — 分支与基线
- [ ] **P0.1** fork_genai 从 master 新建 `extension_path_genai`
- [ ] **P0.2** fork_ov 从 master 新建 `extension_path_ov_rt`
- [ ] **P0.3** fork_ov master（`ENABLE_OV_EXTENSION=OFF`）构建 + install + `--component developer_package`
- [ ] **P0.4** fork_genai master 构建 + install（指向 0.3 的 developer_package）
- [ ] **P0.5** 产出 `master_install_manifest.txt`
- [ ] **P0.6** 记录两仓 master `git rev-parse HEAD`
- [ ] **Gate 0** 两条分支、`/tmp/ov_base/developer_package/cmake` 存在、manifest 行数 > 0、baseline 文件 2 行

### Phase 1 — Runtime Extension（fork_ov）
- [ ] **P1.1** `git merge --squash experimental_path_ov_rt`，人工解决 6 组冲突
- [ ] **P1.1-G** Gate 1.1：工作区干净、52 个新增文件全在、master 改动未回退
- [ ] **P1.2** `git mv` 两处目录 + 全量 sed 改名映射（13 条）
- [ ] **P1.2-M** 两处人工复核：`"experimental_opset1"` 字符串保留、`cm_sdpa_common.hpp.patch` 内联
- [ ] **P1.3** 零残留 grep（`/tmp/exp_residual.txt` == 0 行）
- [ ] **P1.4** CMake 接线核对（features / core / GPU / opset / OpenVINOExtension.cmake）
- [ ] **P1.5** 测试注册（8 个文件）+ GPU 单测路径核对
- [ ] **Gate 1** OFF 零符号 / ON 导出符号 / 标记文件 / `ov_core_unit_tests` 全 PASS

### Phase 2 — GenAI Extension 骨架（fork_genai）
- [ ] **P2.1** `cmake/features.cmake` 增加 `ENABLE_OV_EXTENSION`（line 13 后）
- [ ] **P2.2** `src/cpp/CMakeLists.txt:6` 后加 glob 过滤
- [ ] **P2.3** `src/cpp/CMakeLists.txt:327-329` 区域挂载 extension 子目录 + FATAL_ERROR 守卫
- [ ] **P2.4** yaml-cpp submodule（0.8.0）+ `thirdparty/CMakeLists.txt` + 许可证条目（D11）
- [ ] **P2.5** extension `CMakeLists.txt` 骨架（源列表空、per-source `-Werror=undef`、公共头 install）
- [ ] **P2.6** 确认 D18/D19 的范围削减（本 Phase 不预留任何公共头）
- [ ] **Gate 2** OFF 安装清单与 master 完全一致 / ON 能配置构建 / 错误路径 FATAL_ERROR

### Phase 3 — 搬迁（fork_genai，6 天）
- [ ] **P3.1** 基线取用前的 §3.1-0 同名文件裁决回执（38 文件一律 MASTER）
- [ ] **P3.1-T** Step 1：产出 `/tmp/dev_per_file_source_table.tsv` 并审阅（`uncovered_ext_files` == 0）
- [ ] **P3.1-L** Step 2：落盘 (a)/(a2)/(b)/(c)/(c2)/(d)/(d2)/(e)
- [ ] **P3.1-G** 布局对齐门禁（OK-ops / OK-no-core / OK-macro / 19 visibility / 26 flashvsr / 11 utils·4 cpp）
- [ ] **P3.1-V** VAE 模块取 DEV 6 文件 + `extended()` / 无参 `get_spec()` 补齐
- [ ] **P3.2-A0** 限定引用改写（两条 perl，`experimental::` 归零）
- [ ] **P3.2-A1** 裸顶层 namespace 归属确认（`ov::genai::pipeline::facade`）
- [ ] **P3.2-A2** include 路径映射（engine/utils 与 utils 两条正则 + A2 门禁 3 条）
- [ ] **P3.2-3.2a′** 算子引用改写（`openvino/op/extension/` + `ov::op::internal::extension::`）
- [ ] **P3.2-B0** 复制 master 公共头 20 个，迁出 `genai_streamer_types.hpp`（净 +19）
- [ ] **P3.2-B1b′** shape C 折叠（2 个文件：`model_provider.hpp`）
- [ ] **P3.2-B1′** modeling 三层折叠（M3 集合，门禁 (vii)：slurp 残留 == 0）
- [ ] **P3.2-B1** `ov::pipeline` → `ov::genai::pipeline` 陈述式改名
- [ ] **P3.2-B2** 两行相邻形态（含公共头 `exceptions.hpp`）
- [ ] **P3.2-B2′** `safetensors_utils` 幂等空跑（目录不存在时跳过）
- [ ] **P3.2-B2″** 同文件第二个 `pipeline` 块（`model_provider.hpp`）
- [ ] **P3.2-B3** `ov::modeling` → `ov::genai::modeling` 限定引用
- [ ] **P3.2-B4** 其余限定引用（含 B4′ 的 `port_type_check` 两行）
- [ ] **P3.2-B5** 公共头自身 `pipeline/` 前缀改写 + `genai_streamer_types.hpp` 所有权切分
- [ ] **P3.2-before** 花括号 before 快照（单独一次运行）+ 期望集落盘
- [ ] **P3.2b** 机械门禁 a / a1 / a1′ / a2 / b–f 全绿
- [ ] **P3.2c′** logger 归属核对（shim 在位、master `logger.*` 已删、13 个消费者）
- [ ] **P3.3** manifest 生成与 `git ls-files` 一致性
- [ ] **P3.3b** modeling 落盘细节核对
- [ ] **P3.4** polyfill / visibility 头处理
- [ ] **P3.5** 源列表接线（manifest 唯一来源，禁止 GLOB）+ `modeling_provider_bridge_stub.cpp`
- [ ] **Gate 3** 构建通过 / 符号导出 / 反向依赖红线 / R14 `openvino::core::dev` 探测（正反两例）/ OFF 零差异

### Phase 4 — 测试迁移与 skip 门禁（4 天）
- [ ] **P4.1** `data.mx` submodule 挂到 `src/cpp/src/extension/tests/test_models`（D6）
- [ ] **P4.2a** 批次 a：14 个 dev 测试落盘（含 `test_type_conversion.cpp` 删 1 用例）
- [ ] **P4.2b** 批次 b：engine 测试（排除 5 个 D2 依赖项 + `fake_provider.cpp`）
- [ ] **P4.2c** 批次 c：模块测试（6 项白名单对应）
- [ ] **P4.2d** 批次 d：unit 测试（modules / samples）
- [ ] **P4.3** `tests/CMakeLists.txt` 显式列名（禁止 GLOB、不链 `openvino::genai`）
- [ ] **P4.4** E2E（CPU + GPU 各一次，5 个合成用例）
- [ ] **P4.5** skip baseline（CPU / GPU / E2E 三份）+ `check_test_skip_baseline.py`
- [ ] **Gate 4** 单测全绿 / skip 严格等于基线 / E2E skip == 0 / 无 harness 路径泄漏

### Phase 5 — 门禁与 CI（2 天）
- [ ] **P5.1** `check_architecture.py` 迁移与收窄 + `literal_gate_common.py`（D12）
- [ ] **P5.1-A** facade 禁令判据 = include 路径（三种写法的 DENY/ALLOW + 上游 `llm_pipeline.hpp` 放行）
- [ ] **P5.1-B** `port_type_check.cpp` 专用门禁（含 `StreamerVariant` 身份断言）
- [ ] **P5.1b** `check_module_registry.py` 规格落地
- [ ] **P5.2** 模块注册表白名单门禁（6 个类名，D13）
- [ ] **P5.3** CI Workflow A：CPU-only（ubuntu-24.04 + windows-2022）
- [ ] **P5.4** CI Workflow B：Intel GPU（self-hosted，**非 required check**）
- [ ] **P5.5** fork_ov 侧 CI 回归保护
- [ ] **P5.6** D19 专属门禁（公共头零改动 / probe 只在 .cpp / host 不链 extension）
- [ ] **Gate 5** 本地模拟通过 / 负向测试必须失败 / 两个 workflow 绿（GPU 可跳过阻塞）

### Phase 6 — 独立 SHARED 库 + SPI（5 天，D4 段二）
- [ ] **P6.1** C 握手网关（`spi/handshake.h`，`ov_genai_query_extension`，ABI major/minor）
- [ ] **P6.2** 显式模块注册（不依赖静态初始化）
- [ ] **P6.3** `openvino_genai_extension_obj` + 独立 `SHARED`（禁止链 `openvino_genai_obj`、禁止定义 `openvino_genai_EXPORTS`）
- [ ] **P6.3b** `extension.map` 与符号可见性（D21：基准 = `ov::genai::pipeline::*`）
- [ ] **P6.3-bis** `StreamerVariant` mangled 身份门禁（`N2ov5genai15StreamerVariantE` ≠ `N2ov5genai8pipeline…`）
- [ ] **P6.4.1** host 侧 probe：`src/cpp/src/llm/extension_pipeline_probe.{hpp,cpp}` + `pipeline.cpp` ctor body 挂钩（**早于 `read_model()`**）
- [ ] **P6.4.2** adapter 契约翻译（`AnyMap` ↔ `DecodedResults`；不支持键抛 `PipelineException`）
- [ ] **P6.4.3** 不引入 `ExtensionManager`：句柄由 adapter 独占持有（`m_so` 先于 `m_handle` 声明）
- [ ] **P6.5** 路由行为规格（D20：经既有公共 ctor 进入）
- [ ] **Gate 6** 独立库产出 / host 不链接 extension / 单测+E2E 仍全绿 / 路由测试通过 / 符号闭包绿 / 公共头零改动

### Phase 7 — 文档与清理（2 天）
- [ ] **P7.1** `src/cpp/src/extension/AGENTS.md`
- [ ] **P7.2** `doc/` 迁移（architecture / module-guide / pipeline-guide / migration-notes）
- [ ] **P7.3** 删除旧 experimental 目录（四条守卫 + 路径匹配 + `OV_LEGACY_EXPECT`）
- [ ] **Gate 7** 零残留 / 两个 workflow 仍绿 / 文档存在性 / §5 全量验收 A1–A12

### 当前状态
- 分支 `extension_path_ov_rt` / `extension_path_genai` **尚未创建**（实测）；两仓 `src/**/extension/` 均不存在。
- 本检查单**全部未勾选**。实施未启动。


---

## 附录 A — 模块白名单（D13）

**来源**：`samples/config_yaml/flashvsr_v1_1_tiny/*.yaml` 实际引用的模块。

**选源口径（D16）**：模块与 FlashVSR modeling 取 **`fork_genai:experimental_path_genai`（dev）**；engine / utils / facade 取 pipeline.mx master。dev 与 master 的目录名不同，下表把两侧路径都给出来，**执行时一律以 dev 列为准**。三处口径（本表 dev 列、A′.1 的 `ALLOW_DIRS`、§3.1 Step 2 的 `cp`）必须同时成立，任何一处改成 master 都违反 D2。

| # | dev 实际路径（**取这个**） | master 路径（参考） | 注册类名 | 说明 |
|---|---|---|---|---|
| 1 | `modules/io/md_io.{cpp,hpp}` | 同路径 | `ParameterModule`, `ResultModule` | 注册在 `md_io.cpp:14-15` |
| 2 | `modules/generation/denoiser_loop_module/` | 同路径 | `DenoiserLoopModule` | 含 `models/flashvsr.{cpp,hpp}` |
| 3 | `modules/generation/vae_decoder_module/`（**dev 的 6 文件版**） | 同路径但 **19 个文件**（多 `models/{autoencoder_kl,autoencoder_kl_wan,minimax_h3,minimax_h3_video_vae,wan21,zimage}.*` + `sources.cmake`） | `VAEDecoderModule` | 含 `models/flashvsr*`、`models/flashvsr_tc_decoder*`。D2 只迁 FlashVSR；master 独有的 3 个模型分支（zimage/wan21/minimax_h3）与 `autoencoder_kl*` 一律**不迁**，逐文件门禁见 A′.1 的 `DENY` |
| 4 | **`modules/preprocess/video_preprocess_module/`** | `modules/preprocess/vision_preprocess_module/` | `VideoPreprocessModule` | **目录名不同**；含 `models/flashvsr.{cpp,hpp}` |
| 5 | —（dev **不存在**） | `modules/utility/loop_module/` | `LoopModule` | **必须从 master 补** |
| 6 | **`modules/utility/models/flashvsr/video_geometry.hpp`** | `modules/utility/flashvsr/video_geometry.hpp` | *(非 module，helper)* | **路径不同** |

**VAEDecoderModule 取 dev 的 6 个文件**：`vae_decoder_module.{cpp,hpp}` + `models/flashvsr.{cpp,hpp}` + `models/flashvsr_tc_decoder.{cpp,hpp}`。落盘后 `manifest.txt` 中以 `src/modules/generation/vae_decoder_module/` 开头的行必须恰为 **6** 行。master 的同名目录是 19 文件版，其额外的模型分支由 A′.1 的 `DENY` 作为第二道闸拦截。

**6 项之间的头文件引用关系（影响 manifest 闭包，实测）**：
`modules/preprocess/video_preprocess_module/video_preprocess_module.cpp:9` include `"models/flashvsr.hpp"`（相对路径）→ 白名单第 4 项的 `models/flashvsr.*` **必须一起迁**，否则 `gen_manifest.py` 的相对 include 解析会漏掉它。同理 `denoiser_loop_module/models/flashvsr.*`、`vae_decoder_module/models/flashvsr*.{cpp,hpp}` 也由各自的模块 `.cpp` 相对 include。

**dev 的模块目录内没有 `sources.cmake`**（实测 0 个）。因此 extension 的模块源必须由 A′.1 的 `manifest.txt` 提供，**不得**依赖 `sources.cmake`。

**不迁**（明确记录）：
- `modules/sink/save_video_module/` —— FlashVSR YAML 未接线（仅注释提及）
- `modules/preprocess/video_frame_file_source_module/` —— FlashVSR YAML 未引用
- `modules/**/image_preprocess_module.*` —— 与 `video_preprocess_module` 同目录但注册另一个类，会污染注册表
- 其余 ~30 个模块目录（`llm_infer_*`、`minicpmo_*`、`audio_*`、`asr_*`、`text_to_speech`、`speculative_decoding`、`vae_encoder` 等）

**门禁（D13）**：`check_module_registry.py` 的 `ALLOWLIST` 必须与"实际注册类名集合"**严格相等**。

**实测注册集合（dev 分支，`git grep PIPELINE_REGISTER_MODULE` 取证）**：
```
modules/io/md_io.cpp:14                          ParameterModule
modules/io/md_io.cpp:15                          ResultModule
modules/generation/denoiser_loop_module/...cpp:18 DenoiserLoopModule
modules/generation/vae_decoder_module/...cpp:13   VAEDecoderModule
modules/preprocess/video_preprocess_module/...cpp:16 VideoPreprocessModule
```
加上 master 侧 `modules/utility/loop_module/loop_module.cpp:86` 的 `LoopModule` → **共 6 个类名**：`ParameterModule`、`ResultModule`、`DenoiserLoopModule`、`VAEDecoderModule`、`VideoPreprocessModule`、`LoopModule`。

`modules/utility/models/flashvsr/video_geometry.hpp` **不含注册**，只是 helper —— 白名单 6 项 ≠ 6 个注册类，执行时不要混淆。执行时仍须 `grep -rn "PIPELINE_REGISTER_MODULE" extension/src/modules` 复核，不要用上表猜。

---

## 附录 A′ — 文件清单（脚本生成）

**规则**：A′ 的文件集**不手写**，由 `gen_manifest.py` 生成并落盘为 `manifest.txt`；`manifest.txt` 是 CMake 的唯一输入。手写近似计数会让 §3.3 的 `diff /tmp/expected_manifest.txt` 无法执行，也会让计数与树实际内容漂移。

**实测文件计数（用于 sanity check）**：

| 目录 | .cpp 数 |
|---|---|
| `engine/` 总 | **37** |
| ├ `engine/core/` | 8 |
| ├ `engine/registry/` | 5（含 **`provider_module_cache.cpp`**，保留） |
| ├ `engine/schema/` | 3 |
| ├ `engine/environment/` | 1 |
| ├ `engine/plugin/` | 2 |
| ├ `engine/backend/` | 5（`modeling_provider_bridge.cpp` 被排除 → 落盘 **4** 个来自 master + 1 个新增 stub `modeling_provider_bridge_stub.cpp` = **5**，见 A′.4 与附录 D R16） |
| └ `engine/utils/` | 12（`.cpp` 计数） |
| `loaders/` | **0（不迁）** |
| `utils/` | **5**（`ls src/cpp/src/utils/*.cpp` 实测 **9** 个，减 `genai_hidden_symbols_shim.cpp`（D8）+ `genai_safetensors_compat.cpp`、`model_ir_resolver.cpp`（D6 连带）+ `hf_bpe_tokenizer_builder.cpp`（D18）→ 落盘 **5** 个 `.cpp` 与 **6** 个 `.hpp` = **11 文件**。算式：18 − 4 − 1 − 2 = 11；9 − 4 = 5，9 − 3 = 6。本表每行都是 `.cpp` 数，**不是文件总数**；`engine/utils/` 另有 dev 的 12 个 + B0 迁入的 `genai_streamer_types.hpp` 1 个） |
| `safetensors_utils/` | **0（不迁）** |
| `modeling/layers/` | 4 |
| dev `modules/`（白名单内） | 11（`io` 1 + `denoiser_loop_module` 2 + `vae_decoder_module` **3** + `video_preprocess_module` 2 + master 的 `io` 2 + `loop_module` 1 = 11；其中 `vae_decoder_module` 是 dev 的 3 个 `.cpp` + 3 个 `.hpp`，不是 master 的 18 文件版） |
| dev `modeling/models/flashvsr/` | 26 |
| dev `tests/` | 14 |
| 公共头（B0 复制 20 文件 − 1 迁出 = 19，+ dev 3） | 22（.hpp） |

### A′.1 manifest 生成脚本（唯一权威来源）

**文件集的定义**：curated 目录 allowlist `find` 减去 denylist，**不是** `#include` 闭包。闭包只跟踪 include，没人 include 的 `.cpp` 永远进不了 manifest（`engine/`、`utils/`、`modeling/`、`tools/` 下的 `.cpp` 会全部缺失）；旧实现的 `INCLUDE_RE` 只放行 `openvino/genai/`、`pipeline/`、`experimental/` 与无斜杠 include，master 内部的 `engine/`、`utils/`、`modeling/` 前缀全被丢弃；相对 include（`"models/flashvsr.hpp"`、`"flashvsr.hpp"`）解析失败后被静默跳过。因此闭包只保留为**审计**函数（断言没有可达的禁区头），**不参与**文件集决策。

`src/cpp/src/extension/scripts/gen_manifest.py`：

```python
#!/usr/bin/env python3
"""Generate the authoritative source manifest for the genai extension tree.

File set  = ALLOW_DIRS (recursive find of *.cpp/*.hpp/*.h)  -  DENY (globs).
Closure   = audit only: asserts no forbidden header is *reachable* from the
            manifest's translation units. It never adds or removes files.

Output: manifest.txt (sorted, repo-relative to src/cpp/src/extension).
"""
import fnmatch, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]     # src/cpp/src/extension

# --- curated allowlist: every directory that contributes compiled sources ---
ALLOW_DIRS = [
    "src/engine", "src/utils", "src/facade",
    "src/modules/io",
    "src/modules/generation/denoiser_loop_module",
    "src/modules/generation/vae_decoder_module",
    "src/modules/preprocess/video_preprocess_module",
    "src/modules/utility/loop_module",
    "src/modules/utility/models/flashvsr",
    "src/modeling/ops", "src/modeling/weights", "src/modeling/layers",
    "src/modeling/utils",
    # ↑ 注意：ops/ 必须含 ops_moe.hpp（master ops.cpp:5 的硬依赖）；weights/ 必须含 quantization_config.hpp
    "src/modeling/models/flashvsr",
    # src/engine 已覆盖 src/engine/registry/provider_module_cache.cpp（保留）
    #   与新增的 src/engine/backend/modeling_provider_bridge_stub.cpp（stub），无需额外条目
    "src/tools",                                  # export_bundle_utils only
    "include/openvino/genai/pipeline",            # 22 public headers = (20 B0 copies - 1 relocated) + 3 dev facade
    "include/openvino/genai/pipeline/facade",     # 3 dev facade headers
    "tests",                                      # the 14 migrated dev tests
]
# src/modeling/{builder_context,module,...} lifted to the modeling root
ALLOW_ROOT_GLOBS = ["src/modeling/*.cpp", "src/modeling/*.hpp"]

SUFFIXES = (".cpp", ".hpp", ".h")
DENY = [
    "src/modeling/provider/**",                   # D2: not migrated (A′.4)
    "src/utils/genai_hidden_symbols_shim.cpp",    # D8
    # safetensors 相关的 4 个 utils 文件（只为已放弃的 safetensors_utils 而存在）
    "src/utils/genai_safetensors_compat.{cpp,hpp}",
    "src/utils/model_ir_resolver.{cpp,hpp}",
    # D18: hf_bpe_tokenizer_builder is an HF-json→OV-IR converter with no consumer in the migrated set; use the Python openvino_tokenizers converter if ever needed.
    "src/utils/hf_bpe_tokenizer_builder.{cpp,hpp}",
    # 只排 modeling_provider_bridge.cpp（它 include modeling/provider/**，而 provider/ 不迁）；
    #   src/engine/registry/provider_module_cache.cpp 必须保留（ProviderModuleCache::instance 被 provider_host 调用）
    "src/engine/backend/modeling_provider_bridge.cpp",
    "src/facade/genai_facade_base.hpp",           # includes backend_genai_pkg
    "src/tools/export_flashvsr_ir.cpp",           # has main()
    "include/**/genai_*_pipeline*.hpp",           # other model families
    "include/**/genai_types.hpp",
    "include/**/genai_omni_types.hpp",
    "include/**/backend/**",
    # safetensors_utils / loaders 不迁 → 目录本身也禁止出现（第二道闸）
    "src/safetensors_utils/**",
    "src/loaders/**",
    "src/modeling/loaders/**",
    "**/models/minimax_h3/**", "**/models/wan21/**", "**/models/zimage/**",
    "**/models/qwen3*/**", "**/models/minicpmo*/**", "**/models/gemma*/**",
    # vae_decoder_module 取 dev（6 文件）；master 独有的其它 VAE 分支一律不得出现。
    #   allowlist 里的 `src/modules/generation/vae_decoder_module` 是以 dev 版铺盘的，下面这几条是第二道闸
    #   （万一有人误把 master 目录整份拷进来）。
    "src/modules/generation/vae_decoder_module/models/autoencoder_kl*.{cpp,hpp}",
    "src/modules/generation/vae_decoder_module/models/minimax_h3*.{cpp,hpp}",
    "src/modules/generation/vae_decoder_module/models/wan21.{cpp,hpp}",
    "src/modules/generation/vae_decoder_module/models/zimage.{cpp,hpp}",
    "src/modules/generation/vae_decoder_module/sources.cmake",   # 源列表由 manifest.txt 提供
]

AUDIT_FORBIDDEN = re.compile(
    r"(backend_genai_pkg|genai_pkg_backend_api|genai_adapters|compat/include"
    r"|openvino/genai/omni_pipeline.hpp|ovmx_modeling_harness)")
INCLUDE_RE = re.compile(r'#\s*include\s*[<"]([^>"]+)[>"]')

def denied(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, pat) for pat in DENY)

def collect() -> list:
    files = set()
    for d in ALLOW_DIRS:
        base = ROOT / d
        if not base.is_dir():
            sys.exit(f"missing allow dir: {d}")
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in SUFFIXES:
                files.add(p.relative_to(ROOT).as_posix())
    for pat in ALLOW_ROOT_GLOBS:
        for p in ROOT.glob(pat):
            if p.is_file() and p.suffix in SUFFIXES:
                files.add(p.relative_to(ROOT).as_posix())
    return sorted(f for f in files if not denied(f))

def audit(files) -> None:
    """Closure audit: no forbidden header reachable from any manifest TU."""
    for rel in files:
        if rel.endswith((".cpp", ".hpp", ".h")) is False:
            continue
        text = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        for inc in INCLUDE_RE.findall(text):
            if AUDIT_FORBIDDEN.search(inc):
                sys.exit(f"forbidden include reachable: {rel} -> {inc}")

def main() -> None:
    files = collect()
    audit(files)
    out = ROOT / "manifest.txt"
    out.write_text("\n".join(files) + "\n", encoding="utf-8")
    print(f"{len(files)} files -> {out}")

if __name__ == "__main__":
    main()
```

### A′.2 生成与使用

```bash
cd src/cpp/src/extension
python3 scripts/gen_manifest.py
wc -l manifest.txt                       # 与 A′ 表格的行数一致
sort -c manifest.txt && echo OK-sorted   # 排序稳定（diff 才有意义）
git diff --exit-code -- manifest.txt && echo OK-clean  # 仓库内的 manifest.txt 必须与脚本输出一致
```

**断言（在生成后立即执行；任一不过即 STOP）**：

```bash
cd src/cpp/src/extension
M=manifest.txt

# 1) 六个白名单目录至少各有一行；且 vae_decoder_module 恰为 6 行（dev 6 文件版）
for d in src/modules/io src/modules/generation/denoiser_loop_module \
         src/modules/generation/vae_decoder_module \
         src/modules/preprocess/video_preprocess_module \
         src/modules/utility/loop_module src/modules/utility/models/flashvsr; do
  grep -q "^$d/" "$M" && echo "OK-dir $d" || echo "FAIL-missing $d"
done
grep -cE '^src/modules/generation/vae_decoder_module/' "$M"   # 6

# 2) 模块源合计 11 个 .cpp（见 A′ 表）
grep -cE '^src/modules/.+\.cpp$' "$M"                         # 11

# 3) 禁区一行都不得出现（DENY 已生效的复核）
grep -cE '^(src/loaders|src/safetensors_utils|src/modeling/provider|src/modeling/loaders)/' "$M"   # 0
grep -c 'modeling_provider_bridge\.cpp' "$M"                  # 0（只允许 _stub.cpp）
grep -q 'modeling_provider_bridge_stub\.cpp' "$M" && echo OK-stub-present
grep -c 'genai_hidden_symbols_shim' "$M"                      # 0（D8）

# 4) utils 落盘 11 文件 / 5 个 .cpp（D18；算式 18 − 4 − 1 − 2 = 11，9 − 4 = 5）
grep -cE '^src/utils/' "$M"                                   # 11
grep -cE '^src/utils/.+\.cpp$' "$M"                           # 4
test ! -f src/utils/hf_bpe_tokenizer_builder.cpp && echo OK-no-hf-bpe-builder
grep -c 'hf_bpe_tokenizer_builder' "$M"                       # 0
test ! -f src/utils/hf_bpe_tokenizer_builder.hpp && echo OK-no-hf-bpe-builder-hpp

# 5) 公共头 22（B.4a 是唯一计数出处）
grep -cE '^include/openvino/genai/pipeline/.+\.hpp$' "$M"     # 22
grep -cE '^include/' "$M"                                     # 22（公共头之外不得有 include/ 条目）

# 6) 测试 14、modeling/models/flashvsr 26、modeling/layers 4
grep -cE '^tests/.+\.cpp$' "$M"                               # 14
grep -cE '^src/modeling/models/flashvsr/.+\.cpp$' "$M"        # 26
grep -cE '^src/modeling/layers/.+\.cpp$' "$M"                 # 4
```

**反向核对**：把 `git ls-files` 的树与 manifest 做双向 `comm`，两个方向都必须为空（不多、不少）：

```bash
cd src/cpp/src/extension
git ls-files -- 'src/**/*.cpp' 'src/**/*.hpp' 'src/**/*.h' 'include/**/*.hpp' 'tests/**/*.cpp' \
  | grep -vE '^(src/loaders|src/safetensors_utils|src/modeling/(provider|loaders))/' \
  | grep -vE 'hf_bpe_tokenizer_builder|modeling_provider_bridge\.cpp$|genai_hidden_symbols_shim' \
  | sort > /tmp/on_disk.txt
comm -23 /tmp/on_disk.txt manifest.txt   # 空：manifest 没有引用树外文件
comm -13 /tmp/on_disk.txt manifest.txt   # 空：树里没有漏进 manifest 的文件
```

### A′.3 CMake 消费方式

`manifest.txt` 的每一行都是相对 `src/cpp/src/extension` 的路径。CMake 侧**直接读它**，不写 `file(GLOB ...)`：

```cmake
set(_EXT_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/manifest.txt")
if(NOT EXISTS "${_EXT_MANIFEST}")
  message(FATAL_ERROR "manifest.txt missing; run scripts/gen_manifest.py")
endif()
file(STRINGS "${_EXT_MANIFEST}" _EXT_MANIFEST_FILES)
list(TRANSFORM _EXT_MANIFEST_FILES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(FILTER _EXT_MANIFEST_FILES EXCLUDE REGEX "\\.h(pp)?$")   # 只要编译单元
add_library(openvino_genai_extension_obj OBJECT ${_EXT_MANIFEST_FILES})
```

约束：`manifest.txt` 必须随仓库提交（不是 configure 期生成物），否则构建会依赖本地脚本运行状态。`file(STRINGS)` 是**读取一个明确列名的清单文件**，不属于 AGENTS.md 禁止的 `file(GLOB ...)`：文件集在脚本里被显式 curate，CMake 不做目录扫描。

### A′.4 manifest 之外的跨目录依赖

以下项不在 `ALLOW_DIRS` 的文件集里，但被业务源引用，必须单独提供：

- `src/engine/backend/modeling_provider_bridge.cpp` 被 `DENY` 排除（它 include `src/modeling/provider/**`，而 provider/ 按 D2 不迁）；改由**新增 stub** `src/engine/backend/modeling_provider_bridge_stub.cpp` 提供同名符号，落在 `src/engine` 的 allowlist 内，故无需额外条目。符号形状与 R16 一致。
- `src/engine/registry/provider_module_cache.cpp` **保留**（`ProviderModuleCache::instance` 被 provider_host 调用）。
- `src/engine/utils/genai_streamer_types.hpp` 来自 B0 的迁出动作（从公共头目录移到 `src/engine/utils/`），落在 `src/engine` 内。
- `src/tools/` 里只有 `export_bundle_utils.*` 进 manifest；`src/tools/export_flashvsr_ir.cpp` 自带 `main()`，被 `DENY`。
- `src/modeling/{builder_context,module,...}` 的一批文件被抬到 modeling 根，由 `ALLOW_ROOT_GLOBS` 收集，不属于任何 `ALLOW_DIRS` 子目录。

---

### A′.5 manifest 逐目录预期行数（生成后的对账表）

`gen_manifest.py` 的 `ALLOW_DIRS` 每一项对应下表一行。生成后逐行 `grep -c` 核对，任一行不符即说明 allowlist、`DENY` 或树内容三者之一漂移，必须停下查因，不得改数字迁就。

| `ALLOW_DIRS` 条目 | manifest 行数 | `.cpp` 行数 | 备注 |
|---|---|---|---|
| `src/engine` | 见下方 engine 拆分 | 37 | 含 registry/backend 的保留与 stub |
| ├ `src/engine/backend` | 1 头 + 4 `.cpp` + stub | 5 | `modeling_provider_bridge.cpp` 被 DENY，stub 补位 |
| ├ `src/engine/core` | — | 8 | |
| ├ `src/engine/registry` | — | 5 | 含 `provider_module_cache.cpp` |
| ├ `src/engine/schema` | — | 3 | |
| ├ `src/engine/environment` | — | 1 | |
| ├ `src/engine/plugin` | — | 2 | |
| └ `src/engine/utils` | — | 12 | 另有 B0 迁入的 `genai_streamer_types.hpp` |
| `src/utils` | **11** | **5** | 18 − 4(safetensors_compat+ir_resolver) − 1(shim) − 2(hf_bpe) = 11；9 − 4 = 5（被删 4 个各含 1 个 `.cpp`） |
| `src/facade` | — | — | `genai_facade_base.hpp` 被 DENY |
| `src/modules/*`（白名单） | 白名单 6 项对应的全部文件 | 11 | 模块目录无 `sources.cmake` |
| `src/modeling/{ops,weights,layers,utils}` | — | layers 4 | ops/ 含 `ops_moe.hpp`，weights/ 含 `quantization_config.hpp` |
| `src/modeling/models/flashvsr` | — | 26 | dev 副本 |
| `src/modeling/*.{cpp,hpp}`（`ALLOW_ROOT_GLOBS`） | — | — | 抬到 modeling 根的那批 |
| `src/tools` | — | 1 | 只 `export_bundle_utils` |
| `include/openvino/genai/pipeline` | — | 0 | 公共头，见 B.4a |
| `include/openvino/genai/pipeline/facade` | 3 | 0 | dev 的 3 个 facade 头 |
| `tests` | — | **14** | B.1 的 14 个 dev 测试 |

**总行数**：manifest 行数 = 各目录行数之和；把它与 `wc -l manifest.txt` 比对，并与 §3.3 的 `diff /tmp/expected_manifest.txt` 结果一致。**行数表不是第二权威** —— 它是事后对账，权威仍然是脚本 + 树内容。

### A′.6 变更后的复核顺序

1. 改 allowlist / `DENY` → 重跑 `gen_manifest.py`；
2. 跑 A′.2 的六组断言；
3. 跑 A′.5 的逐目录行数对账；
4. `sort -c` + `git diff --exit-code -- manifest.txt`；
5. 只有全部通过才允许进入 CMake 消费（A′.3）。

任何一步失败都**不得**手工编辑 `manifest.txt`：手改会让脚本与落盘文件分叉，`git diff --exit-code` 下一次就红。

## 附录 B — 测试白名单（D16）

### B.1 主体：dev 分支自带的 14 个测试（主要载荷）

dev 的 `tests/cpp/experimental/` 有 **14 个 `.cpp`**（+ 一个 `CMakeLists.txt`）。它们**全合成、不读 data.mx、不 skip**。这是本次测试的主体，不是从 master 搬。

**迁移清单**：14 个文件中 **13 个整文件迁入**；`test_type_conversion.cpp` 整文件迁入但**剔除 1 个用例**（理由见 **B.1a**）。

| 文件 | 用途 | 迁移处置 |
|---|---|---|
| `test_flashvsr_pipeline_e2e.cpp` | **E2E 主体**（822 行，5 个用例，见 §4.4） | 迁 |
| `test_modeling_flashvsr_adain.cpp` | FlashVSR adain 建模 | 迁 |
| `test_modeling_flashvsr_attention_mask.cpp` | attention mask | 迁 |
| `test_modeling_flashvsr_config.cpp` | 配置解析 | 迁 |
| `test_modeling_flashvsr_dynamic_block_mask.cpp` | dynamic block mask | 迁 |
| `test_modeling_flashvsr_legal_shape.cpp` | legal shape | 迁 |
| `test_modeling_flashvsr_rope.cpp` | rope | 迁 |
| `test_modeling_flashvsr_time_gather.cpp` | time gather | 迁 |
| `test_module_context_api.cpp` | engine 层：模块 ctx API | **Phase 6 必验**（见 B.1a） |
| `test_pipeline_engine.cpp` | engine 层：pipeline 引擎主流程 | **Phase 6 必验**（见 B.1a） |
| `test_tensor_utils.cpp` | utils 层：tensor 工具 | **Phase 6 必验**（见 B.1a） |
| `test_type_conversion.cpp` | utils 层：param/Any 类型转换 | **迁入但剔除 1 个用例**（`Unit_TypeConversion.LegacyPerformanceDumpEnvVarIsIgnored`，见 B.1a） |
| `test_video_preprocess_flashvsr.cpp` | module 层：白名单第 4 项 `VideoPreprocessModule` | 迁 |
| `test_yaml_cfg_auto_padding.cpp` | utils 层：YAML 自动 padding | **Phase 6 必验**（见 B.1a） |

```bash
# 复核用（执行时跑一次即可；结果应与上表逐行一致）
git -C /home/wanglei/code/fork_genai ls-tree -r --name-only experimental_path_genai \
    -- tests/cpp/experimental | grep '\.cpp$' | wc -l                    # 14
git -C /home/wanglei/code/fork_genai ls-tree -r --name-only experimental_path_genai \
    -- tests/cpp/experimental | grep -v '\.cpp$'                         # 只有 CMakeLists.txt
```

**上表与 dev `CMakeLists.txt` 的差异**：dev 原列表 `exp_tests_src` 仍含 `test_type_conversion.cpp`（整文件迁入，仅删其中 1 个用例，文件名不变），所以 `EXT_TEST_SOURCES` 的 14 个文件名与 dev 列表**逐字相同** → B.7 的 `comm` 反向核对门禁仍然成立。唯一需要在 Phase 6 复核的是**用例数**：`grep -c '^TEST(' test_type_conversion.cpp` 应为本节迁移后的 **12**（dev 原生 13，见 B.1a(1)）。

**处理**：**不是 `git mv`**。dev 目录已在 §3.1 Step 2 (a) 被 `cp -r` 到 `$SCR/dev_tests`、并在原地 `git rm -r --cached` + `rm -rf`；Step 2 (b) 已 `cp -r $SCR/dev_tests/. $EXT/tests/` 落位。本附录只负责：① 按 §3.2 改 include 与 namespace；② 在 §4.3 的 `EXT_TEST_SOURCES` 里逐条列名（`git mv tests/cpp/experimental ...` 此时必然 `fatal: bad source`）。

### B.1a 迁移后必然失效的 dev 测试：处置决策

**总原则**：dev 测试写于 dev 实现之上；Phase 3 落盘的是 **master 实现**（§3.1-0：38 个同名文件全部 MASTER 胜）。凡是"断言 dev 行为"的用例在迁移后都可能失效。规则是：**能事先证明会失败的，现在就明确剔除并记录原因；不能事先证明的，写死"Phase 6 必须跑、跑挂就停下来报告"，禁止用 `DISABLED_` 掩盖**。

#### (1) 已证实必然失败的 1 个用例 —— 现在剔除

| 用例 | 位置（DEV） | 证据链 |
|---|---|---|
| `Unit_TypeConversion.LegacyPerformanceDumpEnvVarIsIgnored` | `tests/cpp/experimental/test_type_conversion.cpp:149-163`（断言体 `:152-159`） | 见下方三条 |

证据（三条互相独立，任一成立即失败）：

1. **DEV 断言**：`test_type_conversion.cpp:152-154` 断言 `DUMP_PERFORMANCE=1` + `PIPELINE_DUMP_PERFORMANCE=1` **不得**开启 dump（`EXPECT_FALSE`），`:158-159` 断言 `OV_GENAI_EXP_DUMP_PERFORMANCE=1` **必须**开启（`EXPECT_TRUE`）。
2. **DEV 实现**满足它：`src/cpp/src/experimental/pipeline/engine/core/performance_logger.hpp:22` = `std::getenv("OV_GENAI_EXP_DUMP_PERFORMANCE")`。
3. **MASTER 实现**（= 迁移后落盘的实现）不满足它：`src/cpp/src/engine/core/performance_logger.hpp:22` = `std::getenv("DUMP_PERFORMANCE")`；且 MASTER `src/cpp/src` 下 `OV_GENAI_EXP_` 出现次数 = **0**（`grep -rn 'OV_GENAI_EXP_' src/cpp/src | wc -l`）。→ 迁移后 `:154` 的 `EXPECT_FALSE` 会失败，`:159` 的 `EXPECT_TRUE` 也会失败。**两个断言方向相反，不可能同时满足。**

**决策：剔除该用例**（整段 `TEST(...)` + 其专用的 `ScopedEnvVar` 辅助类 `:116-143` + `:145-147` 的注释块，以及 `:7` 的 `#include ".../performance_logger.hpp"` —— 删后用 `grep -c 'performance_logger'` 复核为 0）。文件其余 **12 个用例全部保留**（`grep -c '^TEST('` 从 13 降为 12）。

- **不要用 `DISABLED_`**：`DISABLED_` 用例仍会出现在 `--gtest_list_tests` 与 skip 统计里，会污染 §4.5 的 skip 基线门禁；而且"一个永远不跑的测试放在树里"比"没有这个测试 + 一条书面理由"更难维护。
- **恢复条件**：若将来想把这个用例加回来，必须先做实现侧改动 —— 给 extension 的 `engine/core/performance_logger.hpp` 增加 `OV_GENAI_EXP_DUMP_PERFORMANCE` 支持（同时保留 `DUMP_PERFORMANCE` 以兼容 master 语义），然后整段用例原样搬回。**在实现改动落地之前，不得把该用例加回 `EXT_TEST_SOURCES` 的源文件里。**
- **不得为它改 master 的 `performance_logger.hpp`**：那是 upstream 文件，§3.1-0 已裁决 MASTER 胜；单个测试不值得引入行为分叉。

#### (2) 无法事先证明的 4 个文件 —— Phase 6 强制验证，禁止静默禁用

以下 4 个 dev 测试文件的存在/行为依赖 dev 实现细节，静态阅读不足以判定迁移后是否仍通过，**必须在 Phase 6 实跑**：

| 文件 | 已知的行为耦合点 | 迁移风险 |
|---|---|---|
| `test_pipeline_engine.cpp` | 21 个用例（`:184-624`）；其中 `DenoiserLoopModule.BaseSpecPurity:561`、`VAEDecoderModule.BaseSpecPurity:624` 直接断言白名单模块的 spec 形状；`ProfilerConstructsWithoutRecursionOrHang:479` 依赖 profiler 实现 | **中**：engine 主流程取 master，但这两个模块取 dev，spec 断言可能对不上 master engine 的 spec 合并语义 |
| `test_module_context_api.cpp` | 4 个用例（`:76-125`），断言 `module_execution_context` 的只读语义与 typed-param 解析 | **中**：`engine/core/module_execution_context.hpp` 取 master，dev 的 `ExecutionModeParallelIsRejected:76` 断言的是 dev 的拒绝策略 |
| `test_tensor_utils.cpp` | 4 个用例（`:29-49`），依赖 `engine/utils/tensor_utils.*` 的 shape/切片语义 | **低–中**：`tensor_utils` 在 dev 与 master 同名同路径，选源表判 BOTH-EQUAL/MASTER 时可能改用 master 版 |
| `test_yaml_cfg_auto_padding.cpp` | 1 个用例（`:15`），调 `utils::save_yaml_to_file`；master 同名实现里 debug dump 走 `DUMP_YAML`（`utils/yaml_cfg_auto_padding.cpp:120`），dev 走 `OV_GENAI_EXP_DUMP_YAML`（`utils/yaml_cfg_auto_padding.cpp:121`） | **低**（本用例不设置该环境变量），但同族环境变量语义已分叉，需实跑确认无隐式依赖 |

**Phase 6 强制规则（Gate 6 的组成部分，owner = 执行 Phase 6 的工程师）**：

1. 在 Gate 6 的第 3 条（单测全绿）里，**必须在报告中逐文件列出这 4 个文件的用例通过数**：
   `./tests_genai_extension --gtest_list_tests --gtest_filter="Unit_PipelineEngineDag.*:Unit_PipelineEngineModules.*:ModuleSpecExtended.*:DenoiserLoopModule.*:VAEDecoderModule.*:Unit_ModuleContextApi.*:Component_TensorUtils.*:Component_YamlCfgAutoPadding.*"`
   再跑一次同 filter 的实测，逐条比对。
2. **任一用例失败即 `STOP`**：在该用例的失败信息里**逐字回报**（a）用例全名、（b）失败的 `EXPECT_*` 行号与期望/实际值、（c）该用例依赖的实现文件在选源表里的来源（DEV / MASTER / BOTH-EQUAL）。**不得**自行改断言、改实现或删用例来"让它绿"。
3. **禁止静默 `DISABLED_`**：这 4 个文件里任何用例若要变成 `DISABLED_` 或从 `EXT_TEST_SOURCES` 移除，必须在本附录新增一行记录（文件、用例名、实证的失败原因、决定人），否则 Gate 6 视为不通过。

### B.2 engine 测试（从 master 迁）

`openvino.pipeline.mx/tests/cpp/engine/*.cpp`（实测 **28 个 `.cpp`**）。排除项分成**两类规则**，命中任一即排除。

**(a) 依赖 D2 排除的代码 —— 5 项，永久排除（与数据无关）**：

| 排除项 | 理由 |
|---|---|
| `test_comfyui_converter_internals.cpp` | 依赖 `adapters/comfyui`（D2 不迁） |
| `test_split_text_model_coverage.cpp` | 依赖 `modules/utility/multimodal`（不在白名单） |
| `test_dag_scheduler_bounded_pool.cpp` | 依赖 `ConcurrentQueueModule`（不在白名单） |
| `test_module_pipeline_validator.cpp` | 依赖 `ClipTextEncoderModule`（不在白名单） |
| `fake_provider.cpp` | 在 `engine/CMakeLists.txt:90-100` 作为 SHARED 变体构建；**绝不能**被编译进测试可执行文件（它自带 `main`/导出符号，与 gtest 冲突） |

**(b) 依赖 data.mx 资产 —— 3 项，本轮排除（数据到位后可重议，不属 D2 红线）**：

| 排除项 | 理由 |
|---|---|
| `test_execution_mode_accuracy.cpp` | 读 data.mx 资产 |
| `test_comfyui_json_to_yaml.cpp` | 读 data.mx 资产 |
| `test_pass_ov_model.cpp` | 读 data.mx 资产 |

**两类不要混算**：(a) 是**架构红线**，将来即便 data.mx 更完整也不能迁；(b) 是**数据可用性**，若 §4.1 的 `test_models` submodule 已 pin 到含这些资产的 SHA，可在 Phase 4 末尾作为增量 PR 重新评估。两类合计排除 **8** 项，故本轮迁移 engine 测试 = **28 − 8 = 20 个 `.cpp`**（以 `ls tests/cpp/engine/*.cpp | wc -l` 的实测值为基数，若 master 前进导致基数变化，报表需同步更新）。全部测试一律**显式列名**（禁止 GLOB，见 B.7）。

### B.3 模块测试（从 master 迁，仅白名单 6 项的对应测试）

| 源 | 依赖 |
|---|---|
| `tests/cpp/module/test_parameter_result_module.cpp` | asset-free |
| `tests/cpp/module/test_loop_module.cpp` | asset-free |
| `tests/cpp/module/test_video_preprocess_module.cpp` | 1 处 `TEST_MODEL::` |
| `tests/cpp/module/test_vae_decoder_module.cpp` | 30 处 `TEST_MODEL::` |
| `tests/cpp/module/test_denoiser_loop_module_flashvsr.cpp` | 8 处 `TEST_MODEL::` |

**不迁**：`test_denoiser_loop_module.cpp`（主变体，其它模型）、`_minimax_h3` 变体、`test_vae_decoder_module_autoencoder_kl.cpp`（走 `autoencoder_kl`，out-of-scope）、其余非白名单模块测试。

### B.4 unit 测试（从 master 迁）

`tests/cpp/unit/{engine,facade,utils}/`。

**不迁** `unit/tools/test_flashvsr_original_checkpoint.cpp` —— 它在 `:13` include `flashvsr_original_checkpoint.hpp`，而该头按 R9 不迁。

**D18 连带**：`tests/cpp/unit/` 下若有针对 `utils/hf_bpe_tokenizer_builder` 的测试，同样不迁；显式排除要求见 **B.8**。

### B.4a 公共头清单（`22 = (B0 复制 20 文件 − 1 迁出) + 3 dev`，全文唯一的计数出处）

全文所有"公共头 N 个"的表述都指这里。`19` 的派生：`find src/cpp/include/pipeline/engine -type f | wc -l` == **17**（`backend/` 1 + `core/` 9 + `registry/` 1 + `schema/` 4 + `utils/` 2）+ `version.hpp` 1 + `facade/{direct_facade,facade_base}.hpp` 2 = **19**；从 47 个文件里排除的 **27** = `backend/` 3 + `facade/genai_*` 24 + `kvcache/` 0，即 `47 − 27 = 20` 个复制文件，`19` 口径须写完整式 `47 − 27 排除 − 1 迁出 = 19`（`genai_streamer_types.hpp` 属于**迁出**，不属于排除）。

**19 项 master 公共头清单（B0 复制 = 20 个文件，落点均为 `$EXT/include/openvino/genai/pipeline/<同相对路径>`）**：

| # | master 路径（相对 `src/cpp/include/pipeline/`） | 备注 |
|---|---|---|
| 1 | `engine/backend/model_backend.hpp` | |
| 2 | `engine/core/exceptions.hpp` | 随 B2 改名到 `ov::genai::pipeline` |
| 3 | `engine/core/module_base.hpp` | |
| 4 | `engine/core/module_context.hpp` | |
| 5 | `engine/core/module_execution_context.hpp` | |
| 6 | `engine/core/perf_metrics.hpp` | |
| 7 | `engine/core/pipeline_runtime_context.hpp` | |
| 8 | `engine/core/request_types.hpp` | |
| 9 | `engine/core/resource_cache.hpp` | |
| 10 | `engine/core/tensor_stream.hpp` | |
| 11 | `engine/registry/module_factory.hpp` | `PIPELINE_REGISTER_MODULE*` 的 `::ov::pipeline::` 限定名在这里 |
| 12 | `engine/schema/execution_mode.hpp` | |
| 13 | `engine/schema/module_data_type.hpp` | |
| 14 | `engine/schema/module_desc.hpp` | |
| 15 | `engine/schema/module_spec.hpp` | |
| 16 | `engine/utils/generation_config_keys.hpp` | |
| 17 | `engine/utils/genai_streamer_types.hpp` | **B0 内迁出** → `$EXT/src/engine/utils/`（**不留在公共头目录**，见 B.5） |
| 18 | `version.hpp` | |
| 19 | `facade/direct_facade.hpp` + `facade/facade_base.hpp` | 本行占 **2** 个文件（故 19 项 = 20 个文件；这是"项数 ≠ 文件数"的唯一一处） |

**落盘后的三个数字（不要混用）**：

- `cp -r` 后、迁出前：公共头目录 **20** 个文件（19 项里第 19 项是 2 个 facade 头）；
- **B0 结束**（已迁出 `genai_streamer_types.hpp`）：公共头目录 **19** 个文件（engine 16 + `version.hpp` + facade 2）；
- dev 的 3 个 facade 头落盘之后：**22** —— 这就是 §3.2b(f) 门禁的值。

两种算式殊途同归：**来源计数 `19 (B0 复制项) + 3 (dev) = 22`**；**目录计数 `19 (B0 结束) + 3 (dev) = 22`**。两者恰好同值，是因为"19 项"中 1 项含 2 个文件（+1）、同时 1 个文件被迁出（−1），两个偏移相互抵消。不要在别处用 `20 + 3 = 23` 或 `18 + 3 = 21` —— 前者是迁出前的目录数，后者把 facade 的两个头当成了一个。

**3 个 dev 公共头（源在 DEV `src/cpp/src/experimental/include/openvino/genai/experimental/`）**：

| # | 文件 | 落点 |
|---|---|---|
| 1 | `pipeline.hpp` | `$EXT/include/openvino/genai/pipeline/facade/pipeline.hpp` |
| 2 | `video2video_pipeline.hpp` | `$EXT/include/openvino/genai/pipeline/facade/video2video_pipeline.hpp` |
| 3 | `video_streamer.hpp` | `$EXT/include/openvino/genai/pipeline/facade/video_streamer.hpp` |

**门禁**：`grep -cE '^include/openvino/genai/pipeline/.+\.hpp$' manifest.txt` 必须为 22；逐个文件与上表 22 行（19 项展开后 + 3）对得上，缺一即 STOP。

### B.5 **不迁**：9 个 harness 依赖测试（D15）

以下文件引用 `ovmx_modeling_harness/examples/flashvsr_data`，data.mx 内不含该资产，**本轮一律不迁**：

| 文件（`tests/cpp/modeling/`） | harness 引用位置 | 类型 |
|---|---|---|
| `flashvsr_ir_bundle_multi_geometry_test.cpp` | `:70, :71, :207` | 硬路径 + SKIP |
| `flashvsr_streaming_runtime_nchunk_test.cpp` | `:84, :85, :236` | 硬路径 + SKIP |
| `modeling_flashvsr_dit.cpp` | `:20, :314, :315, :1663` | 硬路径 + SKIP |
| `modeling_flashvsr_lq_proj_in.cpp` | `:20, :21, :125, :126` | 硬路径 + SKIP |
| `modeling_flashvsr_streaming_e2e.cpp` | `:91, :92, :230` | 硬路径 + SKIP |
| `modeling_flashvsr_tcdecoder.cpp` | `:24, :229, :230, :705` | 硬路径 + SKIP |
| `modeling_flashvsr_adain.cpp` | `:8` | 仅注释 |
| `modeling_flashvsr_attention_mask.cpp` | `:8` | 仅注释 |
| `modeling_flashvsr_rope.cpp` | `:7` | 仅注释 |

后 3 个只是注释提及 harness，**理论上可迁**；但它们的功能已被 dev 的 `test_modeling_flashvsr_{adain,attention_mask,rope}.cpp` 覆盖，故**仍不迁**，避免重复。

**登记要求（D15）**：这 9 个文件必须在 `doc/migration-notes.md` 中显式登记（文件、不迁原因、asset 依赖位置），并开一条**追踪 issue** 记录"data.mx 补齐后重新评估"。没有登记 + issue 的 PR，Gate 6 视为不通过；A4 的 skip 口径只约束**迁入的** FlashVSR 测试（skip 必须为 0），不约束这 9 个。

### B.6 其余不迁及理由

| 不迁项 | 理由 |
|---|---|
| `modeling_flashvsr_pipeline.cpp` | `:16` include `flashvsr_pipeline.hpp`（R9 不迁） |
| `modeling_flashvsr_adain_u8.cpp` | `:22` 用扁平 `flashvsr_streaming_runtime.hpp` 路径，dev 已嵌套到 `runtime/` |
| `tests/cpp/genai_compatible/` | D10 + D2（adapters 不迁）；yaml 路由测试改放 **host 侧** `tests/cpp/`，仅 Phase 6 |
| `tests/cpp/{real_model,model_pipeline,component}/` | 不在 D2 边界；E2E 改用 dev 的合成 E2E |
| `tests/cpp/modeling/` 其它模型（qwen3*, minicpmo*, diffusion_gemma, minimax_h3） | D9 |
| `tests/cpp/unit/{backend_genai_pkg,samples,fixtures_selftest}/` | 实现未迁 |
| `tests/cpp/unit/engine/test_hf_bpe_tokenizer_builder.cpp` | D18：被测文件不迁，见 B.8 |

### B.7 测试源清单：与"manifest 是唯一权威"的关系

**先明确一件事**：`manifest.txt`（附录 A′）**只覆盖要编进 extension 库的业务源**，**不包含测试**。所以测试侧没有"从 manifest 取源"这条路 —— 但**测试侧同样禁用 `file(GLOB ...)`**（AGENTS.md 的 CMake 红线）。**测试源清单的唯一权威是 §4.3 的 `EXT_TEST_SOURCES` 显式列名列表**，B.1/B.2/B.3/B.4 只是"哪些文件该进去"的依据。

**结论**：GLOB 片段**不出现在任何 CMakeLists 里**，它的三个排除项转化为三条**执行时的人工检查**：

| 旧 GLOB 排除项 | 现在怎么保证 |
|---|---|
| `/test_models/`（data.mx submodule 内的 `.cpp`） | 显式列名天然不会引用子模块里的文件。**仍要加一条门禁**：`git ls-files -s src/cpp/src/extension/tests/test_models` 必须是 `160000`（gitlink），且 `EXT_TEST_SOURCES` 里不得出现以 `test_models/` 开头的条目 → `grep -c '^test_models/' tests/CMakeLists.txt` 必须为 0 |
| `/fake_provider\.cpp$/` | 它不属于 §4.3 的列表。**门禁**：`grep -c 'fake_provider' src/cpp/src/extension/tests/CMakeLists.txt` 必须为 0（见 B.2(a)） |
| `/CMakeFiles/` | 只出现在 build tree，显式列名不可能命中，无需处理 |

```bash
# B.7 门禁（替代原 GLOB 过滤；插进 §4.3 之后的 Gate 4 前置检查）
cd src/cpp/src/extension/tests
grep -c '^test_models/\|fake_provider' CMakeLists.txt                  # 0
git ls-files -s test_models | awk '{print $1}'                          # 只有 160000 的 gitlink 行
# 反向核对：B.1 的 14 个文件名必须与 CMakeLists 的列表逐字一致
grep -oE '\b[a-z0-9_]+\.cpp' CMakeLists.txt | sort -u > /tmp/lst.txt
git -C /home/wanglei/code/fork_genai ls-tree -r --name-only experimental_path_genai \
    -- tests/cpp/experimental | grep '\.cpp$' | xargs -n1 basename | sort -u > /tmp/dev_tests.txt
comm -23 /tmp/dev_tests.txt /tmp/lst.txt                                # 空 = 14 个都在（B.1）
# 用例数复核（B.1a(1) 的落地）：被剔除 1 个用例后文件仍存在，故上面的 comm 不受影响
grep -c '^TEST(' test_type_conversion.cpp                               # == 12（dev 原生 13）
```

**若确实需要 glob（例如以后想把测试目录整体搬进 build）**：必须先在 extension 的 AGENTS.md 里**书面豁免**，并把排除项写成 `/test_models/`、`/\.git/`、`/CMakeFiles/`、`/fake_provider\.cpp$` 四条**连续**的 `list(FILTER ...)`，同时保证结果集与显式列名完全相等（用上面的 `comm` 反向验证）。**默认状态是显式列名。**

### B.8 D18 连带：不迁的 tokenizer 测试

`tests/cpp/unit/engine/test_hf_bpe_tokenizer_builder.cpp` 不在任何迁移清单内（D18：`utils/hf_bpe_tokenizer_builder.{cpp,hpp}` 不迁，被测对象不存在）。若该测试随 `tests/cpp/unit/` 目录被整体考虑，**必须在 `manifest.txt` 的 `DENY` 侧与 `tests/CMakeLists.txt` 的 `EXT_TEST_SOURCES` 中显式排除**，两条都要做：

```bash
grep -c 'test_hf_bpe_tokenizer_builder' src/cpp/src/extension/tests/CMakeLists.txt   # 0
grep -c 'hf_bpe_tokenizer_builder' src/cpp/src/extension/manifest.txt                # 0
```

理由：D18 已判定该转移器在迁移集合内 0 引用，且缺 NFC `CharsMapNormalization`；将来若需要 HF-json→OV-IR，用 Python `openvino_tokenizers` 转换器，不得带回源码文件与随之而来的测试。

### B.9 测试侧总账（迁移 / 排除 / 待验三分）

把 B.1–B.8 汇总成一张对账表，Phase 6 的报告直接引用它。每一行都可回溯到上面某节，不在别处另立数字。

| 类别 | 数量 | 出处 | 处置 |
|---|---|---|---|
| dev 自带测试 | **14** | B.1 | 13 整文件迁入 + 1 文件剔除 1 用例 |
| 其中 Phase 6 必验 | **4** | B.1a(2) | 实跑；失败即 STOP 并逐字回报 |
| 其中已剔除用例 | **1** | B.1a(1) | 删用例 + 删辅助类 + 删 include |
| engine 测试（master 实测基数） | **28** | B.2 | 排除 8 → 迁 **20** |
| engine 排除 (a) 架构红线 | **5** | B.2(a) | 永久排除 |
| engine 排除 (b) 数据依赖 | **3** | B.2(b) | 可重议 |
| 模块测试（master） | **5** | B.3 | 白名单 6 项对应 |
| unit 测试（master） | 见 B.4 | B.4 | `{engine,facade,utils}/` 子集 |
| harness 依赖测试 | **9** | B.5 | 一律不迁 + 登记 + issue |
| tokenizer 测试 | **1** | B.8 | D18 连带排除 |

**三分原则**：迁入的（可编译、skip==0）、永久排除的（架构红线，写在 `DENY` 或 B.2(a)）、待重议的（数据依赖，写在 B.2(b) 与 B.5 的追踪 issue）。任何测试不得同时落在两栏；报告里每栏给文件数，三者相加须等于相应目录的实测基数。

### B.10 与 §4.3 / Gate 4 / Gate 6 的接入点

- **§4.3 `EXT_TEST_SOURCES`**：B.1（14）+ B.2（20）+ B.3（5）+ B.4（unit 子集）逐条列名，禁止任何通配。
- **Gate 4 前置检查**：B.7 的三行 grep + `comm` 反向核对；B.8 的两行 grep。
- **Gate 6 第 3 条**：B.1a(2) 的 4 个文件逐文件用例数报告；B.5 的登记 + issue 存在性检查。
- **A4 口径**：迁入的 FlashVSR 测试 skip 必须为 0；**未迁的 9 个**（B.5）不计入 skip 统计，因为它们根本不在可执行文件里。

**冲突处理**：若实测基数与本节数字不符（例如 master 前进导致 engine 不再 28 个），按 B.2 的说明在报表中更新基数，但**不改** D15 / D18 / D13 的边界；边界改动必须回到 §1 决策表，通过 D 条目重编号解决。

### B.11 不迁测试的文件级理由矩阵（压缩速查）

| 文件 | 拒绝理由类别 | D/§ 依据 |
|---|---|---|
| `test_comfyui_converter_internals.cpp` | 依赖未迁代码 `adapters/comfyui` | D2 / B.2(a) |
| `test_split_text_model_coverage.cpp` | 依赖未迁模块 `multimodal` | D2 / B.2(a) |
| `test_dag_scheduler_bounded_pool.cpp` | 依赖未迁模块 `ConcurrentQueueModule` | D2 / B.2(a) |
| `test_module_pipeline_validator.cpp` | 依赖未迁模块 `ClipTextEncoderModule` | D2 / B.2(a) |
| `fake_provider.cpp` | 自带 `main` / 导出符号，SHARED 变体 | D10 / B.2(a) |
| `test_execution_mode_accuracy.cpp` | data.mx 资产 | B.2(b) |
| `test_comfyui_json_to_yaml.cpp` | data.mx 资产 | B.2(b) |
| `test_pass_ov_model.cpp` | data.mx 资产 | B.2(b) |
| `test_denoiser_loop_module.cpp` / `_minimax_h3` | 非白名单模型变体 | D13 / B.3 |
| `test_vae_decoder_module_autoencoder_kl.cpp` | `autoencoder_kl` out-of-scope | D2 / B.3 |
| `unit/tools/test_flashvsr_original_checkpoint.cpp` | 被测头 R9 不迁 | R9 / B.4 |
| `unit/engine/test_hf_bpe_tokenizer_builder.cpp` | 被测文件 D18 不迁 | D18 / B.8 |
| `modeling_flashvsr_pipeline.cpp` | `flashvsr_pipeline.hpp` R9 不迁 | R9 / B.6 |
| `modeling_flashvsr_adain_u8.cpp` | 扁平 runtime 头路径已过时 | B.6 |
| `tests/cpp/genai_compatible/` | adapters 不迁；路由测试留 host 侧 | D10 / D20 |
| `tests/cpp/{real_model,model_pipeline,component}/` | 不在 D2 边界 | D2 / B.6 |
| 9 个 harness 依赖测试 | `ovmx_modeling_harness` 资产缺失 | D15 / B.5 |
## 附录 C — 禁止迁入的 16 个 shadow 头（ODR 红线）

来源：`openvino.pipeline.mx/src/cpp/compat/include/openvino/genai/`

```text
continuous_batching_pipeline.hpp        llm_pipeline.hpp
omni_pipeline.hpp                       omni_types.hpp
qwen3_asr_pipeline.hpp                  whisper_pipeline.hpp
image_generation/text2image_pipeline.hpp
image_generation/inpainting_pipeline.hpp
image_generation/image2image_pipeline.hpp
speech_generation/text2speech_pipeline.hpp
visual_language/pipeline.hpp
rag/embedding_pipeline.hpp
omni/talker.hpp
omni/talker_speech_config.hpp
omni/speech_streamer_base.hpp
omni/decoded_results.hpp
```

**强制手段**：
1. Phase 3.2 的拷贝清单**不含** `compat/`；
2. `check_architecture.py` 规则 R-E3 检查 extension 内不存在同名文件；
3. Gate 3 的 grep 门禁。

为什么这 16 个头是红线而不是"待清理项"：它们与 host 侧 `libopenvino_genai` 的公开类定义同名同结构，一旦随 extension 一同编译进来，同一个类在进程内就有两份定义（ODR 违规）。表现不是编译错误，而是链接后行为不确定、虚表指针跨库比较失败、`dynamic_cast` 与异常类型匹配随机失效——这类缺陷在门禁里查不出来，只能在运行时偶发。因此处置方式是"入口处禁止"，不依赖事后排查。

注意范围：这 16 个头是**禁止迁入**，不等于 extension 不得引用对应能力。extension 若需要其中某个类型，通过 22 个公共头（附录 B.4a）取用，由 host 侧提供唯一一份定义。

一个常见的误判：这 16 个头里的 `omni/decoded_results.hpp`、`visual_language/pipeline.hpp` 等看起来"extension 可能用得上"，但 extension 侧真正需要的是 `ov::genai::DecodedResults` 本身，而非它的 shadow 声明；通过公共头取用即可满足，不需要影子副本。

同理，`image_generation/*` 与 `speech_generation/*` 三个头在 extension 现行范围内根本没有消费者，把它们误拷进来只会平白引入 ODR 隐患。

---

## 附录 C† — include 约定唯一权威速查

> 本节是 §3.2 Pass A A2 表的**一句话版**，供实施时随手核对。细则以 A2 为准。

判据本身只有一条：**`#include` 的第一段路径决定它解析到哪个物理文件**。凡是期望落在 extension 自己 `src/` 下的，一律写相对 src root 的内部路径；凡是期望落在公开安装面的，一律写 `openvino/genai/pipeline/…`。两者不可混写，混写会导致同一符号在编译期来自不同文件而链接期合并失败。

容易踩的一点：内部形态与公共形态**同时存在**于 `engine/core/exceptions.hpp` 这一对文件上（见下表第 5、6 行），它们必须指向不同文件，shim 只做转出口。看到同名不要"顺手合并"。

```
// extension 内部头（engine / utils / modules / facade 实现 / modeling / tools）
    → #include "引擎相对 src root 的路径"          e.g. "engine/core/exceptions.hpp"
公共头（仅 22 个）
    → #include "openvino/genai/pipeline/…"         e.g. "openvino/genai/pipeline/facade/pipeline.hpp"
```

| | 允许 | 禁止 |
|---|---|---|
| `engine/…` `utils/…` `modules/…` `modeling/…` `tools/…` | ✅ 内部头唯一形态（与 master 一致）。**`loaders/…` 与 `safetensors_utils/…` 不存在**（树内出现即错，见 A′.1 `DENY`） | — |
| `pipeline/…`（裸） | ❌ 仅出现在 master 公共头内部，由 B5 改掉 | ✅ 改写目标以外一律禁止 |
| `openvino/genai/pipeline/{engine,utils,loaders,modules,backend,kvcache}/…` | — | ✅ **目标目录不存在，必然编译失败** |
| `openvino/genai/pipeline/{engine/**16, version.hpp, facade/**}` | ✅ 公共头（B0 复制 20 文件 − 1 迁出 = 19，+ dev 3 = **22**；逐个列名见附录 B.4a） | — |
| `openvino/genai/pipeline/engine/core/exceptions.hpp`（**仅** `src/engine/core/exceptions.hpp` shim 那一行） | ✅ 6 行 shim 指向公共定义；**该 shim 内不得再出现 `"pipeline/engine/core/exceptions.hpp"`**（自包含递归） | — |
| `engine/core/exceptions.hpp`（内部形态，**13 处**） | ✅ 解析到 `$EXT/src/engine/core/exceptions.hpp` shim，**与上一条必须同时存在且指向不同文件**（计数见 §3.2 门禁 (vi) 的 `RECOMPUTE`） | — |
| `openvino/genai/pipeline/facade/{pipeline,video2video_pipeline,video_streamer}.hpp` | ✅ dev 的 3 个 facade 公共头（原 `openvino/genai/experimental/*`） | — |

**门禁三行（与 A2 门禁、B 后置门禁 (iv) 同源）**：

```
grep -rn 'experimental/pipeline/\|experimental/modeling/\|experimental/tools/' src include tests | wc -l          # 0
grep -rnE '"openvino/genai/pipeline/(engine|utils|loaders|modules|backend|kvcache)/' src include tests | wc -l   # 0
grep -rn 'ov::genai::experimental' src include tests | wc -l                                                       # 0
```
下方为同名双份切分与落点断言（B5 (vi)），与上面三行一并执行：

```
[ "$(readlink -f $EXT/src/engine/core/exceptions.hpp)" != "$(readlink -f $EXT/include/openvino/genai/pipeline/engine/core/exceptions.hpp)" ]
grep -q 'openvino/genai/pipeline/engine/core/exceptions.hpp' $EXT/src/engine/core/exceptions.hpp
wc -l < src/engine/core/exceptions.hpp                                                     # 6
grep -c '^#include "openvino/genai/pipeline/engine/core/exceptions.hpp"$' src/engine/core/exceptions.hpp   # 1
grep -rn '\bov::pipeline\b' src include | wc -l                                          # 0（方案 A：命名空间已改名）
test ! -e include/openvino/genai/pipeline/engine/utils/genai_streamer_types.hpp && echo OK   # 已迁出公共头目录
test -f src/engine/utils/genai_streamer_types.hpp && echo OK-streamer-in-engine-utils       # 落点（master 版）
grep -cE '^namespace genai *\{' src/engine/utils/genai_streamer_types.hpp                  # 0（规格门禁）
grep -c '^std::shared_ptr<VideoStreamerVariant>' src/modules/generation/vae_decoder_module/models/flashvsr.hpp   # 1（dev 版裸名）
grep -cE '^src/modules/generation/vae_decoder_module/' src/cpp/src/extension/manifest.txt                      # 6（dev 6 文件，非 master 18）
```

---

## 附录 D — 风险登记

本表只登记**仍然存活**的风险，按"读到即能行动"的标准书写：每行给出触发条件、可执行应对与当前状态。已被硬约束吸收的历史风险统一记在表后一行，不再展开。

行内标签说明：**必然触发**表示不是条件风险，只要执行到该阶段就一定会遇到（如 R14）；**已决策**表示处置方案已定，剩余工作只是按方案执行；**已接受**表示确认存在但不修正，需在交付说明中显式声明，而不是留待后续静默补齐。

| # | 风险 | 触发条件 | 应对 | 状态 |
|---|---|---|---|---|
| R2 | `VAEDecoderModule` 30 处 `TEST_MODEL::` 数据缺失 | Phase 4 数据准备 | D6 子模块；缺模型则记入 skip baseline（非 0），E2E 仍须 0 | 保留 |
| R4 | GPU runner 不可用 | Phase 5.4 | `workflow_dispatch` + `run-gpu` 标签；非 required check | 保留 |
| R5 | Windows 构建差异 | Workflow A | 先本地交叉验证；按 `windows.yml` 约定 | 保留 |
| R6 | 删 experimental 后仍有残留引用 | Phase 7.3 | `git rm --ignore-unmatch`；残留非 0 → 停止回报 | 保留 |
| R8 | facade 归属不清 | Phase 3 落盘 | 实测 `test_flashvsr_pipeline_e2e.cpp` 用 `experimental::Pipeline` / `Video2VideoPipeline` / `Video2VideoGenerationConfig`，故**必须取 dev 的 facade**：3 个公共头 + 2 个实现全部迁入；master 的 `direct_facade*`/`facade_base*` 是额外物，E2E 不需要。裸 `namespace ov::genai::experimental {` 5 处统一归入 `ov::genai::pipeline::facade` | 已决策（归 dev facade） |
| R9 | master 独有 flashvsr 文件 | Phase 3/4 | dev 的 `models/flashvsr/` 26 文件自足（含 `contract/ir_stems.hpp` + `runtime/flashvsr_streaming_runtime.*`），E2E 用合成 bundle。master 的 `flashvsr_original_checkpoint.*` / `flashvsr_pipeline.*` / `flashvsr_ring_cache_manager.*` 不迁；连带 `tests/cpp/unit/tools/test_flashvsr_original_checkpoint.cpp` 也不迁 | 已决策（不迁） |
| R14 | `modeling/ops/` 硬依赖 OpenVINO dev-API 头（3 文件 / 4 私有头） | Phase 3 构建期（Gate 3 ON）；**必然触发** | 实测 `ops_moe.hpp:14` → `<ov_ops/moe_compressed.hpp>`；`nn.cpp:12` → `<ov_ops/rms.hpp>`（`:194` 用 `ov::op::internal::RMS`）；`llm.cpp:12-13` → `<ov_ops/rotary_positional_embeddings.hpp>` + `<ov_ops/vl_sdpa.hpp>`；`ops.cpp:10` → `<ov_ops/fully_connected.hpp>`。`ov_ops/*` 仅在 OV 源码树 / developer package 内，标准 runtime 包没有。**应对**：extension CMake 必须探测并 `target_link_libraries(... PRIVATE openvino::core::dev)`，缺包时尽早 `FATAL_ERROR`；探测/链接须加在 OBJECT target 上或确认其继承 usage requirements，不能只写在最终 SHARED 库上 | 保留（必然触发，需 dev 包） |
| R15 | `safetensors_utils/` + `loaders/` 在目标树不可构建 | Phase 3 落盘 | `safetensors_modeling.cpp:7` 需 `gguf_utils/rtn_quantize.hpp`（仅在 `thirdparty/openvino.genai` 内）；`:13` 需 `modeling/models/qwen3/*`；消费者 grep 为 0，全仓唯一外部引用者在 R9 不迁之列。`loaders/` 13 文件全服务于 safetensors 权重构建，dev 分支本就无 `src/cpp/src/loaders/` | 已由 D6 消解（整组不迁） |
| R16 | `provider_module_cache.cpp` 被误判为可排除 → link error | Phase 3 构建期 | `provider_module_cache.cpp:505` 调 `load_modeling_provider_module(...)`（声明 `modeling_provider_bridge.hpp:52`），而 `provider_host.cpp:119`、`pipeline_runtime_context.cpp:86-92`、`pipeline_impl.cpp` 又拉起 `provider_host` ⇒ **缓存必须在 manifest 里**。真正要排除的只有 `modeling_provider_bridge.cpp`（其 include 的 `modeling/provider/*` 不迁）。**应对**：保留缓存 + 新增最小 stub `src/engine/backend/modeling_provider_bridge_stub.cpp`，仅实现 `load_modeling_provider_module(...)`，返回 `rejection` 非空的结果、不抛异常；`make_modeling_build_payload()` 在 D2 内消费者为 0，不提供实现（声明无定义合法）。门禁：`provider_module_cache.cpp == 1` 且 `..._stub.cpp == 1` | 保留（keep + stub） |
| R17 | `LLMPipelineImplBase` ↔ extension facade 接口不兼容（D19） | Phase 6 adapter 实现期 | `LLMPipelineImplBase::generate` 返回 `DecodedResults`，extension facade `generate` 返回 `ov::AnyMap`，adapter 必须翻译。文本单模态可无损映射；多模态输入、streaming 回调、`PerfMetrics` 细分**有损**。遇不支持键必须抛 `ov::Exception`（不得静默丢弃），并在 PR 描述中声明能力矩阵 | 保留 |
| R19 | 从模型目录父目录加载 `.so` = 模型包可控的可执行面 | Phase 6 设计 | 若按 `models_path.parent_path()` 找库，则一个下载来的模型目录可携带同名 `.so` 被 host 加载。**应对**：只认 `PIPELINE_GENAI_EXTENSION_DIR` 与安装目录，两者都没有即报错（6.4.1 判断 3） | 已消解（路径白名单） |
| R20 | upstream 重排 `pipeline.cpp` 的 ctor 结构 → hook 静默漏改 | Phase 6 及每次 rebase | 本计划实读的 hook 点是 2 个（`:261` / `:309` 之前）；upstream 若新增从目录构造的 ctor，新 ctor 会绕过路由。**应对**：Gate 6 第 8 条断言 `try_create_extension_pipeline` 计数 == `utils::read_model(models_path` 计数 == 2；不等即失败 | 保留（有门禁） |
| R21 | host 与 extension 的 ABI 头单边漂移 | Phase 6 及此后 | host 持有 `spi/handshake.h` 的逐字节副本 `extension_abi_contract.h`；单边修改会导致 ABI 不匹配在运行期才暴露。**应对**：Gate 6 第 10 条 `diff -q` | 保留（有门禁） |
| R22 | Windows 上路由生效但门禁不可用 | Phase 6 | `nm` / `readelf` / `ldd` 均为 Linux 工具；Windows 走 `dumpbin`。**应对**：Gate 6 第 1/2/5/7/8/9 条在 Windows 用 `dumpbin /EXPORTS` / `dumpbin /DEPENDENTS` 等价命令，或在该平台 skip 并在 PR 描述中注明 skip 理由（不得静默跳过） | 保留 |
| R18 | 将来需要 C++ 内 HF-json → OV-IR 转换（D18） | 新模型接入期 | upstream `ov::genai::Tokenizer` 只消费 IR、不生成 IR；本轮不迁 builder，届时用 Python `openvino_tokenizers` 转换器或预置 IR | 已接受（能力缺口） |

已消除的历史风险（brace 失衡、OBJECT 库链接语义、hidden shim 删除、loader 空注册表、路由入口缺失）不再登记 —— 对应的处置已是 D 表中的硬约束。

**登记口径**：一条风险只有在其应对能被写成"某阶段做某件具体的事"时才留在上表；一旦处置沉淀为门禁脚本、CMake 探测或 manifest 断言（即任何一次构建都会自动检查），它就不再是风险，而是前置条件，故从表中移除并在上一行归档。

**状态取值**：`保留` = 仍需跟踪，未见结论；`已决策` = 方案已定，按表执行即可；`已接受` = 确认不修正的能力缺口，须在交付说明中声明。

**相邻风险的处理边界**：R15 与 R16 都表现为"构建期缺符号"，但机理不同——R15 是整组目录放弃后其消费者一并移除（已消解），R16 是缓存文件必须保留、只不过它的一个依赖实现要换成 stub。执行时不要用同一种手法（"整个删掉" vs "留桩"）互换套用，否则会得到反向结果：删缓存会立即 link error，留 stub 给已放弃的 safetensors 组则引入无用代码。

**R17 的能力矩阵必须在 PR 里写明**：adapter 的有损边界（多模态输入、streaming 回调）是使用者会直接撞上的行为差异，文档里一句"接口已适配"不足以交代。至少要列出：支持的入参键、遇到不支持键时的异常类型、以及哪些语义在翻译中不可逆。

---

## 附录 E — 工作量与人员

| Phase | 内容 | 估时 | 可并行 |
|---|---|---|---|
| 0 | 基线 | 0.5d | — |
| 1 | fork_ov extension | 2d | 与 Phase 2 并行 |
| 2 | fork_genai 骨架 | 1.5d | 与 Phase 1 并行 |
| 3 | 搬迁（engine/modeling） | 6d | 3.1/3.2/3.3 部分并行 |
| 4 | 测试迁移 | 4d | 4 批次并行 |
| 5 | 门禁/CI | 2d | — |
| 6 | 独立库+SPI | 5d | — |
| 7 | 文档/清理 | 2d | — |
| **合计** | | **23d** | 关键路径 ≈ 18d |

Phase 6 因零公共 API 增量（D19）免除 API review，但新增 adapter 契约翻译与三处新建（probe / ABI 头副本 / adapter），估时不变，仍为 5d。

估时口径两条补充：
1. 表中 Phase 3 的 6d 已含 R14 的 dev 包探测与 CMake 接线，以及 R16 的最小 stub —— 这两项是必然发生的工作，不是缓冲。
2. Phase 1 与 Phase 2 并行、Phase 4 的四批次并行，均以 Phase 3 的 manifest 定稿为前提；manifest 变更会串行推高关键路径，故 Phase 3 不作为压缩对象。

**建议分工**：2 名实施者（A: fork_ov + CI；B: fork_genai 搬迁 + 测试），1 名 reviewer 负责 Gate 复核。

分工边界：A 负责 Phase 0/1/5，B 负责 Phase 2/3/4/7，Phase 6 由两人共同推进（SPI 与 probe 归 A，adapter 与适配ionManager 归 B）。reviewer 在每个 Gate 一次性复核，不做中途逐文件评审。

风险与估时的对应关系：R14、R16 的处置落在 Phase 3，R2 落在 Phase 4，R8/R9 落在 Phase 3 的落盘与测试迁移，R17 落在 Phase 6，R18 属已接受的能力缺口、不计入估时。
