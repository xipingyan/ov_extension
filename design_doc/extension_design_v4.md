<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO Runtime Extension 设计与执行文档 v4（r3）

> **文档定位**：`openvino` 仓库中 runtime_extension 的**唯一权威设计与执行文档**，以 FlashVSR 作为第一个落地用例。
> **范围**：**只覆盖 OpenVINO 侧**。GenAI 和 mx 的接入不在本文范围内（见 §10 路线图）。
> **代码基线**：迁移源是 openvino.mx `38c6f19e11`（#344、#352、#359）；开发在 `openvino:xp/poc_ov_extension` 分支上进行（基于 upstream master `187b96b939`）。
> **修订**：r1 已存为 `extension_design_v4_r1.md`。r2 根据 9 个问题的答复重写（§0.2）。r3 根据新的准则更新：算子版本改用 extension 自己的 `ve<N>` 命名空间；目录改为 `src/runtime_extension/`；transformation 只做 plugin 侧（§0.3）。
> **读者**：实施者与执行 agent。§1、§2 是不可偏离的约束，§3–§7 是架构，§9 是逐阶段执行计划与门禁。

---

## 0. 摘要

### 0.1 一页纸

1. **定位**：runtime_extension 是 OpenVINO 的 experimental path。新算子在**根 `src` 下的独立目录** `src/runtime_extension/` 中实现，能力覆盖 core op、**plugin 侧** transformation、GPU kernel，以及将来的 CPU kernel。
2. **交付形态**：
   - 在 **OV 源码树中**编译（通过 `OPENVINO_EXTRA_MODULES`）。
   - 产出**一个** `libopenvino_runtime_extension.so`，可以直接加载到**同版本的 public release OV** 中使用，例如 `benchmark_app -extensions`。
   - 这个 .so 只依赖 `libopenvino.so`，不链接任何插件。
3. **接入原理**：插件通过 OV 新增的**通用 SPI** 从 Core 获取 extension，再回调 extension 提供的 kernel 源码和 dispatch 逻辑。
   - OV 只依赖抽象接口，不依赖 extension（依赖倒置）。
   - 这些 SPI 必须先合入 upstream，并随 release 发布。
4. **依赖方向**：extension 可以调用 OV；OV 的源码、CMake、二进制都不引用 extension。
5. **版本**：extension 与目标 release 版本一致（major.minor.patch 相同，SPI 版本相同），不做跨版本兼容。
6. **FlashVSR 依赖的归属**：
   - **进 extension**：新算子 `BlockSparseAttention`（BSA）、`DraftBlockMask`（DBM）及其 GPU CM 实现；读取 IR 时需要的 RMS/RoPE 注册。
   - **作为独立 PR 提交 upstream**：OV 现有代码的 bug 修复（GPU state 同步、RoPE 属性序列化等）。
   - **算子语义升级**：采用「新增一个版本的 op，旧版本保持不变」的方式。版本放在 extension 自己的命名空间中，C++ 为 `ov::runtime_ext::op::ve<N>`，IR 版本串为 `"ve<N>"`（例如 `ve13`），与 upstream 的 `vN`/`opsetN` 不相交，**不占用 upstream 的版本号**（§3.3）。
   - **transformation**：OV 的 transformation 分两部分。core 部分（`src/common/transformations`、`src/core`）extension **不修改**；extension 只在 **plugin 的 transformation pipeline** 中注入或调整 pass（§6.5）。
7. **验收**：benchmark_app 加载 extension 后，FlashVSR 的 3 个 IR 要满足：
   - 在 GPU 上能跑出性能数据；
   - 用 mx 导出的输入/输出做精度比对，满足阈值；
   - 用 `cache_dir` 二次运行时**确实从缓存导入**，且输出逐位一致。
8. **CPU**：PoC 不支持 CPU，但接口按「将来接入 CPU provider」来设计（§6.4）。

### 0.2 r1 → r2 变更（对应 9 个问题的答复）

| # | 答复 | r2 中的变更 |
|---|---|---|
| Q1 | 只靠 package 编不出来，必须在源码树中编译；但产出的 .so 要能用在 public release 上 | GPU 部分从「注入插件的 OBJECT 库」改为「extension .so 中的 GPU Kernel Provider，加上插件侧的通用 SPI」（§6）。同时新增 release 兼容性门禁（§9 P6） |
| Q2 | 采用版本化升级（例如 v13 到 v14），算子向后兼容，新算子放进 extension；风险是占用版本号 | 新增 §3.3「算子版本化规则」：extension 使用独立的版本串域 `rtext_opsetN`，并且类型名唯一，因此 upstream 不需要跳号。bug 修复仍然走 upstream |
| Q3 | 以 mx 为准，代码写在当前分支 | 迁移源为 openvino.mx `38c6f19e11`；工作分支为 `xp/poc_ov_extension` |
| Q4 | 只关注 OpenVINO | 去掉 GenAI 相关内容（`create_op.hpp` 等），移到 §10 路线图 |
| Q5 | 可以不支持 CPU，但接口设计要考虑以后的 CPU 支持 | op 的 `has_evaluate()` 返回 false；reference 实现降级为测试基准（oracle）；provider 抽象与设备无关，并给出 CPU SPI 草案（§6.4） |
| Q6 | 同意 `ov::runtime_ext` 和 `"extension"` | 保持不变 |
| Q7 | 精度验收：dump 输入/输出，交给 benchmark_app 运行后比对，设置阈值 | 新增 §8.3：mx 侧 dump、benchmark_app 新增 `-dump_outputs`、比对脚本、分级阈值 |
| Q8 | model cache 在 PoC 范围内，用 benchmark_app 验证 | SPI 包含序列化设计（§6.3.5）。验收时必须断言 `LOADED_FROM_CACHE` 为 true，因为 Core 导入失败时会**静默回退**为重新编译 |
| Q9 | 独立目录能否实现 kernel、transformation 的迁移？能的话就用独立目录 | 可以实现，前提是 §7 的 S1–S3。§5.3 逐项说明各类能力如何从独立目录接入 |

> 注：r2 中 Q2 的 `rtext_opsetN` 加「类型名唯一」方案、Q6 中的 `"extension"` 版本串、Q9 中的 `src/extensions/runtime_extension/` 目录，已被 r3 取代（见 §0.3）。

### 0.3 r2 → r3 变更（新准则）

| # | 新准则 | r3 中的变更 |
|---|---|---|
| N1 | 新算子放在 extension 自己的 namespace 中，使用 `VE13` 这样的版本，就不用担心占用 upstream 的版本号 | §3.3 重写：C++ 命名空间为 `ov::runtime_ext::op::ve<N>`，IR 版本串为 `"ve<N>"`。类型名**允许**与 upstream 同名，前提是满足 §3.3 中的三条隔离约束。BSA/DBM 归入 `ve1`，并为现有 IR 的 `"extension"` 版本串提供只读别名（D11） |
| N2 | extension 放在根 `src` 下的独立目录 | 目录改为 `src/runtime_extension/`（D3、§5.4）。OV 的 `src/CMakeLists.txt` 不会 `add_subdirectory` 它，仍然通过 `OPENVINO_EXTRA_MODULES` 接入，OV 的 CMake 依旧零改动 |
| N3 | transformation 分两部分，一部分在 core，一部分在各自的 plugin 中；extension 只修改 plugin 中的 transformation | §6.5 重写：extension 只通过 S3 向 plugin pipeline **注入** pass，或**调整** plugin 已有 pass（用 `PassConfig` 按 type_info 启用或禁用）。core 部分的 transformation 改动一律走 upstream（B 类）。目录调整为 `transformations/{gpu,cpu}/`（D15、§5.4） |

---

## 1. 决策锁定表

| # | 议题 | 决策 | 理由 / 约束 |
|---|---|---|---|
| D1 | 迁移源 | openvino.mx `38c6f19e11` 中的 BSA/DBM 实现 | 只有这个版本能运行当前 FlashVSR IR（dual-source、int8 by-channel KV、`write_to_cache`、7 输入的 DBM） |
| D2 | 工作分支 | `xp/poc_ov_extension` | S 类 SPI、B 类修复、extension 目录分别独立 commit，之后各自拆成 upstream PR |
| D3 | 目录 | 全部 extension 代码放在根 `src` 下的独立目录 `src/runtime_extension/` | 自包含；AI 按目录内的约束文档编写代码。OV 的 `src/CMakeLists.txt` 不引用它（D6） |
| D4 | 产物 | **单个** `libopenvino_runtime_extension.so`（MODULE，target `openvino_runtime_extension`），包含 core op、GPU provider、pass extension（将来还有 CPU provider） | 一个 .so 对应一次 `-extensions`，使用简单 |
| D5 | 运行时依赖 | 这个 .so 的 `NEEDED` **只能**是 `libopenvino.so` 和系统/C++ 运行库 | 这是能放进 public release 使用的前提（R2） |
| D6 | 构建 | 只支持源码树内构建（`OPENVINO_EXTRA_MODULES`），**OV 自身的 CMake 不做任何改动** | Q1。`cmake/extra_modules.cmake` 在 `add_subdirectory(src)` 之后执行，可以使用所有 dev target 和工具脚本 |
| D7 | 插件接入 | 通过 OV 新增的通用 SPI：S1 Core 向插件提供 extension 列表；S2 GPU Kernel Provider；S3 Plugin Pass 注入（§7） | 插件只认识抽象接口；extension 的 .so 不链接插件 |
| D8 | 版本 | 加载时校验 OV 的 major.minor.patch 一致，并由插件校验 SPI 版本一致；不一致立即报错 | 用户准则 2.2。不比较 build number 全串（release CI 与源码构建的 build number 不同） |
| D9 | 工具链 | 编译 extension 的工具链必须与目标 release 的 C++ ABI 一致：Linux 上 `_GLIBCXX_USE_CXX11_ABI` 相同；Windows 上 MSVC 运行库相同，且使用 Release 配置 | SPI 跨 DSO 传递 STL 类型 |
| D10 | C++ 命名空间 | `ov::runtime_ext`；op 放在**带版本的子命名空间** `ov::runtime_ext::op::ve<N>` 中 | 避免与 mx fork 及 upstream 的同名类发生 ODR 冲突；版本号在 extension 自己的域内（N1） |
| D11 | IR 版本串 | 一律为 `"ve<N>"`。BSA/DBM 为 `ve1`；同时注册**只读别名**：读取现有 IR 中的 `version="extension"` 时映射到 `ve1`，序列化时写出 `ve1` | §3.3。现有 FlashVSR IR 不需要重新导出 |
| D12 | 算子版本化 | 语义变化通过新增 `ve<N>` 版本实现，旧版本保持不变；可以与 upstream 同名，但必须满足 §3.3 的隔离约束 | N1，§3.3 |
| D13 | bug 修复 | 对 OV 现有代码的 bug 修复以独立 PR 提交 upstream，不进 extension。目标 release 必须包含这些修复（或使用 §4.4 的读取侧补丁） | 它们不涉及算子语义，无法版本化 |
| D14 | CPU | PoC 不支持 CPU：op 的 `has_evaluate()=false`，CPU 的 `query_model` 会明确报告不支持。reference 实现只作为测试基准 | Q5；同时避免 HETERO/AUTO 把算子静默地放到慢速 CPU 路径上 |
| D15 | Transformation | extension **只做 plugin 侧**的 transformation（通过 S3 注入或调整 plugin pipeline 中的 pass），**不修改** core 部分（`src/common/transformations`、`src/core`）。S3 属于 PoC 范围，但**不阻塞** FlashVSR 验收 | N3，§6.5 |
| D16 | model cache | 属于 PoC 范围。SPI 中定义序列化、provider 内容哈希和导入失败的处理 | Q8 |
| D17 | 不做 | 目录自动扫描并 dlopen、C ABI 握手、跨版本兼容、CPack 独立组件、Python 绑定、GenAI 接入 | 安全性与范围控制 |

---

## 2. 红线与可检查规则（写入 extension 的 `AGENTS.md`）

| 规则 | 内容 | 检查方式 |
|---|---|---|
| R1 | `src/runtime_extension/` 之外的 OV 源码不得出现 `runtime_ext`、`runtime_extension`、`RUNTIME_EXT`，`.github/instructions/runtime-extension.instructions.md` 豁免 | `tools/check_purity.py --ov-tree`：`git grep` 命中数为 0 |
| R2 | `libopenvino_runtime_extension.so` 的 `NEEDED` ⊆ {`libopenvino.so.*`, libc/libstdc++/libgcc/libm/libpthread/libdl}；任何 OV 二进制都不 `NEEDED` extension | `readelf -d` 白名单比对 |
| R3 | extension 只能 include 三类 OV 头：(a) `openvino/**` 公共头；(b) `openvino::core::dev`、`openvino::runtime::dev` 的 dev_api；(c) **GPU SPI 头**（S2，header-only）。**禁止** include 任何插件内部头（`intel_gpu/src/**`、`intel_gpu/include/intel_gpu/**`、`intel_cpu/src/**`） | `tools/check_purity.py --ext-includes` |
| R4 | GPU provider 只能基于 `NodeView`（属性 `AnyMap` 加张量描述）工作，**不得**持有或使用 `ov::Node` | 保证 cache 导入后没有 `ov::Node` 也能运行 |
| R5 | `common/` 是 header-only，只能依赖 `openvino/core/**` 中的类型 | 同 R3 |
| R6 | 每个 op 必须同时具备：规格文档、type_prop 测试、属性 round-trip 测试、reference 测试；有 GPU provider 时还要有 provider 逻辑测试和 GPU 与 reference 的对比测试。版本串必须是 `ve<N>`（只读别名除外）。**与 upstream 同名**的 op 还必须有「路由隔离测试」（§3.3 约束 3） | `tools/check_op_completeness.py`（数据源为 `ops.yaml`；检查版本串格式、C++ 命名空间与版本串一致、同名 op 的路由测试是否存在） |
| R7 | 不修改 OV 现有算子的语义；不修改 core 部分的 transformation。需要时，要么新增 `ve<N>` 版本（§3.3）或 plugin 侧 pass（§6.5），要么提交 upstream PR 并登记到 `docs/upstream_ledger.md` | 代码审查 + R1 |
| R8 | 传给插件的 kernel 源码必须是**自包含**的（构建期已展开所有 `"..."` include），只允许 `<cm/...>` 这类系统头；私有头使用 `rtext_` 前缀 | `tools/verify_kernel_sources.py`（构建期执行，失败则构建失败） |
| R9 | 不写任何跨版本兼容分支（例如 `#if OPENVINO_VERSION...`），版本不一致时直接报错 | 代码审查 + grep |

---

## 3. FlashVSR 依赖清单、归属与版本化规则

### 3.1 3 个 IR 中的算子

| 模型 | 非标准或有状态的算子 | 设备与属性 |
|---|---|---|
| `dit` | `BlockSparseAttention`×30、`DraftBlockMask`×30（`extension`）；`RMS`×90、`RoPE`×60（`ie_internal_opset`）；SDPA-13×30；MVN×91 | GPU，LATENCY，可选 `cache_dir` |
| `lq_proj_in` | `ReadValue`/`Assign`×1 | GPU |
| `tc_decoder` | `ReadValue`/`Assign`×9；Interpolate-11 | GPU，`cache_dir` |

int8 KV、`ffn_token_splits` 等参数在导出 IR 时已经固化。

### 3.2 归属裁决

**A 类：进入 extension**

| 编号 | 内容 | 迁移源（openvino.mx） | 落点 |
|---|---|---|---|
| A1 | BSA、DBM 的属性和 shape inference | `src/core/dev_api/openvino/op/*.hpp`、`src/core/shape_inference/include/*_shape_inference.hpp` | `common/` |
| A2 | BSA、DBM 的 op 类 | `src/core/src/op/*.cpp` | `core/` |
| A3 | reference 实现（测试基准），并补齐 int8 by-channel 读取和写回 | `src/core/reference/include/openvino/reference/*.hpp` | `reference/`（header-only） |
| A4 | 让只用 GPU 的进程也能读取 `ie_internal_opset` 的 `RMS`/`RoPE`：注册 `OpExtension` | 替代 mx 在 `xml_deserialize_util.cpp:1263-1284` 的硬编码 | `core/src/extension_entry.cpp` |
| A5 | GPU host 逻辑：几何计算、JIT 常量、参数、dispatch（约 1100 行，由 cldnn 实现改写为 SPI 实现） | `src/plugins/intel_gpu/src/graph/impls/cm/{block_sparse_attention,draft_block_mask}/*.cpp` | `gpu/providers/` |
| A6 | CM kernel：BSA 5 个、DBM 3 个 | 同上目录中的 `*.cm` | `gpu/cm/kernels/` |
| A7 | CM 私有头：`attention_layout.hpp`、`cm_int8_kv_decode.hpp`，以及 `cm_sdpa_common.hpp` 中 BSA 用到的部分 | `.../impls/cm/include/` | `gpu/cm/include/rtext_*.hpp` |
| A8 | 测试：type_prop、visitor；26 个以上 GPU 单测（**改写**为 OV API 级测试）；op 到 primitive 转换的约束测试 | fork 的 `core/tests/*`、`intel_gpu/tests/**` | `tests/` |
| A9 | 算子规格文档 | fork 的 docs | `docs/ops/` |
| — | mx 中 GPU 的 primitive、`_inst.h`、op 转换、registry（约 550 行） | — | **不迁移**，由 S2 的通用 `external_op` 取代 |
| — | ScatterUpdateCarry（#350） | — | **不迁移**，当前 IR 不使用 |

**B 类：独立 PR 提交 upstream，登记到 `docs/upstream_ledger.md`**

| 编号 | 修复 | 必要性 | 补充说明 |
|---|---|---|---|
| B1 | `RoPE::visit_attributes` 序列化 `cos_sin_ndims` | **必需**：缺失时 dit 在 GPU 上会**静默出错** | 如果目标 release 不包含 B1，可以用 §4.4 的读取侧补丁临时绕过 |
| B2 | GPU 在 `set_state`/`reset`/新建 request 后同步 assign 变量的 layout（mx #356） | **必需**：`tc_decoder` 依赖 | 无法绕过，目标 release 必须包含 |
| B3 | `MarkRMS`：RMS 保持 FP32（mx #331，改动位于 core 部分的 `mark_subgraphs_to_keep_in_mixed_precision`） | 待验证 | 由 L4 精度 A/B 决定。如果确实需要，**优先**在 extension 中实现为 GPU plugin 侧 pass（在 `PreCommon` 阶段给 RMS 打 `disable_fp16_compression` 标记，§6.5），而不是修改 core 部分；只有当问题对所有 plugin 都成立时，才提 upstream |
| B4 | MVN `REQD_SUB_GROUP_SIZE(32)`（mx #332） | 待验证 | 同上 |
| B5（可选） | `ie_internal_opset` 不依赖 CPU 插件也能被 IR 读取 | 体验改进 | A4 已经绕开 |

**C 类：已在 upstream，或与 FlashVSR 无关**：不处理。

### 3.3 算子版本化规则（N1：extension 自己的 `ve<N>` 命名空间）

**版本标识**

| 层面 | upstream | extension |
|---|---|---|
| C++ 类 | `ov::op::v13::ScaledDotProductAttention` | `ov::runtime_ext::op::ve13::ScaledDotProductAttention` |
| IR 键 `(type, version)` | `(ScaledDotProductAttention, opset13)` | `(ScaledDotProductAttention, ve13)` |
| `OPENVINO_OP` | `OPENVINO_OP("ScaledDotProductAttention", "opset13")` | `OPENVINO_OP("ScaledDotProductAttention", "ve13")` |

- `ve` 域与 upstream 的 `v`/`opset` 域**不相交**。upstream 将来发布 v14、v15 时不需要跳号，extension 也不需要为此改名。
- 代码中统一写成小写 `ve<N>`，口头和文档中的「VE13」指的就是它。

**场景划分**

| 场景 | 处理方式 | 示例 |
|---|---|---|
| OV 现有代码的 **bug**（序列化遗漏、插件运行时错误） | 提交 upstream PR，不做版本化 | B1、B2 |
| OV 现有算子的**语义扩展**（新增属性、输入或行为） | 在 extension 中**新增一个 `ve<N>` 版本**，upstream 原版本不变（向后兼容） | SDPA v13 需要新的 mask 模式 → 新增 `ov::runtime_ext::op::ve13::ScaledDotProductAttention` |
| 全新算子 | 在 extension 中新增，从 `ve1` 开始 | BSA、DBM → `ve1` |

**编号规则 N**

1. 扩展 upstream 的某个算子时，N 的**起点**等于它所基于的 upstream 版本号（基于 v13 就用 `ve13`），方便追溯来源。
2. 全新算子从 `ve1` 开始。
3. 同一个算子在 extension 内再次升级时，在 `ve` 域内**单调递增**（`ve13` → `ve14`）。旧版本的类保留，直到 `ops.yaml` 中记录已经没有 IR 在使用它。`ve14` 与 upstream 将来的 v14 互不相关。
4. `ops.yaml` 为每个 op 记录：`type`、`ve`、`base`（所基于的 upstream 版本，全新算子为空）、`status`、`legacy_aliases`。

**同名隔离约束**（与 upstream 同名时必须全部满足）

1. **不继承 upstream 的 op 类**：extension 的 op 必须直接继承 `ov::op::Op`。原因是 GPU 的 `CreateSingleLayerPrimitive` 会沿 `type_info->parent` 链查找 factory，一旦继承 upstream 的类，就会被**静默路由到内置实现**。
2. **plugin 按完整 type_info 匹配**：GPU 的内置 factory 与 S2 provider 都以 `(name, version)` 作为键（`DiscreteTypeInfo` 按值比较），同名但版本不同的 op 不会互相误配。S5（将来的 CPU provider）也必须**先于** `TypeFromName` 按完整 type_info 查找 provider。
3. **路由隔离测试**：CPU 插件目前按类型名分派（`TypeFromName`）。如果同名节点的 `isSupportedOperation` 不认这个类，就会抛出 `NotImplemented`，然后回退到 Reference；由于 `has_evaluate()=false`，最终报告不支持（`intel_cpu/src/node.cpp` 的 `NodesFactory::create`）。这依赖于 CPU 各个节点的类型检查足够严格，因此每个同名 op 都必须有测试，断言：
   - CPU 的 `query_model` 报告不支持（而不是被误配到同名的 CPU 节点）；
   - GPU 的 exec graph 中，该节点的 impl 是 `external`（而不是内置实现）。

**毕业**

- 算子迁入 upstream 时，由 upstream 分配**当时**的下一个 `vN`/`opsetN`。
- extension 保留一个只读别名，把旧 IR 中的 `(Type, ve<N>)` 映射到 upstream 的类，然后删除 extension 中的实现。

**历史兼容**

- 现有 FlashVSR IR 中的 `version="extension"` 通过只读别名映射到 `ve1`（D11），由 `ops.yaml` 的 `legacy_aliases` 记录。
- FlashVSR IR 重新导出后，即可删除这个别名。

---

## 4. common 与 core 层

### 4.1 属性与 shape inference（header-only 的 `common/`）

```cpp
// common/include/runtime_ext/common/block_sparse_attention_attrs.hpp
namespace ov::runtime_ext {
struct BlockSparseAttentionAttrs {
    bool causal = false;
    int64_t block_size_q = 128;
    int64_t block_size_kv = 128;
    bool write_to_cache = false;
    bool key_cache_by_channel = false;
    template <class V> void visit(V&& v);                         // 属性名的唯一事实来源
    static BlockSparseAttentionAttrs from_any_map(const ov::AnyMap&);  // GPU / CPU provider 使用
    ov::AnyMap to_any_map() const;                                // op 转 NodeView 时使用
};
template <class TShape>
std::vector<TShape> shape_infer(const BlockSparseAttentionAttrs&, const std::vector<TShape>& in);
}
```

- op 的 `visit_attributes`、`from_any_map`、`to_any_map` 都由 `visit()` 生成，避免属性名在不同地方不一致。
- `shape_infer` 被 op 的 `validate_and_infer_types` 和 GPU provider 的 `infer_outputs` 共同使用。这样 GPU 侧的 shape 推导不再像 mx 那样手写一份。

### 4.2 op 类

```cpp
namespace ov::runtime_ext::op::ve1 {
class OPENVINO_RUNTIME_EXT_API BlockSparseAttention : public ov::op::Op {   // 直接继承 Op（§3.3 隔离约束 1）
public:
    OPENVINO_OP("BlockSparseAttention", "ve1");   // D11
    // 输入：0 q, 1 key_cache, 2 value_cache, 3 key_cur, 4 value_cur, 5 block_mask, 6 write_indices [, scale]
    bool visit_attributes(ov::AttributeVisitor&) override;
    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override;
    bool has_evaluate() const override { return false; }   // D14
    const BlockSparseAttentionAttrs& attrs() const;
};
}
```

**`write_to_cache` 语义契约**（写入 `docs/ops/block_sparse_attention.md`）：

1. 执行时把 `key_cur`/`value_cur` 按 `write_indices` 写入**输入 1/2 的物理 buffer**。这是对输入的副作用，做法与 PagedAttention 相同。
2. 输入 1/2 必须直接连接 `Parameter`。由 provider 通过 `mutated_inputs()` 声明，插件负责强制检查（§6.3.4）。
3. 跨 infer 的状态能否保持，取决于调用方是否以零拷贝方式绑定 cache（USM_DEVICE RemoteTensor）。使用 host tensor 时，写入的是插件内部的副本。

DBM 采用同样的结构：属性为 `num_heads`、`seqlen`、`topk`、`batch_size`、`num_slots`、`key_cache_by_channel`，支持 6 输入和 7 输入两种形式。

### 4.3 reference（测试基准，同时是将来 CPU 实现的起点）

- header-only，放在 `reference/include/runtime_ext/reference/`。
- 覆盖 f16/f32、int8 by-channel 和写回。
- PoC 中**只被测试使用**，op 的 `evaluate` 不调用它。
- 将来的 CPU provider 可以先直接包装它（§6.4）。

### 4.4 extension 入口

```cpp
// core/src/extension_entry.cpp（示意）
static std::vector<ov::Extension::Ptr> make_extensions() {
    ov::runtime_ext::check_ov_version();   // 编译期 OPENVINO_VERSION_MAJOR/MINOR/PATCH 与运行期 get_openvino_version() 比较，不一致则抛异常
    return {
        std::make_shared<ov::OpExtension<ov::runtime_ext::op::ve1::BlockSparseAttention>>(),
        std::make_shared<ov::OpExtension<ov::runtime_ext::op::ve1::DraftBlockMask>>(),
        // 只读别名：现有 IR 中的 (BlockSparseAttention, "extension") → ve1（D11）
        ov::runtime_ext::make_legacy_alias<ov::runtime_ext::op::ve1::BlockSparseAttention>("extension"),
        ov::runtime_ext::make_legacy_alias<ov::runtime_ext::op::ve1::DraftBlockMask>("extension"),
        std::make_shared<ov::OpExtension<ov::op::internal::RMS>>(),        // A4
        ov::runtime_ext::make_rope_reader_extension(),                    // A4，可选包含 B1 的读取侧补丁
        std::make_shared<ov::runtime_ext::gpu::BlockSparseAttentionProvider>(),  // §6
        std::make_shared<ov::runtime_ext::gpu::DraftBlockMaskProvider>(),
        // plugin 侧 pass extension（§6.5），PoC 中只有演示用的 pass
    };
}
OPENVINO_CREATE_EXTENSIONS(make_extensions());
```

- **B1 读取侧补丁**：IR frontend 会**优先**查找 extension map（`xml_deserialize_util.cpp` 的 `create_node`）。
  - `make_rope_reader_extension()` 返回一个自定义的 `BaseOpExtension`。它构造 `ov::op::internal::RoPE`，读取标准属性，再额外读取 `config.cos_sin_ndims`。
  - 只有在目标 release 不包含 B1 时才需要它。B1 合入之后删除（由 `upstream_ledger.md` 跟踪）。
  - 它不属于「跨版本兼容代码」（R9），因为不根据版本做分支，只是对 IR 多读取一个字段。
- **只读别名** `make_legacy_alias<T>(legacy_version)`：一个自定义的 `BaseOpExtension`，其 `get_type_info()` 返回 `(T::type_name, legacy_version)`，`create()` 构造 `T`。它只影响 IR 读取；序列化时写出的是 `T` 自己的 `ve<N>`。L1 测试覆盖「读取旧 IR → 序列化 → 重新读取」。
- **RMS/RoPE 被重复注册**（CPU 插件导出了同样的 type_info）：需要 L1 测试覆盖。

---

## 5. 总体架构

### 5.1 分层视图

```text
  public release OV（安装包，同版本，包含 S1/S2/S3 与 B2）
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ benchmark_app / 应用 ── core.add_extension("libopenvino_runtime_extension.so")│
 │                                                                              │
 │ libopenvino.so                                                               │
 │   ├─ IR frontend ← OpExtension（BSA / DBM / RMS / RoPE）                      │
 │   └─ ICore::get_extensions()                                        [S1 新增] │
 │                                                                              │
 │ libopenvino_intel_gpu_plugin.so                                              │
 │   ├─ 按 op type 查找 GpuKernelProviderExtension                     [S2 新增] │
 │   ├─ 通用 external_op primitive + ExternalImpl（多 stage CM/OCL）    [S2 新增] │
 │   │     编译：kernels_cache；执行：回调 provider 的 dispatch                  │
 │   │     序列化：provider_id + attrs + stage 名 + KernelData + 内容哈希         │
 │   └─ plugin transformation pipeline 的约定阶段：                     [S3 新增] │
 │        注入 extension 的 pass ／ 用 PassConfig 调整 plugin 自己的 pass        │
 │   （core 部分的 transformation 不提供 hook，extension 不触碰）                │
 └──────────────────────────────────────▲───────────────────────────────────────┘
                                        │ 只通过抽象接口回调（OV 不依赖 extension）
 ┌──────────────────────────────────────┴───────────────────────────────────────┐
 │ libopenvino_runtime_extension.so   （源码树内构建，NEEDED 只有 libopenvino.so）│
 │   core/   op 类、shape inference、OpExtension、版本校验                       │
 │   gpu/    BSA / DBM provider：stage、JIT、参数、dispatch、内嵌的 CM 源码       │
 │   transformations/gpu/  PluginPassExtension（只作用于 plugin pipeline）        │
 │   cpu/    （将来）CpuKernelProviderExtension                                  │
 └──────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 release 兼容模型

| 项 | 规则 |
|---|---|
| 编译 extension 的源码 | 必须与目标 release **使用同一个 tag 或 commit** 的 OV 源码树 |
| 目标 release 的最低要求 | 包含 S1、S2（GPU provider 需要）、S3（pass 需要）和 B2；B1 可以用读取侧补丁替代 |
| 加载期校验 | extension 入口比较 OV 的 major.minor.patch；插件在使用 provider 前比较 `spi_version()`。任何一项不一致都立即报错，错误信息包含双方的版本 |
| SPI 版本规则 | S2/S3 的 SPI 头文件有任何改动，都必须提升对应的 `k*SpiVersion` 常量。CI 检查头文件哈希与登记值是否一致，防止改了接口却忘记升版本 |
| PoC 阶段的验证方法 | 当前 public release 还不包含 S1–S3，因此用「**模拟 release**」验证：用同一 commit、**不带** extra modules 构建并安装 OV，作为 release；再从另一个带 extra modules 的构建目录中只取出 extension 的 .so，加载到模拟 release 中运行（§9 Gate 6）。S1–S3 进入某个正式 release 之后，再补一次真实 release 验证 |

### 5.3 独立目录能否承载各类能力（回应 Q9）

| 能力 | 从独立目录接入的方式 | OV 侧需要 | 可行性 |
|---|---|---|---|
| 新 op（定义、shape、IR 读写） | `OpExtension` | 无（现有机制） | 已验证可行（template_extension 用的就是这个机制） |
| 读取 internal op（RMS/RoPE） | `OpExtension` | 无 | 可行 |
| GPU kernel | `GpuKernelProviderExtension`：kernel 源码以字符串形式内嵌在 .so 中，host 逻辑以回调形式提供 | S1 + S2 | 可行。代价是 S2 的通用 primitive，以及把约 1100 行 host 逻辑从 cldnn 写法改为 SPI 写法 |
| plugin 侧 transformation：注入新 pass | `PluginPassExtension::register_passes` | S1 + S3 | 可行，S3 的改动量小 |
| plugin 侧 transformation：调整已有 pass | `PluginPassExtension::configure`，通过 `PassConfig::disable/enable(DiscreteTypeInfo)` 按值匹配 | S1 + S3 | 可行。`PassConfig` 已提供按 type_info 启用和禁用的接口（`openvino/pass/pass_config.hpp`） |
| core 部分的 transformation（`src/common/transformations`、`src/core`） | **不在 extension 范围内**（N3） | — | 需要修改时走 upstream（B 类），或者改为 plugin 侧 pass 实现 |
| CPU kernel（将来） | `CpuKernelProviderExtension` | S1 + S5（将来） | 设计已预留（§6.4） |
| 测试 | extension 自带 gtest，只链接 `openvino::runtime` 和 extension 的源码 | 无 | 可行 |

**结论**：独立目录是可行的，而且更清晰。所有「插件内部」的能力都改为由插件通过 SPI 主动调用。**一次性代价集中在 S1–S3**，之后新增算子不再需要修改 OV。

### 5.4 目录结构

```text
src/runtime_extension/                # 根 src 下的独立目录（N2）；不被 src/CMakeLists.txt 引用
├── AGENTS.md                         # AI 编码约束（§11），只作用于本目录
├── README.md
├── CMakeLists.txt                    # 只支持 in-tree（OPENVINO_EXTRA_MODULES）；不满足时 FATAL_ERROR 并说明原因
├── ops.yaml                          # 算子清单：type、ve、base、legacy_aliases、设备、状态（R6 数据源）
├── cmake/
│   ├── rtext_kernels.cmake           # kernel 源码展开与内嵌（调用 OV 的 kernels_db_gen.py）
│   └── rtext_checks.cmake            # 构建期运行 verify_kernel_sources / 检查 NEEDED
├── docs/
│   ├── architecture.md
│   ├── add_new_op.md                 # 新增算子执行手册（含版本化规则 §3.3）
│   ├── upstream_ledger.md            # B / S 类依赖与状态、最低 release 要求
│   └── ops/{block_sparse_attention,draft_block_mask}.md
├── include/openvino/runtime_ext/     # 头文件（PoC 不安装，供测试和 extension 内部使用）
│   ├── visibility.hpp
│   └── op/ve1/{block_sparse_attention,draft_block_mask}.hpp   # 目录名与 ve<N> 命名空间一致
├── common/include/runtime_ext/common/
│   ├── {bsa,dbm}_attrs.hpp           # 属性结构体，包含 visit / AnyMap 互转
│   ├── {bsa,dbm}_shape_infer.hpp
│   ├── type_ids.hpp                  # 类型名与版本串常量
│   └── version_check.hpp
├── reference/include/runtime_ext/reference/{bsa,dbm}.hpp   # 测试基准
├── core/src/
│   ├── op/ve1/{block_sparse_attention,draft_block_mask}.cpp
│   ├── legacy_alias.hpp              # 只读别名（D11）
│   ├── rope_reader_extension.cpp     # A4 / B1 读取侧补丁
│   └── extension_entry.cpp
├── gpu/
│   ├── providers/block_sparse_attention_provider.{hpp,cpp}  # 实现 S2 的接口
│   ├── providers/draft_block_mask_provider.{hpp,cpp}
│   ├── providers/geometry.{hpp,cpp}  # 从 mx 迁移的几何、JIT、dispatch 计算（纯 C++，可在 CPU CI 上测试）
│   └── cm/
│       ├── sources.cmake             # 显式列表，不用 GLOB
│       ├── kernels/*.cm
│       └── include/rtext_sdpa_common.hpp, rtext_attention_layout.hpp, rtext_int8_kv_decode.hpp
├── transformations/                  # 只放 plugin 侧 pass（N3）；core 部分的改动走 upstream
│   ├── README.md                     # 两部分 transformation 的边界说明与接入规范（§6.5）
│   ├── gpu/                          # GPU plugin pipeline 的 PluginPassExtension
│   │   └── demo/                     # S3 的演示 pass（只用于测试）
│   └── cpu/README.md                 # 将来

├── cpu/README.md                     # 将来的 CPU provider 接入说明（§6.4）
├── tests/
│   ├── core/                         # L1：type_prop、属性、reference、IR 读写、版本校验
│   ├── provider_logic/               # L1.5：GPU provider 纯逻辑（stage 选择、dispatch、buffer 尺寸），不需要 GPU
│   ├── gpu_func/                     # L2/L3：OV API 级 GPU 测试
│   └── models/                       # 小模型构造器
└── tools/
    ├── check_purity.py               # R1/R2/R3/R5
    ├── check_op_completeness.py      # R6
    ├── verify_kernel_sources.py      # R8
    ├── flashvsr_io_compare.py        # 精度比对（§8.3）
    ├── flashvsr_bench_args.py        # 根据 dump 或配置生成 benchmark_app 参数
    └── flashvsr_acceptance.sh        # 一键执行验收（§8）
```

### 5.5 命名

| 对象 | 规范 |
|---|---|
| 命名空间 | `ov::runtime_ext`、`ov::runtime_ext::op::ve<N>`、`ov::runtime_ext::gpu`、`ov::runtime_ext::pass::{gpu,cpu}` |
| op 类型名 | 可以与 upstream 同名（满足 §3.3 的隔离约束）；全新算子使用描述性名称 |
| 版本串 | `"ve<N>"`（小写）；`"extension"` 只作为 BSA/DBM 的只读别名 |
| provider id | `<type_name>@<ve>`，例如 `BlockSparseAttention@ve1`，用于序列化和导入时查找 |
| kernel 入口名 | `rtext_<op>_<stage>`（插件再附加哈希） |
| 私有头 | `rtext_*.hpp` |

---

## 6. GPU 层

### 6.1 运行时链路

```text
read_model   : IR frontend → OpExtension（或 "extension" 只读别名）创建 ov::runtime_ext::op::ve1::BlockSparseAttention
compile_model: GPU Plugin
   1) exts = get_core()->get_extensions()                       [S1]
   2) providers = 筛选 GpuKernelProviderExtension（按 OV RTTI 值比较），校验 spi_version
   3) transform_model：被 provider 认领的节点强制走 new shape infer
   4) ProgramBuilder：没有内置 factory 但被 provider 认领 → 创建 external_op primitive
        primitive 保存：provider_id、attrs（AnyMap，由 visitor 采集）、输入数量、mutated_inputs
   5) 选择 impl：ExternalImplementationManager::validate → provider.validate(NodeView)
   6) 创建 ExternalImpl：provider.make_stages(NodeView) → 交给 kernels_cache 编译（batch_compilation=false）
infer        : ExternalImpl::execute
   - 读取 host_read_inputs（mem_lock）→ RuntimeView
   - execution_order(RuntimeView) → 对每个 stage 调用 dispatch(stage, RuntimeView) → 设置 gws/lws/scalars → 入队
export/import: 见 §6.3.5
```

### 6.2 S2：GPU Kernel Provider SPI（OV 侧新增，header-only）

- 位置：`src/plugins/intel_gpu/dev_api/openvino/runtime/intel_gpu/ext/kernel_provider.hpp`（P4 定稿）。
- 只依赖 `openvino/core/**`。插件与 extension 都 include 它。
- 以 INTERFACE target 的形式提供，target 名在 P4 确定。

```cpp
namespace ov::intel_gpu::ext {
inline constexpr uint32_t kGpuKernelSpiVersion = 1;

enum class DType : uint8_t { f16, f32, bf16, u8, i8, i32, i64, u32, boolean };
struct TensorDesc { DType type; std::vector<int64_t> dims; /* -1 表示动态维 */ };
struct DeviceCaps {
    uint32_t arch;            // 对应插件的 gpu_arch 枚举值（由 SPI 头定义映射）
    bool supports_immad;
    bool cm_jit_supported;
    bool use_cm;              // ExecutionConfig::get_use_cm()
};
struct NodeView {             // 选择 impl 和编译时使用；可能含动态维；可完整序列化
    std::string provider_id;
    ov::AnyMap attrs;
    std::vector<TensorDesc> inputs, outputs;
    DeviceCaps device;
};
struct HostValue { uint32_t input_idx; DType type; std::vector<uint8_t> bytes; };
struct RuntimeView : NodeView { std::vector<HostValue> host_inputs; };   // 执行时，全部维度为静态

enum class ArgKind : uint8_t { Input, Output, Internal, Scalar };
struct ArgBinding { ArgKind kind; uint32_t index; };
struct Scalar { enum class T : uint8_t { i32, u32, f32, i64 } t;
                union { int32_t i32; uint32_t u32; float f32; int64_t i64; } v; };
struct BufferSpec { size_t elements; DType type; };
enum class Lang : uint8_t { CM, OCL };
struct StageSpec {
    std::string name;                                            // 稳定 id，用于导入时重建 stage
    Lang lang = Lang::CM;
    std::string source;                                          // 自包含（R8）
    std::vector<std::pair<std::string, std::string>> defines;    // JIT 常量
    std::string build_options;                                   // 例如 "-cmc -Qxcm_register_file_size=256"
    std::vector<ArgBinding> args;                                // kernel 参数顺序
};
struct DispatchSpec { std::array<size_t, 3> gws{}, lws{}; std::vector<Scalar> scalars; };

class GpuKernelProviderExtension : public ov::Extension {
public:
    OPENVINO_RTTI("GpuKernelProviderExtension", "intel_gpu_ext", ov::Extension);
    virtual uint32_t spi_version() const { return kGpuKernelSpiVersion; }
    virtual ov::DiscreteTypeInfo op_type() const = 0;           // 认领的 op（按值比较）
    virtual std::string content_hash() const = 0;               // kernel 源码与 provider 逻辑的版本哈希，用于判断 cache 是否失效
    virtual ov::AnyMap capture_attrs(const ov::Node&) const = 0;  // 只在编译时调用（R4 的唯一例外）
    // ---- 图层面 ----
    virtual bool validate(const NodeView&) const = 0;           // dtype / shape / 设备能力检查
    virtual std::vector<TensorDesc> infer_outputs(const NodeView&) const = 0;  // 不依赖输入值
    virtual std::vector<uint32_t> host_read_inputs(const NodeView&) const { return {}; }
    virtual std::vector<uint32_t> mutated_inputs(const NodeView&) const { return {}; }
    // ---- impl 层面 ----
    virtual std::vector<StageSpec> make_stages(const NodeView&) const = 0;
    virtual std::vector<BufferSpec> internal_buffers(const RuntimeView&) const { return {}; }
    virtual std::vector<uint32_t> execution_order(const RuntimeView&, size_t n_stages) const;  // 默认按顺序执行全部 stage
    virtual void dispatch(uint32_t stage, const RuntimeView&, DispatchSpec&) const = 0;
    // 为 true 时，每次 execute 都重新计算 dispatch 和 scalar（不只在 shape 变化时）
    virtual bool dispatch_depends_on_values(const NodeView& nv) const { return !host_read_inputs(nv).empty(); }
};
}  // namespace ov::intel_gpu::ext
```

**约束**：

- provider 的所有方法都是 `const` 并且线程安全，因为多个 stream 或多次 compile 可能并发调用。
- provider 抛出的异常由插件包装成 `[GPU][external:<provider_id>] ...` 后继续抛出。
- 插件识别 provider 时使用 `ov::as_type_ptr`。它基于 `DiscreteTypeInfo` 按值比较（`src/core/src/type.cpp:56-82`），跨 DSO 成立，不依赖 C++ RTTI。
- Core 中保存的是 `SOExtension` 包装对象，插件先解包，但**持有外层指针**，以保证 .so 的生命周期（§6.3.6）。

### 6.3 S2 的插件侧实现要点

#### 6.3.1 复用的基础设施

| 组件 | 实现方式 |
|---|---|
| `external_op` primitive | 新增，通用（与具体算子无关），字段包括 provider_id、attrs、输入数量、mutated_inputs |
| `ExternalImpl` | 继承 `PrimitiveImplCM`/`PrimitiveImplOCL`（ocl_v2 的 stage 机制），复用 `execute_stage`、`set_kernels`、`get_arguments` 和 KernelData 的保存/加载 |
| `ExternalStageGenerator` | 继承 `KernelGeneratorBase`。从 `StageSpec` 生成 `KernelData`（不经过 `SourcesDB`）；设置 `batch_compilation=false`，避免与插件自带的 `cm_sdpa_common.hpp` 符号冲突；把 dispatch 函数桥接到 provider |
| `ExternalImplementationManager` | 支持 `shape_types::any`；`validate_impl` 调用 provider |
| ProgramBuilder 回退 | 内置 factory 优先；未命中且 provider 认领时，创建 `external_op` |
| exec graph | 节点类型显示 provider 的 op 类型名，impl 显示 `cm:external` |

#### 6.3.2 shape inference

- `external_op` 总是使用 new shape infer。
- `calc_output_layouts` 调用 `provider.infer_outputs`，输出格式为 bfyx、无 padding。
- `get_shape_infer_dependencies` 返回 `host_read_inputs`。

#### 6.3.3 host 读取与 scalar 陈旧问题

- mx 实现中 BSA 的 `scale`、DBM 的 `topk` 和 `valid_slots` 在 host 上读取，但 dispatch **只在 shape 或 impl 变化时**才重新计算。如果只是值变了，就会使用旧的 scalar（fork 的潜在缺陷）。
- 对 `dispatch_depends_on_values()==true` 的 provider，`ExternalImpl` 在**每次 execute** 时都重新读取 host 输入并重新计算 dispatch。
- L2 增加一个「shape 不变、只改值」的测试。
- 代价：host 读取会强制 stream 同步（mx 实现也是如此）。性能影响在 AC3 中衡量。

#### 6.3.4 被修改的输入（mutated inputs）

插件对 `mutated_inputs()` 声明的输入：

1. 断言其来源是 `Parameter`（替代 mx 在 op 转换时的断言）；
2. 禁止在这条边上插入 reorder 或 convert；
3. 在 out-of-order 队列上保证依赖关系正确；
4. 不复用这块 memory 给其他 primitive。

#### 6.3.5 model cache（D16）

| 时机 | 行为 |
|---|---|
| export | 写入 `provider_id`、`spi_version`、`content_hash`、`attrs`（AnyMap）、输入和输出描述、当前 stage 名列表，以及每个 stage 的 KernelData（通过 `BIND_BINARY_BUFFER_WITH_TYPE` 注册 `external_op` 和 `ExternalImpl`） |
| import | 插件通过 S1 获取 extension，按 `provider_id` 找到 provider，并校验 `spi_version`、`content_hash`；然后用 `make_stages(NodeView)` 重建 stage 骨架，再加载 KernelData |
| provider 缺失或哈希不一致 | 抛出明确异常 |

**注意**：Core 的 `load_model_from_cache` 对导入时的**任何异常**都会删除缓存并静默回退到重新编译，只打印 WARN（`core_impl.cpp` 的 fallback 分支）。因此：

- 验收时**必须**断言 compiled model 的 `ov::loaded_from_cache == true`，不能只看「能跑」。
- mx fork 的 BSA/DBM primitive **没有注册 `BIND_BINARY_BUFFER_WITH_TYPE`**，cache 导入很可能一直在静默回退。P0 需要实测确认，作为对照基准。

#### 6.3.6 生命周期

- compiled model 持有 provider 的 `SOExtension` 外层指针，保证在 compiled model 析构之前 .so 不会被卸载。
- import 得到的 compiled model 也一样持有。

### 6.4 CPU 的预留设计（Q5，PoC 不实现）

- 与 GPU 对称：`ov::intel_cpu::ext::CpuKernelProviderExtension` 位于 CPU 插件的 dev_api，header-only。
- 复用 `NodeView`、`TensorDesc`、`mutated_inputs`、`infer_outputs` 等**与设备无关**的概念。将来 S2 和 S5 的公共部分（`NodeView` 等）可以上提到 `openvino/runtime/ext/` 下的公共头中。

```cpp
class CpuKernelProviderExtension : public ov::Extension {
    // 与 GPU 相同：op_type / spi_version / content_hash / capture_attrs / validate / infer_outputs / mutated_inputs
    virtual std::vector<PortConfig> supported_port_configs(const NodeView&) const = 0;   // 精度与布局（ncsp 优先）
    virtual std::unique_ptr<ICpuExecutor> create_executor(const NodeView&) const = 0;
};
struct ICpuExecutor {
    virtual void execute(const std::vector<ov::Tensor>& in, std::vector<ov::Tensor>& out,
                         const CpuExecContext& ctx /* 线程池或 parallel_for 入口 */) = 0;
};
```

- CPU 插件的接入点：`Node::NodesFactory::create` 在回退到 Reference 之前先查找 provider。
- 第一版 CPU provider 可以直接包装 `reference/`。
- 已知约束：CPU 的 `TypeFromName` 按名字分派。S5 必须让 provider 按完整 type_info **先于** `TypeFromName` 匹配；在此之前，同名 op 依靠 §3.3 的路由隔离测试保证不会被误配。

### 6.5 Transformation 层（S3，D15，N3）

#### 6.5.1 边界：OV 的 transformation 分两部分

| 部分 | 位置 | 谁来执行 | extension 能否修改 |
|---|---|---|---|
| core 部分 | `src/common/transformations`（MOC、ConvertPrecision、`mark_subgraphs_to_keep_in_mixed_precision`、common fusion 等）、`src/core` 中的 pass | 各个 plugin 的 pipeline 和 frontend 共同调用，对所有设备生效 | **不能**。需要修改时走 upstream（B 类）；如果只对某个设备成立，就改为在 plugin 侧实现 |
| plugin 部分 | `src/plugins/intel_gpu/src/plugin/transformations/**` 与 `transformations_pipeline.cpp`；`src/plugins/intel_cpu/src/transformations/**` | 只有对应的 plugin 在 `compile_model` 和 `query_model` 时执行 | **可以**，但只能通过 S3：(a) 在约定的阶段**注入**新 pass；(b) 通过 `PassConfig` **启用或禁用** plugin 自己的 pass。不能直接修改 plugin 的源码 |

- extension 的 pass 可以**调用** core 部分的工具（pattern matcher、`ov::pass::Manager`、common 中的 utility pass、`disable_fp16_compression` 等 rt_info 标记），因为调用方向是 extension 调用 OV，这是允许的。
- 应用在 `compile_model` 之前自行运行 pass 的做法不属于 extension 的 transformation 能力（benchmark_app 不支持），不纳入设计。

#### 6.5.2 S3 接口（OV 侧新增，header-only，位于 core dev_api）

```cpp
namespace ov::ext {
inline constexpr uint32_t kPluginPassSpiVersion = 1;
// 阶段由各 plugin 映射到自己 pipeline 中的固定位置（P7 定稿），PoC 中 GPU 只实现前两个
enum class PluginPassStage : uint8_t { PreCommon, PostCommon, PreLowPrecision, PostLowPrecision, PreFinalize };

class PluginPassExtension : public ov::Extension {
public:
    OPENVINO_RTTI("PluginPassExtension", "ov_ext", ov::Extension);
    virtual uint32_t spi_version() const { return kPluginPassSpiVersion; }
    virtual std::string device() const = 0;                  // "GPU" / "CPU"
    virtual PluginPassStage stage() const = 0;
    // (a) 注入：在该阶段向 plugin 的 Manager 追加 pass
    virtual void register_passes(ov::pass::Manager&, const ov::AnyMap& compile_config) const {}
    // (b) 调整：在 plugin 构建 pipeline 之前，按 type_info 启用或禁用 plugin 自己的 pass
    virtual void configure(ov::pass::PassConfig&, const ov::AnyMap& compile_config) const {}
};
}
```

#### 6.5.3 plugin 侧语义

1. GPU 的 `TransformationsPipeline::apply` 在每个约定阶段，按 extension 的注册顺序调用匹配 `device()=="GPU"` 的 `register_passes`。
2. `configure` 在 pipeline 开始前统一调用一次。
   - `PassConfig` 以 `DiscreteTypeInfo` 为键，按值比较，所以 extension 可以只凭 pass 的名字和版本构造键，**不需要 include plugin 的内部头**（R3）。
   - 禁用一个不存在的 pass 名会被**记录 WARN**，不会静默忽略，防止 plugin 重命名 pass 后调整失效。
3. `query_model` 与 `compile_model` 走同一条 pipeline，保证两者对支持情况的判断一致。
4. **cache 键**：pass extension 改变了编译结果，因此要把所有生效的 pass extension 的 `content_hash` 计入 GPU 导出 blob 的校验字段（与 §6.3.5 一致），不一致时不导入。
5. IR frontend 遇到这类 extension 时会忽略它，这是期望的行为，因为它们由 plugin 消费。

#### 6.5.4 PoC 交付

- 一个演示 pass（只用于测试），证明「注入」和「调整」两条路径都可用：
  - 注入：在 `PreCommon` 阶段把一个测试用的模式改写为一个已有 op；
  - 调整：禁用某个 GPU plugin 的 pass，并验证图中可以观察到差异。
- 如果 B3 的 A/B 结论是「需要」，就用这条路径实现 FlashVSR 的 RMS FP32 标记（GPU 专用），作为第一个真实用例。
- FlashVSR 验收不依赖 S3。

---

## 7. OV 侧改动总表（全部为独立 commit 或 PR，不出现 extension 的名字）

| 编号 | 改动 | 位置 | 规模 | 门禁 |
|---|---|---|---|---|
| S1 | `ICore::get_extensions()`：带默认实现的虚函数，`CoreImpl` 返回 `get_extensions_copy()`（包含 Core 的和插件导出的） | `src/inference/dev_api/openvino/runtime/icore.hpp`、`core_impl.{hpp,cpp}` | 小 | inference 单测：add_extension 之后插件能取到 |
| S2 | GPU Kernel Provider SPI 头文件 + `external_op` + `ExternalImpl` + 管理器 + ProgramBuilder 回退 + 强制 new shape infer + 序列化 + mutated inputs 处理 | `intel_gpu/dev_api/...`、`intel_gpu/src/graph/...`、`intel_gpu/src/plugin/...` | 中到大 | 插件内用**玩具 provider**（例如两个 stage 的 add / scale 的 OCL kernel 和 CM kernel）做单测：动态 shape、scalar、host 读取、只改值、mutated input、多 stage、cache 导出和导入（断言 `loaded_from_cache`）、provider 缺失时报错 |
| S3 | `PluginPassExtension`（`register_passes` 注入，`configure` 调整）+ GPU pipeline 中的 2 个阶段调用点 + `configure` 的调用点 + 把 pass extension 的哈希计入 cache 校验 | core dev_api + `intel_gpu/src/plugin/transformations_pipeline.cpp`。**不修改** `src/common/transformations` | 小 | 插件单测：注入生效、禁用生效、禁用不存在的 pass 时有 WARN、pass extension 变化后 cache 不导入 |
| S4 | benchmark_app 新增 `-dump_outputs <dir>`：把**第一次 infer**（包括 warmup）的输出写成 `<name>.bin` 加 `outputs.json`（shape、element type） | `samples/cpp/benchmark_app` | 小 | 样例测试 |
| S5 | （将来）CPU Kernel Provider SPI | intel_cpu | — | — |
| B1、B2 | §3.2 | — | 小 | §9 P1 |

**S2 是 PoC 的主要工作量**。它在 upstream 中的价值独立于 FlashVSR：它让 GPU 插件第一次具备在 .so 外部提供 CM/OCL 多 stage kernel 的能力，替代受限的 XML custom layer。

---

## 8. benchmark_app 验收方案

### 8.1 输入数据来源（mx 侧，验收依赖）

- mx 在 3 个模型的 infer 调用处做 dump（mx 侧小改动，由 mx owner 负责）。
- 每次调用 dump 到 `<dir>/<model>/<call_idx>/{inputs,outputs}/<name>.bin`，外加 `meta.json`（名字、shape、element type、调用序号）。
- remote tensor（cache）在 infer **之前**拷贝回 host 再 dump。
- 使用**最小分辨率**配置（例如 `config_512.yaml`），控制数据量。
- 每个模型至少 dump 两次调用：
  - 第 0 次：初始状态，cache 为空；
  - 第 1 次：dit 的稳态 chunk，此时 cache 中已有写入，用来覆盖 ring cache 的读取路径。
- **有状态模型**（`lq_proj_in`、`tc_decoder`）只使用第 0 次调用做比对，因为 benchmark_app 无法注入中间状态。

### 8.2 性能验收

```bash
eval "$(python3 tools/flashvsr_bench_args.py --dump <dir> --model dit --call 1)"   # 生成 DATA_SHAPE / INPUTS
benchmark_app -m dit.xml -d GPU -extensions "$EXT" -hint latency \
              -data_shape "$DATA_SHAPE" -i "$INPUTS" -niter 50 -report_type no_counters
```

对 `lq_proj_in`、`tc_decoder` 做同样的操作；chunk0 和稳态分别运行一次。

### 8.3 精度验收（回应 Q7）

```bash
benchmark_app -m dit.xml -d GPU -extensions "$EXT" -data_shape "$DATA_SHAPE" -i "$INPUTS" \
              -niter 1 -dump_outputs /tmp/out_ext                         # S4
python3 tools/flashvsr_io_compare.py --ref <dir>/dit/1/outputs --out /tmp/out_ext --thresholds tests/accuracy_thresholds.yaml
```

**分级阈值**（`tests/accuracy_thresholds.yaml`，初始值在 P0 标定后锁定）：

| 级别 | 比较对象 | 判据 | 理由 |
|---|---|---|---|
| T0 | 同一个构建，无 cache 与有 cache（导入）两次运行 | **逐位相等** | kernel 和输入都相同，结果必须一致 |
| T1 | extension（upstream）与 mx fork，使用相同的 dump 输入 | 无 NaN/Inf；cosine ≥ 0.9999；`max_abs`、`mean_abs` 不超过 P0 标定的上限 | 两边除 BSA/DBM 外的其他 kernel 存在差异（upstream 比 fork 多 1622 个 commit），无法要求逐位相等 |
| T1-cal | P0 标定：`lq_proj_in`、`tc_decoder` 不含自定义 op，可以直接比较 upstream 与 fork 的差异 | 记录实测值；T1 的上限 = max(实测值 × 4, fp16 下限) | 用数据确定阈值，而不是拍脑袋 |
| T2 | L4 golden（mx harness）的逐 block 对比 | 沿用 mx golden 测试的阈值 | B3/B4 的 A/B 结论以此为准 |

### 8.4 model cache 验收（回应 Q8）

```bash
rm -rf /tmp/ovc && benchmark_app ... -cache_dir /tmp/ovc -dump_outputs /tmp/o1   # 第一次：compile 并导出
benchmark_app ... -cache_dir /tmp/ovc -dump_outputs /tmp/o2                       # 第二次：应当从 cache 导入
```

- 第二次运行时，在 benchmark_app 打印的 compiled model 属性中检查 `LOADED_FROM_CACHE: YES`。如果 benchmark_app 没有打印这个属性，就在 S4 中一起补上。
- 两次的输出满足 T0（逐位相等）。
- 第二次的 compile 耗时应明显下降（仅记录，不设门禁）。
- 负向用例：修改 extension 的 kernel 源码使 `content_hash` 变化后，第二次运行**不得**导入旧的 cache；此时出现 WARN 并重新编译是正确行为。

### 8.5 验收判据（AC）

| # | 判据 |
|---|---|
| AC1 | 3 个模型在 `-d GPU -extensions` 下 `read_model`、`compile_model`、infer 全部成功；dit 的 chunk0 和稳态两种 shape 都成功 |
| AC2 | exec graph 中 BSA/DBM 的 impl 为 `cm:external`，没有回退 |
| AC3 | 单 chunk 延迟与 mx fork 相差不超过 5%（相同 dump 输入、相同设备） |
| AC4 | 精度：T0 与 T1 满足 |
| AC5 | cache：`LOADED_FROM_CACHE: YES`，输出满足 T0，负向用例正确 |
| AC6 | release 兼容：在「模拟 release」上加载这个 .so，AC1–AC5 全部成立；`readelf` 满足 R2 |
| AC7 | 错误路径：不加载 extension 时报出 unsupported opset；在 CPU 上明确报告不支持；在不支持 CM 的设备上报出明确原因；版本不一致时报出明确错误 |

---

## 9. 执行计划（Phase 与 Gate）

> 通用规则：
> - 每个 Phase 结束都要贴出 Gate 的输出，并单独 commit。
> - S 类、B 类、extension 目录的改动**分属不同 commit**。
> - 没有 GPU 的环境必须明确写出「未验证」。

### P0 — 基线、标定、复现

| 步骤 | 内容 |
|---|---|
| 0.1 | 构建 upstream master（`ENABLE_INTEL_GPU=ON`、`ENABLE_CM_FOR_GPU=ON`、`ENABLE_TESTS=ON`）并安装，作为对照 |
| 0.2 | 用 upstream 的 benchmark_app 读取 dit.xml，记录**预期中的**失败信息 |
| 0.3 | 在 mx 侧实现 §8.1 的 dump，导出 3 个模型的数据 |
| 0.4 | 用 mx fork 运行 §8.2 和 §8.3，得到性能基准；同时运行 fork 自身的 T0，确认结果是确定性的 |
| 0.5 | 实测 fork 的 cache：查看 `LOADED_FROM_CACHE` 是否为 YES（预期为 NO，见 §6.3.5） |
| 0.6 | T1-cal：用 upstream 与 fork 分别运行 `lq_proj_in` 和 `tc_decoder`，标定阈值 |
| 0.7 | 从 fork 导出 A 类迁移源的快照（附录 B） |

**Gate 0**：基准数字、阈值文件草稿、0.2 和 0.5 的实测结论已记录；快照完整。

### P1 — upstream 修复（B 类）

- 1.1 完成 B1，1.2 完成 B2，各自附带测试。
- 1.3 B3、B4 只建分支，等 P6 的结论再决定。

**Gate 1**：B1、B2 是独立 commit，测试通过；`upstream_ledger.md` 草稿已写好。

### P2 — extension 骨架与规则

| 步骤 | 内容 |
|---|---|
| 2.1 | 按 §5.4 创建目录，加入 `AGENTS.md`、`README.md`、`ops.yaml`、`docs/` 骨架 |
| 2.2 | 编写 `CMakeLists.txt`：只支持 in-tree 构建，生成 MODULE；入口暂时为空，只包含版本校验 |
| 2.3 | 实现 `tools/check_purity.py`、`check_op_completeness.py`、`verify_kernel_sources.py` |
| 2.4 | 加入 `.github/instructions/runtime-extension.instructions.md`，内容只有一行，指向 `AGENTS.md` |
| 2.5 | 搭建「模拟 release」构建脚本：同一 commit 不带 extra modules 构建并安装到 `/tmp/ov_rel` |

**Gate 2**：

```bash
cmake -S . -B build_ext -DOPENVINO_EXTRA_MODULES=$PWD/src/runtime_extension -DENABLE_TESTS=ON && cmake --build build_ext -j
readelf -d build_ext/bin/intel64/Release/libopenvino_runtime_extension.so | grep NEEDED    # 只有 libopenvino 和系统库
python3 src/runtime_extension/tools/check_purity.py --all                                   # PASS
git grep -n runtime_extension -- src/CMakeLists.txt cmake/                                  # 0（OV 的 CMake 不引用 extension）
/tmp/ov_rel/samples/... benchmark_app -extensions <ext.so> -m <任意小模型> -d CPU -niter 1   # 能加载；改动版本常量后能看到明确报错
```

### P3 — core 层（A1–A4、A9 与 L1）

| 步骤 | 内容 |
|---|---|
| 3.1 | 在 `common/` 中实现 attrs 和 shape_infer |
| 3.2 | 实现 op 类（`ov::runtime_ext::op::ve1`，直接继承 `ov::op::Op`），`has_evaluate()=false`；实现 `"extension"` 只读别名 |
| 3.3 | 迁移 reference，并补齐 int8 by-channel 与写回 |
| 3.4 | 在入口中注册 RMS 和 RoPE reader（包括 B1 读取侧补丁） |
| 3.5 | L1 测试：type_prop、属性 round-trip、reference（与朴素实现对照）、IR 读写（包括旧版本串 `"extension"` → `ve1` → 再次读取）、RMS/RoPE 重复注册、版本校验 |
| 3.6 | 编写 `docs/ops/*.md` |

**Gate 3**：`ov_runtime_ext_core_tests` 全部通过；用模拟 release 加 extension 能对真实的 dit.xml 执行 `read_model`；在 CPU 上 compile 时给出明确的「不支持」（AC7）。

### P4 — OV SPI（S1、S2）

| 步骤 | 内容 |
|---|---|
| 4.1 | S1，附带测试 |
| 4.2 | 定稿 S2 的 SPI 头文件（§6.2），确定 `DeviceCaps.arch` 的映射，加入 SPI 头哈希检查 |
| 4.3 | 实现 `external_op`、`ExternalImpl`、`ExternalStageGenerator`、`ExternalImplementationManager`，以及 ProgramBuilder 回退 |
| 4.4 | 实现强制 new shape infer、mutated inputs、host 读取（每次 execute 都刷新）、序列化 |
| 4.5 | 实现玩具 provider，并编写 S2 门禁中列出的全部插件内测试 |

**Gate 4**：玩具 provider 测试全部通过；原有 GPU 测试没有回归（至少覆盖 plugin、state、caching 相关子集）；`git grep -i runtime_ext src/plugins src/inference src/core` 为 0。

### P5 — GPU provider（A5–A8）

| 步骤 | 内容 |
|---|---|
| 5.1 | kernel 源码展开与内嵌：`rtext_kernels.cmake` 调用 OV 的 `kernels_db_gen.py`，把私有头内联；用 `verify_kernel_sources.py` 校验（R8） |
| 5.2 | 把 mx 的 `resolve_geometry`、JIT、参数、dispatch 改写为 `providers/geometry.*` 中的纯函数，再由 provider 调用 |
| 5.3 | BSA provider：`make_stages` 返回 {prefill} / {decode, decode_finalization} / {prefill_multisource, cache_write_k, cache_write_v}；声明 3 个 decode buffer；`host_read_inputs={scale}`；`mutated_inputs={1,2}` |
| 5.4 | DBM provider：4 或 5 个 stage、4 个内部 buffer；`host_read_inputs={topk, valid_slots}`；`execution_order` 在 `valid_slots==0` 时跳过 `pool_k` |
| 5.5 | L1.5 provider 纯逻辑测试，在 CPU CI 上运行 |
| 5.6 | L2：把 mx 的 26 个以上 GPU 单测**按语义**改写为 OV API 级测试（单 op 模型与 reference 对比；用 RemoteTensor 验证写回；越界 slot；只改值；动态 shape 下的 shape 切换）。L3：mini-dit 小模型 |

**Gate 5**：L1.5 在 CPU 上通过；L2、L3 在 GPU runner 上通过，且 skip==0；R2 和 R3 检查通过。

### P6 — FlashVSR 端到端验收

| 步骤 | 内容 |
|---|---|
| 6.1 | 实现 S4（`-dump_outputs`），必要时补充打印 `LOADED_FROM_CACHE` |
| 6.2 | 实现 `flashvsr_bench_args.py`、`flashvsr_io_compare.py`、`flashvsr_acceptance.sh` |
| 6.3 | 在**模拟 release** 上运行 AC1–AC7 |
| 6.4 | L4 golden 测试，以及 B3/B4 的 A/B，结论写入 `upstream_ledger.md` |

**Gate 6**：AC1–AC7 全部满足，结果贴在 PR 描述中。

### P7 — S3、文档、CI

| 步骤 | 内容 |
|---|---|
| 7.1 | S3（注入与调整）与 `transformations/gpu/demo`，附带测试（不阻塞 P6）；如果 B3 需要，在这里实现 RMS FP32 的 GPU 侧 pass |
| 7.2 | 完成 `docs/architecture.md`、`add_new_op.md`、`upstream_ledger.md`（包含最低 release 要求） |
| 7.3 | CI 配置（见下表） |

| CI job | 内容 | 是否阻断 |
|---|---|---|
| (a) CPU | 带 extra modules 构建，运行 L0、L1、L1.5，检查 R2 | 阻断 |
| (b) GPU | self-hosted Intel-GPU runner，运行 L2、L3、AC1、AC5；支持 `workflow_dispatch` | 不阻断 |
| (c) 模拟 release | 不带 extension 的安装包，加上 extension 的 .so，运行 smoke 测试 | 阻断 |

**Gate 7**：3 个 CI job 都能运行；文档齐全；PR 描述列出 S、B 类 PR 的状态。

---

## 10. 路线图（PoC 之后）

| 项 | 内容 |
|---|---|
| CPU provider | 实现 S5；第一版直接包装 `reference/`，之后再做性能优化 |
| 公共抽象上提 | 把 `NodeView` 等与设备无关的类型上提到 `openvino/runtime/ext/`，供 GPU、CPU 和将来的 NPU 共用 |
| 清理别名 | FlashVSR IR 用 `ve1` 重新导出后，删除 `"extension"` 只读别名 |
| CPU 侧 pass | `transformations/cpu/`，在 CPU plugin pipeline 中实现 S3 的阶段调用点 |
| 毕业 | 算子成熟后迁入 upstream（按 §3.3「毕业」），保留只读别名，从 extension 中删除实现 |
| GenAI / mx 接入 | 头文件安装、header-only 构图工厂（基于 `BaseOpExtension::create`），以及从 mx 的 fork 切换到「upstream + extension」的方案 |
| Windows | 验证 D9 的工具链约束，以及 .dll 的加载 |

---

## 11. AI 编码约束（`AGENTS.md` 大纲）

1. **作用范围**：本目录。本目录之外的 OV 改动属于 S 类或 B 类，必须拆成独立 commit 或 PR，并登记到 `docs/upstream_ledger.md`。
2. **依赖方向**：遵守 R1–R5、R9。提交前运行 `python3 tools/check_purity.py --all`。
3. **新增算子**：按 `docs/add_new_op.md` 逐项执行：
   1. 在 `ops.yaml` 中登记，按 §3.3 确定 `type`、`ve<N>`、`base`；与 upstream 同名时补上路由隔离测试；
   2. 编写规格文档（包括副作用和设备支持）；
   3. `common/` 中的 attrs 和 shape_infer；
   4. op 类；
   5. `reference/`；
   6. L1 测试；
   7. （GPU）provider：geometry 纯函数、stage、kernel；
   8. L1.5 和 L2 测试；
   9. 运行 `check_op_completeness.py`。
4. **修改现有算子语义**：禁止直接修改，必须新增 `ve<N>` 版本（§3.3）。
5. **transformation**：只能写 plugin 侧的 pass（`transformations/<device>/`，通过 S3 注入或调整）。禁止修改 `src/common/transformations` 和 `src/core`，需要时登记为 B 类（§6.5.1）。
6. **GPU**：只能使用 S2 的 SPI，禁止 include 插件内部头；kernel 源码必须自包含（R8）；私有头加 `rtext_` 前缀；不使用 GLOB。
7. **cache 安全**：provider 不得依赖 `ov::Node`（R4）；修改 kernel、dispatch 或 pass 逻辑后，`content_hash` 必须随之变化。由构建期自动根据源码计算，禁止手写。
8. **版本**：不写跨版本兼容代码（R9）。
9. **风格**：沿用 OV 规范（版权头、SPDX、clang-format）；参见 `ov-ensure-coding-style` skill。
10. **验证**：每次修改至少运行 L0、L1、L1.5；涉及 GPU 时运行 L2 并贴出结果。没有 GPU 时必须写明「未验证」。

---

## 12. 风险登记

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| S2 被 upstream 接受的周期较长 | public release 中无法使用 | 尽早拆出 S1、S2 的 PR，用玩具 provider 测试证明其通用价值；PoC 期间用模拟 release 验收 |
| S2 的表达力不够（将来的 kernel 需要更多能力） | SPI 升版本 | SPI 有版本号并通过哈希检查；新增能力时升版本；extension 与 release 同步，不做兼容 |
| host 读取引入同步开销 | 性能 | 与 fork 行为一致；由 AC3 衡量；将来可以加「设备侧读取」能力 |
| 工具链 ABI 不一致 | 加载后崩溃 | D9；P2 的模拟 release 门禁；在文档中写明 release 使用的编译器版本 |
| Core 的 cache 导入失败时静默回退 | cache 看似可用，实际没有生效 | AC5 断言 `LOADED_FROM_CACHE`，并有负向用例 |
| 与 upstream 同名的 `ve<N>` op 被 CPU 按名字误配，或经由 GPU 的 parent 链匹配到内置实现 | 静默错误 | §3.3 隔离约束：不继承 upstream 类；每个同名 op 都有路由隔离测试（R6）；S5 先按完整 type_info 匹配 |
| extension 通过 `PassConfig` 禁用的 plugin pass 被 upstream 重命名 | 调整静默失效 | §6.5.3：禁用不存在的 pass 时记录 WARN；GPU CI 中把这条 WARN 视为失败 |
| RMS/RoPE 被重复注册 | IR 读取行为不确定 | L1 测试覆盖 |
| `rtext_sdpa_common` 私有副本与插件版本分叉 | 插件的修复不能自动同步过来 | 只复制 BSA 用到的部分；在 `upstream_ledger.md` 中记录来源 commit |
| 写回语义依赖零拷贝绑定 | benchmark_app 无法验证跨 chunk 的状态 | 文档写明契约；由 L2（RemoteTensor）和 L3 覆盖；benchmark_app 只比较单次调用 |
| 有状态模型无法注入中间状态 | 只能比较第 0 次调用 | §8.1 已限定 |
| mx 侧需要实现 dump | 验收依赖仓库外的改动 | 在 P0 完成，作为基线工作的一部分 |

---

## 13. 决策变更流程

- 发现与 §1 或 §2 冲突的事实 → **停止，回报**。回报内容包括：决策编号、`文件:行`、现象、两个候选方案及各自的改动面积。
- 禁止以下行为：
  - 在 OV 中引用 extension；
  - 新增 §7 之外的 OV 改动；
  - 把 B 类修复塞进 extension；
  - 修改 OV 现有 op 的语义；
  - 下调门禁阈值。
- 以下「需要实测确认」的项目，在对应 Phase 中确认后回写本文：
  - S2 头文件的位置和 target 名（P4）；
  - `DeviceCaps.arch` 的映射（P4）；
  - S3 的阶段插入点（P7）；
  - benchmark_app 是否打印 `LOADED_FROM_CACHE`（P6）；
  - 有状态模型的初始状态与 mx 第 0 次调用是否一致（P0）。

---

## 附录 A：v3 → v4 r3 对照（只涉及 OV 部分）

| v3 | v4 r3 |
|---|---|
| D1 基线 `experimental_path_ov_rt` | D1：迁移源为 openvino.mx `38c6f19e11`；D2：工作分支 `xp/poc_ov_extension` |
| D3 算子并入 `libopenvino.so`，`opset.cpp` 条件注册 | D4/D5：独立的 extension .so，通过 OpExtension 注册，OV 零引用 |
| GPU 通过修改 `plugin.cpp` 和 `primitives_list` 内置 | D7：S2 SPI + provider，extension .so 可用于 release |
| 目录分散在 `src/core/extension` 和 `src/plugins/intel_gpu/src/extension` | D3：根 `src` 下的单一目录 `src/runtime_extension/` |
| `ENABLE_OV_EXTENSION` 写在 OV 的 `features.cmake` 中 | D6：使用 `OPENVINO_EXTRA_MODULES`，OV 的 CMake 零改动 |
| 版本串 `"experimental_opset1"`，命名空间 `ov::op::internal::extension` | D10/D11：`ov::runtime_ext::op::ve<N>` + `"ve<N>"`；`"extension"` 作为只读别名 |
| — | D15：transformation 只做 plugin 侧（S3），core 部分不动 |
| genai 相关条款 | 不在本文范围（§10） |

## 附录 B：openvino.mx 迁移源快照（`thirdparty/openvino` @ `38c6f19e11`）

| 类 | 路径 | 落点 |
|---|---|---|
| A1/A2 | `src/core/dev_api/openvino/op/{block_sparse_attention,draft_block_mask}.hpp`，`src/core/src/op/*.cpp` | `common/`、`core/` |
| A1 | `src/core/shape_inference/include/{block_sparse_attention,draft_block_mask}_shape_inference.hpp` | `common/` |
| A3 | `src/core/reference/include/openvino/reference/{block_sparse_attention,draft_block_mask}.hpp` | `reference/` |
| A5 | `src/plugins/intel_gpu/src/graph/impls/cm/block_sparse_attention/block_sparse_attention.{cpp,hpp}`（770/171 行） | `gpu/providers/` |
| A5 | `src/plugins/intel_gpu/src/graph/impls/cm/draft_block_mask/draft_block_mask.{cpp,hpp}`（579/108 行） | `gpu/providers/` |
| A6 | 上面两个目录中的 `*.cm`（BSA 5 个、DBM 3 个，共 1856 行） | `gpu/cm/kernels/` |
| A7 | `.../impls/cm/include/{block_sparse_attention/attention_layout.hpp, cm_int8_kv_decode.hpp, cm_sdpa_common.hpp}` | `gpu/cm/include/rtext_*` |
| A8 | `src/core/tests/{type_prop,visitors/op}/*`，`src/plugins/intel_gpu/tests/unit/test_cases/{block_sparse_attention,draft_block_mask}.cpp`，`.../functional/**/block_sparse_attention_lowering_test.cpp` | `tests/`（GPU 测试按语义改写） |
| 不迁移 | `primitives/*.hpp`、`graph/{bsa,dbm}.cpp`、`*_inst.h`、`plugin/ops/*.cpp`、`registry/*_impls.cpp`，以及在 `primitives_list.hpp`、`registry.hpp`、`execution_config.cpp`、`graph.cpp`、`xml_deserialize_util.cpp` 中的单行改动 | 由 S2 的通用 `external_op` 和 A4 取代 |
