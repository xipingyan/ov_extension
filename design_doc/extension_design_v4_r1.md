<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO Runtime Extension 设计与执行文档 v4

> **文档定位**：`openvino` 仓库侧 runtime_extension 的**唯一权威设计 + 执行文档**。以 FlashVSR 为第一个落地用例。
> **与旧文档关系**：
> - `extension_design_v2.md`：保留其原则（OCP、算子语义与硬件实现分离、扩展既有 `ov::Extension`、GenAI 不直接链接 runtime_extension），**不再沿用**其具体落地路径（算子并入 `src/core`、`opset.cpp` 条件注册、C ABI 握手）。
> - `extension_plan-v3.md`：其 **fork_genai 部分（Phase 2–7）不受本文影响**；其 **fork_ov 部分（§2.3、§3.2、Phase 1、D3）由本文替代**。
> **目标分支**：`openvino:xp/poc_ov_extension`（基于 upstream master `187b96b939`）。
> **读者**：实施者与执行 agent。§1–§2 是不可偏离的约束，§3–§7 是架构，§8 是逐阶段执行计划与门禁。

---

## 0. 一页纸摘要

1. **runtime_extension 是 OpenVINO 的 experimental path**：在一个**物理自包含的目录** `src/extensions/runtime_extension/` 中快速实现和验证新算子，范围覆盖 core op、transformation、GPU kernel、CPU kernel。
2. **依赖方向单向**：extension 可以调用 OV（public API、dev API，Phase 1 还包括受控的 GPU 插件内部 API）；**OV 不得以任何形式引用 extension**，包括源码、头文件、符号，以及 OV 自身的 CMake。
3. **版本锁定**：extension 与 OV 同仓库、同 commit 构建，不做向前或向后的 ABI 兼容。运行时只做一次构建指纹校验，不一致就立即报错退出（fail fast）。
4. **两个产物**：
   - `libopenvino_runtime_extension.so`（core 层）：新算子的定义、shape inference、reference `evaluate`，通过 `OPENVINO_CREATE_EXTENSIONS` 导出。benchmark_app 用 `-extensions` 直接加载。
   - **GPU provider**（gpu 层）：Phase 1 以 OBJECT 库的形式**由 extension 自己的 CMake 注入** GPU 插件，用静态注册接入两个通用 hook；Phase 2 演进为独立 DSO，走 GPU Kernel SPI。
5. **FlashVSR 依赖的归属**：
   - 新算子 `BlockSparseAttention` 与 `DraftBlockMask`，以及它们的 GPU CM 实现 → 进 extension。
   - 对 OV 现有代码的修复（RoPE 的 `cos_sin_ndims` 序列化、GPU 变量状态 layout 同步、RMS 保持 FP32、MVN SIMD32）→ **作为独立 PR 直接提给 upstream**，不进 extension，在 extension 文档中登记依赖。
6. **验收**：benchmark_app 加载 extension 后，FlashVSR 的 3 个 IR（`dit` / `lq_proj_in` / `tc_decoder`）都能在 GPU 上 compile 并跑出性能数据；FlashVSR 新算子的精度由 extension 自带的分层测试保证（§6）。

---

## 1. 决策锁定表（v4）

| # | 议题 | 决策 | 理由 / 约束 |
|---|---|---|---|
| V4-D1 | 代码基线 | 以 **openvino.mx `38c6f19e11`** 中 #344、#352、#359 的 BSA/DBM 实现为迁移源 | 只有这个版本能跑当前 FlashVSR IR（dual-source、int8 by-channel KV、`write_to_cache`、7 输入 DBM）。plan_v3 引用的 `experimental_path_ov_rt` 是旧版本，不使用 |
| V4-D2 | 目录 | 全部 extension 代码放在 `src/extensions/runtime_extension/` 下，**不得**分散到 `src/core`、`src/plugins/*` | 自包含是「AI 按目录内的约束文档写代码」和「独立编译」的前提 |
| V4-D3 | OV → extension 引用 | **零引用**：OV 源码、OV 的 CMake、OV 的二进制都不含 extension 的路径、头文件或符号 | 由 §2 的 R1/R2 门禁脚本强制 |
| V4-D4 | 构建接入 | 通过 OV **既有的** `OPENVINO_EXTRA_MODULES` 机制接入（in-tree 模式），或以 developer package 独立构建（standalone 模式） | `cmake/extra_modules.cmake` 在 `add_subdirectory(src)` 之后处理 extra modules，此时所有 OV target（含 GPU 插件）都已存在；CMake 最低版本 3.26，CMP0079 为 NEW，允许跨目录对插件 target 执行 `target_link_libraries` |
| V4-D5 | C++ 命名空间 | `ov::runtime_ext`（op 放在 `ov::runtime_ext::op`） | 避免与 openvino.mx 的 `ov::op::internal::BlockSparseAttention` 以及将来可能 upstream 的同名类发生 ODR 冲突 |
| V4-D6 | IR 版本串 | Phase 1 保持 **`"extension"`** | 现有 FlashVSR IR 写的是 `version="extension"`，不需要重新导出。Phase 2 再引入专用的 `runtime_ext_opset1` 加别名（§9） |
| V4-D7 | core 产物 | `libopenvino_runtime_extension.so`（SHARED），target 名 `openvino_runtime_extension`，别名 `openvino::runtime_extension` | 链接 `openvino::runtime` + `openvino::core::dev`；`reference` 头只在实现中私有使用 |
| V4-D8 | GPU 产物（Phase 1） | OBJECT 库 `openvino_runtime_extension_gpu_obj${SUFFIX}`，由 extension CMake 链入 `openvino_intel_gpu_plugin${SUFFIX}` | GPU 插件是 MODULE 库、hidden visibility，外部 .so 无法链接其内部；Phase 1 用注入，Phase 2 改成 SPI + DSO |
| V4-D9 | GPU 与 core 产物的耦合 | GPU provider **不链接** core 产物：按 `DiscreteTypeInfo`（字符串值比较）匹配算子，用 `visit_attributes` 读取属性，shape inference 调用 header-only 的公共实现 | 避免插件出现 `DT_NEEDED` 依赖 `libopenvino_runtime_extension.so`；`DiscreteTypeInfo` 的 `operator<` / `operator==` 按 name/version 字符串比较（`src/core/src/type.cpp:56-82`），跨 DSO 成立 |
| V4-D10 | OV 侧通用 hook | 只允许 §4.8 列出的 **H1、H2** 两个 GPU 插件通用 hook，以独立 PR 提交 upstream | hook 不出现任何 extension 名字，未来任何扩展都可以复用 |
| V4-D11 | OV 通用修复 | §3.2 的 B 类修复以**独立 PR** 提交 upstream，**不进 extension** | 它们改的是 OV 已有算子和插件的行为，extension 无法覆盖；在 `docs/upstream_ledger.md` 中登记 |
| V4-D12 | CPU | Phase 1 只走 CPU 插件的 Reference 节点（core 产物的 `evaluate`），**用作精度基准，不做性能目标** | 生产 dit 用 int8 cache 加原地写回，CPU 没有 kernel；Phase 2 引入 CPU Kernel SPI |
| V4-D13 | Transformation | FlashVSR 本次**没有需要迁移的 pass**（BSA/DBM 在导出 IR 时已经生成）。保留 `transformations/` 目录骨架和规范，Phase 2 引入 PassExtension | 遵循 YAGNI，同时预留结构 |
| V4-D14 | 版本锁定 | 运行时比较构建指纹（OV build number 全字符串），不一致则 `create_extensions()` 抛异常 | 不做 C ABI manifest，也不做 COM 风格的 `query_interface`（版本已锁定，不需要） |
| V4-D15 | GenAI / mx 消费 | 提供 header-only 的 `openvino/runtime_ext/create_op.hpp`：消费方只链接 `openvino::runtime`，通过已加载 extension 的 `BaseOpExtension::create()` 构图 | 延续 plan_v3 红线 1（genai 不链接 runtime_extension）；genai 侧接入不在本次 PoC 范围内 |
| V4-D16 | 不做 | 目录自动扫描并 dlopen、C ABI 握手、跨版本兼容、CPack 独立发布组件、Python 绑定 | 安全性（避免库劫持）与范围控制 |

---

## 2. 红线与可检查规则（同时写入 extension 的 `AGENTS.md`）

| 规则 | 内容 | 自动检查 |
|---|---|---|
| R1 | OV 源码树（`src/extensions/runtime_extension/` 之外）不得出现 `runtime_ext`、`runtime_extension`、`RUNTIME_EXT` | `tools/check_purity.py --ov-tree`：`git grep` 结果必须为 0（本文档所在目录与 CI workflow 除外） |
| R2 | `libopenvino.so`、`libopenvino_intel_cpu_plugin.so` 不含 `runtime_ext` 符号；GPU 插件在 **OFF 构建**中不含；任何 OV 二进制都不 `NEEDED` extension 库 | `nm -DC` 与 `readelf -d` 检查（§8 Gate） |
| R3 | extension 可以 include 的 OV 头文件分三级：<br>(a) `openvino/**` public 头<br>(b) `openvino::core::dev` / `openvino::runtime::dev` 的 dev_api 头<br>(c) **GPU 内部头白名单**（§4.5.6） | `tools/check_purity.py --ext-includes`：(c) 之外的插件内部 include 一律报错 |
| R4 | GPU provider 不得 include core 产物的 op 类头文件（`openvino/runtime_ext/op/*.hpp`），只能用 `common/` | 同上 |
| R5 | `common/` 只允许依赖 `openvino/core/**` 中的 header-only 内容（`PartialShape`、`Dimension`、`AttributeVisitor` 等） | 同上 |
| R6 | 每个新算子必须同时提交：op 规格文档、type_prop 测试、attribute round-trip 测试、reference 测试；有 GPU 实现时还要提交 GPU 与 reference 的对比测试 | `tools/check_op_completeness.py`：按 `ops.yaml` 清单检查文件是否齐全 |
| R7 | 不修改 OV 已有算子的语义；需要修改时走 upstream PR，并登记到 `docs/upstream_ledger.md` | 代码审查 + R1 |
| R8 | CM/OpenCL kernel 源码不得依赖 OV 插件的 kernel 头（例如 `cm_sdpa_common.hpp`），需要的部分复制为私有副本，并加 `rtext_` 前缀 | `tools/verify_cm_sources.py`：展开后不得残留 `#include`，必需符号必须存在 |

---

## 3. FlashVSR 依赖清单与归属裁决

### 3.1 FlashVSR 三个 IR 的算子画像

| 模型 | 非标准或有状态的算子 | 运行设备 | 编译属性 |
|---|---|---|---|
| `dit` | `BlockSparseAttention`×30、`DraftBlockMask`×30（`extension`）；`RMS`×90、`RoPE`×60（`ie_internal_opset`）；SDPA-13×30；MVN×91 | GPU | `PERFORMANCE_HINT=LATENCY`，可选 `cache_dir` |
| `lq_proj_in` | `ReadValue`/`Assign`×1（变量 `cache_conv2`） | GPU | 同上 |
| `tc_decoder` | `ReadValue`/`Assign`×9（变量 `mem_state.0..8`）；Interpolate-11 | GPU | `cache_dir` |

int8 KV、`ffn_token_splits` 等都是导出 IR 时固化的，**不是**编译属性。

### 3.2 归属裁决

**A 类：迁入 runtime_extension**

| 编号 | 内容 | 来源（openvino.mx） | 迁入位置 |
|---|---|---|---|
| A1 | BSA、DBM 的 op 类、属性、shape inference、reference/`evaluate` | `src/core/dev_api/openvino/op/{block_sparse_attention,draft_block_mask}.hpp`；`src/core/src/op/*.cpp`；`src/core/shape_inference/include/*_shape_inference.hpp`；`src/core/reference/include/openvino/reference/*.hpp` | `common/`、`core/` |
| A2 | 读取 `ie_internal_opset` 的 `RMS`/`RoPE`：在 extension 入口注册 `OpExtension<ov::op::internal::RMS>` 和 `OpExtension<ov::op::internal::RoPE>` | 替代 mx 在 `xml_deserialize_util.cpp:1263-1284` 的硬编码 | `core/src/extension_entry.cpp` |
| A3 | GPU primitive 描述、graph node、`_inst.h`、op 到 primitive 的转换、impl registry | `intel_gpu/include/intel_gpu/primitives/*`；`src/graph/{bsa,dbm}.cpp`；`src/plugin/ops/{bsa,dbm}.cpp`；`src/graph/registry/*_impls.cpp` | `gpu/src/` |
| A4 | CM host impl（BSA 约 940 行、DBM 约 690 行） | `src/graph/impls/cm/{block_sparse_attention,draft_block_mask}/` | `gpu/src/impls/cm/` |
| A5 | CM kernel：BSA 5 个（prefill、prefill_multisource、cache_write、decode、decode_finalization），DBM 3 个（pool、score_softmax、topk_mask） | 同上 `*.cm` | `gpu/cm/kernels/` |
| A6 | CM 头：`attention_layout.hpp`、`cm_int8_kv_decode.hpp`，以及 `cm_sdpa_common.hpp` 中 BSA 用到的部分（私有副本） | `src/graph/impls/cm/include/` | `gpu/cm/include/rtext_*.hpp` |
| A7 | 测试：type_prop、visitor（537 行）；GPU 单测（约 2600 行，26 个以上 case）；转换测试（105 行） | fork 中的 `core/tests/*`、`intel_gpu/tests/unit/test_cases/*` | `tests/`（按 §6 重新分层） |
| A8 | 算子规格文档（约 810 行） | fork 的 docs | `docs/ops/*.md` |
| — | ScatterUpdateCarry（#350） | — | **不迁**：当前 IR 不使用，属于旧的 ring-buffer 方案 |

**B 类：独立 PR 提交 upstream（不进 extension，登记到 `docs/upstream_ledger.md`）**

| 编号 | 修复 | 必要性 | 规模 |
|---|---|---|---|
| B1 | `RoPE::visit_attributes` 序列化 `cos_sin_ndims`（[rotary_positional_embeddings.cpp](../openvino/src/common/transformations/src/ov_ops/rotary_positional_embeddings.cpp#L87-L106)） | **必需**。不修的话从 IR 读出的值为 0，`rope_opt.cpp:75` 算出的 offset 错误，dit 在 GPU 上**静默出错** | 1 行 + visitor 测试 |
| B2 | GPU 在 `set_state`/`reset` 或新建 infer request 后同步 assign 变量的 layout（`sync_assign_variable_layout`，mx #356） | **必需**。`tc_decoder` 会 `set_state(zeros)`/`reset` | 约 25 行 + 行为测试 |
| B3 | `MarkRMS`：RMS 保持 FP32（mx #331） | 待验证。upstream 曾合入后 revert，需要做 L4 精度 A/B | 约 24 行 |
| B4 | MVN `REQD_SUB_GROUP_SIZE(32)`（mx #332） | 待验证。upstream 的 MVN 之后已重构 | 1 行 |
| B5（可选） | 让 `ie_internal_opset` 不依赖 CPU 插件也能被 IR 读取（core 注册，或 GPU 也导出 `create_extensions`） | 体验改进。A2 已经绕开这个问题 | 小 |

**C 类：已在 upstream 或与 FlashVSR 无关**：AttnKernelMode、PagedAttention CM 相关、Qwen-VL、NPU、CI，以及 assign usm_host 等已合入 master 的内容。一律不处理。

---

## 4. 架构

### 4.1 分层视图

```text
 ┌─────────────────────── 消费方（不在本 PoC 范围内）───────────────────────┐
 │ benchmark_app  (-extensions libopenvino_runtime_extension.so)            │
 │ mx / genai     (core.add_extension(path) + create_op.hpp 构图)            │
 └──────────────┬───────────────────────────────────────────────────────────┘
                │ 只依赖 openvino::runtime
 ┌──────────────▼───────────── src/extensions/runtime_extension ────────────┐
 │  include/openvino/runtime_ext/   安装级头：op 类、create_op.hpp          │
 │  common/   header-only：attrs 结构体、shape_infer、AttrReader           │
 │  core/     libopenvino_runtime_extension.so                              │
 │            op 类 + evaluate + OPENVINO_CREATE_EXTENSIONS + 指纹校验     │
 │  gpu/      OBJECT 库 → 注入 openvino_intel_gpu_plugin（Phase 1）         │
 │            primitive / node / impl / CM kernel DB / 静态注册             │
 │  cpu/      Phase 1：空，走 Reference 回退                                │
 │  transformations/  Phase 1：空骨架                                      │
 └──────┬──────────────────────────────┬────────────────────────────────────┘
        │ 调用（允许）                  │ 调用（允许，白名单内）
 ┌──────▼──────────────┐   ┌───────────▼──────────────────────────────────┐
 │ libopenvino.so      │   │ openvino_intel_gpu_plugin                     │
 │ (core / dev_api)    │   │  H1: 外部 factory 注册（通用）                │
 │                     │   │  H2: 外部 op traits（通用）                   │
 └─────────────────────┘   └──────────────────────────────────────────────┘
        ▲                              ▲
        └──── OV 不引用 extension 的任何内容（R1/R2）────┘
```

### 4.2 目录结构（唯一权威形态）

```text
src/extensions/runtime_extension/
├── AGENTS.md                         # AI 编码约束（§7），仅作用于本目录
├── README.md                         # 构建、使用、目录说明
├── CMakeLists.txt                    # 入口：自动识别 in-tree / standalone 模式
├── ops.yaml                          # 算子清单（R6 完整性检查的数据源）
├── cmake/
│   ├── runtime_ext_mode.cmake        # 模式识别、选项
│   ├── runtime_ext_fingerprint.cmake # 生成 build fingerprint 头
│   └── runtime_ext_gpu.cmake         # 按 SUFFIX 构建 GPU OBJECT 库并注入插件
├── docs/
│   ├── architecture.md               # 本文 §4 的落地版本
│   ├── add_new_op.md                 # 新增算子的执行手册（AI 按步骤执行）
│   ├── upstream_ledger.md            # 依赖的 OV 修复和 hook 清单与状态
│   └── ops/
│       ├── block_sparse_attention.md
│       └── draft_block_mask.md
├── include/openvino/runtime_ext/     # 安装级公共头
│   ├── visibility.hpp                # OPENVINO_RUNTIME_EXT_API
│   ├── create_op.hpp                 # header-only 构图工厂（V4-D15）
│   └── op/
│       ├── block_sparse_attention.hpp
│       └── draft_block_mask.hpp
├── common/include/runtime_ext/common/    # header-only，core 与 gpu 共用
│   ├── block_sparse_attention_attrs.hpp
│   ├── draft_block_mask_attrs.hpp
│   ├── block_sparse_attention_shape_infer.hpp
│   ├── draft_block_mask_shape_infer.hpp
│   ├── attr_reader.hpp               # ov::AttributeVisitor → attrs 结构体
│   └── type_ids.hpp                  # 名字与版本串常量（"BlockSparseAttention", "extension"）
├── core/
│   ├── CMakeLists.txt
│   ├── src/op/block_sparse_attention.cpp
│   ├── src/op/draft_block_mask.cpp
│   ├── src/extension_entry.cpp       # OPENVINO_CREATE_EXTENSIONS + 指纹校验
│   └── reference/include/runtime_ext/reference/
│       ├── block_sparse_attention.hpp
│       └── draft_block_mask.hpp
├── transformations/
│   └── README.md                     # Phase 1 为空，说明未来 PassExtension 的接入规范
├── gpu/                              # 只在 in-tree 模式且 ENABLE_INTEL_GPU 时构建
│   ├── CMakeLists.txt
│   ├── src/register.cpp              # 静态注册：H1 factory + H2 traits
│   ├── src/plugin/ops/block_sparse_attention.cpp   # ov::Node → cldnn primitive
│   ├── src/plugin/ops/draft_block_mask.cpp
│   ├── src/primitives/block_sparse_attention.hpp   # cldnn::primitive 描述
│   ├── src/primitives/draft_block_mask.hpp
│   ├── src/graph/block_sparse_attention.cpp        # typed_primitive_inst、calc_output_layouts
│   ├── src/graph/draft_block_mask.cpp
│   ├── src/graph/include/{block_sparse_attention,draft_block_mask}_inst.h
│   ├── src/impls/cm/registry.cpp     # ov::intel_gpu::Registry<...> 特化
│   ├── src/impls/cm/rtext_kernel_generator.{hpp,cpp}  # 用扩展自己的 SourcesDB
│   ├── src/impls/cm/rtext_sources_db.{hpp,cpp}
│   ├── src/impls/cm/block_sparse_attention/*.{hpp,cpp}
│   ├── src/impls/cm/draft_block_mask/*.{hpp,cpp}
│   └── cm/
│       ├── sources.cmake             # 显式列表，不用 GLOB
│       ├── kernels/*.cm
│       └── include/rtext_sdpa_common.hpp, rtext_attention_layout.hpp, rtext_int8_kv_decode.hpp
├── cpu/
│   └── README.md                     # Phase 1：说明走 Reference；Phase 2 接入 CPU SPI
├── tests/
│   ├── CMakeLists.txt
│   ├── core/                         # L1：type_prop、attribute、reference、IR round-trip
│   ├── gpu_func/                     # L2/L3：OV API 级别的单算子与小模型测试（GPU 与 reference 对比）
│   ├── gpu_unit/                     # L2'：cldnn 级测试（只在 in-tree 构建，可选）
│   └── models/                       # 小模型生成器（C++ 构图，测试时生成）
└── tools/
    ├── check_purity.py               # R1/R2/R3/R4/R5
    ├── check_op_completeness.py      # R6
    ├── verify_cm_sources.py          # R8
    ├── gen_flashvsr_inputs.py        # 生成 benchmark_app 输入（.bin）与 data_shape
    └── flashvsr_benchmark.sh         # 验收脚本（§5）
```

### 4.3 命名规范

| 对象 | 规范 | 示例 |
|---|---|---|
| C++ 命名空间 | `ov::runtime_ext`；op 放在 `ov::runtime_ext::op`；GPU 侧放在 `ov::runtime_ext::gpu`，cldnn primitive 放在 `cldnn` 命名空间但加 `rtext_` 前缀 | `ov::runtime_ext::op::BlockSparseAttention`，`cldnn::rtext_block_sparse_attention` |
| op type name | 与 IR 一致，全局唯一，不与 OV 已有算子同名 | `BlockSparseAttention` |
| op 版本串 | Phase 1 为 `"extension"`（V4-D6），统一定义在 `common/type_ids.hpp` | `OPENVINO_OP(type_ids::kBSA, type_ids::kVersion)` |
| CMake target | `openvino_runtime_extension`、`openvino_runtime_extension_gpu_obj${SUFFIX}`、`ov_runtime_ext_*_tests` | — |
| 宏 | `OPENVINO_RUNTIME_EXT_*` | `OPENVINO_RUNTIME_EXT_API` |
| CM 文件 | `rtext_` 前缀，避免与插件中同名头互相遮蔽 | `rtext_sdpa_common.hpp` |

GPU primitive 加 `rtext_` 前缀的原因：cldnn 的 primitive type id 和序列化注册表是按名字的全局表，加前缀可以避免将来 upstream 引入同名 primitive 时冲突。

### 4.4 common 与 core 层

#### 4.4.1 属性与 shape inference 下沉到 header-only 的 `common/`

```cpp
// common/include/runtime_ext/common/block_sparse_attention_attrs.hpp
namespace ov::runtime_ext {
struct BlockSparseAttentionAttrs {
    bool causal = false;
    int64_t block_size_q = 128;
    int64_t block_size_kv = 128;
    bool write_to_cache = false;
    bool key_cache_by_channel = false;
    // 与 IR <data> 中的属性名一一对应（visit_attributes 与 AttrReader 共用同一张表）
    template <class V> void visit(V&& v) {
        v("causal", causal); v("block_size_q", block_size_q); v("block_size_kv", block_size_kv);
        v("write_to_cache", write_to_cache); v("key_cache_by_channel", key_cache_by_channel);
    }
};

// 纯函数：只依赖 attrs 和输入 shape；core 的 validate_and_infer_types 与 GPU 的 calc_output_layouts 都调用它
template <class TShape>
std::vector<TShape> shape_infer(const BlockSparseAttentionAttrs& attrs, const std::vector<TShape>& in);
}  // namespace ov::runtime_ext
```

- `attrs.visit()` 是属性名的**唯一事实来源**。op 的 `visit_attributes` 和 GPU 侧的 `AttrReader` 都由它生成，防止两边属性名不一致。
- shape inference 从 mx 的 `*_shape_inference.hpp` 迁移过来，签名改为接收 `attrs`，不再接收 op 指针。

#### 4.4.2 op 类

```cpp
// include/openvino/runtime_ext/op/block_sparse_attention.hpp
namespace ov::runtime_ext::op {
class OPENVINO_RUNTIME_EXT_API BlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttention", "extension");   // V4-D6
    // 输入：0 q, 1 key_cache, 2 value_cache, 3 key_cur, 4 value_cur, 5 block_mask, 6 write_indices
    bool visit_attributes(ov::AttributeVisitor& v) override;   // 由 attrs.visit 生成
    void validate_and_infer_types() override;                   // 调用 common::shape_infer
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override;
    bool has_evaluate() const override;                         // f16/f32/bf16，以及 u8 by-channel
    bool evaluate(ov::TensorVector& out, const ov::TensorVector& in) const override;
    const BlockSparseAttentionAttrs& attrs() const;
};
}
```

**`write_to_cache` 语义契约**（写入 `docs/ops/block_sparse_attention.md`）：

1. 当 `write_to_cache=true` 时，算子在计算之后，把 `key_cur`/`value_cur` 按 `write_indices` 写入**输入 1/2 的物理 buffer**。这是对输入的副作用，与 PagedAttention 对 `key_cache` 的处理方式相同。
2. 输入 1/2 必须**直接连接 `Parameter`**。GPU 的转换代码会断言这一点；core 的 `validate_and_infer_types` 只给出警告，不阻断。
3. 跨 infer 的状态能否保持，取决于调用方是否以零拷贝方式绑定 cache（GPU 上用 USM_DEVICE RemoteTensor）。host tensor 或 benchmark_app 的随机输入**不保证**写回可见。
4. reference `evaluate` 实现**完整语义**，包括 int8 by-channel 的读取和写回。写回直接写入 `in[1]`、`in[2]` 的 tensor 内存，用作 GPU 测试的基准（这是 V4-D1 相对 mx 的增强：mx 的 `evaluate` 不支持 u8，也不写回）。

DBM 采用同样的结构，属性为 `num_heads`、`seqlen`、`topk`、`batch_size`、`num_slots`、`key_cache_by_channel`，支持 6 输入和 7 输入两种构造（带 `valid_slots`）。

#### 4.4.3 extension 入口与指纹校验

```cpp
// core/src/extension_entry.cpp
#include "runtime_ext_fingerprint.hpp"   // 构建时生成：kBuiltAgainstOvBuild
OPENVINO_CREATE_EXTENSIONS(([] {
    const std::string runtime_build = ov::get_openvino_version().buildNumber;
    OPENVINO_ASSERT(runtime_build == ov::runtime_ext::kBuiltAgainstOvBuild,
                    "[runtime_extension] built against OpenVINO ", ov::runtime_ext::kBuiltAgainstOvBuild,
                    " but loaded into ", runtime_build, ". Rebuild the extension with the same OpenVINO commit.");
    return std::vector<ov::Extension::Ptr>{
        std::make_shared<ov::OpExtension<ov::runtime_ext::op::BlockSparseAttention>>(),
        std::make_shared<ov::OpExtension<ov::runtime_ext::op::DraftBlockMask>>(),
        // A2：让只用 GPU 的进程也能读取 ie_internal_opset
        std::make_shared<ov::OpExtension<ov::op::internal::RMS>>(),
        std::make_shared<ov::OpExtension<ov::op::internal::RoPE>>(),
    };
}()));
```

- 指纹来源：in-tree 模式取 OV 构建的 build number（与 `ov::get_openvino_version().buildNumber` 使用同一来源）；standalone 模式取 developer package 记录的同一字段。**P2 阶段需要实测确认这个 CMake 变量来源**，不得使用「大概相同」的版本号。
- `OPENVINO_CREATE_EXTENSIONS` 的实际宏签名以 [extension.hpp](../openvino/src/core/include/openvino/core/extension.hpp#L36-L57) 为准，上面的写法只是示意。
- RMS/RoPE 可能被重复注册（CPU 插件也会注册同一个 type_info），**需要一条测试**：同一个 Core 先 compile CPU、再读取 dit IR，应当没有报错，且 op 类型正确。

#### 4.4.4 `create_op.hpp`（V4-D15，给 genai/mx 用）

```cpp
// header-only：只依赖 openvino::runtime（以及 dev_api 中 inline 的 so_extension.hpp）
namespace ov::runtime_ext {
class OpFactory {
public:
    explicit OpFactory(const std::filesystem::path& ext_lib);   // ov::detail::load_extensions(path)
    std::shared_ptr<ov::Node> create(const ov::DiscreteTypeInfo& type,
                                     const ov::OutputVector& inputs,
                                     const ov::AnyMap& attrs) const;   // 查找 BaseOpExtension 后调用 create(inputs, MapVisitor)
private:
    std::vector<ov::Extension::Ptr> m_exts;   // 持有 SOExtension，保证 .so 的生命周期
};
}
```

消费方用 `core.add_extension(path)` 读取 IR，用 `OpFactory(path)` 构图。两者对同一个 .so 的 `dlopen` 共享同一个句柄。

### 4.5 GPU 层（Phase 1：注入插件）

#### 4.5.1 构建注入

```cmake
# cmake/runtime_ext_gpu.cmake（只在 in-tree 模式执行；extra modules 在 add_subdirectory(src) 之后处理）
foreach(stack_suffix IN ITEMS "" "_ocl")                 # 兼容 GPU_RT_TYPE=COMBINED 的两个 stack
    set(plugin openvino_intel_gpu_plugin${stack_suffix})
    set(graph  openvino_intel_gpu_graph${stack_suffix})
    if(NOT TARGET ${plugin})
        continue()
    endif()
    set(obj openvino_runtime_extension_gpu_obj${stack_suffix})
    add_library(${obj} OBJECT ${RTEXT_GPU_SOURCES})
    target_link_libraries(${obj} PRIVATE ${graph} openvino::runtime openvino::core::dev)
    target_include_directories(${obj} PRIVATE
        ${RTEXT_ROOT}/common/include ${RTEXT_GPU_CODEGEN_INCDIR}
        ${RTEXT_GPU_INTERNAL_INCLUDE_ALLOWLIST})          # R3(c) 白名单，见 4.5.6
    add_dependencies(${obj} rtext_cm_codegen${stack_suffix})
    target_link_libraries(${plugin} PRIVATE ${obj})       # 跨目录链接，CMP0079 允许
endforeach()
```

- 选项名为 `ENABLE_OV_RUNTIME_EXTENSION_GPU`，默认 ON，**由 extension 自己定义**，OV 的 `features.cmake` 不做任何改动。
- 不是在 OV 构建中启用 extension 时（即没有设置 `OPENVINO_EXTRA_MODULES`），GPU 插件的二进制与 master **逐字节一致**，可作为 R2 的检查依据。
- **P2 需要实测确认**：`openvino_intel_gpu_graph${SUFFIX}` 的 PUBLIC include 和依赖是否足以编译 impl；不够的部分列入白名单。

#### 4.5.2 注册（依赖 OV hook H1/H2）

```cpp
// gpu/src/register.cpp
namespace {
const ov::DiscreteTypeInfo kBSA{"BlockSparseAttention", "extension"};   // 来自 common/type_ids.hpp
const bool registered = [] {
    ov::intel_gpu::ExternalFactoryRegistry::add(kBSA, &CreateBlockSparseAttentionOp,
                                                {/*requires_new_shape_infer=*/true});
    ov::intel_gpu::ExternalFactoryRegistry::add(kDBM, &CreateDraftBlockMaskOp, {true});
    return true;
}();
}
```

- 静态初始化只写入 H1 内部用函数级 static 实现的列表，**不直接操作** `ProgramBuilder::factories_map`。后者是类的 static 成员（`program_builder.hpp`），跨 TU 的初始化顺序不确定。
- `Plugin::register_primitives()` 在完成内置注册之后，把外部列表并入 `factories_map`（H1 的一部分）。

#### 4.5.3 op 到 primitive 的转换

```cpp
void CreateBlockSparseAttentionOp(ov::intel_gpu::ProgramBuilder& p, const std::shared_ptr<ov::Node>& op) {
    auto attrs = ov::runtime_ext::read_attrs<BlockSparseAttentionAttrs>(*op);   // AttrReader，不做 dynamic_cast
    if (attrs.write_to_cache) {
        OPENVINO_ASSERT(ov::is_type<ov::op::v0::Parameter>(op->get_input_node_ptr(1)) &&
                        ov::is_type<ov::op::v0::Parameter>(op->get_input_node_ptr(2)),
                        "[GPU][runtime_ext] write_to_cache requires key/value cache to be Parameters");
    }
    p.add_primitive(*op, cldnn::rtext_block_sparse_attention(layer_type_name_ID(op), p.GetInputInfo(op), attrs));
}
```

#### 4.5.4 primitive、node 与 impl

- `cldnn::rtext_block_sparse_attention` 的 primitive、`typed_primitive_inst`、`calc_output_layouts`（调用 `common::shape_infer`）都从 mx 迁移，按 §4.3 改名。
- impl 注册通过特化 `ov::intel_gpu::Registry<cldnn::rtext_block_sparse_attention>`（`registry.hpp` 的模板特化机制），**插件不需要修改**。
- `validate_impl` 保留 mx 的条件：`check_cm_jit_support`、`supports_immad`、`config.get_use_cm()`。不满足时 `query_model` 返回不支持，compile 立即报错并给出明确原因。
- 序列化：primitive 和 impl 使用 `BIND_BINARY_BUFFER_WITH_TYPE` 等既有宏注册，保证 `cache_dir` 的导出和导入可用。导入时 extension 代码就在插件内，不存在 .so 生命周期问题（这是 Phase 1 注入方案的优点）。

#### 4.5.5 CM kernel 数据库

- 插件的 `cm::KernelGenerator::build_code()` 是静态函数，并且固定使用插件的 `SourcesDB`（`impls/cm/utils/kernel_generator.cpp:14-30`）。
- extension 提供 `RtextKernelGenerator`，派生自 `cm::KernelGenerator`，**重写 `get_kernel_data()`**，改用 `RtextSourcesDB`。其余虚函数（参数、JIT、入口、编译选项）沿用。
- 代码生成**复用 OV 的 `kernels_db_gen.py -lang cm`**（extension 调用 OV 工具，方向允许），输出 `rtext_cm_kernel_sources.inc`。
- 生成后执行 `tools/verify_cm_sources.py`：
  - 展开后不得残留 `#include`；
  - 必需符号必须存在（例如 `REG_M`）；
  - 不满足就构建失败。
  - 这是为了防止「缺失头文件被静默替换为空字符串」这类问题再次出现。
- 如果 P5 实测发现 `get_kernel_data()` 不可重写或无法复用，再把「生成器可注入 SourcesDB」作为 H3 提给 upstream。**在那之前不新增 hook。**

#### 4.5.6 GPU 内部 API 白名单（R3(c)，同时是 Phase 2 SPI 的初稿）

| 类别 | 允许使用 | 用途 |
|---|---|---|
| 插件层 | `ProgramBuilder`（`add_primitive`、`GetInputInfo`、`use_new_shape_infer`）、`layer_type_name_ID`、H1/H2 头文件 | 转换与注册 |
| primitive 与 graph | `cldnn::primitive_base<>`、`typed_program_node<>`、`typed_primitive_inst<>`、`layout`、`kernel_impl_params` | primitive 与 node |
| impl | `ImplementationManager`、`Registry<>`、`cm::KernelGenerator`、`PrimitiveImplCM`（以 P5 迁移时的实际用法为准）、`KernelData`、`Arguments` | impl |
| 运行时 | `engine`、`device_info.supports_immad`、`check_cm_jit_support`、`ExecutionConfig::get_use_cm` | 能力判断 |
| 序列化 | `BinaryOutputBuffer`、`BinaryInputBuffer`、`BIND_BINARY_BUFFER_WITH_TYPE` | model cache |

- 白名单以 include 路径的形式写进 `cmake/runtime_ext_gpu.cmake` 和 `tools/check_purity.py`，**两处由同一个文件生成**。
- 新增条目必须在 PR 中说明理由。条目数量就是 Phase 2 SPI 需要覆盖的面积。

### 4.6 CPU 层

- Phase 1：CPU 插件遇到未知算子时，如果 `has_evaluate()` 返回 true，就走 Reference 节点（`intel_cpu/src/nodes/reference.cpp`）。BSA/DBM 的 reference 支持 int8 和写回之后，**小规模**模型可以在 CPU 上跑通，用于 L1/L3 精度基准。
- 不承诺 CPU 性能，也不对 CPU 跑生产规模的 dit 做验收。
- 注意 CPU 的 `TypeFromName` 按名字匹配；新算子不得与 CPU 已有节点同名（R6 检查）。

### 4.7 Transformation 层

- Phase 1 为空。`transformations/README.md` 规定：
  1. pass 必须基于公共 opset 或 `ov::runtime_ext::op`，不得依赖插件内部 op；
  2. Phase 1 期间如果需要 pass，只能由应用在 `compile_model` 之前用 `ov::pass::Manager` 显式执行（benchmark_app 不支持这一路径）；
  3. Phase 2 通过 PassExtension 加插件阶段 hook 注入（§9）。

### 4.8 OV 侧通用 hook（独立 PR，不含任何 extension 名字）

| Hook | 位置 | 内容 | 为什么通用 |
|---|---|---|---|
| **H1** 外部 factory 注册 | `intel_gpu/include/intel_gpu/plugin/external_factory_registry.hpp`（新增），`plugin.cpp` 中 `register_primitives()` 的末尾 | `ExternalFactoryRegistry::add(const DiscreteTypeInfo&, factory_t, OpTraits)`；列表用函数级 static 存储；`register_primitives()` 把它并入 `factories_map`，内置 factory 优先 | 任何链入插件的模块都能注册新算子，不用修改 `primitives_list.hpp` |
| **H2** 外部 op traits | `src/runtime/execution_config.cpp` 中的 `requires_new_shape_infer()` | 查询 `ExternalFactoryRegistry::traits(type_info).requires_new_shape_infer`（traits 表放在 runtime 层，避免 runtime 反向依赖 plugin 层） | 替代 mx 在该函数里硬编码 `is_type<BSA/DBM>` 的做法 |

- 每个 hook 都附带插件内的单测：用一个测试专用的假算子注册，验证 query 和 compile 生效。这样 hook 的正确性不依赖 extension。
- **不新增其他 hook**。实施中发现缺口时，按 §10 的变更流程处理。

### 4.9 构建模式

| 模式 | 命令 | 产物 | 用途 |
|---|---|---|---|
| in-tree | `cmake -S openvino -B build -DOPENVINO_EXTRA_MODULES=$PWD/openvino/src/extensions/runtime_extension -DENABLE_TESTS=ON` | core .so、注入了 extension 的 GPU 插件、全部测试 | 开发、CI、FlashVSR 验收 |
| standalone | `cmake -S openvino/src/extensions/runtime_extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ov_install>/developer_package/cmake` | 只有 core .so 和 core 测试（GPU 部分自动跳过，并输出 STATUS 说明原因） | 验证「客户独立编译」的 core 部分；Phase 2 起 GPU 部分也能独立编译 |

- 模式识别：`if(TARGET openvino::runtime AND DEFINED OpenVINO_SOURCE_DIR)` 视为 in-tree，否则调用 `find_package(OpenVINODeveloperPackage REQUIRED)`。
- 安装：in-tree 模式下，core .so 安装到 `runtime/lib/<arch>/`（与 template_extension 的做法一致），公共头安装到 `runtime/include/openvino/runtime_ext/`，组件名 `runtime_extension`，默认 `EXCLUDE_FROM_ALL`。
- **P2 需要实测确认** extra module 中定义的 install 规则会生效。

---

## 5. benchmark_app 验收方案

### 5.1 前提

- 已经合入 B1（cos_sin_ndims）和 B2（state 同步）。否则 dit 会静默出错，或 tc_decoder 的状态异常。
- 设备支持 CM 且 `supports_immad`（例如 Arc/LNL/BMG 等 Xe2 及以上）。

### 5.2 `tools/gen_flashvsr_inputs.py`

- **输入**：模型目录、分辨率（默认 1280x768）、chunk 类型（`chunk0` 或 `steady`）。
- **输出**：
  1. 每个输入一个 `.bin` 文件：
     - cache 用全 0（int8 的 scale/zp 为 0，不会产生 NaN）；
     - `topk`、`cache_write_slot`、`cache_valid_slots`、`rope_temporal_offset` 按 mx 的公式计算；
     - rope 表取自 `rope_freqs.f32.safetensors`；
     - `local_mask` 按 `local_range=11` 生成。
  2. benchmark_app 所需的 `-data_shape` 和 `-i` 参数字符串。
- 公式来源（迁移时逐条在脚本中注明出处）：
  - `one_len = (H/128)·(W/128)`，`Lk_cache = 3·one_len·128`；
  - `topk = int(one_len² · 2.0 · 768·1280 / (H·W)) − 1`；
  - `x` 的 shape 为 `[1,16,f,H/8,W/8]`，chunk0 时 f=6，稳态时 f=2；
  - `lq_latents.0` 的 shape 为 `[1, f·(H/16)·(W/16), 1536]`；
  - `cache_k.*` 为 `[1,Lk,12,160]`、`cache_v.*` 为 `[1,Lk,12,132]`，类型都是 u8。
- 示例：720p 时 `one_len=60`、`Lk=23040`、`topk=7199`，以脚本输出为准。

### 5.3 `tools/flashvsr_benchmark.sh`

```bash
EXT=<install>/runtime/lib/intel64/libopenvino_runtime_extension.so
MODEL=<flashvsr_v1_1_tiny_ir>
for case in chunk0 steady; do
  eval "$(python3 gen_flashvsr_inputs.py --model "$MODEL/dit.xml" --res 1280x768 --chunk $case --out /tmp/fvsr_$case)"
  benchmark_app -m "$MODEL/dit.xml" -d GPU -extensions "$EXT" -hint latency \
                -data_shape "$DIT_DATA_SHAPE" -i "$DIT_INPUTS" -niter 20
done
benchmark_app -m "$MODEL/lq_proj_in.xml" -d GPU -extensions "$EXT" -hint latency -shape "video_clip[1,3,6,768,1280]" -niter 20
benchmark_app -m "$MODEL/tc_decoder.xml" -d GPU -extensions "$EXT" -hint latency \
              -shape "latents_chunk[1,16,1,96,160],cond_video[1,3,4,768,1280]" -niter 20
```

- `lq_proj_in` 和 `tc_decoder` 是有状态模型；benchmark_app 在多次 infer 之间保留状态，这对性能测量没有影响。
- 它们的变量 shape 是动态的。如果 benchmark_app 的 `-shape` 不能更新变量 shape，就由 `gen_flashvsr_inputs.py` 额外输出一份「静态化」IR（用 `Variable::update_data_shape` 加 `reshape` 后序列化，等价于 mx 运行时的处理）。**P6 需要实测确认**。

### 5.4 验收判据

| # | 判据 |
|---|---|
| AC1 | 3 个模型在 `-d GPU -extensions` 下 `read_model`、`compile_model`、infer 全部成功；dit 的 chunk0 和稳态两种 shape 都成功 |
| AC2 | dit 的执行图（`-exec_graph_path`）中，BSA/DBM 的 impl 类型是 CM，没有回退或报错 |
| AC3 | 与 mx（openvino.mx）在相同输入下的单 chunk 延迟相差不超过 5%，用于确认迁移没有引入性能退化 |
| AC4 | `-cache_dir` 第二次运行命中缓存，结果与第一次一致 |
| AC5 | 不使用 `-extensions` 时，读取 dit 报出清晰的 unsupported opset 错误；使用了 extension 但设备不支持 CM 时，compile 报出清晰的不支持原因 |
| AC6 | **精度不由 benchmark_app 判定**，由 §6 的 L3/L4 测试负责 |

---

## 6. 测试体系

| 层级 | 测试 exe / 位置 | 内容 | 运行环境 | 门禁属性 |
|---|---|---|---|---|
| L0 规则 | `tools/check_*.py` | R1–R8 | 任意 | 阻断 |
| L1 core | `ov_runtime_ext_core_tests`（`tests/core/`） | type_prop（shape、type、各种非法输入）；attribute round-trip（通过 `ov::pass::Serialize` 写出，再用带 extension 的 Core 读回，比较属性）；reference 正确性（小 shape，与独立实现的朴素版本对比，覆盖 f16/f32 与 int8 by-channel）；写回语义；DBM 的 `valid_slots` 和 topk 边界；RMS/RoPE 的读取与重复注册 | CPU，standalone 和 in-tree 都跑 | 阻断 |
| L2 单算子 GPU | `ov_runtime_ext_gpu_func_tests`（`tests/gpu_func/`） | 只含单个 BSA/DBM 的模型在 GPU 上 compile，与 reference `evaluate` 对比（f16 容差另行规定）；dual-source；int8 by-channel；`write_to_cache` 用 `ov::RemoteContext` 创建 USM_DEVICE tensor 绑定到 cache，infer 后读回，与 reference 写回结果对比；非法 slot 和越界 slot 被丢弃；动态 shape 下连续多次 infer 的 shape 切换 | GPU（immad + CM），否则 `GTEST_SKIP` 并说明原因 | GPU runner 就绪前不阻断 |
| L2' cldnn 级 | `ov_runtime_ext_gpu_unit_tests`（`tests/gpu_unit/`，只在 in-tree 构建） | 迁移 mx 的 26 个以上 GPU 单测；**只有无法用 L2 表达的 case 才放在这里**（例如中间 buffer、多阶段 kernel 的单独验证） | GPU | 不阻断 |
| L3 小模型 | `tests/gpu_func/` 中的模型级 case | C++ 构造的 2 层 mini-dit 子图（RMS、RoPE、DBM、BSA、SDPA、FFN），用小 shape 和两个 chunk 模拟 ring cache 的写回；GPU 与 CPU（Reference）逐输出对比 | GPU + CPU | 不阻断 |
| L4 真实模型 | `tools/flashvsr_benchmark.sh` + golden 对比脚本 | benchmark_app 验收（§5）；用 mx 的 golden 数据（`ovmx_modeling_harness/examples/flashvsr_data`）对 dit 逐 block 做精度对比；B3/B4 的精度 A/B | GPU + 外部数据 | 手动或 nightly |

**测试规则**（写入 `AGENTS.md`）：

1. 测试不得依赖仓库外的数据。L4 除外，并且必须在缺少数据时 skip，同时打印数据路径。
2. GPU 测试的 skip 原因必须明确（没有 GPU、不支持 immad、CM 不可用），并在 CI 汇总中统计 skip 数量。**FlashVSR 迁入的 L2 测试在 GPU runner 上的 skip 数必须为 0。**
3. reference 是精度的唯一基准。修改 reference 必须同时提供朴素实现的对照测试。

---

## 7. AI 编码约束（`src/extensions/runtime_extension/AGENTS.md` 内容大纲）

1. **作用范围**：本目录。本目录之外的 OV 代码修改**不属于 extension 任务**，必须拆成独立 PR，并登记到 `docs/upstream_ledger.md`。
2. **依赖方向**：列出 R1–R5 及对应的检查命令，提交前必须运行 `python3 tools/check_purity.py --all`。
3. **新增算子流程**：指向 `docs/add_new_op.md`，按以下步骤逐项完成：
   1. 在 `ops.yaml` 中登记；
   2. 编写 `docs/ops/<op>.md`，包括输入输出、属性、语义、副作用和设备支持；
   3. `common/` 中的 attrs 和 shape_infer；
   4. `core/` 中的 op 类和 reference；
   5. L1 测试；
   6. （可选）GPU 的 primitive、node、impl、kernel；
   7. L2 测试；
   8. 运行 `check_op_completeness.py`。
4. **GPU 内部 API**：只能使用白名单（§4.5.6）。需要新增时，必须在 PR 描述中说明理由。
5. **kernel**：私有头加 `rtext_` 前缀；不得 include 插件的 kernel 头；新增 `.cm` 必须写入 `cm/sources.cmake`，禁止 GLOB。
6. **版本**：不写任何跨版本兼容代码（例如 `#if OPENVINO_VERSION`）；不兼容时直接报错退出。
7. **命名**：遵循 §4.3。
8. **版权头和代码风格**：沿用 OV 仓库规范（`Copyright (C) 2018-2026 Intel Corporation` 与 `SPDX-License-Identifier: Apache-2.0`，与 OV 代码保持一致），使用 clang-format；参见 OV 的 `ov-ensure-coding-style` skill。
9. **验证**：每次修改至少运行 L0 和 L1；涉及 GPU 时，在有 GPU 的机器上运行 L2，并贴出结果。没有 GPU 时必须明确说明「未验证」。

另外新增 `.github/instructions/runtime-extension.instructions.md`（`applyTo: src/extensions/runtime_extension/**`），内容只有一行：指向上述 `AGENTS.md`。这是 OV 仓库中**唯一**允许出现 extension 字样的非 extension 文件，R1 对它做白名单豁免。

---

## 8. 执行计划（Phase 与 Gate）

> 通用规则：每个 Phase 结束时贴出 Gate 输出，并单独 commit；B 类修复和 H 类 hook 各自独立成 commit（之后拆成独立的 upstream PR），**不得与 extension 目录的改动混在同一个 commit 中**。

### P0 — 基线与复现

| 步骤 | 内容 |
|---|---|
| 0.1 | 用 in-tree Release 构建 upstream master（`ENABLE_INTEL_GPU=ON`、`ENABLE_CM_FOR_GPU=ON`、`ENABLE_TESTS=ON`），保存一份 OFF 状态的二进制，用作 R2 的比较基准 |
| 0.2 | 用 upstream 的 benchmark_app 读取 dit.xml，记录**预期失败**（unsupported opset `extension` / `ie_internal_opset`） |
| 0.3 | 用 mx 的 openvino.mx 构建，跑 §5 的命令，得到 AC3 的性能基准和执行图（使用 mx 版本的 `-extensions` 或改由 mx 应用注册，按实际情况选择） |
| 0.4 | 从 openvino.mx 导出 A 类文件清单的快照：`git -C <mx>/thirdparty/openvino show 38c6f19e11:<path>`，保存到临时目录，作为迁移源 |

**Gate 0**：OFF 状态的二进制已存档；0.2 的报错文本已记录；0.3 的性能数字已记录；A 类源文件快照完整（数量与 §3.2 一致）。

### P1 — upstream 修复（B 类）

| 步骤 | 内容 | 验证 |
|---|---|---|
| 1.1 | B1：`RoPE::visit_attributes` 增加 `cos_sin_ndims` | 新增 visitor round-trip 测试；`ov_transformations_tests` 或 core 测试全部通过 |
| 1.2 | B2：迁移 mx #356 的 `sync_assign_variable_layout` | 迁移 mx 附带的行为测试（`set_state`/`reset`/新建 request 后 layout 正确）；`ov_gpu_func_tests` 中的 state 相关用例全部通过 |
| 1.3 | B3/B4：**只建分支，不合入**，等 P6 的 L4 精度 A/B 结果再决定 | — |

**Gate 1**：B1 和 B2 各自是独立的 commit，测试通过；`docs/upstream_ledger.md` 草稿记录 B1–B5 的状态。

### P2 — extension 骨架、构建模式与规则

| 步骤 | 内容 |
|---|---|
| 2.1 | 按 §4.2 创建目录，加入 `AGENTS.md`、`README.md`、`ops.yaml`，以及 `docs/` 的骨架 |
| 2.2 | 编写 `CMakeLists.txt`：识别两种模式；为 core .so 创建一个空的 `OPENVINO_CREATE_EXTENSIONS`；实现指纹生成（实测确认 build number 的来源） |
| 2.3 | 实现 `tools/check_purity.py`（R1–R5）、`check_op_completeness.py`（R6）、`verify_cm_sources.py`（R8） |
| 2.4 | 加入 `.github/instructions/runtime-extension.instructions.md` |

**Gate 2**：

```bash
# in-tree
cmake -S . -B build_on -DOPENVINO_EXTRA_MODULES=$PWD/src/extensions/runtime_extension -DENABLE_TESTS=ON
cmake --build build_on -j
ls build_on/bin/intel64/Release/libopenvino_runtime_extension.so
# standalone
cmake -S src/extensions/runtime_extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ov_install>/developer_package/cmake
cmake --build build_ext -j
# 规则
python3 src/extensions/runtime_extension/tools/check_purity.py --all    # PASS
# 指纹：用另一个 OV 构建加载时必须报错（手动验证一次，并记录报错文本）
```

### P3 — core 层迁移（A1、A2、A8 与 L1）

| 步骤 | 内容 |
|---|---|
| 3.1 | 把 mx 的属性和 shape inference 改写为 `common/` 中的 attrs 加纯函数（§4.4.1） |
| 3.2 | op 类迁移到 `ov::runtime_ext::op`（`OPENVINO_OP(..., "extension")`），`visit_attributes` 由 `attrs.visit` 生成 |
| 3.3 | reference 迁移，并**增强**为支持 int8 by-channel 读取和写回（§4.4.2 第 4 点） |
| 3.4 | 在 extension 入口注册 BSA、DBM、RMS、RoPE 和指纹校验 |
| 3.5 | 实现 `create_op.hpp` 及其单测 |
| 3.6 | L1 测试：迁移 mx 的 type_prop 和 visitor 测试，补充 reference、写回、IR round-trip、RMS/RoPE 重复注册的测试 |
| 3.7 | 编写 `docs/ops/*.md`（迁移 mx 的规格文档，并补充副作用契约） |

**Gate 3**：

```bash
./bin/intel64/Release/ov_runtime_ext_core_tests          # 全部通过（in-tree 和 standalone 各跑一次）
# 只用 CPU 读取真实 dit.xml（证明 A2 生效，并且 IR 能完整解析）
benchmark_app -m dit.xml -d CPU -extensions libopenvino_runtime_extension.so -data_shape "<tiny shapes>" -niter 1   # 能 compile（Reference 回退）
nm -DC bin/intel64/Release/libopenvino.so | grep -c runtime_ext                                                       # 0
```

### P4 — OV GPU hook（H1、H2）

| 步骤 | 内容 |
|---|---|
| 4.1 | 实现 H1 `ExternalFactoryRegistry`，并在 `register_primitives()` 末尾合并 |
| 4.2 | 实现 H2：`requires_new_shape_infer()` 查询外部 traits |
| 4.3 | 插件内单测：注册一个测试用假算子（例如用 `custom_gpu_primitive` 或一个已有的简单 primitive 作为 factory），验证 `query_model` 能识别、compile 成功，并且 static shape 下走 new shape infer |

**Gate 4**：`ov_gpu_unit_tests` 和 `ov_gpu_func_tests` 中新增的 hook 测试通过；原有测试无回归（至少跑完 plugin 和 state 相关的子集）；`git grep -i runtime_ext src/plugins` 结果为 0。

### P5 — GPU 层迁移（A3–A6 与 L2）

| 步骤 | 内容 |
|---|---|
| 5.1 | 实现 `cmake/runtime_ext_gpu.cmake`（§4.5.1），确认 COMBINED 构建下两个 stack 都完成注入 |
| 5.2 | CM 代码生成：复制 kernel 和私有头，调用 OV 的 `kernels_db_gen.py`，用 `verify_cm_sources.py` 校验 |
| 5.3 | 迁移 primitive、node、`_inst.h`，按 §4.3 改名；`calc_output_layouts` 改为调用 `common::shape_infer` |
| 5.4 | 迁移 CM impl，接入 `RtextKernelGenerator`/`RtextSourcesDB`，并特化 `Registry<>` |
| 5.5 | 编写转换代码和 `register.cpp`（H1/H2） |
| 5.6 | 白名单落地：把实际用到的内部 include 记录到白名单文件，`check_purity.py --ext-includes` 通过 |
| 5.7 | L2 测试；按需迁移 L2' 测试 |

**Gate 5**：

```bash
./bin/intel64/Release/ov_runtime_ext_gpu_func_tests      # 在 GPU runner 上全部通过，skip==0
readelf -d bin/intel64/Release/libopenvino_intel_gpu_plugin.so | grep -c runtime_extension   # 0（V4-D9）
# R2：不带 OPENVINO_EXTRA_MODULES 重新构建，GPU 插件与 P0 存档一致（比较符号表或做二进制 diff）
python3 src/extensions/runtime_extension/tools/check_purity.py --all     # PASS
```

### P6 — FlashVSR 端到端验收

| 步骤 | 内容 |
|---|---|
| 6.1 | 编写 `gen_flashvsr_inputs.py` 和 `flashvsr_benchmark.sh`（§5） |
| 6.2 | 跑 AC1–AC5 |
| 6.3 | L3 mini-dit 测试 |
| 6.4 | L4 golden 精度测试；对 B3/B4 做精度 A/B，并把结论写入 `upstream_ledger.md`（需要则合入，不需要则关闭） |

**Gate 6**：AC1–AC5 全部满足，结果贴在 PR 描述中；L3 通过；L4 精度不劣于 mx 基线（阈值沿用 mx 的 golden 测试阈值）。

### P7 — 文档、CI 与交接

| 步骤 | 内容 |
|---|---|
| 7.1 | 完成 `docs/architecture.md`、`docs/add_new_op.md`、`upstream_ledger.md` |
| 7.2 | CI：<br>(a) CPU job：in-tree 加 standalone 构建，跑 L0 和 L1，**阻断**；<br>(b) GPU job：self-hosted `Intel-GPU` runner，跑 L2/L3，**不阻断**，支持 `workflow_dispatch`；<br>(c) 一个检查 R2 的 job：对比 OFF 构建的二进制 |
| 7.3 | 给 mx/genai 的接入说明：用 `core.add_extension(path)` 读取 IR，用 `OpFactory` 构图，构图头文件改用 `openvino/runtime_ext/op/*`；从 openvino.mx 切回 upstream 加 extension 的检查清单 |

**Gate 7**：CI 两个 job 都能运行；文档齐全（`check_op_completeness.py` 包含文档检查）；PR 描述列出 B/H 类 PR 的链接或状态。

---

## 9. Phase 2 路线图（PoC 之后）

| 项 | 内容 | 触发条件 |
|---|---|---|
| GPU Kernel SPI | 把 §4.5.6 的白名单收敛为 dev_api 中稳定的 C++ 接口（版本锁定，不承诺 ABI）。插件通过 `ICore` 获取 extension 列表（新增 `ICore::get_extensions()`），从中找出 `GpuKernelProviderExtension` 并注册；GPU provider 变为独立的 `libopenvino_runtime_extension_gpu.so`；需要解决 compiled model 持有 .so 句柄、cache 导入前必须先加载 extension 这两个问题 | 白名单趋于稳定，或出现第二个需要 GPU kernel 的算子 |
| CPU Kernel SPI | `CpuKernelProviderExtension`：CPU 插件在回退到 Reference 之前先查询 provider | 出现对 CPU 性能有要求的算子 |
| PassExtension | `PluginPassExtension{device, stage, register_passes(Manager&)}`；GPU/CPU 的 transformation pipeline 在约定的阶段调用；IR frontend 不再丢弃这类 extension | 出现第一个需要在插件 pipeline 内执行的 fusion |
| 专用 opset | 新算子使用 `runtime_ext_opset1`；为旧的 `extension` 版本串提供别名 OpExtension（读取时映射，写出时使用新版本串） | FlashVSR IR 重新导出时 |
| 毕业到 OV | 算子经过 extension 验证成熟后，迁移到 `src/core` 和插件，extension 中删除对应部分；`docs/add_new_op.md` 中定义毕业检查清单 | 由产品决策触发 |

---

## 10. 风险登记

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| GPU 内部 API 漂移（Phase 1 依赖插件内部实现） | upstream 重构插件后 extension 编译失败 | 白名单尽量小；GPU CI job 及时暴露问题；由 extension owner 负责修复，不阻塞 OV 开发者；用 Phase 2 SPI 根治 |
| 静态初始化顺序 | 注册丢失或崩溃 | H1 使用函数级 static，并在 `register_primitives()` 时合并；L2 覆盖 |
| COMBINED 构建有两个 stack | 只有一个 stack 注入了 extension | §4.5.1 的 foreach；Gate 5 检查两个插件 |
| `"extension"` 版本串与其他自定义算子冲突（单参数 `OPENVINO_OP` 的默认版本就是 `extension`） | 读取 IR 时匹配到错误的类 | 算子名全局唯一（R6）；Phase 2 改用专用 opset |
| RMS/RoPE 被 CPU 插件和 extension 重复注册 | IR frontend 的行为不确定 | L1 测试覆盖 |
| `cm_sdpa_common` 的私有副本与插件版本分叉 | 插件的修复无法自动同步过来 | 只复制 BSA 用到的部分；在 `upstream_ledger.md` 中记录来源 commit |
| 写回语义依赖零拷贝绑定 | benchmark_app 无法验证跨 chunk 的状态 | 文档写明契约；由 L2（RemoteTensor）和 L3 验证 |
| B1/B2 迟迟没有合入 upstream | 验收被阻塞 | PoC 分支上先带着这两个 commit 推进；它们与 extension 目录的改动相互独立 |
| `-extensions` 可以加载任意 .so | 安全风险（由用户显式指定，属于可接受范围） | 不做目录自动扫描（V4-D16） |

---

## 11. 决策变更流程

- 发现与 §1 或 §2 冲突的事实 → **停止，回报**。回报内容：决策编号、`文件:行`、现象、两个候选方案及各自的改动面积。
- 不得为了推进而：
  - 修改 OV 源码去引用 extension；
  - 在 OV 中新增 §4.8 之外的 hook；
  - 把 B 类修复塞进 extension；
  - 下调门禁阈值。
- 标注「需要实测确认」的项目（指纹来源、extra module 安装规则、graph target 的 include 是否足够、`get_kernel_data()` 能否重写、benchmark_app 对变量 shape 的处理）：在对应 Phase 实测，并把结论回写到本文。结论与文中假设不符时，按上面的流程处理。

---

## 附录 A：v3 → v4 对照（只涉及 fork_ov 部分）

| v3 | v4 |
|---|---|
| D1 基线 `experimental_path_ov_rt` | V4-D1：基线改为 openvino.mx `38c6f19e11` |
| D3 算子并入 `libopenvino.so`，`opset.cpp` 条件注册 | V4-D7/D3：独立的 `libopenvino_runtime_extension.so`，通过 OpExtension 注册，OV 零引用 |
| §3.2 `src/core/extension` + `src/plugins/intel_gpu/src/extension` | V4-D2：单一目录 `src/extensions/runtime_extension` |
| 1.2 命名空间 `ov::op::internal::extension`，保留版本串 `"experimental_opset1"` | V4-D5/D6：命名空间 `ov::runtime_ext`，版本串 `"extension"` |
| `ENABLE_OV_EXTENSION` 写在 OV 的 `features.cmake` 中 | V4-D4：使用 `OPENVINO_EXTRA_MODULES`，OV 的 CMake 零改动 |
| GPU 通过修改 `plugin.cpp` 的 `register_primitives()` 和 `primitives_list` 注册 | H1/H2 通用 hook + extension 静态注册 |
| 红线 1：genai 不链接 runtime_extension | 保留，由 `create_op.hpp` 实现（V4-D15） |

## 附录 B：openvino.mx 迁移源快照清单（P0.4 产出，执行时补全）

| 类 | mx 路径（`thirdparty/openvino` @ `38c6f19e11`） | v4 落点 |
|---|---|---|
| A1 | `src/core/dev_api/openvino/op/block_sparse_attention.hpp` | `include/openvino/runtime_ext/op/` + `common/` |
| A1 | `src/core/dev_api/openvino/op/draft_block_mask.hpp` | 同上 |
| A1 | `src/core/src/op/{block_sparse_attention,draft_block_mask}.cpp` | `core/src/op/` |
| A1 | `src/core/shape_inference/include/{block_sparse_attention,draft_block_mask}_shape_inference.hpp` | `common/` |
| A1 | `src/core/reference/include/openvino/reference/{block_sparse_attention,draft_block_mask}.hpp` | `core/reference/` |
| A3 | `src/plugins/intel_gpu/include/intel_gpu/primitives/{block_sparse_attention,draft_block_mask}.hpp` | `gpu/src/primitives/` |
| A3 | `src/plugins/intel_gpu/src/graph/{block_sparse_attention,draft_block_mask}.cpp`、`include/*_inst.h` | `gpu/src/graph/` |
| A3 | `src/plugins/intel_gpu/src/plugin/ops/{block_sparse_attention,draft_block_mask}.cpp` | `gpu/src/plugin/ops/` |
| A3 | `src/plugins/intel_gpu/src/graph/registry/{block_sparse_attention,draft_block_mask}_impls.cpp` | `gpu/src/impls/cm/registry.cpp` |
| A4/A5 | `src/plugins/intel_gpu/src/graph/impls/cm/{block_sparse_attention,draft_block_mask}/**` | `gpu/src/impls/cm/`、`gpu/cm/kernels/` |
| A6 | `src/plugins/intel_gpu/src/graph/impls/cm/include/{block_sparse_attention/attention_layout.hpp,cm_int8_kv_decode.hpp,cm_sdpa_common.hpp}` | `gpu/cm/include/rtext_*` |
| A7 | `src/core/tests/{type_prop,visitors/op}/*`、`src/plugins/intel_gpu/tests/unit/test_cases/{block_sparse_attention,draft_block_mask}.cpp`、`src/plugins/intel_gpu/tests/functional/**/block_sparse_attention_lowering_test.cpp` | `tests/core/`、`tests/gpu_unit/`、`tests/gpu_func/` |
| mx 中需要**删除或替代**的共享文件改动 | `primitives_list.hpp:330-332`、`registry.hpp:147,155,184`、`execution_config.cpp:77-81`、`plugin/graph.cpp:273,285`、`xml_deserialize_util.cpp:1263-1284` | 分别由 H1、`Registry<>` 特化、H2、通用名称回退、A2 替代 |
