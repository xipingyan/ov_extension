<!-- Copyright (C) 2026 Intel Corporation -->

# OpenVINO Runtime Extension 设计与执行计划 v5

> **文档定位**：OV 侧 runtime_extension 的**唯一权威设计与执行计划**。它合并了 V4 r3（`extension_design_v4.md`）和同事方案 P1（`rt_extension_plan1_v1.md`），以 FlashVSR 作为第一个落地用例。
> **范围**：只覆盖 OpenVINO 仓库。GenAI 和 mx 的接入不在范围内（§17 路线图）。
> **代码基线**：迁移源是 openvino.mx `38c6f19e11`（#344、#352、#359）；开发分支是 `openvino:xp/poc_ov_extension`（upstream master `187b96b939`，OV 2027.0.0）。
> **读者**：实施者与执行 agent。§1、§2 是不可偏离的约束；§3–§12 是架构；§15 是逐阶段计划与门禁。
> **标记约定**：🟡 = 采纳了 P1、但与 V4 不同，或者需要你留意的地方；🔴 = 在你的决定之上，我做了修正或补充、需要你确认的地方。
> **修订**：v5.1（2026-12-01）根据 PR #30 第 1 轮 review 更新，变更汇总见文首「v5.1 修订记录」；v5.2（2026-12-02）补充 POST 阶段 pass 示例与若干已确认的行为，见「v5.2 修订记录」；v5.3（2026-12-03）根据 PR #30 第 3 轮 review 的讨论，把 extension 的 GPU pass 改为按次 compile 显式开启，见「v5.3 修订记录」；正文中受影响的地方标注「v5.1」「v5.2」「v5.3」。

## v5.4 修订记录（对照 v5.3 设计的 gap 分析，2026-12-03）

| # | 变更 | 影响章节 | 说明 |
|---|---|---|---|
| Y1 | 发现的失败处理：环境变量目录 fail-fast，默认目录 warning 并跳过（已确认，此前实现已是如此，设计文档补记） | D10、§6.1、§6.2 | 用户明确指定目录时才报错；没有指定时不因损坏的库让所有应用无法启动 |
| Y2 | 属主检查：目录或库文件的属主既不是 root 也不是当前用户 → 拒绝加载（此前只有 warning） | §6.3 第 1 条 | 与「其他用户可写」同样处理 |
| Y3 | R2 改写：OFF 构建不再要求二进制逐位一致，改为「对不使用 extension 的模型行为一致」。AGENTS.md 已同步 | R2、§9.1 | OV 侧基础设施（握手、发现、`external_op` 等）始终编译 |
| Y4 | GPU registry 绑定失败不再抛异常：记录错误并跳过该 extension；只有开启 `ENABLE_RUNTIME_EXTENSION` 的编译、遇到未知 op 或导入 `external_op` 时才报告这些错误。新增单测 `extension_registry.binding_failure_is_recorded_and_not_thrown` | §8.3、X8 | 此前，重复加载同一个库或缺少 binder 接口，会让该 Core 的所有 GPU 编译失败，违反「未开启属性的编译不受 extension 影响」 |
| Y5 | `docs/upstream_ledger.md` 补登 B1（If/Loop 嵌套 program 的 config 传递）、B2（`apply_needed_padding` 的多输出端口）及 O8–O11 | §12、D17 | 它们是 OV 已有行为的修复或通用基础设施，不应只存在于 extension 的 PR 里 |
| — | **待决定**：`register_pass_config`（§10、D14、§19 #4）仍未实现；§19 #4 的「保留」与现状冲突。要么实现，要么在 §19 中明确放弃并删除 §8.2、§10 里的接口 | §8.2、§10、§19 | 需要用户确认 |
| — | **未做（测试缺口，与 FlashVSR PR 一起处理）**：R6 的 type_prop / reference 测试与 `common/`、`reference/` 目录；UT-5 符号卫生；`"extension"` 别名测试；CM kernel 与 `internal_buffers` 测试；加载时的 INFO 日志（§6.3 第 4 条）；§9.2 目录树与实际结构（`gpu/binder` + `gpu/ve1`、扁平 `tests/`、`embed_kernels.py`）的回写 | §6.3、§9.2、§14 | — |

---

## v5.3 修订记录（PR #30 第 3 轮 review 的讨论，2026-12-03）

背景：GenAI 要求所有模型共用**同一个 `ov::Core`**，而 so 默认加载（D10 不变）。原方案中 extension 的 GPU pass 对该 Core 编译的**每个** GPU 模型都生效，并且让所有 GPU 模型的 cache 随 extension 的变化而失效。review 对此提出异议（pass 注入点的影响面）。结论：保留 pass 机制，但把它从「加载即生效」改为「按次 compile 显式开启」。

| # | 变更 | 影响章节 | 说明 |
|---|---|---|---|
| X8 | 新增布尔属性 `ov::internal::enable_runtime_extension`（`"ENABLE_RUNTIME_EXTENSION"`，默认 false，`openvino/runtime/internal_properties.hpp`）。**只有**设置它的 `compile_model` / `query_model` 才运行 extension 的 PRE/POST pass；extension 提供的 op 与 kernel 在 so 加载后一直可用，不需要它 | §10、§8.3、§12 O13、§14 UT-4c | 属性放在 `ov::internal`（与 `enable_lp_transformations` 同类），名字不带设备，CPU 将来实现 extension 时可复用同一个属性；GPU 侧用 `OV_CONFIG_RELEASE_OPTION` 声明（RELEASE_INTERNAL 选项不能通过 `compile_model` 设置）。语义只限于「运行 extension 提供的 transformation pass」，不控制加载，也不控制 op |
| X9 | 属性加入 `Plugin::get_caching_properties()`，因此进入 Core 的 model cache key：同一模型开启和不开启分别缓存，互不命中 | §8.3 | Core 的 cache key 只包含这个列表里的属性（`create_compile_config`），不加入就会命中同一份 cache。已有的 `kv_cache_precision`、`activations_scale_factor` 是先例 |
| X10 | **删除** plugin 级的 `GPU_RUNTIME_EXTENSIONS`（`compiled_model_runtime_properties`）。装载 extension 不再使任何模型的 cache 失效 | §8.3、§10 | 该值是 plugin 级、与编译配置无关，无法区分某次编译是否开启了 pass |
| X11 | **删除** `FuseScaleAdd` 对 rt_info 标记 `ov_ext_enable_scale_add_fusion` 的依赖；pass 是否运行完全由 X8 的属性决定 | §10、§8.4 | 该标记没有 `user_data.` 前缀，序列化 IR 时被丢弃（`xml_serialize_util.cpp` 的 `append_custom_rt_info`），所以 IR 往返后 PRE pass 永远不触发；以前的正向测试都是内存构图再手写标记 |
| X12 | 开启了属性但没有加载提供 pass 的 extension 时，用 `OPENVINO_WARN` 打印 warning，模型按原样编译，不报错 | §10 | GenAI 这类调用方可以无条件传这个属性；报错会让它在没有装 extension 的环境里不可用。使用 OV 标准的日志宏；未启用 `ENABLE_OPENVINO_DEBUG` 的构建里它是空操作 |
| X13 | **不改 OV 已有的 GPU blob 格式**（方案 F，已确认）：不在 blob 里写 pass 标记，不升 `runtime_requirements_version`。同时删除因此变成死代码的 `GpuExtensionRegistry::content_hash()` 和 SPI 里的 `IGpuExtensionBinder_v1::content_hash()` | §8.2、§8.3、§12 O13 | 理由：升版本会让升级后第一次运行时所有旧 GPU blob 失效，改变 OV 自己的行为，违反「只做 extension、不改 OV 已有行为」的准则。已核实 provider 的 `content_hash()` = `sources_hash` + kernel hash，`sources_hash` 覆盖 pass 的源码，所以**含 extension op 的缓存模型**在 pass 源码变化时已被现有的 `external_op` 校验作废。**已知限制**：开启了属性但 pass 没有融合出任何 extension op 的模型，在 pass 升级后不会被重新优化（缓存的结果仍然正确，只是错失优化），需要时手动清 cache |
| X14 | `external_op` 的 dense 不变式集中到一个 trait：`program_node::requires_dense_io()`（默认 false，`external_op` 的节点返回 true）。原来分散在 4 个 graph pass 里的 9 处 `is_type<external_op>()` 全部改为查询它 | §8.3 | 没有 `external_op` 的图行为不变。新增 `ov_gpu_unit_tests` 的 `external_op_dense_io.*`（进程内 mock provider，强制 OpenCL 卷积，不依赖环境变量）：padded producer、padding 不合并进输出、crop 不做 in-place；已做反向验证（trait 恒为 false 时 3 个用例全部失败） |
| X15 | `src/extension/src/gpu/` 拆成框架层和 op 层：`binder/`（`gpu_runtime_kernel_extension.*`、`attribute_collector.hpp`）与 `ve<N>/`（`providers/`、`passes/`、`kernels/ocl/`、`registrations.hpp`）。binder 只调用各 `ve<N>` 的 `bind_ve<N>_kernels` / `bind_ve<N>_passes`，新增或删除 op 不再修改框架代码 | §9.2 | 与 `src/ops/ve<N>/` 对称 |
| X16 | 删除未被使用的 CM / SPIR-V 构建脚手架：`OV_EXT_KERNEL_INCLUDE_DIRS`、`OV_EXT_KERNEL_HEADERS`、`embed_kernels.py` 的 `--include-dir` 与头文件内联。R8 改为「kernel 源码自包含，带引号的 `#include` 使构建失败」 | §2 R8、§3.2 A6/A7、§9.2 | 第一个 CM kernel（FlashVSR PR）落地时，连同目录、manifest 字段和构建支持一起加回 |
| X17 | `tests/mocks/` 按用途拆分：`protocol/`（只违反或遵守握手协议的 `MOCK_KIND_*`）与 `complex/`（`pair_extension`）。删除 `OV_TEST_PAIR_PASS` 环境开关：pass 现在只在设置 `ENABLE_RUNTIME_EXTENSION` 时运行，所以 mock 可以始终注册它；`PairPassGpu` fixture 和重复的 cache 用例随之合并 | §14 | `If`/`Loop` 的 cache 用例仍留在 extension 测试里（搬到 GPU 插件测试需要在插件测试里注册进程内的多输入多输出 provider，待决定） |
| — | **不变**：D10（so 默认加载与发现）、§6 全部、R1–R10 | §6 | review 建议删除默认目录发现，经讨论决定维持。解决 review 的目标（extension 不应改变所有 GPU 模型的编译结果）改由 X8–X10 完成 |
| — | **维持 v5.1 的结论**：`register_pass_config` 仍未实现；`query_model` 与 compile 使用同一份配置，开启属性时两者一致 | §10 | — |

---

## v5.2 修订记录（2026-12-02）

| # | 变更 | 影响章节 | 说明 |
|---|---|---|---|
| W1 | `ExtScaleAdd` 增加 `relu`（bool，默认 false）属性；新增 GPU pass `ov_ext.FuseScaleAddRelu`（`POST_GPU_TRANSFORMATIONS`），把 `Relu(ExtScaleAdd)`（`ExtScaleAdd` 只有一个消费者）融合为 `ExtScaleAdd(relu=true)` | §7.2、§8.4、§10、§14 UT-4、§15 P6 | 证明 extension 提供的 GPU transformation 的完整路径：PRE（`FuseScaleAdd`：`Mul+Add`→`ExtScaleAdd`）→ POST（`FuseScaleAddRelu`）。`ExtScaleAdd` 是 extension 自己的 `ve1` 算子，新增的属性有默认值、不改变原有语义，因此不新开 `ve<N>`；不含 `relu` 的旧 IR 读作 false，旧 compiled model 的 attrs 缺 `relu` 时 provider 按 false 处理 |
| W2 | 已知限制：**只提供 kernel、不引入 extension op，无法替换已有 public op 的实现** | §3.3、§8.3 | GPU 的 `ProgramBuilder` 先查内置 factory（沿 parent 链），没命中才查 provider，所以给 public op 注册 provider 永远不会被调用。可行做法是用 plugin 侧 pass 把 public op（子图）改写成 `ve<N>` 的 extension op（`FuseScaleAdd` 即是此做法） |
| W3 | 确认：core transformation 不需要为 extension 做任何改动 | §10、§12 | 相对 merge-base，`src/common/transformations` 零改动，`src/core` 只有握手/ABI 相关改动；extension op 在 core pass 中是不透明节点（`has_evaluate()=false`，不参与常量折叠） |
| W4 | 确认：extension op 与 OV 内置 op 混用时 reorder 由 OV 侧自动插入 | §8.3 | `ExternalOpImpl::query_formats` 固定为默认格式（bfyx）；实测 `Conv(byxf) → ExtScaleAdd → Conv` 的 runtime 图中两侧各有一个 `Reorder`。`external_op` 不接受 fused primitives（`validate_impl` 拒绝 `has_fused_primitives()`），cldnn 层的 fusion 不会作用到 extension op 上，所以融合只能由 extension 自己的 plugin pass 完成 |
| W5 | 确认：debug 能力无需改代码 | §8.3 | `OV_GPU_DUMP_TENSORS(_PATH)`（external_op 的 src/dst 均 dump）、`OV_GPU_DUMP_SOURCES_PATH`（`.cl`/`.cm`）、`OV_GPU_DUMP_GRAPHS_PATH`（类型为 `external_op`）、`OV_GPU_DUMP_MEMORY_POOL=1/2` + `OV_GPU_DUMP_MEMORY_POOL_PATH`（路径需以 `/` 结尾）均可用于 extension op |
| W6 | 确认：extension op 的输出与 `internal_buffers` 走通用的 memory pool，extension 不需要自行管理；注意事项 | §8.3 | ① 输出内存可能复用，kernel 必须写满全部输出；② `internal_buffers()` 只依赖 shape 与属性；③ 不得写输入；④ 跨 infer 的状态不要放在 pool 里。当前**没有** provider 使用 `internal_buffers` 的测试，列入后续（§17） |

---

## v5.1 修订记录（PR #30 第 1 轮 review，2026-12-01）

实现分支为 `xipingyan/openvino:xp/ov_extension_framework`（PR #30），已 rebase 到 master `f5a9fa9df2`。

| # | 变更 | 影响章节 | 原因（review comment） |
|---|---|---|---|
| V1 | **P11 提前完成**：新增 dev API `ov::create_op(core, type, version, inputs, AnyMap)`（`openvino/runtime/extension/op_factory.hpp`）。它在该 Core 已注册的 `BaseOpExtension` 中按 `(type, version)` 查找算子，并通过算子自己的 `visit_attributes()` 设置属性。新增 extension 算子时 **OV 零改动** | §0.1 X6、D19、§7.4（新增）、O12、§14、§15 P11、§17、§19 | 4747786884：dev API 暴露缺失（不要两个 extension 直接 link） |
| V2 | op 类头文件（`include/openvino/op/extension/ve<N>/`）定位为**内部头文件**：不 install，不可链接。外部只能通过 IR 或 `create_op` 拿到算子 | §9.2 | 同上 |
| V3 | 测试拆分：`ov_runtime_extension_tests`（黑盒，只依赖 OV API，构图走 `create_op` 或 IR）和 `ov_runtime_extension_unit_tests`（白盒，编译 provider/pass 源码） | §9.2、§14 | 同上 |
| V4 | **删除 `mutated_inputs`**（SPI 与 `cldnn::external_op`）。SPI v1 规定 kernel 不得写输入。BSA `write_to_cache` 需要的就地写入，留到 P8 随完整的图保护一起，以新接口修订的形式加入 | §7.2、§8.2、§8.3、§8.5、O8、P5 | 4747786909：插件侧没有消费者，冻结进 v1 有风险 |
| V5 | `external_op` 的 dense 不变式由插件保证，共 3 处：`program::apply_needed_padding`（输出）、`add_required_reorders`（输入）、`crop_in_place_optimization::match`（静态和运行时 crop） | §8.3 | 4747786916 |
| V6 | `ExternalImpl`：被 `execution_order()` 跳过的 stage 保留待更新的标志，直到它真正执行；`execution_order()` 至少返回 1 个 stage；host 读取的输入不全时不调用 provider | §8.2、§8.3 | 4747786920、4747786930 |
| V7 | `HostValue::as_scalar` 加越界检查，改用 `memcpy` 读取 | §8.2 | 4747786940 |
| V8 | pin 契约写入 `extension_abi.h`；payload 的销毁回调不再持有 `so`，库句柄只由 `SOExtension` 持有（用于按句柄去重） | §6.4 | 4747786892 |
| — | **维持不变**：R9（不加 SDK 版本宏）；query_model 中由 pass 生成的多输出 op 问题判为推测性，已请 reviewer 给出复现 | §2 R9、§5.3 | 4747786901、4747786949（已回复，thread 保持打开） |
| — | 实现与本文不一致的已知点：`register_pass_config` 已在实现中移除（「Extensions cannot reconfigure built-in GPU passes」），§10 和 §19 #4 以实现为准，待后续决定是否恢复 | §10、§19 | 早期 review |

## 0. 决策来源与修订说明

### 0.1 X1–X7 的最终裁决

| # | 议题 | 你的决定 | v5 的落地方式 | 备注 |
|---|---|---|---|---|
| X1 | GPU kernel 接口深度 | 只做 V4 的接口；ExtScaleAdd 作为单 stage provider 运行在它之上 | 新增通用 `external_op`，基于 ocl_v2 的 Stage 基础设施（§9） | 见 0.1.1 |
| X2 | Phase 1 范围与验收 | 未表态，沿用我的建议 | 验收保持 FlashVSR + model cache；ExtScaleAdd 作为第一个里程碑 M1（§15 P6） | — |
| X3 | 版本兼容 | 选 (c)：全盘采纳 P1 的 C ABI 握手 + N-1 兼容 + 旧入口回退 | 握手**全部采纳**；N-1 支持以「同源多靶 + release 分支 backport」为主路径；二进制兼容窗口保留但默认关闭；新增专用 skill（§5） | 🔴 见 0.1.2 |
| X4 | 构建开关 | 使用 `ENABLE_OV_RUNTIME_EXTENSION`；原则是「OV 不能调用 extension」不能破 | 采纳 P1 的两处 CMake 改动。红线精确为：**OV 的 C++ 代码与二进制零引用**；CMake 只允许受开关控制的 2 处接线（§2 R1） | 🟡 |
| X5 | 自动发现 | 采纳 P1：有 .so 就自动用，没有 .so 时用到相应 op 才报错 | 采纳 P1 的目录扫描、环境变量与禁用开关，并补充安全加固（§6） | 🔴 安全加固项见 §6.3 |
| X6 | public op 与生命周期 | extension 要支持新增 public op：带 extension op 的 IR，没有 .so 时 `read_model` 报错，有 .so 时正常工作。要求给出比 P1 更合理的生命周期方案 | ① 端到端 public op 测试（§14 UT-PUB）；② 用**进程级常驻（pin）**替代 P1 的节点守卫与 `Model::init()` 改造（§6.4）；③ ~~`Core::create_op` 改为可选阶段~~ v5.1：以 dev API `ov::create_op` 的形式完成（§7.4） | 🔴 见 0.1.3 |
| X7 | 命名与版本串 | 接受建议 | 命名空间 `ov::op::extension::ve<N>`，IR 版本串 `"ve<N>"`；BSA/DBM 为 `ve1`，并为旧 IR 中的 `"extension"` 提供只读别名 | — |

#### 0.1.1 X1：为什么 `external_op` 耦合更低、更容易实现

你的判断是对的。

1. **复用插件当前推荐的实现路径**：插件中新的 impl（`impls/ocl_v2/`、`impls/cm/`）都建立在 `KernelGeneratorBase` + `Stage` + `PrimitiveImplOCL` 之上。`custom_gpu_primitive` 是旧的 OCL v1 路径，服务于 XML custom layer。在 ocl_v2 上新增 `external_op` 与 upstream 的演进方向一致，并且 CM 和 OCL 共用同一套代码。
2. **耦合点只有一个**：provider 只看到 SPI 中的纯数据类型（`NodeView`、`StageSpec`、`DispatchSpec`），编译、执行、序列化、内存都由插件负责。插件内部重构时，只要 SPI 不变，extension 就不受影响。
3. **不绕开既有缺陷**：P1 列出的 `custom_gpu_primitive` 问题（save/load 不完整、`override_gws` 被静默忽略、只支持 4 维、只支持静态 shape 等）在新路径上都不存在，而 model cache 正是验收项。

#### 0.1.2 X3：采纳 P1 时发现的事实，以及最简单的实现方法

**事实：Linux 上「N 加载为 N-1 构建的 .so」在加载器层面就会失败**

- OV 的 SONAME 包含 major、minor、patch：`cmake/developer_package/version.cmake:127-131` 生成 `OpenVINO_SOVERSION = <major><minor><patch>`（去掉开头的 `20`）；`ENABLE_LIBRARY_VERSIONING` 在非 Windows、非 Android 平台上默认为 ON（`cmake/developer_package/features.cmake:69`）。
- 因此，为 2027.0.0 构建的 extension 的 `NEEDED` 是 `libopenvino.so.2700`，放进 2027.1.0 的安装目录（只有 `libopenvino.so.2710`）时，`dlopen` 直接失败，**根本走不到握手**。如果系统里同时装有两个版本，就会在一个进程里加载两份 libopenvino，后果更糟。
- patch 版本也一样：2027.0.0 和 2027.0.1 的 SONAME 不同。
- P1 文中自己也写了「存在 SOVERSION 破坏时保持 0u」。实际上**每个 release 都会改变 SOVERSION**，所以在 Linux 上这个窗口永远是 0。Windows 的 DLL 名称不带版本，但 OV 不保证 `ov::Node`、`ov::Extension` 等 C++ 类在不同 release 之间二进制兼容。

**由此得到最简单的实现**：

| P1 中的机制 | v5 的处理 |
|---|---|
| C ABI 握手（manifest、`struct_size`、ABI 版本、工具链指纹、`destroy_payload`、只导出一个符号） | **全部采纳**（§5.1） |
| 找不到新入口时回退到 `create_extensions` | **采纳**（保持现有扩展的行为不变） |
| 规则 ①：严格同版本（同源多靶构建） | **N-1 支持的主路径**。每个受支持的 release 各自用对应版本的源码和 SDK 构建一份 .so，每份都与目标版本严格匹配 |
| 规则 ②：二进制兼容窗口 `COMPAT_PREV_*` | **代码保留、默认为 0**。启用必须同时满足：目标平台没有 SONAME 限制，并且有 CI 证明 C++ ABI 兼容。即使不启用，也通过 `validate_runtime_extension_manifest(...)` 做单测覆盖 |
| 用 `ext_sdk_compat.hpp` / `OV_EXT_SDK_AT_LEAST` 让同一份源码兼容多个 SDK | 🔴 **不采纳**，改为 **release 分支快照 + 专门的 backport PR**：master 上的 extension 代码只对应 master，没有任何版本宏；对 N-1 的支持全部体现在 N-1 分支上的 backport PR 中（§5.3）。这是「以后维护时不让人迷惑」的关键：复杂度从代码转移到流程，而流程由 skill 约束 |

**你问「升级到 N+1 后，N 版本怎么办，是否要专门的 PR 来维护」**：是的。§5.3 定义了维护模型（支持窗口为 {N, N-1}、分支、backport PR 规则、EOL）；§5.4 是升级 checklist；§16.2 是专用 skill `ov-runtime-extension-release` 的大纲。

#### 0.1.3 X6：P1 生命周期方案的问题与替代方案

- **P1 的方案**：用 `ExtensionNodeLifetimeGuard` 包裹 `create_op` 返回的节点；在 `Model::init()` 中扫描 rt_info，把 extension 句柄挂到 `m_shared_object`；`CompiledModel` 的成员按顺序声明。
- **问题**：
  1. 通过 `read_model` 创建的节点走的是 IR frontend 调用 `BaseOpExtension::create`，**不经过 `create_op`**，节点上没有那个 rt_info 标记。
  2. 用户在 `Model` 销毁之后仍然持有的单个节点，没有被覆盖。
  3. 插件 pass 在 compile 过程中新建的 extension 节点、`clone_model` 等路径，需要逐一打补丁。
  4. 需要修改 `ov::Model` 这个核心类，upstream 评审阻力大。
- 🔴 **v5 的方案：运行时 extension 加载后在进程内常驻（pin），永不卸载**
  - 握手成功后，对这个 .so 做一次「钉住」：
    - Linux/macOS：`dlopen(path, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE)`
    - Windows：`GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, ...)`
  - 此后无论 `Core`、`Model`、节点、`CompiledModel` 以什么顺序析构，代码段都始终映射，**从根本上消除这一类崩溃**，不再需要节点守卫、`Model::init()` 改造和成员声明顺序约束。
  - 只作用于**新入口**（`ov_create_runtime_extensions`）加载的库；旧的 `create_extensions` 扩展行为不变。
  - 代价：同一进程内不能卸载或热替换 extension，对推理部署来说不是需求；内存要到进程退出时才释放（只是一个 .so 的代码段）。
  - extension 对象本身（payload）仍然按 P1 的方式在最后一个引用释放时调用 `destroy_payload` 销毁，只是不再触发 `dlclose`。

### 0.2 「差异较小部分」的重新分析（基于 X1–X7 的决定）

| # | 项 | v5 结论 | 标记 / 说明 |
|---|---|---|---|
| ① | 目录名 | 采纳 P1：`src/extension/` | 🟡 与 `ov::op::extension` 命名空间、`ENABLE_OV_RUNTIME_EXTENSION` 开关保持一致。缺点是名字比较泛 |
| ② | 接口组织 | 采纳 P1 的骨架：`ov::KernelProviderExtension`（`get_target_device` + `query_interface`）→ `IGpuExtensionBinder_v1` → `IGpuKernelRegistry` / `IGpuPassRegistry` | 🟡 **注册的内容改为 V4 的 `IGpuKernelProvider`**（回调式、多 stage），而不是 P1 的 `GpuKernelDesc`（§8.2） |
| ③ | 插件侧注册表 | 采纳 P1：`GpuExtensionRegistry`、epoch 驱动的懒绑定、冻结快照、透传到所有入口（包括 `If`/`Loop` 子图） | 🟡 `ICore` 新增 `get_extensions_for_device` 和 `get_extensions_epoch` |
| ④ | ExtScaleAdd 里程碑 | 采纳，作为 M1：ExtScaleAdd（`ve1`）+ 单 stage OCL provider + 融合 pass | 运行在 `external_op` 上，**不走** `custom_gpu_primitive` |
| ⑤ | pass 阶段 | 采纳 P1：`PRE_GPU_TRANSFORMATIONS`、`POST_GPU_TRANSFORMATIONS`，加上 `GpuPassContext` | 🔴 **保留 V4 的「调整已有 pass」能力**，以 `IGpuPassRegistry::register_pass_config` 的形式加入，因为你的准则是「只修改 plugin 中的 transformation」（§10） |
| ⑥ | 生命周期 | 🔴 **不采纳** P1 的节点守卫、`Model::init()` 改造和成员顺序，改用 pin（0.1.3） | 需要你确认 |
| ⑦ | 导出符号白名单 | 采纳：只导出 `ov_create_runtime_extensions` | — |
| ⑧ | kernel 源码内嵌 | 采纳 P1 的 `embed_kernels.cmake`（由 `embed_ocl_kernel` 扩展，同时支持 OCL 和 CM 私有头内联） | 🟡 与 V4 不同：**不再调用 OV 的 `kernels_db_gen.py`**，因为独立构建（⑨）时拿不到 OV 源码 |
| ⑨ | 独立构建（只用 developer package） | 采纳 P1 的双模式 CMake | 🟡 X3 的同源多靶要求能针对 release SDK 构建。**修正你之前的判断**：自 V4 r2 起 extension 只依赖 dev_api 和 SPI 头文件，只用 package 构建已经可行 |
| ⑩ | 打包 | 采纳 P1：CPack 独立组件 `runtime_extension`，安装到 `<lib>/openvino_extensions/`，不导出 link target | 安装位置与 X5 的自动发现目录一致 |
| ⑪ | 测试 | 采纳 P1 的 UT-1 到 UT-5，合并 V4 的 L0 到 L4，并新增 UT-PUB（X6）和 UT-LIFE（pin） | §14 |
| ⑫ | `custom_gpu_primitive` 的上游缺陷 | 记入 B 类（可选），不阻塞 PoC | — |
| ⑬ | SPI 头文件位置 | 采纳 P1：`src/inference/dev_api/openvino/runtime/extension/`，随 `openvino::runtime::dev` 一起进入 developer package | 🟡 V4 原本放在 intel_gpu 的 dev_api 中，那样独立构建时拿不到 |
| ⑭ | 默认 GPU 推理精度为 f16 | 采纳 P1 的提醒：FP32 精度用例显式设置 `inference_precision=f32` | — |

---

## 1. 决策锁定表

| # | 议题 | 决策 |
|---|---|---|
| D1 | 迁移源 | openvino.mx `38c6f19e11` 中 BSA/DBM 的实现 |
| D2 | 开发分支 | `xp/poc_ov_extension`。B 类修复、OV 基础设施（core、inference、gpu、cmake、tools）、extension 目录分别独立 commit，之后各自拆成 upstream PR |
| D3 | 目录 | `src/extension/`（根 `src` 下的独立目录） |
| D4 | 产物 | 单个 `libopenvino_runtime_extension.so`（Windows 为 `openvino_runtime_extension.dll`），输出到 `<ov lib dir>/openvino_extensions/` |
| D5 | 运行时依赖 | `NEEDED` 只能包含 `libopenvino.so.*` 和系统、C++ 运行库；**只导出** `ov_create_runtime_extensions` 一个符号 |
| D6 | 构建 | `-DENABLE_OV_RUNTIME_EXTENSION=ON`（默认 OFF）走 in-tree 构建；`cmake -S src/extension -DOpenVINODeveloperPackage_DIR=...` 走独立构建 |
| D7 | 握手 | P1 的 C ABI 握手（§5.1）：`ov_create_runtime_extensions` + manifest，7 步顺序校验，找不到新入口时回退到 `create_extensions` |
| D8 | 版本 | 严格同版本（major.minor 由握手校验；patch 在 Linux 上由 SONAME 隐式约束）。二进制兼容窗口保留但默认为 0。N-1 支持 = 同源多靶 + release 分支 backport（§5.3） |
| D9 | 工具链 | 握手校验工具链指纹（C++11 ABI、Debug CRT、标准库种类、64 位） |
| D10 | 发现与加载 | Core 构造时自动发现（`OV_RUNTIME_EXTENSIONS_DIR` 或 `<ov lib>/openvino_extensions/`），也可以显式 `add_extension`；同一个 DSO 按句柄去重，重复加载是幂等的；v5.4：`OV_RUNTIME_EXTENSIONS_DIR` 中加载失败立即报错，默认目录中加载失败只打印 warning 并跳过；提供禁用开关 `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1` |
| D11 | 生命周期 | 新入口加载的 DSO 在进程内常驻（pin），永不卸载（0.1.3） |
| D12 | 命名与版本 | 命名空间 `ov::op::extension::ve<N>`；IR 版本串 `"ve<N>"`；可以与 upstream 同名，但必须满足 §3.3 的隔离约束；BSA/DBM 为 `ve1`，并提供 `"extension"` 只读别名 |
| D13 | GPU 接口 | `KernelProviderExtension` → `IGpuExtensionBinder_v1` → 注册 `IGpuKernelProvider`（V4 的回调式多 stage 接口）；插件侧新增通用 `external_op` |
| D14 | Transformation | 只做 plugin 侧：`IGpuPassRegistry` 负责注入（PRE/POST 两个阶段）和调整（`PassConfig`，v5.1 起未实现）；**不修改** core 部分的 pass。v5.3：这些 pass 只在 `compile_model` / `query_model` 设置了 `ov::internal::enable_runtime_extension` 时运行 |
| D15 | CPU | PoC 不支持 CPU：op 的 `has_evaluate()=false`，CPU 明确报不支持；接口为 CPU 预留（§11） |
| D16 | model cache | 在 PoC 范围内；验收必须断言 `LOADED_FROM_CACHE=YES` |
| D17 | bug 修复 | 对 OV 现有代码的修复走 upstream（B 类），不进 extension |
| D18 | 验收 | FlashVSR 的 3 个 IR 在 benchmark_app 上完成性能、精度、cache 验收，**包括自动发现方式（不加 `-extensions`）**；ExtScaleAdd 是 M1 里程碑 |
| D19 | 不做 | GenAI 接入、Python 绑定。v5.1：`create_op` 已做，形式为 dev API `ov::create_op`，不新增 `ov::Core` 公共方法（§7.4） |

---

## 2. 红线与可检查规则（写入 `src/extension/AGENTS.md`）

| 规则 | 内容 | 检查方式 |
|---|---|---|
| R1 | **OV 的 C++ 代码与二进制零引用 extension**。在 `src/extension/` 之外，只有 3 处允许出现 extension 字样：`cmake/features.cmake`（开关定义）、`src/CMakeLists.txt`（受开关控制的 `add_subdirectory(extension)`）、`.github/instructions/runtime-extension.instructions.md` 和 `.agents/skills/ov-runtime-extension*`（文档与 skill）。OV 的 `.cpp`/`.hpp` 中出现 `ov::op::extension`、`src/extension` 头文件或 extension 符号，一律违规 | `tools/check_purity.py --ov-tree` |
| R2 | v5.4：`ENABLE_OV_RUNTIME_EXTENSION` 只控制 `src/extension` 是否构建；OV 侧的通用基础设施（握手、发现、GPU `external_op`、`ov::create_op`、`enable_runtime_extension`）始终编译，且对不使用 extension 的模型没有任何影响（OFF 构建与 master 的**行为**一致，二进制不再逐位一致）；ON 构建时，任何 OV 二进制都不 `NEEDED` extension；extension 的 `NEEDED` 满足 D5，导出符号只有 1 个 | `readelf -d`、`nm -D --defined-only` |
| R3 | extension 只能 include：`openvino/**` 公共头、`openvino::core::dev` / `openvino::runtime::dev` 的 dev_api（包括 `openvino/runtime/extension/*`）。**禁止** include 插件内部头 | `check_purity.py --ext-includes` |
| R4 | GPU provider 只能基于 `NodeView` / `RuntimeView` 工作；只有 `capture_attrs(const ov::Node&)` 允许接触 `ov::Node`（只在编译期调用） | 代码审查 + 测试（cache 导入后不存在 `ov::Node`） |
| R5 | `common/` 是 header-only，只依赖 `openvino/core/**` | 同 R3 |
| R6 | 每个 op 必须同时具备：规格文档、type_prop 测试、属性 round-trip 测试、reference 测试、public op IR 测试（UT-PUB）；有 GPU provider 时还要有 provider 逻辑测试和 GPU 与 reference 的对比测试；与 upstream 同名时还要有路由隔离测试 | `check_op_completeness.py`（数据源为 `ops.yaml`） |
| R7 | 不修改 OV 现有算子的语义，不修改 core 部分的 pass。需要时走 `ve<N>` 新版本、plugin 侧 pass 或 upstream PR | 代码审查 |
| R8 | 传给插件的 kernel 源码必须**自包含**：带引号的 `#include` 使构建失败，只允许 `<cm/...>` 这类系统头。v5.3：私有头内联（含 `rtext_` 前缀约定）随第一个 CM kernel 一起加回（X16） | `embed_kernels.cmake` 在构建期断言 |
| R9 | 🔴 **master 上的 extension 代码不写任何 OV 版本条件编译**（禁止 `#if OPENVINO_VERSION...`、`OV_EXT_SDK_AT_LEAST`）。对旧 release 的适配只允许在该 release 分支的 backport PR 中进行（§5.3） | grep |
| R10 | extension 不得依赖被卸载时的析构顺序（已 pin），但 provider 和 pass 对象必须是**无全局可变状态**的（多个 Core 可以并存） | 代码审查 + UT-LIFE |

---

## 3. FlashVSR 依赖、归属与版本化

### 3.1 FlashVSR 3 个 IR 中的特殊算子

| 模型 | 特殊算子 | 设备与属性 |
|---|---|---|
| `dit` | `BlockSparseAttention`×30、`DraftBlockMask`×30（旧版本串 `extension`）；`RMS`×90、`RoPE`×60（`ie_internal_opset`）；SDPA-13×30；MVN×91 | GPU，LATENCY，`cache_dir` |
| `lq_proj_in` | `ReadValue`/`Assign`×1 | GPU |
| `tc_decoder` | `ReadValue`/`Assign`×9；Interpolate-11 | GPU，`cache_dir` |

### 3.2 归属

**A 类：进入 `src/extension/`**

| 编号 | 内容 | 落点 |
|---|---|---|
| A1 | BSA、DBM 的属性与 shape inference（header-only） | `common/` |
| A2 | `ov::op::extension::ve1::{BlockSparseAttention, DraftBlockMask}` 的 op 类，以及 `"extension"` 只读别名 | `src/ops/ve1/` |
| A3 | reference 实现（测试基准，补齐 int8 by-channel 读取与写回） | `reference/` |
| A4 | 注册 `OpExtension<RMS>` 和 RoPE reader（包含 B1 的读取侧补丁），使只用 GPU 的进程也能读取 `ie_internal_opset` | `src/extension_entry.cpp` |
| A5 | GPU provider：geometry、JIT、参数、dispatch（约 1100 行，从 cldnn 写法改为 SPI 写法） | `src/gpu/providers/` |
| A6 | CM kernel：BSA 5 个、DBM 3 个 | `src/gpu/kernels/cm/` |
| A7 | CM 私有头：`rtext_sdpa_common.hpp`、`rtext_attention_layout.hpp`、`rtext_int8_kv_decode.hpp`（v5.3：随 FlashVSR PR 的首个 CM kernel 加入，构建支持一并加回，X16） | `src/gpu/ve1/kernels/cm/include/` |
| A8 | 测试（GPU 单测按语义改写为 OV API 级测试） | `tests/` |
| A9 | 算子规格文档 | `docs/ops/` |
| — | mx 中的 primitive、`_inst.h`、op 转换、registry（约 550 行） | 不迁移，由 `external_op` 取代 |
| — | ScatterUpdateCarry | 不迁移 |

**B 类：upstream PR，登记到 `docs/upstream_ledger.md`**

| 编号 | 修复 | 必要性 |
|---|---|---|
| B1 | `RoPE::visit_attributes` 序列化 `cos_sin_ndims` | 必需（缺失会**静默出错**）；目标 release 不含 B1 时可以用 A4 的读取侧补丁绕过 |
| B2 | GPU 在 `set_state`/`reset` 之后同步 assign 变量的 layout（mx #356） | 必需（`tc_decoder`）；无法绕过 |
| B3 | RMS 保持 FP32 | 由 A/B 测试决定；如果需要，优先用 GPU plugin 侧 pass 实现（§10） |
| B4 | MVN SIMD32 | 由 A/B 测试决定 |
| B5 | `custom_gpu_primitive` 的若干缺陷（P1 §7 风险 2） | 可选 |

### 3.3 版本化规则：`ve<N>`

| 层面 | upstream | extension |
|---|---|---|
| C++ 类 | `ov::op::v13::ScaledDotProductAttention` | `ov::op::extension::ve13::ScaledDotProductAttention` |
| IR 键 `(type, version)` | `(ScaledDotProductAttention, opset13)` | `(ScaledDotProductAttention, ve13)` |

- **编号**：
  - 扩展 upstream 的 vN 时，从 `ve<N>` 起步；
  - 全新算子从 `ve1` 起步；
  - 同一算子在 extension 内再次升级时，在 `ve` 内单调递增。
  - `ve` 与 upstream 的 `vN`/`opsetN` 互不相交，upstream 不需要跳号。
- **同名隔离约束**（与 upstream 同名时必须全部满足）：
  1. extension 的 op 类直接继承 `ov::op::Op`，不能继承 upstream 的类。否则 GPU 会沿 `type_info->parent` 链匹配到内置 factory。
  2. 插件按完整的 `(name, version)` 匹配 provider；将来 CPU 的 provider 也必须**先于** `TypeFromName` 匹配。
  3. 必须有路由隔离测试：CPU 报告不支持，而不是被误配到同名节点；GPU 的执行图显示 `external`。
- **毕业**：迁入 upstream 时由 upstream 分配编号；extension 保留一个只读别名 `(Type, ve<N>)` → upstream 类。
- **历史兼容**：`"extension"` → `ve1` 的只读别名，在 FlashVSR IR 重新导出后删除。
- **`ve<N>` 与 OV release 的关系**：`ve<N>` 是**算子语义版本**，与 OV 的 release 号无关。`ops.yaml` 中用 `min_ov` 字段记录某个 op 最早随哪个 OV release 的 extension 发布。

---

## 4. 架构总览

```mermaid
flowchart TB
    subgraph App["应用 / benchmark_app（不链接 extension）"]
        A1["ov::Core core  —— 构造时自动发现，或显式 add_extension"]
        A2["read_model(IR 含 ve1 op)"]
        A3["compile_model / query_model / import(cache)"]
    end
    subgraph Core["libopenvino.so（OV 侧增量）"]
        C1["so_extension.cpp：探测 ov_create_runtime_extensions → 7 步握手 → pin DSO<br/>找不到新入口时回退 create_extensions"]
        C2["CoreImpl：discover_runtime_extensions()；按句柄去重；m_extensions_epoch"]
        C3["ICore::get_extensions_for_device / get_extensions_epoch"]
        C4["IR frontend ← OpExtension（ve1 op、legacy alias、RMS、RoPE reader）"]
    end
    subgraph GPU["libopenvino_intel_gpu_plugin.so（OV 侧增量，零 cldnn 泄露）"]
        G1["GpuExtensionRegistry：epoch 懒绑定 → binder.bind_kernels / bind_passes → freeze"]
        G2["TransformationsPipeline：PRE / POST_GPU_TRANSFORMATIONS 注入 + PassConfig 调整"]
        G3["ProgramBuilder：内置 factory 优先 → 否则查找 provider → external_op"]
        G4["ExternalImpl（ocl_v2 Stage）：kernels_cache 编译 CM/OCL；每次 execute 回调 dispatch；序列化"]
    end
    subgraph Ext["src/extension → openvino_extensions/libopenvino_runtime_extension.so"]
        E1["extension_entry.cpp：OPENVINO_CREATE_RUNTIME_EXTENSIONS"]
        E2["ops/ve1：ExtScaleAdd、BlockSparseAttention、DraftBlockMask"]
        E3["gpu/providers：ExtScaleAdd（1 stage OCL）、BSA（≤3 stage CM）、DBM（≤5 stage CM）"]
        E4["gpu/passes：FuseScaleAdd（演示）、可选 RMS FP32"]
    end
    A1 --> C2 --> C1 -. dlopen + 握手 .-> E1
    A2 --> C4 --> E2
    A3 --> G1 -. "query_interface('IGpuExtensionBinder_v1',1)" .-> E1
    G1 --> G2 --> E4
    G1 --> G3 --> G4 -. 回调 .-> E3
```

---

## 5. 版本、兼容与 release 维护（X3）

### 5.1 C ABI 握手（采纳 P1 §2.1，不做删减）

- 公共 C 头：`src/core/include/openvino/core/extension_abi.h`，内容包括：
  - 入口名 `ov_create_runtime_extensions`；
  - `OV_RUNTIME_EXTENSION_ABI_MAJOR/MINOR`；
  - `COMPAT_PREV_OV_MAJOR/MINOR`（默认为 0）；
  - 工具链标志位与编译器 id；
  - 状态码；
  - `OvRuntimeExtensionManifest`；
  - `ov_runtime_extension_current_toolchain_flags()`。
- 导出宏：`OPENVINO_CREATE_RUNTIME_EXTENSIONS(name, version, ...)`，加在 `extension.hpp` 中，原有的 `OPENVINO_CREATE_EXTENSIONS` 不动。
- 校验：`so_extension.cpp` 中按 P1 §2.1.2 的 7 步顺序执行（探测 → 调用 → `struct_size` → RAII 清理守卫 → ABI → 工具链 → OV 版本窗口 → payload 完整性）。可测函数 `validate_runtime_extension_manifest(...)` 以 `OPENVINO_API` 导出。
- 🔴 **新增第 8 步：pin**。全部校验通过后，对这个 DSO 执行 pin（0.1.3），然后再按 P1 §2.1.3 的 aliasing `shared_ptr` 方式包装 payload。

### 5.2 版本规则一览（唯一事实来源，skill 引用本节）

| 维度 | 规则 | 由谁保证 |
|---|---|---|
| OV major.minor | extension 与宿主相同（握手第 6 步规则 ①） | 握手 |
| OV patch | Linux 上必须相同（SONAME）；其他平台握手只用于诊断 | 加载器 / 文档 |
| 二进制兼容窗口（规则 ②） | 默认关闭。启用条件：目标平台没有 SONAME 限制，且 CI 证明 N 与 N-1 之间的 C++ ABI 兼容；必须经评审决策 | 宏默认值 + 单测 |
| C ABI 版本 | manifest 布局发生不兼容变化时升 MAJOR；只在尾部追加字段时升 MINOR | 握手第 4 步 |
| GPU binder 接口版本 | `IGpuExtensionBinder_v1` 及其子接口（provider、registry、`NodeView` 等）发生任何不兼容变化，都要升为 `_v2`（新的字符串 id）。插件可以同时支持 v1 和 v2 一段时间 | `query_interface` |
| 工具链 | 指纹逐位一致 | 握手第 5 步 |
| 算子语义 | `ve<N>`（§3.3），与以上各项无关 | `ops.yaml` |

### 5.3 release 维护模型（回答「升级到 N+1 后 N 怎么办」）

**原则：一个 extension 二进制只对应一个 OV 版本；一个源码快照只对应一个 OV 版本。**

| 分支 | extension 源码 | 构建方式 | 支持范围 |
|---|---|---|---|
| `master` | `src/extension/`，只适配 master 的 OV | in-tree，`ENABLE_OV_RUNTIME_EXTENSION=ON` | 新功能、新算子 |
| `releases/<N>`（OV 当前 release） | release 分叉时的快照，加上 backport | 针对官方 N 的 SDK 独立构建 | 修复，以及经批准的新算子 backport |
| `releases/<N-1>` | 同上 | 针对官方 N-1 的 SDK 独立构建 | **只做修复** |
| `releases/<N-2>` 及更早 | 冻结 | — | EOL（握手也会拒绝） |

🔴 **待你确认**：上面的「release 分支」放在哪里。
- (a) **upstream 的 `releases/YYYY/M` 分支**：需要 OV release 管理者同意，在 release 分支上接受**只改动 `src/extension/**`** 的 PR。
- (b) **fork 中的 `extension/releases/YYYY.M` 分支**：从 OV release tag 创建，只修改 `src/extension/**`。
- PoC 阶段建议用 (b)，进入 upstream 后再与 release 管理者协商 (a)。

**backport PR 规则**（由 skill 强制）：

1. 只能修改 `src/extension/**`。需要改动 OV 其他部分（例如 SPI）的提交**不可 backport**，在 `ops.yaml` 中把该 op 的 `min_ov` 标为 N+1，并在 PR 中说明。
2. 使用 `git cherry-pick -x <master commit>`；需要适配时，单独一个 commit，提交信息以 `[ext-backport-adapt]` 开头。
3. 必须针对**官方** release SDK 独立构建通过，并通过 L0、L1 和 GPU smoke 测试。
4. 标题格式为 `[RuntimeExtension][backport <N>] ...`，打上 label `runtime-extension-backport`，PR 描述使用模板（来源 commit、适配说明、验证结果）。
5. 不得引入 OV 版本条件编译（R9）。

### 5.4 OV 发布 N+1 时的 checklist（写入 skill）

1. 从 N+1 的 release tag 创建 extension 的 release 分支（按 5.3 的方案 (a) 或 (b)）。
2. 用 N+1 的官方 SDK 独立构建 extension，跑完整的 L0–L2 测试和 UT-PUB；在 `upstream_ledger.md` 中记录「N+1 已发布 extension」。
3. N 降级为 N-1：只接受修复类 backport。
4. 原 N-1 变为 N-2：标记 EOL，归档其二进制，不再接受 PR。
5. 检查 `extension_abi.h` 和 binder 接口版本是否在 N+1 周期内变化过。如有变化，确认 N 和 N-1 分支的 extension **不受影响**（它们只与各自的 OV 版本配对）。
6. 检查 `COMPAT_PREV_*` 是否仍为 0。如果有人提议启用，按 5.2 的条件评审。
7. 更新 `ops.yaml` 中各 op 的 `min_ov`。

---

## 6. 发现、加载与生命周期（X5、X6）

### 6.1 自动发现（采纳 P1 §3.2）

1. `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1` → 不扫描。
2. `OV_RUNTIME_EXTENSIONS_DIR` 非空 → 扫描该目录；否则扫描 `<ov lib dir>/openvino_extensions/`（目录不存在时静默跳过）。
3. 只加载平台动态库后缀的文件；按 `weakly_canonical` 去重，按文件名字典序加载。
4. v5.4：失败的处理取决于目录的来源。**用户设置了 `OV_RUNTIME_EXTENSIONS_DIR`** 时，用户明确要求加载，任何一个库加载、握手或权限检查失败 → 抛出 `ov::Exception`，信息包含路径与原因（fail-fast）。**默认目录** `<ov lib dir>/openvino_extensions/` 里的库加载、握手或权限检查失败 → 打印 warning（含路径与原因）并跳过该库，`Core` 构造照常完成：用户没有要求加载，不应因为一个损坏的库让所有 OV 应用无法使用。
5. 在 `Core::Core()` 中，于 `register_compile_time_plugins()` 之后执行。

### 6.2 用户可见的行为（你的期望）

| 环境 | IR 中包含 `ve1` op | IR 中不包含 extension op |
|---|---|---|
| 没有安装 .so | `read_model` 报错（unsupported opset `ve1`，提示信息见 6.5） | 完全不受影响 |
| 已安装 .so | 自动可用，不需要任何设置 | 只多一次 dlopen 和握手 |
| .so 损坏或版本不匹配 | v5.4：默认目录：`Core` 构造打印 warning 并跳过该库，之后使用其 op 时按「没有安装 .so」报错；`OV_RUNTIME_EXTENSIONS_DIR` 指定的目录：`Core` 构造时报错（fail-fast） | 默认目录：只有 warning；`OV_RUNTIME_EXTENSIONS_DIR`：同样报错，可以用 `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1` 规避 |

### 6.3 🔴 安全加固（P1 中没有，建议补充）

自动 dlopen 意味着「目录可写的人就能在所有 OV 进程中执行代码」，因此建议：

1. **默认目录**的权限检查（Linux/macOS）：如果目录或其中的库文件**对其他用户可写**（`S_IWOTH`），或者属主既不是 root 也不是当前用户，就拒绝加载。拒绝的表现与 6.1 第 4 条一致：环境变量目录报错，默认目录 warning 并跳过（v5.4 已实现，属主检查此前只有 warning）。Windows 上检查 ACL，具体方案在 P3 实测后确定。
2. **环境变量目录**视为受信任的管理员配置，但仍然执行第 1 条检查。文档中明确写出这一风险。
3. 只加载导出了 `ov_create_runtime_extensions` 的库；目录扫描时**不回退**到旧的 `create_extensions`，避免把任意旧扩展当作运行时扩展自动加载。显式 `add_extension` 仍然允许回退。
4. 每次加载都在 `OPENVINO_LOG_LEVEL>=INFO` 下记录路径、名称、版本和工具链信息。

### 6.4 生命周期：进程级 pin（替代 P1 的节点守卫和 `Model::init()` 改造）

| 对象 | 谁持有 | 析构时 |
|---|---|---|
| DSO 代码段 | 进程（pin） | 进程退出时 |
| payload（extension 对象集合） | 每个 `CoreImpl` 中的 `SOExtension`，以及 GPU registry 快照、`CompiledModel` 中 provider 的 `shared_ptr` | 最后一个引用释放时调用 `destroy_payload`（代码仍然有效） |
| 节点、Model、`CompiledModel` | 用户 | 任意顺序都安全 |

- 新增 util 函数：`ov::util::pin_shared_object(const std::shared_ptr<void>& so, const std::filesystem::path&)`，放在 `src/common/util`，按平台实现。
- `CompiledModel` 持有 `m_ext_registry`，用来让 provider 对象在 infer 和 export 期间保持存活。**不需要**特定的成员声明顺序。
- 去重：`CoreImpl` 按 DSO 句柄去重，同一个 Core 重复加载同一个库是幂等的。多个 Core 各自持有自己的 payload，互不干扰。

### 6.5 缺少 extension 时的报错提示（可选的通用改进）

- `xml_deserialize_util.cpp:1277/1322` 中的 unsupported opset 报错，追加一句**通用**提示：「如果该算子由 runtime extension 提供，请确认其库位于 `<ov lib>/openvino_extensions/`，或者通过 `add_extension` 加载」。
- 这句话不引用 extension 的任何代码，不违反 R1。

---

## 7. core 层（`src/extension`）

### 7.1 属性与 shape inference（`common/`，header-only）

- 每个 op 有一个 `XxxAttrs`，其中的 `visit()` 是属性名的唯一事实来源。
- op 的 `visit_attributes`、`from_any_map`、`to_any_map` 都由 `visit()` 生成。
- `shape_infer(attrs, input_shapes)` 被 op 的 `validate_and_infer_types` 和 GPU provider 的 `infer_outputs` 共用。

### 7.2 op 类

```cpp
namespace ov::op::extension::ve1 {
class BlockSparseAttention : public ov::op::Op {            // 直接继承 Op（§3.3 约束 1）
public:
    OPENVINO_OP("BlockSparseAttention", "ve1");
    // 输入：0 q, 1 key_cache, 2 value_cache, 3 key_cur, 4 value_cur, 5 block_mask, 6 write_indices [, scale]
    bool visit_attributes(ov::AttributeVisitor&) override;
    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override;
    bool has_evaluate() const override { return false; }       // D15
    const BlockSparseAttentionAttrs& attrs() const;
};
class ExtScaleAdd : public ov::op::Op {                      // M1 演示算子：y = x * alpha + beta
public:
    OPENVINO_OP("ExtScaleAdd", "ve1");
    // 输入为 f16/f32 的任意 PartialShape；属性 alpha、beta（float），relu（bool，默认 false，v5.2）
    // y = x * alpha + beta；relu 为 true 时再做 max(y, 0)
};
}
```

**`write_to_cache` 的语义契约**（写入 `docs/ops/block_sparse_attention.md`）：

- 执行时会写回输入 1/2 的物理 buffer，这是对输入的副作用。
- 输入 1/2 必须直接连接 `Parameter`。v5.1：`mutated_inputs()` 已从 SPI v1 中删除，就地写入的声明与图保护（不插 reorder/convert、依赖正确、不复用内存、端到端测试）在 P8 以新接口修订的形式加入。
- 跨 infer 的状态能否保持，取决于调用方是否以零拷贝方式绑定 cache（RemoteTensor）。

### 7.3 extension 入口

```cpp
// src/extension_entry.cpp（示意）
OPENVINO_CREATE_RUNTIME_EXTENSIONS("openvino_runtime_extension", OV_RUNTIME_EXT_VERSION_STR,
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::ExtScaleAdd>>(),
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::BlockSparseAttention>>(),
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::DraftBlockMask>>(),
    ov::op::extension::make_legacy_alias<ov::op::extension::ve1::BlockSparseAttention>("extension"),
    ov::op::extension::make_legacy_alias<ov::op::extension::ve1::DraftBlockMask>("extension"),
    std::make_shared<ov::OpExtension<ov::op::internal::RMS>>(),
    ov::op::extension::make_rope_reader_extension(),           // 包含 B1 读取侧补丁
    std::make_shared<ov::op::extension::GpuRuntimeKernelExtension>())  // KernelProviderExtension("GPU")
```

### 7.4 v5.1：extension 算子的对外暴露（dev API `ov::create_op`）

**原则**：extension 的 `.so` 只导出 `ov_create_runtime_extensions`，不导出任何 C++ 符号。其他组件（GenAI、mx、测试）**不 include、不链接** op 类，只通过 OV 拿到算子：

| 途径 | 用法 | 没有 .so 时 |
|---|---|---|
| IR | `core.read_model(...)`，IR 中 `version="ve<N>"` | `read_model` 抛异常（unsupported opset） |
| C++ 构图 | `ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", 2.0f}, {"beta", 1.0f}})` | 抛 `ov::Exception`，信息包含 type、version，并提示把库放到 `openvino_extensions` 或调用 `add_extension()` |

**接口**（`src/inference/dev_api/openvino/runtime/extension/op_factory.hpp`，属于 `openvino::runtime::dev`，随 developer package 发布）：

```cpp
OPENVINO_RUNTIME_API ov::OutputVector create_op(const ov::Core& core, const std::string& type, const std::string& version,
                                                const ov::OutputVector& inputs, const ov::AnyMap& attributes = {});
```

**语义**：

- 只查找**该 Core** 已注册的 extension（`BaseOpExtension`），不服务内置 opset，也不会自行 dlopen。「有没有 .so」的判断与 `read_model` 完全一致：自动发现，或者显式 `add_extension`。
- 属性通过内部的 AnyMap 读取器设置，底层调用 `ValueAccessor<void>::set_as_any`，类型以算子自己的 `visit_attributes()` 为准，没有另外维护的类型表。可以传属性的实际类型或 accessor 类型，例如 float 属性传 double，enum 属性传 string。
- 以下情况抛异常：`(type, version)` 未注册、属性名不被算子访问、属性值类型不匹配、算子校验失败。
- **没传的属性沿用算子默认值**：`create_op` 无法判断哪些属性是必填的，必填约束由算子的 `validate_and_infer_types` 负责。

**实现与 OV 改动**（一次性，之后新增算子不再改 OV）：`CoreImpl::create_op`；`ov::create_op` 定义在 `core.cpp`，通过 `CoreImplAccessor` 访问 `Core::_impl`。公共头 `core.hpp` 只增加一行 `friend class CoreImplAccessor;`，不影响 ABI。

**约束（建议写入 `AGENTS.md` 和 `check_op_completeness.py`）**：ext op 的属性只使用基础类型（bool、整型、浮点、string、它们的 vector、`element::Type`、`PartialShape`），enum 用 string 表达，避免通用读取器需要改 OV。

**可选的强类型 helper**：extension 可以随 CPack 组件发布 header-only 的 helper，内部只调用 `create_op`。它必须与 `.so` 同版本，接口契约仍以 `ops.yaml` + `docs/ops/<op>.md` + `ve<N>` 为准。

---

## 8. GPU 层

### 8.1 接口位置与组织（P1 骨架 + V4 内容）

| 头文件（`src/inference/dev_api/openvino/runtime/extension/`） | 内容 | 来源 |
|---|---|---|
| `kernel_provider_extension.hpp` | `ov::KernelProviderExtension : ov::Extension`（`get_target_device()`、`query_interface(id, version)`），以 `OPENVINO_RUNTIME_API` 导出 | P1 |
| `gpu_extension_api.hpp` | `ov::intel_gpu::ext`：数据描述 + `IGpuKernelProvider` + `IGpuKernelRegistry` + `IGpuPassRegistry` + `IGpuExtensionBinder_v1` | 数据描述与 provider 来自 V4；registry 与 binder 来自 P1 |

### 8.2 `gpu_extension_api.hpp`（示意，P5 定稿）

```cpp
namespace ov::intel_gpu::ext {
inline constexpr const char* kGpuExtensionBinderV1Id = "IGpuExtensionBinder_v1";
inline constexpr uint32_t   kGpuExtensionBinderV1Version = 1u;

// ---------- 数据描述（V4） ----------
enum class DType : uint8_t { f16, f32, bf16, u8, i8, i32, i64, u32, boolean };
struct TensorDesc { DType type; std::vector<int64_t> dims; };   // -1 表示动态维；插件保证 dense、bfyx、无 padding
struct DeviceCaps { uint32_t arch; bool supports_fp16, supports_bf16, supports_immad, cm_jit_supported, use_cm; };
struct NodeView   { std::string provider_id; ov::AnyMap attrs; std::vector<TensorDesc> inputs, outputs; DeviceCaps device; };
struct HostValue  { uint32_t input_idx; DType type; std::vector<uint8_t> bytes; };
struct RuntimeView : NodeView { std::vector<HostValue> host_inputs; };
enum class ArgKind : uint8_t { Input, Output, Internal, Scalar };
struct ArgBinding { ArgKind kind; uint32_t index; };
struct Scalar { enum class T : uint8_t { i32, u32, f32, i64 } t; union { int32_t i32; uint32_t u32; float f32; int64_t i64; } v; };
struct BufferSpec { size_t elements; DType type; };
enum class Lang : uint8_t { OCL, CM };
struct StageSpec {
    std::string name;            // 稳定 id（cache 导入时用来重建 stage）
    Lang lang = Lang::OCL;
    std::string source;          // 自包含（R8）；kernel 函数名必须写成宏 KERNEL_NAME（由插件定义为唯一名称）
    std::vector<std::pair<std::string, std::string>> defines;
    std::string build_options;
    std::vector<ArgBinding> args;
};
struct DispatchSpec { std::array<size_t, 3> gws{}, lws{}; std::vector<Scalar> scalars; };

// ---------- 单个 op 的 provider（V4） ----------
class IGpuKernelProvider {
public:
    virtual ~IGpuKernelProvider() = default;
    virtual std::string provider_id() const = 0;                       // "<type>@ve<N>"
    virtual std::string content_hash() const = 0;                      // 构建期根据 kernel 源码和 provider 源码自动生成
    virtual ov::AnyMap capture_attrs(const ov::Node&) const = 0;       // 只在编译期调用
    virtual bool validate(const NodeView&) const = 0;
    virtual std::vector<TensorDesc> infer_outputs(const NodeView&) const = 0;
    virtual std::vector<uint32_t> host_read_inputs(const NodeView&) const { return {}; }
    // v5.1：mutated_inputs() 已删除（§7.2）；execution_order() 必须至少返回 1 个 stage；
    //       HostValue::as_scalar 带越界检查，用 memcpy 读取
    virtual std::vector<StageSpec> make_stages(const NodeView&) const = 0;
    virtual std::vector<BufferSpec> internal_buffers(const RuntimeView&) const { return {}; }
    virtual std::vector<uint32_t> execution_order(const RuntimeView&, size_t n_stages) const;  // 默认按顺序执行全部
    virtual void dispatch(uint32_t stage, const RuntimeView&, DispatchSpec&) const = 0;
    virtual bool dispatch_depends_on_values(const NodeView& nv) const { return !host_read_inputs(nv).empty(); }
};

// ---------- 注册（P1） ----------
class IGpuKernelRegistry {
public:
    virtual ~IGpuKernelRegistry() = default;
    virtual bool register_provider(const ov::DiscreteTypeInfo& op_type, std::shared_ptr<const IGpuKernelProvider>) = 0;
};
enum class GpuPassStage : uint32_t { PRE_GPU_TRANSFORMATIONS = 0, POST_GPU_TRANSFORMATIONS = 1 };
struct GpuPassContext { uint32_t struct_size = sizeof(GpuPassContext); ov::element::Type inference_precision;
                        bool supports_fp16, supports_bf16, supports_immad, supports_cm_jit; const char* device_name; };
using GpuPassRegisterFn = std::function<void(ov::pass::Manager&, const GpuPassContext&)>;
using GpuPassConfigFn   = std::function<void(ov::pass::PassConfig&, const GpuPassContext&)>;   // 🔴 v5 新增（§10）
class IGpuPassRegistry {
public:
    virtual ~IGpuPassRegistry() = default;
    virtual bool register_pass(const std::string& name, GpuPassStage stage, GpuPassRegisterFn fn) = 0;
    virtual bool register_pass_config(const std::string& name, GpuPassConfigFn fn) = 0;
};
class IGpuExtensionBinder_v1 {
public:
    virtual ~IGpuExtensionBinder_v1() = default;
    virtual bool bind_kernels(IGpuKernelRegistry&) const = 0;
    virtual bool bind_passes(IGpuPassRegistry&) const = 0;
};
}  // namespace ov::intel_gpu::ext
```

### 8.3 插件侧组件

| 组件 | 职责 | 来源 |
|---|---|---|
| `GpuExtensionRegistry` | 实现 `IGpuKernelRegistry` 和 `IGpuPassRegistry`；provider 按 `DiscreteTypeInfo` 做键（按值比较）；pass 按阶段组织；绑定后 `freeze()`；持有 `Extension::Ptr` | P1 |
| `Plugin::get_extension_registry()` | 比较 `get_extensions_epoch()`，有变化时重新绑定并原子替换快照；没有 Core 时返回 `nullptr`（兼容单测） | P1 |
| 透传 | `compile_model`（两个重载）、`query_model`、`get_max_batch_size`、`get_optimal_batch_size`、`TransformationsPipeline`、`ProgramBuilder`、`Graph`、`CompiledModel`，以及 `If`/`Loop` 子图 | P1 |
| ProgramBuilder 回退 | 内置 factory 优先（沿 parent 链查找）；没有命中时用完整 type_info 查找 provider → 创建 `external_op`。**v5.2 已知限制**：因此无法通过注册 provider 来替换 public op 的实现；需要时用 plugin 侧 pass 把它改写成 `ve<N>` 的 extension op（W2） | V4 |
| `external_op` primitive | 字段：provider_id、attrs（AnyMap）、输入数量、host_read_inputs（v5.1 删除 mutated_inputs）；总是使用 new shape infer；`calc_output_layouts` 调用 `infer_outputs`；`get_shape_infer_dependencies` 返回 `host_read_inputs` | V4 |
| `ExternalImpl` | 继承 ocl_v2 的 `PrimitiveImplOCL` / `PrimitiveImplCM`；`ExternalStageGenerator` 由 `StageSpec` 生成 KernelData（`batch_compilation=false`，插件定义 `KERNEL_NAME`）；当 `dispatch_depends_on_values` 为 true 时，**每次 execute 都刷新** dispatch 和 scalar（修复 fork 中值变而 dispatch 不变的问题） | V4 |
| mutated inputs | v5.1：**不在 SPI v1 中**。P8 随 BSA 以新接口修订的形式加入，届时需要：断言来源是 `Parameter`；这条边上禁止插入 reorder/convert；保证依赖正确；不复用这块内存 | V4 → v5.1 推迟 |
| 输入/输出布局（dense 不变式） | v5.1 已实现：① `program::apply_needed_padding` 遇到 `external_op` 时，像 `input_layout`/`mutable_data` 一样插入 reorder，不在其输出上加 padding；② `add_required_reorders` 对 `external_op` 的 padded 输入插入去 padding 的 reorder；③ `crop_in_place_optimization::match` 不对 `external_op` 的 user 做 in-place crop（静态和运行时共用）。注意：在 immad 设备上卷积走 oneDNN，不会请求 padding，①② 只在使用 OpenCL 卷积的设备上被触发 | v5 补充 / v5.1 |
| 多 stage 标志 | v5.1：`ExternalImpl::update_rt_params` 先保存各 stage 待更新的标志，调用 `update_stages_flags` 后再 OR 回去，保证被跳过的 stage 不丢失 dispatch/参数更新；`get_stages_execution_order` 在 host 读取的输入不全时返回全部 stage，不调用 provider | v5.1 |
| 序列化 | 保存 provider_id、binder 版本、content_hash、attrs、TensorDesc、stage 名称和每个 stage 的 KernelData；导入时通过 registry 找到 provider 并校验，失败时抛出明确异常（Core 会回退到重新编译，所以验收必须断言 `LOADED_FROM_CACHE`） | V4 |
| model cache 与 pass（v5.3） | ① `ENABLE_RUNTIME_EXTENSION` 是 caching property，进入 Core 的 cache key，开启与否分别缓存；② 含 extension op 的模型由 provider hash 保护（`sources_hash` 覆盖 pass 源码）；③ 不改 blob 格式，pass 内容变化的校验靠 provider hash（X13，已知限制见 X13）；④ 没有开启属性的编译完全不受 extension 的加载、新增、删除、重建影响 | v5.3 |
| 生命周期 | `CompiledModel` 持有 `m_ext_registry`（pin 之后不再需要特定成员顺序） | v5 |

### 8.4 provider 示例：ExtScaleAdd（单 stage OCL，M1）

```cpp
class ExtScaleAddProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
    std::string provider_id() const override { return "ExtScaleAdd@ve1"; }
    std::string content_hash() const override { return kExtScaleAddContentHash; }      // 构建期生成
    ov::AnyMap capture_attrs(const ov::Node& n) const override {
        const auto& op = static_cast<const ve1::ExtScaleAdd&>(n);
        return {{"alpha", op.alpha()}, {"beta", op.beta()}};
    }
    bool validate(const NodeView& v) const override {
        return v.inputs.size() == 1 && (v.inputs[0].type == DType::f16 || v.inputs[0].type == DType::f32);
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& v) const override { return {v.inputs[0]}; }
    std::vector<StageSpec> make_stages(const NodeView& v) const override {
        const bool f16 = v.inputs[0].type == DType::f16;
        return {{"main", Lang::OCL, kExtScaleAddClSource,
                 {{"T", f16 ? "half" : "float"},
                  {"ALPHA", fmt_float(v.attrs.at("alpha").as<float>())},
                  {"BETA",  fmt_float(v.attrs.at("beta").as<float>())}},
                 "-cl-mad-enable",
                 {{ArgKind::Input, 0}, {ArgKind::Output, 0}, {ArgKind::Scalar, 0}}}};
    }
    void dispatch(uint32_t, const RuntimeView& rv, DispatchSpec& d) const override {
        const size_t n = element_count(rv.inputs[0]);
        d.gws = {round_up(n, 64), 1, 1};
        d.lws = {64, 1, 1};
        d.scalars = {Scalar{Scalar::T::u32, {.u32 = static_cast<uint32_t>(n)}}};
    }
};
```

```opencl
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) y[i] = (T)((float)x[i] * (ALPHA) + (BETA));
}
```

> v5.2：实际实现增加 JIT 宏 `RELU`（provider 始终设置为 0 或 1；`#if RELU` 时对结果执行 `fmax(v, 0.0f)`）。`attrs` 中没有 `relu` 键（旧 compiled model）时按 false 处理。

### 8.5 FlashVSR provider 的映射

| provider | `make_stages` | 内部 buffer | `host_read_inputs` | 就地写入（v5.1：P8 接口修订） | 其他 |
|---|---|---|---|---|---|
| BSA `@ve1` | {prefill} / {decode, decode_finalization} / {prefill_multisource, cache_write_k, cache_write_v} | 3 个（只在 decode 时） | {scale}（存在时） | {1, 2}（`write_to_cache` 时） | CM，`-Qxcm_register_file_size=256` |
| DBM `@ve1` | pool_q、pool_k、[pool_k_cur]、score_softmax、topk_mask | 4 个 | {topk, valid_slots} | — | `valid_slots==0` 时，`execution_order` 跳过 pool_k |

---

## 9. 构建、目录与打包

### 9.1 OV 侧的 CMake 接线（X4）

```cmake
# cmake/features.cmake
ov_option(ENABLE_OV_RUNTIME_EXTENSION "Build OpenVINO Runtime Extension library (src/extension)" OFF)
# src/CMakeLists.txt（include(cmake/openvino.cmake) 之后）
if(ENABLE_OV_RUNTIME_EXTENSION)
    add_subdirectory(extension)
endif()
```

- 开关为 OFF 时，与 master 的构建产物完全一致（R2）。
- extension 只依赖 `openvino::runtime`、`openvino::runtime::dev` 和 `openvino::core::dev`，不依赖插件 target，因此在 `src/CMakeLists.txt` 中的接入位置没有顺序问题。

### 9.2 目录

```text
src/extension/
├── AGENTS.md                       # AI 约束（§16.1）
├── README.md
├── CMakeLists.txt                  # 双模式：in-tree / 独立构建（find_package(OpenVINODeveloperPackage)）
├── ops.yaml                        # type、ve、base、min_ov、legacy_aliases、devices、status
├── cmake/
│   ├── embed_kernels.cmake         # .cl → C++ 字符串；带引号的 #include 使构建失败（私有头内联随首个 CM kernel 加回，X16）；生成 content_hash
│   └── version_script.map          # 只导出 ov_create_runtime_extensions
├── docs/{architecture.md, add_new_op.md, release_maintenance.md, upstream_ledger.md, ops/*.md}
├── include/openvino/op/extension/ve1/{ext_scale_add,block_sparse_attention,draft_block_mask}.hpp   # v5.1：内部头文件，不 install、不可链接（外部用 create_op，§7.4）
├── common/include/ov_extension/common/{*_attrs.hpp, *_shape_infer.hpp, type_ids.hpp}
├── reference/include/ov_extension/reference/{block_sparse_attention,draft_block_mask,ext_scale_add}.hpp
├── src/
│   ├── extension_entry.cpp
│   ├── ops/ve1/*.cpp
│   ├── ops/legacy_alias.hpp
│   ├── ops/rope_reader_extension.cpp
│   └── gpu/
│       ├── gpu_runtime_kernel_extension.cpp   # KernelProviderExtension("GPU") + IGpuExtensionBinder_v1
│       ├── providers/{ext_scale_add,block_sparse_attention,draft_block_mask}_provider.cpp
│       ├── providers/geometry.{hpp,cpp}       # 纯函数，可以在 CPU CI 上测试
│       ├── passes/{fuse_scale_add.cpp, ...}
│       └── kernels/{ocl/ext_scale_add.cl, cm/*.cm, cm/include/rtext_*.hpp}
├── tests/
│   ├── core/          # type_prop、属性、reference、IR 往返、别名
│   ├── handshake/     # UT-1：mock_bad_ext_dso、mock_legacy_ext_dso
│   ├── lifecycle/     # UT-LIFE、UT-PUB
│   ├── provider_logic/
│   └── gpu_func/      # UT-3、UT-4、L2/L3
│   # v5.1：可执行文件分两个：ov_runtime_extension_tests（黑盒，只依赖 OV API，构图走 create_op/IR，
│   #       不编译 extension 源码）；ov_runtime_extension_unit_tests（白盒：provider 逻辑、pass）
└── tools/{check_purity.py, check_op_completeness.py, flashvsr_bench_args.py, flashvsr_io_compare.py, flashvsr_acceptance.sh}
```

### 9.3 产物与打包

- 构建树中输出到 `bin/intel64/<cfg>/openvino_extensions/`，安装后位于 `runtime/lib/intel64/openvino_extensions/`。
- CPack 组件为 `runtime_extension`，不导出 CMake link target。
- 🟡 **in-tree 的副作用**：开关为 ON 时，构建树中运行的**所有** OV 测试都会自动加载 extension。OV 自身的 CI 默认保持 OFF；extension 自己的 CI 打开 ON。如需隔离，可以用 `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1`。

---

## 10. Transformation（只做 plugin 侧）

| 部分 | extension 能否修改 |
|---|---|
| core 部分（`src/common/transformations`、`src/core`） | 不能，走 upstream（B 类） |
| GPU plugin 部分（`TransformationsPipeline`） | 可以，但只能通过 `IGpuPassRegistry` |

**注入**：`register_pass(name, stage, fn)`，有两个阶段：

- `PRE_GPU_TRANSFORMATIONS`：在 `cm_jit_supported` 计算之后、`QDQ_Stripping` 之前；
- `POST_GPU_TRANSFORMATIONS`：在 `ResolveNameCollisions` 和 Validate 之前。

具体行号沿用 P1 的锚点，P5 实测时复核。

🔴 **调整**：`register_pass_config(name, fn)` 在 pipeline 开始前调用，可以按 `DiscreteTypeInfo` 对 plugin 自己的 pass 执行 `disable`/`enable`（`PassConfig` 按值比较，不需要 include 插件内部头）。如果禁用了一个不存在的 pass，会打印 WARN，在 GPU CI 中视为失败。

其他规则：

- v5.3：**按次开启**。extension 的 pass 只在 `compile_model` / `query_model` 的配置里设置了 `ov::internal::enable_runtime_extension`（`"ENABLE_RUNTIME_EXTENSION"`）时运行，开启后运行该 Core 中所有已注册的 pass。so 加载本身不改变任何模型的编译结果，所以 GenAI 可以用同一个 Core 编译需要和不需要 pass 的模型。extension 自己的 op 不需要这个属性（X8）。
- v5.3：开启了属性但没有 extension 提供 pass 时，打印 warning 并按原样编译（X12）。
- v5.3：cache 见 §8.3「model cache 与 pass」。不再有 plugin 级的 `GPU_RUNTIME_EXTENSIONS`（X10）。
- M1 提供演示 pass `FuseScaleAddPass`：在 `PRE_GPU_TRANSFORMATIONS` 阶段，把 `Mul+Add` 改写为 `ExtScaleAdd`。v5.3 起不再需要 rt_info 标记（X11）。
- v5.2：新增 `FuseScaleAddReluPass`（`ov_ext.FuseScaleAddRelu`，`POST_GPU_TRANSFORMATIONS`）：`Relu(ExtScaleAdd)` 且 `ExtScaleAdd` 只有一个消费者、`relu==false` 时，改写为 `ExtScaleAdd(relu=true)`，保留 `Relu` 的 friendly name。它运行在 core GPU transformation 之后，因此也会融合由 PRE 阶段 `FuseScaleAdd` 产生的 `ExtScaleAdd`。这是对「extension 提供 GPU transformation，且 PRE/POST 两个阶段都可用」的端到端证明。
- v5.2：`external_op` 不接受 cldnn 层的 fused primitives，所以「把后续算子融合进 extension op」只能靠 extension 自己的 plugin pass 完成。
- 如果 B3 的 A/B 结论是需要，就用这套机制实现 RMS 保持 FP32 的 GPU 专用 pass。

---

## 11. CPU 预留（PoC 不实现）

- 与 GPU 对称：`KernelProviderExtension("CPU")` → `ICpuExtensionBinder_v1` → `ICpuKernelProvider`（`validate`、`infer_outputs`、`supported_port_configs`、`create_executor`）。
- 复用与设备无关的数据描述，将来可以从 `gpu_extension_api.hpp` 中上提为公共头。
- CPU 插件的接入点：`Node::NodesFactory::create` 在 `TypeFromName` **之前**按完整 type_info 查找 provider（满足 §3.3 约束 2）。
- 第一版可以直接包装 `reference/`。

---

## 12. OV 侧改动总表（全部为 upstream 候选，不出现 extension 的具体代码）

| 编号 | 模块 | 改动 | 来源 |
|---|---|---|---|
| O1 | core | `extension_abi.h`（公共 C 头）+ `public_headers.cmake`；`extension.hpp` 中新增 `OPENVINO_CREATE_RUNTIME_EXTENSIONS` | P1 |
| O2 | core | `so_extension.{hpp,cpp}`：8 步握手（P1 的 7 步 + pin）、`validate_runtime_extension_manifest`、旧入口回退、aliasing payload | P1 + v5 |
| O3 | common/util | `pin_shared_object()`（Linux/macOS/Windows） | v5 |
| O4 | inference | dev_api：`kernel_provider_extension.hpp`、`gpu_extension_api.hpp`；登记到 `openvino.cmake` 的 `dev_api_headers` | P1 + V4 |
| O5 | inference | `ICore::get_extensions_for_device` / `get_extensions_epoch`（带默认实现）；`CoreImpl`：自动发现、按句柄去重、epoch；`Core::Core()` 中调用发现；`add_extension` 的报错信息区分「找不到入口」和「握手失败」 | P1 |
| O6 | inference | 自动发现的安全加固（§6.3） | v5 |
| O7 | intel_gpu | `GpuExtensionRegistry`、懒绑定、透传、PRE/POST 阶段 + `PassConfig` 调整 | P1 + v5 |
| O8 | intel_gpu | `external_op` + `ExternalImpl` + `ExternalStageGenerator` + `ExternalImplementationManager` + ProgramBuilder 回退 + 每次刷新 host 读值 + 序列化 + dense 不变式（3 处 graph pass 特例） | V4 / v5.1 |
| O9 | cmake | `ENABLE_OV_RUNTIME_EXTENSION` + `add_subdirectory(extension)` | P1 |
| O10 | tools | benchmark_app 新增 `-dump_outputs <dir>`；打印 `LOADED_FROM_CACHE` | V4 |
| O11 | core | （可选）unsupported opset 报错时追加通用提示（§6.5） | v5 |
| O12 | inference | v5.1 **已完成**：dev API `ov::create_op`（`op_factory.hpp`）+ `CoreImpl::create_op` + 内部 AnyMap 属性读取器；`core.hpp` 增加一行 friend（§7.4） | P1 / v5.1 |
| O13 | inference / intel_gpu | v5.3：`ov::internal::enable_runtime_extension`（`internal_properties.hpp`）；GPU 的 `OV_CONFIG_RELEASE_OPTION`、`get_caching_properties()` 条目；`TransformationsPipeline` 的 PRE/POST 调用按该属性和 registry 是否有 pass 决定；删除 `GPU_RUNTIME_EXTENSIONS`；不改 blob 格式（X13） | v5.3 |
| B1–B4 | — | §3.2 | V4 |

**不改动**：`ov::Model`（P1 的 `Model::init()` 改造由 pin 取代）、`CommonOptimizations`、cldnn 的 graph/runtime/kernel_selector 核心。

---

## 13. 验收（D18）

### 13.1 数据

- mx 侧在 3 个模型的 infer 调用处 dump 输入和输出，格式为 `<dir>/<model>/<call>/{inputs,outputs}/<name>.bin` 加 `meta.json`。
- 使用最小分辨率配置。
- 有状态模型只比较第 0 次调用。

### 13.2 运行方式

```bash
# 自动发现：.so 位于 <ov_rel>/runtime/lib/intel64/openvino_extensions/，不加 -extensions
benchmark_app -m dit.xml -d GPU -hint latency -data_shape "$DS" -i "$IN" -niter 50
benchmark_app -m dit.xml -d GPU -data_shape "$DS" -i "$IN" -niter 1 -dump_outputs /tmp/o_ext   # 精度
benchmark_app ... -cache_dir /tmp/ovc -dump_outputs /tmp/o1 && benchmark_app ... -cache_dir /tmp/ovc -dump_outputs /tmp/o2   # cache
python3 src/extension/tools/flashvsr_io_compare.py --ref <dump>/dit/1/outputs --out /tmp/o_ext --thresholds ...
```

### 13.3 验收判据

| # | 判据 |
|---|---|
| AC1 | 3 个模型在**自动发现**模式与显式 `-extensions` 模式下都能完成 read、compile、infer；dit 的 chunk0 和稳态两种 shape 都成功 |
| AC2 | 执行图中 BSA/DBM 的 impl 为 `external`（CM） |
| AC3 | 单 chunk 延迟与 mx fork 的差距不超过 5% |
| AC4 | 精度：T0（有无 cache 的两次运行逐位相等）、T1（与 mx 相比 cosine ≥ 0.9999，max/mean abs 不超过 P0 标定值） |
| AC5 | cache：第二次运行 `LOADED_FROM_CACHE: YES`，输出满足 T0；修改 `content_hash` 后不会导入旧 cache |
| AC6 | release 兼容：在**模拟 release**（同一 commit，OFF 构建并安装）中放入 extension 的 .so，AC1–AC5 全部成立；R2 检查通过 |
| AC7 | 错误路径：没有 .so 时报 unsupported opset `ve1`；CPU 明确报不支持；设备不支持 CM 时给出明确原因；版本或工具链不匹配时握手报错 |

---

## 14. 测试矩阵

| 编号 | 内容 | 是否需要 GPU | 来源 |
|---|---|---|---|
| L0 | `check_purity`、`check_op_completeness`、内嵌 kernel 断言 | 否 | V4 |
| UT-1 | 握手矩阵：当前版本成功；N-1 兼容窗口（通过 validate 函数模拟）；N-2 和 N+1 被拒；ABI major/minor 不匹配；工具链不匹配；`struct_size` 过小；回退旧入口；重复加载幂等；`destroy_payload` 恰好调用 1 次 | 否 | P1 |
| UT-AUTO | 自动发现：环境变量目录、默认目录、禁用开关；坏库导致 fail-fast；权限不安全时拒绝加载（§6.3）；扫描目录时不回退旧入口 | 否 | P1 + v5 |
| UT-PUB | 🔴 你提出的 public op 测试：<br>① Core A 加载 extension，构造包含 `ExtScaleAdd`（`ve1`）的模型并 `serialize`；<br>② Core B 禁用发现，`read_model` 报错，信息包含 `ExtScaleAdd` 和 `ve1`；<br>③ Core C 通过自动发现 `read_model` 成功，GPU 推理结果与 reference 一致；<br>④ Core D 显式 `add_extension` 成功；<br>⑤ 旧 IR 中的 `"extension"` 别名能读取，重新保存后为 `ve1`；<br>⑥ v5.1：`create_op` 在没有 extension 时报错，有 extension（显式或自动发现）时成功，与 `read_model` 结果一致，非法属性报错（`RuntimeExtensionPublicOp.CreateOp*`） | ①–② 否；③④ 是 | v5 |
| UT-OP | v5.1：OV 侧 `CreateOpTest.*`（`ov_inference_functional_tests`，使用测试内定义的 op）：属性设置、缺省值、accessor 类型、未注册、跨 Core 不可见、不服务内置 opset、未知属性、类型错误、校验错误 | 否 | v5.1 |
| UT-PAD | v5.1：`ExtScaleAddGpu.ConvolutionPaddingAroundExtensionOp`、`ExtScaleAddGpu.DynamicSplitFeedsExtensionOp`（与 CPU 上的 Multiply+Add 参考图比较）；后者已做反向验证（去掉 crop 防护后输出静默出错） | 是 | v5.1 |
| UT-LIFE | 🔴 Model、单个节点、`CompiledModel` 的生命周期都长于 Core：先析构 Core，再执行 infer、析构 → 在 ASan 下无错误；多个 Core 先后创建和销毁 → pin 有效，`destroy_payload` 次数正确 | 部分需要 | v5 |
| L1 | type_prop、属性 round-trip、reference（与朴素实现对照）、RMS/RoPE 重复注册 | 否 | V4 |
| L1.5 | provider 纯逻辑：stage 选择、dispatch、buffer 尺寸 | 否 | V4 |
| UT-3 | GPU 端到端：ExtScaleAdd 的 FP32（显式精度）、FP16、动态 shape、`get_available_devices` 之后再 `add_extension`、query GPU 命中且 CPU fail-fast、`CompiledModelOutlivesCore` | 是 | P1 |
| UT-4 | pass 隔离：GPU 上发生融合，CPU 不受影响（v5.3：只在设置了 `ENABLE_RUNTIME_EXTENSION` 的 compile 中发生，`ExtScaleAddGpu.PluginPassIsOptInPerCompilation`）；`register_pass_config` 相关的两项（禁用生效、禁用不存在的 pass 打印 WARN）因该接口未实现而**不适用** | 是 | P1 + v5 |
| UT-4c | v5.3：属性开关。`ExtScaleAddGpu.PluginPassIsOptInPerCompilation`（同一个 Core、同一个纯 public 的 `Mul+Add` 模型：不设置属性走 public kernel，设置后融合为 `ExtScaleAdd`，两者结果都正确，CPU 不受影响）；`ModelCacheDependsOnEnableRuntimeExtension`（开启与否分别缓存，互不命中）；`ExtensionOpsDoNotNeedOptIn`（extension op 不需要属性，pass 不运行）；`EnableRuntimeExtensionWithoutExtensionIsNoOp`（没有加载 extension 时设置属性：按原样编译，结果正确；warning 由 `OPENVINO_WARN` 输出，只在启用了 OpenVINO 日志的构建里可见，不做断言）；`PairExtensionGpu.ModelCacheOfStandardModelIgnoresExtensionPassesWithoutOptIn`（注册了 pass 的 extension 不影响未开启属性的 cache）。CPU 逻辑测试：`FuseScaleAddPass.FusesMulAdd` | 是 | v5.3 |
| UT-4b | v5.2：`FuseScaleAddRelu`（POST 阶段）。CPU 逻辑测试（`FuseScaleAddReluPass.*`）：能融合并保留名字、`ExtScaleAdd` 有多个消费者时不融合、已是 `relu=true` 时不重复融合。GPU 端到端（v5.3：这些用例的 compile 配置都设置 `ENABLE_RUNTIME_EXTENSION`；`ExtScaleAddGpu.PostPassFusesRelu`、`PreAndPostPassesChain`、`ReluNotFusedWhenScaleAddIsShared`、`FusedReluDynamicShape`、`FusedReluFp16`、`FusedReluModelCacheRoundTrip`）：runtime 图只有 1 个 `external_op`、没有 `Activation`，结果与 CPU 参考一致，cache 往返保留 `relu`。public op（`RuntimeExtensionPublicOp.ReluAttributeRoundTrip`、`MissingReluAttributeDefaultsToFalse`）：IR 往返，缺省值为 false | 部分需要 | v5.2 |
| UT-5 | 符号卫生（只导出 1 个符号、NEEDED 白名单）；独立构建 | 否 | P1 |
| L2/L3 | BSA/DBM 单 op 与 reference 对比；RemoteTensor 写回；只改值；越界 slot；mini-dit | 是 | V4 |
| L4 / AC | §13 | 是 | V4 |

---

## 15. 执行计划（Phase 与 Gate）

> 通用规则：
> - 每个 Phase 都要贴出 Gate 的输出，并单独 commit。
> - O 类、B 类、`src/extension/` 的改动分属不同 commit。
> - 没有 GPU 的环境必须写明「未验证」。

| Phase | 内容 | Gate |
|---|---|---|
| **P0** 基线 | 构建 upstream 并安装；记录 dit 的预期失败；完成 mx dump；得到 fork 的性能和精度基准；实测 fork 的 cache 是否真的生效（`LOADED_FROM_CACHE`）；标定 T1；导出迁移源快照；**实测确认 SONAME 结论**（包括 pip 发行包的 libopenvino 命名） | 基准和阈值草稿已记录 |
| **P1** B 类修复 | B1、B2 各自带测试；B3、B4 只建分支 | 两个独立 commit，测试通过 |
| **P2** core：握手与 pin | O1、O2、O3；UT-1（使用 mock DSO） | UT-1 全部通过；现有 `OPENVINO_CREATE_EXTENSIONS` 的测试全部通过 |
| **P3** inference：发现与 ICore | O4、O5、O6；UT-AUTO | `ov_inference_unit_tests` 全部通过（不破坏任何 `ICore` mock） |
| **P4** extension 骨架 | O9；按 §9.2 搭建目录、双模式 CMake、`embed_kernels`、`version_script`、`AGENTS.md`、检查脚本、skill 草稿（§16.2） | ON/OFF 构建都通过；R1、R2 检查通过；独立构建通过；`nm` 只看到 1 个导出符号 |
| **P5** GPU 基础设施 | O7、O8（registry、external_op、ExternalImpl、序列化、pass 注入与调整） | 插件内用玩具 provider 测试：动态 shape、scalar、host 读值、只改值、多 stage（含按值跳过 stage）、cache 往返、provider 缺失时报错；原有 GPU 测试无回归（v5.1：mutated input 移到 P8） |
| **P6** M1：ExtScaleAdd | `ve1::ExtScaleAdd`（v5.2：含 `relu` 属性）+ 单 stage OCL provider + `FuseScaleAddPass`（PRE）+ `FuseScaleAddReluPass`（POST，v5.2）；UT-PUB、UT-LIFE、UT-3、UT-4、UT-5 | **覆盖 P1 方案的全部演示目标**；以上测试全部通过（GPU 部分在 GPU runner 上运行） |
| **P7** FlashVSR core | A1–A4、A9；L1（包含 `"extension"` 别名） | 用模拟 release 加自动发现能读取真实的 dit.xml；CPU 明确报不支持 |
| **P8** FlashVSR GPU | A5–A8；L1.5、L2、L3；v5.1：GPU SPI 就地写入的接口修订（BSA `write_to_cache`，含图保护），以及多 stage 按值跳过 stage 的回归测试（DBM） | 在 GPU runner 上通过且 skip==0 |
| **P9** 验收 | O10；§13 的 AC1–AC7；L4；B3/B4 的 A/B | 全部 AC 满足，结果贴在 PR 中 |
| **P10** 文档、CI、release 演练 | 完成 `docs/`；CI：CPU（阻断）、GPU（不阻断）、模拟 release（阻断）；skill 定稿；**release 维护演练**：以当前 commit 打一个假 release tag，按 §5.3/§5.4 走一遍「建分支 → 独立构建 → 一个 backport PR」 | 演练记录写入 `docs/release_maintenance.md` |
| **P11** ✅（v5.1 已完成） | O12：dev API `ov::create_op`（§7.4）；生命周期由 pin 保证，不需要节点守卫；黑盒测试改为只依赖 OV API | `CreateOpTest` 9/9、`ov_runtime_extension_tests` 41/41、`ov_runtime_extension_unit_tests` 5/5（PR #30，commit `f3e13c457e`、`a314e4f707`） |

---

## 16. AI 约束与 skill

### 16.1 `src/extension/AGENTS.md`（大纲）

1. 作用范围：本目录。本目录之外的改动属于 O 类或 B 类，必须单独 commit 并登记到 `upstream_ledger.md`。
2. 遵守 R1–R10；提交前运行 `tools/check_purity.py --all`。
3. 新增算子：按 `docs/add_new_op.md` 执行：
   1. 在 `ops.yaml` 中登记（type、ve、base、min_ov）；
   2. 规格文档；
   3. `common/`；
   4. op 类；
   5. reference；
   6. L1 测试与 UT-PUB；
   7. provider（geometry 纯函数、stage、kernel）；
   8. L1.5 与 L2；
   9. 运行 `check_op_completeness.py`。
4. 修改现有算子语义时，必须新增 `ve<N>`；transformation 只能写 plugin 侧的 pass。
5. GPU 部分只能使用 `openvino/runtime/extension/gpu_extension_api.hpp`；kernel 源码必须自包含，并使用 `KERNEL_NAME` 宏。
6. cache 安全：provider 只能基于 NodeView 工作；`content_hash` 由构建期生成，禁止手写。
7. 版本：master 上不写任何版本条件编译；release 相关工作交给 skill `ov-runtime-extension-release`。
8. 风格沿用 OV 规范；验证要求同 §14。

### 16.2 skill：`.agents/skills/ov-runtime-extension-release/SKILL.md`（大纲，回应 X3）

- **触发场景**：OV 发布新 release；需要把 extension 的修改或新算子提供给已发布的 OV；用户报告「extension 加载失败 / 版本不匹配 / 工具链不匹配」；有人提议启用 `COMPAT_PREV_*`。
- **内容**：
  1. **概念图**：二进制、源码、release 分支三者一一对应；SONAME 事实；`ve<N>` 与 OV 版本无关。
  2. **决策表**：一个改动能否 backport（只改 `src/extension/**` 且不依赖新的 O 类改动 → 可以）。
  3. **N+1 发布 checklist**（§5.4，原文）。
  4. **backport PR 操作步骤**：
     1. `git cherry-pick -x`；
     2. 需要适配时单独 commit，信息前缀 `[ext-backport-adapt]`；
     3. 针对官方 SDK 独立构建；
     4. 测试；
     5. 使用 PR 模板。
  5. **故障诊断**：握手各状态码的含义与处理方法；`dlopen` 因 SONAME 失败时的识别方法。
  6. **禁止事项**：在 master 上加版本宏；在没有 CI 证明的情况下启用兼容窗口；在 release 分支上修改 `src/extension/**` 之外的代码。
- **配套**：`.github/instructions/runtime-extension.instructions.md`（`applyTo: src/extension/**`），只有一行，指向 `AGENTS.md` 和本 skill。

---

## 17. 路线图（PoC 之后）

- CPU provider（§11）。
- 把与设备无关的数据描述上提为公共头。
- GenAI 接入：通过 dev API `ov::create_op` 构图（O12 已完成）；按需提供 header-only 的强类型 helper 或生成的 schema 头文件。
- 多 stage provider 的专门回归测试（按值跳过 stage，对应 review 4747786920），随 DraftBlockMask（P8）一起加入。
- v5.2：带 `internal_buffers` 的玩具 provider 测试（静态与动态 shape，配合 memory pool dump 验证）；断言 extension op 前后确有 `Reorder` 的混用测试（W4、W6）。
- 在所有设备上覆盖 dense 不变式 ①②（cldnn 层的玩具 provider 测试），对应 review 4747786916 的后续工作。
- FlashVSR IR 用 `ve1` 重新导出后，删除 `"extension"` 别名。
- 成熟的算子毕业到 upstream。
- Windows 上验证 pin 与工具链指纹。

---

## 18. 风险登记

| 风险 | 缓解措施 |
|---|---|
| O8（`external_op`）被 upstream 接受的周期较长 | 尽早单独提 PR，用玩具 provider 和 ExtScaleAdd 证明其通用价值；PoC 期间用模拟 release 验收 |
| 自动发现带来的代码执行风险 | §6.3 的加固；禁用开关；只加载新入口的库 |
| 一个坏的 extension 让所有 Core 构造失败 | 按 P1 的语义保留 fail-fast；在文档中写明禁用开关的用法；握手的报错信息包含路径 |
| pin 导致无法热卸载 | 声明为设计取舍；测试中通过多个 Core 验证没有状态泄漏（UT-LIFE） |
| release 分支的 backport 流程在 upstream 不被接受 | 方案 (b)：在 fork 中维护分支（§5.3） |
| 二进制兼容窗口被误用 | 默认为 0；skill 中列为禁止事项；需要 CI 证明与评审 |
| 与 upstream 同名的 `ve<N>` op 被误路由 | §3.3 的隔离约束和路由测试 |
| in-tree 开关为 ON 时影响 OV 自身的测试 | OV 的 CI 保持 OFF；需要时使用禁用开关 |
| Core 导入 cache 失败时静默回退 | AC5 断言 `LOADED_FROM_CACHE`，并有负向用例 |
| host 读值强制同步、`batch_compilation=false` 导致性能下降 | 用 AC3 衡量；将来可以加设备侧读值 |
| `rtext_sdpa_common` 私有副本与插件版本分叉 | 只复制用到的部分；在 `upstream_ledger.md` 中记录来源 commit |

---

## 19. 确认结果（2026-11-30）

| # | 结论 |
|---|---|
| 1 | release 分支采用 **(b)**：在 fork 中维护 `extension/releases/YYYY.M` |
| 2 | 采用进程级 pin |
| 3 | 采用自动发现的安全加固 |
| 4 | 保留 `register_pass_config` |
| 5 | `create_op` 放在 P11。**v5.1（2026-12-01）**：P11 提前完成，采用 dev API 方式（§7.4），不新增 `ov::Core` 公共方法 |
| 6 | extension 相关的 skill 和 instruction **只放在 `src/extension/` 下**（`src/extension/.agents/skills/ov-runtime-extension-release/SKILL.md`、`src/extension/AGENTS.md`）。R1 的例外清单缩小为：`cmake/features.cmake`、`src/CMakeLists.txt` |
| 7 | **v5.3**（2026-12-03）：extension 的 GPU pass 按次 compile 显式开启（`ov::internal::enable_runtime_extension`，布尔，默认 false），so 仍默认加载。属性名 `ENABLE_RUNTIME_EXTENSION`，放在 `ov::internal` 以便 CPU 复用；未找到可复用的现有属性。开启但没有 pass 时用 `OPENVINO_WARN` 打印 warning，不报错。不改 GPU blob 格式、不升 `runtime_requirements_version`（X13） |

### 原待确认项（已关闭）

1. **0.1.2 / §5.3**：N-1 支持采用「release 分支快照 + backport PR」，不采用 P1 的 `OV_EXT_SDK_AT_LEAST` 单源码方案；分支放在 (a) upstream 的 release 分支，还是 (b) fork（PoC 建议 (b)）。
2. **0.1.3 / §6.4**：用进程级 pin 替代 P1 的节点守卫和 `Model::init()` 改造。
3. **§6.3**：自动发现的安全加固（权限检查；扫描目录时不回退旧入口）。
4. **⑤ / §10**：在 P1 的 pass 注册之外，保留 `register_pass_config`（禁用或启用 plugin 已有的 pass）。
5. **P11**：`Core::create_op` 是否进入 Phase 1。
6. **R1 例外清单**：`features.cmake`、`src/CMakeLists.txt`、instructions 文件、skill 目录。

## 附录：来源对照

| 主题 | V4 r3 | P1 | v5 |
|---|---|---|---|
| GPU 接口 | 回调式多 stage provider（S2） | `GpuKernelDesc` → `custom_gpu_primitive` | V4 的内容 + P1 的 binder/registry 骨架 |
| 版本 | 严格同版本，不做握手 | C ABI 握手 + N-1 窗口 + 回退 | 全部握手；N-1 = 同源多靶 + release 分支；窗口默认为 0 |
| 生命周期 | compiled model 持有 `SOExtension` | 节点守卫 + `Model::init()` + 成员顺序 | 进程级 pin |
| 发现 | 不做 | 自动发现 | 自动发现 + 加固 |
| CMake | `OPENVINO_EXTRA_MODULES` | 开关 + `add_subdirectory` | P1 |
| 目录与命名 | `src/runtime_extension`、`ov::runtime_ext::op::ve<N>` | `src/extension`、`ov::op::extension`、`"extension"` | `src/extension`、`ov::op::extension::ve<N>`、`"ve<N>"` |
| pass | `PluginPassExtension`（注入 + configure） | `IGpuPassRegistry`（PRE/POST） | P1 + `register_pass_config` |
| 构建 | 只支持 in-tree | 双模式 | 双模式 |
| 验收 | FlashVSR + cache | ExtScaleAdd，不含 cache | FlashVSR + cache，ExtScaleAdd 作为 M1 |
| `create_op` | 不做 | 公共 API | v5.1：dev API `ov::create_op`（已完成） |
