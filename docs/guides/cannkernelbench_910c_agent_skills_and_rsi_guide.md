# CANNKernelBench 在 Ascend 910C 上的算子生成 Skills 与 RSI 自动化落地指南

> 核验日期：2026-12-29（Asia/Shanghai）
> 目标仓库：[jianzhnie/CANNKernelBench](https://github.com/jianzhnie/CANNKernelBench)  
> 目标平台：Ascend 910C / A3  以及 CANN 9.x 运行环境  
> 参考项目：[ForgeKernel](https://github.com/OpenBMB/ForgeKernel)、[Kernel Design Agents](https://github.com/NVlabs/kda)、[CANNBot](https://gitcode.com/cann/cannbot)

本文回答一个工程问题：**哪些现有 Skills、工作流和经验可以直接复用到 CANNKernelBench，哪些部分需要改造成 910C 版本，以及如何把它们串成可运行的 RSI 闭环。**

---

## 1. 先给结论

### 1.1 推荐采用的组合

| 能力层 | 首选来源 | 在 CANNKernelBench 中的用途 | 复用方式 |
|---|---|---|---|
| 任务契约 | CANNKernelBench + KDA task contract | 固定函数签名、shape、dtype、属性、Golden、公开和隐藏测例 | 直接复用仓库已有 `tasks` |
| 任务审查 | KDA `task-contract-review` | 在实现前检查 workload 覆盖、入口 wiring、baseline fidelity 和门禁准备度 | 本地化为 `task-contract-review`，在 `candidate_implementation` 前强制运行 |
| Ascend C 环境和 API | CANNBot `ascendc-env-check`、`ascendc-docs-search`、`ascendc-api-best-practices` | 检测 910C、CANN、编译器、API 和版本限制 | 环境使用 `environment-ascendc-910c`，文档检索使用 `ascendc-docs-search`，API 计划由 `ascendc-api-best-practices` 门禁校验 |
| 算子设计 | CANNBot `ascendc-ops-architect`、`ascendc-tiling-design`、`ascendc-simt-tiling-design` | 生成 Host Tiling、Device Kernel、数据布局和流水方案 | 本地化为 `design-ascend-910c`，输出适配 CANNKernelBench 的设计文档 |
| 精度验证 | CANNBot `ascendc-st-design`、`ascendc-whitebox-design`、`ascendc-precision-debug`、`ops-precision-standard` | 生成边界用例、白盒用例、误差阈值和失败诊断 | 本地化为 `precision-gate`，接入 `golden.py` 和本项目验证脚本 |
| 性能优化 | CANNBot `ops-perf-optimize`、`ops-profiling`、`ascendc-performance-best-practices` | 基线采集、瓶颈分析、逐用例调优和回归 | 本地化为 `performance-profile-ascend`，使用 `ops-profiling-ascend.md`、设备锁和项目 benchmark |
| 自演进搜索 | ForgeKernel 的 reference promotion、milestone、hardware KB、lever pricing | 保存候选、分阶段改动、晋级新基线和沉淀硬件经验 | 本地化为 `candidate-lifecycle`，Profiler 改成 Ascend 工具链 |
| Agent 编排 | KDA 的 task contract、isolated judge、Ralph Loop、Flame Chase | 并行候选、隔离评测、失败回滚、工作流比较 | 本地化为任务契约、候选演进和总编排 Skills，Judge 使用 CANNKernelBench 门禁 |
| 评测交付 | CANNKernelBench `tools/benchmarks`、`tools/rsi`、`tools/packaging` | CPU 对拍、NPU benchmark、后端矩阵、HAP 估算、ZIP 校验 | 直接复用现有脚本 |
| 经验沉淀 | CANNBot Knowledge、Sentry | 保存 API 结论、Profile 证据、失败原因和可复用策略 | 以知识卡和 run 记录形式接入 |

该组合已经本地化并配置在 [`config/agent_workflow.yaml`](../../config/agent_workflow.yaml)。总编排入口是
[`workflow-orchestration`](../../.agents/skills/workflow-orchestration/SKILL.md)，各专项 Skill 位于同级 `.agents/skills/` 目录。
910C 硬件身份统一由 [`config/hardware_910c.yaml`](../../config/hardware_910c.yaml) 提供，
环境、契约、Profile 和候选门禁脚本位于 Skill 的 `scripts/` 目录。

### 1.2 不建议直接复制的部分

- ForgeKernel 的 `ncu-trace`、`sass`、`stall`、`timeline` 是 NVIDIA CUDA、SASS 和 Nsight Compute 专用能力，不能直接运行在 910C 上。
- KDA 的 `sm90-hardware`、`sm100-hardware` 和 CUDA Graph Judge 是 NVIDIA 专用实现，可以借鉴结构，不能作为 910C 的硬件知识。
- CANNBot-DSL 当前公开样例中有部分面向 Ascend 950PR / 950DT 的配置。样例能安装并不代表能在 910C 上编译和运行。
- `ops-direct-invoke-flash` 的公开迁移说明中，目标为 Ascend950 / `dav-3510` 时会默认生成 `AscendC::Reg` 路径。910C 使用时必须显式覆盖 SoC 和编译目标。

---

## 2. CANNKernelBench 当前状态与关键风险

当前核验到的 `main` 提交为 `9be358d`，提交日期为 2026-12-28。以后以 `git rev-parse HEAD` 重新核对，不要把该哈希当作永久版本号。

### 2.1 当前仓库定位

CANNKernelBench 已经具备一个适合 Agent 运行的骨架。它以 `tasks` 的四份文件作为任务契约，以 `kernel` 作为提交包，以 `tools` 目录提供验证、benchmark、RSI 和打包工具。

```mermaid
flowchart TD
    A[tasks 契约] --> B[kernel 后端实现]
    B --> C[CPU Golden 对拍]
    C --> D[910C NPU 编译与性能]
    D --> E[ZIP 打包和平台提交]
    E --> F[结果回写与候选晋级]
```

### 2.2 目录结构

```text
CANNKernelBench/
├── tasks/                    # 60 个平台对齐任务
│   ├── level1/ … level5/              # desc.md / proto.yaml / cases.yaml / golden.py
├── kernel/                        # 提交实现包
│   ├── ascendc/                       # Ascend C 目标后端
│   ├── tilelang/                      # TileLang 后端
│   ├── triton/                        # Triton-Ascend 后端
│   ├── torch/                         # 独立 PyTorch 参考实现
│   ├── torch_npu/                     # torch_npu bring-up 适配
│   ├── _operator_catalog.py           # 算子目录和导出
│   └── _reference_adapter.py          # 参考适配层
├── tools/
│   ├── benchmarks/                    # CPU/NPU 对拍、同步计时、后端矩阵
│   ├── packaging/                     # wheel 和提交 ZIP
│   └── rsi/                           # campaign、候选评估和本地评分
├── docs/
│   ├── guides/                        # 全流程、提交、CLI、MCP、CANNBot
│   ├── platform/                      # 平台校验与榜单规则
│   ├── planning/                      # RSI 计划和执行目标
│   └── reports/                       # 覆盖、精度、基线和迭代证据
├── tests/                             # 导出、适配、平台和 benchmark 测试
├── config/execution_goal.yaml         # 60 算子、等级和分数目标
├── build.sh                           # 构建唯一 wheel
├── setup.py
├── pyproject.toml
└── docker_env.md                      # 环境清单
```

### 2.3 60 个算子和五级任务

| 等级 | 数量 | 代表算子 | Agent 难点 |
|---|---:|---|---|
| Level 1 | 2 | `exp`、`swi_glu` | 向量化、特殊值、激活函数和基础融合 |
| Level 2 | 13 | `rms_norm`、`softmax`、`gather`、`scatter`、`dynamic_quant` | 归约、索引、边界和 dtype 处理 |
| Level 3 | 27 | `grouped_matmul`、`quant_matmul`、`conv_2d`、`top_k`、`nms` | Cube/Vector 协同、量化、长 K、尾块和索引访存 |
| Level 4 | 13 | `gqa`、`mla`、`selective_scan`、`lstm`、`linear_cross_entropy` | 融合、长序列、状态更新和多阶段流水 |
| Level 5 | 5 | `compressed_sparse_attention_core`、`kimi_delta_attention`、`tensor_program_vm` | 稀疏索引、递归依赖、chunk 调度和复杂状态布局 |

### 2.4 必须在 910C 开始前修正的口径问题

| 位置 | 当前内容 | 风险 | 建议 |
|---|---|---|---|
| `README.md` | 使用 `Ascend 910 / AArch64` 的通用标签 | 无法确认是否为 910C 运行证据 | 增加 `Ascend 910C / A3` 的明确环境项 |
| `docker_env.md` | 硬件写成 `Ascend910 / AArch64` | 910B、910C 和其他型号可能被混用 | 记录真实设备型号、CANN 版本、驱动和固件组合 |
| `tools/rsi/create_exp_campaign.py` | 从 `config/hardware_910c.yaml` 读取 `soc` 和 `target_hardware` | 硬件标签由配置统一管理 | 修改硬件时同步更新配置，并重新运行环境检查 |
| CANNBench 提交参数 | 文档使用 `910c` | 这是平台标签，需要与本地 campaign 一致 | 所有 run 记录保存 `target_hardware=910c` |
| Profile 结果 | 可能只记录设备编号 | 不足以复现硬件差异 | 同时保存 SoC、CANN、驱动、固件、频率和工具版本 |

仓库已经提供统一的硬件描述文件，关键字段如下。

```yaml
# config/hardware_910c.yaml（实际字段名，关键字段节选）
schema_version: 1
name: ascend910c_a3
soc: Ascend910C
target_hardware: 910c
architecture: A3
cann_version: 9.2.5
python_version: "3.13"
torch_version: "2.14"
torch_npu_version: "2.14"
triton_version: "auto"
triton_ascend_version: "optional"
runtime:
  ascend_home_env: ASCEND_HOME_PATH
  compiler: bisheng
  required_commands: [npu-smi, msprof]
profiling:
  tools: [msprof, npu-compute, npu-objdump]
```

每次 campaign、Profile、平台 Job 和报告都引用同一份硬件描述。这样可以避免把 910B4、910C、950PR 的结果放在同一张趋势图里。

---

## 3. CANNBot 中可以直接使用的 Skills

官方 Skills 仓的 `ops/` 目录当前公开了 Ascend C、PyPTO、TileLang、Triton、CATLASS、Runtime 和 profiling 相关能力。下面筛选出对 CANNKernelBench 最有价值的一组。

### 3.1 环境、文档和硬件识别

| Skill | 作用 | CANNKernelBench 接入点 | 910C 注意事项 |
|---|---|---|---|
| `cann-env-setup` | 初始化 CANN 环境 | `docker_env.md`、Agent 启动脚本 | 固定 CANN 版本和 toolkit 路径 |
| `ascendc-env-check` | 检查 NPU 设备和 CANN 环境 | RSI 启动前置检查 | 必须检查设备实际型号，不接受只检查 `npu:0` |
| `npu-arch` | 设备架构和型号知识 | Tiling、BlockDim、API 选择 | 以设备查询结果为准，不把 950 经验直接套到 910C |
| `ascendc-docs-search` | API 文档索引和搜索 | 设计阶段查询 API、参数限制和示例 | 使用 `find_api_docs.py` 本地检索，在线查询需要人工批准 |
| `ascendc-api-best-practices` | Ascend C API 使用规范 | 代码生成前的 API 约束 | 记录 CANN 版本和 API 可用性 |
| `ops-spec-gen` | 算子规格生成 | 从 `proto.yaml` 和 `desc.md` 生成设计输入 | 生成结果必须回写到任务目录或 run 目录 |

### 3.2 设计、Tiling 和实现

| Skill | 作用 | 推荐用于 |
|---|---|---|
| `ascendc-ops-architect` | 需求分析和算子方案设计 | 所有 Level 3–5 算子 |
| `ascendc-tiling-design` | 多核切分、Buffer 规划和 Tiling | Level 1–4 常规算子 |
| `ascendc-simt-tiling-design` | SIMT 与向量类 Tiling | Elementwise、Reduce、Index、复杂控制流 |
| `ascendc-simt-best-practices` | SIMT 编程经验 | `top_k`、`nms`、索引和不规则访问 |
| `ascendc-tensor-api-best-practice` | Tensor API、Layout、Copy/MMAD 和生命周期 | 910C 只采用经 devkit 核验的部分，参考 `backend-ascendc-910c/references/ascendc-tensor-api.md` |
| `catlass-op-design` | CATLASS 算子设计 | Cube 主导的 Matmul、Attention 和 GMM |
| `catlass-op-interface` | CATLASS 接口封装 | 需要生产级调用路径的矩阵算子 |
| `cannbot-dsl-op-design` | CANNBot-DSL 设计 | 复杂融合、数据搬运和流水表达 |
| `pypto-op-design` | PyPTO 方案设计 | 需要更高层编排和自动下降的复杂算子 |
| `triton-op-designer` | Triton-Ascend 设计 | L1/L2 和快速验证路径 |
| `triton-op-coding` | Triton kernel 生成 | Elementwise、Reduce、部分 Fusion |

### 3.3 测试、精度和代码审查

| Skill | 作用 | 对应 CANNKernelBench 工具 |
|---|---|---|
| `ascendc-st-design` | 系统测试用例设计 | `tasks/*/cases.yaml`、隐藏用例 |
| `ascendc-whitebox-design` | 白盒测试和内部状态覆盖 | CANNBench 公开用例之外的回归测试 |
| `ops-precision-standard` | dtype 相关 atol/rtol 标准 | `validate_all_cpu.py`、`validate_npu.py` |
| `ascendc-precision-debug` | 精度问题定位 | Golden 对拍失败、dtype 和归约误差 |
| `ascendc-code-review` | Host、Device、接口和资源审查 | 独立 Skill 持有唯一规则摘要和静态审查脚本，后端 Skill 只消费审查结果 |
| `ascendc-ut-develop` | 单元测试和覆盖率 | `tests/` 和算子级回归 |
| `ascendc-sync-audit` | 同步和读写依赖审查 | Buffer、Pipe、Event、跨核协同 |
| `ascendc-runtime-debug` | Runtime 错误和挂起诊断 | 编译通过但运行失败的候选 |
| `ascendc-crash-debug` | AI Core crash 诊断 | `msaicerr`、dump 和异常定位 |

### 3.4 Profiling 和性能分析

| Skill | 作用 | 910C 适配 |
|---|---|---|
| `ops-profiling` | NPU 指标采集、CSV 解读和瓶颈定位 | 本地化为 `performance-profile-ascend/references/ops-profiling-ascend.md`，固定设备锁和 910C 证据格式 |
| `ascendc-performance-best-practices` | 算子性能最佳实践 | 直接使用，复核指标是否支持 910C |
| `ops-theoretical-performance-estimation` | 理论带宽、计算量和上限估算 | 直接使用，替换 910C 参数 |
| `torch-ops-profiler` | PyTorch / torch_npu 路径分析 | baseline 与自定义算子比较 |
| `tilelang-op-profiling` | TileLang 算子分析 | TileLang-Ascend 后端 |
| `triton-mfu-analyzer` | Triton 计算利用率分析 | 仅在 Triton-Ascend 路径可用时采用 |
| `ops-mssanitizer` | 内存和访问问题检查 | 用于发现非法访存、未初始化和越界 |
| `ascendc-runtime-debug` | 编译、运行和异常诊断 | 处理 `compile_rc_1`、ACL、Kernel hang 等问题 |

### 3.5 RSI 和经验演进

CANNBot 当前社区插件列表中可以看到以下与 RSI 直接相关的入口。

| 插件或方向 | 适合做什么 | 状态判断 |
|---|---|---|
| `ops-perf-optimize` | 基线、瓶颈分析、修改、精度和性能回归 | 官方工作流，优先使用 |
| `kernel-target-driven-rsi` | 以 CostModel 依次探索数学图、数据流和切分方案，并用 CANNBench 验证 | 社区插件，适合实验性自动搜索 |
| `ascendc-ops-perf-evolution` | 多轮并行性能进化，包含 Orchestrator 和专用子 Agent | 社区插件，适合候选演进，需审计脚本权限 |
| `autoresearch` | baseline、plan、edit、eval、keep/discard 状态机 | 可借鉴 RSI 状态机，接入前检查平台适配 |
| `ascend-mega-kernel-orchestrator` | 融合算子、流水图、真机计时和独立验收 | 适合 Level 4–5，需验证 910C 支持 |

社区插件应固定 commit、记录来源和安装包哈希。不要把社区插件当前的名字当作 CANNBot 官方稳定接口。

---

## 4. ForgeKernel 的经验如何迁移到 CANNKernelBench

ForgeKernel 的价值主要是搜索闭环和证据结构。它的 CUDA 工具不能直接用于 910C，但以下设计可以直接迁移。

### 4.1 任务契约

ForgeKernel 的任务至少描述语言、目标架构、参考实现、shape、目标比值和验证入口。CANNKernelBench 已有更强的平台契约，因此可以建立一层映射。

| ForgeKernel | CANNKernelBench |
|---|---|
| `task.toml` | `tasks/<level>/<op>/proto.yaml` 和 `desc.md` |
| `shapes.json` | `cases.yaml` |
| `reference/` | `golden.py`、baseline adapter |
| `[target] ratio/ms` | `config/execution_goal.yaml`、HAP 目标和 per-case target |
| `forge run` | `tools/rsi` + `tools/benchmarks` + CANNBot workflow |
| `.artifacts/<op>_<id>` | `.artifacts/rsi/<operator>/<campaign>/<candidate>` |

建议给每个算子生成统一的 `task_card.yaml`，由 Agent 自动生成，不取代官方契约。

```yaml
operator: rms_norm
level: level2
signature: "rms_norm(x, gamma, epsilon) -> y"
target_hardware: 910c
language: ascendc
reference:
  module: tasks/level2/rms_norm/golden.py
  entry: rms_norm
validation:
  cpu_command: "python3 -m tools.benchmarks.validate_all_cpu --levels level2"
  npu_command: "python3 -m tools.benchmarks.validate_npu --levels level2"
  package_command: "./build.sh"
promotion:
  require_compile_pass: true
  require_runtime_pass: true
  require_precision_pass: true
  require_variance_aware_speedup: true
```

### 4.2 Architecture-first milestone

ForgeKernel 不让 Coding Agent 一开始就随意修改代码，而是先让 Architecture Agent 输出决策序列。910C 版本应把每个决策绑定到真实证据。

```mermaid
flowchart TD
    A[任务契约] --> B[硬件与 API 约束]
    B --> C[数据布局和切分方案]
    C --> D[Host Tiling 与 Device Kernel]
    D --> E[精度和性能证据]
    E --> F[下一条决策或回滚]
```

一个 910C milestone 可以包含以下决策行。

| 决策行 | 示例 | 必须绑定的证据 |
|---|---|---|
| 数据布局 | 行主序、转置缓存、KV 分块 | stride、搬运次数、尾块处理 |
| BlockDim | 1D Vector、AIC/AIV 配比 | 核间负载、执行时间、资源占用 |
| UB 分块 | `tile_m`、`tile_n`、`tile_k` | UB 使用量、MTE 传输、尾块 |
| Pipe | MTE2→Compute→MTE3 | Pipe 重叠、空转、同步等待 |
| Cube/Vector | Cube 主计算，Vector 融合后处理 | Cube/Vector 利用率、融合收益 |
| 精度路径 | FP32 累加、BF16/FP16 输出 | per-output 误差和边界用例 |

### 4.3 Reference Promotion

当候选在完整公开用例、隐藏用例和重复计时中稳定优于参考实现时，才把候选封存为下一轮 baseline。这个思想特别适合 CANNKernelBench 的 Level 3–5。

```mermaid
flowchart TD
    A[候选生成] --> B[编译门禁]
    B --> C[公开与隐藏精度]
    C --> D[重复 NPU 计时]
    D --> E{稳定优于参考?}
    E -->|否| F[保留失败证据并回滚]
    E -->|是| G[封存为 reference]
    G --> A
```

晋级条件建议包括：

- 所有必测 case 编译成功。
- 公开和隐藏精度全部通过。
- 至少 3 个独立重复批次的几何平均收益超过噪声阈值。
- 没有单个关键 workload 明显回退。
- wheel、ZIP 和安装后导入检查通过。
- 记录候选 commit、环境指纹和 Profile 摘要。

### 4.4 Hardware Knowledge Base

ForgeKernel 的硬件知识库只应保存与算子无关的机制。910C 版本可使用如下卡片结构。

```yaml
id: 910c-ub-double-buffer-vector
soc: Ascend910C
cann: <from config/hardware_910c.yaml>
operator_family: elementwise_reduce
preconditions:
  dtype: [float16, bfloat16]
  shape: "last_dim >= 2048"
observation:
  bottleneck: MTE2_to_UB
  evidence: profile/exp_910c_case12.json
recipe:
  - enable_double_buffer
  - align_ub_tile_to_32_bytes
  - keep_tail_in_separate_path
result:
  median_speedup: 1.18
  repetitions: 5
  precision_pass: true
failure_boundary:
  - shape: "last_dim < 256"
    reason: "launch and synchronization overhead dominates"
source:
  commit: "<candidate-commit>"
  report: "<report-path>"
```

知识卡必须包含适用条件和失效边界。只记录“某个 shape 加速了多少”无法帮助其他算子复用。

### 4.5 Lever Pricing

ForgeKernel 的 `lever-pricing` 会测试单个优化杆、去掉优化杆以及完整组合。910C 版本可把优化杆替换为：

- UB double buffer
- MTE2 / MTE3 搬运并行
- Vector/Cube 融合
- BlockDim
- Tile shape
- workspace 复用
- Host Tiling 分支
- dtype 累加路径

每次只改变一个因素，并记录编译、精度、median、p10、p90、标准差和 Profile 指标。这样可以知道某个改动是否真的解决了瓶颈。

---

## 5. KDA 的经验如何迁移到 CANNKernelBench

### 5.1 Task Contract

KDA 的每个任务固定 operator、workload、baseline、accuracy target、validation command 和 promotion criteria。CANNKernelBench 的 `desc.md`、`proto.yaml`、`cases.yaml`、`golden.py` 已经具备这个基础，可以补齐以下字段。

```text
任务名
目标后端
目标硬件
允许修改的路径
禁止修改的路径
公开用例
隐藏用例
正确性命令
性能命令
打包命令
晋级门槛
回滚策略
```

### 5.2 五阶段 Judge

KDA 的 Judge 先静态检查，再 smoke、公开压力、隐藏 holdout，最后隔离计时。CANNKernelBench 可以映射为以下门禁。

```mermaid
flowchart TD
    A[静态和导出检查] --> B[小规模 smoke]
    B --> C[公开全量对拍]
    C --> D[隐藏或白盒用例]
    D --> E[同步 NPU 计时]
    E --> F[封存、回滚或提交]
```

| KDA 阶段 | CANNKernelBench 实现 |
|---|---|
| Static check | `pytest tests`、包导出检查、ZIP 结构校验 |
| Smoke | 单个 `cases.yaml` case、Level 1 小规模用例 |
| Public tests | `validate_all_cpu.py`、`validate_npu.py` |
| Private holdout | 平台隐藏用例、`ascendc-whitebox-design` 生成的本地隐藏 case |
| Isolated timing | `benchmark_all.py`、`benchmark_backends.py`，固定 NPU 同步和 warmup |
| Score | `score_cannbench_local.py` 和平台 Job |

### 5.3 Hidden Holdout 和 rebind

很多错误只在输入变化后出现，例如：

- 把第一次输入结果缓存下来。
- 尾块没有重新计算。
- 量化 scale 没有随输入更新。
- 状态型算子没有正确处理非零初始状态。
- Top-K 在并列值时返回重复索引。

建议在本地 Judge 中加入输入重绑定检查。

```python
# 伪代码
candidate_output_1 = candidate(input_a)
candidate_output_2 = candidate(input_b)
assert not tensors_equal(candidate_output_1, candidate_output_2)
assert_close(candidate_output_1, golden(input_a))
assert_close(candidate_output_2, golden(input_b))
```

### 5.4 Ralph Loop 和 Flame Chase

KDA 的工作流可以在 CANNKernelBench 上实现为：

- `ralph_loop` 负责每轮从零读取证据、修改候选并验证。
- `continue_loop` 用于同一个算子的连续调优。
- `flame_chase` 让两个 Agent 在独立 worktree 中沿不同方向搜索，再由 Judge 选择。
- `goal` 用于一次性完成契约、实现、验证和打包。

必须让每个候选在独立工作目录中运行。候选失败时只丢弃 worktree，不覆盖上一轮 winner。

---

## 6. 910C 版本的 Profiler 设计

### 6.1 把 NVIDIA 证据替换成 Ascend 证据

| NVIDIA 方案 | 910C 替代方案 | 重点输出 |
|---|---|---|
| Nsight Compute | `msprof`、`npu-compute` 或环境中可用的 CANN Profile 工具 | kernel 时间、流水、带宽、计算利用率和资源占用 |
| SASS census | `npu-objdump`、编译产物分析和 AscendC 编译日志 | device ELF、指令、寄存器、Kernel 元数据 |
| PC sampling stall ledger | CANN Profile 指标、流水报告和事件记录 | MTE、Vector、Cube、同步和空转瓶颈 |
| CUDA timeline | `msprof` 时间线、设备事件和 host-device 轨迹 | launch、同步、搬运和计算重叠 |
| `sm90-hardware` | `npu-arch`、910C 硬件卡片和本地 measured references | 910C 约束和经验边界 |
| `ncu-report-skill` | CANNBot `ops-profiling` + CANN 版本化分析脚本 | 可追溯 Profile 报告 |

### 6.2 910C Profile 报告最小字段

```yaml
run_id: 20261228-rmsnorm-003
operator: rms_norm
case_id: 17
soc: Ascend910C
target_hardware: 910c
cann: <from config/hardware_910c.yaml>
firmware: <value>
driver: <value>
commit: <git-sha>
precision_pass: true
compile_pass: true
runtime_pass: true
timing:
  warmup: 20
  iterations: 100
  median_us: 0.0
  p10_us: 0.0
  p90_us: 0.0
  std_us: 0.0
profile:
  mte2_utilization: null
  mte3_utilization: null
  vector_utilization: null
  cube_utilization: null
  ub_usage_bytes: null
  block_dim: null
  synchronization_wait: null
bottleneck: <mte2|mte3|vector|cube|sync|launch|unknown>
evidence_files: []
performance_ladder:
  theoretical:
    latency_us: 1.0
    basis: <measured compulsory-work floor and 910C ceiling>
    evidence_files: [<path>]
  reachable:
    latency_us: 2.0
    basis: <unavoidable measured structural costs>
    unavoidable_costs: [<cost>]
    evidence_files: [<path>]
  current:
    latency_us: 3.0
    basis: <stable synchronized candidate timing>
    candidate: <candidate-id>
    evidence_files: [<path>]
  gap:
    current_minus_reachable_us: 1.0
    attribution: [<measured cause>]
  stop:
    status: <open|closed_by_evidence|decision|noise_floor>
    reason: <next measurement or evidence-based decision>
```

未知指标必须写成 `null`，不能用 0 代替。0 表示测量结果为零，`null` 表示没有采集到证据。严格 Profile 还要提供理论上限、可达上限和当前性能，并记录剩余差距的归因。

### 6.3 Profile 驱动的决策规则

| 现象 | 优先检查 | 下一步 |
|---|---|---|
| MTE2 占比高、Vector 低 | GM→UB 搬运、Tile shape、对齐 | 增加搬运合并或调整 tile |
| MTE3 占比高 | 输出写回、融合边界、workspace | 融合写回、延迟写回或复用 workspace |
| Cube 低、Vector 高 | Matmul tile、Cube 输入布局 | 重新设计 Cube tile 和布局 |
| Vector 低、同步等待高 | Pipe、Event、BlockDim | 减少同步、重排阶段或改变分块 |
| 小 shape 所有 kernel 时间接近 | Launch 和 Host Tiling | 合并调用、缓存 Tiling、减少分支 |
| 长序列 UB 使用过高 | Chunk、状态布局、双缓冲 | 分块、流式复用、减少临时张量 |

---

## 7. 推荐的 CANNKernelBench Agent Skill 栈

项目只加载 `.agents/skills/` 下的本地化 Skill。原始 CANNBot 内容若需要追溯，保留在被忽略的
`.agents/skills/third_party/` 来源目录，不进入工作流注册表。工作流注册表按控制面、硬件与设计、后端实现、精度性能与证据四层组织，避免同一规则在多个后端目录重复维护。

```text
CANNKernelBench/
├── .agents/skills/
│   ├── workflow-orchestration/       # 阶段路由和门禁顺序
│   ├── task-contract-review/         # 契约冻结和独立 judge
│   ├── environment-ascend-910c/      # 环境探测
│   ├── npu-arch/                     # SoC、DAV 和编译目标映射
│   ├── ascendc-docs-search/          # 本地 API 文档检索
│   ├── ascendc-api-best-practices/   # API 计划和 910C API 规则
│   ├── ascendc-code-review/          # 静态代码审查和审查脚本
│   ├── design-ascend-910c/           # Tiling、布局和流水设计
│   ├── backend-*-910c/               # Ascend C、Triton、TileLang 后端
│   ├── precision-gate/               # CPU/NPU 精度门禁
│   ├── performance-profile-ascend/   # benchmark 和 msprof
│   ├── performance-acceptance/       # 逐用例性能验收
│   ├── profile-evidence/             # Profile 证据绑定
│   ├── execution-identity/           # source 到 runtime 的身份链
│   └── candidate-lifecycle/          # trial、晋升、交付和知识卡
├── .cannbot/                         # CANNBot 安装器生成的项目资产
├── .artifacts/rsi/                   # 忽略目录，保存候选和证据
└── tasks/                   # 唯一任务契约
```

四个职责层的边界如下。

| 层 | 负责内容 | 不负责内容 |
| --- | --- | --- |
| 控制面 | 工作流、契约、候选状态、晋升、归档和知识卡 | 后端 Kernel 代码和设备采集 |
| 硬件与设计 | 环境、架构、API 文档、Tiling、代码审查和运行时诊断 | trial 状态和最终性能结论 |
| 后端实现 | Ascend C、Triton-Ascend、TileLang-Ascend 的实现与编译运行 | 契约修改、精度判定和平台上传 |
| 精度性能与证据 | 正确性、benchmark、Profile、执行身份和性能验收 | 候选源码修改和任务契约修改 |

### 7.1 Skill 的职责

| 项目专属入口 | 输入 | 输出 |
|---|---|---|
| `task-contract-review` | `tasks/<level>/<op>`、task card | 契约冻结、workload、入口、baseline 和独立 judge 审查 |
| `design-ascend-910c` | `desc.md`、`proto.yaml`、Profile | backend 路线、Tiling、数据布局和 Host/Device 设计 |
| `backend-ascendc-910c` | Ascend C 候选 | 编译、运行和原生 Ascend C 证据 |
| `backend-triton-910c` | Triton 候选 | AST、launch 和 Triton-Ascend 证据 |
| `backend-tilelang-910c` | TileLang 候选 | schedule、编译和 smoke 证据 |
| `precision-gate` | 候选实现和 Golden | 逐 case 精度报告、失败分类 |
| `performance-profile-ascend` | 编译后的候选和 benchmark case | 910C Profile 摘要和瓶颈判断 |
| `candidate-lifecycle` | baseline、candidate、campaign 和晋升后的 run 证据 | keep / discard / rollback / promote、wheel、ZIP、结构校验和知识卡 |

### 7.2 推荐的 Skill 执行顺序

```mermaid
flowchart TD
    A[environment-ascend-910c] --> B[task-contract-review]
    B --> C[design-ascend-910c]
    C --> D[backend route]
    D --> E[precision-gate]
    E --> F[performance-profile-ascend]
    F --> G[candidate-lifecycle]
    G --> H[候选生命周期的交付与知识]
```

对于 Level 1 和 Level 2，可以将 `triton-op-designer` 放在 `ascendc-tiling-design` 前面，用于快速验证算法和边界。对于 Level 3–5，应先做 Ascend C、CATLASS、CANNBot-DSL 或 PyPTO 方案设计，再进入实现。

---

## 8. RSI 自动化闭环

### 8.1 单算子闭环

```mermaid
flowchart TD
    A[选择算子] --> B[生成 task card 和 baseline]
    B --> C[并行生成候选]
    C --> D[编译与契约精度门禁]
    D --> E[910C 同步 benchmark 与 Profile]
    E --> F{收益稳定?}
    F -->|否| G[记录失败并回滚]
    F -->|是| H[晋级 winner 与更新知识卡]
    H --> C
```

### 8.2 Candidate 状态机

```mermaid
stateDiagram-v2
    [*] --> GENERATED
    GENERATED --> COMPILE_FAILED
    GENERATED --> COMPILE_PASS
    COMPILE_PASS --> PRECISION_FAILED
    COMPILE_PASS --> PRECISION_PASS
    PRECISION_PASS --> PERFORMANCE_FAILED
    PRECISION_PASS --> PERFORMANCE_PASS
    PERFORMANCE_PASS --> PROMOTED
    PERFORMANCE_FAILED --> DISCARDED
    COMPILE_FAILED --> DISCARDED
    PRECISION_FAILED --> DISCARDED
    PROMOTED --> [*]
    DISCARDED --> [*]
```

每个状态都要有证据文件。`PERFORMANCE_PASS` 只表示当前 run 通过，`PROMOTED` 还需要重复计时、打包门禁和回归确认。

### 8.3 campaign 建议字段

```yaml
campaign_id: rms_norm-910c-rsi-001
operator: rms_norm
level: level2
target_hardware: 910c
soc: Ascend910C
cann_version: <from config/hardware_910c.yaml>
backend: ascendc
reference:
  module: tasks/level2/rms_norm/golden.py
  entry: rms_norm
  baseline: kernel/torch/reductions.py
cases:
  source: tasks/level2/rms_norm/cases.yaml
  public: all
  holdout: .artifacts/rsi/rms_norm/holdout
search:
  max_candidates: 8
  max_cycles: 10
  mutation_scope:
    - host_tiling
    - block_dim
    - ub_tile
    - double_buffer
    - vector_pipeline
    - dtype_accumulation
acceptance:
  compile_pass: true
  runtime_pass: true
  precision_pass: true
  repeated_runs: 3
  max_cv: 0.05
  require_no_regression: true
artifacts: .artifacts/rsi/rms_norm/campaign-001
```

### 8.4 评分和晋级

建议把三个分数分开保存。

| 分数 | 含义 | 是否可晋级 |
|---|---|---|
| Correctness score | 精度、shape、dtype、特殊值、状态和隐藏用例 | 必须通过 |
| Stability score | 多次计时的方差、p10/p50/p90、异常值 | 必须达标 |
| Performance score | CANNBench HAP、平台 perf_metric 或 per-case speedup | 作为晋级依据 |

不要用单次最好耗时作为晋级条件。建议记录 `median`、`mean`、`std`、`min`、`p10`、`p90`，并保留 baseline 和 candidate 的同一批次配对测量。

---

## 9. 910C 算子开发的推荐路线

### 9.1 后端选择

| 算子类别 | 第一选择 | 第二选择 | 原因 |
|---|---|---|---|
| Level 1 elementwise | Triton-Ascend 或 Ascend C | TileLang | 快速建立精度和性能基线 |
| Level 2 reduction/index | Ascend C SIMT / Triton-Ascend | TileLang | 重点处理尾块、索引和同步 |
| Level 3 Matmul/GEMM | CATLASS / Ascend C Tensor API | CANNBot-DSL / PyPTO | Cube、量化和布局决定性能 |
| Level 3 Conv | Ascend C + 现有 CANN API | CANNBot-DSL | 需要严格处理 workspace 和累加精度 |
| Level 4 Attention | CANNBot-DSL、CATLASS、Ascend C | PyPTO | 适合分阶段流水、融合和 KV 布局优化 |
| Level 5 稀疏/递归 | Ascend C 或 CANNBot-DSL | PyPTO | 需要显式掌控状态、索引和同步 |

### 9.2 分阶段实施

#### P0，环境和契约统一

- 确认 `config/hardware_910c.yaml` 的 `soc`、`target_hardware` 和工具链版本与真实设备一致。
- 沿用并校验 `config/hardware_910c.yaml`。
- 让 `env-check` 保存设备型号、CANN、驱动、固件和 Python 信息。
- 固定官方题集版本和平台 `target_hardware=910c`。
- 让 CPU 对拍、NPU 对拍、benchmark、打包和提交命令都能从 task card 读取。

#### P1，建立可复现 baseline

- 先完成 Level 1 和 Level 2 的独立 Ascend C 或 Triton-Ascend 路径。
- 每个算子保留 PyTorch Golden、torch_npu bring-up、目标后端和同步 NPU benchmark。
- 建立每个 case 的 median、p10、p90 和精度证据。
- 不把 `reference_adapter` 当作 native kernel。

#### P2，引入 CANNBot 性能工作流

- 用 `ops-perf-optimize` 做基线和瓶颈分析。
- 将功能用例和性能用例分别输入。
- 每轮只接受通过精度门禁的候选。
- 让 Agent 把中间文件写到 `.artifacts/rsi`，不污染提交包。

#### P3，引入 ForgeKernel / KDA 搜索机制

- 先由 Architect 生成 milestone。
- 多个候选在独立 worktree 中并行搜索。
- Judge 统一执行静态、精度、性能和打包门禁。
- winner 通过重复计时后晋级 reference。
- Profile 证据转化为 910C hardware knowledge card。

#### P4，进入 Level 3–5

- Level 3 重点优化 Cube/Vector、量化和分组矩阵。
- Level 4 重点优化融合边界、KV 布局和状态流水。
- Level 5 先完成算法等价和状态正确性，再进行长序列性能优化。
- 对复杂算子增加独立 FP64 或高精度小规模参考，避免 Golden 自身错误被候选复制。

#### P5，平台闭环

- 先提交私有 Job 验证编译、精度和性能管线。
- 记录评测集版本、硬件、ZIP SHA-256、Job ID、终态和每算子分数。
- 只有平台 Job 终态成功且公开范围确认后，才更新排行榜报告。

---

## 10. 可直接执行的命令模板

### 10.1 安装 CANNBot 性能工作流

在 CANNKernelBench 根目录执行。`target` 必须是后续启动 Agent 的同一个项目目录。

```bash
cd /path/to/CANNKernelBench

npx @cannbot-plugin/cannbot@latest install \
  ops-perf-optimize \
  --tool codex \
  --target "$PWD"
```

安装后先运行项目级安装检查，再开始调优。若要从源码安装，可使用递归 submodule 的 `cannbot` 仓库，并查看插件内的 `quickstart.md` 和 `init.sh`。

### 10.2 环境检查

```bash
# 设备型号、CANN 和 Python 环境
npu-smi info
python3 -c 'import torch; import torch_npu; print(torch.__version__, torch_npu.__version__)'

# CANNKernelBench 基础测试
pytest -q tests
python3 -m tools.benchmarks.backend_matrix
```

### 10.3 CPU 契约对拍

```bash
python3 -m tools.benchmarks.validate_all_cpu \
  --levels level1 level2 level3 level4 level5 \
  --max-elements 5000000
```

超出元素上限的 case 应明确显示为 `SKIP`，不能把跳过当成通过。

### 10.4 910C NPU 精度和性能

```bash
python3 -m tools.benchmarks.validate_npu \
  --levels level1 level2 \
  --max-elements 5000000

python3 -m tools.benchmarks.benchmark_all \
  --device npu \
  --levels level1 level2

python3 -m tools.benchmarks.benchmark_backends \
  --operator exp \
  --device npu \
  --rows 1024 \
  --width 4096 \
  --routes raw_pytorch torch_npu ascendc tilelang triton_ascend
```

### 10.5 打包门禁

```bash
./build.sh
python3 -m tools.packaging.build_submission_archive \
  --output /tmp/cannkernelbench-910c.zip
python3 -m tools.packaging.verify_submission_archive \
  /tmp/cannkernelbench-910c.zip
```

### 10.6 本地 HAP 估算

```bash
python3 -m tools.rsi.score_cannbench_local \
  /path/to/platform_aligned_measurements.tsv
```

本地 HAP 只能用于开发决策。正式结果以 CANNBench 平台 Job 的 `overall_score`、`perf_metric`、`score_weight_profile` 和逐算子结果为准。

---

## 11. 失败处理和安全边界

### 11.1 失败分类

| 失败类型 | 处理动作 |
|---|---|
| 环境失败 | 停止 campaign，记录 CANN、设备和编译器信息 |
| 编译失败 | 保留源码、完整日志和命令，归档为 `COMPILE_FAILED` |
| Runtime 失败 | 使用 `ascendc-runtime-debug`、`ascendc-crash-debug` 和 dump 工具定位 |
| 精度失败 | 使用 `ascendc-precision-debug`，检查 dtype、累加顺序、边界和索引 |
| 性能回退 | 保留 Profile，回滚到上一 winner |
| 方差过大 | 增加 warmup、重复批次和空闲设备检查 |
| 打包失败 | 不上传平台，先运行 archive verifier |
| 平台失败 | 区分 compile、correctness、performance、quota 和 runner 状态 |

### 11.2 不能省略的证据

- 算子任务契约和版本。
- baseline 和 candidate 的 commit。
- 目标硬件和 CANN 版本。
- 公开和隐藏用例数量。
- 编译、运行、精度和性能结果。
- warmup、iteration、同步方式和计时范围。
- median、p10、p90、std 和重复次数。
- Profile 原始文件和摘要。
- 打包 ZIP 的 SHA-256。
- 平台 Job ID 和终态。

### 11.3 Agent 权限

RSI Agent 只允许修改：

```text
kernel/<target_backend>/<operator>.py
kernel/<target_backend>/_runtime.py
tools/rsi/                         # 经过审查的 RSI 脚本
.artifacts/rsi/                    # 忽略目录
```

Agent 不应修改 `tasks` 的契约和 Golden，也不应把 token、凭据、Profile 大文件、wheel、JSON、CSV 和临时日志写入提交包。

---

## 12. 最终推荐排序

### 立即可用

1. CANNKernelBench 已有的 `tasks`、`validate_all_cpu.py`、`validate_npu.py`、`benchmark_all.py`、`backend_matrix.py`、`tools/rsi` 和 `tools/packaging`。
2. CANNBot `ops-perf-optimize`。
3. CANNBot `ascendc-env-check`、`ascendc-docs-search`、`ascendc-tiling-design`、`ascendc-precision-debug`、`ops-profiling`、`ops-precision-standard`。
4. CANNBot `ascendc-code-review`、`ascendc-st-design`、`ascendc-whitebox-design`。

### 适合改造成 910C 版本

1. ForgeKernel 的 task card、milestone、reference promotion、hardware knowledge 和 lever pricing。
2. KDA 的 task contract、isolated judge、hidden holdout、Ralph Loop 和 Flame Chase。
3. `kernel-target-driven-rsi` 的 CostModel 搜索。
4. `ascendc-ops-perf-evolution` 的多轮 worker/reviewer 演进。

### 当前不宜直接使用

1. ForgeKernel 的 NVIDIA NCU、SASS、stall 和 WGMMA 工具。
2. KDA 的 SM90/SM100 硬件 Skill。
3. 未经 910C 编译验证的 Ascend 950PR / 950DT CANNBot-DSL 样例。
4. 没有固定 commit、没有权限审计和没有复现证据的社区插件。

---

## 13. 官方链接索引

### CANNKernelBench 和 CANNBench

- [CANNKernelBench](https://github.com/jianzhnie/CANNKernelBench)
- [CANNBench 官网](https://cannbench.com/)
- [CANNBench 评测集](https://cannbench.com/benchmarks)
- [CANNBench GitCode 仓库](https://gitcode.com/cann/cann-bench)

### CANNBot

- [CANNBot 官方门户](https://gitcode.com/org/cann/cannbot/)
- [cannbot 应用仓](https://gitcode.com/cann/cannbot)
- [cannbot-skills](https://gitcode.com/cann/cannbot-skills)
- [cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge)
- [cannbot-dsl](https://gitcode.com/cann/cannbot-dsl)
- [cannbot-sentry](https://gitcode.com/cann/cannbot-sentry)
- [ops-perf-optimize 快速入门](https://gitcode.com/org/cann/cannbot/docs/workflows/ops-perf-optimize.html)
- [HCCL 算子开发插件](https://gitcode.com/org/cann/cannbot/docs/workflows/hccl-op-generator.html)
- [cannbot-skills ops 目录](https://gitcode.com/cann/cannbot-skills/tree/master/ops)

### ForgeKernel

- [ForgeKernel](https://github.com/OpenBMB/ForgeKernel)
- [ForgeKernel 中文 README](https://github.com/OpenBMB/ForgeKernel/blob/main/README_zh.md)
- [ForgeKernel kernels](https://github.com/OpenBMB/ForgeKernel/tree/main/kernels)
- [ForgeKernel milestones template](https://github.com/OpenBMB/ForgeKernel/blob/main/docs/milestones-template.md)

### KDA

- [Kernel Design Agents](https://github.com/NVlabs/kda)
- [Creating tasks](https://github.com/NVlabs/kda/blob/main/docs/creating-tasks.md)
- [Designing judges](https://github.com/NVlabs/kda/blob/main/docs/designing-judges.md)
- [Kernel acceptance](https://github.com/NVlabs/kda/blob/main/docs/kernel-acceptance.md)
- [KDA workflows](https://github.com/NVlabs/kda/tree/main/workflows)
- [ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill)

---

## 14. 一句话落地方案

**CANNKernelBench 负责任务契约、平台对拍、NPU benchmark 和提交交付，CANNBot 负责 Ascend C 的设计、实现、调试和性能工作流，ForgeKernel 负责 milestone、reference promotion 和硬件知识演进，KDA 负责隔离 Judge、隐藏用例和多 Agent RSI 编排，最后用 910C Profile 证据决定 keep、discard、rollback 或 promote。**

