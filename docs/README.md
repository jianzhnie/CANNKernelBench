# CANNBench 文档

面向 [CANNBench](https://cannbench.com) 平台的本地开发工作区文档。全部文档按「使用指南 / 平台规则 / 目标与计划 / 状态与证据」四类组织。

## 目录结构

```text
docs/
├── README.md   # 本页：文档导航
├── guides/     # 使用指南：全流程、提交、CLI / MCP 接入、CANNBot
├── platform/   # 平台规则：提交校验约束、榜单聚合规则
├── planning/   # 目标与计划：执行目标、全等级 RSI 计划
└── reports/    # 状态与证据：覆盖与精度、基线与迭代记录
```

## 使用指南 · guides/

| 文档 | 内容 |
| --- | --- |
| [全流程指南](guides/cannbench_workflow_guide.md) | 从读规格、写算子、打包提交到评分与榜单对比的端到端流程 |
| [项目结构](guides/project_structure.md) | 目录职责、延迟导入入口和新增算子约定 |
| [提交流程手册](guides/cannbench_submission_guide.md) | wheel 构建、提交字段、阶段轮询与 `compile_rc_1` 失败诊断 |
| [CLI 接入指南](guides/cannbench_cli_guide.md) | 用 Bash 与 `curl` 调 REST API 完成提交与轮询 |
| [MCP 接入指南](guides/cannbench_mcp_guide.md) | 面向 AI Agent 的 `submit_kernel` 等工具接入方式 |
| [CANNBot 调研指南](guides/cannbot_survey_guide.md) | CANNBot 生态、知识库与 RSI 能力全景 |
| [910C Agent Skills 与 RSI 指南](guides/cannkernelbench_910c_agent_skills_and_rsi_guide.md) | ForgeKernel、KDA、CANNBot 在 Ascend 910C 上的复用方案和 RSI 自动化流程 |

## 平台规则 · platform/

| 文档 | 内容 |
| --- | --- |
| [提交校验与评测约束](platform/cannbench_submission_validation.md) | ZIP 资源、路径、布局、版本、算子选择与安全扫描规则 |
| [榜单方案与聚合规则](platform/cannbench_leaderboard_rules.md) | 聚合码、Tag、版本迁移、Top1 与方案管理权 |

## 目标与计划 · planning/

| 文档 | 内容 |
| --- | --- |
| [执行目标](planning/execution_goal.md) | 目标算子数、等级范围与评分阈值口径 |
| [全等级 RSI 计划](planning/all_levels_rsi_plan.md) | Level 1–5 覆盖状态、批次顺序与统一门禁 |

## 状态与证据 · reports/

| 文档 | 内容 |
| --- | --- |
| [后端覆盖与 NPU 精度](reports/coverage_and_precision.md) | 三后端覆盖矩阵与 Ascend NPU 精度对拍结果 |
| [Agent 后端和精度基线](reports/agent_backend_precision_baseline.md) | Agent 路由覆盖、CPU 对拍和 NPU Smoke 历史证据 |
| [基线与优化迭代](reports/baseline_and_iterations.md) | L1/L2 基线、Level 1 迭代记录与平台提交状态 |
| [平台提交与版本记录](reports/platform_submissions.md) | 版本化归档、源码 commit、本地验证和平台 Job 得分 |
| [CANN 9.2.1 Ascend C 验证](reports/cann92_ascendc_validation.md) | 新容器环境探测、Ascend C 全入口冒烟和 NPU 验证结果 |

## 环境记录

默认开发环境由仓库根目录 [`set_env.sh`](../set_env.sh) 激活，硬件和 CANN 版本以
[`config/hardware_910c.yaml`](../config/hardware_910c.yaml) 为准。容器版本清单和环境探测命令维护在 [`docker_env.md`](../docker_env.md)。历史报告中的 CANN 9.1.0 和 9.2.1 数据保留为历史证据，不与当前 CANN 9.2.5 配置混合引用。

## 本地目录约定

本仓库（`CANNKernelBench`）是独立的 CANNBench 工作区。`tasks` 是本地任务契约目录（对应平台评测集 `official-tasks`），`kernel` 是本地实现包。平台归档必须通过打包器转换为 `cann_bench/` 和 `cann_bench*.whl`，不要直接上传本地源码目录。`tools/benchmarks` 放同步 benchmark，`tools/packaging` 放归档和校验脚本，`tools/rsi` 放 RSI 运行脚本。实验报告、JSON、CSV、日志和构建缓存只允许留在被忽略的本地目录。

当前激活目标是完成 60 个官方算子的三后端实现、精度验证和 RSI 迭代，并在具备平台锚点时按 HAP 口径计算本地评分超过 10,000，同一评分配置下的真实平台聚合总分超过 8,000。CPU smoke、离线 NPU 记录和旧版加速比只能作为开发诊断，不能替代平台 Job 的正式分数。阈值和激活状态由 [execution_goal.yaml](../config/execution_goal.yaml) 统一管理，HAP 计算使用 `tools/rsi/score_cannbench_local.py`。

CPU 全量契约对拍可运行 `python3 -m tools.benchmarks.validate_all_cpu --max-elements 5000000`。超过元素上限的 case 会明确标记为跳过，不会被算作通过。

## 后端源码布局

每个后端是 `kernel/` 下的一个包，公开算子按「一个算子一个文件」组织，可选的共享编译/运行时支持放在 `_runtime.py` 或 `runtime.py`。

- `kernel/ascendc/<operator>.py`
- `kernel/tilelang/<operator>.py`
- `kernel/triton/<operator>.py`
- 原生后端不可用时，按工作流记录明确失败或使用已声明的 reference adapter，不得用 `kernel/torch_npu/` 绕过 native precision gate。

## 平台官网文档

平台侧的在线文档入口：[提交校验](https://cannbench.com/docs/submission-validation) · [MCP](https://cannbench.com/docs/mcp) · [CLI](https://cannbench.com/docs/cli) · [榜单规则](https://cannbench.com/docs/leaderboard)。
