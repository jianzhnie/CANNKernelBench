# CANNKernelBench

**面向昇腾（Ascend）CANN 的算子基准与 RSI 优化工作区** —— 60 个官方算子 · 5 个难度等级 · Ascend C / Triton / TileLang 三后端实现与提交。

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg">
  <img alt="CANN" src="https://img.shields.io/badge/CANN-9.1.0-1F6FEB">
  <img alt="Ascend" src="https://img.shields.io/badge/Ascend-910%20AArch64-orange">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Triton" src="https://img.shields.io/badge/Triton-3.2-0066CC">
  <img alt="Operators" src="https://img.shields.io/badge/operators-60-success">
</p>

<p align="center">
  <img alt="GitHub last commit" src="https://img.shields.io/github/last-commit/jianzhnie/CannKernelBench">
  <img alt="GitHub stars" src="https://img.shields.io/github/stars/jianzhnie/CannKernelBench?color=yellow">
</p>

---

## 简介

CANNKernelBench 是面向 [CANNBench](https://cannbench.com) 平台的独立开发工作区。它把平台的算子契约、本地实现、验证与打包评测串成一条可复现的流水线：**读规格 → 写算子 → 本地对拍 → 打包提交 → 平台评测 → 排行榜对比**。

仓库以 `official-tasks/` 中的任务契约（`desc.md` / `proto.yaml` / `cases.yaml` / `golden.py`）为唯一事实来源，在 `cann_bench/` 中给出 Ascend C、Triton、TileLang 三后端实现，并提供同步精度对拍、性能 benchmark、后端覆盖矩阵、RSI 迭代与提交打包工具。

## 特性

- **平台对齐的 60 个算子**：覆盖 Level 1–5，契约与 CANNBench `official-tasks` 一致，本地实现与提交必需包名 `cann_bench` 保持一致。
- **三目标后端 + 参考实现**：Ascend C、Triton（Triton-Ascend）、TileLang 三后端，另有 PyTorch 参考实现与 `torch_npu` 适配用于精度 bring-up。
- **可复现的验证链路**：CPU 全量契约对拍、NPU 同步 benchmark、后端覆盖矩阵（native / reference_adapter / missing）。
- **RSI 迭代闭环**：campaign 生成、候选评估、本地 HAP 口径评分，支撑自动化优化循环。
- **可交付的提交产物**：`build.sh` 构建唯一 wheel，`tools/packaging` 生成并校验平台提交 ZIP。

## 目录结构

```text
CannKernelBench/
├── official-tasks/              # 平台对齐任务契约
│   ├── level1/ … level5/        # 各等级算子（desc / proto / cases / golden）
├── cann_bench/                  # 提交实现包（distribution name: cann_bench）
│   ├── ascendc/                 # Ascend C 后端
│   ├── tilelang/                # TileLang 后端
│   ├── triton/                  # Triton-Ascend 后端
│   ├── torch/                   # PyTorch 参考实现
│   ├── torch_npu/               # torch_npu 适配
│   ├── _operator_catalog.py     # 算子目录与导出
│   └── _reference_adapter.py    # 参考适配层
├── tools/
│   ├── benchmarks/              # 契约对拍、同步 benchmark、后端覆盖矩阵
│   ├── packaging/               # 提交 ZIP 生成与校验
│   └── rsi/                     # RSI 迭代、候选评估与本地评分
├── docs/                        # 四类文档：guides / platform / planning / reports
│   ├── guides/                  # 全流程、提交、CLI / MCP、CANNBot 指南
│   ├── platform/                # 提交校验与榜单聚合规则
│   ├── planning/                # 执行目标与全等级 RSI 计划
│   └── reports/                 # 后端覆盖与精度、基线与迭代记录
├── tests/                       # 契约 / 导出 / 后端适配 / 平台兼容测试
├── config/execution_goal.yaml   # 目标算子数、等级与评分阈值
├── build.sh                     # 构建唯一 wheel：dist/cann_bench*.whl
├── setup.py
├── pyproject.toml               # pytest 与构建配置
├── conftest.py                  # 让 pytest 直接从仓库根导入 cann_bench / tools
└── env.md                       # 运行环境与版本清单
```

## 任务与等级

| 等级 | 算子数 | 主题 | 代表算子 |
| --- | :---: | --- | --- |
| Level 1 | 2 | 基础逐元素与激活 | `exp`, `swi_glu` |
| Level 2 | 13 | 归一化 / 归约 / 索引 | `rms_norm`, `softmax`, `arg_max`, `gather`, `scatter` |
| Level 3 | 27 | 逐元素·归约·索引 + 矩阵·卷积 | `grouped_matmul`, `quant_matmul`, `conv_2d`, `top_k`, `nms` |
| Level 4 | 13 | 融合算子与注意力 | `flash_attention_score_grad_enhance`, `gqa`, `mla`, `lstm`, `selective_scan` |
| Level 5 | 5 | 长上下文稀疏注意力与大模型核心 | `compressed_sparse_attention_core`, `kimi_delta_attention` |
| **合计** | **60** | | |

## 后端矩阵

| 后端 | 角色 | 说明 |
| --- | --- | --- |
| `ascendc` | 目标后端 | Ascend C 原生实现 |
| `tilelang` | 目标后端 | TileLang 实现 |
| `triton` | 目标后端 | Triton-Ascend 实现 |
| `torch` | 参考实现 | 官方 PyTorch 契约的 standalone 副本，用于精度对拍 |
| `torch_npu` | 加速适配 | NPU 可执行适配，用于 bring-up，不计入三后端结果 |

> 权威覆盖状态由源码元数据实时生成：`tools/benchmarks/backend_matrix.py`（`--strict` 可作为完成门禁）。`native` 表示存在后端专属实现入口，`reference_adapter` 表示围绕参考契约的 NPU 适配，`missing` 表示无可调用路径。

## 快速开始

**环境要求**：CANN 9.1.0 / Ascend 910（AArch64）、Python 3.12、PyTorch 2.14、Triton 3.2。完整版本清单见 [env.md](env.md)。

在仓库根目录执行：

```bash
# 构建提交 wheel（校验唯一产物 dist/cann_bench*.whl）
./build.sh

# 生成并校验平台提交 ZIP
python3 -m tools.packaging.build_submission_archive --output /tmp/cannbench-all-levels.zip
python3 -m tools.packaging.verify_submission_archive /tmp/cannbench-all-levels.zip

# 同步 benchmark（真实 NPU）
python3 -m tools.benchmarks.benchmark_all --device npu --levels level1 level2

# 全量 CPU 契约对拍（超限 case 显式跳过，不计为通过）
python3 -m tools.benchmarks.validate_all_cpu --max-elements 5000000

# 后端覆盖矩阵（strict 作为完成门禁）
python3 -m tools.benchmarks.backend_matrix --strict

# 本地 HAP 口径评分
python3 -m tools.rsi.score_cannbench_local

# 单元测试
pytest -q tests
```

## 工作流

```mermaid
flowchart LR
    A[读取任务规格<br/>desc / proto / cases / golden] --> B[生成算子实现<br/>Ascend C / Triton / TileLang]
    B --> C[本地验证<br/>对齐 golden 精度]
    C --> D[打包提交 ZIP<br/>build.sh + cann_bench]
    D --> E[提交到 CANNBench<br/>Web / MCP / CLI]
    E --> F[Runner 在昇腾 NPU 评测<br/>构建 → 精度 → 性能]
    F --> G{通过且公开?}
    G -->|是| H[计入方案最佳贡献<br/>参与排行榜对比]
    G -->|否| I[查看 job 日志与产物]
    I --> B
```

## 评测目标

目标阈值由 [config/execution_goal.yaml](config/execution_goal.yaml) 统一管理：

| 指标 | 目标 | 说明 |
| --- | :---: | --- |
| 本地评分（HAP 口径） | > 10,000 | `tools/rsi/score_cannbench_local.py` |
| 平台聚合总分 | > 8,000 | 同一评分配置下的平台 Job `overall_score` |

CPU smoke、离线 NPU 记录和旧版加速比仅作开发诊断，不能替代平台 Job 的正式分数。

## 文档导航

| 分类 | 文档 |
| --- | --- |
| 使用指南 | [全流程](docs/guides/cannbench_workflow_guide.md) · [提交手册](docs/guides/cannbench_submission_guide.md) · [CLI](docs/guides/cannbench_cli_guide.md) · [MCP](docs/guides/cannbench_mcp_guide.md) · [CANNBot 调研](docs/guides/cannbot_survey_guide.md) |
| Agent Skills | [910C Agent Skills 与 RSI 指南](docs/guides/cannkernelbench_910c_agent_skills_and_rsi_guide.md) |
| 平台规则 | [提交校验](docs/platform/cannbench_submission_validation.md) · [榜单规则](docs/platform/cannbench_leaderboard_rules.md) |
| 目标与计划 | [执行目标](docs/planning/execution_goal.md) · [全等级 RSI 计划](docs/planning/all_levels_rsi_plan.md) |
| 状态与证据 | [后端覆盖与精度](docs/reports/coverage_and_precision.md) · [基线与迭代](docs/reports/baseline_and_iterations.md) |

完整索引见 [docs/README.md](docs/README.md)。

## 许可

本项目基于 [Apache License 2.0](LICENSE) 发布。
