# CANNKernelBench

<p align="center">
  <strong>面向昇腾 CANN 的算子基准、验证与优化工作区</strong>
</p>

<p align="center">
  <a href="https://cannbench.com"><img alt="CANNBench" src="https://img.shields.io/badge/CANNBench-compatible-1F6FEB"></a>
  <img alt="Operators" src="https://img.shields.io/badge/operators-60-16A34A">
  <img alt="Levels" src="https://img.shields.io/badge/levels-1--5-7C3AED">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-0F766E">
</p>

<p align="center">
  <em>读规格 → 写算子 → 本地对拍 → 打包提交 → 平台评测 → RSI 迭代</em>
</p>

---

## 项目定位

CANNKernelBench 把 CANNBench 的任务契约、本地参考实现、后端适配、验证脚本和提交产物组织在同一个可复现工作区。仓库当前收录 **60 个官方算子**，覆盖 Level 1 到 Level 5，并提供以下路径。

| 路径 | 用途 | 运行环境 |
| --- | --- | --- |
| `kernel.torch` | 独立 PyTorch 参考实现 | CPU / NPU |
| `kernel.ascendc` | Ascend C 原生适配 | Ascend NPU + CANN |
| `kernel.triton` | Triton-Ascend 原生适配 | Ascend NPU + Triton |
| `kernel.tilelang` | TileLang-Ascend 原生适配 | Ascend NPU + TileLang |
| `kernel.torch_npu` | `torch_npu` bring-up 路径 | Ascend NPU |

> 包入口支持延迟导入。只查看目录、生成状态报告或构建 wheel 时，不需要先加载全部 PyTorch 算子。

## 先看状态

项目状态命令没有 PyTorch 和 CANN 依赖，可作为每次改动后的快速检查。

```bash
make status
make check
```

```text
CANNKernelBench project status
──────────────────────────────
Catalog      60 operators · 5 levels
Task specs   60 directories
Health       PASS
```

## 快速开始

开发环境统一通过仓库根目录的 [`set_env.sh`](set_env.sh) 加载。当前配置目标为 Python 3.13、CANN 9.2.5、Ascend 910C、PyTorch 2.14。Triton 由 PyTorch 依赖自动解析，Triton-Ascend 按独立后端环境安装。容器清单、实测版本和可复现命令见 [`docker_env.md`](docker_env.md)。

```bash
source /home/jianzhnie/llmtuner/llm/CANNKernelBench/set_env.sh
```

CPU 环境使用下面的命令安装对齐版本。`--no-deps` 避免 pip 解析并下载 CUDA wheel。

```bash
python3 -m pip install --upgrade --force-reinstall --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.14.0+cpu"
python3 -m pip install --upgrade --force-reinstall --no-deps \
  "torch-npu==2.14.0.post1"
```

[TileLang-Ascend 官方仓库](https://github.com/tile-ai/tilelang-ascend)提供平台 wheel
和源码构建方式。本项目不通过公共 PyPI 的同名 `tilelang` 包替代它。加载环境后可以安装本地 wheel：

```bash
cannkernelbench_install_tilelang_ascend /path/to/tilelang-*.whl
```

没有预构建 wheel 时，指定官方源码目录，脚本会执行 `build_wheel_ascend.sh`
并安装生成的 wheel：

```bash
CANNKB_TILELANG_ASCEND_SOURCE=/path/to/tilelang-ascend \
  cannkernelbench_install_tilelang_ascend
```

```bash
# 1. 查看项目布局并检查任务契约
make status
make check

# 2. 运行测试
make test

# 3. 构建提交 wheel
make build

# 4. 生成并校验提交 ZIP
python3 -m tools.packaging.build_submission_archive \
  --output /tmp/cannbench-all-levels.zip
python3 -m tools.packaging.verify_submission_archive \
  /tmp/cannbench-all-levels.zip
```

按单一后端提交时，使用 `--backend ascendc`、`--backend tilelang` 或 `--backend triton` 生成只包含对应实现的归档，再按 [CLI 接入指南](docs/guides/cannbench_cli_guide.md) 使用 `tools.packaging.submit_platform` 上传和轮询。

真实 NPU 上的同步 benchmark 和 CPU 契约对拍可以按需执行。

```bash
python3 -m tools.benchmarks.benchmark_all --device npu --levels level1 level2
python3 -m tools.benchmarks.validate_all_cpu --max-elements 5000000
python3 -m tools.benchmarks.backend_matrix --strict
python3 -m tools.rsi.score_cannbench_local
```

## 架构总览

```mermaid
flowchart LR
    A[tasks\n任务契约] --> B[kernel.torch\n参考实现]
    B --> C{后端适配}
    C --> D[Ascend C]
    C --> E[Triton-Ascend]
    C --> F[TileLang-Ascend]
    C --> G[torch_npu]
    D --> H[本地验证与 benchmark]
    E --> H
    F --> H
    G --> H
    H --> I[打包与平台评测]
    I --> J[RSI 迭代]
    J --> C
```

### 目录地图

```text
CANNKernelBench/
├── tasks/                       # 平台任务契约，按 level1 到 level5 组织
├── kernel/                      # 本地实现包，归档时转换为 cann_bench
│   ├── _operator_catalog.py    # 60 个算子的集中式清单与等级元数据
│   ├── _operator_modules.py    # 公共算子到参考模块的唯一映射
│   ├── __init__.py             # 延迟导入的稳定公共入口
│   ├── torch/                  # PyTorch 参考实现
│   ├── ascendc/                # Ascend C 后端
│   ├── triton/                 # Triton-Ascend 后端
│   ├── tilelang/               # TileLang-Ascend 后端
│   └── torch_npu/              # torch_npu 适配
├── tools/
│   ├── project_status.py       # 无依赖的目录与契约检查
│   ├── benchmarks/             # 对拍、benchmark 和覆盖矩阵
│   ├── packaging/              # 提交 ZIP 构建与校验
│   └── rsi/                    # RSI campaign、评分与快照构建
├── config/                     # 执行目标和评分阈值
│   ├── hardware_910c.yaml      # Ascend 910C / A3 硬件基线
│   └── agent_workflow.yaml     # 推荐 Skill 组合与晋级门禁
├── .agents/skills/             # 本地化 Agent Skills 和许可证声明
│   ├── operator-workflow/  # 总编排入口
│   ├── task-contract/      # 任务契约
│   ├── ascendc-environment/ # 910C 环境
│   ├── operator-design/    # Tiling 和后端设计
│   ├── precision/          # 精度门禁
│   ├── performance/        # 性能闭环
│   ├── candidate-evolution/ # 候选隔离和晋级
│   ├── delivery/           # 交付门禁
│   ├── knowledge/          # 知识卡
│   └── THIRD_PARTY_NOTICES.md
├── docs/                       # 使用指南、平台规则、计划与报告
├── tests/                      # 契约、适配器和平台兼容性测试
├── Makefile                    # 常用开发命令
├── build.sh                   # 唯一 wheel 构建入口
└── pyproject.toml              # pytest、Ruff 和 coverage 配置
```

## 算子等级

| 等级 | 数量 | 关注主题 | 示例 |
| --- | :---: | --- | --- |
| Level 1 | 2 | 逐元素与激活 | `exp`, `swi_glu` |
| Level 2 | 13 | 归一化、归约与索引 | `rms_norm`, `softmax`, `gather` |
| Level 3 | 27 | 矩阵、卷积与融合 | `grouped_matmul`, `conv_2d`, `nms` |
| Level 4 | 13 | 注意力与序列融合 | `gqa`, `mla`, `lstm` |
| Level 5 | 5 | 稀疏注意力与大模型核心 | `compressed_sparse_attention_core`, `kimi_delta_attention` |
| **合计** | **60** | | |

权威清单位于 [`kernel/_operator_catalog.py`](kernel/_operator_catalog.py)。需要在代码中解析清单时，优先使用 `ALL_OPERATORS`、`OPERATORS_BY_LEVEL` 和 `OperatorSpec`，避免复制算子名称。

```python
import kernel

print(kernel.list_operators("level2"))
rms_norm = kernel.get_operator("rms_norm")
```

## 后端覆盖口径

| 状态 | 含义 |
| --- | --- |
| `native` | 存在后端专属实现入口 |
| `composite` | 存在独立后端入口，当前组合官方契约算子并保留后续 Triton kernel 下沉点 |
| `reference_adapter` | 使用参考契约的 NPU 适配路径 |
| `missing` | 当前没有可调用路径 |

覆盖状态由 `tools.benchmarks.backend_matrix` 实时生成。`--strict` 会把缺失路径作为完成门禁。`torch` 是精度参考路径，`torch_npu` 只用于 bring-up，不计入三类目标后端结果。

## 开发循环

1. 在 `tasks/level*/<operator>/` 阅读 `desc.md`、`proto.yaml`、`cases.yaml` 和 `golden.py`。
2. 先补齐 `kernel/torch/` 的参考契约，并用 CPU 对拍固定行为。
3. 在对应后端目录新增一个算子入口，复用该后端的 runtime 约定。
4. 用 `backend_matrix` 检查覆盖状态，再运行目标等级的 benchmark。
5. 通过 `build.sh` 和提交校验脚本生成可上传产物。
6. 把平台结果和优化记录写入 `docs/reports/`，继续 RSI 迭代。

更完整的流程见 [`docs/guides/cannbench_workflow_guide.md`](docs/guides/cannbench_workflow_guide.md)。新增算子文件、命名和验证约定见 [`docs/guides/project_structure.md`](docs/guides/project_structure.md)。

第 1.1 节推荐的 Agent 组合已经本地化到 `.agents/skills/`，并由 `config/agent_workflow.yaml` 统一路由。上游来源和许可证见 `.agents/skills/THIRD_PARTY_NOTICES.md`。先运行下面两个命令检查配置和门禁命令，再进入真实 NPU 流程。

```bash
make workflow-check
make contract-plan
```

## 文档导航

| 分类 | 入口 |
| --- | --- |
| 开发指南 | [项目结构](docs/guides/project_structure.md) · [全流程](docs/guides/cannbench_workflow_guide.md) · [提交手册](docs/guides/cannbench_submission_guide.md) |
| 工具接入 | [CLI](docs/guides/cannbench_cli_guide.md) · [MCP](docs/guides/cannbench_mcp_guide.md) |
| Agent Skills | [910C Agent Skills 与 RSI 指南](docs/guides/cannkernelbench_910c_agent_skills_and_rsi_guide.md) |
| 平台规则 | [提交校验](docs/platform/cannbench_submission_validation.md) · [榜单规则](docs/platform/cannbench_leaderboard_rules.md) |
| 目标与证据 | [执行目标](docs/planning/execution_goal.md) · [后端覆盖与精度](docs/reports/coverage_and_precision.md) · [Agent 后端精度基线](docs/reports/agent_backend_precision_baseline.md) · [平台提交与版本记录](docs/reports/platform_submissions.md) |

完整索引见 [`docs/README.md`](docs/README.md)。

## 许可

本项目基于 [Apache License 2.0](LICENSE) 发布。
