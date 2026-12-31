# CANNKernelBench Agent Guide

本文是仓库内 Agent 的工作约定。开始修改前先阅读本文件、根目录 `README.md` 和任务目录中的契约文件。

## 工作目标

- 保持 60 个官方算子的任务契约、参考实现和后端入口一致。
- 优先保证函数签名、返回结构、dtype、shape、设备行为和精度契约正确。
- 在目标 Ascend 环境中完成构建、安装、精度验证和性能验证后再生成提交归档。
- 让每次修改都可以由测试、状态检查或可复现命令验证。

## 目录约定

| 目录 | 用途 |
| --- | --- |
| `tasks/level1` 到 `tasks/level5` | 官方任务契约，每个算子包含 `desc.md`、`proto.yaml`、`cases.yaml` 和 `golden.py` |
| `kernel/torch` | 独立 PyTorch 参考实现 |
| `kernel/ascendc` | Ascend C 后端 |
| `kernel/tilelang` | TileLang-Ascend 后端 |
| `kernel/triton` | Triton-Ascend 后端 |
| `kernel/torch_npu` | `torch_npu` bring-up 路径 |
| `tools/benchmarks` | 对拍、benchmark 和后端覆盖检查 |
| `tools/packaging` | 提交 ZIP 构建、校验和平台 CLI |
| `tools/rsi` | RSI campaign、候选快照和本地评分 |
| `config` | 硬件、工作流和评分配置 |
| `.agents/skills` | 仓库本地 Agent Skills |
| `tests` | 契约、后端、项目布局和打包回归测试 |
| `.artifacts` | 被 Git 忽略的构建产物、运行记录和评测结果 |

仓库内部的 Python 包名是 `kernel`。平台提交归档必须通过打包器转换成 `cann_bench` 目录和 `cann_bench*.whl`，不要直接上传仓库根目录或本地 `kernel` 包。

## 环境与命令

先加载仓库根目录的 `set_env.sh`。它是本项目开发环境的唯一激活入口，负责加载 CANN Toolkit、NNAL/ATB 和 `cannbench` Conda 环境。硬件、CANN 和 Python 版本以 `config/hardware_910c.yaml` 及环境检查结果为准。`docker_env.md` 只作为容器探测记录，不替代 `set_env.sh`。

```bash
source /home/jianzhnie/llmtuner/llm/CANNKernelBench/set_env.sh
```

共享目录是 `/home/jianzhnie/llmtuner`，离线 wheel 位于 `/home/jianzhnie/llmtuner/wheels/local`。需要在容器中执行命令时使用以下模式，并替换成当前环境文件中的容器名。

```bash
docker exec <container> bash -lc 'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && <command>'
```

常用本地门禁如下。

```bash
make status
make check
make workflow-check
make test
make build
python3 -m tools.benchmarks.backend_matrix --json
python3 -m tools.benchmarks.validate_all_cpu --max-elements 5000000
```

目标容器中的完整测试使用以下命令。

```bash
docker exec <container> bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && pytest -q'
```

## 超节点管理

每次启动或重试前，读取并遵守
`/home/fdd/workspace/superpod_managements/AGENTS.md`，并在该目录下执行：

```bash
cd /home/fdd/workspace/superpod_managements || exit 1
python3 -B cluster.py mode
python3 -B cluster.py scope
```

管理时段、可用资源和操作流程以共享目录为准，不在本项目中写死。查询失败时
暂停启动。任务全部结束后按原流程主动释放资源。

## 算子开发流程

1. 阅读目标算子的 `desc.md`、`proto.yaml`、`cases.yaml` 和 `golden.py`。
2. 核对 schema 中的函数名、参数名、参数顺序、默认值、返回结构、dtype、shape 和设备要求。
3. 先在 `kernel/torch` 中固定参考行为，再实现目标后端入口。
4. 复用后端 `_runtime.py` 或 `runtime.py` 的编译和运行约定，避免复制公共逻辑。
5. 运行算子级 CPU 对拍和必要的 NPU smoke，再运行完整测试。
6. 使用 `tools.project_status` 和 `tools.benchmarks.backend_matrix` 检查目录、任务和后端覆盖没有漂移。
7. 记录影响、验证命令和结果。性能结论必须包含硬件、CANN、commit、预热、同步方式和测例范围。

新增或修改算子时，优先使用已有的算子清单和模块映射。

```python
from kernel._operator_catalog import ALL_OPERATORS
from kernel._operator_modules import OPERATOR_MODULES
```

不要在脚本中维护第二份算子名称列表。

## 后端要求

- Ascend C 代码必须在目标 CANN 环境中用 `bisheng` 或项目约定的编译路径验证。
- TileLang 代码必须验证 `tilelang` 和 `tilelang.language` 的导入以及最小 NPU 调用。
- Triton 代码必须验证 Triton-Ascend 版本、编译缓存和 launch 配置。
- 后端入口的公开函数名和参数名必须与 `tasks/*/proto.yaml` 一致。
- CPU 参考实现和 NPU 后端实现不要混用。后端不可用时应明确失败或按既有 adapter 约定处理。
- 不要为了通过公开测例硬编码 shape、输入值或算子名称。

## 提交归档

按后端生成独立归档，并将版本化 ZIP 存到 `.artifacts/submission_results/zip`。

```bash
commit="$(git rev-parse --short HEAD)"
python3 -m tools.packaging.build_submission_archive \
  --backend ascendc \
  --package-version "1.0.2+ascendc.${commit}" \
  --output ".artifacts/submission_results/zip/cannbench-ascendc-1.0.2+ascendc.${commit}.zip"

python3 -m tools.packaging.verify_submission_archive \
  ".artifacts/submission_results/zip/cannbench-ascendc-1.0.2+ascendc.${commit}.zip"
```

TileLang 使用 `--backend tilelang`，Triton-Ascend 使用 `--backend triton`。提交前必须确认以下事项。

- ZIP 中存在 `build.sh`、`setup.py` 和 `cann_bench/__init__.py`。
- wheel distribution name 是 `cann_bench`。
- `build.sh` 只接受唯一的 `cann_bench*.whl`。
- ZIP 不含缓存、旧 wheel、日志、JSON 结果、符号链接或路径穿越条目。
- `tools.packaging.verify_submission_archive` 已在目标容器中通过。
- 归档 SHA256、源码 commit、目标硬件、平台版本、Job ID 和得分写入 `docs/reports/platform_submissions.md` 及 `.artifacts/submission_results/manifest.json`。

平台版本、在线 Runner、实现语言、选中算子和剩余额度都属于动态信息。提交 CLI 会在上传前读取并校验这些信息。Token 只能来自环境变量或安全存储，不得写入源码、归档、报告或日志。没有明确授权时不要执行平台上传。额度为零时不要重复提交。

## 测试和代码质量

修改完成后至少执行以下检查。

```bash
make check
pytest -q
git diff --check
```

打包相关修改还要执行定向 Ruff 检查。

```bash
ruff check \
  tools/packaging/build_submission_archive.py \
  tools/packaging/verify_submission_archive.py \
  tools/packaging/submit_platform.py \
  tests/test_submission_packaging.py
```

完整 Ruff 可能包含历史生成文件或大型复合实现的既有诊断。不要为了消除无关诊断而批量格式化整个仓库。新增代码必须保持定向检查通过，并为路径、安全、元数据和接口行为补充回归测试。

## Git 与工作区边界

- 修改前先运行 `git status --short`，保留用户已有的 staged 和 unstaged 修改。
- 不使用 `git reset --hard`、大范围删除或覆盖用户文件。
- 不把 `.artifacts`、`.env`、Token、设备日志和平台响应提交到 Git。
- 提交和推送只有在用户明确要求时执行。推送前核对分支、远端和待推送 commit。
- 发生容器、平台、网络或权限错误时保留错误信息，先完成不依赖该资源的本地验证。

## 完成标准

一个修改可以交付时，应同时满足以下条件。

- 任务契约和实现入口一致。
- `make check` 通过。
- 相关测试和完整测试通过，或已记录明确的环境阻塞原因。
- 目标后端的构建、安装和导入验证通过。
- 提交归档结构、wheel 名称和版本记录一致。
- 文档中的路径、命令和结果没有失效链接或过期的本地包名。
- Git 状态、未提交修改和未执行的平台动作已向用户说明。
