# CANNBench CLI 接入指南

> 来源：[CANNBench CLI 接入指南](https://cannbench.com/docs/cli)
> 整理日期：2026-12-29。版本、接口和可用硬件均为动态信息，提交前必须重新查询。

## 1. 适用场景

CANNBench CLI 通过 Bash 脚本直接调用 BenchSite REST API，提交算子 ZIP 并轮询评测结果。它适合以下场景：

- CI/CD 流水线自动提交。
- 不希望配置 MCP 的环境。
- 需要使用标准 `curl` 和 Shell 脚本接入。

CLI 接入需要先在 [CANNBench 账户页](https://cannbench.com/account)生成 Token，并导出为环境变量：

```bash
export CANN_BENCH_TOKEN='your-token'
```

不要将真实 Token 写入代码仓库、脚本文件或 CI 日志。

## 2. CLI 工作流程

```mermaid
flowchart TD
    A[生成 CANNBench Token] --> B[导出 CANN_BENCH_TOKEN]
    B --> C[准备包含 build.sh 的 ZIP]
    C --> D[运行提交脚本]
    D --> E[获得 job_id]
    E --> F[运行结果轮询脚本]
    F --> G[保存 job、日志和评测产物]
```

## 3. 提交配置

CLI 页面生成脚本时可以配置以下字段：

| 配置项 | 说明 |
|---|---|
| 评测集 | 选择目标 Benchmark，脚本中对应 `benchmark_slug` |
| 目标硬件 | 从 `/api/meta/runners` 返回的在线硬件中选择，不要把历史默认值写死 |
| 提交标签 | 写入 `job_tag`，用于标记本次运行 |
| 团队聚合码 | 写入 `aggregation_token`，用于榜单方案聚合 |
| 私有提交 | 写入 `is_private=true`，启用后提交不在公开页面展示 |

页面生成的脚本会把这些配置固化为默认值，也可以在运行时通过参数覆盖提交 ZIP 和评测集。

## 4. 前置条件

### 4.1 Token

在 CANNBench 账户页生成 Token，然后在当前 Shell 中设置：

```bash
export CANN_BENCH_TOKEN='cnb_...'
export CANN_BENCH_AGGREGATION_TOKEN='your-aggregation-token'
```

提交工具也可以直接从环境文件加载这两个变量。环境文件只应保存在本机或 CI Secret 中，不能提交到 Git。

```bash
set -a
source /secure/path/cannbench.env
set +a
```

提交脚本会检查 Token 和聚合码是否为空。任一未设置时会直接退出，不会发起请求。

### 4.2 提交 ZIP

提交文件必须是存在的 ZIP，并且应满足 CANNBench 的提交布局要求：

- ZIP 根目录必须包含 `build.sh`。
- 建议基于 `cann-bench/examples` 中的示例工程准备提交。
- Runner 会在 NPU 环境中执行 `build.sh`，安装生成的 wheel，然后运行评测。

更完整的 ZIP 格式、目录布局和安全限制见 [提交校验文档](https://cannbench.com/docs/submission-validation)。

## 5. 提交脚本

### 5.1 推荐用法

```bash
python3 -m tools.packaging.build_submission_archive \
  --backend triton \
  --package-version '1.0.2+triton.<commit>' \
  --output /tmp/cannbench-triton.zip

python3 -m tools.packaging.submit_platform \
  /tmp/cannbench-triton.zip \
  --operators exp,swi_glu,apply_rotary_pos_emb \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN \
  --target-hardware 910c \
  --implementation-language triton_ascend \
  --job-tag CANNKernelBench-Triton \
  --wait \
  --run-dir /tmp/cannbench-runs/triton
```

该工具会在上传前检查 ZIP 根目录、符号链接、构建产物、公开接口、算子名称和本地 `proto.yaml` 参数名，然后读取当前 Benchmark 版本、在线 Runner 与剩余额度。参数名检查可以在消耗提交额度前发现 `x` 与 `input` 这类关键字不一致。`--wait` 会轮询到终态，并把 `submission.json`、`job.json`、`logs.json`、`results.json` 和 `artifacts.json` 保存到 `--run-dir`。

选中算子会消耗对应数量的提交额度。先提交少量原生算子验证环境，再按剩余额度分批提交。工具默认不强制私有提交，首次验证可以增加 `--is-private`。

### 5.2 按后端生成提交包

打包器会把本地 `kernel/` 转换为归档中的 `cann_bench/`，重写 `cann_bench/__init__.py` 只暴露所选后端的实现，并同步改写 wheel 元数据和 `build.sh` 的产物匹配规则。这样平台的接口发现、wheel 名称和提交语言保持一致。

| 后端 | 打包参数 | `implementation_language` | 目标环境要求 |
|---|---|---|---|
| Ascend C | `--backend ascendc` | `ascendc` | CANN、`bisheng` 和目标 NPU |
| TileLang | `--backend tilelang` | `tilelang` | CANN、TileLang-Ascend 和目标 NPU |
| Triton-Ascend | `--backend triton` | `triton_ascend` | CANN、Triton-Ascend 和目标 NPU |

Ascend C 示例：

```bash
python3 -m tools.packaging.build_submission_archive \
  --backend ascendc \
  --output /tmp/cannbench-ascendc.zip
python3 -m tools.packaging.submit_platform \
  /tmp/cannbench-ascendc.zip \
  --operators exp,swi_glu,gcd,arg_max \
  --implementation-language ascendc \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN \
  --job-tag CANNKernelBench-AscendC \
  --wait
```

TileLang 示例：

```bash
python3 -m tools.packaging.build_submission_archive \
  --backend tilelang \
  --output /tmp/cannbench-tilelang.zip
python3 -m tools.packaging.submit_platform \
  /tmp/cannbench-tilelang.zip \
  --operators exp,swi_glu,rms_norm,softmax,transpose \
  --implementation-language tilelang \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN \
  --job-tag CANNKernelBench-TileLang \
  --wait
```

Triton-Ascend 示例：

```bash
python3 -m tools.packaging.build_submission_archive \
  --backend triton \
  --output /tmp/cannbench-triton.zip
python3 -m tools.packaging.submit_platform \
  /tmp/cannbench-triton.zip \
  --operators exp,swi_glu,apply_rotary_pos_emb \
  --implementation-language triton_ascend \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN \
  --job-tag CANNKernelBench-Triton \
  --wait
```

`selected_operators` 应优先填写对应后端的 `NATIVE_OPERATORS`。需要提交参考适配路径时，必须先确认该后端在目标 Runner 上的行为和性能符合预期。可以使用 `python3 -m tools.benchmarks.backend_matrix --json` 查看当前后端覆盖状态。

需要长期保存归档时，把 `--output` 指向 `.artifacts` 并使用包含短 commit 的 `--package-version`。例如 `1.0.2+tilelang.a3d0ff3`。归档 SHA256、源码 commit、Job ID 和得分统一记录到 [平台提交与版本记录](../reports/platform_submissions.md)。

### 5.3 请求内容

脚本向以下接口发起 `POST` 请求：

```text
POST https://cannbench.com/api/submissions
```

请求使用 `multipart/form-data`，并携带以下字段：

| 字段 | 说明 |
|---|---|
| `file` | 提交 ZIP |
| `source` | 固定为 `cli` |
| `benchmark_slug` | 评测集 slug |
| `benchmark_version` | 当前 API 返回的可接受版本 |
| `target_hardware` | 目标硬件，例如 `910c` |
| `implementation_language` | 后端枚举，例如 `ascendc`、`tilelang` 或 `triton_ascend` |
| `selected_operators` | JSON 字符串，例如 `["exp"]` |
| `job_tag` | 本次评测标签 |
| `aggregation_token` | 榜单方案聚合码 |
| `is_private` | 是否私有提交 |

认证方式是：

```http
Authorization: Bearer $CANN_BENCH_TOKEN
```

### 5.4 手工 `curl` 模板

```bash
#!/usr/bin/env bash
set -euo pipefail

# 用法：bash benchsite-submit.sh [submission.zip] [benchmark_slug]

if [[ -z "${CANN_BENCH_TOKEN:-}" ]]; then
  echo "CANN_BENCH_TOKEN is unset or empty." >&2
  echo "请先生成 Token 并执行：export CANN_BENCH_TOKEN='<your-token>'" >&2
  exit 1
fi

BENCHSITE_URL='https://cannbench.com'
SUBMISSION_ZIP="${1:-submission.zip}"
DEFAULT_BENCHMARK_SLUG='official-tasks'
BENCHMARK_SLUG="${2:-$DEFAULT_BENCHMARK_SLUG}"
TARGET_HARDWARE="${TARGET_HARDWARE:?请先设置当前在线硬件，例如 910c}"
IMPLEMENTATION_LANGUAGE="${IMPLEMENTATION_LANGUAGE:?请先设置后端枚举，例如 triton_ascend}"
SELECTED_OPERATORS="${SELECTED_OPERATORS:?请先设置 JSON 算子列表，例如 [\"exp\"]}"
JOB_TAG='Agent CLI'
AGGREGATION_TOKEN="${CANN_BENCH_AGGREGATION_TOKEN:-}"
PRIVATE_SUBMISSION=false

# 聚合码必须使用页面当前生成或授权加入的值，不要把示例文本提交到平台。

if [[ -z "$BENCHMARK_SLUG" ]]; then
  echo "benchmark slug is required." >&2
  echo "usage: $0 [submission.zip] [benchmark_slug]" >&2
  exit 1
fi

if [[ -z "$AGGREGATION_TOKEN" ]]; then
  echo "CANN_BENCH_AGGREGATION_TOKEN is unset or empty." >&2
  echo "请先设置有权限的聚合码。" >&2
  exit 1
fi

if [[ ! -f "$SUBMISSION_ZIP" ]]; then
  echo "submission zip not found: $SUBMISSION_ZIP" >&2
  exit 1
fi

response_file="$(mktemp)"
trap 'rm -f "$response_file"' EXIT

http_status="$(curl -sS -o "$response_file" -w "%{http_code}" \
  -X POST "${BENCHSITE_URL%/}/api/submissions" \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@${SUBMISSION_ZIP}" \
  -F "source=cli" \
  -F "benchmark_slug=${BENCHMARK_SLUG}" \
  -F "benchmark_version=${BENCHMARK_VERSION:?请先设置当前可接受版本}" \
  -F "target_hardware=${TARGET_HARDWARE}" \
  -F "implementation_language=${IMPLEMENTATION_LANGUAGE}" \
  -F "selected_operators=${SELECTED_OPERATORS}" \
  -F "job_tag=${JOB_TAG}" \
  -F "aggregation_token=${AGGREGATION_TOKEN}" \
  -F "is_private=${PRIVATE_SUBMISSION}")"

if [[ "$http_status" -lt 200 || "$http_status" -ge 300 ]]; then
  echo "submission failed: HTTP $http_status" >&2
  cat "$response_file" >&2
  exit 1
fi

cat "$response_file"
```

脚本成功后，响应中会包含任务 ID。记录该 `job_id`，或改用 `submit_platform --wait` 自动轮询。

手工模板只用于排查 API 字段问题。日常提交应优先使用仓库内的 `tools.packaging.submit_platform`，避免遗漏版本、额度和 ZIP 安全检查。

## 6. 结果轮询

### 6.1 推荐用法

```bash
python3 -m tools.packaging.submit_platform \
  /tmp/cannbench-triton.zip \
  --operators exp,swi_glu \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN \
  --wait \
  --run-dir /tmp/cannbench-runs/triton
```

`submit_platform` 会：

1. 每 10 秒请求一次任务状态。
2. 将任务摘要保存为 `--run-dir/job.json`。
3. 任务结束后保存日志到 `logs.json`。
4. 保存评测产物索引到 `artifacts.json`。
5. 返回非零退出码表示任务不是 `succeeded`。

脚本不把 Token 写入结果文件。平台返回的完整 JSON 仍可能包含账户元数据，运行目录必须保持在 Git 忽略路径中。

### 6.2 任务状态接口

轮询使用以下接口：

```text
GET https://cannbench.com/api/jobs/<job_id>
```

任务结束后还会请求：

```text
GET https://cannbench.com/api/jobs/<job_id>/logs
GET https://cannbench.com/api/jobs/<job_id>/artifacts
```

### 6.3 终态

页面脚本将以下状态视为终态：

```text
succeeded
validation_failed
prepare_failed
compile_failed
correctness_failed
performance_failed
archive_failed
timed_out
infra_error
canceled
cancelled
failed
```

## 7. 失败处理与排查

### 7.1 Token 未设置

现象：

```text
CANN_BENCH_TOKEN is unset or empty.
```

处理：

```bash
export CANN_BENCH_TOKEN='<your-token>'
```

### 7.2 ZIP 文件不存在

现象：

```text
submission zip not found: <path>
```

处理：确认脚本参数指向真实存在的 ZIP 文件：

```bash
ls -lh submission.zip
python3 -m tools.packaging.submit_platform submission.zip \
  --operators exp \
  --aggregation-token-env CANN_BENCH_AGGREGATION_TOKEN
```

### 7.3 HTTP 非 2xx

提交脚本会输出 HTTP 状态码和服务端响应内容。重点检查：

- Token 是否有效。
- Benchmark slug 是否正确。
- 聚合码是否有权限。
- 目标硬件是否可用。
- 站点是否处于维护状态。
- 当前用户是否达到额度或活跃任务上限。

### 7.4 任务长期排队

首先检查目标硬件是否有在线 Runner。目标硬件没有可用 Runner 时，任务可能持续处于排队状态。

### 7.5 SHA-256 去重

控制平面会按 ZIP 内容的 SHA-256 去重。上传内容完全相同的 ZIP 时，服务端可能直接返回已有提交，不会创建新的评测任务。需要新建提交时，应修改 ZIP 内容后重新上传。

## 8. 自动化集成建议

### 8.1 CI/CD 中的安全做法

- 将 `CANN_BENCH_TOKEN` 存入 CI Secret。
- 不在脚本中硬编码真实 Token。
- 禁止在日志中打印完整 Authorization 请求头。
- 将 `job.json`、`logs.json` 和 `artifacts.json` 作为构建产物保存。
- 对 HTTP 状态码和任务终态执行失败判断。
- 对 `validation_failed`、`compile_failed`、`correctness_failed` 和 `performance_failed` 分别记录原因。

### 8.2 建议的流水线步骤

```text
构建提交工程
  → 检查 build.sh 和 ZIP 布局
  → 执行 tools.packaging.submit_platform --wait
  → 归档 job.json、logs.json、artifacts.json
  → 根据最终状态和得分决定流水线结果
```

## 9. 与 MCP 接入的区别

| 方式 | 适合场景 | 接入形式 |
|---|---|---|
| CLI | CI/CD、脚本化任务、简单手动操作 | Bash + `curl` + REST API |
| MCP | AI Agent 自动获取任务描述、提交、查询和分析 | 本地 stdio MCP 适配层 |

CLI 只负责脚本化调用 API。算子源码布局、ZIP 校验、构建、精度和性能评测仍由 CANNBench 及 Runner 负责。

## 10. 相关链接

- [CANNBench CLI 接入指南](https://cannbench.com/docs/cli)
- [CANNBench 账户页](https://cannbench.com/account)
- [CANNBench 提交页面](https://cannbench.com/submit)
- [提交校验与评测约束](https://cannbench.com/docs/submission-validation)
- [CANNBench 仓库](https://gitcode.com/cann/cann-bench)
- [CANNBench 示例代码](https://gitcode.com/cann/cann-bench/tree/master/examples)
