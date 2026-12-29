# 平台提交与版本记录

本文记录当前工作区生成的后端归档、源码状态、本地验证结果和已经完成的平台评测。平台返回的结果保存在被 Git 忽略的 `.artifacts` 目录，凭证不会写入报告或归档。

## 源码与运行环境

| 项目 | 记录 |
| --- | --- |
| 代码 commit | `a3d0ff3f6653b0df0f52ff4fc4f4b98a5fcb8e9102b4033ac4f84451b972d40e` |
| 生成时工作区 | dirty，包含未提交的代码、测试和文档修改 |
| `git diff HEAD -- kernel tools/packaging` SHA256 | `09593e750f9a6c00484e7e2c03f7a7973440b9621b381ffca37b8110a2bee323` |
| 目标镜像 | `hyper-parallel-npu:cann9.1.0-torch214` |
| CANN | `9.1.0` |
| Python | `3.12.13` |
| 硬件 | Ascend910 / AArch64 |

归档以当前工作区快照生成。由于工作区在 `a3d0ff3` 之后仍有修改，复现时需要同时使用该 commit 和上表的 diff SHA256。

## 版本化归档

三个后端使用独立的 PEP 440 本地版本号，归档均存放在 [`/home/jianzhnie/llmtuner/llm/CANNKernelBench/.artifacts/submission_results/zip`](../../.artifacts/submission_results/zip/)。

| 后端 | wheel 版本 | 归档 | SHA256 | CANN 9.1 构建验证 |
| --- | --- | --- | --- | --- |
| Ascend C | `1.0.2+ascendc.a3d0ff3` | [`cannbench-ascendc-1.0.2+ascendc.a3d0ff3.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.2%2Bascendc.a3d0ff3.zip) | `305a3001c69cd0cd4bf0a2d9120304ed70c8ba2ab9497959d51b359bfd1bf06e` | 通过，生成 `cann_bench-1.0.2+ascendc.a3d0ff3-py3-none-any.whl` |
| TileLang | `1.0.2+tilelang.a3d0ff3` | [`cannbench-tilelang-1.0.2+tilelang.a3d0ff3.zip`](../../.artifacts/submission_results/zip/cannbench-tilelang-1.0.2%2Btilelang.a3d0ff3.zip) | `9311f9e07dedbd7b8094be83b57f025b23ca172dea021a2ad4d13fa377e221a4` | 通过，生成 `cann_bench-1.0.2+tilelang.a3d0ff3-py3-none-any.whl` |
| Triton-Ascend | `1.0.2+triton.a3d0ff3` | [`cannbench-triton-1.0.2+triton.a3d0ff3.zip`](../../.artifacts/submission_results/zip/cannbench-triton-1.0.2%2Btriton.a3d0ff3.zip) | `25865fc6f3db5dbccab726aee1b1c134f7b491377b913624b96e0da5d47ac5cd` | 通过，生成 `cann_bench-1.0.2+triton.a3d0ff3-py3-none-any.whl` |

归档还通过了 ZIP 安全检查和基于 `tasks/*/proto.yaml` 的公开参数名预检。预检专门避免把后端模块之外的 `torch` 参考实现误当成提交入口。

## 已完成的平台评测

当前唯一完成的平台 Job 是之前的 Triton 批次。它评测的是修正公开参数名之前的 `cannbench-triton-all-levels.zip`，不是上表新生成的版本化归档。

| 项目 | 平台返回值 |
| --- | --- |
| submission | `sub_4c1dad20b730` |
| job | `job_4f53d2cf9b23` |
| Benchmark | `official-tasks` / `2.1.1` |
| 目标硬件 | `910c` |
| 实现语言 | `triton_ascend` |
| Runner | `benchsite-runner #2` |
| 算子数 | 10 |
| 终态 | `correctness_failed` |
| 平台返回得分 | `59.84938142847897` |
| 正确性结果 | `35/200` 用例通过 |
| 失败阶段 | `correctness` |
| 平台错误 | `correctness check failed: 35/200 cases passed` |
| 排队时间 | `2026-12-29T05:19:21.710230` |
| 完成时间 | `2026-12-29T05:31:43.680919` |

评测细节显示 `dynamic_quant` 和 `gather` 各有 `0/20` 用例通过，原因是旧归档的公开函数拒绝平台传入的 `x` 关键字。当前工作区已按各自 `proto.yaml` 修正参数名，并重新生成了 Triton 归档。`apply_rotary_pos_emb` 通过 `14/14`，`arg_max` 通过 `10/10`，`cross_entropy_loss` 通过 `1/2`。平台结果接口返回的 `results.json` 内容为 `{"results": null}`，因此报告中的得分以 Job summary 的 `result_score` 为准。

平台返回摘要和诊断信息已同步写入 [`manifest.json`](../../.artifacts/submission_results/manifest.json)。当前工作区不再保留该历史 Job 的原始响应文件，因此这里不提供失效的日志链接。

## 提交额度与后续状态

本次查询到平台额度已用 10，剩余 0，退款数 0。由于额度耗尽，当前修正后的 Triton 归档以及 AscendC、TileLang 归档都没有再次提交平台。它们已经完成 CANN 9.1 容器构建、安装、入口导入和本地契约预检，但尚无新的平台分数。

完整机器可读清单见 [`manifest.json`](../../.artifacts/submission_results/manifest.json)。
