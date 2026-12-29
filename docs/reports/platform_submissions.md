# 平台提交与版本记录

本文记录当前工作区生成的后端归档、源码状态、本地验证结果和已经完成的平台评测。平台返回的结果保存在被 Git 忽略的 `.artifacts` 目录，凭证不会写入报告或归档。

## 源码与运行环境

| 项目 | 记录 |
| --- | --- |
| 代码 commit | `405bf60745784960cd8344e42efe604d83291c22a78b04ffac5d32e26af7871b` |
| 生成时工作区 | packaged source clean，报告文件可在生成后单独更新 |
| `git diff HEAD -- kernel tools/packaging` SHA256 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 目标镜像 | `hyper-parallel-npu:cann9.1.0-torch214` |
| CANN | `9.1.0` |
| Python | `3.12.13` |
| 硬件 | Ascend910 / AArch64 |

归档以 `405bf60745784960cd8344e42efe604d83291c22a78b04ffac5d32e26af7871b` 的打包源代码生成。报告文件在归档生成后可以单独更新，归档中的 `kernel` 源码、构建元数据和 README 与该 commit 一致。

## 版本化归档

三个后端使用独立的 PEP 440 本地版本号，归档均存放在 [`/home/jianzhnie/llmtuner/llm/CANNKernelBench/.artifacts/submission_results/zip`](../../.artifacts/submission_results/zip/)。

| 后端 | wheel 版本 | 归档 | SHA256 | CANN 9.1 构建验证 |
| --- | --- | --- | --- | --- |
| Ascend C | `1.0.2+ascendc.405bf60` | [`cannbench-ascendc-1.0.2+ascendc.405bf60.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.2%2Bascendc.405bf60.zip) | `c73f20886a40f23036b82d02fa7a48b29eb2ebf9410eeb2621f0b8b5fd4f83c4` | 通过，生成 `cann_bench-1.0.2+ascendc.405bf60-py3-none-any.whl` |
| TileLang | `1.0.2+tilelang.405bf60` | [`cannbench-tilelang-1.0.2+tilelang.405bf60.zip`](../../.artifacts/submission_results/zip/cannbench-tilelang-1.0.2%2Btilelang.405bf60.zip) | `579b3f459baf69b15731bf9a1754cea93377b492d94b06a61e254c93b8482d6f` | 通过，生成 `cann_bench-1.0.2+tilelang.405bf60-py3-none-any.whl` |
| Triton-Ascend | `1.0.2+triton.405bf60` | [`cannbench-triton-1.0.2+triton.405bf60.zip`](../../.artifacts/submission_results/zip/cannbench-triton-1.0.2%2Btriton.405bf60.zip) | `08e7a3883e08ac3a6011447e256c6a7318a870cd0691061e3ef60ffb29e2ba57` | 通过，生成 `cann_bench-1.0.2+triton.405bf60-py3-none-any.whl` |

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
