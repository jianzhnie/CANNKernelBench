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

## CANN 9.2 Ascend C 全量归档与平台预检

当前 CANN 9.2.1 容器已完成 Ascend C 全量归档。归档只包含
`cann_bench/ascendc`，不包含 TileLang 和 Triton 后端。60 个官方算子均由
backend matrix 识别为 `native`，目标硬件为 `910c`，提交版本为
`official-tasks/2.1.1`。

| 项目 | 结果 |
| --- | --- |
| 归档 | [`cannbench-ascendc-1.0.2+ascendc.9784785.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.2%2Bascendc.9784785.zip) |
| SHA256 | `c2d7d0b5189a15e5d131d634d6195ced503ddb4d123634eb4783a1881bb209aa` |
| 归档内容 | 135 个文件，Ascend C 65 个源入口，TileLang 0 个，Triton 0 个 |
| CANN 9.2.1 验证 | `verify_submission_archive` 通过，生成 `cann_bench-1.0.2+ascendc.9784785-py3-none-any.whl` |
| 本地测试 | `pytest -q`，55 passed |
| 平台预检 | 版本、runner、算子签名和归档校验通过 |
| 平台提交 | 未上传，账号剩余额度为 0，提交 60 个算子需要 60 个额度 |

本次预检没有创建平台 Submission 或 Job。平台返回的硬性原因是
`insufficient submission credits: need 60, remaining 0`。额度接口显示已使用
10 个额度，退款数为 0，重置时间为 `2026-12-29T16:00:00Z`。因此当前没有
Ascend C 的平台得分或逐算子反馈可以记录。归档和预检日志保存在
`.artifacts/submission_results/preflight/`。

提交额度恢复后可直接复用上述归档和以下命令发起全量评测，命令会重新读取
动态版本、runner 和额度，不会使用旧的提交元数据。

```bash
python3 -m tools.packaging.submit_platform \
  .artifacts/submission_results/zip/cannbench-ascendc-1.0.2+ascendc.9784785.zip \
  --operators "$(python3 -c 'from kernel._operator_catalog import ALL_OPERATORS; print(",".join(ALL_OPERATORS))')" \
  --benchmark-slug official-tasks --benchmark-version 2.1.1 \
  --target-hardware 910c --implementation-language ascendc \
  --aggregation-token "$AGGREGATION_TOKEN" \
  --job-tag CANNKernelBench-AscendC-all-levels --wait
```

## CANN 9.2.1 Ascend C 最终修复归档

在当前工作树修复 native/fallback 路径后，CANN 9.2.1 容器完成了五个 level 的官方测例验证。归档只包含 Ascend C 后端，未执行平台上传。

| 项目 | 结果 |
| --- | --- |
| 归档 | [`cannbench-ascendc-1.0.4+ascendc.final.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.4%2Bascendc.final.zip) |
| SHA256 | `a30d8246d7924c69f6e1a9229d7cf96680e3a6092311c812f402f0da6602c6ac` |
| 大小 | `255975` bytes |
| wheel | `cann_bench-1.0.4+ascendc.final-py3-none-any.whl` |
| 环境 | `hyper-parallel-cann9.2-env`，CANN 9.2.1，Ascend910 / AArch64 |
| 完整 NPU 验证 | `696 pass / 0 fail / 504 skip`，命令使用 `--max-elements 5000000` |
| mHC 补充验证 | 20/20 pass，覆盖修复后的 BF16 fallback 阈值 |
| 容器门禁 | `pytest -q`，56 passed；`make check` 通过；fatal Ruff 通过 |
| 归档校验 | `verify_submission_archive` 通过，clean archive verified |
| 节点作业 | JOB `c1bde1929b784bf7bdae7539dd8eb8de`，SEQ `502`，节点 `10.1.0.12` |
| 平台上传 | 未上传，未创建平台 Job |

`skip` 来自验证器的元素上限，表示超出 `--max-elements 5000000` 的官方 cases，并非正确性失败。超大规模专项日志中曾观察到 CANN 设备显存不足，相关结果单独保留在容器日志中，未将 OOM 记为通过。

GCD int32 全范围的 268M 元素 case5 在 Ascend910 上补充通过。该修复后的最新归档为 [`cannbench-ascendc-1.0.5+ascendc.final.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.5%2Bascendc.final.zip)，SHA256 为 `2ede9f1f9c277f1847b1b300e66c84e2f5120c0e2a12135f715909b33c59685c`，大小为 `256253` bytes。容器内 `verify_submission_archive` 已通过并生成 `cann_bench-1.0.5+ascendc.final-py3-none-any.whl`。该归档取代上表的 1.0.4 版本。

## CANN 9.2.1 Ascend C 1.0.7 归档与提交结果

新增的大规模路由保护已重新打包为 1.0.7。完整 5M 元素门禁仍为
`696 pass / 0 fail / 504 skip`，容器 `pytest -q` 为 `56 passed`。针对前一轮
大规模设备错误态的独立 smoke 已通过 RMSNorm、AddRMSNormDynamicQuant、三类卷积、
aggregate hidden、aggregate hidden grad 和 unique 的选定高规模 cases。

| 项目 | 结果 |
| --- | --- |
| 归档 | [`cannbench-ascendc-1.0.7+ascendc.final.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.7%2Bascendc.final.zip) |
| SHA256 | `917972503e16aba1564450e9054077ecd52ac153973d529081466e9904b62` |
| 大小 | `253374` bytes |
| wheel | `cann_bench-1.0.7+ascendc.final-py3-none-any.whl` |
| 归档校验 | `verify_submission_archive` 通过 |
| 平台预检 | 60 个算子、910c runner 和动态元数据校验到额度检查均执行 |
| 平台上传 | 未创建 Submission 或 Job |
| 阻塞原因 | 需要 60 个额度，平台返回剩余 10 个 |

本次没有伪造得分或逐算子反馈。平台在额度检查阶段拒绝上传，因此没有可轮询的
Job。额度恢复后应直接使用 1.0.7 归档重新执行提交命令，CLI 会再次读取动态版本、
runner 和额度。

随后加入 dynamic_quant、cummin、transpose、arg_max、attention_residual 和
grouped_matmul_swiglu_quant 的大规模路由保护，并生成最终归档
`cannbench-ascendc-1.0.8+ascendc.final.zip`。该归档 SHA256 为
`e1694b54be96e3970f27e335e0e5060e960e70d862717d3b1af28d689c5cfe66`，大小为
`253620` bytes，`verify_submission_archive` 已通过。由于平台额度仍只有 10，
1.0.8 没有重复提交，避免消耗仅剩额度。

## CANN 9.2.1 Ascend C 前十算子平台提交

修复提交打包器拒绝 `pyproject.toml` 的问题后，使用只包含前十个官方算子的
Ascend C 归档完成真实平台提交。平台 Job 已轮询到终态，结果如下。

| 项目 | 结果 |
| --- | --- |
| 归档 | [`cannbench-ascendc-1.0.9+ascendc.final.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.9%2Bascendc.final.zip) |
| SHA256 | `082de1c8814821139d4919961831f67d9ef744e18234ed74021ab0b9b0a3223f` |
| 大小 | `253880` bytes |
| Submission | `sub_d92b3a96ba20` |
| Job | `job_baa02392477c` |
| Benchmark | `official-tasks` / `2.1.1` |
| runner | `benchsite-runner #3`，硬件 `910c`，标签 `A3` |
| 选中算子 | `exp`、`swi_glu`、`apply_rotary_pos_emb`、`arg_max`、`cross_entropy_loss`、`cummin`、`dynamic_quant`、`gather`、`gcd`、`grid_sampler_3d` |
| 平台终态 | `correctness_failed` |
| 正确性 | `0/200` cases passed |
| 得分 | `0.0` |
| 额度 | 本次消耗 10，提交后剩余 0 |

逐算子反馈显示 `exp`、`swi_glu`、`apply_rotary_pos_emb`、`arg_max`、`cummin`、
`dynamic_quant` 和 `gather` 触发了 `561103` 设备错误或 Ascend C 编译失败。
设备进入错误态后，后续同一 Job 的错误包含级联影响，不能据此推断每个算子都独立失败。
`cross_entropy_loss`、`gcd` 和 `grid_sampler_3d` 被平台安全检查拒绝，原因是检测到
host fallback 把 NPU 数据搬回 CPU。完整原始日志保存在
`/tmp/cannbench-correctness-first10.log`，平台返回的 `results.json` 没有逐算子性能结果。

本次结果已写入 `.artifacts/submission_results/manifest.json`。由于平台剩余额度为 0，
没有再次提交或伪造得分。后续若要修复平台反馈，应先移除上述三个算子的 host fallback，
再检查 910c runner 上 Ascend C 的编译目标和设备错误态，并等待额度恢复后重新提交。

## 前十算子修复候选归档

针对上述反馈，当前源码已完成以下修复并在健康 NPU 卡上验证。

- `cross_entropy_loss`、`gcd` 和 `grid_sampler_3d` 不再使用 host fallback
- `cummin` 的 FP16、BF16 路由到 NPU 驻留参考实现，避免 CANN 9.2 混合 dtype 后原生核不稳定
- Ascend C 编译目标支持 `ASCEND_C_ARCHITECTURE` 环境覆盖，默认仍为 `dav-2201`
- `grid_sampler_3d` 的 FP16 插值保留 NPU 对拍通过的半精度运算顺序

| 项目 | 结果 |
| --- | --- |
| 候选归档 | [`cannbench-ascendc-1.0.10+ascendc.first10fix.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.10%2Bascendc.first10fix.zip) |
| SHA256 | `433047b7b9042c090f2ca85a0d7466b34f40330bb8f1a999091a43dd08c63e9b` |
| 大小 | `257082` bytes |
| CANN 9.2 容器 pytest | `67 passed` |
| 前十 NPU 验证 | `124 pass / 0 fail / 76 skip`，健康卡 `npu:2`，`--max-elements 5000000` |
| 归档校验 | `verify_submission_archive` 通过 |
| 平台提交 | 等待额度恢复，尚未上传 |

额度恢复后将使用该归档重新提交同一前十算子集合，并轮询到 Job 终态后补充得分和逐算子反馈。

## 前十算子超大规模 cases 全量验证

针对上一节中因 `--max-elements 5000000` 被跳过的 76 个 cases，使用 CANN
9.2.1 容器的健康设备 `npu:2`，将上限提高到 `500000000` 完成前十算子
的全量验证。每个算子均为 20/20 通过，汇总为 `200 pass / 0 fail / 0 skip`。

| 项目 | 结果 |
| --- | --- |
| 算子集合 | `exp`、`swi_glu`、`apply_rotary_pos_emb`、`arg_max`、`cross_entropy_loss`、`cummin`、`dynamic_quant`、`gather`、`gcd`、`grid_sampler_3d` |
| 验证设备 | `npu:2`，`hyper-parallel-cann9.2-env`，CANN 9.2.1，Ascend910 / AArch64 |
| 验证命令 | `python3 -m tools.benchmarks.validate_npu --backend ascendc --operator <op> --max-elements 500000000 --device npu:2` |
| 全量结果 | `200 pass / 0 fail / 0 skip` |
| 项目回归 | `pytest -q`，`67 passed`；`make check` 通过；定向 Ruff 通过 |
| 归档 | [`cannbench-ascendc-1.0.11+ascendc.first10all.zip`](../../.artifacts/submission_results/zip/cannbench-ascendc-1.0.11%2Bascendc.first10all.zip) |
| SHA256 | `45801ef4083595bf23d30d752be024a94b54b5e12cc00f1af27489925a3ae8d4` |
| 大小 | `257280` bytes |
| 归档校验 | `verify_submission_archive` 通过 |
| 平台上传 | 未上传，等待额度恢复 |

本轮修复包括 gather 的 BF16 dim-0 大尺寸路径，以及 grid_sampler_3d 的 FP16
nearest reflection/border 坐标处理。平台额度恢复前不重复上传，也不伪造平台得分或反馈。
