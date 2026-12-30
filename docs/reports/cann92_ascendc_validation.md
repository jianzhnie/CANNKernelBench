# CANN 9.2.1 Ascend C 验证记录

## 环境

本报告记录容器 `hyper-parallel-cann9.2-env`（ID 前 12 位为 `9e8b8fde0d9`）中的实测结果。容器实际环境清单见 [`docker_env.md`](../../docker_env.md)。

| 项目 | 实测值 |
| --- | --- |
| CANN | 9.2.1，`/usr/local/Ascend/cann-9.2.1` |
| Python | 3.12.16 |
| torch / torch_npu | 2.14.0+cpu / 2.14.0 |
| triton-ascend / Triton 发行包 | 3.2.1 / 3.5.0 |
| `import triton; triton.__version__` | 3.2.0 |
| 芯片 | 4 个 `Ascend910`，健康状态为 `OK` |
| `torch.npu.is_available()` | `True` |
| 编译与分析工具 | `bisheng`、`msprof`、`npu-smi` 可用 |

容器探测到 Python 3.12.16，Triton 发行包为 3.5.0，而导入后的 `triton.__version__` 为 3.2.0。本报告同时保留这两个 Triton 版本字段，避免把发行包版本和运行时版本混为一谈。

## 入口冒烟

执行命令如下。

```bash
docker exec hyper-parallel-cann9.2-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && \
   export TASK_QUEUE_ENABLE=0 ASCEND_GLOBAL_LOG_LEVEL=3 && \
   python -m tools.benchmarks.native_smoke \
     --backends ascendc --max-elements 5000000'
```

结果覆盖 60 个 Ascend C 入口。

| 结果 | 数量 |
| --- | ---: |
| PASS | 39 |
| FAIL | 4 |
| SKIP | 17 |

跳过项是首个 case 的估算元素数超过 5,000,000，不计入通过。失败项如下。

| 算子 | 现象 |
| --- | --- |
| `dynamic_mx_quant` | `aclnnInplaceCopy` 返回错误码 `561103` |
| `roi_align` | 46.2% 元素超过 `0.002` 绝对或相对误差门限 |
| `selective_scan` | 2 个元素超过 `0.002` 误差门限，最大绝对误差 `0.00390625` |
| `weight_quant_batch_matmul` | 211 / 2048 元素超过误差门限，最大绝对误差 `0.1875` |

完整冒烟日志位于 `.artifacts/cann92/ascendc_native_smoke.log`。

## NPU 精度验证

在 100,000 元素上按所有 Level 运行以下批次。

```bash
docker exec hyper-parallel-cann9.2-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && \
   export TASK_QUEUE_ENABLE=0 ASCEND_GLOBAL_LOG_LEVEL=3 && \
   python -m tools.benchmarks.validate_npu \
     --backend ascendc --levels level1 level2 level3 level4 level5 \
     --max-elements 100000'
```

该批次覆盖全部 Level 1–5，结果如下。

| 结果 | case 数量 |
| --- | ---: |
| PASS | 156 |
| FAIL | 0 |
| SKIP | 1044 |

跳过项是 case 估算元素数超过 100,000，不计入通过。完整日志位于 `.artifacts/cann92/ascendc_validate_npu_100k.log`。

另外尝试了 `--max-elements 5000000` 的大批次。该批次完成到 `level3/categorical_embedding_bag` 后停止推进。该用例在 5,000,000 元素上把四张卡的 HBM 占用推到约 63–64 GiB / 卡，进程被中断以避免影响后续验证。原始日志保留在 `.artifacts/cann92/ascendc_validate_npu_5m.log`，不能把它解释为全量精度通过。

冒烟测试已经对全部 60 个入口完成调用级覆盖。100,000 元素批次提供了稳定的低资源精度基线，超过该上限的 1044 个 case 仍需要在更充足的资源上分批运行。

## 配置差异

`config/hardware_910c.yaml` 已更新为 CANN 9.2.1，仍保留项目的 `Ascend910C` / `910c` 目标标签和 A3 架构约束。容器实际探测到的设备标签是 `Ascend910`，配置的 `expected_chip_names` 同时接受 `Ascend910C` 和 `Ascend910`，因此本报告单独记录实际设备标签，不把它改写成 910C 设备证据。

## 本轮 Ascend C 性能优化

本轮只晋级经过精度验证的四个改动，源码仍保持独立 Ascend C C++ kernel。

| 算子 | 优化路径 | 实测结果 |
| --- | --- | --- |
| `rms_norm` | 宽度不超过 2048 时使用 VECCALC 归约和向量乘法，尾部按八 lane 补齐 | `(256, 2048)` FP16 约 `0.16–0.21 ms`，`max_abs=1.953e-3` |
| `dynamic_quant` | 对齐宽度使用 `Abs + ReduceMax`，INT8 舍入保留标量路径 | `1024×1024` FP16 `26.024 ms`，此前标量基线 `33.613 ms` |
| `attention_residual` | BF16 对齐宽度使用五个 VECCALC 缓冲区，FP16 使用 score-cache 标量路径 | 官方 case 1/3/5 的 `max_abs` 为 `0`、`4.88e-4`、`0`，当前 case 1 中位延迟 `17.91 ms` |
| `moe_gating_top_k_softmax` | 每行只计算一次最大值和 softmax 分母，保留 top-k 顺序和 tie-break | 官方首测中位延迟 `1072.63 µs`，标量基线 `1584.24 µs`，提升约 `32.3%`，level3 对拍 `103 pass / 0 fail` |

所有 timing 都在 `hyper-parallel-cann9.2-env`、CANN 9.2.1、`TASK_QUEUE_ENABLE=0` 下完成，包含预热和同步。设计、原始 timing 和逐 case 对拍记录保存在 `.artifacts/rsi/rms_norm/vector_design/`、`.artifacts/rsi/dynamic_quant/vector_design/`、`.artifacts/rsi/attention_residual/vector_design/` 和 `.artifacts/rsi/moe_gating_top_k_softmax/vector_design/`。

评估过 `tensor_program_vm` 的向量化候选，但 Level 5 对拍出现 19 个失败，已回退到标量实现。`nms` 和 `lstm` 当前实现存在排序依赖或矩阵乘瓶颈，未晋级未经工作区级验证的改动。

`msprof` 尝试因容器 profiling 权限返回 `Operation not permitted`，因此本轮只报告同步重复 timing，不把 profiler 结果作为性能证据。

## 当前 Ascend C 本地评分与性能汇总

在 CANN 9.2.1 容器中使用 `tools/rsi/score_cannbench_local.py` 检查当前 Ascend C 测量表。当前工作区没有平台对齐的 `baseline_us` 和 `hardware_us` 锚点，因此评分结果为 `local_hap_score=UNDETERMINED`，脚本输出 `local_target_reached=false reason=reference_invalid`。旧的 `score_all_local.py` 诊断值 `9421.243` 不属于当前 HAP 评分口径。

### 平台锚点子集复核

历史成功 Job `job_f8364340e558` 的 Exp 结果逐 case 返回了平台
`baseline_perf_us` 和 `t_hw_us`，两者均标记为 `metadata/910c.json`。这些值已
导出到 `.artifacts/rsi/platform/official_tasks_2.1.1_910c_exp_baseline_hardware.tsv`。
在同一 CANN 9.2.1 容器重新测量 Ascend C Exp 的 20 个公开 case，并用这些平台
锚点合并得到
`.artifacts/rsi/platform/current_ascendc_exp_910c_measurements_910c.tsv`。

```text
weight_profile=2
perf_metric=eq3
local_hap_score=33.657054
local_target=10000 target_reached=false
platform_target=8000
```

该数值是 20 个 Exp case 的有效 HAP 子集分数，不是 60 算子的全量分数。其余
59 个算子的真实平台锚点仍需平台 benchmark bundle 权限或新的正式 Ascend C
Job，不能用旧版 CPU/NPU 诊断值替代。

首测元素上限为 100,000，60 个算子中 8 个完成同步计时，52 个因首测规模超过上限跳过。逐算子结果见 `.artifacts/rsi/current_ascendc_performance_summary.md`，原始 TSV 见 `.artifacts/rsi/current_ascendc_benchmark_100k.tsv`。
