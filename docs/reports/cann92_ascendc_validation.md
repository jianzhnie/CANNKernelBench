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
