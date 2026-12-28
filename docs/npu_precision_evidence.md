# NPU 精度证据

本文件记录当前工作树的独立 PyTorch golden 与 Ascend NPU 对比结果。验证程序从
`kernelbench/official-tasks` 加载 golden，从 `kernelbench.cann_bench` 加载候选实现，
并在比较前同步 NPU。

## 命令

```bash
docker exec hyper-parallel-cann9.1-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/Ascend-Kernel && \
   export PYTHONPATH=. TASK_QUEUE_ENABLE=0 ASCEND_GLOBAL_LOG_LEVEL=3 && \
   python3 -m kernelbench.tools.benchmarks.validate_npu \
     --levels level1 level2 level3 level4 level5 --max-elements 100000'
```

## 最新结果

```text
pass 148
fail 8
skip 1044
```

失败用例为：

- `level3/conv_2d case=14`
- `level3/depthwise_conv_2d case=12`
- `level3/moe_gating_top_k_softmax case=1`
- `level3/moe_gating_top_k_softmax case=11`
- `level3/moe_gating_top_k_softmax case=16`
- `level3/moe_gating_top_k_softmax case=19`
- `level3/moe_gating_top_k_softmax case=20`

这些失败仍属于未通过的精度证据，不能记为完成。卷积失败集中在宽动态范围
累加，MoE 失败集中在 FP16/BF16 舍入后的并列 top-k 索引选择。

## 覆盖审计

当前后端矩阵由 `backend_matrix.py` 生成：

| 后端 | 原生实现 | reference adapter |
| --- | ---: | ---: |
| Ascend C | 4 | 56 |
| TileLang-Ascend | 5 | 55 |
| Triton-Ascend | 23 | 37 |

因此当前树还没有满足全部 60 个算子在三种后端均为独立实现的要求。
