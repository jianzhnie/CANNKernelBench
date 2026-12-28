# 后端覆盖与 NPU 精度

当前工作树的三后端覆盖矩阵与 Ascend NPU 精度对拍结果。

## 后端覆盖矩阵

由 `backend_matrix.py` 从源码元数据生成，不从 PyTorch 参考反推。跑测前在 CANN 容器内运行：

```bash
python3 -m tools.benchmarks.backend_matrix           # 查看矩阵
python3 -m tools.benchmarks.backend_matrix --strict  # 完成门禁
```

- `native`：有后端专属实现入口，仍需 NPU 精度与性能证据才验证通过。
- `reference_adapter`：围绕 PyTorch 契约的 NPU 可执行适配，不能计入三后端结果。
- `missing`：无可调用路径。

| 后端 | 原生实现 | reference adapter |
| --- | ---: | ---: |
| Ascend C | 4 | 56 |
| TileLang-Ascend | 5 | 55 |
| Triton-Ascend | 23 | 37 |

结论：尚未满足「60 个算子在三种后端均为独立实现」。

## NPU 精度证据

从 `official-tasks` 加载 golden、`cann_bench` 加载候选，比较前同步 NPU。

```bash
docker exec hyper-parallel-cann9.1-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && \
   export TASK_QUEUE_ENABLE=0 ASCEND_GLOBAL_LOG_LEVEL=3 && \
   python3 -m tools.benchmarks.validate_npu \
     --levels level1 level2 level3 level4 level5 --max-elements 100000'
```

结果：`pass 148` / `fail 8` / `skip 1044`。

失败用例（未通过，不能记为完成）：

- `conv_2d case=14`、`depthwise_conv_2d case=12`
- `moe_gating_top_k_softmax case=1 / 11 / 16 / 19 / 20`

原因：卷积集中在宽动态范围累加，MoE 集中在 FP16/BF16 舍入后的并列 top-k 索引选择。
