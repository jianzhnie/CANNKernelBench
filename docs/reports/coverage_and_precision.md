# 后端覆盖与 NPU 精度

当前工作树的三后端覆盖矩阵与 Ascend NPU 精度对拍结果。覆盖数字按当前工作树
源码元数据核对，`HEAD` 为 `9be358d`，未提交改动可能使数字继续变化。精度数字
必须以重新运行命令得到的输出为准，文档中没有原始日志的历史摘要不作为当前门禁证据。

## 后端覆盖矩阵

由 `backend_matrix.py` 从源码元数据生成，不从 PyTorch 参考反推。跑测前在 CANN 容器内运行：

```bash
python3 -m tools.benchmarks.backend_matrix           # 查看矩阵
python3 -m tools.benchmarks.backend_matrix --strict  # 完成门禁
```

- `native`：有后端专属实现入口，仍需 NPU 精度与性能证据才验证通过。
- `reference_adapter`：围绕 PyTorch 契约的 NPU 可执行适配，不能计入三后端结果。
- `missing`：无可调用路径。

| 后端 | 原生实现（本次核对快照） | composite / reference adapter | 缺失入口 |
| --- | ---: | ---: | ---: |
| Ascend C | 26 | 34 composite | 0 |
| TileLang-Ascend | 5 | 55 reference adapter | 0 |
| Triton-Ascend | 36 | 0 | 24 |

`backend_matrix.py` 将 Ascend C 的非原生路由标为 `composite`，将 TileLang 的非原生路由标为
`reference_adapter`。Triton 中原先只转发到参考实现的 24 个文件已删除，并由矩阵标为
`missing`。结论仍是尚未满足「60 个算子在三种后端均为独立实现」。

## NPU 精度证据

从 `tasks` 加载 golden、`kernel` 加载候选，比较前同步 NPU。

```bash
docker exec hyper-parallel-cann9.1-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && \
   export TASK_QUEUE_ENABLE=0 ASCEND_GLOBAL_LOG_LEVEL=3 && \
   python3 -m tools.benchmarks.validate_npu \
     --levels level1 level2 level3 level4 level5 --max-elements 100000'
```

历史摘要曾记录 `pass 148` / `fail 8` / `skip 1044`，但下面的失败列表只列出
7 个用例，和摘要不一致。由于仓库没有对应的原始输出，不能把这组数字当作当前
精度结论。失败记录中明确列出的用例如下，均不能记为完成：

- `conv_2d case=14`、`depthwise_conv_2d case=12`
- `moe_gating_top_k_softmax case=1 / 11 / 16 / 19 / 20`

原因：卷积集中在宽动态范围累加，MoE 集中在 FP16/BF16 舍入后的并列 top-k 索引选择。
