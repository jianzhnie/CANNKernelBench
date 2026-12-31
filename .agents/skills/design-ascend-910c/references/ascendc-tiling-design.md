# Ascend C Tiling 设计参考

这份文档迁移 CANNBot `ascendc-tiling-design` 的通用方法，并限制在
CANNKernelBench 的 Ascend 910C/A3 任务契约中使用。它只提供设计检查项，
不包含上游生成 kernel，也不覆盖未经确认的芯片代际参数。

## 设计前路由

| 类别 | 路由入口 | 需要先回答的问题 |
| --- | --- | --- |
| Reduction | `reduction` | 归约轴是什么，分片后部分结果在哪里合并 |
| Sort | `sort` | 局部排序结果如何定长，跨核结果如何归并 |
| Elementwise | `elewise` | 连续搬运和向量计算能否使用同一 tile |
| Broadcast | `broadcast` | 广播维度是否连续，重复数据是否值得缓存 |
| Conversion | `conversion` | 输入输出布局、padding 和尾块如何保持一致 |
| MatMul | `matmul` | Cube tile、Vector 后处理和 workspace 如何协同 |
| FlashAttention | `flashattention` | Q/K/V 分块、在线 softmax 和同步流水如何安排 |
| Index/Scatter | `index` 或 `scatter` | 索引寻址、冲突写入和无效索引如何处理 |

任务分类必须引用当前任务目录中的 `proto.yaml`、`cases.yaml` 和
`golden.py`。同一个算子有多个数据流时，设计文档要记录选择的路由和被舍弃
路由的原因。

## 四项通用设计要素

### 多核切分

- 选择切分轴和任务单位，例如行、token、组、矩阵块或索引段。
- 计算总任务数、每核起点、有效数量和尾任务。
- 保持负载均衡和数据局部性，避免 tile 过小造成调度开销。
- Host 下发起点和有效数量，Kernel 只读写自己的有效范围。
- 配对计算保持配对完整，跨核部分结果必须有明确的合并阶段。

### UB 切分

- 写出单次 tile 的元素数、dtype 字节数和所有临时空间公式。
- 把输入、输出、临时结果、workspace 和 double buffer 一起计入预算。
- 处理 32 字节对齐、最小 tile、尾块和分 chunk 条件。
- UB 容量和指令可用性必须来自 910C 环境或 CANN 版本证据。

### Buffer 规划

- 列出输入队列、输出队列、临时 buffer 和工作空间的用途。
- 对不重叠的生命周期复用同一 TBuf，减少临时申请。
- 只有在搬运和计算有稳定重叠时才启用 double buffer，并记录占用变化。
- 给出总分配字节数和可复核的 UB 利用率计算。

### 分支覆盖

- 覆盖 FP32、FP16、BF16、INT8 等契约允许的 dtype。
- 覆盖大 shape、小 shape、非对齐 shape、最小值、最大值和特殊值。
- 覆盖分块阈值、尾块、空或退化维度以及索引边界。
- 用各坐标取值可区分的输入进行逐项对照，单独检查尾块是否越界。

## 分类补充检查

### Reduction

先确定归约域和累加 dtype。归约域被切成多个部分时，必须先合并部分结果，
再生成依赖全局统计量的输出。RMSNorm、Softmax 和 LayerNorm 不能只对每个
片段独立归一化。

### Sort

先确定每个核的局部结果数量和排序稳定性，再设计跨核归并。TopK 或 NMS 的
尾块需要明确无效元素的排序值和输出裁剪规则。

### Elementwise 和 Broadcast

优先让连续数据使用同一 tile。广播数据是否缓存到 UB，要比较重复搬运成本和
UB 占用。Kernel 必须对尾块使用有效元素数，不能把 padding 元素写回输出。

### Conversion

先描述坐标到坐标的映射，再选择 DataCopy、Pad 或布局转换路径。小通道、非对齐
宽度和最后一块要有独立测例。padding 值必须和 Golden 契约一致。

### MatMul 和 FlashAttention

记录 Cube tile、K 维累加、Vector 后处理、workspace、Q/K/V 布局和同步依赖。
在线归约必须写明中间统计量的精度和更新顺序。分支特化要有 shape 触发条件，
不能只针对公开测例硬编码。

### Index 和 Scatter

记录索引 dtype、合法范围、重复索引语义和冲突写入顺序。A2/A3 的硬件能力和
UB 标量路径必须以本地 CANN 证据为准。无效索引和尾段必须有独立测试。

## 设计交付清单

```text
[ ] route and rejected routes
[ ] task unit and per-core range
[ ] UB tile, chunk, alignment and tail formula
[ ] buffer sizes, reuse and double-buffer budget
[ ] Host Tiling and Kernel stage fields
[ ] queue, barrier and cross-core synchronization
[ ] dtype, shape and boundary branches
[ ] reduction or conflict-write semantics
[ ] predicted bottleneck and falsifiable observation
[ ] precision, benchmark and profile commands
```

## 910C 边界

目标硬件使用 `config/hardware_910c.yaml` 的身份。出现 `DAV_*`、UB 容量或
API 版本疑问时，先运行环境检查或查询本地 CANN 文档，再把证据写入设计文档。
禁止直接复用 `arch35`、`dav-3510`、RegBase 和 CUDA 结论。
