---
name: design-ascend-910c
description: 在 Ascend 910C 上设计算子 backend、切分、内存布局、流水和验收证据。
license: CANN-OSL-2.0-derived
---

# Ascend 910C 算子设计

若实现路线使用 Tensor API，先读取
[`../backend-ascendc-910c/references/ascendc-tensor-api.md`](../backend-ascendc-910c/references/ascendc-tensor-api.md)，
并在设计记录中固定 API capability、Layout、物理字节和生命周期证据。该参考中的
950/DAV_3510 结论不适用于 910C。

## 适用范围

只负责实现前的设计决策，不修改候选源码、任务契约或参考实现。算子分类和 Tiling 路由使用 `references/ascendc-tiling-design.md`，该文件是对 CANNBot `ascendc-tiling-design` 的 910C 本地化摘要。

## 算子分类路由

先按主要数据流选择设计分支，再决定多核切分和 UB 方案。

| 类别 | 典型任务 | 首要设计问题 |
| --- | --- | --- |
| Reduction | `softmax`、`rms_norm`、`layer_norm`、`argmax` | 归约域、部分结果合并、数值稳定性和输出时机 |
| Sort | `top_k`、`sort`、`nms` | 分段排序、局部结果数量和多级归并 |
| Elementwise | `exp`、`swi_glu`、逐元素激活 | 连续搬运、向量宽度、尾块和融合边界 |
| Broadcast | 广播加法、乘法和归一化辅助路径 | 广播轴、重复搬运、UB 复用和对齐 |
| Conversion | `transpose`、`pad`、`strided_slice`、布局转换 | 数据布局、搬运粒度、padding 和小通道边界 |
| MatMul | `grouped_matmul`、`quant_matmul`、批量矩阵乘 | Cube/Vector 协同、块形状、workspace 和尾块 |
| FlashAttention | `gqa`、`mla`、稀疏注意力核心 | Q/K/V 分块、在线归约、同步流水和数值稳定性 |
| Index/Scatter | `gather`、`scatter`、`index_add`、`repeat_interleave` | 索引寻址、冲突写入、标量路径和边界保护 |

先确认目标 SoC 到 `DAV_*` 的映射，再打开对应分类的参考文档。不能根据芯片名称猜测架构，也不能把 A5 结论套用到 A2/A3。

## 设计步骤

1. 阅读契约并分类算子。
2. 从 workflow 配置选择 primary、fallback 和验证 backend。
3. 明确任务单位和多核切分轴，计算每个 AI Core 的起点、有效数量和负载。
4. 计算 UB tile、chunk、队列和临时 buffer 预算，检查 double buffer 与生命周期复用。
5. 选择 SIMD 或 SIMT，定义 Host Tiling、Device Kernel 阶段、layout、launch shape、同步点和累加 dtype。
6. 为 dtype、shape、对齐、最小值、最大值、特殊值和尾块列出分支与测例。
7. 写出预测瓶颈、可证伪观察、风险和验收命令。

## Tiling 设计契约

每份 `design/decision.md` 必须记录以下内容。结构化数值和分支信息同时写入 `templates/tiling_plan.yaml`，并使用 `scripts/validate_tiling_plan.py` 校验。

- 多核切分方式、任务单位、每核起点和有效数量、使用的核数。
- UB 容量假设、单次 tile、chunk 公式、对齐要求和尾块策略。
- 输入、输出、中间 buffer 的用途和字节数公式。
- buffer 生命周期、可复用的 TBuf、double buffer 条件和总 UB 使用量。
- Host Tiling 字段、Kernel 阶段、队列、同步点、workspace 和累加 dtype。
- 每个分支的触发条件、处理策略、边界测例和预期输出。
- 对 reduction 说明部分结果如何合并。依赖全局归约值的输出必须在归约完成后生成。
- 对 Vector 算子说明 Kernel 如何限制有效读写范围，配对计算必须保持完整。
- 对 MatMul、FlashAttention 和 Index/Scatter 说明布局、冲突写入或跨阶段依赖。
- 预测瓶颈、profile 证据、停止准则和精度验收命令。

Triton 设计引用 [`backend-triton-910c`](../backend-triton-910c/SKILL.md) 的静态规则，
不在设计 Skill 复制 AST 检查清单。

## 910C 约束

只使用确认适用于 910C/A3 的知识。单核 UB、对齐和可用指令以当前 `config/hardware_910c.yaml`、环境探测和 CANN 文档为准。禁止引入 `arch35`、`dav-3510`、RegBase 或 CUDA 假设。API 结论必须带 CANN 版本或本地编译证据。

## 边界

输出 `<campaign>/design/decision.md`。设计不负责编译、precision、profile、候选晋升或交付。
