---
name: design-ascend-910c
description: 在 Ascend 910C 上设计算子 backend、切分、内存布局、流水和验收证据。
license: CANN-OSL-2.0-derived
---

# Ascend 910C 算子设计

## 适用范围

只负责实现前的设计决策，不修改候选源码、任务契约或参考实现。

## 设计步骤

1. 阅读契约并分类算子。
2. 从 workflow 配置选择 primary、fallback 和验证 backend。
3. 选择 SIMD 或 SIMT，估算 UB、队列、double buffer、线程、block、workspace、尾块和同步成本。
4. 定义 Host Tiling、Device Kernel 阶段、layout、launch shape、同步点和累加 dtype。
5. 写出预测瓶颈、可证伪观察、风险和验收命令。

Triton 设计还需说明 reduction 覆盖、mask 中性值、fp32 累加、stride、autotune key 和边界 shape。

## 910C 约束

只使用确认适用于 910C/A3 的知识。禁止引入 `arch35`、`dav-3510`、RegBase 或 CUDA 假设。API 结论必须带 CANN 版本或本地编译证据。

## 边界

输出 `<campaign>/design/decision.md`。设计不负责编译、precision、profile、候选晋升或交付。
