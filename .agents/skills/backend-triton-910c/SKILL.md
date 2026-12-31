---
name: backend-triton-910c
description: 面向 Ascend 910C 的 Triton-Ascend 静态检查、精度验证和调优规范。
license: Apache-2.0-and-CANN-OSL-2.0-derived
---

# Triton-Ascend 910C 后端

## 适用范围

仅用于 `kernel/triton`。公开入口必须能到达 `triton.jit` kernel，并在 NPU 工作前通过 AST gate。

## 正确性硬约束

- reduction 覆盖完整归约维度。
- mask load/store 使用安全中性值。
- reduction 和 dot 默认使用 fp32 累加。
- wrapper 明确 contiguous 或 stride 约束。
- autotune key 包含所有影响配置选择的维度。
- 验证不规则边界 shape、dtype 转换和特殊值。
- host fallback 和 mixed reference/native route 不能通过 native promotion。

## 执行顺序

运行 `validate_triton_impl.py --strict --strict-contract`，再运行 CPU contract、设备锁内 NPU precision，所有 cases 通过后才允许 benchmark 和 profile。

## 边界

记录 kernel、launch grid、autotune key、设备、Triton-Ascend、CANN 和 gate artifact。该 Skill 不替代 independent judge，也不允许 PyTorch 或 host fallback 绕过原生检查。
