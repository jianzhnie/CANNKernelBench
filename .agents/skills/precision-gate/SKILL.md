---
name: precision-gate
description: 执行 CPU contract、边界、隐藏用例、数值和 Ascend NPU precision gate。
license: CANN-OSL-2.0-derived
---

# 精度门禁

## 适用范围

在性能测量和晋升前验证任务契约、reference 和原生 backend，不修改任务、golden 或候选源码。

## 前置确认

确认 operator、golden、容差来源、seed、dtype、shape 和权威命令。覆盖任务允许的正常、对齐、尾块、最小、最大、零、负数和特殊值，并记录首个失败 case。

## Triton 静态门禁

Triton 路径必须遵守 [`backend-triton-910c`](../backend-triton-910c/SKILL.md) 的
reduction、mask safe value、fp32 累加、contiguous/stride、autotune key 和边界规则。
本 Skill 只负责在精度门禁前调用 AST checker。原生候选必须存在 `triton.jit` kernel，
公开入口必须到达它，且不能用 PyTorch 替代计算。`forbid_host_fallback` 开启时，任何
host fallback 都硬失败。

```bash
python3 .agents/skills/precision-gate/scripts/validate_triton_impl.py \
  --module <module> --operator <operator> --json --strict --strict-contract
```

## 执行门禁

```bash
python3 .agents/skills/precision-gate/scripts/run_contract_gate.py \
  --operator <operator> --output <cpu_contract.json>
python3 .agents/skills/precision-gate/scripts/run_npu_benchmark.py \
  --operator <operator> --validate-first --output <npu_precision.json>
```

所有官方 cases 都必须执行，跳过或不可用不是通过。以任务容差作为唯一 pass 规则，MERE/MARE 只用于诊断。precision 失败禁止 profile-based promotion。

## 边界

该 Skill 负责正确性，不负责候选搜索、性能解释、交付或知识发布。
