---
name: execution-identity
description: 校验源码、构建产物、加载产物和运行时证据属于同一条 Ascend 910C 执行链。
license: Apache-2.0-and-CANN-OSL-derived
---

# 执行身份

## 适用范围

该 Skill 在 baseline integrity 和候选 NPU 精度结果之后、benchmark 之前运行。它冻结 source、build、loaded binary、runtime、commit、硬件和 workflow 的身份，阻止性能结果来自未验证的旧二进制或错误设备。

## 工作流程

1. 计算并核对 source、build 和 loaded artifact 的 SHA256。
2. 校验 build 记录引用 source，loaded 记录引用 build，runtime 记录引用 loaded artifact。
3. 校验设备、CANN、backend、timing basis、baseline 和 precision 证据。
4. 输出机器可读报告，失败时停止后续 benchmark 和 promotion。

输入使用 `templates/execution_identity.yaml` 的格式。

```bash
python3 .agents/skills/execution-identity/scripts/validate_execution_identity.py \
  --input .artifacts/rsi/<operator>/<campaign>/execution_identity.yaml \
  --hardware-config config/hardware_910c.yaml \
  --workflow-config config/agent_workflow.yaml \
  --max-age-seconds 86400 \
  --output .artifacts/rsi/<operator>/<campaign>/gates/execution_identity.json
```

## 边界

该 Skill 不编译代码、不加载 NPU kernel，也不代替 precision、benchmark 或 profile。它只验证执行身份和证据引用关系。
