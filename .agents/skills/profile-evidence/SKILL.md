---
name: profile-evidence
description: 绑定 Ascend 910C Profile 的源码、二进制、设备、测例和完整调用计时证据。
license: Apache-2.0-and-CANN-OSL-derived
---

# Profile 证据

## 适用范围

该 Skill 在性能验收之后运行。它校验 Profile manifest 是否能从源文件追溯到构建产物、加载产物、硬件、shape、dtype、case、计时边界和原始 Profile 文件。

## 工作流程

1. 校验 source、binary 和 loaded binary 的路径与 SHA256。
2. 校验 Ascend 910C、CANN、设备、频率和 workload 身份。
3. 校验 device timing、warmup、iterations、同步方式和 `complete_call` 边界。
4. 确认原始 Profile 文件真实存在且 execution identity gate 已通过。

输入使用 `templates/profile_evidence.yaml` 的格式，输出可复核的 gate report。

```bash
python3 .agents/skills/profile-evidence/scripts/validate_profile_evidence.py \
  --input .artifacts/rsi/<operator>/<campaign>/profile_evidence.yaml \
  --hardware-config config/hardware_910c.yaml \
  --execution-identity .artifacts/rsi/<operator>/<campaign>/gates/execution_identity.json \
  --min-samples 3 \
  --output .artifacts/rsi/<operator>/<campaign>/gates/profile_evidence.json
```

## 边界

该 Skill 不替代 profiler 采集、性能验收、精度门禁或候选晋升。它不接受只包含截图、host wall time 或占位路径的 Profile 证据。
