---
name: performance-acceptance
description: 在 Ascend 910C 上对 baseline 与 candidate 做逐用例性能验收和噪声判断。
license: Apache-2.0-and-CANN-OSL-derived
---

# 性能验收

## 适用范围

该 Skill 运行在 benchmark 之后。它只接受独占设备上的完整调用计时，检查 baseline 与 candidate 是否使用相同测例、同步方式和统计协议。

## 工作流程

1. 校验 `device` timing、warmup、iterations、计时单位和 `complete_call` 边界。
2. 对每个 case 检查至少三个有效样本、变异系数和 candidate 的逐用例回归。
3. 计算几何平均 speedup，保留每个 case 的中位数、CV 和噪声底。
4. 收益低于噪声底时记录 stop decision，不能把它标记为可信 speedup。

输入使用 `templates/performance_comparison.yaml` 的格式，校验器输出机器可读的 gate report。

```bash
python3 .agents/skills/performance-acceptance/scripts/validate_performance.py \
  --input .artifacts/rsi/<operator>/<campaign>/performance_comparison.yaml \
  --hardware-config config/hardware_910c.yaml \
  --timing-basis device --min-samples 3 \
  --max-coefficient-of-variation 0.05 \
  --min-geomean-speedup 1.0 --no-regression-tolerance 0.0 \
  --output .artifacts/rsi/<operator>/<campaign>/gates/performance_acceptance.json
```

## 边界

该 Skill 不替代精度门禁、Profile 原始证据、候选晋升或设备锁。它不修改 candidate，也不使用 host wall time 作为 kernel 性能结论。
