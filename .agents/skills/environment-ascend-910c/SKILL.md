---
name: environment-ascend-910c
description: 检查并记录 Ascend 910C、CANN、编译器、运行时和 profiling 工具环境。
license: CANN-OSL-2.0-derived
---

# Ascend 910C 环境

## 适用范围

用于 campaign 启动和晋升前的环境确认。只读环境，不修改 SDK、驱动或项目源码。

## 执行命令

```bash
python3 .agents/skills/environment-ascend-910c/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --json
python3 .agents/skills/environment-ascend-910c/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --strict --json
```

## 必须确认

- 设备身份为 `Ascend910C`，目标硬件为 `910c`，架构为 `A3`。
- 记录 CANN、编译器、Python、torch、torch_npu、`npu-smi` 和 profile 工具版本。
- 配置身份必须与实际设备一致，缺失信息记录为失败或未知。
- A2/A3 经验只有在明确适用于 910C 或 `arch22` 时才可复用，禁止直接套用 A5/950 经验。

## 边界

环境 JSON 必须关联到 profile 和晋升决策。环境检查不代替编译、精度、性能或打包门禁。
