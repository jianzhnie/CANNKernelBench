---
name: environment-ascend-910c
description: 检查并记录 Ascend 910C、CANN、编译器、运行时和 profiling 工具环境。
license: CANN-OSL-2.0-derived
---

# Ascend 910C 环境

## 适用范围

用于 campaign 启动时的环境确认，晋升前只复用并核对环境快照。只读环境，不修改 SDK、驱动或项目源码。
该 Skill 合并了 `ascendc-env-check` 的设备查询规则。

## 执行命令

所有开发命令先加载仓库根目录的统一入口。不要分别 source 不同 CANN 安装目录的脚本。

```bash
source /home/jianzhnie/llmtuner/llm/CANNKernelBench/set_env.sh
```

该入口负责加载 CANN Toolkit、NNAL/ATB 和 `cannbench` Conda 环境。配置中的入口由
`config/hardware_910c.yaml:environment.setup_script` 固定。

```bash
python3 .agents/skills/environment-ascend-910c/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --json
python3 .agents/skills/environment-ascend-910c/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --strict --json
python3 .agents/skills/environment-ascend-910c/scripts/query_device.py --json
```

## 必须确认

- 设备身份为 `Ascend910C`，目标硬件为 `910c`，架构为 `A3`。
- 记录 CANN、编译器、Python、torch、torch_npu、`npu-smi` 和 profile 工具版本。
- 配置身份必须与实际设备一致，缺失信息记录为失败或未知。
- SoC 到 DAV 的映射由 `npu-arch` 负责，本 Skill 不自行推断架构。
- 设备查询优先使用 `npu-smi info -m` 和 `npu-smi info -t ... -i <id>` 的稳定字段，不解析主表的列位置。
- `npu-smi` 的 Chip Name 只能作为诊断线索，不能单独证明精确 SoC。需要更强身份时记录 `asys info -r=hardware` 或 `PlatformAscendC` 架构查询结果。
- 记录 `ASCEND_HOME_PATH`、`ASCEND_OPP_PATH` 和 `LD_LIBRARY_PATH`，并在运行时错误报告中引用环境快照。

## 边界

环境 JSON 必须关联到 profile 和晋升决策。环境检查不代替编译、精度、性能或打包门禁。
