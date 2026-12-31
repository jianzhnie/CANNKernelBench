# AscendOpGenAgent 在 CANNKernelBench 中的适配记录

本文记录从 `CANNBot/project/AscendOpGenAgent` 检查到的流程做法，并将其适配到官方任务契约和 Ascend 910C 工作流。不会复制生成的 Kernel，也不会带入来源项目的 910B 硬件假设。

## 已采用的做法

- **Triton 验证门禁**。在进入 NPU 前先执行低成本静态检查，再要求机器可读的全测例精度结果，最后才允许 benchmark。CANNKernelBench 的公开入口是算子函数，因此精度门禁不依赖来源项目的 `ModelNew` 包装类。
- **数值诊断**。记录 MERE、MARE、分母 epsilon、shape 相等性以及 NaN、Inf 和布尔值检查。任务卡仍是容差的唯一来源。
- **逐测例性能证据**。保留逐测例延迟、有效 speedup 和异常列表。几何平均只用于诊断，不能替代仓库的 HAP 和晋升规则。
- **有序优化**。使用命中条件、每个 trial 一个 lever、完整精度复跑和基于测量的保留或丢弃决定。只有通用候选通过且 Profile 证明值得拆分时，才拆分 Kernel。
- **控制面状态**。在 campaign artifact 中保存可恢复的 JSON 状态，记录超时、重试上限、失败连续次数、冷却时间和 heartbeat 新鲜度。

## 明确排除的做法

- 不对官方 `tasks` 使用来源 Agent 的 `case-simplifier` 归约。探索性归约只能在复制的 campaign 输入上执行，并保留完整契约和 holdout 引用。
- TileLang 是本仓库的真实目标后端，不能全局降级为仅设计阶段。只有明确的翻译实验才可以采用设计阶段规则。
- 原生声明禁止 host fallback。已有复合路径只能标为 `reference_adapter`，同时包含 Triton Kernel 和 reference fallback 的模块标为 `mixed_route` 并拒绝晋升。
- 910B 专属调优文档、远程 worker、SSH 默认值和工具交互确认不作为项目默认规则。910C 设备策略、任务契约和自动化工作流保持权威。

## 已检查的来源指针

- `skills/triton/kernel-verifier/SKILL.md`
- `skills/triton/latency-optimizer/SKILL.md`
- `skills/triton/op-task-extractor/SKILL.md`
- `skills/ascendc/trace-recorder/SKILL.md`
- `autoresearch/config.yaml`
- commit `4b42d46`、`f02dc54`、`8df1790`、`261f55f`、`0b977c6` 和 `a25292b`
