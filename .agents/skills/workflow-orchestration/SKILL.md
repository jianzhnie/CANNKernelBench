---
name: workflow-orchestration
description: 编排 CANNKernelBench 的完整 Ascend 910C 算子工作流和各阶段门禁。
license: Apache-2.0-derived
---

# 工作流编排

## 适用范围

只负责阶段路由、门禁依赖和控制面约束，不实现算子。唯一配置入口是
`config/agent_workflow.yaml`，任务契约位于 `tasks/<level>/<operator>/`，运行证据位于
`.artifacts/rsi/`。

## 固定顺序

环境 → 架构 → 任务契约 → task review → independent judge → API 契约 → baseline integrity
→ 后端设计 → reference precision → 隔离实现 → static precheck（Triton 执行 AST gate）→ Ascend C 代码审查
→ NPU precision → execution identity → benchmark → performance acceptance → profiling
→ profile evidence → promotion → packaging → knowledge。

实际顺序以配置中的 `execution_order` 为准。任何新增阶段都必须同时更新 `stages`、
`execution_order`、`rsi_architecture.gate_order` 和回归测试。

## 控制规则

- 启动前运行 `python3 -m tools.workflow_config --check`。
- 候选使用独立 worktree，每轮只修改一个 lever，并使用配置声明的 benchmark、profiler 和设备锁。
- 后端专属阶段遵守 `stages.<stage>.backends`。Triton AST gate 不运行在 Ascend C 或 TileLang 候选。
- 所有官方 cases 必须执行。跳过、host fallback、旧二进制或未绑定设备身份都不能通过。
- compile、runtime、precision、performance、package 或 hardware gate 失败时禁止晋升。
- 独立 judge 只读取冻结契约、Golden 和 calibration。未知 Profile 指标写 `null`。
- CANN SDK 只读，CUDA、SASS、SM90 和 SM100 规则不属于 910C 工作流。

## 输出

控制面维护 campaign、digest、设备租约、checkpoint、lineage、promotion 和 knowledge
artifact。候选源码由后端 Skill 负责，精度、性能和 Profile 证据由 verification Skill 负责。

## 边界

专项实现、精度、性能、候选、交付和知识规则由对应 Skill 负责。本 Skill 只决定阶段和路由。
