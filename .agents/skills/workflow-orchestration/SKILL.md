---
name: workflow-orchestration
description: 编排 CANNKernelBench 的完整 Ascend 910C 算子工作流和各阶段门禁。
license: Apache-2.0-derived
---

# 工作流编排

## 适用范围

负责路由和顺序，不直接实现算子。配置入口是 `config/agent_workflow.yaml`，任务契约位于 `tasks/<level>/<operator>/`，运行 artifact 位于 `.artifacts/rsi/`。

## 执行顺序

环境 → 契约审查 → baseline integrity → 设计 → CPU precision → 隔离实现 → 静态检查 → independent judge → NPU precision → benchmark → profile → promotion → packaging → knowledge。

控制面负责 contract digest、不可变 baseline、预算、设备租约、checkpoint、lineage、晋升和知识索引。候选数据面使用独立 worktree，不能修改任务、参考实现或控制面。独立 judge 只读取冻结契约和声明的 artifact。

## 通用规则

- 启动前运行 `python3 -m tools.workflow_config --check`。
- skipped case 不是 pass，host fallback 不能绕过 native precision gate。
- 每份报告记录目标硬件、CANN、候选 commit 和工具版本。
- 未知 profile 指标写 `null`，不能写零。
- compile、runtime、precision、package 或 hardware gate 失败时不能晋升。
- CANN SDK 只读，CUDA、SASS、SM90 和 SM100 规则不属于 910C 工作流。

## 边界

专项实现、精度、性能、候选、交付和知识规则由对应 Skill 负责。本 Skill 只决定阶段和路由。
