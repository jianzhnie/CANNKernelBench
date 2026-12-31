---
name: candidate-lifecycle
description: 管理隔离候选、trial loop、lineage、失败拆包、resume、晋升和回滚。
license: Apache-2.0-derived
---

# 候选生命周期

## 适用范围

负责 campaign 控制面和候选生命周期。候选必须使用独立 worktree，不能修改任务契约、`kernel/torch` 或硬件配置。

## Trial loop

从 workflow 读取 `max_trials`、有序 lever、benchmark、profile 和设备策略。每次只改一个 lever，先过 contract、静态和 CPU precision，再占 NPU。每个 trial 记录候选、策略、设备、锁、warmup、iterations、原始样本和 gate 结果。使用配置工具，禁止 Agent 自定义替代 benchmark 或 profiler。

## 决策和失败

- 记录唯一 `decision_id`、`lever_id`、依赖和状态。
- `KEEP_PATCH` 要求 outcome，`REVERT_PATCH` 要求 rollback reason，证据不足使用 `HOLD_PATCH`。
- compile/runtime/precision/performance 失败保留 artifact，连续两次原 bundle 失败后必须拆包。
- 未关闭 placeholder ledger、缺少 profile 或 no-regression 证据时不能晋升。
- benchmark 和 profiler 共用独占设备锁，不能在同一 NPU 并发测量。

## Resume 和定价

对任务、硬件、workflow 和本 Skill 生成 SHA256 snapshot。resume 必须重算 digest 并重跑最后完成的 gate。lever pricing 在一把设备锁下测量 baseline、add-one、remove-one 和 all-on，不能超过 trial budget。

## 边界

该 Skill 负责状态、证据和回滚，不替代 contract-review、precision、performance、delivery，也不直接修改候选源码。
