---
name: candidate-lifecycle
description: 管理隔离候选、trial loop、lineage、失败拆包、resume、晋升、回滚、交付和知识沉淀。
license: Apache-2.0-derived
---

# 候选生命周期

## 适用范围

负责 campaign 控制面、候选生命周期以及晋升后的交付与知识沉淀。候选必须使用独立 worktree，不能修改任务契约、`kernel/torch` 或硬件配置。

## 试验循环

从 workflow 读取 `max_trials`、有序 lever、benchmark、profile 和设备策略。每次只改一个 lever，先过 contract、静态和 CPU precision，再占 NPU。每个 trial 记录候选、策略、设备、锁、warmup、iterations、原始样本和 gate 结果。使用配置工具，禁止 Agent 自定义替代 benchmark 或 profiler。

## 决策和失败

- 记录唯一 `decision_id`、`lever_id`、依赖和状态。
- `KEEP_PATCH` 要求 outcome，`REVERT_PATCH` 要求 rollback reason，证据不足使用 `HOLD_PATCH`。
- compile/runtime/precision/performance 失败保留 artifact，连续两次原 bundle 失败后必须拆包。
- 未关闭 placeholder ledger、缺少 execution identity、performance acceptance、profile 或 no-regression 证据时不能晋升。
- benchmark 和 profiler 共用独占设备锁，不能在同一 NPU 并发测量。

## 恢复与定价

对任务、硬件、workflow 和本 Skill 生成 SHA256 snapshot。resume 必须重算 digest 并重跑最后完成的 gate。lever pricing 在一把设备锁下测量 baseline、add-one、remove-one 和 all-on，不能超过 trial budget。

## 交付与知识沉淀

- 只有所有晋升门禁通过后才运行 backend matrix、`./build.sh` 和提交归档校验。
- 归档必须来自实际构建命令，记录 wheel、ZIP SHA256、硬件、CANN、backend、commit、precision、performance 和 Job ID。
- 归档不得包含任务契约、golden、SDK、缓存、日志、旧 wheel、Token 或路径穿越条目。
- 知识卡记录适用的 SoC、CANN、编译器、backend、shape、dtype、layout、lever、Profile、精度、回归、candidate 和来源，并区分事实、假设与失败方案。
- 缺少硬件、来源或验证证据的交付记录不能发布，平台上传仍需遵守仓库授权边界。

## 边界

该 Skill 负责状态、证据、回滚、交付和知识记录，不替代 contract-review、precision、performance，也不直接修改候选源码。
