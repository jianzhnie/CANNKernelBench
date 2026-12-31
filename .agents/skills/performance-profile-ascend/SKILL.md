---
name: performance-profile-ascend
description: 在独占 Ascend 910C 设备上完成标准 benchmark、msprof profile、瓶颈诊断和性能证据校验。
license: Apache-2.0-and-CANN-OSL-derived
---

# Ascend 910C 性能与剖析

标准采集、`msprof` 路由、性能阶梯和瓶颈证据见
[`references/ops-profiling-ascend.md`](references/ops-profiling-ascend.md)。

## 适用范围

合并性能测量和 Ascend kernel profiling。只在 precision 通过后运行，不允许 host fallback、自定义替代 benchmark 或无设备锁 profile。

## 测量协议

1. 先验证 baseline integrity 和 execution identity，记录 task、source、hardware、CANN、timing basis、precision artifact 和原始样本。
2. baseline 与 candidate 使用相同输入、输出 buffer、stream、同步方式和测量窗口。
3. 排除编译、lazy loading、allocator growth 和首次调用开销，记录 warmup。
4. 固定设备、编译器、launch shape、case 和 iterations，报告 median、p10、p90、标准差、变异系数和噪声底。
5. 可行时 ABAB 交错，接受的结果在新进程复测。
6. 使用 `msprof` 或配置的 910C profiler，区分 launch、GM/UB、Vector/Cube、同步和 fallback。
7. 将 benchmark 对比交给 `performance-acceptance`，将源码、二进制和原始文件绑定交给 `profile-evidence`。

设备命令必须通过 `npu_device_lock.py`，benchmark 和 profiler 共享独占设备锁。记录 `ASCEND_DEVICE_ID`、device event 和原始样本。锁超时是测量失败，不能绕过。host wall time 只能作为诊断信息，不能作为 kernel 结果。

## 性能阶梯

严格 profile 必须包含 `hardware`、`software`、`timing`、`path_hits`、`performance_ladder`、`evidence_files` 和 `device_lock`。未知指标为 `null`。

- theoretical 是必需工作和实测 910C 上限得到的下界。
- reachable 是 theoretical 加上尾块、搬运、队列、同步、输出和 launch 成本。
- current 是候选的稳定同步延迟。

每个不可避免成本都要有 profile、microbenchmark 或受控变体。收益低于噪声底时写 stop decision，不晋升为 speedup。必要时对关键阶段做至少三个延迟点的测试注入，注入版本不得晋升。

## 边界

该 Skill 只负责测量和诊断，不替代 precision、independent judge、candidate promotion、delivery 或 knowledge。
