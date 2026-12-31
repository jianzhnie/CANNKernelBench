---
name: backend-ascendc-910c
description: 面向 Ascend 910C 的 Ascend C 后端实现、编译、运行和证据规范。
license: CANN-OSL-2.0-derived
---

# Ascend C 910C 后端

## 适用范围

仅用于 `kernel/ascendc`。负责 Host Tiling、Device Kernel、GM/UB、MTE2/MTE3、Vector/Cube、尾块和同步。

## 执行要求

- 使用项目 CANN 和 `bisheng` 路径编译，记录命令、CANN、编译器、SoC 和 commit。
- 性能前验证对齐、尾块、边界、零尺寸和所有任务 dtype。
- 记录 Tiling、核间切分、buffer、队列和同步点。
- host 实现只能作为 reference 或 bring-up，不能通过原生 Ascend C 晋升。
- 保持 SDK 只读，不引入 A5/950 或 CUDA 假设。

## 边界

产出放在 campaign artifact。该 Skill 不修改任务契约、PyTorch reference 或其他 backend。
