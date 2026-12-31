---
name: backend-tilelang-910c
description: 面向 Ascend 910C 的 TileLang-Ascend 候选编译、运行和 schedule 证据规范。
license: Apache-2.0-and-CANN-OSL-2.0-derived
---

# TileLang-Ascend 910C 后端

## 适用范围

仅用于 `kernel/tilelang`。只记录 TileLang schedule、layout、tile、pipeline 和 launch metadata。

## 执行要求

- 先验证 `tilelang` 与 `tilelang.language` 导入。
- 通过 NPU 设备锁运行最小编译和 smoke。
- benchmark 前验证所有 cases、dtype 和边界 shape。
- 记录 schedule、tile、流水深度、设备、CANN、编译器和工具版本。
- 未知 profile 指标写 `null`。host fallback 只能作为 bring-up，不能 native promotion。

## 边界

不混用 Ascend C 或 Triton 假设，不负责契约、judge、最终打包或平台上传。
