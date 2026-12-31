# Third-party Skill notices

本目录中的本地 Skill 是经过裁剪的派生指导，不包含 CUDA profiler、CUDA kernel、专有 SDK 或完整上游仓库。

| 本地 Skill | 上游来源 | 检查版本 | 许可证 |
| --- | --- | --- | --- |
| `candidate-lifecycle` | [ForgeKernel](https://github.com/OpenBMB/ForgeKernel) | `b2c8ae8510e02c28576808910a6b8827721ab7dc` | Apache License 2.0 |
| `performance-profile-ascend`、`delivery-knowledge` | [Kernel Design Agents](https://github.com/NVlabs/kda) | `0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce` | Apache License 2.0 |
| `environment-ascend-910c`、`precision-gate`、`delivery-knowledge` | [CANNBot Skills](https://gitcode.com/cann/cannbot-skills) | `9adcfea34c938203c4aad91b3ce89e4c346344f6` | CANN Open Software License v2.0 |

对应许可证文本位于 `third_party/<source>/LICENSE`。CANNBot 派生内容仅用于 Huawei AI Processor 和 CANN 软件开发，并已替换为 CANNKernelBench 的 910C 工具和任务契约。
