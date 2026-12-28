# Third-party Skill notices

The local Skills in this directory are focused derivative guidance. They do not
vendor CUDA profilers, CUDA kernels, proprietary SDK files, or the complete
upstream repositories.

| Local Skill family | Upstream source | Revision inspected | License |
| --- | --- | --- | --- |
| `cannkernelbench-candidate-evolution` | [ForgeKernel](https://github.com/OpenBMB/ForgeKernel) | `b2c8ae8510e02c28576808910a6b8827721ab7dc` | Apache License 2.0 |
| `cannkernelbench-task-contract`, `cannkernelbench-performance`, `cannkernelbench-delivery` | [Kernel Design Agents](https://github.com/NVlabs/kda) | `0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce` | Apache License 2.0 |
| `cannkernelbench-ascendc-environment`, `cannkernelbench-operator-design`, `cannkernelbench-precision`, `cannkernelbench-knowledge` | [CANNBot Skills](https://gitcode.com/cann/cannbot-skills) | `9adcfea34c938203c4aad91b3ce89e4c346344f6` | CANN Open Software License v2.0 |

The corresponding license texts are retained in `third_party/<source>/LICENSE`.
CANNBot-derived material is restricted to development for Huawei AI Processors
and CANN software under the CANN Open Software License. The local adaptations
replace upstream commands and hardware assumptions with CANNKernelBench's
910C scripts and contracts.
