# Third-party Skill notices

本目录中的本地 Skill 是经过裁剪的派生指导，不包含 CUDA profiler、CUDA kernel、专有 SDK 或完整上游仓库。

| 本地 Skill | 上游来源 | 检查版本 | 许可证 |
| --- | --- | --- | --- |
| `candidate-lifecycle` | [ForgeKernel](https://github.com/OpenBMB/ForgeKernel) | `b2c8ae8510e02c28576808910a6b8827721ab7dc` | Apache License 2.0 |
| `performance-profile-ascend`、`candidate-lifecycle` | [Kernel Design Agents](https://github.com/NVlabs/kda) | `0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce` | Apache License 2.0 |
| `environment-ascend-910c`、`npu-arch`、`ascendc-runtime-debug`、`ascendc-docs-search`、`ascendc-api-best-practices`、`ascendc-code-review`、`backend-ascendc-910c`、`design-ascend-910c`、`precision-gate`、`performance-profile-ascend`、`performance-acceptance`、`profile-evidence`、`execution-identity`、`candidate-lifecycle` | [CANNBot Skills](https://gitcode.com/cann/cannbot-skills) | `cd441828fe1fc43b237c53f56ab8b4a3f9d9d620` | CANN Open Software License v2.0 |

对应许可证文本位于 `third_party/<source>/LICENSE`。CANNBot 派生内容仅用于 Huawei AI Processor 和 CANN 软件开发，并已替换为 CANNKernelBench 的 910C 工具和任务契约。

## cannbot-skills

- Source repository: <https://gitcode.com/cann/cannbot-skills>
- Feature list: <https://gitcode.com/cann/cannbot-skills/blob/master/docs/feature-list.md>
- Imported revision: `cd441828fe1fc43b237c53f56ab8b4a3f9d9d620`
- Imported on: 2026-12-29
- License: CANN Open Software License Agreement Version 2.0, as provided by the upstream repository `LICENSE` file.
- Destination: `.agents/skills/third_party/cannbot-skills/`

The imported skills are kept under a namespace so existing project skills are not overwritten. Files were copied from the upstream revision without source changes. The upstream license and notices remain applicable to the imported files. The community skills are marked experimental by the upstream feature list and are included only for performance regression and routing guidance.

### Imported skills

| Upstream path | Project path | Project relevance |
|---|---|---|
| `ops/ascendc-api-best-practices` | `third_party/cannbot-skills/ops/ascendc-api-best-practices` | Ascend C API constraints and usage |
| `ops/ascendc-code-review` | `third_party/cannbot-skills/ops/ascendc-code-review` | Kernel code review |
| `ops/ascendc-crash-debug` | `third_party/cannbot-skills/ops/ascendc-crash-debug` | Crash and memory fault diagnosis |
| `ops/ascendc-docs-search` | `third_party/cannbot-skills/ops/ascendc-docs-search` | API documentation lookup |
| `ops/ascendc-env-check` | `third_party/cannbot-skills/ops/ascendc-env-check` | CANN and device environment checks |
| `ops/ascendc-precision-debug` | `third_party/cannbot-skills/ops/ascendc-precision-debug` | Precision failure diagnosis |
| `ops/ascendc-sync-audit` | `third_party/cannbot-skills/ops/ascendc-sync-audit` | Synchronization audit |
| `ops/ascendc-tiling-design` | `third_party/cannbot-skills/ops/ascendc-tiling-design` | Tiling and kernel design |
| `ops/ascendc-ut-develop` | `third_party/cannbot-skills/ops/ascendc-ut-develop` | Unit-test development |
| `ops/ascendc-whitebox-design` | `third_party/cannbot-skills/ops/ascendc-whitebox-design` | White-box test design |
| `ops/ascendc-direct-invoke-template` | `third_party/cannbot-skills/ops/ascendc-direct-invoke-template` | Direct-invoke project template |
| `ops/ascendc-direct-invoke-to-registry-invoke` | `third_party/cannbot-skills/ops/ascendc-direct-invoke-to-registry-invoke` | Invocation migration guidance |
| `ops/ascendc-registry-invoke-template` | `third_party/cannbot-skills/ops/ascendc-registry-invoke-template` | Registered custom-op template |
| `ops/ascendc-registry-invoke-to-direct-invoke` | `third_party/cannbot-skills/ops/ascendc-registry-invoke-to-direct-invoke` | Invocation migration guidance |
| `ops/ascendc-performance-best-practices` | `third_party/cannbot-skills/ops/ascendc-performance-best-practices` | Operator performance optimization |
| `ops/ops-profiling` | `third_party/cannbot-skills/ops/ops-profiling` | NPU profiling and bottleneck analysis |
| `ops/ops-precision-standard` | `third_party/cannbot-skills/ops/ops-precision-standard` | Dtype-specific precision criteria |
| `ops/ops-theoretical-performance-estimation` | `third_party/cannbot-skills/ops/ops-theoretical-performance-estimation` | Design-time performance modeling |
| `ops/cann-env-setup` | `third_party/cannbot-skills/ops/cann-env-setup` | CANN environment setup guidance |
| `community/ops/ops-perf-diff` | `third_party/cannbot-skills/community/ops/ops-perf-diff` | Experimental performance regression comparison |
| `community/ops/ops-perf-routing-plan` | `third_party/cannbot-skills/community/ops/ops-perf-routing-plan` | Experimental shape-level performance routing |

The upstream feature list also contains Kirin-only, TileLang, Triton, CATLASS, PyPTO, runtime, and unrelated communication skills. They were not imported because they do not directly support this project's current Ascend C operator workflow.
