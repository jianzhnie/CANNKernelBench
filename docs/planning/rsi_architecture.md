# CANNKernelBench RSI 架构

本文定义 CANNKernelBench 的 RSI 控制面和候选数据面。目标是让每一次搜索都可隔离、可审计、可恢复，并且让性能结论只来自独立 judge、精度门禁和 Ascend 硬件证据。

## 设计结论

原来的两张流程图把任务定义、候选生成、验证、性能和知识沉淀表示成一个循环。实际执行时需要把循环拆成两个边界清晰的平面。

- **Campaign control plane** 负责任务冻结、baseline、预算、设备分配、状态、resume 和最终晋升。
- **Candidate data plane** 负责一个隔离候选的源码、编译、运行、精度、benchmark 和 profile 证据。
- **Independent judge** 位于两个平面之间。它只读取冻结的 task contract、golden、baseline 和 candidate artifact，不读取 Agent 的决策上下文。
- **Knowledge** 只接收已经晋升的候选，或者带完整失败证据的终止候选。中间试验不会污染长期知识。

## 推荐流程

```mermaid
flowchart TD
    C0[创建 campaign] --> C1[冻结 task contract 和配置 digest]
    C1 --> C2[环境检查和架构确认]
    C2 --> C3[生成 task card 和 task review]
    C3 --> C4[校准独立 judge]
    C4 --> C5[建立 immutable baseline]
    C5 --> C6[baseline integrity gate]
    C6 --> C7[API 契约、后端设计和参考精度]
    C7 --> L{trial budget}
    L -->|有预算| Q[选择一个 lever 和一个设备]
    L -->|耗尽| END[终止 campaign]
    Q --> I[创建隔离 candidate worktree]
    I --> S[静态检查和 backend contract gate]
    S -->|失败| R1[分类失败并保留 artifact]
    S -->|通过| CR[Ascend C 代码审查]
    CR -->|失败| R1
    CR -->|通过| N[NPU precision gate]
    N -->|失败| R1
    N -->|通过| IDN[执行身份 gate]
    IDN -->|失败| R1
    IDN -->|通过| B[设备锁内 benchmark]
    B --> A[性能验收]
    A -->|失败| R2
    A -->|通过| F[profile 和瓶颈诊断]
    F --> PE[profile 证据 gate]
    PE --> D{候选决策}
    D -->|保留| K[写 KEEP_PATCH lineage]
    D -->|回滚| R2[写 REVERT_PATCH lineage]
    D -->|证据不足| H[写 HOLD_PATCH]
    K --> M[最终复测和 no-regression gate]
    M -->|通过| G[晋升 reference]
    M -->|失败| R2
    G --> W[知识沉淀]
    R1 --> FC[失败分类器]
    R2 --> FC
    H --> FC
    FC --> T[拆包、重试或暂停]
    T --> L
    W --> L
    END --> Z[campaign checkpoint]
```

关键变化在于，候选性能比较不能直接回到 Agent 生成节点。它必须先经过 `candidate decision`，再由控制面依据 lineage、预算和失败策略决定下一次 trial。

## 两个平面的职责

| 平面 | 负责内容 | 禁止内容 | 主要 artifact |
| --- | --- | --- | --- |
| Campaign control plane | contract digest、baseline digest、trial budget、设备租约、resume、晋升和知识索引 | 修改候选源码、替候选补测、接受无证据 speedup | `campaign.yaml`、`state.json`、`resume_snapshot.json`、`decisions/` |
| Candidate data plane | 单个 worktree 的实现、编译、运行、精度和 profile | 修改任务契约、覆盖 baseline、绕过独立 judge、host fallback | `candidates/<id>/manifest.yaml`、`trials/`、`profiles/`、`gates/` |
| Independent judge | 依据冻结 task contract、Golden 和 calibration 比较 signature、shape、dtype、输出和 tolerance | 导入 Agent 生成的 judge、改变 task contract、依赖候选自报结果 | `gates/judge_definition.json`、calibration artifact |
| Knowledge plane | 从 promoted 或 terminal candidate 提取可复用结论 | 写入未复核的中间假设、把失败原因改写成性能结论 | `.artifacts/rsi/knowledge/<id>.yaml` |

## 状态模型

### Campaign 状态

```mermaid
stateDiagram-v2
    [*] --> PLANNED
    PLANNED --> FROZEN: digest written
    FROZEN --> BASELINE_READY: baseline integrity pass
    BASELINE_READY --> SEARCHING: judge calibrated
    SEARCHING --> VALIDATING: candidate created
    VALIDATING --> SEARCHING: rejected or reverted
    VALIDATING --> PROMOTION_READY: all gates pass
    PROMOTION_READY --> SEARCHING: final rebenchmark fails
    PROMOTION_READY --> PROMOTED: final rebenchmark passes
    SEARCHING --> PAUSED: stale heartbeat or infrastructure failure
    PAUSED --> SEARCHING: resume digest and gates pass
    SEARCHING --> EXHAUSTED: trial budget consumed
    PROMOTED --> [*]
    EXHAUSTED --> [*]
```

### Candidate 状态

现有的 `GENERATED`、`COMPILE_PASS`、`PRECISION_PASS`、`PERFORMANCE_PASS` 和 `PROMOTED` 状态继续保留。它们表示候选的粗粒度生命周期。更细的 gate 结果写入 manifest，不把每个脚本的内部状态扩展成新的全局状态。

每个 candidate manifest 必须同时包含以下字段。

- `candidate_id`、`parent_reference`、`decision_id` 和 `depends_on`
- `task_contract_digest`、`baseline_digest` 和 `workflow_digest`
- `backend`、`selected_device`、`device_lock_id` 和 `trial_id`
- `static_gate`、`compile_gate`、`cpu_precision_gate`、`judge_gate`、`npu_precision_gate`
- `benchmark_artifact`、`profile_artifact`、`per_case_results`
- `failure_class`、`rollback_reason` 或 `promotion_reason`

## Gate 语义

门禁分成三种，避免把不同问题混在一起。

1. **Eligibility gates** 由 contract、environment、API、设计和 baseline integrity 组成。失败时不应消耗 NPU profile 预算。
2. **Correctness gates** 由参考精度、静态检查、Ascend C 代码审查、independent judge 和 NPU precision 组成。失败时不得进行性能晋升。
3. **Evidence gates** 由 execution identity、benchmark、性能验收、原始 profile、profile evidence、repeated run、package 和 no-regression 组成。只有这些都通过，候选才能进入 `PROMOTED`。

失败路由也固定下来。

| 失败类别 | 下一步 | 是否允许原样重试 |
| --- | --- | --- |
| 静态或编译失败 | 记录 source location，拆出单一机制 | 否 |
| 运行时失败 | 记录错误码、shape 和设备，拆包后再试 | 否 |
| 精度失败 | 保留首个失败 case，回到实现修复 | 否 |
| 性能失败 | 保留 profile，写 `REVERT_PATCH`，选择下一个 lever | 否 |
| 设备或工具临时失败 | 保持 digest，重新获取设备租约 | 允许一次，超过预算暂停 |
| 证据不完整 | 写 `HOLD_PATCH`，补齐缺失 artifact | 只允许补证据 |

## 并发和设备策略

- candidate worktree 可以并行创建，数量受 `max_parallel_candidates` 限制，当前配置不超过已声明的 4 个 NPU 设备。
- 同一个 NPU 设备上的 benchmark 和 profiler 必须串行，并共享一个 exclusive lock。
- 同一个 campaign 只处理一个 operator，避免不同 operator 的 baseline 和知识记录互相污染。
- 并行候选不能共享编译缓存、输出 buffer 或 trial artifact 路径。共享的只允许是只读 contract 和 hardware config。

## Resume 和 checkpoint

控制面在这些边界写 checkpoint。

1. contract freeze 后
2. baseline integrity 后
3. 每次 candidate gate 完成后
4. 每次 benchmark/profile 完成后
5. 每个 decision lineage 写入后
6. promotion 或 terminal campaign 结束后

resume 先校验 frozen-input digest、campaign metadata、设备策略和当前 gate artifact，再恢复到最后一个完成的阶段。任何 source、task、hardware、workflow 或 Skill digest 变化都必须新建 campaign。

## 知识沉淀格式

知识卡只写可复用事实。

- 适用 SoC、CANN、compiler、backend 和 dtype
- 触发的 shape、layout、stride 或 workload 条件
- 被验证的 lever、profile 证据和精度结果
- 明确失败的方向和失败类别
- 来源 candidate、commit、trial 和 artifact digest

知识卡不写“Agent 认为应该有效”这类未测结论。`HOLD_PATCH` 不进入默认搜索策略。

## 配置映射

上述架构已经写入 [`config/agent_workflow.yaml`](../../config/agent_workflow.yaml) 的 `execution.rsi_architecture`。关键约束包括 `two_plane`、immutable baseline、one lever per trial、exclusive per device、digest-and-gate replay 和固定 gate order。执行入口是 [`workflow-orchestration`](../../.agents/skills/workflow-orchestration/SKILL.md)，候选证据由 [`candidate-lifecycle`](../../.agents/skills/candidate-lifecycle/SKILL.md) 维护。

后端专属阶段由 `stages.<stage>.backends` 限定。Triton AST gate 只适用于 Triton，Ascend C API 和代码审查只适用于 Ascend C。
