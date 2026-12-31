# CANNKernelBench 本地 Skills

本目录只承载 CANNKernelBench 的活动 Skill。工作流注册表
[`config/agent_workflow.yaml`](../../config/agent_workflow.yaml) 是唯一的路由来源，
每个注册项的 `source`、`entrypoint`、`references` 和 `script` 都必须指向本目录下的
同一个 Skill。

## 目录分层

| 层 | 职责 | 规范 owner |
| --- | --- | --- |
| 控制面 | 工作流顺序、任务契约、候选状态、晋升、交付和知识 | `workflow-orchestration`、`task-contract-review`、`candidate-lifecycle` |
| 硬件与设计 | 环境、架构、文档、API、Tiling、代码审查和运行时诊断 | `environment-ascend-910c`、`npu-arch`、`ascendc-docs-search`、`ascendc-api-best-practices`、`design-ascend-910c`、`ascendc-code-review`、`ascendc-runtime-debug` |
| 后端实现 | Ascend C、Triton-Ascend、TileLang-Ascend 的实现和构建约束 | `backend-ascendc-910c`、`backend-triton-910c`、`backend-tilelang-910c` |
| 精度、性能与证据 | 正确性、设备测量、性能判定、Profile 证据和执行身份 | `precision-gate`、`performance-profile-ascend`、`performance-acceptance`、`profile-evidence`、`execution-identity` |

## 合并和去重规则

- 任务契约和实现前审查统一归 `task-contract-review`。
- 环境查询和 `ascendc-env-check` 迁移内容统一归 `environment-ascend-910c`。
- 算子设计和 Tiling 设计统一归 `design-ascend-910c`。
- Ascend C API 规则只归 `ascendc-api-best-practices`，代码静态规则只归
  `ascendc-code-review`。`backend-ascendc-910c` 只保留实现、编译和运行参考。
- `performance-profile-ascend` 负责采集和瓶颈分析，`performance-acceptance` 负责
  性能是否通过，`profile-evidence` 负责证据绑定，三者不复制彼此的验收规则。
- `candidate-lifecycle` 是交付和知识沉淀的唯一 owner，避免单独的 delivery Skill
  与候选晋升规则分叉。
- 每个 Skill 的 `SKILL.md` 只描述边界和入口，详细规则放在该 Skill 的
  `references/`，机器校验放在 `scripts/`，输入样例放在 `templates/`。

## 统一执行链

工作流只允许按以下顺序推进，具体命令和证据路径以配置为准：

`environment → npu_arch → task_contract → task_review → independent_judge → api_contract → baseline_integrity → backend_design → reference_precision → candidate_implementation → static_precheck → ascendc_code_review → npu_precision → execution_identity → benchmark → performance_acceptance → profiling → profile_evidence → promotion → packaging → knowledge`

`torch_npu` 只用于 reference smoke 和 bring-up 诊断。native precision、benchmark 晋升和 host fallback 都必须失败关闭。

工作流校验器会检查活动 Skill、来源路径、冻结输入、阶段依赖和必需证据。新增规则应放在唯一 owner 的 Skill 中，并通过配置引用，避免在多个 Skill 复制同一条门禁。

后端专属阶段必须声明 `stages.<stage>.backends`。Triton AST gate 只运行在 Triton 候选，Ascend C API 和代码审查只运行在 Ascend C 候选。

## 第三方副本

`.agents/skills/third_party/` 是被忽略的上游资料缓存，保留用于溯源和人工借鉴。
它不属于活动 Skill，不进入工作流注册表，不应被递归扫描器加载或执行。第三方来源、
版本和许可证见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 版本和硬件

SoC、架构、CANN、Python、编译器和 Profiling 工具以
[`config/hardware_910c.yaml`](../../config/hardware_910c.yaml) 为准。Skill 文档和模板
不得写死另一套 CANN 版本。模板中的 `<from config/hardware_910c.yaml>` 必须在生成
campaign artifact 时替换为实际值。

## 修改后检查

```bash
python3 -m tools.workflow_config --check --json
pytest -q tests/test_skill_format.py tests/test_skill_registry_quality.py
```

新增 Skill 时必须同时更新工作流注册表、层级路由、来源声明和对应测试。孤儿目录、
重复 owner、缺失脚本或失效引用都应在本地检查阶段失败。
