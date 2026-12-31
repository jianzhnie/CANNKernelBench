# Ascend C 代码检视参考

## 适用范围

这是 `backend-ascendc-910c` 对 CANNBot `ascendc-code-review` 的 910C 本地化
摘要。用于检视 `kernel/ascendc` 的 Host Tiling、Device Kernel、布局、同步、
精度和构建入口。它只产生审查证据，不代替编译、CPU 对拍、NPU 精度或性能门禁。

## 检视入口

1. 先确定检视范围和代码侧别。Host 关注 `kernel/ascendc` 的入口、Tiling、参数和错误返回，Kernel 关注 Device 代码、搬运、计算、Buffer 和同步。
2. 先读任务契约、设计记录和对应的 API 参考，再按代码段建立假设。
3. 对每一条风险追踪调用链、字段来源、Host 下发和 Kernel 消费，不能只按关键字命中判定。
4. 每条结论附文件、行号、代码片段、适用规则、证据来源、置信度和修复建议。
5. 静态检视没有证明的运行时行为标记为 `SUSPICIOUS` 或 `UNVERIFIED`，不能写成通过。

工作流中的静态脚本接收本轮候选的变更文件或变更目录，而不是默认扫描整个历史
后端。历史代码中的既有告警仍需独立处理，不能被误报成当前候选新增问题。

## 检视优先级

| 级别 | 根因 | 典型问题 |
| --- | --- | --- |
| P0 | 直接破坏安全、精度或设备执行 | 越界、未配对同步、错误架构 API、host fallback 冒充设备实现 |
| P1 | 功能或资源契约不完整 | shape/dtype/format 漏检、TilingKey 不可达、workspace/UB 预算不足、尾块漏算 |
| P2 | 性能或可维护性风险 | 标量热点访问、逐行 DMA、重复分配、硬件参数写死、诊断信息不足 |
| P3 | 风格和文档问题 | 命名、注释、报告字段不一致 |

级别和置信度分开记录。高置信度需要可复核的代码和文档证据，不能用历史问题数量
或作者“已经测试”的描述替代证据。

## Host 检视清单

### 入口、属性和空输入

- 注册的每个算子都有与入口一致的 shape/type 推导和 Tiling 路径。
- `platform`、SoC、dtype、format、rank、shape、optional 输入和空 tensor 在实际消费前校验。
- `aclrtSetDevice` 之后才查询设备信息，核数使用对应的 Vector/Cube/AI Core 属性，不写死 block 数。
- Host 和 Kernel 使用同一份字段定义、单位、对齐长度、尾块规则和 TilingKey。
- 失败路径返回明确错误，不吞掉编译、运行、精度或设备错误。
- Host 文件不包含 `kernel_operator.h`，Device 文件不依赖 Host 专属头文件。

### Tiling 和资源

- 输入 shape、numel、stride 和字节数在溢出前使用足够位宽，并检查除零。
- UB、workspace、队列深度、double buffer 和库 API workspace 的峰值生命周期都计入预算。
- 每个合法 dtype/format/SoC/模式都能选择一个已注册、已编译且可达的 Kernel 实现。
- 模板参数只表达实现策略，不把运算 dtype 偷塞进不支持的 Tiling 模板声明。
- TilingKey、binary 配置、Host 选择和 Kernel 分支使用同一个键集合。

### 日志和错误

- 日志中的算子名从 context 或已验证的入口信息获取，不在正常路径硬编码名称。
- 用户可修正的 shape、dtype、format、属性错误使用目标 CANN 版本已注册的参数诊断。
- 下层已经首报根因时，包装层只记录上下文并透传状态，不能重复上报或改写错误语义。
- 失败路径保留可操作信息、返回值和资源清理。错误码建议必须附目标版本的宏定义和注册证据。

## Kernel 检视清单

### 数据搬运和标量访问

- GM↔UB 不确定对齐时使用 `DataCopyPad`，严格 32B 连续快路径才使用 `DataCopy`。
- UB 起始地址、stride 单位、blockLen、blockCount、gap 和尾块写回都与 API 语义一致。
- `GlobalTensor::GetValue/SetValue` 不出现在生产热点路径。`LocalTensor::GetValue(0)` 只有在低频标量决策或归约结果消费时才可保留。
- 非连续二维搬运优先用一次可描述的 DMA，避免逐行下发造成同步和性能退化。

### Buffer、同步和控制流

- `AllocTensor/FreeTensor`、`EnQue/DeQue` 和队列槽位生命周期成对闭合。
- `SetFlag/WaitFlag`、`CrossCoreSetFlag/CrossCoreWaitFlag` 使用同一 event/flag，并覆盖所有分支和退出路径。
- 只有确实需要的 pipe barrier 保留，禁止 `PipeBarrier<PIPE_ALL>` 作为默认修复手段。
- 边界线程不能在参与必要同步前提前退出。SIMT/VF 路径先核对目标 CANN 的线程和同步约束。
- `SetAtomicAdd/Max/Min` 的启用范围明确，目标 GM 已初始化，完成后调用 `DisableDmaAtomic()`。

### 精度、布局和 API

- Host 的有效长度和 Kernel 的对齐长度一致，尾块不会读写 padding 之外的数据。
- 中间累加 dtype、Cast RoundMode、舍入、归约顺序和特殊值处理符合任务契约。
- ND2NZ、LoadData、Fixpipe、MatMul、GMM 和通信 API 的字段单位来自当前 devkit，不套用其它接口的 stride 规则。
- 不在 910C 引入未经验证的 DAV_3510/A5 专属 API、RegBase 路径或构建选项。
- 设备代码不使用标准库数学函数、动态分配或 host fallback。

## 证据判定

对每个候选问题使用以下过程。

1. **识别代码段**。记录函数、输入输出和执行路径。
2. **建立假设**。H0 表示代码安全，H1 表示存在风险。
3. **收集证据**。读取同文件防御、调用函数、字段定义、Tiling 赋值、注册配置和 API 文档。
4. **验证证据**。声称“上游已校验”必须给出实际校验语句和变量等价链，不能只因为字段来自 TilingData 就判定安全。
5. **决策**。明确 `FAIL`、`SUSPICIOUS`、`PASS` 或 `NOT APPLICABLE`，并说明静态、CPU 和 NPU 证据边界。

静态规则命中只能作为线索。无法读取完整调用链、目标头文件或构建配置时，必须列为证据缺口。

## 910C 审查输出模板

```text
rule_id: KERNEL-...
severity: P0|P1|P2|P3
status: FAIL|SUSPICIOUS|PASS|NOT_APPLICABLE
confidence: HIGH|MEDIUM|LOW
side: HOST|KERNEL|MIXED
location: path:line
evidence:
  - source code and line range
  - task/design/API reference
  - build or runtime result when available
impact: ...
fix: ...
verification: ...
```

报告必须区分“代码检视发现的问题”和“尚未通过编译/精度/性能门禁”。代码检视
不能单独晋升候选，也不能将审查意见改写成 benchmark 结论。

## 来源和适配说明

内容来源于 CANNBot Skills 的 `ops/ascendc-code-review`，检查版本采用仓库现有
来源记录 `9adcfea34c938203c4aad91b3ce89e4c346344f6`。上游 PR 编排、外部 GitCode
抓取和领域仓库规则没有作为本地默认流程，保留了适合 CANNKernelBench 任务契约、
910C 后端和 evidence-based gate 的检视规则。
