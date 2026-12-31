---
name: ascendc-code-review
description: 对 Ascend C Host Tiling、Device Kernel 和调用接口执行 910C 静态代码审查，输出带行号、证据、置信度和修复建议的风险清单。
license: CANN-OSL-2.0-derived
---

# Ascend C 代码审查

## 适用范围

用于 `kernel/ascendc` 候选进入编译和精度门禁前的只读审查。它覆盖接口边界、Host/Kernel 侧别、TilingKey、搬运、Buffer、同步、精度和 910C 架构约束。静态审查结果只用于风险分流，不能替代编译、CPU 对拍、NPU 精度或性能验收。

## 审查路由

- 文件审查先识别 `op_host`、`op_graph`、`op_api` 和 `op_kernel` 侧别，再按 Host、Kernel 和混合调用链分组。
- 快速审查只回答明确的风险问题，仍需保留文件、行号和代码片段。
- 设计一致性审查同时读取任务契约、Tiling 设计和接口参考，核对 Host 下发字段与 Kernel 消费字段。
- 当前本地静态入口是 `review_ascendc_code.py`。它只接收当前隔离候选的源码范围。

## 证据方法

每条发现都按代码段建立 H0 和 H1 假设，检查调用链、字段来源、注册配置、TilingKey 和 API 版本证据。报告必须包含 `rule_id`、`severity`、`status`、`confidence`、`side`、文件行号、原始代码、证据缺口、影响、修复建议和验证方式。

静态命中默认是 `SUSPICIOUS` 或 `UNVERIFIED`。只有完整调用链和目标 CANN 头文件、构建或运行证据支持时，才可以写成 `FAIL` 或 `PASS`。本地规则是上游 `ascendc-code-review` 的 910C 裁剪版，不宣称覆盖上游全部领域规则。

## 重点规则

- Host 侧核对入口、属性、dtype、format、shape、空 tensor、platform、错误返回和 TilingKey 可达性。
- Kernel 侧核对 GM/UB 对齐、DataCopyPad、尾块、Alloc/Free、EnQue/DeQue、SetFlag/WaitFlag、PipeBarrier 和原子初始化。
- 禁止在设备生产路径使用动态内存、标准库数学函数、逐元素 GlobalTensor 访问和未经验证的 A5/DAV_3510 API。
- 直接触及除零、越界、指针、溢出、数据竞争、资源泄漏、错误码首报和接口版本漂移时按 P0/P1 优先处理。

审查方法见 [review-methodology.md](references/review-methodology.md)，规则索引见
[rule-index.md](references/rule-index.md)，详细 910C 规则见
[code-review-rules.md](references/code-review-rules.md)。

## 验证

```bash
python3 .agents/skills/ascendc-code-review/review_ascendc_code.py \
  <candidate_ascendc_source_root> --strict --json \
  --output .artifacts/rsi/<operator>/<campaign>/gates/ascendc_code_review.json
```

`<candidate_ascendc_source_root>` 必须指向当前隔离候选的源码范围。审查整个历史后端时出现的既有告警不能自动归因于当前候选。

## 边界

审查角色只写 `.artifacts/rsi` 证据，不修改任务契约、参考实现、候选源码或 SDK。P0/P1 发现必须阻止后续编译或进入人工复核，审查报告不能单独触发候选晋升。
