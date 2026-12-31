# Ascend C 审查方法

## 单条发现

1. 识别函数、输入输出和 Host/Kernel 侧别。
2. 建立 H0 安全假设与 H1 风险假设。
3. 收集同文件防御、调用者、字段定义、Tiling 赋值、注册配置和目标 API 文档。
4. 校验证据是否覆盖相同变量、相同执行路径和相同 CANN 版本。
5. 给出 `FAIL`、`SUSPICIOUS`、`PASS` 或 `NOT_APPLICABLE`，同时标注 `HIGH`、`MEDIUM` 或 `LOW` 置信度。

## 级别

| 级别 | 含义 | 示例 |
| --- | --- | --- |
| P0 | 可能直接破坏设备执行、安全或精度 | 越界、未配对同步、明显错误架构 API |
| P1 | 功能或资源契约不完整 | TilingKey 不可达、尾块漏算、UB/workspace 预算缺失 |
| P2 | 性能或维护风险 | 标量热点访问、硬件参数写死、诊断信息不足 |
| P3 | 风格或文档问题 | 命名、注释、报告字段不一致 |

级别和置信度必须分开记录。关键字命中只能产生待核实线索。

## 输出最小字段

```yaml
rule_id: KERNEL-11
severity: P1
status: SUSPICIOUS
confidence: MEDIUM
side: KERNEL
location: kernel/ascendc/op.cpp:42
evidence: [source line, task contract, API reference]
impact: ...
fix: ...
verification: ...
```
