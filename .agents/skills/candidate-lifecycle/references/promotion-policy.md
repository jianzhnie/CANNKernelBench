# 候选晋升策略

晋升是基于证据的决策，不会隐式修改源码。

## 必须通过的门禁

- 编译、运行、精度和归档门禁全部通过。
- 目标硬件与 `Ascend910C` 和 `910c` 一致。
- 至少有三次相互独立的设备计时运行。
- 变异系数不超过 `0.05`。
- 所有必需测例都没有回归。
- 至少附带一份已验证的 Profile 报告。
- 记录候选 commit 和 artifact 路径。

候选报告应分别给出正确性、稳定性和性能结果。使用中位延迟以及 p10/p90 分布，不能只保留单次最佳样本。

## 状态转换

```text
GENERATED -> COMPILE_PASS -> PRECISION_PASS -> PERFORMANCE_PASS -> PROMOTED
     |             |               |                  |
     v             v               v                  v
DISCARDED      DISCARDED       DISCARDED          DISCARDED
```

`promote_candidate.py` 写入决策记录和 `PROMOTED` 标记，不会把代码复制到 reference 目录。维护者随后可以审查 commit，再执行合并或 cherry-pick。`rollback_candidate.py` 记录丢弃结果，不删除证据。
