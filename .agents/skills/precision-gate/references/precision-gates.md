# 精度门禁

按以下顺序执行门禁，每个门禁都要在 campaign artifact 根目录写入证据。

1. **静态契约**。确认算子已导出，函数签名与任务契约一致。
2. **CPU Golden**。使用 `tools.benchmarks.validate_all_cpu`，让每个受限公开测例对拍 `golden.py`。
3. **NPU 精度**。在 `npu:0` 执行相同的受限测例，比较输出结构、shape、dtype 和数值。
4. **边界与特殊值**。明确保留 NaN、Inf、空输入、非连续输入、整数索引、尾块和零尺寸测例。
5. **Holdout**。执行私有或生成的测例，但不能把这些测例暴露给候选实现。

跳过的测例记录为 `skip`，不能增加通过数量。已知 baseline 失败只有在存在可复现的 baseline 报告且候选没有引入回归时，才能记录为 `known_baseline_failure`。

默认使用仓库的容差策略。算子专属阈值必须写入任务卡和最终报告。
