# Triton-Ascend 正确性清单

候选进入性能循环前，使用本清单检查 `kernel/triton`。官方任务契约和 `golden.py` 仍然是签名、输出结构、dtype、容差和支持布局的权威来源。

## 归约覆盖

- 单个 program 的归约必须覆盖完整归约轴。轴长度超过合法 Triton block 时，使用分阶段归约，不能让 autotune 配置截断行。
- 只有在每个配置都证明覆盖契约维度时，才可以 autotune 控制归约覆盖范围的 block 参数。
- 精度运行至少包含最小、对齐、非对齐和最大契约维度。

## Mask 值与边界

- 加法加载、dot 和求和在缺失元素应为中性值时使用 `other=0.0`。
- softmax logits 等基于最大值的归约使用 `other=-inf`。输入允许无穷值或 NaN 时，以任务契约为准。
- 尾块的加载和写回全部使用 mask。测量性能前先验证不规则 shape。
- 指针计算和 mask 必须与真实 stride 一致。包装器可以要求 contiguous，或者 Kernel 显式携带 stride，不能静默假设连续布局。

## 累加与 dtype

- 归约和 dot 默认在 `tl.float32` 中累加，除非任务契约记录了其他已证明的策略。
- 只在最终写回时转换为契约要求的输出 dtype。
- 保持官方 golden 的输出 shape、dtype、结构和特殊值行为。

## Autotune 与 launch

- 编译期参数使用 `tl.constexpr` 标记。
- autotune key 包含每个影响性能配置选择的问题维度。
- 至少保留一个安全 fallback 配置。资源裁剪可以移除灾难性配置，但不能返回空配置列表。
- 运行时可提供时，在候选证据中记录选中的配置和后端版本。

## 验证顺序

1. 对 golden 运行 CPU contract gate。
2. 使用 Triton 后端和所有适用契约测例运行 NPU 精度。
3. 在每设备锁内运行同步 benchmark。
4. 只有精度通过后才收集 Profile。
5. 晋升后不使用缓存计时，重新运行最终候选。

NPU 验证使用仓库包装器并指定 Triton 后端：

```bash
python3 .agents/skills/performance-profile-ascend/scripts/npu_device_lock.py \
  --device auto --kind benchmark -- \
  python3 -m tools.benchmarks.validate_npu \
  --backend triton --device {device} --levels level1 level2
```

Profile 命令对选定设备使用同一把锁：

```bash
python3 .agents/skills/performance-profile-ascend/scripts/npu_device_lock.py \
  --device auto --kind profile -- msprof ...
```

包装命令中的 `{device}` token 会替换为分配的设备值。禁止在同一 NPU 上并发运行 benchmark 和 Profile。
