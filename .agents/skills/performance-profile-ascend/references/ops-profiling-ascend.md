# Ascend 性能采集与瓶颈分析参考

## 适用范围

这是 `performance-profile-ascend` 对 CANNBot `ops-profiling` 的 910C 本地化
摘要。它统一标准 benchmark、`msprof` 深度 profile、性能对比和瓶颈诊断。
设备身份、源码和二进制证据必须同时记录，不能用 host fallback 或 host wall time
冒充设备性能。

## 工具选择

| 目标 | 工具或入口 | 结果 |
| --- | --- | --- |
| 标准可比较耗时 | 项目 `run_npu_benchmark.py` | 每个 case 的 warmup、同步设备样本和可复现摘要 |
| 深度指标和瓶颈 | `msprof`，按 CANN 版本选择参数 | 原始 profile、pipe、内存和算术指标 |
| `msprof op` 归档 | 只有外部指定或环境明确回落时使用 | 独立归档，不能与 `msprof` 结果混合 |
| 结果摘要 | `performance-profile-ascend/scripts/summarize_profile.py` | 910C schema、性能阶梯和瓶颈结论 |
| 对比验收 | `performance-acceptance/scripts/validate_performance.py` | 完整 case、几何平均、抖动和无回归结论 |

外部指定工具优先。没有指定时先探测 `msprof` 和 `msprof op`。两者都可用时记录
选择依据，不在同一组 baseline/candidate 数据中混用两种计时口径。两者都不可用时
停止采集并报告 CANN 环境问题。

## 标准比较计时

每轮 benchmark 必须固定以下内容。

- 同一个任务契约、输入用例集合、输出 buffer、stream、同步方式、编译产物和 commit。
- 在独占 `npu:<index>` 设备锁内运行。锁超时就是采集失败，不能绕过锁继续跑。
- 先做明确数量的 warmup，再采集固定 iterations。首轮和最终复测都使用同一协议。
- 每个 case 保留原始样本、median、p10、p90、标准差、变异系数和噪声底。
- 记录 `ASCEND_DEVICE_ID`、SoC、CANN、驱动、固件、编译器、测量脚本和启动参数。
- 只有 precision gate 全量通过后才允许 benchmark。

当前项目的 benchmark 入口是：

```bash
python3 .agents/skills/precision-gate/scripts/run_npu_benchmark.py \
  --validate-first --operator <operator> --device npu:0 \
  --warmup 20 --iterations 100 --output <benchmark.json>
```

该命令必须由 `performance-profile-ascend/scripts/npu_device_lock.py` 包裹。自定义
脚本如果改变 warmup、同步、计时窗口或 case 选择，必须另建实验 artifact，不能写入
正式比较结果。

## 深度 profile

深度 profile 只用于解释差异，不能替换标准比较耗时。至少保存以下原始文件或等价
的 CANN 产物。

- `msprof` 原始目录和采集命令。
- kernel、源码、构建产物和 loaded binary 的 SHA256。
- `PipeUtilization`、`Memory`、`ArithmeticUtilization`、`MemoryUB` 和可用的 L2/冲突指标。
- profile 使用的 case、设备、CANN、commit、warmup 和同步方式。
- 由 `summarize_profile.py` 生成的机器可读摘要。

910C 的 profile 字段缺失时写 `null`，不能把缺失填成零。A5/RegBase/VF 专属指标
不能用于推断 910C 的瓶颈。

## 性能阶梯和瓶颈

每份严格 profile 都要提供 `theoretical -> reachable -> current` 三层性能阶梯。

- `theoretical` 表示必需工作量和已测 910C 上限形成的下界。
- `reachable` 在理论下界上加上尾块、搬运、队列、同步、输出和 launch 等已测结构成本。
- `current` 是候选在固定设备和同步协议下的稳定延迟。
- `gap` 要列出当前与 reachable 的差值及归因。
- 无法证明继续优化收益高于噪声底时，写出 stop decision，不把微小差异晋升为 speedup。

瓶颈结论要由指标支持。

| 观察 | 待验证方向 |
| --- | --- |
| MTE2/MTE3 高、Vector/Cube 低 | 对齐、合并搬运、tile 和 double buffer |
| Vector 高、搬运低 | 向量宽度、重复计算、Cast、标量访问 |
| Cube 高但输出慢 | L0C 回写、Fixpipe、布局和输出搬运 |
| 同步等待高 | 队列深度、事件配对、跨核 flag 和负载不均衡 |
| UB 使用接近上限 | tile、buffer 生命周期、复用和尾块路径 |
| case 间抖动大 | 设备锁、热身、频率、allocator、lazy loading 和输入分布 |

聚合指标只能提出假设。要将某一阶段认定为根因，必须绑定原始 profile 或受控变体。

## 对比和回归

- baseline 与 candidate 先分别通过执行身份和 baseline integrity gate。
- 仅比较完整调用链的 device timing，不能比较只包含 kernel 或只包含 host 的一侧。
- 逐用例保留延迟和 speedup，再计算几何平均。几何平均不能掩盖单个 case 回归。
- 首轮 profile 后，只有在证据支持时才调一个 lever。最终复测必须回到相同 case、设备和协议。
- 若结果低于噪声底、源码 digest 不一致、loaded binary 不一致或 precision artifact 过期，结论为 `NOT VERIFIED`。

## 910C 证据格式

```yaml
run_id: <unique-run>
operator: <operator>
case_id: <case>
soc: Ascend910C
target_hardware: 910c
cann: <version>
commit: <git-sha>
execution:
  device: npu:0
  lock_kind: benchmark|profile
  timing_basis: device
  source_digest: <sha256>
  binary_digest: <sha256>
timing:
  warmup: 20
  iterations: 100
  samples_us: [ ... ]
  median_us: <number>
profile:
  mte2_utilization: null
  mte3_utilization: null
  vector_utilization: null
  cube_utilization: null
  ub_usage_bytes: null
  synchronization_wait: null
evidence_files: [ ... ]
```

缺少任一身份、设备锁、precision、原始样本或 profile 文件时，不能输出 `PERF=COLLECTED`。

## 来源和适配说明

内容来源于 CANNBot Skills 的 `ops/ops-profiling`，检查版本采用仓库现有来源记录
`9adcfea34c938203c4aad91b3ce89e4c346344f6`。上游的 CANNBotDSL、分布式多卡和
交互式可视化工具链没有作为本项目默认入口。标准计时和 profile 必须复用本地
benchmark、设备锁、profile schema、performance acceptance 和 profile evidence 门禁。
