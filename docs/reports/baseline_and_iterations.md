# 基线与优化迭代记录

Level 1 / Level 2 独立 PyTorch 基线、Level 1 优化迭代与平台提交状态。

平台 Job、耗时和测试计数均为历史记录。它们用于复盘，不代表当前线上状态，
提交前需要重新查询平台元数据并重新运行本地门禁。

## 范围

本报告的 Level 1 / Level 2 基线范围包含 15 个函数。当前 `cann_bench` 根包
已经按官方清单导出全部 60 个函数。所有函数都应遵循
`official-tasks/<level>/<operator>/golden.py` 契约（公共参数名、默认值、输出结构、
dtype 与归约语义不变，不含后端 kernel）。

| 等级 | 算子 |
| --- | --- |
| level1 | `exp`, `swi_glu` |
| level2 | `apply_rotary_pos_emb`, `arg_max`, `cross_entropy_loss`, `cummin`, `dynamic_quant`, `gather`, `gcd`, `grid_sampler_3d`, `image_resize_normalize`, `rms_norm`, `scatter`, `softmax`, `unsorted_segment_sum` |

Level 1 签名：`exp(x, base=-1.0, scale=1.0, shift=0.0)`、`swi_glu(input, dim=-1)`；FP16/BF16 中间值按需提升到 FP32，保持输出 dtype。

## 仓库布局

```text
CANNKernelBench/
├── cann_bench/         # 提交函数与后端路由：torch/ ascendc/ tilelang/ torch_npu/ triton/
├── tools/
│   ├── benchmarks/     # benchmark_all / benchmark_backends / native_smoke
│   └── packaging/      # build_submission_archive
├── tests/              # test_baseline_operators / test_backend_adapters
└── build.sh · setup.py
```

CANNBench 专属代码只放在 `cann_bench/` 与 `tools/`；临时 ZIP 与记录放 `/tmp`，不提交 token、JSON/CSV、日志、profiling 或 wheel。

## 本地验证

```bash
python3 -m tools.packaging.build_submission_archive --output /tmp/cannbench-all-levels.zip
python3 -m tools.packaging.verify_submission_archive /tmp/cannbench-all-levels.zip
unzip -t /tmp/cannbench-all-levels.zip
pytest -q tests/test_baseline_operators.py
python3 -m tools.benchmarks.benchmark_all --device cpu --levels level1 level2
```

CANN 9.1 容器做纯 CPU 检查需 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`；smoke test 4 项通过，benchmark 为 15 个函数各打印一行时延。这些不构成 NPU 正确性/性能结论。

## Level 1 优化迭代

把契约证据、实现决策与性能结论分开，避免把「后端不可用」误当「测得的加速」。

| 迭代 | 路线 | 证据 | 决策 |
| --- | --- | --- | --- |
| 0 | PyTorch 基线 | CANN 9.1 CPU smoke 与独立参考通过 | 保留为参考 |
| 1 | NPU 原生 `torch_npu.npu_swiglu`（`exp` 走普通派发） | `torch_npu==2.14.0` 提供 `npu_swiglu`；`managed=false` 无计时 | 仅 NPU 使用，待 Runner 结果对比 |
| 2 | 独立 Ascend C / TileLang / Triton kernel | 13 契约测试通过；NPU 编译计时待资源 | 与独立 FP32 参考对比 |
| 3 | CoreDim 安全持久化 tiling | grid 收敛到 65535，多余 block 在 program 内处理 | 大 case 保留，待 NPU 复核 |
| 4 | CANNBot RSI 有界搜索 | 待 campaign / adapter / NPU 资源齐备 | 通过正确性·方差·打包门禁才接受 |
| 5 | 编译期 Exp 快路径（仅 `exp`） | Triton 特化自然指数，TileLang 省 3 个向量操作 | 待 NPU 精度与时延确认 |
| 6 | NPU bring-up 与有界 RSI 扫描 | 授权 Ascend910 通过 CANN 9.1 检查，修复生成器/命名空间/同步/注解 | 只保留同步重复测量且过精度 |
| 7 | block size 与激活特化 | Exp 1024×4096 FP16：Triton 2048 `0.095 ms` vs 原始 `0.173 ms`；TileLang 2048 `0.286 ms` | Exp 用 Triton 2048、SwiGLU 用 1024；TileLang 待更多 shape |

## CANNBot 与 RSI 状态

CANNBot 插件族已装在忽略目录 `.cannbot` / `.codex`：`kernel-target-driven-rsi` 提供 CostModel 引导的候选演化，`ascendc-ops-perf-evolution` 提供多轮 worker/reviewer 搜索；知识索引含 12,572 张卡片，无独立 `cann-bot-rsi` 可执行程序。本地 RSI 循环已在显式授权下激活（独立 PyTorch 参考 + 同步计时），但完整 runner 仍缺适配器、封存参考与设备 profile，共享控制器 `managed=false`，未做队列分配。任何生成代码须过任务契约与独立 PyTorch 对比。

## 可复现检查与本地测量

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3 -m tools.benchmarks.benchmark_all --device cpu --levels level1 level2
python3 -m tools.benchmarks.benchmark_backends --operator exp --device cpu --rows 1024 --width 4096
python3 -m tools.benchmarks.benchmark_backends --operator swi_glu --device cpu --rows 1024 --width 4096
pytest -q tests/test_baseline_operators.py tests/test_backend_adapters.py
```

1024×4096 FP16 实测（单设备本地值，非榜单/模型级结论）：Exp 原始 `0.173` / Ascend C `0.172` / TileLang `0.304` / Triton `0.095` ms；SwiGLU 原始 `0.076` / torch_npu `0.026` / Ascend C `0.169` / TileLang `0.328` / Triton `0.142` ms。样本均过独立参考。NPU 运行用 `--device npu`（前后同步），FP32/BF16/非对齐 case 亦通过精度检查；结果只作本地证据，不以 CSV/JSON/日志提交。

## 平台提交状态

线上 `official-tasks` 版本 `2.1.1`，在线 `910c` runner。原始 PyTorch 基线以 `implementation_language=other`、`is_private=true` 记录，算子列表须为上面精确的 15 个。

首批 10 算子私有批次 `job_8b59eb04f1cb`（仍在排队），剩余 5 算子额度重置后提交，第二批 `job_e603b12900eb`；终态前不算完成评测。聚合方案 `jianzhnie-level1-level2-baseline`；token 只放环境变量。
