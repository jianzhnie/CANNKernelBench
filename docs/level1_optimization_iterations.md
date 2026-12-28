# Level 1 operator optimization iterations

This document tracks the level 1 `exp` and `swi_glu` development loop. It keeps contract evidence, implementation decisions, and performance claims separate so an unavailable backend cannot be mistaken for a measured speedup.

## Contract and baseline

The source of truth is `kernelbench/official-tasks/level1/<operator>/`. The public functions are `exp(x, base=-1.0, scale=1.0, shift=0.0)` and `swi_glu(input, dim=-1)`. The baseline computes the official PyTorch formulas, promotes FP16 and BF16 intermediate values to FP32 where required, preserves output dtype, and keeps shape and attribute semantics unchanged.

The implementation and test files are all under `kernelbench/`:

```text
kernelbench/
├── cann_bench/torch/elementwise.py
├── cann_bench/ascendc/
│   ├── runtime.py
│   ├── ascendc.cpp
│   ├── exp.py
│   └── swi_glu.py
├── cann_bench/tilelang/
├── cann_bench/torch_npu/
└── cann_bench/triton/
├── tests/test_baseline_operators.py
├── tests/test_backend_adapters.py
├── tools/benchmark_rsi_iterations.py
└── tools/benchmark_backends.py
```

## Iteration log

| Iteration | Route | Operators | Evidence | Decision |
| --- | --- | --- | --- | --- |
| 0 | Raw PyTorch baseline | `exp`, `swi_glu` | CANN 9.1 容器 CPU smoke 和独立参考路径通过 | Keep as the independent reference |
| 1 | Native `torch_npu.npu_swiglu` dispatch on NPU, PyTorch fallback elsewhere | `swi_glu` | The installed `torch_npu==2.14.0` exposes `npu_swiglu`; NPU timing is unavailable because shared superpod mode is `managed=false` | Use only on NPU and compare against Iteration 0 after a queued Runner result |
| 1 | Native torch NPU dispatch | `exp`, `swi_glu` | `torch_npu.npu_swiglu` is available. `exp` uses the normal PyTorch NPU dispatch because no dedicated `npu_exp` symbol is installed. NPU timing is unavailable because shared superpod mode is `managed=false` | Keep the independent PyTorch formula as the reference |
| 2 | Standalone Ascend C, TileLang-Ascend and Triton-Ascend kernels | `exp`, `swi_glu` | Self-contained sources and launchers are implemented under `kernelbench`. 13 contract tests pass. NPU compilation and timing are pending resource admission | Compare every route against the independent FP32-accumulating reference |
| 3 | CoreDim-safe persistent tiling | `exp`, `swi_glu` | Triton and TileLang now clamp the launch grid to 65535 and process extra blocks inside each program. Python configuration tests and package validation pass | Retain the change for large cases, then confirm latency and precision on NPU |
| 4 | CANNBot RSI bounded search | `exp`, `swi_glu` | `kernel-target-driven-rsi` and `ascendc-ops-perf-evolution` are installed. The runner is not started until a campaign, baseline adapter, and queued NPU resource are available | Accept a candidate only after correctness, variance, and package gates pass |
| 5 | Compile-time Exp fast path | `exp` | Triton specializes the natural exponential case and TileLang omits three vector operations when `base <= 0`, `scale == 1`, and `shift == 0`. Container syntax and 13 contract tests pass. NPU timing is unavailable | Retain only after NPU precision and latency checks confirm the specialization |
| 6 | NPU bring-up and bounded RSI sweep | `exp`, `swi_glu` | An explicitly authorized Ascend910 host passed the CANN 9.1 device and dependency checks. The NPU benchmark generator, Ascend C namespace and final synchronization, and TileLang annotation compatibility were fixed. All measured routes passed the independent reference | Keep only candidates with synchronized repeated measurements and contract precision |
| 7 | Backend block-size and activation specialization | `exp`, `swi_glu` | Triton block 2048 reached `0.095 ms` for FP16 Exp at 1024×4096 versus raw `0.173 ms`. Block 1024 was best for smaller SwiGLU cases. TileLang block 2048 reduced Exp to `0.286 ms`. Triton and TileLang precision checks passed. An incorrect Ascend C Sigmoid intrinsic result was rejected | Retain Triton 2048 for Exp and 1024 for SwiGLU. Keep TileLang 2048 pending more shapes |

## CANNBot and RSI status

The repository skill and toolkit reference define the CANNBot routes and the RSI boundary. The project now has the CANNBot plugin family installed under the ignored `.cannbot` and `.codex` directories. `kernel-target-driven-rsi` supplies CostModel-guided candidate evolution and CANNBench verification. `ascendc-ops-perf-evolution` supplies multi-round worker/reviewer search. The knowledge index contains 12,572 cards and direct discovery succeeds. There is no standalone `cann-bot-rsi` executable. No generated code is accepted without the task contract and an independent PyTorch comparison.

The local RSI loop is active under explicit experiment authorization. It uses the installed CANNBot knowledge and bounded candidate sweeps on the NPU container, with an independent PyTorch reference and synchronized timing. The full `kernel-target-driven-rsi` runner remains gated because this standalone package still lacks its adapter, sealed reference, and device profile. The shared controller reports `managed=false`, so no queue allocation was performed.

## Reproducible checks

Run the route comparison from the repository root:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python kernelbench/tools/benchmarks/benchmark_rsi_iterations.py --device cpu
python kernelbench/tools/benchmarks/benchmark_backends.py --operator exp --device cpu --rows 1024 --width 4096
python kernelbench/tools/benchmarks/benchmark_backends.py --operator swi_glu --device cpu --rows 1024 --width 4096
pytest -q kernelbench/tests/test_baseline_operators.py
pytest -q kernelbench/tests/test_backend_adapters.py
```

The current container results are 13 passing contract tests, a valid CANNBench
archive, and synchronized NPU measurements. At 1024×4096 FP16, Exp measured raw
`0.173 ms`, Ascend C `0.172 ms`, TileLang `0.304 ms`, and Triton `0.095 ms`
after the block sweep. SwiGLU measured raw `0.076 ms`, torch_npu `0.026 ms`,
Ascend C `0.169 ms`, TileLang `0.328 ms`, and Triton `0.142 ms`. All reported
samples passed the independent reference checks. These are one-device local
measurements, not a leaderboard score or a model-level speedup claim.

For an NPU run, first follow the project and shared superpod resource protocols, then use `--device npu`. The benchmark synchronizes the NPU before starting and stopping its measured interval. FP32, BF16, and non-aligned cases also passed the reported precision checks. Results remain local evidence and are not committed as CSV, JSON, or log artifacts.

## Remote evaluation state

The level 1 operators are included in the first private CANNBench batch. That job is `job_8b59eb04f1cb` on `official-tasks` version `2.1.1` targeting `910c`, and it remains queued at the time of this update. The second private batch covers the remaining level 2 operators as `job_e603b12900eb`. Neither job is treated as successful until the platform reports a terminal state with correctness and performance evidence.
