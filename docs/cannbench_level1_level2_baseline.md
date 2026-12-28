# CANNBench level 1 and level 2 baseline

This document records the repository-local PyTorch baseline for every official level 1 and level 2 operator. It is a development and submission guide, not a replacement for the live benchmark contract.

## Scope

The package exports 15 functions from `kernelbench/cann_bench/__init__.py`.

| Level | Operators |
| --- | --- |
| level1 | `exp`, `swi_glu` |
| level2 | `apply_rotary_pos_emb`, `arg_max`, `cross_entropy_loss`, `cummin`, `dynamic_quant`, `gather`, `gcd`, `grid_sampler_3d`, `image_resize_normalize`, `rms_norm`, `scatter`, `softmax`, `unsorted_segment_sum` |

Each implementation follows the corresponding `kernelbench/official-tasks/<level>/<operator>/golden.py` contract. The package preserves public argument names, defaults, output structure, dtype rules, and reduction semantics. Backend-specific kernel code is intentionally absent from this baseline.

## Repository layout

```text
kernelbench/
├── cann_bench/                    # submission functions and backend routes
├── build.sh                       # Runner build entry point
├── setup.py                       # wheel metadata
├── tests/test_baseline_operators.py     # independent PyTorch smoke checks
└── tools/
    ├── benchmark_baseline.py  # synchronized representative benchmark
    └── build_submission_archive.py
```

All CANNBench-specific code stays under `kernelbench/`. The temporary ZIP and benchmark records belong under `/tmp` or another run directory outside Git. Do not commit tokens, JSON or CSV reports, logs, profiling data, or generated wheels.

## Local validation

Run these commands from the repository root:

```bash
python kernelbench/tools/packaging/build_submission_archive.py --output /tmp/cannbench-level1-level2.zip
python .agents/skills/cannbench-operator-workflow/scripts/validate_submission.py /tmp/cannbench-level1-level2.zip
python .agents/skills/cannbench-operator-workflow/scripts/validate_skill.py --archive /tmp/cannbench-level1-level2.zip
pytest -q kernelbench/tests/test_baseline_operators.py
python kernelbench/tools/benchmarks/benchmark_baseline.py --device cpu
```

In the CANN 9.1 container, the current torch and torch_npu packages require `TORCH_DEVICE_BACKEND_AUTOLOAD=0` for CPU-only checks. The smoke test has four passing test functions and the benchmark prints one latency line for each of the 15 functions. These checks do not establish NPU correctness or performance.

## Platform submission

The live benchmark metadata currently reports `official-tasks` version `2.1.1` and an online `910c` runner. The raw PyTorch baseline is recorded with `implementation_language=other`, `is_private=true`, and a job tag that identifies the level 1 and level 2 batch. The selected operator list must contain the exact 15 function names above.

The account had 10 credits while the complete 15-operator submission required 15. The first private batch of 10 operators was accepted and queued as `job_8b59eb04f1cb`. The remaining five operators must be submitted after the quota reset. Do not describe the first batch as a completed benchmark until the job reaches a terminal state and its correctness and performance results have been retrieved.

The platform aggregation scheme created for this baseline is `jianzhnie-level1-level2-baseline`. Keep the token from `cannbench_token.txt` in an environment variable only, and never place it in this document, the ZIP, or Git history.
