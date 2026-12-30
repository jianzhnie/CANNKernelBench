---
name: triton-ascend-910c
description: Backend-specific Triton-Ascend guidance for CANNKernelBench on Ascend 910C.
license: Apache-2.0-and-CANN-OSL-2.0-derived
---

# Triton-Ascend 910C backend

Use this skill for `kernel/triton` candidates targeting Ascend 910C. The public
entry must launch a reachable `triton.jit` kernel and must pass the AST gate
before NPU work.

## Correctness hard rules

- Cover the complete reduction dimension. Do not autotune a reduction block
  that can truncate a row.
- Use neutral values for masked loads and stores. Use fp32 accumulation for
  reductions and dot products unless the task contract proves otherwise.
- Make contiguity or explicit strides part of the wrapper contract.
- Every autotune key must include dimensions that change the selected config.
- Validate irregular boundary shapes, dtype conversion and special values.
- Host fallback and mixed reference/native routes fail native promotion.

## Execution

Run `validate_triton_impl.py --strict`, then the CPU contract gate, then the
NPU precision gate under the device lock. Profile only after all cases pass.
Record kernel source files, launch grid, autotune key, device, Triton-Ascend and
CANN versions in the candidate artifact.
