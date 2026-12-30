---
name: tilelang-ascend-910c
description: Backend-specific TileLang-Ascend guidance for CANNKernelBench on Ascend 910C.
license: Apache-2.0-and-CANN-OSL-2.0-derived
---

# TileLang-Ascend 910C backend

Use this skill for `kernel/tilelang` candidates targeting Ascend 910C. Keep
TileLang schedules, layouts, tiles, pipeline stages and launch metadata in the
design artifact. Do not mix TileLang assumptions with Ascend C or Triton code.

## Required checks

- Verify `tilelang` and `tilelang.language` imports before candidate work.
- Compile and run a minimal NPU smoke through the configured device lock.
- Validate task cases, dtype and boundary shapes before benchmark or profile.
- Record schedule, tile sizes, pipeline depth, device, CANN and compiler/tool
  versions. Unknown profile values stay null.
- Host fallback is a bring-up result and cannot pass native promotion.
