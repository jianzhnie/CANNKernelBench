---
name: ascendc-910c
description: Backend-specific Ascend C guidance for CANNKernelBench on Ascend 910C.
license: CANN-OSL-2.0-derived
---

# Ascend C 910C backend

Use this skill for `kernel/ascendc` candidates only. Keep Host Tiling, Device
Kernel, UB, GM, MTE2/MTE3, Vector/Cube, synchronization, tail handling, and
bisheng build evidence in the campaign design.

## Required checks

- Read the task contract and the 910C hardware profile before editing.
- Compile with the project CANN/bisheng path. Record CANN, compiler, SoC and
  commit in the artifact.
- Validate aligned, tail, zero-size, dtype and boundary cases before profiling.
- Keep the SDK read-only and do not copy A5/950 or CUDA assumptions.
- A host implementation is a reference or bring-up route. It cannot satisfy a
  native Ascend C promotion gate.

## Evidence

Record tiling fields, core partition, buffer sizes, queue/synchronization points,
compile command, runtime command and profile artifact under the campaign.
