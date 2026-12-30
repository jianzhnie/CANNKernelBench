---
name: operator-design
description: Design an operator backend, tiling plan, memory layout, and pipeline for CANNKernelBench on Ascend 910C. Use before candidate implementation.
license: CANN-OSL-2.0-derived
---

# CANNKernelBench operator design

This skill adapts CANNBot's Ascend C architect, tiling, and SIMT design guidance
to the repository's backend matrix. Produce a design decision before source
changes.

## Design order

1. Read the task contract and classify the operator as elementwise, reduction,
   index, matrix, attention, convolution, or another supported family.
2. Choose the primary backend from `config/agent_workflow.yaml`. Record the
   fallback backend and the validation backends.
3. Choose SIMD or SIMT execution. For SIMD, budget UB, queues, double buffering,
   tail handling, and synchronization. For SIMT, budget threads, block count,
   DCache, workspace, and direct GM access.
4. Define the Host Tiling fields, Device Kernel stages, layout, launch shape,
   synchronization points, and dtype accumulation policy.
5. List risks and measurable acceptance evidence before implementation.

For Triton-Ascend, add a launch and correctness subsection to the decision.
State the reduction coverage strategy, mask neutral values, accumulation dtype,
stride assumptions, autotune key, safe fallback configuration, and boundary
shapes. The design must identify which choices are validated by the Triton
checklist at `operator-workflow/references/triton-ascend-correctness.md`.

## 910C constraints

Use A2/A3 knowledge for 910C. Do not copy `arch35`, `dav-3510`, RegBase, or
NVIDIA CUDA assumptions into an Ascend C design. Any API claim must include its
CANN version or a local compile check.

## Output

Write `<campaign>/design/decision.md` with the selected route, rejected routes,
tiling and buffer budget, tail and boundary strategy, expected bottleneck, and
the commands that will validate the plan. The architect may write design
artifacts only. Candidate source is changed by the isolated implementer.
