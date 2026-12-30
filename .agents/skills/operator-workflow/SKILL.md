---
name: operator-workflow
description: Project-level orchestration for the local CANNKernelBench task, design, precision, performance, candidate, delivery, and knowledge Skills on Ascend 910C.
---

# CANNKernelBench operator workflow

This is the project entrypoint. It routes work to the local Skills under
`.agents/skills/` and keeps their outputs tied to the repository's contracts and
executable gates. The local Skills are focused adaptations of selected
ForgeKernel, KDA, and CANNBot practices. Their scripts and the project contracts
remain authoritative.

## Configuration

- Hardware profile: `config/hardware_910c.yaml`
- Workflow and local Skill registry: `config/agent_workflow.yaml`
- Task contracts: `tasks/<level>/<operator>/`
- Candidate evidence: `.artifacts/rsi/<operator>/<campaign>/`
- Local Skill notices: `.agents/skills/THIRD_PARTY_NOTICES.md`
- Triton-Ascend correctness: `.agents/skills/operator-workflow/references/triton-ascend-correctness.md`
- AscendOpGenAgent adaptations: `.agents/skills/operator-workflow/references/ascend-opgen-borrowed-practices.md`
- Triton AST gate: `.agents/skills/operator-workflow/scripts/validate_triton_impl.py`
- NPU device lock: `.agents/skills/operator-workflow/scripts/npu_device_lock.py`

Validate the registry before starting a cycle:

```bash
python3 -m tools.workflow_config --check
```

Do not edit `tasks` contracts or Golden files during an optimization
cycle. Store generated reports and logs below `.artifacts/rsi`, which is ignored
by Git.

## Local Skill routing

| Stage | Local Skill | Required output |
| --- | --- | --- |
| Environment | `ascendc-environment` | 910C environment evidence |
| CPU and NPU precision | `precision` | contract and precision gates |
| Ascend C backend | `ascendc-910c` | compile, tiling and native runtime evidence |
| Triton-Ascend backend | `triton-ascend-910c` | AST, launch and Triton-Ascend evidence |
| TileLang-Ascend backend | `tilelang-ascend-910c` | schedule, compile and smoke evidence |
| Candidate evolution | `candidate-evolution` | isolated manifest and state |
| Performance | `performance` | benchmark and profile evidence |
| Delivery | `delivery` | package and backend evidence |
| Knowledge | `knowledge` | reusable 910C knowledge card |

## Execution order

Follow `execution_order` in `config/agent_workflow.yaml`:

1. Check the 910C environment and save the environment artifact.
2. Freeze the task contract and validate the task card.
3. Review workload coverage, entrypoint wiring, baseline fidelity, and gate readiness.
4. Select a backend and write the design decision.
5. Run the CPU contract gate against the PyTorch reference.
6. Implement one candidate in an isolated worktree.
7. Run NPU validation before measuring performance.
8. Collect repeated timings and validate every profile report.
9. Evaluate promotion policy and preserve a decision artifact.
10. Run backend, build, and archive delivery checks.
11. Write a knowledge card from completed evidence.

The trial budget and device policy are declarative. Read
`execution.trial_loop`, `execution.npu`, `execution.verification`,
`execution.optimization`, and `execution.control_plane` before starting
benchmark or profile work. `run_npu_benchmark.py` holds the benchmark lock
across validation and timing. External profiler commands must use
`npu_device_lock.py` with `--kind profile`.

## Safety rules

- Keep target hardware, CANN version, and candidate commit in every report.
- Treat `reference_adapter` as a bring-up route, never as native coverage.
- A skipped case is not a passing case.
- A failed task review blocks candidate creation.
- Unknown profile metrics are `null`, never zero.
- Never promote a candidate with a failed compile, runtime, precision, package, or hardware-match gate.
- Use `scripts/rollback_candidate.py` to record a discard and preserve the evidence.
- Keep the CANN SDK installation read-only.
- CUDA-only profiling, SASS, SM90, and SM100 guidance is excluded from this
  910C local skill set.

## Provenance

The selected upstream inspirations and retained license notices are recorded in
`.agents/skills/THIRD_PARTY_NOTICES.md`. The project does not vendor upstream CUDA kernels or
third-party SDK files.
