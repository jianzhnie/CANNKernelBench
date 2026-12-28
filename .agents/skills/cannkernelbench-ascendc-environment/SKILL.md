---
name: cannkernelbench-ascendc-environment
description: Check and record the Ascend 910C and CANN environment before operator work. Use for NPU identity, toolkit, compiler, torch_npu, profiling tools, and architecture routing.
license: CANN-OSL-2.0-derived
---

# CANNKernelBench Ascend C environment

This skill localizes CANNBot's `ascendc-env-check` and `npu-arch` guidance for
Ascend 910C/A3. The machine is accepted only when the reported SoC agrees with
`config/hardware_910c.yaml`.

## Checks

Run a non-strict check while developing and a strict check before a 910C claim:

```bash
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --json
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --strict --json
```

Record device model, CANN version, compiler command, torch and torch_npu
versions, `npu-smi` output, and profiling tool versions in the environment
artifact. A missing tool is an explicit failure or unknown value. It must never
be recorded as a successful check.

## Architecture rules

- `Ascend910C`, `910c`, and `A3` are the required identity fields.
- A2/A3 knowledge can be reused only when the source states that it applies to
  `arch22` or 910C. Do not import A5/950 RegBase assumptions.
- Treat the CANN SDK installation as read-only.
- Keep environment evidence with every profile and promotion decision.
