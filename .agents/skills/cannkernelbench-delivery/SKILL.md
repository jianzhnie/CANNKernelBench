---
name: cannkernelbench-delivery
description: Validate backend coverage, build artifacts, submission metadata, and platform readiness for a CANNKernelBench candidate.
license: Apache-2.0-derived
---

# CANNKernelBench delivery gate

This skill turns the KDA pre-ship checklist into repository delivery checks.
The candidate must remain correct when loaded through the public package path,
not only when called by a local probe.

## Required checks

- run the backend matrix for the selected operator and target backends
- build the supported wheel with `./build.sh`
- inspect the archive and verify required files
- record Python, torch, torch_npu, CANN, SoC, and candidate commit metadata
- ensure no task contract, golden, SDK, or generated cache is packaged

A delivery artifact is evidence of a successful command. A manually edited
status file does not substitute for the command output. Delivery failure blocks
promotion.
