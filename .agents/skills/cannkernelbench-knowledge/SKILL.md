---
name: cannkernelbench-knowledge
description: Convert validated CANNKernelBench design, precision, profiling, and failure evidence into reusable 910C knowledge cards.
license: CANN-OSL-2.0-derived
---

# CANNKernelBench knowledge cards

This skill adapts CANNBot Knowledge ingest/query and ForgeKernel's hardware
knowledge accumulation to the project evidence model.

Write a card only from a completed run. Include target SoC, CANN version, API or
layout claim, operator family, applicable backend, input limits, measured
profile evidence, precision result, source commit, and provenance links. Separate
observed facts from hypotheses. Record rejected approaches when they constrain
future search.

Store cards under `.artifacts/rsi/knowledge/` during a campaign and review them
before publishing a durable report. A card with missing hardware or provenance
is incomplete and cannot be used as a promotion rule.
