# 910C profile schema

The minimum profile report is defined by `config/hardware_910c.yaml` and can be
validated with `scripts/summarize_profile.py --strict`.

```yaml
run_id: 20261228-rmsnorm-003
operator: rms_norm
case_id: 17
soc: Ascend910C
target_hardware: 910c
cann: 9.1.0
firmware: unknown
driver: unknown
commit: <git-sha>
execution:
  device: npu:0
  lock_kind: profile
  lock_timeout_seconds: 3600
compile_pass: true
runtime_pass: true
precision_pass: true
timing:
  warmup: 20
  iterations: 100
  median_us: 0.0
  p10_us: 0.0
  p90_us: 0.0
  std_us: 0.0
profile:
  mte2_utilization: null
  mte3_utilization: null
  vector_utilization: null
  cube_utilization: null
  ub_usage_bytes: null
  block_dim: null
  synchronization_wait: null
bottleneck: unknown
evidence_files: []
performance_ladder:
  unit: us
  theoretical:
    latency_us: 1.0
    basis: measured compulsory-work floor and 910C ceiling
    evidence_files: [profiles/theoretical_floor.yaml]
  reachable:
    latency_us: 2.0
    basis: theoretical floor plus measured structural costs
    unavoidable_costs: [tail, synchronization]
    evidence_files: [profiles/reachable_floor.yaml]
  current:
    latency_us: 3.0
    basis: stable synchronized candidate timing under the target case
    candidate: candidate-001
    evidence_files: [profiles/candidate-001.yaml]
  gap:
    current_minus_reachable_us: 1.0
    attribution: [noise floor]
  stop:
    status: decision
    reason: remaining gap is below the measured timing noise
```

Missing metrics are `null`. Zero is reserved for a measured zero. The report
must identify the hardware and commit that produced the evidence. Strict
validation also requires the theoretical, reachable, and current ladder, with
evidence for each level and an explicit gap attribution or stop decision.
