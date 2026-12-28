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
```

Missing metrics are `null`. Zero is reserved for a measured zero. The report
must identify the hardware and commit that produced the evidence.
