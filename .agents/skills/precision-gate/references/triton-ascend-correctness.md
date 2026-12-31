# Triton-Ascend correctness checklist

Use this checklist for `kernel/triton` before a candidate enters the performance
loop. The official task contract and `golden.py` remain authoritative for the
signature, output structure, dtype, tolerance, and supported layouts.

## Reduction coverage

- A one-program reduction must cover the complete reduction axis. If the axis
  is larger than a legal Triton block, implement a staged reduction rather than
  allowing an autotune configuration to truncate the row.
- Never autotune a block-size parameter that controls reduction coverage unless
  every configuration is proven to cover the contract dimension.
- Include the smallest, aligned, non-aligned, and largest contract dimensions in
  the precision run.

## Mask values and boundaries

- Use `other=0.0` for additive loads, dot products, and sums where a missing
  element must be neutral.
- Use `other=-inf` for max-based reductions such as softmax logits. Follow the
  task contract when the input can contain infinities or NaNs.
- Mask every tail load and store. Verify irregular shapes before measuring
  performance.
- Keep pointer arithmetic and masks consistent with the actual strides. A
  wrapper may require contiguous input, or the kernel may carry explicit
  strides. Do not silently assume contiguity.

## Accumulation and dtype

- Accumulate reductions and dot products in `tl.float32` unless the task
  contract records a different proven policy.
- Convert to the contract output dtype only at the final store.
- Preserve output shape, dtype, structure, and special-value behavior from the
  official golden reference.

## Autotune and launch

- Mark compile-time parameters with `tl.constexpr`.
- Include every performance-sensitive problem dimension in the autotune key.
- Keep at least one safe fallback configuration. A resource-pruning heuristic
  may remove catastrophic configurations, but it must never return an empty
  configuration list.
- Record the selected configuration and backend version in the candidate
  evidence when the runtime exposes them.

## Validation order

1. Run the CPU contract gate against the golden reference.
2. Run NPU precision with the Triton backend and all applicable contract cases.
3. Run the synchronized benchmark under the per-device lock.
4. Collect a profile only after precision passes.
5. Re-run the final candidate without cached timing after promotion.

For NPU validation, use the repository wrapper and request the Triton backend:

```bash
python3 .agents/skills/performance-profile-ascend/scripts/npu_device_lock.py \
  --device auto --kind benchmark -- \
  python3 -m tools.benchmarks.validate_npu \
  --backend triton --device {device} --levels level1 level2
```

Profile commands use the same lock for the selected device:

```bash
python3 .agents/skills/performance-profile-ascend/scripts/npu_device_lock.py \
  --device auto --kind profile -- msprof ...
```

The `{device}` token in a wrapped command is replaced with the allocated value.
Do not run benchmark and profile processes concurrently on the same NPU.
