# Precision gates

Run gates in this order. Each gate writes evidence under the campaign artifact
root.

1. **Static contract**. The operator is exported and its signature matches the
   task contract.
2. **CPU Golden**. Run every bounded public case against `golden.py` with
   `tools.benchmarks.validate_all_cpu`.
3. **NPU precision**. Run the same bounded cases on `npu:0` and compare output
   structure, shape, dtype, and values.
4. **Boundary and special values**. Keep NaN, Inf, empty, non-contiguous,
   integer-index, tail, and zero-size cases explicit.
5. **Holdout**. Run private or generated cases without exposing them to the
   candidate implementation.

A skipped case is recorded as `skip` and does not increase the pass count. A
known baseline failure can be recorded as `known_baseline_failure` only with a
reproducible baseline report and no candidate regression.

Use the repository tolerance policy as the default. Any operator-specific
threshold must be recorded in the task card and final report.
