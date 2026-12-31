# Packaging and delivery policy

Run the following gates after precision and performance promotion.

```bash
python3 -m tools.benchmarks.backend_matrix --strict
./build.sh
python3 -m tools.packaging.build_submission_archive \
  --output /tmp/cannkernelbench-910c.zip
python3 -m tools.packaging.verify_submission_archive \
  /tmp/cannkernelbench-910c.zip
```

Record the wheel name, archive SHA-256, benchmark version, target hardware,
precision results, performance results, and platform Job ID. The submission
package must not contain tokens, profile caches, JSON/CSV experiment logs, or
candidate worktrees.
