#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if ! python3 -c 'import wheel' >/dev/null 2>&1; then
  printf '%s\n' 'Missing build dependency: wheel. Install the project build requirements first.' >&2
  exit 1
fi
mkdir -p dist
find dist -maxdepth 1 -type f -name 'cann_bench*.whl' -delete
python3 -m pip wheel . --no-deps --no-build-isolation -w dist

wheel_path="$(find dist -maxdepth 1 -type f -name 'cann_bench*.whl' -print)"
wheel_count="$(printf '%s\n' "$wheel_path" | sed '/^$/d' | wc -l)"
test "$wheel_count" -eq 1
printf 'Built %s\n' "$wheel_path"
