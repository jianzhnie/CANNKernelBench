#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p dist
python3 -m pip wheel . --no-deps --no-build-isolation -w dist

wheel_count="$(find dist -maxdepth 1 -type f -name 'cann_bench*.whl' | wc -l)"
test "$wheel_count" -eq 1
