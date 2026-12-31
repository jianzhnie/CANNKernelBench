#!/usr/bin/env bash
set -euo pipefail

exec python3 "$(dirname "$0")/find_api_docs.py" --api "$@"
