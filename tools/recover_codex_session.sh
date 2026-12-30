#!/usr/bin/env bash
set -euo pipefail

# Codex stores its local state under $CODEX_HOME. In this environment /home is
# mounted read-only, so resuming a thread fails while updating the SQLite state
# database and may be reported as an unsupported list_turns request.

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source_home="${CODEX_SOURCE_HOME:-${CODEX_HOME:-${HOME}/.codex}}"
# Use the shared Codex home by default so recovery does not create a second
# project-local history database. CODEX_RECOVERY_HOME remains available for an
# explicit isolated recovery.
recovery_home="${CODEX_RECOVERY_HOME:-${HOME}/.codex}"

if [[ ! -d "${source_home}" ]]; then
  printf 'Codex source home does not exist: %s\n' "${source_home}" >&2
  exit 1
fi

mkdir -p "${recovery_home}/sessions" "${recovery_home}/archived_sessions"

# Keep authentication and user configuration local to the recovery home. The
# source files are read only and are never modified.
for file in config.toml auth.json; do
  if [[ -f "${source_home}/${file}" ]]; then
    if [[ "$(realpath "${source_home}/${file}")" != "$(realpath -m "${recovery_home}/${file}")" ]]; then
      cp -p "${source_home}/${file}" "${recovery_home}/${file}"
    fi
  fi
done
chmod 600 "${recovery_home}/auth.json" 2>/dev/null || true

# Copy only threads belonging to this project. This avoids copying unrelated
# private conversations while preserving parent and subagent sessions.
python3 - "${source_home}" "${recovery_home}" "${project_root}" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
project_root = os.path.realpath(sys.argv[3])
copied = 0

for dirname in ("sessions", "archived_sessions"):
    source_dir = source / dirname
    if not source_dir.exists():
        continue
    for path in source_dir.rglob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as stream:
                first = json.loads(stream.readline())
            metadata = first.get("payload", {})
            cwd = metadata.get("cwd")
            roots = metadata.get("runtime_workspace_roots", [])
            belongs = cwd == project_root or project_root in roots
            if not belongs:
                continue
        except (OSError, UnicodeError, ValueError, TypeError):
            continue

        target = destination / dirname / path.relative_to(source_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.realpath(path) != os.path.realpath(target):
            shutil.copy2(path, target)
        copied += 1

print(f"Prepared {copied} project session files in {destination}", file=sys.stderr)
PY

if [[ $# -eq 0 ]]; then
  set -- --all
fi

printf 'Using writable CODEX_HOME=%s\n' "${recovery_home}" >&2
exec env CODEX_HOME="${recovery_home}" codex resume "$@" --cd "${project_root}" --no-daemon
