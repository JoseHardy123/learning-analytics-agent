#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -n "${LEARNING_AGENT_PYTHON:-}" ]]; then
  interpreter="$LEARNING_AGENT_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  interpreter=.venv/bin/python
elif command -v python >/dev/null; then
  interpreter=python
else
  interpreter=python3
fi
exec "$interpreter" scripts/launch.py "$@"
