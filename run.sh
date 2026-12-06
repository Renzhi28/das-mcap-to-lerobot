#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Override when using a virtual environment outside this checkout.
if [[ -n "${DAS_MCAP_PYTHON:-}" ]]; then
  runtime_python="$DAS_MCAP_PYTHON"
elif [[ -x "$project_dir/.venv/bin/python" ]]; then
  runtime_python="$project_dir/.venv/bin/python"
else
  runtime_python="python3"
fi
unset PYTHONPATH
if ! "$runtime_python" -c 'import das_mcap_to_lerobot' 2>/dev/null; then
  echo 'Package not installed. Run: python3 -m venv .venv && .venv/bin/python -m pip install -e .' >&2
  exit 1
fi
exec "$runtime_python" -m das_mcap_to_lerobot "$@"
