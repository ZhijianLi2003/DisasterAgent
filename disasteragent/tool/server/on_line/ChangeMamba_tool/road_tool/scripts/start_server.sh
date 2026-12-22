#!/usr/bin/env bash
# Run in the foreground; stop with Ctrl+C.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../../../../../../scripts/conda_env.sh"
activate_service_env changemamba_tool

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
exec "$CONDA_PREFIX/bin/python" -B "$SCRIPT_DIR/serve.py" "$@"
