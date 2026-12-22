#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../../../../../scripts/conda_env.sh"
activate_service_env sam3_tool

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec "$CONDA_PREFIX/bin/python" -B "$SCRIPT_DIR/serve.py" "$@"
