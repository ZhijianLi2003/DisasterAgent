#!/usr/bin/env bash
# Foreground service entry point. Stop with Ctrl+C.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../../../../../scripts/conda_env.sh"
activate_service_env dtr_tool

exec "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/serve.py" "$@"
