#!/usr/bin/env bash
# Run in the foreground; stop with Ctrl+C.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../../../../../scripts/conda_env.sh"
activate_service_env changeOS_tool

exec "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/serve.py" "$@"
