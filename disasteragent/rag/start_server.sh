#!/usr/bin/env bash
# Run in the foreground; stop with Ctrl+C. Extra arguments override defaults.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../scripts/conda_env.sh"
activate_service_env rag

export PYTHONUNBUFFERED=1
exec "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/rag_server.py" \
    --host 127.0.0.1 \
    --port 8008 \
    --model_path "$SCRIPT_DIR/weight/QwenVL_embedding" \
    --embedding_lib_dir "$SCRIPT_DIR/embedding_lib" \
    --tensor_parallel_size 1 \
    --gpu_memory_utilization "${RAG_GPU_UTIL:-0.35}" \
    "$@"
