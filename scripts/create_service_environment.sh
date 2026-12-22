#!/usr/bin/env bash
# Install the five Conda environments used by the six DisasterAgent services.
# Linux x86_64 / NVIDIA CUDA 12.8. Model weights are not downloaded here.
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_ROOT="$PROJECT_ROOT/disasteragent/tool/server/on_line"
MODE=install
REPAIR=0
TARGET=all
TARGET_SET=0
CURRENT=preflight
BUILD_DIR=''
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

usage() {
    cat <<'HELP'
Usage: bash create_service_environment.sh [TARGET] [OPTIONS]

Targets:
  all          All five environments (default; serves six services)
  sam3         SAM3                       Python 3.12 / sam3_tool
  dtr          DTR                        Python 3.12 / dtr_tool
  changeos     ChangeOS                   Python 3.12 / changeOS_tool
  changemamba  Building + Road (shared)   Python 3.12 / changemamba_tool
  rag          RAG retrieval              Python 3.11 / rag

Options:
  --dry-run    Print the installation plan without modifying environments
  --check      Check existing environments; do not install packages
  --repair     Install dependencies again in existing environments
  -h, --help   Show this help

Default: create missing environments; check and preserve existing ones.
Re-run with TARGET --repair to complete an interrupted installation.
Repair refuses to modify an environment with running processes.

Prerequisites:
  Linux x86_64, an NVIDIA GPU and a CUDA 12.8-compatible NVIDIA driver.
  Set CONDA_ROOT to the Conda base directory in your shell.
  export CONDA_ROOT="$(conda info --base)"
  Alternatively, export CONDA_ROOT="/path/to/miniconda3"
  ChangeMamba builds also need CUDA Toolkit 12.8 (nvcc) and g++.
  Internet access to Conda channels, PyPI and download.pytorch.org.

Optional environment variables:
  CUDA_HOME              CUDA Toolkit 12.8 directory; otherwise auto-detected
  TORCH_CUDA_ARCH_LIST    Build targets; otherwise use visible GPU capabilities
  MAX_JOBS               CUDA compilation workers (default: 2)
  PIP_INDEX_URL          Optional Python package mirror

The script installs service dependencies, not the main Agent environment.
Checks import dependencies and CUDA extensions without loading model weights.
It does not launch services. Installation output is written to this terminal.
HELP
}

die() { printf '  [ERROR] %s\n' "$*" >&2; exit 1; }
note() { printf '  [%-7s] %s\n' "$1" "$2"; }
box() {
    printf '\n+----------------------------------------------------------------------------+\n'
    printf '| %-74s |\n' "$@"
    printf '+----------------------------------------------------------------------------+\n'
}
cleanup() {
    if [[ -n "$BUILD_DIR" && "$BUILD_DIR" == /tmp/disasteragent-kernel.* ]]; then
        rm -rf -- "$BUILD_DIR"
    fi
}
trap cleanup EXIT
trap 'rc=$?; printf "  [FAILED] %s: line %s (exit %s).\n" "$CURRENT" "$LINENO" "$rc" >&2; exit "$rc"' ERR

for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run|--check)
            [[ "$MODE" == install ]] || die 'Choose only one of --dry-run and --check.'
            MODE="${arg#--}"
            ;;
        --repair) REPAIR=1 ;;
        all|sam3|dtr|changeos|changemamba|rag)
            (( TARGET_SET == 0 )) || die 'Choose one target, or all.'
            TARGET="$arg"; TARGET_SET=1
            ;;
        *) die "Unknown argument: $arg. Use --help." ;;
    esac
done
[[ "$MODE" != check || "$REPAIR" == 0 ]] || die '--check cannot be combined with --repair.'
if [[ "$TARGET" == all ]]; then
    TARGETS=(sam3 dtr changeos changemamba rag)
else
    TARGETS=("$TARGET")
fi

source "$PROJECT_ROOT/scripts/conda_env.sh"
require_conda_root || exit 1
CONDA="$CONDA_ROOT/bin/conda"

select_target() {
    REQUIREMENTS=()
    PY_VERSION=3.12
    case "$1" in
        sam3)
            ENV_NAME=sam3_tool; LABEL=SAM3
            REQUIREMENTS=("$TOOLS_ROOT/sam3_tool/requirements.txt") ;;
        dtr)
            ENV_NAME=dtr_tool; LABEL=DTR
            REQUIREMENTS=("$TOOLS_ROOT/DTR_tool/requirements.txt") ;;
        changeos)
            ENV_NAME=changeOS_tool; LABEL=ChangeOS
            REQUIREMENTS=("$TOOLS_ROOT/ChangeOS_tool/requirements.txt") ;;
        changemamba)
            ENV_NAME=changemamba_tool; LABEL='ChangeMamba Building + Road'
            REQUIREMENTS=("$TOOLS_ROOT/ChangeMamba_tool/building_tool/requirements.txt"
                          "$TOOLS_ROOT/ChangeMamba_tool/road_tool/requirements.txt") ;;
        rag) ENV_NAME=rag; LABEL='RAG Retrieval'; PY_VERSION=3.11 ;;
    esac
    PREFIX="$CONDA_ROOT/envs/$ENV_NAME"
}

run() {
    if [[ "$MODE" == dry-run ]]; then
        printf '  $'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}
env_run() {
    # Conda run also applies environment activation hooks; ignore the caller's
    # Python search paths so a different active environment cannot leak in.
    run env -u PYTHONPATH -u PYTHONHOME "$CONDA" run --no-capture-output \
        --prefix "$PREFIX" "$@"
}

assert_idle() {
    "$CONDA_ROOT/bin/python" -B - "$PREFIX" <<'PY'
import os
import sys
from pathlib import Path
prefix = str(Path(sys.argv[1]).resolve()) + '/'
active = []
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():
        continue
    try:
        executable = os.readlink(entry / 'exe')
    except (FileNotFoundError, ProcessLookupError):
        continue
    except PermissionError:
        raise SystemExit('Cannot inspect all processes; run as the environment owner/root.')
    if executable.startswith(prefix):
        active.append(entry.name)
if active:
    raise SystemExit('Environment is in use by PID(s): ' + ', '.join(active)
                     + '. Stop these processes before --repair.')
PY
}

find_cuda() {
    local candidate nvcc_path
    if [[ -n "${CUDA_HOME:-}" ]]; then
        [[ -x "$CUDA_HOME/bin/nvcc" ]] || die "nvcc not found in CUDA_HOME=$CUDA_HOME"
    else
        for candidate in /usr/local/cuda-12.8 /usr/local/cuda; do
            if [[ -x "$candidate/bin/nvcc" ]]; then CUDA_HOME="$candidate"; break; fi
        done
        if [[ -z "${CUDA_HOME:-}" ]]; then
            nvcc_path="$(command -v nvcc || true)"
            [[ -n "$nvcc_path" ]] || die 'ChangeMamba needs CUDA Toolkit 12.8; set CUDA_HOME.'
            CUDA_HOME="$(dirname -- "$(dirname -- "$(readlink -f -- "$nvcc_path")")")"
        fi
    fi
    "$CUDA_HOME/bin/nvcc" --version | grep -Eq 'release 12\.8([,[:space:]]|$)' \
        || die 'ChangeMamba requires CUDA Toolkit 12.8 to match torch +cu128.'
    command -v g++ >/dev/null || die 'Install g++ before building ChangeMamba.'
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS="${MAX_JOBS:-2}"
    [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || die 'MAX_JOBS must be a positive integer.'
}

build_mamba() {
    local source="$TOOLS_ROOT/ChangeMamba_tool/kernels/selective_scan"
    if [[ "$MODE" == dry-run ]]; then
        note PLAN "Build $source/setup_tool.py in an isolated temporary directory."
        note PLAN 'CUDA 12.8; visible GPU architectures; MAX_JOBS defaults to 2.'
        return
    fi
    if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        TORCH_CUDA_ARCH_LIST="$(env_run "$PREFIX/bin/python" -c \
            'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
    fi
    export TORCH_CUDA_ARCH_LIST
    note BUILD "CUDA architectures: $TORCH_CUDA_ARCH_LIST; workers: $MAX_JOBS"
    BUILD_DIR="$(mktemp -d /tmp/disasteragent-kernel.XXXXXXXX)"
    "$CONDA_ROOT/bin/python" -B - "$source" "$BUILD_DIR" <<'PY'
import shutil
import sys
from pathlib import Path
source, destination = map(Path, sys.argv[1:])
shutil.copytree(source, destination, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('build', 'dist', '*.egg-info',
                                             '*.so', '__pycache__', '.ipynb_checkpoints'))
# Build only the oflex kernel used by the two service models.
shutil.copy2(destination / 'setup_tool.py', destination / 'setup.py')
PY
    env_run "$PREFIX/bin/python" -m pip install --no-build-isolation \
        --no-deps --no-cache-dir --force-reinstall "$BUILD_DIR"
    cleanup
    BUILD_DIR=''
}

check_environment() {
    if [[ "$MODE" == dry-run ]]; then
        note PLAN 'Check Python, dependency consistency, model imports and CUDA availability.'
        return
    fi
    env_run "$PREFIX/bin/python" -B - "$CURRENT" "$PROJECT_ROOT" "$PY_VERSION" <<'PY'
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

target, root, python_version = sys.argv[1:]
actual = f'{sys.version_info.major}.{sys.version_info.minor}'
if actual != python_version:
    raise SystemExit(f'Expected Python {python_version}, found {actual}.')
# The checks never construct models or contact model download endpoints.
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
with tempfile.TemporaryDirectory(prefix='disasteragent-check-') as scratch:
    for key in ('TMPDIR', 'XDG_CACHE_HOME', 'TORCH_HOME', 'HF_HOME',
                'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR'):
        os.environ[key] = scratch
    tempfile.tempdir = scratch
    tools = Path(root) / 'disasteragent/tool/server/on_line'
    sys.path.insert(0, str(tools))
    modules = ['torch', 'torchvision', 'numpy', 'PIL.Image', 'fastapi', 'uvicorn', 'pydantic']
    if target == 'sam3':
        sys.path.insert(0, str(tools / 'sam3_tool'))
        modules += ['decord', 'cv2', 'pycocotools.mask', 'sam3.model_builder',
                    'sam3.model.sam3_image_processor', 'sam3.train.masks_ops']
    elif target == 'dtr':
        modules += ['transformers', 'DTR_tool.model']
    elif target == 'changeos':
        modules += ['cv2', 'skimage', 'pycocotools.mask', 'ChangeOS_tool.model']
    elif target == 'changemamba':
        sys.path.insert(0, str(tools / 'ChangeMamba_tool'))
        modules += ['cv2', 'pycocotools.mask', 'triton', 'timm', 'einops', 'fvcore',
                    'yacs', 'yaml', 'selective_scan_cuda_oflex', 'interface.model']
    else:
        modules += ['vllm', 'vllm.multimodal.utils', 'requests', 'qwen_vl_utils']
    for name in modules:
        importlib.import_module(name)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('PyTorch cannot access CUDA. Check the driver and CUDA_VISIBLE_DEVICES.')
    if target == 'rag':
        from vllm import LLM
        from vllm.multimodal.utils import fetch_image
    result = subprocess.run([sys.executable, '-m', 'pip', 'check'],
                            text=True, capture_output=True)
    messages = [line for line in result.stdout.splitlines() if line.strip()]
    # decord 0.6.0's upstream wheel has a cp36 tag inside its py3-none wheel.
    # Accept ONLY this known metadata warning, after importing decord above.
    known = 'decord 0.6.0 is not supported on this platform'
    if result.returncode:
        if target == 'sam3' and messages == [known] and not result.stderr.strip():
            print('[WARN] decord 0.6.0 upstream wheel tag mismatch; import passed.')
        else:
            raise SystemExit(result.stdout + result.stderr)
    print(f'[OK] Python {actual}; torch {torch.__version__}; CUDA {torch.version.cuda}; '
          f'{torch.cuda.get_device_name(0)}; imports and dependency checks passed.')
PY
}

box 'DISASTERAGENT' 'Service Environment Setup' "Mode: $MODE | Target: $TARGET"
note CONDA "$CONDA_ROOT"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
    || die 'This dependency set targets Linux x86_64 with NVIDIA CUDA.'
for CURRENT in "${TARGETS[@]}"; do
    select_target "$CURRENT"
    for file in "${REQUIREMENTS[@]}"; do
        [[ -f "$file" ]] || die "Missing dependency file: $file"
    done
    if [[ "$CURRENT" == changemamba ]]; then
        [[ -f "$TOOLS_ROOT/ChangeMamba_tool/kernels/selective_scan/setup_tool.py" ]] \
            || die 'Missing ChangeMamba selective_scan CUDA source.'
    elif [[ "$CURRENT" == rag ]]; then
        [[ -f "$PROJECT_ROOT/disasteragent/rag/rag_server.py" ]] || die 'Missing RAG source.'
    fi
done
if [[ "$MODE" != dry-run ]]; then
    command -v nvidia-smi >/dev/null || die 'nvidia-smi not found; install an NVIDIA driver.'
    nvidia-smi -L >/dev/null || die 'NVIDIA GPU/driver is unavailable.'
    # Discover build prerequisites before downloading any large packages.
    for CURRENT in "${TARGETS[@]}"; do
        select_target "$CURRENT"
        if [[ "$MODE" == install && ( ! -x "$PREFIX/bin/python" || "$REPAIR" == 1 ) ]]; then
            [[ ! -d "$PREFIX" ]] || assert_idle
            [[ "$CURRENT" != changemamba ]] || find_cuda
        fi
    done
fi

for CURRENT in "${TARGETS[@]}"; do
    select_target "$CURRENT"
    box "$LABEL" "Environment: $ENV_NAME | Python: $PY_VERSION"
    if [[ "$MODE" == check ]]; then
        [[ -x "$PREFIX/bin/python" ]] || die "Missing environment: $PREFIX"
    elif [[ -x "$PREFIX/bin/python" && "$REPAIR" == 0 ]]; then
        note REUSE 'Keeping installed packages. Use --repair to reinstall dependencies.'
    else
        if [[ ! -x "$PREFIX/bin/python" ]]; then
            [[ ! -e "$PREFIX" ]] || die "Incomplete directory: $PREFIX. Inspect it before retrying."
            run "$CONDA" create --yes --prefix "$PREFIX" "python=$PY_VERSION" pip
        elif [[ "$MODE" != dry-run ]]; then
            assert_idle
            env_run "$PREFIX/bin/python" -c \
                'import sys; expected=sys.argv[1]; actual="%d.%d" % sys.version_info[:2]; assert actual == expected, f"Expected Python {expected}, found {actual}; repair does not replace Python."' "$PY_VERSION"
        fi
        env_run "$PREFIX/bin/python" -m pip install --upgrade pip 'setuptools>=77,<81' wheel
        if [[ "$CURRENT" == rag ]]; then
            # Match the deployed RAG stack; vLLM supplies torch 2.9.1 and torchvision 0.24.1.
            # Keep RAG separate from the perception environments (torch 2.8 / 2.10).
            env_run "$PREFIX/bin/python" -m pip install \
                'vllm==0.14.1' 'transformers==4.57.6' 'numpy==2.2.6' \
                'Pillow==13.0.0' 'fastapi==0.121.3' 'uvicorn==0.34.3' \
                'pydantic==2.12.5' 'qwen-vl-utils==0.0.14' 'requests>=2.26.0'
        else
            pip_args=()
            for file in "${REQUIREMENTS[@]}"; do pip_args+=(-r "$file"); done
            env_run "$PREFIX/bin/python" -m pip install "${pip_args[@]}"
            [[ "$CURRENT" != changemamba ]] || build_mamba
        fi
    fi
    check_environment
    if [[ "$MODE" == dry-run ]]; then note PLAN "$ENV_NAME: plan complete."
    else note OK "$ENV_NAME: checks passed."; fi
done
if [[ "$MODE" == dry-run ]]; then
    box 'PLAN COMPLETE' 'No environments or packages were changed.'
else
    box 'ENVIRONMENT CHECKS COMPLETE' 'Start the services when ready:'
    printf '  bash %q start\n' "$PROJECT_ROOT/scripts/agent_services.sh"
fi
