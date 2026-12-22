"""SAM3 tool configuration. Importing this package does not load the model."""
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
_CONFIG = json.loads((PACKAGE_ROOT / "config.json").read_text())
PROJECT_CACHE_ROOT = (PACKAGE_ROOT.parents[4] / "cache").resolve()


def resolve_cache_root(value):
    """Resolve cache paths against this tool's config.json directory."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cache_root must be a non-empty string")
    path = Path(value).expanduser()
    root = (path if path.is_absolute() else PACKAGE_ROOT / path).resolve()
    if not root.is_relative_to(PROJECT_CACHE_ROOT):
        raise ValueError("cache_root must resolve inside the project's cache directory")
    return root

CACHE_ROOT = resolve_cache_root(_CONFIG["cache_root"])
DEFAULT_CONCEPTS = tuple(_CONFIG["concepts"])
if not DEFAULT_CONCEPTS or any(not isinstance(c, str) or not c.strip() for c in DEFAULT_CONCEPTS):
    raise ValueError("concepts must contain nonempty strings")
if len(set(DEFAULT_CONCEPTS)) != len(DEFAULT_CONCEPTS):
    raise ValueError("concepts must be unique")

def resolve_path(value):
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else PACKAGE_ROOT / path).resolve())

def configure_runtime():
    sys.dont_write_bytecode = True
    for name, subdir in {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
        "XDG_CACHE_HOME": "cache", "HF_HOME": "huggingface",
        "HF_HUB_CACHE": "huggingface/hub", "TORCH_HOME": "torch",
        "TORCH_EXTENSIONS_DIR": "torch-extensions", "CUDA_CACHE_PATH": "cuda-cache",
        "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "MPLCONFIGDIR": "matplotlib", "PIP_CACHE_DIR": "pip-cache",
    }.items():
        path = CACHE_ROOT / subdir
        # tempfile needs an existing base; optional caches are created on use.
        if subdir == "tmp":
            path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tempfile.tempdir = str(CACHE_ROOT / "tmp")

@dataclass(frozen=True)
class Settings:
    checkpoint: str = resolve_path(_CONFIG["checkpoint"])
    bpe_path: str = resolve_path(_CONFIG["bpe_path"])
    device: str = "auto"
    global_threshold: float = 0.50
    block_threshold: float = 0.45
    min_mask_area: int = 200

class InvalidImageError(ValueError):
    pass

class InferenceOOMError(RuntimeError):
    pass
