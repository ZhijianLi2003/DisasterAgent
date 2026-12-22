"""Read config.json and expose the tool API without loading model weights."""

import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_ROOT / "config.json"


def _read_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("config.json must contain an object")
    for key in ("dino_model_path", "checkpoint", "cache_root"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"config.json: {key} must be a non-empty string")
    classes = config.get("classes")
    if not isinstance(classes, list) or len(classes) != 10:
        raise ValueError("config.json: classes must contain the 10 trained classes")
    names = []
    for index, entry in enumerate(classes):
        if not isinstance(entry, dict) or type(entry.get("class_index")) is not int or entry["class_index"] != index:
            raise ValueError("config.json: classes must be ordered by class_index, from 0 to 9")
        name = entry.get("disaster_type")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"config.json: classes[{index}].disaster_type must be a non-empty string")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("config.json: disaster_type names must be unique")
    return config


def _config_path(value: str) -> str:
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else PACKAGE_ROOT / path).resolve())


_CONFIG = _read_config()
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
CLASS_NAMES = tuple(entry["disaster_type"] for entry in _CONFIG["classes"])


def class_catalog() -> list[dict]:
    return [
        {"class_index": index, "disaster_type": name}
        for index, name in enumerate(CLASS_NAMES)
    ]


def configure_runtime() -> None:
    """Derive inference cache directories from the single configured cache root."""
    for name, subdir in {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
        "XDG_CACHE_HOME": "cache",
        "HF_HOME": "huggingface", "HF_HUB_CACHE": "huggingface/hub",
        "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch-extensions",
        "CUDA_CACHE_PATH": "cuda-cache",
        "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "PYTHONPYCACHEPREFIX": "pycache",
    }.items():
        path = (CACHE_ROOT / subdir).resolve()
        if not path.is_relative_to(CACHE_ROOT):
            raise ValueError(f"Cache directory escapes cache_root: {path}")
        # tempfile needs an existing base; optional caches are created on use.
        if subdir == "tmp":
            path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = os.environ["TMPDIR"]
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true/false or 1/0")


@dataclass(frozen=True)
class Settings:
    dino_model_path: str = _config_path(_CONFIG["dino_model_path"])
    checkpoint: str = _config_path(_CONFIG["checkpoint"])
    device: str = "auto"
    amp: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            dino_model_path=os.environ.get("DTR_DINO_MODEL_PATH", defaults.dino_model_path),
            checkpoint=os.environ.get("DTR_CHECKPOINT", defaults.checkpoint),
            device=os.environ.get("DTR_DEVICE", defaults.device),
            amp=_env_bool("DTR_AMP", defaults.amp),
        )


__version__ = "0.2.0"
__all__ = ["DTRPredictor", "Settings", "CLASS_NAMES"]


def __getattr__(name):
    if name == "DTRPredictor":
        from .scripts.predictor import DTRPredictor
        return DTRPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
