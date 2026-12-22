"""Configuration and cache paths for this standalone ChangeMamba service."""
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_CACHE_ROOT = (PACKAGE_ROOT.parents[5] / "cache").resolve()


def resolve_cache_root(value):
    """Resolve cache paths against this tool's config.json directory."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cache_root must be a non-empty string")
    path = Path(value).expanduser()
    root = (path if path.is_absolute() else PACKAGE_ROOT / path).resolve()
    if not root.is_relative_to(PROJECT_CACHE_ROOT):
        raise ValueError("cache_root must resolve inside the project's cache directory")
    return root

TASK = "road"


def read_config():
    with (PACKAGE_ROOT / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    expected = ['intact', 'flood-submerged', 'debris-covered']
    if config.get("classes") != [
        {"damage_level": i, "damage_type": label}
        for i, label in enumerate(expected, 1)
    ]:
        raise ValueError("Keep the trained damage levels 1-3 in their original order")
    return config


def class_catalog():
    return read_config()["classes"]


def configure_runtime(cache_root):
    root = resolve_cache_root(cache_root)
    for name, subdir in {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
        "XDG_CACHE_HOME": "cache", "TORCH_HOME": "torch",
        "TORCH_EXTENSIONS_DIR": "torch-extensions",
        "CUDA_CACHE_PATH": "cuda-cache", "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "PYTHONPYCACHEPREFIX": "pycache", "MPLCONFIGDIR": "matplotlib",
    }.items():
        path = (root / subdir).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Cache subdirectory escapes cache_root")
        # tempfile needs an existing base; optional caches are created on use.
        if subdir == "tmp":
            path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["PYTHONNOUSERSITE"] = "1"
    tempfile.tempdir = os.environ["TMPDIR"]
    sys.dont_write_bytecode = True
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]


@dataclass(frozen=True)
class Settings:
    checkpoint: str
    cache_root: str
    min_region_area: int = 100
    use_watershed: bool = False
    save_visualization: bool = True
    device: str = "auto"

    def __post_init__(self):
        object.__setattr__(self, "cache_root", str(resolve_cache_root(self.cache_root)))

    @classmethod
    def from_config(cls):
        config = read_config()
        settings = cls(**{
            key: config[key] for key in (
                "checkpoint", "cache_root", "min_region_area",
                "use_watershed", "save_visualization"
            )
        })
        settings.validate()
        return settings

    @property
    def checkpoint_path(self):
        path = Path(self.checkpoint).expanduser()
        return (path if path.is_absolute() else PACKAGE_ROOT / path).resolve()

    def validate(self):
        if type(self.min_region_area) is not int or self.min_region_area < 1:
            raise ValueError("min_region_area must be a positive integer")
        for name in ("use_watershed", "save_visualization"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        resolve_cache_root(self.cache_root)
        if not self.checkpoint:
            raise ValueError("checkpoint must not be empty")
