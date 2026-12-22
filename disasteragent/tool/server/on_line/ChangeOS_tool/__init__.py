"""Configuration for the independent ChangeOS building damage service."""
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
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



def read_config():
    with (PACKAGE_ROOT / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    expected = ["no-damage", "minor-damage", "major-damage", "destroyed"]
    if config.get("classes") != [
        {"damage_level": i, "damage_type": name}
        for i, name in enumerate(expected, 1)
    ]:
        raise ValueError("Keep the trained damage levels 1-4 in their original order")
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
            raise ValueError("Cache subdirectory must stay under cache_root")
        # tempfile needs an existing base; optional caches are created on use.
        if subdir == "tmp":
            path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = os.environ["TMPDIR"]
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]


@dataclass(frozen=True)
class Settings:
    checkpoint: str
    cache_root: str
    input_size: int = 1024
    min_building_area: int = 100
    erode_size: int = 3
    use_watershed: bool = False
    save_visualization: bool = False
    device: str = "auto"

    def __post_init__(self):
        object.__setattr__(self, "cache_root", str(resolve_cache_root(self.cache_root)))

    @classmethod
    def from_config(cls):
        config = read_config()
        checkpoint = Path(config["checkpoint"]).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = PACKAGE_ROOT / checkpoint
        settings = cls(
            checkpoint=str(checkpoint.resolve()),
            cache_root=config["cache_root"],
            **{key: config[key] for key in (
                "input_size", "min_building_area", "erode_size",
                "use_watershed", "save_visualization"
            )},
        )
        settings.validate()
        return settings

    def validate(self):
        for name in ("input_size", "min_building_area", "erode_size"):
            value = getattr(self, name)
            minimum = 0 if name == "erode_size" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}: {value!r}")
        if self.input_size % 32:
            raise ValueError("input_size must be a multiple of 32")
        for name in ("use_watershed", "save_visualization"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        resolve_cache_root(self.cache_root)


def __getattr__(name):
    if name == "ChangeOSPredictor":
        from .scripts.predictor import ChangeOSPredictor
        return ChangeOSPredictor
    raise AttributeError(name)


__all__ = ["Settings", "ChangeOSPredictor", "class_catalog"]
