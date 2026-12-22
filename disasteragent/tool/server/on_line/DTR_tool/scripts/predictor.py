"""Reusable single-pair predictor, independent of FastAPI and DisasterAgent."""

import logging
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

from .. import (
    CLASS_NAMES, Settings,
    configure_runtime,
)

LOGGER = logging.getLogger(__name__)
MODEL_DEFAULTS = {
    "image_size": 1024, "d_model": 256, "num_heads": 8,
    "num_queries": 4, "num_attn_layers": 2, "dropout": 0.1,
}


class InvalidImageError(ValueError):
    """An input is not a readable image."""


class InferenceOOMError(RuntimeError):
    """The selected GPU has insufficient free memory."""


class PredictionError(RuntimeError):
    """The model could not produce valid probabilities."""


def _model_parameters(checkpoint: Mapping) -> dict:
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, Mapping):
        raise ValueError("Checkpoint args must be a dictionary")
    if saved_args.get("num_classes", len(CLASS_NAMES)) != len(CLASS_NAMES):
        raise ValueError("The checkpoint must use the expected 10 disaster classes")
    if "class_names" in checkpoint and tuple(checkpoint["class_names"]) != CLASS_NAMES:
        raise ValueError("Checkpoint class_names do not match config.json")
    parameters = {key: saved_args.get(key, value) for key, value in MODEL_DEFAULTS.items()}
    for key in MODEL_DEFAULTS:
        if key == "dropout":
            continue
        if type(parameters[key]) is not int or parameters[key] <= 0:
            raise ValueError(f"Invalid checkpoint parameter: {key}={parameters[key]!r}")
    dropout = parameters["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValueError("Checkpoint dropout must be in [0, 1)")
    if parameters["d_model"] % parameters["num_heads"]:
        raise ValueError("Checkpoint d_model must be divisible by num_heads")
    return parameters


class DTRPredictor:
    """Load once, then call predict(pre_image_path, post_image_path).

    Loading and inference are explicit: importing this module does neither.
    Concurrent calls share a lock to limit GPU memory use.
    """

    def __init__(self, settings: Settings | None = None):
        configure_runtime()
        import torch
        from torchvision import transforms
        from ..model import DTRNetV2

        self.settings = settings or Settings.from_env()
        self._torch = torch
        self._lock = threading.Lock()
        self._model = None
        self.checkpoint_path = Path(self.settings.checkpoint).expanduser().resolve()
        dino_path = Path(self.settings.dino_model_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        if not dino_path.is_dir() or not (dino_path / "config.json").is_file():
            raise FileNotFoundError(f"DINO model directory/config.json not found: {dino_path}")

        requested_device = self.settings.device
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested_device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, cuda or cuda:N")
        if self.device.type == "cpu" and self.device.index is not None:
            raise ValueError("Use cpu without a device index")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; check the dtr_tool environment or use --device cpu")
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device index is unavailable: {index}")
            self.device = torch.device("cuda", index)
        self.amp = bool(self.settings.amp and self.device.type == "cuda")

        # Do not deserialize arbitrary pickled classes or fall back to unsafe loading.
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Checkpoint must be a state dictionary or checkpoint dictionary")
        state = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state, Mapping) or not state:
            raise ValueError("Checkpoint contains no model_state_dict")
        if any(not isinstance(key, str) or not torch.is_tensor(value) for key, value in state.items()):
            raise ValueError("Every model_state_dict entry must be a named tensor")
        parameters = _model_parameters(checkpoint)
        self.image_size = parameters["image_size"]
        model = DTRNetV2(
            dino_model_path=str(dino_path), num_classes=len(CLASS_NAMES), **parameters
        )
        if self.image_size % model.backbone.patch_size:
            raise ValueError("Checkpoint image_size must be divisible by DINO patch_size")

        expected = model.state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        missing_head = [key for key in missing if not key.startswith("backbone.")]
        mismatched = [
            f"{key}: saved={tuple(state[key].shape)}, expected={tuple(expected[key].shape)}"
            for key in set(state) & set(expected)
            if state[key].shape != expected[key].shape
        ]
        if missing_head or unexpected or mismatched:
            raise ValueError(
                "Incompatible checkpoint. "
                f"Missing non-backbone keys: {missing_head}; "
                f"Unexpected keys: {unexpected}; Shape mismatches: {mismatched}"
            )
        for key, tensor in state.items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
                raise ValueError(f"Checkpoint contains non-finite weights: {key}")
        model.load_state_dict(state, strict=False)
        # The supplied checkpoint saves only the head; backbone weights are local DINO weights.
        del expected, state, checkpoint
        self._model = model.to(self.device).eval()
        self._transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        LOGGER.info(
            "DTRNetV2 ready: device=%s image_size=%s amp=%s checkpoint=%s",
            self.device, self.image_size, self.amp, self.checkpoint_path,
        )

    @property
    def ready(self) -> bool:
        return self._model is not None

    def health(self) -> dict:
        return {
            "status": "ready" if self.ready else "not_ready",
            "model": "DTRNetV2",
            "device": str(self.device),
            "image_size": self.image_size,
            "num_classes": len(CLASS_NAMES),
            "amp": self.amp,
        }

    @staticmethod
    def _image_path(value: str | Path) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise InvalidImageError(f"Use an absolute image path on the server: {value}")
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if not path.is_file():
            raise InvalidImageError(f"Image path is not a regular file: {path}")
        return path

    def _image_tensor(self, path: Path):
        from PIL import Image, UnidentifiedImageError
        try:
            with Image.open(path) as image:
                with image.convert("RGB") as rgb:
                    return self._transform(rgb).unsqueeze(0)
        except FileNotFoundError:
            raise
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise InvalidImageError(f"Cannot decode image: {path}") from exc

    def predict(self, pre_image_path: str | Path, post_image_path: str | Path) -> dict:
        with self._lock:
            if not self.ready:
                raise PredictionError("Predictor is closed")
            pre_path = self._image_path(pre_image_path)
            post_path = self._image_path(post_image_path)
            try:
                probabilities = self._infer(pre_path, post_path)
            except self._torch.cuda.OutOfMemoryError as exc:
                raise InferenceOOMError(
                    "Insufficient GPU memory. Free GPU memory or restart with --device cpu; "
                    "the checkpoint input size must remain unchanged."
                ) from exc
            winner = max(range(len(CLASS_NAMES)), key=lambda index: probabilities[index])
            return {
                "disaster_type": CLASS_NAMES[winner],
                "class_index": winner,
                "confidence": probabilities[winner],
            }

    def _infer(self, pre_path: Path, post_path: Path) -> list[float]:
        torch = self._torch
        autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if self.amp else nullcontext()
        with torch.inference_mode():
            pre = self._image_tensor(pre_path).to(self.device)
            post = self._image_tensor(post_path).to(self.device)
            with autocast:
                logits = self._model(pre, post)
            if tuple(logits.shape) != (1, len(CLASS_NAMES)):
                raise PredictionError(f"Unexpected model output shape: {tuple(logits.shape)}")
            probabilities = torch.softmax(logits.float(), dim=-1)[0]
            if not torch.isfinite(probabilities).all().item():
                raise PredictionError("Model returned non-finite probabilities")
            return probabilities.cpu().tolist()

    def close(self) -> None:
        with self._lock:
            self._model = None
            if self.device.type == "cuda":
                with self._torch.cuda.device(self.device):
                    self._torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
