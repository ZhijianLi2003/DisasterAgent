"""Shared service adapter around the unchanged ChangeMamba research library."""
from pathlib import Path
from types import SimpleNamespace

from . import InferenceOOMError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = PROJECT_ROOT / "changedetection/configs/vssm1/vssm_small_224.yaml"


def load_model(checkpoint):
    """Build the upstream model and load all weights on CPU, without inference."""
    import numpy as np
    import torch
    from numpy.core.multiarray import _reconstruct
    from changedetection.configs.config import get_config
    from changedetection.models.ChangeMambaBDA import ChangeMambaBDA
    from changedetection.script.script_utils import get_vssm_kwargs
    from changedetection.checkpoints import load_model_weights, format_checkpoint_load_report

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    config = get_config(SimpleNamespace(cfg=str(MODEL_CONFIG), opts=None))
    model = ChangeMambaBDA(
        output_building=2, output_damage=4, pretrained=None,
        **get_vssm_kwargs(config),
    )
    # Legacy checkpoints contain NumPy metric arrays. Keep PyTorch's restricted
    # loader and allow only these known NumPy types, without editing upstream.
    allowed = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype,
    ]
    allowed.extend(type(np.dtype(t)) for t in (
        np.bool_, np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float16, np.float32, np.float64,
    ))
    with torch.serialization.safe_globals(allowed):
        report = load_model_weights(model, str(checkpoint))
    if report["missing_keys"] or report["mismatched_keys"] or report["unexpected_keys"]:
        raise RuntimeError("Checkpoint does not fully match the model: " + format_checkpoint_load_report(report))
    return model.eval(), report


class ChangeMambaModel:
    """Load one service's weights and reuse the common upstream model."""
    def __init__(self, checkpoint, device="auto"):
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("ChangeMamba v3noz requires CUDA and selective_scan_cuda_oflex")
        try:
            import selective_scan_cuda_oflex
        except ImportError as exc:
            raise RuntimeError("Install the shared kernels/selective_scan extension in changemamba_tool") from exc
        model, _ = load_model(checkpoint)
        self.model = model.to(self.device)

    def __call__(self, pre_image, post_image):
        import numpy as np
        import torch

        def tensor(image):
            image = image.astype(np.float32) / 255.0
            image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device)

        try:
            with torch.inference_mode():
                loc, damage = self.model(tensor(pre_image), tensor(post_image))
                return loc.argmax(1)[0].cpu().numpy(), damage.argmax(1)[0].cpu().numpy()
        except torch.OutOfMemoryError as exc:
            raise InferenceOOMError("GPU memory exhausted; reduce image dimensions or stop another model service") from exc
