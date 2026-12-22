"""Single-pair building assessment using ChangeOS_Building.py's workflow."""
import logging
import os
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from .. import Settings, configure_runtime

configure_runtime(Settings.from_config().cache_root)

import cv2
import numpy as np
import pycocotools.mask as mask_util
import torch

from ..model import ChangeOS

LOGGER = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """The input is not a readable image file."""


class InferenceOOMError(RuntimeError):
    """Insufficient GPU memory for this request."""




def mask_to_rle(binary_mask: np.ndarray) -> Dict:
    """Encode a binary mask as COCO RLE with a string-valued counts field."""
    rle = mask_util.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    return {
        "size": list(rle["size"]),
        "counts": rle["counts"].decode("utf-8") if isinstance(rle["counts"], bytes) else rle["counts"],
    }


def extract_buildings_from_loc_map(
    loc_map: np.ndarray,
    min_area: int = 100,
    use_watershed: bool = False,
    erode_size: int = 3,
) -> List[Tuple[int, np.ndarray]]:
    """Extract individual building instances from the localization map."""
    binary_map = (loc_map > 0).astype(np.uint8)

    if use_watershed:
        buildings = _extract_with_watershed(binary_map, min_area)
    else:
        buildings = _extract_with_connected_components(binary_map, min_area, erode_size)

    return buildings


def _extract_with_connected_components(
    binary_map: np.ndarray, min_area: int, erode_size: int = 3
) -> List[Tuple[int, np.ndarray]]:
    """Optionally erode touching buildings before labeling connected components."""
    if erode_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        eroded = cv2.erode(binary_map, kernel, iterations=1)
    else:
        eroded = binary_map

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(eroded, connectivity=8)

    buildings = []
    for label_id in range(1, num_labels):
        seed_mask = (labels == label_id).astype(np.uint8)

        if erode_size > 0:
            dilated = cv2.dilate(seed_mask, kernel, iterations=1)
            building_mask = cv2.bitwise_and(dilated, binary_map)
        else:
            building_mask = seed_mask

        area = int(np.sum(building_mask))
        if area >= min_area:
            buildings.append((label_id, building_mask))

    return buildings


def _extract_with_watershed(binary_map: np.ndarray, min_area: int) -> List[Tuple[int, np.ndarray]]:
    """Separate touching buildings with watershed segmentation."""
    dist_transform = cv2.distanceTransform(binary_map, cv2.DIST_L2, 5)
    threshold = 0.15 * dist_transform.max()
    _, sure_fg = cv2.threshold(dist_transform, threshold, 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    if np.sum(sure_fg) == 0:
        return _extract_with_connected_components(binary_map, min_area)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(binary_map, kernel, iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    binary_3ch = cv2.cvtColor(binary_map * 255, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(binary_3ch, markers)

    buildings = []
    for label_id in range(2, num_labels + 1):
        building_mask = (markers == label_id).astype(np.uint8)
        building_mask = cv2.bitwise_and(building_mask, binary_map)

        area = int(np.sum(building_mask))
        if area >= min_area:
            buildings.append((label_id, building_mask))

    return buildings


def vote_damage_level(building_mask: np.ndarray, dam_map: np.ndarray) -> int:
    """Assign a damage level by majority vote over labeled building pixels.

    The damage map uses 0 for background, 1 for no damage, 2 for minor
    damage, 3 for major damage, and 4 for destroyed buildings. Ignore
    background pixels and return 1 if no labeled pixels remain.
    """
    building_pixels = dam_map[building_mask > 0]
    valid_pixels = building_pixels[building_pixels > 0]

    if len(valid_pixels) == 0:
        return 1
    counter = Counter(valid_pixels.tolist())
    most_common = counter.most_common(1)[0][0]
    return int(most_common)


DAMAGE_COLORS = {
    1: (0, 255, 0),      # No damage - green
    2: (0, 255, 255),    # Minor damage - yellow
    3: (0, 165, 255),    # Major damage - orange
    4: (0, 0, 255),      # Destroyed - red
}


DAMAGE_NAMES = {
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed",
}


def visualize_buildings(
    image: np.ndarray,
    buildings: List[Tuple[int, np.ndarray, int]],
    output_path: str,
    alpha: float = 0.5,
):
    """Fill each building with the color of its assigned damage level."""
    vis_image = image.copy()
    overlay = image.copy()

    for _building_id, mask, damage_level in buildings:
        color = DAMAGE_COLORS.get(damage_level, (128, 128, 128))
        overlay[mask > 0] = color
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_image, contours, -1, color, 1)

    vis_image = cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0)
    _save_image(vis_image, output_path)


def _save_image(img: np.ndarray, output_path: str):
    if output_path.endswith(".png"):
        cv2.imwrite(output_path, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    else:
        cv2.imwrite(output_path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])

class ChangeOSPredictor:
    """Load the local model once and serialize prediction requests."""
    def __init__(self, settings=None):
        self.settings = settings or Settings.from_config()
        self.settings.validate()
        configure_runtime(self.settings.cache_root)
        self._lock = threading.Lock()
        self._model = ChangeOS(self.settings.checkpoint, self.settings.device)

    @property
    def ready(self):
        return self._model is not None

    def health(self):
        return {
            "status": "ready" if self.ready else "not_ready",
            "model": Path(self.settings.checkpoint).stem,
            "device": str(self._model.device) if self.ready else None,
            "input_size": self.settings.input_size,
            "num_damage_levels": 4,
        }

    @staticmethod
    def _image_path(value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise InvalidImageError(f"Use an absolute image path on the server: {value}")
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if not path.is_file():
            raise InvalidImageError(f"Image path is not a file: {path}")
        return path

    def _read_image(self, path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise InvalidImageError(f"Cannot decode image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def predict(self, pre_image_path, post_image_path):
        pre_path = self._image_path(pre_image_path)
        post_path = self._image_path(post_image_path)
        with self._lock:
            if not self.ready:
                raise RuntimeError("Predictor is closed")
            pre_image = self._read_image(pre_path)
            post_image = self._read_image(post_path)
            if pre_image.shape[:2] != post_image.shape[:2]:
                raise InvalidImageError(
                    "Pre/post images must have the same original dimensions; "
                    f"got {pre_image.shape[:2]} and {post_image.shape[:2]} (height, width)"
                )
            height, width = pre_image.shape[:2]
            size = self.settings.input_size
            model_pre = cv2.resize(pre_image, (size, size))
            model_post = cv2.resize(post_image, (size, size))
            try:
                loc, dam = self._model(model_pre, model_post)
            except torch.OutOfMemoryError as exc:
                raise InferenceOOMError("GPU memory exhausted; reduce input_size or use CPU") from exc
            loc, dam = np.asarray(loc).astype(np.uint8), np.asarray(dam).astype(np.uint8)
            if loc.ndim != 2 or dam.shape != loc.shape:
                raise RuntimeError("Model returned incompatible location/damage maps")
            # Restore discrete labels to the source image grid before instance extraction/RLE.
            if loc.shape != (height, width):
                loc = cv2.resize(loc, (width, height), interpolation=cv2.INTER_NEAREST)
                dam = cv2.resize(dam, (width, height), interpolation=cv2.INTER_NEAREST)
            regions = extract_buildings_from_loc_map(
                loc, min_area=self.settings.min_building_area,
                use_watershed=self.settings.use_watershed,
                erode_size=self.settings.erode_size,
            )
            buildings, overlays = [], []
            for index, (_, mask) in enumerate(regions, 1):
                level = vote_damage_level(mask, dam)
                rle = mask_to_rle(mask)
                buildings.append({"id": index, "damage_level": level, "mask": rle["counts"]})
                overlays.append((index, mask, level))
            if self.settings.save_visualization:
                directory = (Path(self.settings.cache_root) / "visualizations").resolve()
                if not directory.is_relative_to(Path(self.settings.cache_root).resolve()):
                    raise ValueError("Visualization directory escapes cache_root")
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / f"{pre_path.stem}_{uuid.uuid4().hex}.jpg"
                image = cv2.cvtColor(pre_image, cv2.COLOR_RGB2BGR)
                visualize_buildings(image, overlays, str(output))
                LOGGER.info("Visualization saved: %s", output)
            return {
                "pre_image": pre_path.name,
                "post_image": post_path.name,
                "image_size": [int(height), int(width)],
                "num_buildings": len(buildings),
                "buildings": buildings,
            }

    def close(self):
        with self._lock:
            self._model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
