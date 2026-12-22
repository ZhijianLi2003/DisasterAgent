"""Single-pair inference with the original connected-component and voting workflow."""
import logging
import threading
import uuid
from collections import Counter
from pathlib import Path

from .. import Settings, TASK, configure_runtime

configure_runtime(Settings.from_config().cache_root)

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pycocotools import mask as mask_util

LOGGER = logging.getLogger(__name__)
DAMAGE_COLORS = {1: (0, 255, 0), 2: (255, 0, 0), 3: (0, 0, 255)}


class InvalidImageError(ValueError):
    pass


from interface import InferenceOOMError


def mask_to_rle(binary_mask):
    rle = mask_util.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    counts = rle["counts"]
    return counts.decode("ascii") if isinstance(counts, bytes) else counts


def extract_regions(loc_map, min_area=100, use_watershed=False):
    binary = np.ascontiguousarray(loc_map > 0, dtype=np.uint8)
    if use_watershed and np.any(binary):
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        foreground = (distance > 0.15 * distance.max()).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        background = cv2.dilate(binary, kernel, iterations=2)
        _, labels = cv2.connectedComponents(foreground)
        labels += 1
        labels[(background > 0) & (foreground == 0)] = 0
        labels = cv2.watershed(cv2.cvtColor(binary * 255, cv2.COLOR_GRAY2BGR), labels)
        for label in np.unique(labels):
            if label < 2:
                continue
            mask = np.ascontiguousarray((labels == label) & (binary > 0), dtype=np.uint8)
            if int(mask.sum()) >= min_area:
                yield mask
    else:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                yield np.ascontiguousarray(labels == label, dtype=np.uint8)


def vote_damage_level(mask, damage_map):
    valid = damage_map[mask > 0]
    valid = valid[valid > 0]
    # Preserve the database-generation script's fallback and tie ordering.
    return int(Counter(valid.tolist()).most_common(1)[0][0]) if valid.size else 1


def visualize(image, overlays, output_path):
    result = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    overlay = result.copy()
    for mask, level in overlays:
        color = DAMAGE_COLORS[level]
        overlay[mask > 0] = color
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 1)
    result = cv2.addWeighted(overlay, 0.5, result, 0.5, 0)
    if not cv2.imwrite(str(output_path), result, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f"Cannot write visualization: {output_path}")


class ChangeMambaPredictor:
    def __init__(self, settings=None):
        self.settings = settings or Settings.from_config()
        self.settings.validate()
        configure_runtime(self.settings.cache_root)
        self._lock = threading.Lock()
        from ..model.model import ChangeMambaModel
        self._model = ChangeMambaModel(self.settings.checkpoint_path, self.settings.device)

    @property
    def ready(self):
        return self._model is not None

    def health(self):
        return {
            "status": "ready" if self.ready else "not_ready",
            "task": TASK,
            "model": self.settings.checkpoint_path.name,
            "device": str(self._model.device) if self.ready else None,
            "num_damage_levels": 3,
        }

    @staticmethod
    def _image_path(value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise InvalidImageError("Use an absolute image path on the server")
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if not path.is_file():
            raise InvalidImageError(f"Image path is not a file: {path}")
        return path

    @staticmethod
    def _read_image(path):
        try:
            with Image.open(path) as image:
                image.load()
                array = np.array(image.convert("RGB"))
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise InvalidImageError(f"Cannot decode image: {path}") from exc
        if min(array.shape[:2]) < 32:
            raise InvalidImageError("Image width and height must both be at least 32 pixels")
        return array

    def predict(self, pre_image_path, post_image_path):
        pre_path = self._image_path(pre_image_path)
        post_path = self._image_path(post_image_path)
        with self._lock:
            if not self.ready:
                raise RuntimeError("Predictor is closed")
            pre_image = self._read_image(pre_path)
            post_image = self._read_image(post_path)
            if pre_image.shape != post_image.shape:
                raise InvalidImageError("Pre/post images must have the same width and height")
            loc, damage = self._model(pre_image, post_image)
            loc, damage = np.asarray(loc), np.asarray(damage)
            if loc.shape != pre_image.shape[:2] or damage.shape != loc.shape:
                raise RuntimeError("Model output does not match the input image dimensions")
            if not np.isin(loc, (0, 1)).all() or not np.isin(damage, (0, 1, 2, 3)).all():
                raise RuntimeError("Model output contains invalid labels")
            objects, overlays = [], []
            for index, mask in enumerate(extract_regions(
                loc, self.settings.min_region_area, self.settings.use_watershed
            ), 1):
                level = vote_damage_level(mask, damage)
                objects.append({"id": index, "damage_level": level, "mask": mask_to_rle(mask)})
                if self.settings.save_visualization:
                    overlays.append((mask, level))
            if self.settings.save_visualization:
                directory = (Path(self.settings.cache_root) / "visualizations").resolve()
                if not directory.is_relative_to(Path(self.settings.cache_root).resolve()):
                    raise ValueError("Visualization path escapes cache_root")
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / f"{pre_path.stem}_{uuid.uuid4().hex}.jpg"
                visualize(pre_image, overlays, output)
                LOGGER.info("Visualization saved: %s", output)
            return {
                "pre_image": pre_path.name,
                "post_image": post_path.name,
                "image_size": list(loc.shape),
                "num_buildings": len(objects),
                "buildings": objects,
            }

    def close(self):
        with self._lock:
            self._model = None
