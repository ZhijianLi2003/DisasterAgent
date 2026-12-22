"""Provide shared utilities for perception tools."""
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from pycocotools import mask as mask_utils


def extract_filename(path: str) -> str:
    """Return the filename, including its extension, from a path."""
    return Path(path).name


def load_json_cached(json_path: Path, cache: dict, cache_key: str) -> Any:
    """Load a JSON file once and cache its contents under the supplied key."""
    if cache_key not in cache:
        with open(json_path, "r", encoding="utf-8") as f:
            cache[cache_key] = json.load(f)
    return cache[cache_key]


def decode_rle_mask(rle_str: str, image_size: List[int]) -> Dict[str, Any]:
    """Wrap a run-length encoded mask string in a pycocotools RLE dictionary.

    Args:
        rle_str: Encoded run lengths.
        image_size: Image dimensions as [height, width].

    Returns:
        A dictionary with the image size in "size" and the RLE string in "counts".
    """
    return {
        "size": image_size,
        "counts": rle_str
    }


def rle_to_bbox(rle: Dict[str, Any]) -> tuple:
    """Return the bounding box of an RLE mask as (x, y, width, height)."""
    binary_mask = mask_utils.decode(rle)
    ys, xs = np.where(binary_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, 0, 0)
    x, y = int(xs.min()), int(ys.min())
    w, h = int(xs.max() - x + 1), int(ys.max() - y + 1)
    return (x, y, w, h)


# Map semantic label variants to their canonical forms.
_SEMANTIC_ALIASES = {
    # Singular forms of plural labels
    "buildings": "building",
    "roads": "road",
    # Alternative names and multiword labels
    "river or water": "water body",
    "water body": "water body",
    "water_body": "water body",
    "farmland": "farmland",
    "agricultural land": "farmland",
    "agriculture": "farmland",
}


def normalize_semantic_label(label: str) -> str:
    """Normalize a semantic label and resolve known aliases.

    Args:
        label: Raw label, which may be plural or contain extra whitespace.

    Returns:
        The canonical label, or the trimmed lowercase text for an unknown alias.
    """
    normalized = label.lower().strip()
    return _SEMANTIC_ALIASES.get(normalized, normalized)
