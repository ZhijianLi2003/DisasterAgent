# Install NumPy and pycocotools with pip.

# Imports
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
from dataclasses import dataclass
from enum import Enum
import math
from pycocotools import mask as mask_util

# ============================================================
# Geometry and spatial relationships for perception graphs
# ============================================================

@dataclass
class BoundingBox:
    """An axis-aligned bounding box in image coordinates."""
    x: float       # Left edge
    y: float       # Top edge
    width: float   # Width in pixels
    height: float  # Height in pixels
    
    def to_xyxy(self) -> Tuple[float, float, float, float]:
        """Return the top-left and bottom-right coordinates as (x1, y1, x2, y2)."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    def center(self) -> Tuple[float, float]:
        """Return the center of the box as an (x, y) pair."""
        return (self.x + self.width / 2, self.y + self.height / 2)



class SpatialRelation(Enum):
    """Eight possible directions of one region relative to another."""
    RIGHT = "to the right of"                   # Right
    UPPER_RIGHT = "to the upper-right of"       # Upper right
    ABOVE = "above"                             # Above
    UPPER_LEFT = "to the upper-left of"         # Upper left
    LEFT = "to the left of"                     # Left
    LOWER_LEFT = "to the lower-left of"         # Lower left
    BELOW = "below"                             # Below
    LOWER_RIGHT = "to the lower-right of"       # Lower right


def compute_distance(center1: Tuple[float, float], center2: Tuple[float, float]) -> float:
    """Return the Euclidean distance between two center points."""
    return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)


def compute_iou(bbox1: BoundingBox, bbox2: BoundingBox) -> float:
    """Compute the intersection over union (IoU) of bbox1 and bbox2.

    Return a value from 0.0 to 1.0, or 0.0 if the union has zero area.
    """
    ax1, ay1 = bbox1.x, bbox1.y
    ax2, ay2 = bbox1.x + bbox1.width, bbox1.y + bbox1.height
    bx1, by1 = bbox2.x, bbox2.y
    bx2, by2 = bbox2.x + bbox2.width, bbox2.y + bbox2.height
    
    # Intersection area
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    
    if intersection <= 0:
        return 0.0
    
    # Union area
    area_a = bbox1.width * bbox1.height
    area_b = bbox2.width * bbox2.height
    union = area_a + area_b - intersection
    
    return intersection / union if union > 0 else 0.0


# ============================================================
# COCO run-length encoding (RLE) and mask operations with pycocotools
# ============================================================
#
# A compressed COCO RLE mask stores the image size [H, W] and a counts string.
#
# Encoding steps
#   1. Scan the mask in column-major order and count alternating runs of zeros and ones.
#   2. For i > 2, encode the difference counts[i] - counts[i - 2].
#   3. Use five data bits and a continuation bit per character, with an ASCII offset of 48.
#

def _to_pycocotools_rle(rle: Dict[str, Any]) -> Dict[str, Any]:
    """Copy the RLE dictionary and convert string counts to bytes for pycocotools."""
    rle_copy = rle.copy()
    if isinstance(rle_copy["counts"], str):
        rle_copy["counts"] = rle_copy["counts"].encode("utf-8")
    return rle_copy


def rle_encode(binary_mask: np.ndarray) -> Dict[str, Any]:
    """Encode a binary mask of shape (H, W) as compressed COCO RLE.

    Return a dictionary with size [H, W] and a string of compressed run
    lengths in counts.
    """
    # pycocotools expects a Fortran-contiguous array of unsigned bytes.
    mask_f = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_util.encode(mask_f)
    rle["counts"] = rle["counts"].decode("utf-8")  # bytes → str
    return rle


def rle_decode(rle: Dict[str, Any]) -> np.ndarray:
    """Decode a compressed COCO RLE mask into a binary uint8 array of shape (H, W)."""
    return mask_util.decode(_to_pycocotools_rle(rle))


def rle_area(rle: Dict[str, Any]) -> int:
    """Count foreground pixels directly from the RLE without decoding the mask."""
    return int(mask_util.area(_to_pycocotools_rle(rle)))


def compute_mask_iou(rle1: Dict[str, Any], rle2: Dict[str, Any]) -> float:
    """Return the intersection over union of two RLE masks, from 0.0 to 1.0."""
    r1 = _to_pycocotools_rle(rle1)
    r2 = _to_pycocotools_rle(rle2)
    iou_matrix = mask_util.iou([r1], [r2], [0])
    return float(iou_matrix[0][0])


def compute_region_iou(
    bbox1: 'BoundingBox', bbox2: 'BoundingBox',
    mask1: Optional[Dict[str, Any]] = None,
    mask2: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute the intersection over union of two regions.

    Use mask1 and mask2 when both RLE masks are available. Otherwise,
    compute the overlap from bbox1 and bbox2. The result ranges from 0.0
    to 1.0.
    """
    if mask1 is not None and mask2 is not None:
        return compute_mask_iou(mask1, mask2)
    return compute_iou(bbox1, bbox2)


def compute_region_area(
    bbox: 'BoundingBox',
    mask: Optional[Dict[str, Any]] = None,
) -> float:
    """Return the area of a region in pixels.

    Count foreground pixels when an RLE mask is available. Otherwise, use
    the area of the bounding box.
    """
    if mask is not None:
        return float(rle_area(mask))
    return bbox.width * bbox.height


# Spatial relationships
def compute_spatial_relation(
    box1_center: Tuple[float, float],
    box2_center: Tuple[float, float]
) -> SpatialRelation:
    """Return the direction of the second box relative to the first.

    Both centers use (x, y) image coordinates. The result is one of the
    eight directions defined by SpatialRelation.
    """
    dx = box2_center[0] - box1_center[0]  # Positive values place the second box to the right.
    dy = box2_center[1] - box1_center[1]  # Positive values place the second box below the first.
    
    # Measure the angle from the first center to the second.
    # Image coordinates increase downward, so negate dy before computing the angle.
    angle = np.arctan2(-dy, dx) * 180 / np.pi
    
    # Divide the circle into eight sectors of 45 degrees each.
    if -22.5 <= angle < 22.5:
        return SpatialRelation.RIGHT
    elif 22.5 <= angle < 67.5:
        return SpatialRelation.UPPER_RIGHT
    elif 67.5 <= angle < 112.5:
        return SpatialRelation.ABOVE
    elif 112.5 <= angle < 157.5:
        return SpatialRelation.UPPER_LEFT
    elif angle >= 157.5 or angle < -157.5:
        return SpatialRelation.LEFT
    elif -157.5 <= angle < -112.5:
        return SpatialRelation.LOWER_LEFT
    elif -112.5 <= angle < -67.5:
        return SpatialRelation.BELOW
    else:  # -67.5 <= angle < -22.5
        return SpatialRelation.LOWER_RIGHT


# Spatial relationship descriptions
def get_spatial_relation_text(
    box1_name: str,
    box2_name: str,
    relation: SpatialRelation
) -> str:
    """Describe the position of box2_name relative to box1_name in a sentence.

    For example, the result might be "building is to the upper-right of river".
    """
    return f"{box2_name} is {relation.value} {box1_name}"
