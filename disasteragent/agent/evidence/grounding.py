"""Generate visual grounding evidence from verified semantic change claims.

Follow evidence references to the STPG nodes cited by claims that meet
the confidence threshold. Draw bounding boxes around buildings and trace
road mask outlines, using colors to indicate damage levels.

The annotated pre-event and post-event images are saved as grounding_pre.png
and grounding_post.png when the corresponding regions are available.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from agent.brain import Brain

from disasteragent.agent.state import WorkflowState

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None

try:
    from pycocotools import mask as mask_utils
except ImportError:
    mask_utils = None


# ================== Color settings ==================
# Building colors by damage level
BUILDING_DAMAGE_COLORS: Dict[str, tuple] = {
    "Intact": (0, 200, 0),           # Green
    "No-damage": (0, 200, 0),        # Green
    "Minor-damage": (139, 90, 43),   # Brown
    "Damaged": (255, 140, 0),        # Orange
    "Major-damage": (255, 140, 0),   # Orange
    "Destroyed": (255, 0, 0),        # Red
}

# Road colors by damage level
ROAD_DAMAGE_COLORS: Dict[str, tuple] = {
    "Intact": (30, 144, 255),        # Blue
    "Flood-submerged": (255, 200, 0),   # Yellow
    # Use brown for debris to distinguish it from gray roads with unknown damage.
    "Debris-covered": (145, 90, 50),
}

# Default colors for unknown damage levels
DEFAULT_BUILDING_COLOR = (128, 128, 128)  # Gray
DEFAULT_ROAD_COLOR = (128, 128, 128)      # Gray


def _get_building_color(damage_label: Optional[str]) -> tuple:
    """Return the color for a building damage label."""
    if not damage_label:
        return DEFAULT_BUILDING_COLOR
    for key, color in BUILDING_DAMAGE_COLORS.items():
        if key.lower() in damage_label.lower():
            return color
    return DEFAULT_BUILDING_COLOR


def _get_road_color(damage_label: Optional[str]) -> tuple:
    """Return the color for a road damage label."""
    if not damage_label:
        return DEFAULT_ROAD_COLOR
    for key, color in ROAD_DAMAGE_COLORS.items():
        if key.lower() in damage_label.lower():
            return color
    return DEFAULT_ROAD_COLOR


def _resolve_image_path(raw_path: str, base_dir: Path) -> Optional[Path]:
    """Resolve an image path by checking candidate locations."""
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    for cand in (
        base_dir / raw_path,
        base_dir / Path(raw_path).name,
        Path.cwd() / raw_path,
    ):
        if cand.is_file():
            return cand.resolve()
    return None


def _normalize_semantic(label: str) -> str:
    """Normalize a semantic label."""
    try:
        from tool.toolkit.utils import normalize_semantic_label
        return normalize_semantic_label(label)
    except ImportError:
        return label.lower().strip()


def _is_building(semantic: str) -> bool:
    """Check whether the semantic label identifies a building."""
    return _normalize_semantic(semantic) == "building"


def _is_road(semantic: str) -> bool:
    """Check whether the semantic label identifies a road."""
    return _normalize_semantic(semantic) == "road"


def _mask_to_polygon(mask_dict: Dict[str, Any]) -> Optional[List[tuple]]:
    """Extract a polygon outline from a run-length encoded mask.

    Args:
        mask_dict: RLE mask in the form {"size": [H, W], "counts": "..."}.

    Returns:
        A list of (x, y) vertices, or None if no outline is available.
    """
    if mask_utils is None:
        return None
    if not mask_dict or not mask_dict.get("counts"):
        return None
    
    try:
        binary_mask = mask_utils.decode(mask_dict)
        
        try:
            import cv2
            contours, _ = cv2.findContours(
                binary_mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return None
            largest = max(contours, key=cv2.contourArea)
            epsilon = 0.005 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            return [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
        except ImportError:
            ys, xs = np.where(binary_mask > 0)
            if len(xs) == 0:
                return None
            from scipy.spatial import ConvexHull
            points = np.column_stack((xs, ys))
            if len(points) < 3:
                return None
            hull = ConvexHull(points)
            return [(int(points[i, 0]), int(points[i, 1])) for i in hull.vertices]
    except Exception:
        return None


def _draw_building_and_road(
    img: Image.Image,
    regions: Dict[str, Any],
    line_width: int = 2,
) -> Image.Image:
    """Draw building boxes and road outlines using damage-level colors.

    Args:
        img: PIL image to annotate.
        regions: Mapping from STPG region IDs to RegionNode instances.
        line_width: Outline width in pixels.

    Returns:
        The annotated image.
    """
    draw = ImageDraw.Draw(img, "RGBA")
    
    for rid, region in regions.items():
        semantic = region.semantic
        normalized_sem = _normalize_semantic(semantic)
        damage_label = region.properties.get("damage_label")
        
        # Only annotate buildings and roads.
        if normalized_sem == "building":
            # Draw the building's bounding box.
            color = _get_building_color(damage_label)
            fill_color = (*color, 50)
            
            bbox = region.bbox
            x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
            draw.rectangle(
                [x, y, x + w, y + h],
                outline=color,
                width=line_width,
            )
            draw.rectangle(
                [x, y, x + w, y + h],
                fill=fill_color,
            )
            
        elif normalized_sem == "road":
            # Trace the road mask outline.
            color = _get_road_color(damage_label)
            fill_color = (*color, 50)
            
            polygon = _mask_to_polygon(region.mask)
            
            if polygon and len(polygon) >= 3:
                draw.polygon(polygon, outline=color, fill=fill_color)
                for i in range(len(polygon)):
                    p1 = polygon[i]
                    p2 = polygon[(i + 1) % len(polygon)]
                    draw.line([p1, p2], fill=color, width=line_width)
            else:
                # Fall back to the bounding box.
                bbox = region.bbox
                x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
                draw.rectangle(
                    [x, y, x + w, y + h],
                    outline=color,
                    width=line_width,
                )
                draw.rectangle(
                    [x, y, x + w, y + h],
                    fill=fill_color,
                )
    
    return img


def _get_verified_regions(
    state: WorkflowState, stpg: Any
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve only references belonging to claims accepted by SCE."""
    chain = state.get("evidence_chain")
    accepted_claims = state.get("changing_evidence") or []
    if chain is None or not accepted_claims:
        return {}, {}

    pre_ids: set[str] = set()
    post_ids: set[str] = set()
    edges = {edge.id: edge for edge in stpg.evolution_edges.edges}

    for accepted in accepted_claims:
        claim_id = accepted.get("id")
        claim = chain.claims.get(claim_id)
        if claim is None or claim.confidence is None:
            continue

        for ref in chain.get_evidence_for_claim(claim_id):
            ref_type = ref.ref_type.value
            if ref_type == "pre_region":
                pre_ids.add(ref.ref_id.removeprefix("pre:"))
            elif ref_type == "post_region":
                post_ids.add(ref.ref_id.removeprefix("post:"))
            elif ref_type == "evolution_edge":
                edge = edges.get(ref.ref_id)
                if edge is not None:
                    if edge.pre_id is not None:
                        pre_ids.add(edge.pre_id)
                    if edge.post_id is not None:
                        post_ids.add(edge.post_id)

    # Keep time phases separate: both graphs may contain the same region ID.
    pre_regions = {
        rid: region for rid, region in stpg.pre_graph.regions.items()
        if rid in pre_ids and (_is_building(region.semantic) or _is_road(region.semantic))
    }
    post_regions = {
        rid: region for rid, region in stpg.post_graph.regions.items()
        if rid in post_ids and (_is_building(region.semantic) or _is_road(region.semantic))
    }
    return pre_regions, post_regions


def grounding_evidence_node(state: WorkflowState, brain: "Brain", *, warn=logging.warning) -> dict:
    """Annotate buildings and roads referenced by verified semantic change claims.

    Save the pre-event and post-event annotations as grounding_pre.png and
    grounding_post.png, respectively, when corresponding regions are present.
    """
    if Image is None:
        warn("Pillow unavailable; visual grounding skipped.")
        return {"grounding_evidence": {}}

    stpg = state.get("stpg")
    if stpg is None:
        warn("STPG unavailable; visual grounding skipped.")
        return {"grounding_evidence": {}}

    output_dir = Path(state.get("output_dir", "output"))
    evidence_dir = output_dir / "grounding_evidence"
    # Remove only this node's old outputs so reruns cannot retain stale evidence.
    for filename in ("grounding_pre.png", "grounding_post.png", "color_description.txt"):
        (evidence_dir / filename).unlink(missing_ok=True)

    pre_regions, post_regions = _get_verified_regions(state, stpg)
    if not pre_regions and not post_regions:
        return {"grounding_evidence": {}}

    evidence_dir.mkdir(parents=True, exist_ok=True)
    
    grounding_evidence: Dict[str, str] = {}
    
    # Track the damage labels present in the annotations.
    building_labels: set = set()
    road_labels: set = set()
    
    # ==================== Pre-event image ====================
    pre_image_path = state.get("pre_image_path") or stpg.pre_image_path
    pre_img_path = _resolve_image_path(pre_image_path, output_dir)
    
    if pre_img_path and pre_img_path.is_file():
        pre_img = Image.open(pre_img_path).convert("RGB")
        
        pre_building_count = sum(1 for r in pre_regions.values() if _is_building(r.semantic))
        pre_road_count = sum(1 for r in pre_regions.values() if _is_road(r.semantic))
        
        if pre_building_count > 0 or pre_road_count > 0:
            pre_annotated = pre_img.copy()
            pre_annotated = _draw_building_and_road(pre_annotated, pre_regions)
            pre_path = evidence_dir / "grounding_pre.png"
            pre_annotated.save(pre_path)
            grounding_evidence["pre_image"] = str(pre_path)
            
            # Collect pre-event damage labels.
            for r in pre_regions.values():
                label = r.properties.get("damage_label")
                if label:
                    if _is_building(r.semantic):
                        building_labels.add(label)
                    elif _is_road(r.semantic):
                        road_labels.add(label)
    else:
        warn("Pre-event image unavailable; pre-event annotation skipped.")
    
    # ==================== Post-event image ====================
    post_image_path = state.get("post_image_path") or stpg.post_image_path
    post_img_path = _resolve_image_path(post_image_path, output_dir)
    
    if post_img_path and post_img_path.is_file():
        post_img = Image.open(post_img_path).convert("RGB")
        
        post_building_count = sum(1 for r in post_regions.values() if _is_building(r.semantic))
        post_road_count = sum(1 for r in post_regions.values() if _is_road(r.semantic))
        
        if post_building_count > 0 or post_road_count > 0:
            post_annotated = post_img.copy()
            post_annotated = _draw_building_and_road(post_annotated, post_regions)
            post_path = evidence_dir / "grounding_post.png"
            post_annotated.save(post_path)
            grounding_evidence["post_image"] = str(post_path)
            
            # Collect post-event damage labels.
            for r in post_regions.values():
                label = r.properties.get("damage_label")
                if label:
                    if _is_building(r.semantic):
                        building_labels.add(label)
                    elif _is_road(r.semantic):
                        road_labels.add(label)
    else:
        warn("Post-event image unavailable; post-event annotation skipped.")
    
    # Describe only the colors used for observed damage labels.
    # Building: bbox, Road: polygon mask
    building_color_sentences = {
        "Intact": "Green bounding boxes represent intact buildings.",
        "No-damage": "Green bounding boxes represent undamaged buildings.",
        "Minor-damage": "Brown bounding boxes represent minor-damaged buildings.",
        "Damaged": "Orange bounding boxes represent damaged buildings.",
        "Major-damage": "Orange bounding boxes represent major-damaged buildings.",
        "Destroyed": "Red bounding boxes represent destroyed buildings.",
    }
    road_color_sentences = {
        "Intact": "Blue polygon masks represent intact roads.",
        "Flood-submerged": "Yellow polygon masks represent flood-submerged roads.",
        "Debris-covered": "Brown polygon masks represent debris-covered roads.",
    }
    
    desc_parts = []
    for label in building_labels:
        if label in building_color_sentences:
            desc_parts.append(building_color_sentences[label])
    for label in road_labels:
        if label in road_color_sentences:
            desc_parts.append(road_color_sentences[label])
    
    color_description = " ".join(desc_parts) if desc_parts else ""
    grounding_evidence["color_description"] = color_description
    
    # Save the color description.
    if color_description:
        color_desc_path = evidence_dir / "color_description.txt"
        with open(color_desc_path, "w", encoding="utf-8") as f:
            f.write(color_description)
    
    return {
        "grounding_evidence": grounding_evidence,
    }
