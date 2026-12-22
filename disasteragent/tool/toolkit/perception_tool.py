"""Build and update the spatiotemporal perception graph (STPG).

settings.tool_mode selects precomputed JSON or online HTTP services for
SAM3 segmentation, building and road damage assessment, and disaster type
recognition. Both modes create the STPG and build evolution edges locally.

Registered tools:
    CreateSTPGTool initializes an empty graph for an image pair.
    SpatialPerceptionTool adds semantic regions from SAM3.
    TemporalChangePerceptionTool links regions across time.
    BuildingAssessTool assigns damage levels on a three- or four-level scale.
    RoadDamageAnalysisTool adds road damage results from ChangeMamba.
    DisasterTypeRecognitionTool records the DTR prediction.
"""
import logging
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from disasteragent.STPG.STPG import STPG
from disasteragent.config.settings import get_settings
from disasteragent.tool.toolkit.online_client import (
    sam3_predict, damage_predict, disaster_predict, require_same_image_size,
)

from disasteragent.tool.toolkit.tool_register import BaseTool, register_tool
from disasteragent.tool.toolkit.config import (
    SPATIAL_PERCEPTION_CONFIG, TEMPORAL_CHANGE_CONFIG, BUILDING_ASSESS_CONFIG,
    ROAD_DAMAGE_CONFIG, DISASTER_TYPE_CONFIG,
)
from disasteragent.tool.toolkit.utils import (
    extract_filename,
    load_json_cached,
    decode_rle_mask,
    rle_to_bbox,
    normalize_semantic_label,
)

_logger = logging.getLogger(__name__)


# ============================================================
# Shared cache for offline JSON results
# ============================================================
_JSON_CACHE: Dict[str, Any] = {}


def _use_online_tools() -> bool:
    mode = get_settings().tool_mode
    if mode not in ("offline", "online"):
        raise ValueError("tool_mode must be 'offline' or 'online'")
    return mode == "online"


# ============================================================
# 1. STPG initialization
# ============================================================
@register_tool
class CreateSTPGTool(BaseTool):
    """Create a spatiotemporal perception graph (STPG) for an image pair.

    The pre-event graph, post-event graph, and evolution edges start empty.
    """

    name = "create_stpg"
    description = (
        "Create an empty spatiotemporal perception graph (STPG) from the pre-event and "
        "post-event image paths."
    )

    def run(self, pre_image_path: str, post_image_path: str) -> STPG:
        _logger.debug(f"  → Creating STPG")
        _logger.debug(f"    Pre-event image: {pre_image_path}")
        _logger.debug(f"    Post-event image: {post_image_path}")

        stpg = STPG(
            pre_image_path=pre_image_path,
            post_image_path=post_image_path,
        )
        _logger.debug(f"    ✅ STPG created")
        return stpg


# ============================================================
# 2. Spatial perception (offline and online)
# ============================================================
@register_tool
class SpatialPerceptionTool(BaseTool):
    """Add SAM3 segmentation results to the appropriate perception graph.

    Offline mode reads results from offline_json_path. Online mode uses
    the SAM3 service specified by online_service.
    """

    name = "spatial_perception"
    description = (
        "Get SAM3 segmentation results for the specified image, filter them by the requested "
        "concepts, and add the matching regions to the STPG for the given phase."
    )

    def __init__(
        self,
        offline_json_path: Path = SPATIAL_PERCEPTION_CONFIG["offline_json_path"],
        *,
        online_service: Optional[Dict[str, Any]] = None,
    ):
        self.offline_json_path = Path(offline_json_path)
        self.online_service = SPATIAL_PERCEPTION_CONFIG["online_service"] if online_service is None else online_service

    def _load_results(self) -> List[Dict[str, Any]]:
        """Load the precomputed SAM3 segmentation results from JSON."""
        return load_json_cached(self.offline_json_path, _JSON_CACHE, "sam3_segment")

    def _match_concept(self, category: str, target_concepts: List[str]) -> Optional[str]:
        """Match a category to a requested concept for consistent semantic labels.

        Args:
            category: Category name from the segmentation results, such as "buildings".
            target_concepts: Requested labels, such as "buildings" or "river or water".

        Returns:
            The first concept that matches the category exactly or by substring
            in either direction, ignoring case and surrounding whitespace. Return
            None if no concept matches.
        """
        category_lower = category.lower().strip()
        
        for concept in target_concepts:
            concept_lower = concept.lower().strip()
            # Check for an exact match.
            if category_lower == concept_lower:
                return concept
            # Check whether either label contains the other.
            if concept_lower in category_lower or category_lower in concept_lower:
                return concept
        
        return None

    def run(
        self,
        image_path: str,
        phase: str,
        stpg: STPG,
        concepts: Optional[List[str]] = None,
    ) -> STPG:
        """Add segmentation results for one image to the STPG.

        Args:
            image_path: Path to the input image.
            phase: "pre" for the pre-event image or "post" for the post-event image.
            stpg: Graph to update.
            concepts: Semantic concepts to include, such as buildings or roads.
                None selects all available concepts offline or the SAM3 defaults
                online. An empty list skips segmentation.

        Returns:
            The updated STPG.
        """
        self.last_notice = None
        phase_name = "Pre-event" if phase == "pre" else "Post-event"
        image_filename = extract_filename(image_path)
        _logger.debug(f"\n  → Spatial perception ({phase_name}): {image_filename}")

        # An empty concept list leaves the graph unchanged.
        if concepts is not None and len(concepts) == 0:
            self.last_notice = ("skipped", "No concepts requested.")
            return stpg

        if concepts:
            _logger.debug(f"    Target concepts: {concepts}")

        if _use_online_tools():
            record = sam3_predict(self.online_service, image_path, phase, concepts)
        else:
            results = self._load_results()
            record = self._find_record(results, image_filename, phase)

        if record is None:
            self.last_notice = ("skipped", f"No spatial record for {image_filename}.")
            return stpg

        image_size = record["image_size"]
        all_concepts = record["concepts"]
        graph = stpg.pre_graph if phase == "pre" else stpg.post_graph

        for category, cat_data in all_concepts.items():
            # Filter the results if the caller specified concepts.
            if concepts:
                matched_concept = self._match_concept(category, concepts)
                if matched_concept is None:
                    continue
                # Normalize the matched concept to keep labels consistent.
                semantic_label = normalize_semantic_label(matched_concept)
            else:
                semantic_label = normalize_semantic_label(category)

            num_masks = cat_data.get("num_masks", 0)
            if num_masks == 0:
                continue

            masks = cat_data["masks"]
            for mask_data in masks:
                bbox = tuple(mask_data["box"])
                score = mask_data["score"]
                rle = decode_rle_mask(mask_data["mask"], image_size)

                graph.add_region(
                    semantic=semantic_label,
                    bbox=bbox,
                    mask=rle,
                    confidence=score,
                    k=3,
                )

        return stpg

    def _find_record(self, results: List[Dict], image_filename: str, phase: str) -> Optional[Dict]:
        """Find the record for the given image filename and phase."""
        for record in results:
            if record["image"] == image_filename and record["image_type"] == phase:
                return record
        return None


# ============================================================
# 3. Temporal change perception
# ============================================================
@register_tool
class TemporalChangePerceptionTool(BaseTool):
    """Build evolution edges between the pre-event and post-event graphs.

    These edges describe how regions change over time, including MAINTAINED,
    DISAPPEARED, and APPEARED relationships.
    """

    name = "temporal_change_perception"
    description = (
        "Build evolution edges between the pre-event and post-event graphs in the STPG to "
        "identify how regions change over time."
    )

    def __init__(
        self,
        min_iou: float = TEMPORAL_CHANGE_CONFIG["min_iou"],
        top_k: int = TEMPORAL_CHANGE_CONFIG["top_k"],
    ):
        self.min_iou = min_iou
        self.top_k = top_k

    def run(
        self,
        stpg: STPG,
        min_iou: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> STPG:
        iou = min_iou if min_iou is not None else self.min_iou
        k = top_k if top_k is not None else self.top_k

        _logger.debug(f"\n  → Temporal change perception")
        _logger.debug(f"    Parameters: min_iou={iou}, top_k={k}")

        stpg.build_evolution_edges(min_iou=iou, top_k=k)

        _logger.debug(f"    ✅ Evolution edges created")
        return stpg


# ============================================================
# 4. Building damage assessment (offline and online)
# ============================================================
@register_tool
class BuildingAssessTool(BaseTool):
    """Assess building damage using SAM3 instances and pixel-level damage masks.

    Extract buildings from both images and merge matching instances. Keep
    buildings that appear only in the pre-event image. Assign a damage level
    by voting over classified pixels and write the results to the STPG.

    Supported scales:
        "4-level": ChangeOS (No-damage, Minor-damage, Major-damage, Destroyed).
        "3-level": ChangeMamba (Intact, Damaged, Destroyed).
    """

    name = "building_assess"
    description = (
        "Extract building instances with SAM3, assess damage using ChangeOS or ChangeMamba "
        "classification masks, and store the results in the STPG."
    )

    def __init__(
        self,
        offline_sam3_path: Path = SPATIAL_PERCEPTION_CONFIG["offline_json_path"],
        offline_json_4level: Path = BUILDING_ASSESS_CONFIG["offline_json_4level"],
        offline_json_3level: Path = BUILDING_ASSESS_CONFIG["offline_json_3level"],
        *,
        online_services: Optional[Dict[str, Any]] = None,
        dam4_labels: Optional[Dict[int, str]] = None,
        dam3_labels: Optional[Dict[int, str]] = None,
    ):
        self.offline_sam3_path = Path(offline_sam3_path)
        self.offline_json_4level = Path(offline_json_4level)
        self.offline_json_3level = Path(offline_json_3level)
        self.online_services = BUILDING_ASSESS_CONFIG["online_services"] if online_services is None else online_services
        self.dam4_labels = BUILDING_ASSESS_CONFIG["dam4_labels"] if dam4_labels is None else dam4_labels
        self.dam3_labels = BUILDING_ASSESS_CONFIG["dam3_labels"] if dam3_labels is None else dam3_labels

    def _load_sam3_results(self) -> List[Dict[str, Any]]:
        """Load the precomputed SAM3 segmentation results."""
        return load_json_cached(self.offline_sam3_path, _JSON_CACHE, "sam3_segment")

    def _load_damage_results(self, damage_scale: str) -> List[Dict[str, Any]]:
        """Load the damage classification JSON for the requested scale."""
        if damage_scale == "4-level":
            return load_json_cached(self.offline_json_4level, _JSON_CACHE, "building_4level")
        else:
            return load_json_cached(self.offline_json_3level, _JSON_CACHE, "building_3level")

    def _find_sam3_record(self, results: List[Dict], image_filename: str, phase: str) -> Optional[Dict]:
        """Look up a SAM3 record by image filename and phase."""
        for record in results:
            if record["image"] == image_filename and record["image_type"] == phase:
                return record
        return None

    def _find_damage_record(self, results: List[Dict], pre_filename: str, post_filename: str) -> Optional[Dict]:
        """Find a damage record matching either the pre-event or post-event filename."""
        for record in results:
            if record["pre_image"] == pre_filename or record["post_image"] == post_filename:
                return record
        return None

    def _extract_buildings_from_sam3(self, record: Optional[Dict], image_size: List[int]) -> List[Dict]:
        """Extract building masks, bounding boxes, and scores from a SAM3 record."""
        if record is None:
            return []
        
        concepts = record.get("concepts", {})
        buildings_data = None
        
        for key in concepts:
            if "building" in key.lower():
                buildings_data = concepts[key]
                break
        
        if buildings_data is None or buildings_data.get("num_masks", 0) == 0:
            return []
        
        buildings = []
        for mask_data in buildings_data["masks"]:
            rle = decode_rle_mask(mask_data["mask"], image_size)
            buildings.append({
                "rle": rle,
                "bbox": tuple(mask_data["box"]),
                "score": mask_data["score"],
            })
        
        # Suppress duplicate detections within this image.
        buildings = self._nms_buildings(buildings, iou_thresh=0.5)
        return buildings

    def _nms_buildings(self, buildings: List[Dict], iou_thresh: float = 0.5) -> List[Dict]:
        """Apply non-maximum suppression to buildings from the same image.

        Process masks in descending order of confidence. Suppress lower-scoring
        masks when their IoU with a retained mask exceeds the threshold.
        """
        if len(buildings) <= 1:
            return buildings
        
        # Sort detections by decreasing confidence.
        sorted_blds = sorted(buildings, key=lambda x: x["score"], reverse=True)
        
        keep = []
        suppressed = set()
        
        for i, bld in enumerate(sorted_blds):
            if i in suppressed:
                continue
            keep.append(bld)
            
            # Decode the current mask.
            mask_i = mask_utils.decode(bld["rle"])
            
            # Suppress remaining masks whose IoU with this mask exceeds the threshold.
            for j in range(i + 1, len(sorted_blds)):
                if j in suppressed:
                    continue
                mask_j = mask_utils.decode(sorted_blds[j]["rle"])
                iou = self._compute_mask_iou(mask_i, mask_j)
                if iou > iou_thresh:
                    suppressed.add(j)
        
        return keep

    def _merge_buildings(self, pre_buildings: List[Dict], post_buildings: List[Dict], iou_thresh: float = 0.15) -> List[Dict]:
        """Merge building detections across the two images without double counting.

        Keep all pre-event buildings. Add a post-event building only if its mask
        does not exceed the IoU threshold with any pre-event building.
        """
        merged = []
        post_matched = set()
        
        for pre_bld in pre_buildings:
            merged.append(pre_bld)
            pre_mask = mask_utils.decode(pre_bld["rle"])
            
            for i, post_bld in enumerate(post_buildings):
                if i in post_matched:
                    continue
                post_mask = mask_utils.decode(post_bld["rle"])
                iou = self._compute_mask_iou(pre_mask, post_mask)
                if iou > iou_thresh:
                    post_matched.add(i)
        
        for i, post_bld in enumerate(post_buildings):
            if i not in post_matched:
                merged.append(post_bld)
        
        return merged

    def _compute_mask_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute the intersection over union (IoU) of two binary masks."""
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        return intersection / union if union > 0 else 0.0

    def _vote_damage_level(self, building_mask: np.ndarray, damage_masks: List[Dict], image_size: List[int]) -> int:
        """Assign a damage level by voting over pixels inside the building mask.

        Args:
            building_mask: Binary mask of one building.
            damage_masks: Predicted damage masks and their assigned levels.
            image_size: Image dimensions as [height, width].

        Returns:
            The most frequent nonzero damage level, or 0 if the building has no
            valid labels or fewer than 20% of its pixels have a valid label.
        """
        if len(damage_masks) == 0:
            return 0
        
        damage_label_map = np.zeros(image_size, dtype=np.uint8)
        
        for dam_bld in damage_masks:
            dam_rle = decode_rle_mask(dam_bld["mask"], image_size)
            dam_mask = mask_utils.decode(dam_rle)
            damage_level = dam_bld["damage_level"]
            damage_label_map[dam_mask > 0] = damage_level
        
        building_pixels = damage_label_map[building_mask > 0]
        
        if len(building_pixels) == 0:
            return 0
        
        non_zero_pixels = building_pixels[building_pixels > 0]
        # Require valid damage labels on at least 20% of the SAM3 building mask.
        valid_coverage = len(non_zero_pixels) / len(building_pixels)
        if valid_coverage < 0.2:
            return 0
        
        counts = np.bincount(non_zero_pixels)
        return int(np.argmax(counts))

    def run(
        self,
        pre_image_path: str,
        post_image_path: str,
        stpg: STPG,
        damage_scale: Literal["4-level", "3-level"] = "4-level",
    ) -> STPG:
        self.last_notice = None
        online = _use_online_tools()
        _logger.debug(f"\n  → Building damage assessment ({'online' if online else 'offline'} mode)")
        _logger.debug(f"    Damage scale: {damage_scale}")

        pre_filename = extract_filename(pre_image_path)
        post_filename = extract_filename(post_image_path)
        _logger.debug(f"    Image lookup: pre={pre_filename}, post={post_filename}")

        if online:
            if damage_scale not in ("4-level", "3-level"):
                raise ValueError("damage_scale must be '4-level' or '3-level'")
            sam3_service = self.online_services["sam3"]
            pre_sam3_record = sam3_predict(sam3_service, pre_image_path, "pre", ["building"])
            post_sam3_record = sam3_predict(sam3_service, post_image_path, "post", ["building"])
            require_same_image_size(pre_sam3_record, post_sam3_record)
        else:
            sam3_results = self._load_sam3_results()
            pre_sam3_record = self._find_sam3_record(sam3_results, pre_filename, "pre")
            post_sam3_record = self._find_sam3_record(sam3_results, post_filename, "post")

        if pre_sam3_record is None and post_sam3_record is None:
            self.last_notice = ("skipped", "No matching SAM3 building records.")
            return stpg

        image_size = (pre_sam3_record or post_sam3_record)["image_size"]

        pre_buildings = self._extract_buildings_from_sam3(pre_sam3_record, image_size)
        post_buildings = self._extract_buildings_from_sam3(post_sam3_record, image_size)
        _logger.debug(f"    📊 SAM3 building counts: pre-event {len(pre_buildings)}, post-event {len(post_buildings)}")

        merged_buildings = self._merge_buildings(pre_buildings, post_buildings)
        _logger.debug(f"    📊 Buildings after merging and deduplication: {len(merged_buildings)}")

        if online:
            damage_record = damage_predict(
                self.online_services[damage_scale], pre_image_path, post_image_path,
                "buildings", 4 if damage_scale == "4-level" else 3,
            )
            require_same_image_size(pre_sam3_record, post_sam3_record, damage_record)
        else:
            damage_results = self._load_damage_results(damage_scale)
            damage_record = self._find_damage_record(damage_results, pre_filename, post_filename)
        
        damage_masks = []
        if damage_record is not None:
            damage_masks = damage_record.get("buildings", [])
            _logger.debug(f"    📊 Damage classification masks: {len(damage_masks)}")
        else:
            self.last_notice = ("warning", "No damage record; building damage marked unknown.")

        dam_labels = self.dam4_labels if damage_scale == "4-level" else self.dam3_labels

        building_count_by_level: Dict[str, int] = {}

        for bld in merged_buildings:
            building_mask = mask_utils.decode(bld["rle"])
            
            damage_level = self._vote_damage_level(building_mask, damage_masks, image_size)
            damage_label = dam_labels.get(damage_level, "unknown")
            
            if damage_level == 0:
                damage_label = "unknown"
            
            building_count_by_level[damage_label] = building_count_by_level.get(damage_label, 0) + 1

            rle = bld["rle"]
            bbox = rle_to_bbox(rle)

            properties = {
                "damage_level": damage_level,
                "damage_label": damage_label,
                "source": "sam3+" + ("changeos" if damage_scale == "4-level" else "changemamba"),
            }

            stpg.pre_graph.add_region(
                semantic="building",
                bbox=bbox,
                mask=rle,
                confidence=bld.get("score", 1.0),
                properties=properties,
                k=3,
            )

            stpg.post_graph.add_region(
                semantic="building",
                bbox=bbox,
                mask=rle,
                confidence=bld.get("score", 1.0),
                properties=properties,
                k=3,
            )

        for label, count in building_count_by_level.items():
            total = len(merged_buildings)
            ratio = count / total if total > 0 else 0
            _logger.debug(f"       {label} buildings: {count} ({ratio:.1%})")

        _logger.debug(f"    ✅ STPG updated: pre_graph {len(stpg.pre_graph.regions)} regions, post_graph {len(stpg.post_graph.regions)} regions")
        return stpg


# ============================================================
# 5. Road damage analysis (offline and online)
# ============================================================
@register_tool
class RoadDamageAnalysisTool(BaseTool):
    """Add road damage results to the STPG.

    Read precomputed JSON in offline mode or query the ChangeMamba road
    service in online mode.
    """

    name = "road_damage_analysis"
    description = "Retrieve road damage assessments and store them in the STPG."

    def __init__(
        self,
        offline_json_path: Path = ROAD_DAMAGE_CONFIG["offline_json_path"],
        *,
        online_service: Optional[Dict[str, Any]] = None,
        damage_labels: Optional[Dict[int, str]] = None,
    ):
        self.offline_json_path = Path(offline_json_path)
        self.online_service = ROAD_DAMAGE_CONFIG["online_service"] if online_service is None else online_service
        self.damage_labels = ROAD_DAMAGE_CONFIG["damage_labels"] if damage_labels is None else damage_labels

    def _load_results(self) -> List[Dict[str, Any]]:
        return load_json_cached(self.offline_json_path, _JSON_CACHE, "road_damage")

    def run(
        self,
        pre_image_path: str,
        post_image_path: str,
        stpg: STPG,
    ) -> STPG:
        self.last_notice = None
        online = _use_online_tools()
        _logger.debug(f"\n  → Road damage analysis ({'online' if online else 'offline'} mode)")

        pre_filename = extract_filename(pre_image_path)
        post_filename = extract_filename(post_image_path)
        _logger.debug(f"    Image lookup: pre={pre_filename}, post={post_filename}")

        if online:
            record = damage_predict(self.online_service, pre_image_path, post_image_path, "roads", 3)
        else:
            results = self._load_results()
            record = self._find_record(results, pre_filename, post_filename)

        if record is None:
            self.last_notice = ("skipped", "No matching road damage record.")
            return stpg

        image_size = record["image_size"]
        roads = record["roads"]
        damage_labels = self.damage_labels

        _logger.debug(f"    📊 Roads detected: {record['num_roads']}")

        road_count_by_level: Dict[str, int] = {}

        for road in roads:
            damage_level = road["damage_level"]
            damage_label = damage_labels.get(damage_level, "unknown")
            road_count_by_level[damage_label] = road_count_by_level.get(damage_label, 0) + 1

            rle = decode_rle_mask(road["mask"], image_size)
            bbox = rle_to_bbox(rle)

            properties = {
                "damage_level": damage_level,
                "damage_label": damage_label,
                "source": "changemamba_road",
            }

            stpg.pre_graph.add_region(
                semantic="road",
                bbox=bbox,
                mask=rle,
                confidence=1.0,
                properties=properties,
                k=3,
            )

            stpg.post_graph.add_region(
                semantic="road",
                bbox=bbox,
                mask=rle,
                confidence=1.0,
                properties=properties,
                k=3,
            )

        for label, count in road_count_by_level.items():
            ratio = count / record['num_roads'] if record['num_roads'] > 0 else 0
            _logger.debug(f"       {label} roads: {count} ({ratio:.1%})")

        _logger.debug(f"    ✅ STPG updated: pre_graph {len(stpg.pre_graph.regions)} regions, post_graph {len(stpg.post_graph.regions)} regions")
        return stpg

    def _find_record(self, results: List[Dict], pre_filename: str, post_filename: str) -> Optional[Dict]:
        for record in results:
            if record["pre_image"] == pre_filename or record["post_image"] == post_filename:
                return record
        return None


# ============================================================
# 6. Disaster type recognition (offline and online)
# ============================================================
@register_tool
class DisasterTypeRecognitionTool(BaseTool):
    """Read DTR predictions from offline JSON or query the online DTR service.

    Supported disaster types include earthquake, flood, hurricane, volcano,
    explosion, wildfire, tornado, tsunami, conflict, and landslide.
    """

    name = "disaster_type_recognition"
    description = "Identify the disaster type and store the prediction in the STPG."

    def __init__(
        self,
        offline_json_path: Path = DISASTER_TYPE_CONFIG["offline_json_path"],
        *,
        online_service: Optional[Dict[str, Any]] = None,
    ):
        self.offline_json_path = Path(offline_json_path)
        self.online_service = DISASTER_TYPE_CONFIG["online_service"] if online_service is None else online_service

    def _load_results(self) -> List[Dict[str, Any]]:
        return load_json_cached(self.offline_json_path, _JSON_CACHE, "disaster_type")

    def run(
        self,
        pre_image_path: str,
        post_image_path: str,
        stpg: Optional[STPG] = None,
    ) -> STPG:
        """Identify the disaster type and store it in the STPG.

        Args:
            pre_image_path: Path to the pre-event image.
            post_image_path: Path to the post-event image.
            stpg: Graph to update. If omitted, create a graph for the image pair.

        Returns:
            The STPG with the predicted disaster type.
        """
        self.last_notice = None
        online = _use_online_tools()

        pre_filename = Path(pre_image_path).stem
        post_filename = Path(post_image_path).stem
        _logger.debug(f"    Image lookup: pre={pre_filename}, post={post_filename}")

        if online:
            record = disaster_predict(self.online_service, pre_image_path, post_image_path)
            disaster_type = record["disaster_type"]
            confidence = record["confidence"]
        else:
            results = self._load_results()

            disaster_type = "unknown"
            confidence = None

            for record in results:
                record_pre = Path(record["pre_image_path"]).stem
                record_post = Path(record["post_image_path"]).stem

                if record_pre == pre_filename or record_post == post_filename:
                    disaster_type = record["disaster_type"]
                    confidence = record.get("confidence")
                    break
            else:
                self.last_notice = ("warning", "No matching disaster type record.")

        if stpg is None:
            stpg = STPG(pre_image_path, post_image_path)
        stpg.disaster_type = disaster_type
        stpg.disaster_confidence = confidence
        return stpg
