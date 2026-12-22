"""Summarize damage and disaster type using the spatiotemporal perception graph.

BuildingDisasterCountTool counts buildings by damage label in post_graph.
RoadDamagePixelRatioTool measures each road damage class as a fraction of
the entire post-event image. DisasterTypeSummaryTool reports the disaster
type stored in the STPG.
"""
import logging
import sys
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from disasteragent.STPG.STPG import STPG

from disasteragent.tool.toolkit.tool_register import BaseTool, register_tool
from disasteragent.tool.toolkit.config import ROAD_DAMAGE_CONFIG
from disasteragent.tool.toolkit.utils import normalize_semantic_label

_logger = logging.getLogger(__name__)


# ============================================================
# 7. Building damage counts
# ============================================================
@register_tool
class BuildingDisasterCountTool(BaseTool):
    """Count buildings by damage class in the post-event graph.

    Return an English summary with counts for Intact, Damaged, Destroyed,
    and Unknown.
    """

    name = "building_disaster_count"
    description = (
        "Count buildings in the STPG's post-event graph by damage category (Intact, Damaged, "
        "Destroyed, Unknown). Group buildings with missing, unrecognized, or explicitly "
        "unknown damage labels under Unknown. Return a multiline summary in English."
    )

    def _norm_damage_label_key(self, label: Optional[str]) -> str:
        """Normalize a damage label to lowercase with hyphens for matching."""
        if not label:
            return ""
        return label.strip().lower().replace(" ", "-").replace("_", "-")

    def _damage_to_bucket(self, damage_label: Optional[str]) -> str:
        """Map a building damage label to its counting category.

        Match Intact, Damaged, and Destroyed without regard to case. Count
        explicitly unknown, missing, blank, or unrecognized labels as Unknown.
        """
        if damage_label is None:
            return "Unknown"
        text = str(damage_label).strip()
        if not text:
            return "Unknown"

        key = self._norm_damage_label_key(text)
        if key == "unknown":
            return "Unknown"

        if key == "intact":
            return "Intact"
        if key == "damaged":
            return "Damaged"
        if key == "destroyed":
            return "Destroyed"

        return "Unknown"

    def _build_english_summary(self, stpg: STPG) -> str:
        """Summarize the building counts in post_graph as multiline English text."""
        graph = stpg.post_graph
        counts: Dict[str, int] = {
            "Intact": 0,
            "Damaged": 0,
            "Destroyed": 0,
            "Unknown": 0,
        }

        for region in graph.regions.values():
            if normalize_semantic_label(region.semantic) != "building":
                continue
            raw = None
            if region.properties:
                raw = region.properties.get("damage_label")
            if isinstance(raw, str):
                bucket = self._damage_to_bucket(raw)
            else:
                bucket = self._damage_to_bucket(None)
            counts[bucket] = counts.get(bucket, 0) + 1

        total = sum(counts.values())
        lines: List[str] = [
            "[Building disaster counts]",
            f"- Intact: {counts['Intact']} buildings",
            f"- Damaged: {counts['Damaged']} buildings",
            f"- Destroyed: {counts['Destroyed']} buildings",
            f"- Unknown: {counts['Unknown']} buildings",
            f"- Total: {total} buildings",
        ]
        if total == 0:
            lines.append(
                "- Note: No building regions in the graph; run building_assess first."
            )
        return "\n".join(lines)

    def run(self, stpg: STPG) -> str:
        _logger.debug(f"\n  → Building damage statistics (post_graph)")

        summary = self._build_english_summary(stpg)
        _logger.debug(f"    Building counts calculated")
        return summary


# ============================================================
# 8. Road damage pixel ratios
# ============================================================
@register_tool
class RoadDamagePixelRatioTool(BaseTool):
    """Measure road damage as a fraction of the full post-event image.

    Use road masks from post_graph to produce an English summary of the
    fraction of image pixels in each road damage class.
    """

    name = "road_damage_pixel_ratio"
    description = (
        "Use the RLE road masks in the STPG's post-event graph to calculate the fraction of "
        "the entire image covered by each road category (Intact, Flood-submerged, "
        "Debris-covered, Unknown). Divide each pixel count by the full image area (height "
        "times width). Return a multiline summary in English."
    )

    def _road_damage_labels(self) -> Dict[int, str]:
        """Read the mapping from road damage levels to English labels."""
        return dict(ROAD_DAMAGE_CONFIG.get("damage_labels", {}))

    def _build_english_summary(self, stpg: STPG) -> str:
        """Summarize the image area covered by each road damage class in English.

        Divide each pixel count by the full post-event image area (height times
        width). For overlapping roads, use the highest damage_level at each pixel.
        Count pixels with invalid levels inside the union of road masks as Unknown.
        """
        graph = stpg.post_graph
        labels_cfg = self._road_damage_labels()

        road_regions = [
            r
            for r in graph.regions.values()
            if normalize_semantic_label(r.semantic) == "road"
        ]

        def _hw_from_stpg(sample: Optional[dict]) -> Optional[tuple[int, int]]:
            if sample and "size" in sample:
                return int(sample["size"][0]), int(sample["size"][1])
            ipath = (getattr(stpg, "post_image_path", None) or "").strip()
            if not ipath:
                return None
            try:
                from PIL import Image

                with Image.open(ipath) as im:
                    ww, hh = im.size
                return hh, ww
            except Exception:
                return None

        if not road_regions:
            hw = _hw_from_stpg(None)
            if hw is None:
                return "\n".join(
                    [
                        "[Road damage pixel ratios]",
                        "- Error: No road regions and cannot read image size "
                        "(need road masks or valid stpg.post_image_path).",
                    ]
                )
            h, w = hw
            image_px = h * w
            zlines = [
                "[Road damage pixel ratios]",
                f"- Source: STPG post-disaster perception graph; "
                f"denominator = full image {h}×{w} = {image_px} px",
            ]
            for _, name_en in sorted(labels_cfg.items()):
                zlines.append(
                    f"- Share of full image — {name_en}: 0.00% (0 px)"
                )
            zlines.append(
                "- Share of full image — Unknown (invalid or missing damage_level): "
                "0.00% (0 px)"
            )
            zlines.append(
                "- Note: No road regions; run road_damage_analysis first."
            )
            return "\n".join(zlines)

        first_mask = road_regions[0].mask
        if not first_mask or "size" not in first_mask:
            return (
                "[Road damage pixel ratios]\n"
                "- Error: Road regions lack RLE masks; cannot compute ratios."
            )

        h, w = int(first_mask["size"][0]), int(first_mask["size"][1])
        image_px = h * w
        if image_px <= 0:
            return (
                "[Road damage pixel ratios]\n"
                "- Error: Invalid image dimensions from mask."
            )

        label_map = np.zeros((h, w), dtype=np.uint8)
        any_road = np.zeros((h, w), dtype=bool)

        for region in road_regions:
            if not region.mask or "size" not in region.mask:
                continue
            if (
                int(region.mask["size"][0]) != h
                or int(region.mask["size"][1]) != w
            ):
                continue
            m = mask_utils.decode(region.mask)
            if m.shape != label_map.shape:
                continue
            sel = m > 0
            any_road |= sel
            dl = 0
            if region.properties:
                raw = region.properties.get("damage_level", 0)
                try:
                    dl = int(raw)
                except (TypeError, ValueError):
                    dl = 0
            level_to_write = dl if dl in (1, 2, 3) else 0
            if not np.any(sel):
                continue
            prev = label_map[sel]
            if level_to_write > 0:
                label_map[sel] = np.maximum(prev, np.uint8(level_to_write))
            else:
                label_map[sel] = np.where(prev > 0, prev, label_map[sel])

        inside_unknown = any_road & (label_map == 0)
        unknown_px = int(np.sum(inside_unknown))

        lines: List[str] = [
            "[Road damage pixel ratios]",
            f"- Source: STPG post-disaster perception graph; "
            f"denominator = full image {h}×{w} = {image_px} px",
        ]

        for level, name_en in sorted(labels_cfg.items()):
            cnt = int(np.sum((label_map == level) & any_road))
            pct = 100.0 * cnt / image_px if image_px else 0.0
            lines.append(
                f"- Share of full image — {name_en}: {pct:.2f}% ({cnt} px)"
            )

        uk_pct = 100.0 * unknown_px / image_px if image_px else 0.0
        lines.append(
            f"- Share of full image — Unknown (invalid or missing damage_level): "
            f"{uk_pct:.2f}% ({unknown_px} px)"
        )

        return "\n".join(lines)

    def run(self, stpg: STPG) -> str:
        _logger.debug(f"\n  → Road damage pixel ratios (post_graph)")

        summary = self._build_english_summary(stpg)
        _logger.debug(f"    Road damage pixel ratios calculated")
        return summary

# ============================================================
# 9. Disaster type summary
# ============================================================
@register_tool
class DisasterTypeSummaryTool(BaseTool):
    """Return a text summary of the disaster_type field stored in the STPG."""

    name = "disaster_type_summary"
    description = "Read the disaster type prediction from the STPG and return a text summary."

    def run(self, stpg: STPG) -> str:
        _logger.debug(f"\n  → Disaster type summary (STPG disaster_type)")

        disaster_type = stpg.disaster_type

        if not disaster_type:
            summary = "[Disaster Type]\n- disaster_type: unknown"
        else:
            summary = f"[Disaster Type]\n- disaster_type: {disaster_type}"

        _logger.debug(f"    Summary: {disaster_type or 'unknown'}")
        return summary
