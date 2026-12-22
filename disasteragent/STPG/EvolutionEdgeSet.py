"""Represent changes between the pre-event and post-event perception graphs.

Evolution edges provide temporal evidence for the reasoning agent.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple, Union
from enum import Enum
from dataclasses import dataclass, field
import json
import logging
import re

from .utils import BoundingBox, compute_iou, compute_region_iou, compute_region_area

_logger = logging.getLogger(__name__)


# ============================================================
# Types of change
# ============================================================

class EvolutionType(Enum):
    """Classify how a region changes between observations."""
    MAINTAINED = "maintained"               # Same class and comparable area
    TRANSITIONED_TO = "transitioned_to"     # Overlapping regions with different semantic labels
    DISAPPEARED = "disappeared"             # No matching post-event region
    APPEARED = "appeared"                   # No matching pre-event region
    EXPANDED = "expanded"                   # Same class and a substantial increase in area
    SHRUNK = "shrunk"                       # Same class and a substantial decrease in area


# ============================================================
# Evolution edge
# ============================================================

@dataclass
class EvolutionEdge:
    """Temporal evidence for a change between two observations.

    A MAINTAINED edge can carry a damage assessment. A TRANSITIONED_TO
    edge records the original and new labels in from_label and to_label.
    For DISAPPEARED and APPEARED edges, overlap_ratio is the highest IoU
    with any region in the other image. EXPANDED and SHRUNK edges store
    the ratio of post-event area to pre-event area in area_ratio.
    """
    id: str                                                  # Unique edge ID, such as "evo_1"
    pre_id: Optional[str]                                   # Pre-event region ID, or None for APPEARED
    post_id: Optional[str]                                  # Post-event region ID, or None for DISAPPEARED
    evolution_type: EvolutionType                           # Type of change
    iou: float = 0.0                                        # Intersection over union of the matched regions

    # --- MAINTAINED ---
    assessment: Optional[Union[float, str]] = None    # Numeric score or damage label

    # --- TRANSITIONED_TO ---
    from_label: Optional[str] = None                        # Pre-event semantic label
    to_label: Optional[str] = None                          # Post-event semantic label

    # --- DISAPPEARED / APPEARED ---
    overlap_ratio: Optional[float] = None                   # Maximum IoU with any region in the other image

    # --- EXPANDED / SHRUNK ---
    area_ratio: Optional[float] = None                      # Post-event area divided by pre-event area

    def to_dict(self) -> Dict[str, Any]:
        """Return the edge as a dictionary, omitting unset optional attributes."""
        d = {
            "id": self.id,
            "pre_id": self.pre_id,
            "post_id": self.post_id,
            "evolution_type": self.evolution_type.value,
            "iou": round(self.iou, 4),
        }
        if self.assessment is not None:
            d["assessment"] = round(self.assessment, 4) if isinstance(self.assessment, (int, float)) else self.assessment
        if self.from_label is not None:
            d["from_label"] = self.from_label
        if self.to_label is not None:
            d["to_label"] = self.to_label
        if self.overlap_ratio is not None:
            d["overlap_ratio"] = round(self.overlap_ratio, 4)
        if self.area_ratio is not None:
            d["area_ratio"] = round(self.area_ratio, 4)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> EvolutionEdge:
        """Reconstruct an evolution edge from a dictionary."""
        return cls(
            id=d["id"],
            pre_id=d["pre_id"],
            post_id=d.get("post_id"),
            evolution_type=EvolutionType(d["evolution_type"]),
            iou=d.get("iou", 0.0),
            assessment=d.get("assessment", d.get("similarity_score")),
            from_label=d.get("from_label"),
            to_label=d.get("to_label"),
            overlap_ratio=d.get("overlap_ratio"),
            area_ratio=d.get("area_ratio"),
        )

    def describe(self) -> str:
        """Format the change and its measurements for display."""
        if self.evolution_type == EvolutionType.MAINTAINED:
            if self.assessment is None:
                assessment_str = "N/A"
            elif isinstance(self.assessment, str):
                assessment_str = self.assessment
            else:
                assessment_str = f"{self.assessment:.4f}"
            return (
                f"({self.id}) [MAINTAINED] {self.pre_id} -> {self.post_id} "
                f"| IoU={self.iou:.4f}, assessment={assessment_str}"
            )
        
        elif self.evolution_type == EvolutionType.TRANSITIONED_TO:
            return (
                f"({self.id}) [TRANSITIONED_TO] {self.pre_id} -> {self.post_id} "
                f"| IoU={self.iou:.4f}, {self.from_label} -> {self.to_label}"
            )
        
        elif self.evolution_type == EvolutionType.DISAPPEARED:
            olr = f"{self.overlap_ratio:.4f}" if self.overlap_ratio is not None else "0.0"
            return f"({self.id}) [DISAPPEARED] {self.pre_id} -> ∅ | max IoU={olr}"
        
        elif self.evolution_type == EvolutionType.APPEARED:
            olr = f"{self.overlap_ratio:.4f}" if self.overlap_ratio is not None else "0.0"
            return f"({self.id}) [APPEARED] ∅ -> {self.post_id} | max IoU={olr}"
        
        elif self.evolution_type == EvolutionType.EXPANDED:
            return (
                f"({self.id}) [EXPANDED] {self.pre_id} -> {self.post_id} "
                f"| IoU={self.iou:.4f}, area ratio={self.area_ratio:.4f}"
            )
        
        elif self.evolution_type == EvolutionType.SHRUNK:
            return (
                f"({self.id}) [SHRUNK] {self.pre_id} -> {self.post_id} "
                f"| IoU={self.iou:.4f}, area ratio={self.area_ratio:.4f}"
            )


# ============================================================
# Evolution edge collection
# ============================================================

class EvolutionEdgeSet:
    """Build and manage evolution edges between two perception graphs.

    The collection supports lookup by ID, filtering and counting by change
    type, and JSON serialization.
    """
    
    def __init__(self):
        self.edges: List[EvolutionEdge] = []
        self._edge_counter = 0

    def clear(self):
        """Remove all edges and reset the edge counter."""
        self.edges.clear()
        self._edge_counter = 0

    # --------------------------------
    # Build evolution edges from the two perception graphs
    # --------------------------------
    def build_from_graphs(
        self,
        pre_graph,   # PerceptionGraph
        post_graph,  # PerceptionGraph
        min_iou: float = 0.3,
        top_k: int = 1,
        expand_thresh: float = 1.5,
        shrink_thresh: float = 0.667,
    ) -> List[EvolutionEdge]:
        """Match pre-event regions to post-event regions and classify each change.

        For each region in pre_graph, retain up to top_k regions in post_graph
        with the highest IoU at or above min_iou. Unmatched regions become
        DISAPPEARED or APPEARED edges.

        For matches with the same label, divide post-event area by pre-event
        area. Ratios above expand_thresh (default 1.5) indicate expansion.
        Ratios below shrink_thresh (default 0.667) indicate shrinkage.

        Return the newly built list of evolution edges.
        """
        self.clear()
        
        pre_regions = list(pre_graph.regions.items())
        post_regions = list(post_graph.regions.items())
        
        # if not pre_regions or not post_regions:
        #     print("Skipping evolution edges because a perception graph is empty.")
        #     return []
        
        # Track matched post-event regions to identify newly appearing regions.
        matched_post_ids = set()
        
        for pre_id, pre_region in pre_regions:
            # 1. Compute mask IoU when both masks exist, otherwise use box IoU.
            candidates = []
            max_iou_overall = 0.0   # Keep the best overlap even if no candidate meets min_iou.
            
            for post_id, post_region in post_regions:
                iou = compute_region_iou(
                    pre_region.bbox, post_region.bbox,
                    pre_region.mask, post_region.mask,
                )
                max_iou_overall = max(max_iou_overall, iou)
                if iou >= min_iou:
                    candidates.append((post_id, post_region, iou))
            
            # Rank candidates by decreasing IoU.
            candidates.sort(key=lambda x: x[2], reverse=True)
            
            # 2. Mark a pre-event region with no qualifying match as disappeared.
            if not candidates:
                self._edge_counter += 1
                edge = EvolutionEdge(
                    id=f"evo_{self._edge_counter}",
                    pre_id=pre_id,
                    post_id=None,
                    evolution_type=EvolutionType.DISAPPEARED,
                    iou=0.0,
                    overlap_ratio=round(max_iou_overall, 4),
                )
                self.edges.append(edge)
                #print(f"  {edge.describe()}")
                continue
            
            # 3. Classify the best matches by semantic label and area.
            for post_id, post_region, iou in candidates[:top_k]:
                matched_post_ids.add(post_id)
                
                self._edge_counter += 1
                evo_id = f"evo_{self._edge_counter}"
                
                if pre_region.semantic != post_region.semantic:
                    # --- TRANSITIONED_TO ---
                    edge = EvolutionEdge(
                        id=evo_id,
                        pre_id=pre_id,
                        post_id=post_id,
                        evolution_type=EvolutionType.TRANSITIONED_TO,
                        iou=iou,
                        from_label=pre_region.semantic,
                        to_label=post_region.semantic,
                    )
                else:
                    # Compare areas using each region's mask or its bounding box.
                    pre_area = compute_region_area(pre_region.bbox, pre_region.mask)
                    post_area = compute_region_area(post_region.bbox, post_region.mask)
                    area_ratio = post_area / pre_area if pre_area > 0 else 1.0
                    
                    if area_ratio > expand_thresh:
                        # --- EXPANDED ---
                        edge = EvolutionEdge(
                            id=evo_id,
                            pre_id=pre_id,
                            post_id=post_id,
                            evolution_type=EvolutionType.EXPANDED,
                            iou=iou,
                            area_ratio=area_ratio,
                        )
                    elif area_ratio < shrink_thresh:
                        # --- SHRUNK ---
                        edge = EvolutionEdge(
                            id=evo_id,
                            pre_id=pre_id,
                            post_id=post_id,
                            evolution_type=EvolutionType.SHRUNK,
                            iou=iou,
                            area_ratio=area_ratio,
                        )
                    else:
                        # --- MAINTAINED ---
                        # Prefer the post-event damage label and fall back to the pre-event label.
                        assessment = None
                        post_props = getattr(post_region, 'properties', None) or {}
                        pre_props = getattr(pre_region, 'properties', None) or {}
                        assessment = post_props.get("damage_label") or pre_props.get("damage_label")
                        
                        edge = EvolutionEdge(
                            id=evo_id,
                            pre_id=pre_id,
                            post_id=post_id,
                            evolution_type=EvolutionType.MAINTAINED,
                            iou=iou,
                            assessment=assessment,
                        )
                
                self.edges.append(edge)
                #print(f"  {edge.describe()}")
        
        # 4. Mark unmatched post-event regions as newly appeared.
        for post_id, post_region in post_regions:
            if post_id not in matched_post_ids:
                # Record the maximum IoU with any pre-event region.
                max_iou_to_pre = 0.0
                for _, pre_region in pre_regions:
                    iou = compute_region_iou(
                        post_region.bbox, pre_region.bbox,
                        post_region.mask, pre_region.mask,
                    )
                    max_iou_to_pre = max(max_iou_to_pre, iou)
                
                self._edge_counter += 1
                edge = EvolutionEdge(
                    id=f"evo_{self._edge_counter}",
                    pre_id=None,
                    post_id=post_id,
                    evolution_type=EvolutionType.APPEARED,
                    iou=0.0,
                    overlap_ratio=round(max_iou_to_pre, 4),
                )
                self.edges.append(edge)
                #print(f"  {edge.describe()}")
        
        # Summarize the resulting changes.
        self._print_summary()
        return self.edges

    # --------------------------------
    # Queries
    # --------------------------------
    def get_by_id(self, edge_id: str) -> Optional[EvolutionEdge]:
        """Return the edge with this ID, or None if it does not exist."""
        for e in self.edges:
            if e.id == edge_id:
                return e
        return None

    def get_by_type(self, etype: EvolutionType) -> List[EvolutionEdge]:
        """Return all edges of the requested change type."""
        return [e for e in self.edges if e.evolution_type == etype]

    def count_by_type(self) -> Dict[str, int]:
        """Count edges by change type, omitting types with no edges."""
        counts = {}
        for etype in EvolutionType:
            c = len(self.get_by_type(etype))
            if c > 0:
                counts[etype.value] = c
        return counts

    # --------------------------------
    # Serialization and deserialization
    # --------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Return the edges and counts by type as a dictionary."""
        return {
            "evolution_edges": [e.to_dict() for e in self.edges],
            "metadata": {
                "total_edges": len(self.edges),
                "count_by_type": self.count_by_type(),
            }
        }

    def save_json(self, filepath: str):
        """Save the evolution edges to a JSON file."""
        data = self.to_dict()
        json_str = json.dumps(data, ensure_ascii=False, indent=2)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(json_str)
        _logger.debug(f"  [Saved] {filepath} (evolution edges={len(self.edges)})")

    @classmethod
    def load_json(cls, filepath: str) -> EvolutionEdgeSet:
        """Load evolution edges from a JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        edge_set = cls()
        for edge_data in data["evolution_edges"]:
            edge_set.edges.append(EvolutionEdge.from_dict(edge_data))
        
        # Resume automatic numbering after the highest stored edge ID.
        if edge_set.edges:
            max_id = max(
                (int(e.id.split("_")[1]) for e in edge_set.edges if e.id.startswith("evo_")),
                default=0
            )
            edge_set._edge_counter = max_id
        
        print(f"  [Loaded] {filepath} (evolution edges={len(edge_set.edges)})")
        return edge_set

    # --------------------------------
    # Display
    # --------------------------------
    def show(self):
        """Print all evolution edges."""
        print(f"[Evolution edges] Total={len(self.edges)}")
        for edge in self.edges:
            print(f"  {edge.describe()}")
    
    def _print_summary(self):
        """Log the total number of edges and the counts by change type."""
        counts = self.count_by_type()
        parts = [f"{k}: {v}" for k, v in counts.items()]
        _logger.debug(f"[Built evolution edges] Total={len(self.edges)} ({', '.join(parts)})")
