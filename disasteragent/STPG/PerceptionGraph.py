from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field
import json
import re
from datetime import datetime
from .utils import BoundingBox, SpatialRelation, compute_spatial_relation, get_spatial_relation_text,compute_distance
    
@dataclass
class RegionNode:
    """A region detected in one image of a pre-event or post-event pair."""
    id: str                                                     # Unique region ID
    semantic: str                                               # Semantic label
    bbox: BoundingBox                                           # Bounding box
    mask: Optional[Dict[str, Any]] = None                       # Optional COCO RLE mask
    confidence: float = 0.0                                     # Detection confidence
    properties: Dict[str, Any] = field(default_factory=dict)    # Additional region attributes


# Perception graph
class PerceptionGraph:
    """Represent regions in one image and their spatial relationships.

    Each node stores a semantic label, a bounding box, and an optional
    mask. Directed edges describe the relative positions of regions.
    """
    def __init__(self,image_path: str = ""):
        # Path to the source image
        self.image_path: str = image_path
        # Map region IDs to their nodes.
        self.regions: Dict[str, RegionNode] = {}
        # Store spatial edges as (source_id, relation, target_id) triples.
        self.spatial_edges: List[Tuple[str, str, str]] = []
        # Counter for automatically assigned region IDs
        self._node_counter = 0
    
      
    def add_region(
        self,
        semantic: str,
        bbox: tuple,  # (x, y, width, height)
        mask: Dict[str, Any] = None,  # COCO RLE mask with size and counts fields
        confidence: float = 0.0,
        properties: Dict = None,
        k: int = 5   # Maximum number of nearest neighbors
    ) -> str:
        """Add a region, connect it to nearby regions, and return its ID.

        Provide a semantic label such as "building" or "river" and a bounding
        box in (x, y, width, height) format. The optional mask uses COCO RLE.
        The node also stores the detection confidence and any extra properties.

        Up to k existing regions, ranked by the distance between bounding box
        centers, receive a directed spatial edge to the new node.
        """
        # Assign a unique region ID.
        self._node_counter += 1
        region_id = f"region_{self._node_counter}"
        
        # Convert the coordinate tuple to a bounding box.
        bbox_obj = BoundingBox(x=bbox[0], y=bbox[1], width=bbox[2], height=bbox[3])
        
        # Create the region node.
        region = RegionNode(
            id=region_id,
            semantic=semantic,
            bbox=bbox_obj,
            mask=mask,
            confidence=confidence,
            properties=properties or {}
        )
        
        # Measure the distance to each existing region's center.
        new_center = bbox_obj.center()
        distances: List[Tuple[str, float]] = []
        
        for existing_id, existing_region in self.regions.items():
            existing_center = existing_region.bbox.center()
            dist = compute_distance(new_center, existing_center)
            distances.append((existing_id, dist))
        
        # Keep the k nearest neighbors.
        distances.sort(key=lambda x: x[1])
        k_nearest = distances[:k]
        
        # Connect each selected neighbor to the new region.
        for existing_id, dist in k_nearest:
            existing_region = self.regions[existing_id]
            existing_center = existing_region.bbox.center()
            
            # Determine the new region's direction relative to its neighbor.
            relation = compute_spatial_relation(existing_center, new_center)
            
            # Store the relationship as a directed edge.
            edge = (existing_id, relation.value, region_id)
            self.spatial_edges.append(edge)
            
            # Format the relationship for display.
            desc = get_spatial_relation_text(existing_region.semantic, semantic, relation)
            # print(f"  Added relation {desc} (distance {dist:.1f})")
        
        # Store the new region by ID.
        self.regions[region_id] = region
        neighbor_count = len(k_nearest)
        # print(f"  Added {region_id} ({semantic}) at {bbox} with {neighbor_count} neighbors")
        
        return region_id
    
    def to_dict(self) -> Dict:
        """Return the image path, regions, spatial edges, and graph metadata as a dictionary."""
        return {
            "image_path": self.image_path,
            "regions": {
                region_id: {
                    "id": region.id,
                    "semantic": region.semantic,
                    "bbox": [region.bbox.x, region.bbox.y, region.bbox.width, region.bbox.height],  # [x, y, w, h]
                    "mask": region.mask,
                    "confidence": region.confidence,
                    "properties": region.properties
                }
                for region_id, region in self.regions.items()
            },
            "spatial_edges": [list(edge) for edge in self.spatial_edges],  # JSON arrays for edge tuples
            "metadata": {
                "total_regions": len(self.regions),
                "total_edges": len(self.spatial_edges),
                "created_at": datetime.now().isoformat()
            }
        }
    
    def save_json(self, filepath: str):
        """Save the perception graph to the JSON file at filepath."""
        data = self.to_dict()
        json_str = json.dumps(data, ensure_ascii=False, indent=2)
        
        # Keep bounding boxes and spatial edge triples on one line each.
        # Compact short arrays of scalar values.
        def compact_list(match):
            content = match.group(0)
            # Collapse line breaks and extra whitespace.
            compact = re.sub(r'\s+', ' ', content)
            compact = compact.replace('[ ', '[').replace(' ]', ']')
            return compact
        
        # Match coordinate arrays and edge triples without nested objects.
        json_str = re.sub(
            r'\[\s*\n\s+[\d\.\-]+,\s*\n\s+[\d\.\-]+,\s*\n\s+[\d\.\-]+,\s*\n\s+[\d\.\-]+\s*\n\s*\]',
            compact_list, json_str
        )  # bbox: [x, y, w, h]
        
        json_str = re.sub(
            r'\[\s*\n\s+"[^"]+",\s*\n\s+"[^"]+",\s*\n\s+"[^"]+"\s*\n\s*\]',
            compact_list, json_str
        )  # spatial_edges: ["id", "relation", "id"]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(json_str)
        # print(f"  Saved {filepath} ({len(self.regions)} regions, {len(self.spatial_edges)} spatial edges)")
    
    @classmethod
    def load_json(cls, filepath: str) -> "PerceptionGraph":
        """Read the JSON file at filepath and return the reconstructed perception graph."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Create an empty graph.
        graph = cls()
        
        # Restore the source image path.
        graph.image_path = data.get("image_path", "")
        
        # Reconstruct region nodes.
        for region_id, region_data in data["regions"].items():
            bbox_data = region_data["bbox"]
            # Stored boxes use [x, y, width, height].
            bbox = BoundingBox(
                x=bbox_data[0],
                y=bbox_data[1],
                width=bbox_data[2],
                height=bbox_data[3]
            )
            region = RegionNode(
                id=region_data["id"],
                semantic=region_data["semantic"],
                bbox=bbox,
                mask=region_data["mask"],
                confidence=region_data["confidence"],
                properties=region_data["properties"]
            )
            graph.regions[region_id] = region
        
        # Restore spatial edges as tuples.
        graph.spatial_edges = [tuple(t) for t in data["spatial_edges"]]
        
        # Resume automatic numbering after the highest stored region ID.
        if graph.regions:
            max_id = max(int(rid.split("_")[1]) for rid in graph.regions.keys())
            graph._node_counter = max_id
        
        print(
            f"  [Loaded] {filepath} (regions={len(graph.regions)}, spatial edges={len(graph.spatial_edges)})"
        )
        
        return graph
