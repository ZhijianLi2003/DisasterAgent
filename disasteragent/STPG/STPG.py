"""Manage a Spatiotemporal Perception Graph (STPG).

The STPG combines two perception graphs with the evolution edges
that describe changes between them.
"""

import logging
from typing import Optional, List, Tuple, Dict
from .PerceptionGraph import PerceptionGraph
from .EvolutionEdgeSet import EvolutionEdgeSet, EvolutionType

_logger = logging.getLogger(__name__)


class STPG:
    """Collect spatial and temporal evidence for a disaster scene.

    The pre_graph and post_graph attributes hold spatial evidence from
    the pre-event and post-event images. The evolution_edges collection
    describes changes between them. The disaster type and confidence
    apply to the scene as a whole.
    """
    
    def __init__(self, pre_image_path: str = "", post_image_path: str = ""):
        # Paths to the pre-event and post-event images
        self.pre_image_path: str = pre_image_path
        self.post_image_path: str = post_image_path
        # Pre-event perception graph
        self.pre_graph: PerceptionGraph = PerceptionGraph(pre_image_path)
        # Post-event perception graph
        self.post_graph: PerceptionGraph = PerceptionGraph(post_image_path)
        # Temporal evidence linking the two graphs
        self.evolution_edges: EvolutionEdgeSet = EvolutionEdgeSet()
        # Scene-level disaster classification
        self.disaster_type: Optional[str] = None
        self.disaster_confidence: Optional[float] = None
    
    # --------------------------------
    # Build evolution edges
    # --------------------------------
    def build_evolution_edges(
        self,
        min_iou: float = 0.3,
        top_k: int = 1,
        expand_thresh: float = 1.5,
        shrink_thresh: float = 0.667,
    ):
        """Build evolution edges between the two perception graphs.

        For each pre-event region, keep at most top_k matches with an IoU of
        at least min_iou. When labels match, classify a post-event to pre-event
        area ratio above expand_thresh as EXPANDED and a ratio below
        shrink_thresh as SHRUNK.
        """
        _logger.debug("[Building evolution edges]")
        self.evolution_edges.build_from_graphs(
            pre_graph=self.pre_graph,
            post_graph=self.post_graph,
            min_iou=min_iou,
            top_k=top_k,
            expand_thresh=expand_thresh,
            shrink_thresh=shrink_thresh,
        )

    # --------------------------------
    # Serialization and deserialization
    # --------------------------------
    def save_json(self, pre_path: str, post_path: str, evo_path: str):
        """Save both perception graphs and the evolution edges to JSON files.

        Write the pre-event graph to pre_path, the post-event graph to
        post_path, and the evolution edges to evo_path.
        """
        _logger.debug("[Saving pre-event perception graph]")
        self.pre_graph.save_json(pre_path)
        _logger.debug("[Saving post-event perception graph]")
        self.post_graph.save_json(post_path)
        _logger.debug("[Saving evolution edges]")
        self.evolution_edges.save_json(evo_path)
    
    @classmethod
    def load_json(cls, pre_path: str, post_path: str, evo_path: str) -> "STPG":
        """Load an STPG from three JSON files.

        Read the pre-event and post-event perception graphs from pre_path and
        post_path. Read the evolution edges from evo_path and return the
        reconstructed STPG.
        """
        evidence_graph = cls()
        print("[Loading pre-event perception graph]")
        evidence_graph.pre_graph = PerceptionGraph.load_json(pre_path)
        print("[Loading post-event perception graph]")
        evidence_graph.post_graph = PerceptionGraph.load_json(post_path)
        print("[Loading evolution edges]")
        evidence_graph.evolution_edges = EvolutionEdgeSet.load_json(evo_path)
        return evidence_graph
    
    # --------------------------------
    # Evidence summaries
    # --------------------------------
    def _build_perception_brief(self, graph, label: str) -> str:
        """Summarize one perception graph as text.

        Use label to identify the observation, such as "Pre-event" or
        "Post-event". Group the regions in graph by semantic label and include
        damage assessments when available.
        """
        regions = graph.regions
        lines = [f"[{label} Perception Graph] Total regions: {len(regions)}"]
        
        if not regions:
            lines.append("  (No region data)")
            return "\n".join(lines)
        
        # Group regions by semantic label.
        semantic_groups: Dict[str, list] = {}
        for rid, region in regions.items():
            sem = region.semantic
            if sem not in semantic_groups:
                semantic_groups[sem] = []
            semantic_groups[sem].append(region)
        
        # List each group without coordinates or bounding boxes.
        for sem, group in sorted(semantic_groups.items()):
            lines.append(f"  [{sem}] {len(group)} regions:")
            for region in group:
                # Identify the region and its semantic label.
                info_parts = [f"{region.id}: semantic={region.semantic}"]
                # Include the damage label when available.
                if region.properties:
                    damage_label = region.properties.get("damage_label")
                    if damage_label:
                        info_parts.append(f"damage_label={damage_label}")
                lines.append(f"    {', '.join(info_parts)}")
        
        return "\n".join(lines)

    def get_evidence_brief(self) -> str:
        """Return an evidence summary for the reasoning agent.

        Include the disaster type when available and group evolution edges by
        change type. Each entry identifies the relevant regions and includes
        their semantic labels and any applicable damage assessment.
        """
        sections = []
        
        # Disaster type
        if self.disaster_type:
            sections.append(f"[Disaster Type] {self.disaster_type}")
        
        # Evolution edges
        edges = self.evolution_edges.edges
        
        if not edges:
            sections.append("[Evolution Edges] Total: 0\n  (No evolution edge data)")
            return "\n\n".join(sections)
        
        # Display names for the change types
        type_labels = {
            EvolutionType.MAINTAINED: "MAINTAINED",
            EvolutionType.TRANSITIONED_TO: "TRANSITIONED_TO",
            EvolutionType.DISAPPEARED: "DISAPPEARED",
            EvolutionType.APPEARED: "APPEARED",
            EvolutionType.EXPANDED: "EXPANDED",
            EvolutionType.SHRUNK: "SHRUNK",
        }
        
        # Look up region labels
        def _get_semantic(graph, region_id: str) -> str:
            """Return the region's semantic label or "unknown" if the region is missing."""
            if region_id and region_id in graph.regions:
                return graph.regions[region_id].semantic
            return "unknown"
        
        # Group edges by change type.
        grouped: Dict[EvolutionType, list] = {}
        for etype in EvolutionType:
            grouped[etype] = []
        for edge in edges:
            grouped[edge.evolution_type].append(edge)
        
        # Format each group for the evidence summary.
        lines = [f"[Evolution Edges] Total: {len(edges)}"]
        
        for etype in EvolutionType:
            group = grouped[etype]
            if not group:
                continue
            
            label = type_labels[etype]
            lines.append(f"  [{label}] {len(group)} edges:")
            
            for edge in group:
                pre_sem = _get_semantic(self.pre_graph, edge.pre_id) if edge.pre_id else "null"
                post_sem = _get_semantic(self.post_graph, edge.post_id) if edge.post_id else "null"
                
                if etype == EvolutionType.MAINTAINED:
                    # Include the semantic labels and assessment for a maintained region.
                    if edge.assessment is None:
                        assessment_str = "N/A"
                    elif isinstance(edge.assessment, str):
                        assessment_str = edge.assessment
                    else:
                        assessment_str = f"{edge.assessment:.4f}"
                    lines.append(
                        f"    {edge.id}: {edge.pre_id}(pre,{pre_sem}) -> {edge.post_id}(post,{post_sem}), "
                        f"assessment={assessment_str}"
                    )
                
                elif etype == EvolutionType.TRANSITIONED_TO:
                    # Show the change in semantic label.
                    lines.append(
                        f"    {edge.id}: {edge.pre_id}(pre,{edge.from_label}) -> {edge.post_id}(post,{edge.to_label})"
                    )
                
                elif etype == EvolutionType.DISAPPEARED:
                    # A disappeared region has no post-event match.
                    lines.append(
                        f"    {edge.id}: {edge.pre_id}(pre,{pre_sem}) -> null"
                    )
                
                elif etype == EvolutionType.APPEARED:
                    # A newly appeared region has no pre-event match.
                    lines.append(
                        f"    {edge.id}: null -> {edge.post_id}(post,{post_sem})"
                    )
                
                elif etype == EvolutionType.EXPANDED:
                    # Show the area ratio for an expanded region.
                    lines.append(
                        f"    {edge.id}: {edge.pre_id}(pre,{pre_sem}) -> {edge.post_id}(post,{post_sem}), "
                        f"area_ratio={edge.area_ratio:.4f}"
                    )
                
                elif etype == EvolutionType.SHRUNK:
                    # Show the area ratio for a region that shrank.
                    lines.append(
                        f"    {edge.id}: {edge.pre_id}(pre,{pre_sem}) -> {edge.post_id}(post,{post_sem}), "
                        f"area_ratio={edge.area_ratio:.4f}"
                    )
        
        sections.append("\n".join(lines))
        
        return "\n\n".join(sections)

    # --------------------------------
    # Display
    # --------------------------------
    def show(self):
        """Print the image paths, disaster type, and graph statistics."""
        print("=" * 60)
        print("STPG Summary")
        print("=" * 60)
        print(f"[Pre-event image]   {self.pre_image_path or 'Not specified'}")
        print(f"[Post-event image]  {self.post_image_path or 'Not specified'}")
        if self.disaster_type:
            print(f"[Disaster type]     {self.disaster_type}")
        print(
            f"[Pre-event graph]   Regions={len(self.pre_graph.regions)}"
            f"  Spatial edges={len(self.pre_graph.spatial_edges)}"
        )
        print(
            f"[Post-event graph]  Regions={len(self.post_graph.regions)}"
            f"  Spatial edges={len(self.post_graph.spatial_edges)}"
        )
        evo_counts = self.evolution_edges.count_by_type()
        evo_parts = [f"{k}: {v}" for k, v in evo_counts.items()]
        print(f"[Evolution edges]   Total={len(self.evolution_edges.edges)} ({', '.join(evo_parts) if evo_parts else 'none'})")
        print("=" * 60)
