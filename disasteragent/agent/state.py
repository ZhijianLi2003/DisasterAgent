"""Define the workflow state shared by LangGraph nodes.

The STPG stores the perception results, including the disaster type assigned
by DisasterTypeRecognitionTool. Separate fields hold experience, visual
grounding, and semantic change evidence.
"""

from __future__ import annotations
from typing import Any, Optional
from typing_extensions import TypedDict


class WorkflowState(TypedDict, total=False):
    """State shared by all nodes in the DisasterAgent workflow."""

    # ==================== Inputs ====================
    task_id: str
    task_description: str
    pre_image_path: str
    post_image_path: str

    # ==================== Skill routing ====================
    skill_name: str

    # ==================== Perception ====================
    stpg: Any                           # STPG instance
    perception_brief: str               # Output of stpg.get_evidence_brief()
    statistics_summary: str             # English summary from statistics tools for VQA

    # ==================== Evidence retrieval ====================
    experience_evidence: list
    grounding_evidence: dict  # Image paths (pre_image, post_image) and color_description
    # Semantic change evidence from claim generation and verification
    evidence_chain: Any                 # EvidenceChain instance
    changing_evidence: list             # Verified high-confidence claims

    # ==================== Generation ====================
    report: str                         # Single-stage or combined output for backward compatibility
    references: list
    generation_outputs: dict            # Stage outputs indexed by output_key
    visual_reference: dict              # Paths to images highlighting the STPG regions cited in the report

    # ==================== Metadata ====================
    errors: list
    current_stage: str
    output_dir: str
