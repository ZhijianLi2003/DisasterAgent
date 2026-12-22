"""Coordinate experience, visual grounding, and semantic change evidence.

The evidence section of each skill's config.yaml controls which sources
to use. For example, these settings enable all three sources:

    evidence:
      enable_experience: true
      enable_grounding: true
      enable_changing: true
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain

from disasteragent.agent.state import WorkflowState
from disasteragent.agent.evidence.experience import experience_evidence_node
from disasteragent.agent.evidence.grounding import grounding_evidence_node
from disasteragent.agent.evidence.semantic_change import confidence_threshold, semantic_change_evidence_node
from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.terminal import EvidenceProgress


def _get_evidence_config(state: WorkflowState) -> dict:
    """Read the evidence flags for the current skill.

    Returns:
        A dictionary of flags with all sources enabled by default.
    """
    default_config = {
        "enable_experience": True,
        "enable_grounding": True,
        "enable_changing": True,
    }
    
    skill_name = state.get("skill_name")
    if not skill_name:
        return default_config
    
    try:
        skill = get_skill(skill_name)
        evidence_config = skill.get_stage_config("evidence")
        return {**default_config, **evidence_config}
    except (KeyError, Exception) as e:
        print(f"[EvidenceRetrieval] Could not load the skill configuration ({e}). Using defaults.")
        return default_config


def evidence_retrieval_node(state: WorkflowState, brain: "Brain") -> dict:
    """Run the enabled evidence sources and merge their results.

    Historical case retrieval runs independently. Visual grounding uses
    the verified claims from semantic change analysis. The skill's config.yaml
    controls each source through its own flag.
    """
    evidence_cfg = _get_evidence_config(state)

    merged_result = {
        "current_stage": "evidence_retrieval",
        "experience_evidence": [],
        "grounding_evidence": {},
        "changing_evidence": [],
        "evidence_chain": None,
    }

    with EvidenceProgress(evidence_cfg, confidence_threshold(evidence_cfg)) as progress:
        if evidence_cfg["enable_experience"]:
            progress.start("experience", "Retrieving similar cases")
            merged_result.update(experience_evidence_node(state, brain, warn=progress.warn))
            cases = len(merged_result["experience_evidence"])
            progress.finish(f"{cases} retrieved case{'s' if cases != 1 else ''}")

        if evidence_cfg["enable_changing"]:
            progress.start("changing", "Generating claims")
            merged_result.update(semantic_change_evidence_node(
                {**state, **merged_result}, brain,
                on_verification=progress.verification, warn=progress.warn,
            ))
            count = len(merged_result["changing_evidence"])
            progress.finish(f"{count} high-confidence claim{'s' if count != 1 else ''}",
                            skipped=merged_result["evidence_chain"] is None)

        if evidence_cfg["enable_grounding"]:
            progress.start("grounding", "Annotating image pair")
            merged_result.update(grounding_evidence_node(
                {**state, **merged_result}, brain, warn=progress.warn,
            ))
            images = sum(key.endswith("_image") for key in merged_result["grounding_evidence"])
            progress.finish(f"{images} annotated image{'s' if images != 1 else ''}" if images
                            else "No regions to annotate", skipped=not images)

    return merged_result
