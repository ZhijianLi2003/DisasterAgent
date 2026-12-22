"""Retrieve historical disaster cases as experience evidence.

The RAG service uses the disaster type and input images to search
precomputed multimodal embeddings and return the top K matching cases.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.brain import Brain

from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.state import WorkflowState


def experience_evidence_node(state: WorkflowState, brain: "Brain", *, warn=logging.warning) -> dict:
    """Retrieve similar historical cases through the RAG API."""
    # Read the disaster type that DisasterTypeRecognitionTool stored in the STPG.
    stpg = state.get("stpg")
    disaster_type = getattr(stpg, "disaster_type", None) if stpg else None
    if not disaster_type:
        disaster_type = "unknown"

    # Get the image paths.
    pre_image_path = state.get("pre_image_path")
    post_image_path = state.get("post_image_path")

    if not post_image_path:
        warn("Missing post-event image; case retrieval skipped.")
        return {"experience_evidence": []}

    # Load the RAG settings.
    skill = get_skill(state["skill_name"])
    evidence_config = skill.get_stage_config("evidence")
    rag_config = evidence_config.get("rag", {})

    api_url = rag_config.get("api_url", "http://localhost:8008")
    top_k = rag_config.get("top_k", 3)
    timeout = rag_config.get("timeout", 30)

    # Query the RAG API.
    experience_evidence = []

    try:
        from rag.rag_client import RAGClient

        client = RAGClient(base_url=api_url)

        # Check whether the service is available.
        if not client.is_available():
            warn("RAG service unavailable; case retrieval skipped.")
            return {"experience_evidence": []}

        # Retrieve similar cases.
        results = client.retrieve(
            pre_image_path=pre_image_path or "",
            post_image_path=post_image_path,
            disaster_type=disaster_type,
            top_k=top_k,
        )

        # Convert the results to the experience_evidence format.
        for result in results:
            experience_evidence.append({
                "id": result.get("id", ""),
                "similarity": result.get("similarity", 0.0),
                "description": result.get("caption_answer", ""),
                "advice": result.get("advice_answer", ""),
            })

    except ImportError:
        warn("RAG client unavailable; case retrieval skipped.")
    except Exception as e:
        warn(f"Case retrieval failed: {e}")

    # Save the results in the experience_evidence directory.
    if experience_evidence:
        output_dir = Path(state.get("output_dir", "output/unknown"))
        evidence_dir = output_dir / "experience_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        
        cases_path = evidence_dir / "retrieved_cases.json"
        with open(cases_path, "w", encoding="utf-8") as f:
            json.dump(experience_evidence, f, ensure_ascii=False, indent=2)

    return {
        "experience_evidence": experience_evidence,
    }
