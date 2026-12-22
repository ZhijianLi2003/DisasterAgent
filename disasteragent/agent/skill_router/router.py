"""Select the skill that best matches the task and the pre-event and post-event images.

The VLM routes the task in the first workflow stage. DisasterTypeRecognitionTool
identifies the disaster type during perception.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain

from disasteragent.agent.skill_router.skills import SKILL_REGISTRY, list_skills, get_skill
from disasteragent.agent.state import WorkflowState
from disasteragent.terminal import print_skill_routing


def skill_router_node(state: WorkflowState, brain: "Brain") -> dict:
    """Ask the VLM to select a skill.

    Read task_description, pre_image_path, and post_image_path from the workflow
    state and return the selected skill_name.
    """
    task_description = state.get("task_description", "")
    pre_image_path = state.get("pre_image_path")
    post_image_path = state.get("post_image_path")

    skills = list_skills()
    skills_info = "\n".join(
        f"  - {s['name']}: {s['description']}"
        for s in skills
    )

    system_prompt = (
        "You are a skill selection assistant for remote sensing disaster analysis.\n"
        "Based on the user's task description and the provided images, "
        "select the most appropriate skill.\n\n"
        "Return ONLY a JSON object, no other text."
    )

    user_text = (
        f"Available skills:\n{skills_info}\n\n"
        f"Task description:\n{task_description}\n\n"
        "Return in the following JSON format:\n"
        "{\n"
        '  "skill_name": "selected skill name"\n'
        "}"
    )

    # Include available images in the multimodal request.
    if post_image_path:
        from agent.brain import Brain as B
        content_parts = []
        if pre_image_path:
            content_parts.append(B.text("Pre-disaster image:"))
            content_parts.append(B.encode_image(pre_image_path))
        content_parts.append(B.text("Post-disaster image:"))
        content_parts.append(B.encode_image(post_image_path))
        content_parts.append(B.text(user_text))

        result = brain.chat_with_content_json(
            content_parts=content_parts,
            system_prompt=system_prompt,
        )
    else:
        result = brain.chat_json(
            user_prompt=user_text,
            system_prompt=system_prompt,
        )

    skill_name = result.get("skill_name", "")

    fallback = skill_name not in SKILL_REGISTRY
    if fallback:
        available = list(SKILL_REGISTRY.keys())
        skill_name = available[0] if available else ""

    skill = SKILL_REGISTRY.get(skill_name)
    print_skill_routing(skill_name, skill.get_config() if skill else {}, fallback)

    return {
        "skill_name": skill_name,
        "current_stage": "routed",
    }
