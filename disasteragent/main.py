"""DisasterAgent workflow entry point.

Set VLM_BASE_URL, VLM_MODEL and DASHSCOPE_API_KEY as described in the README.
Run the bundled example from the repository root with `python -m disasteragent.main`.
"""

from __future__ import annotations

import uuid
from typing import Optional

from disasteragent.config.settings import get_settings
from disasteragent.agent.brain import Brain
from disasteragent.agent.graph import build_workflow
from disasteragent.terminal import print_run_header, print_workflow_summary


def run_task(
    pre_image_path: str,
    post_image_path: str,
    task_description: str = "Generate a comprehensive disaster report",
    task_id: Optional[str] = None,
    brain: Optional[Brain] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Run the DisasterAgent workflow for one image pair.

    Args:
        pre_image_path: Path to the pre-event image.
        post_image_path: Path to the post-event image.
        task_description: Description of the task to perform.
        task_id: Task identifier. A unique ID is generated if omitted.
        brain: Optional Brain instance. Defaults to one built from the settings.
        output_dir: Directory for task outputs. Defaults to a task-specific
            subdirectory of the configured output directory.

    Returns:
        A dictionary containing the final workflow state.
    """
    settings = get_settings()

    if task_id is None:
        task_id = f"task_{uuid.uuid4().hex[:8]}"

    if output_dir is None:
        output_dir = str(settings.output_dir / task_id)

    if brain is None:
        brain = Brain(
            model=settings.model,
            api_key=settings.api_key,
            api_base=settings.api_base,
            temperature=settings.temperature,
            top_p=settings.top_p,
            enable_thinking=settings.enable_thinking,
        )

    workflow = build_workflow(brain)

    initial_state = {
        "task_id": task_id,
        "task_description": task_description,
        "pre_image_path": pre_image_path,
        "post_image_path": post_image_path,
        "errors": [],
        "current_stage": "",
        "output_dir": output_dir,
    }

    print_run_header(
        task_id=task_id,
        model=getattr(brain, "model", settings.model),
        tool_mode=settings.tool_mode,
        pre_image_path=pre_image_path,
        post_image_path=post_image_path,
    )

    final_state = workflow.invoke(initial_state)

    print_workflow_summary(final_state, settings.project_root)
    return final_state


if __name__ == "__main__":
    data_dir = get_settings().project_root / "data"
    result = run_task(
        pre_image_path=str(data_dir / "beriut_explosion_pre_7.png"),
        post_image_path=str(data_dir / "beriut_explosion_post_7.png"),
        task_description="Generate a comprehensive disaster report, including the description of the disaster and recovery suggestions.",
    )
