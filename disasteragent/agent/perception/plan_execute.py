"""Plan and execute perception tools to build the STPG.

Load the skill's perception prompt and settings, then combine them with
the input image paths. Brain generates a JSON tool plan and executes it
in order. Extract the STPG and any statistics from the results, save the
plan and execution log to perception_plan.json, generate the perception
brief, and save the graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain

from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.state import WorkflowState
from disasteragent.terminal import PerceptionProgress

from disasteragent.tool.toolkit.perception_tool import (
    CreateSTPGTool,
    SpatialPerceptionTool,
    TemporalChangePerceptionTool,
    BuildingAssessTool,
    RoadDamageAnalysisTool,
    DisasterTypeRecognitionTool,
)
from disasteragent.tool.toolkit.clac_tool import (
    BuildingDisasterCountTool,
    RoadDamagePixelRatioTool,
    DisasterTypeSummaryTool,
)
from disasteragent.STPG.STPG import STPG


def perception_node(state: WorkflowState, brain: "Brain") -> dict:
    """Plan and run perception tools to produce the STPG and perception brief."""
    # 1. Load the skill configuration.
    skill = get_skill(state["skill_name"])
    perception_prompt = skill.get_prompt("perception")
    perception_config = skill.get_stage_config("perception")

    # 2. Assemble the context.
    context = (
        f"## Current task\n"
        f"{state.get('task_description', '')}\n\n"
        f"## Workflow state values\n"
        f"- pre_image_path: {state.get('pre_image_path', 'None')}\n"
        f"- post_image_path: {state.get('post_image_path', '')}\n\n"
        f"## Skill config (perception stage)\n"
        f"- perception.concepts: {perception_config.get('concepts', [])}\n"
        f"- perception.evolution_min_iou: {perception_config.get('evolution_min_iou', 0.3)}\n"
        f"- perception.evolution_top_k: {perception_config.get('evolution_top_k', 1)}\n\n"
        f"## Perception instructions\n"
        f"{perception_prompt}"
    )

    # 3. Create the tool instances.
    tools = [
        CreateSTPGTool(),
        SpatialPerceptionTool(),
        TemporalChangePerceptionTool(),
        BuildingAssessTool(),
        RoadDamageAnalysisTool(),
        DisasterTypeRecognitionTool(),
        BuildingDisasterCountTool(),
        RoadDamagePixelRatioTool(),
        DisasterTypeSummaryTool(),
    ]

    # 4. Ask Brain to plan and execute the tool calls.
    with PerceptionProgress(skill.get_config()) as progress:
        plan, step_results, execution_log = brain.plan_and_execute(
            tools=tools,
            user_prompt=context,
            system_prompt=(
                "You are a perception planner for remote sensing disaster analysis. "
                "Plan the tool calls based on the instructions and available values."
            ),
            on_progress=progress.update,
        )
        result = _collect_results(state, plan, step_results, execution_log)
        progress.finish(result["stpg"])
        return result


def _collect_results(state: WorkflowState, plan: list, step_results: dict, execution_log: list) -> dict:
    # 5. Extract the STPG and text summaries from the tool results.
    stpg = None
    statistics_summary = ""
    for step_num in sorted(step_results.keys(), reverse=True):
        result = step_results[step_num]
        if isinstance(result, STPG):
            stpg = result
        elif isinstance(result, str) and result.strip():
            # Statistics tools such as building_disaster_count and road_damage_pixel_ratio return text.
            if statistics_summary:
                statistics_summary = result + "\n\n" + statistics_summary
            else:
                statistics_summary = result

    # Collect execution errors.
    errors = [log for log in execution_log if log["status"] == "error"]

    # 6. Save the tool plan and execution log.
    output_dir = Path(state.get("output_dir", "output/unknown"))
    output_dir.mkdir(parents=True, exist_ok=True)

    perception_plan_log = {
        "plan": plan,
        "execution_log": execution_log,
    }
    plan_log_path = output_dir / "perception_plan.json"
    with open(plan_log_path, "w", encoding="utf-8") as f:
        json.dump(perception_plan_log, f, ensure_ascii=False, indent=2)

    # 7. Generate the perception brief and save the STPG.
    perception_brief = ""
    if stpg is not None:
        perception_brief = stpg.get_evidence_brief()

        stpg_dir = output_dir / "STPG"
        stpg_dir.mkdir(parents=True, exist_ok=True)
        stpg.save_json(
            pre_path=str(stpg_dir / "pre_perception_graph.json"),
            post_path=str(stpg_dir / "post_perception_graph.json"),
            evo_path=str(stpg_dir / "evolution_edges.json"),
        )

    return {
        "current_stage": "perception",
        "stpg": stpg,
        "perception_brief": perception_brief,
        "statistics_summary": statistics_summary,
        "errors": state.get("errors", []) + [
            f"[perception] step {e['step']} {e['tool']}: {e['error']}"
            for e in errors
        ],
    }
