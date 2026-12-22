"""Generate a short VQA answer from perception statistics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.state import WorkflowState
from disasteragent.terminal import VQAProgress

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain


def vqa_answer_node(state: WorkflowState, brain: "Brain") -> dict:
    """Answer the question and save both the statistics and the answer."""
    with VQAProgress() as progress:
        def fail(message: str) -> dict:
            progress.error = message
            return {
                "current_stage": "vqa_answer",
                "report": f"Error: {message}",
                "generation_outputs": {},
                "errors": state.get("errors", []) + [f"[vqa_answer] {message}"],
            }

        statistics_summary = state.get("statistics_summary") or ""
        if not statistics_summary.strip():
            return fail("No statistics data available from perception stage.")
        progress.advance()

        skill = get_skill(state.get("skill_name", ""))
        try:
            vqa_prompt = skill.get_prompt("vqa")
        except KeyError:
            logging.getLogger(__name__).debug("Using the default VQA prompt.")
            vqa_prompt = (
                "You are a concise disaster assessment assistant. "
                "Based on the statistical evidence provided, answer the user's question briefly and accurately. "
                "Use quantitative data when available. Keep your answer under 50 words."
            )

        task_description = state.get("task_description", "")
        user_prompt = (
            f"## User Question\n{task_description}\n\n"
            f"## Statistical Evidence\n{statistics_summary}"
        )
        answer = brain.chat(user_prompt=user_prompt, system_prompt=vqa_prompt)
        if not answer or not answer.strip() or answer.startswith("[ERROR]"):
            return fail("The model did not return a valid answer.")
        progress.advance()

        output_dir = Path(state.get("output_dir", "output/unknown"))
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "statistics_summary.txt").write_text(statistics_summary, encoding="utf-8")
        (output_dir / "final_report.txt").write_text(answer, encoding="utf-8")
        progress.answer = answer

    return {
        "report": answer,
        "current_stage": "vqa_answer",
        "generation_outputs": {"final_report": answer},
    }
