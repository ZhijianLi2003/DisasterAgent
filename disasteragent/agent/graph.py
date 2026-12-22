"""Build the top-level LangGraph workflow for DisasterAgent.

Both pipelines start with skill routing and perception. The default full
pipeline retrieves evidence and generates a report. The vqa_short pipeline
answers the question directly after perception. Each node receives the
shared Brain instance through functools.partial.
"""

from __future__ import annotations
from functools import partial

from langgraph.graph import StateGraph, START, END

from disasteragent.agent.brain import Brain
from disasteragent.agent.state import WorkflowState
from disasteragent.agent.skill_router.router import skill_router_node
from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.perception.plan_execute import perception_node
from disasteragent.agent.evidence.retrieval_graph import evidence_retrieval_node
from disasteragent.agent.generation.report import generation_node
from disasteragent.agent.generation.vqa_answer import vqa_answer_node


def _route_after_perception(state: WorkflowState) -> str:
    """Choose the next node after perception using the skill's pipeline setting.

    Route vqa_short to vqa_answer and all other pipelines to evidence_retrieval.
    """
    skill_name = state.get("skill_name", "")
    if not skill_name:
        return "evidence_retrieval"

    try:
        skill = get_skill(skill_name)
        pipeline = skill.get_config().get("pipeline", "full")
    except KeyError:
        pipeline = "full"

    return "vqa_answer" if pipeline == "vqa_short" else "evidence_retrieval"


def build_workflow(brain: Brain):
    """Build and compile the DisasterAgent workflow.

    After skill_router and perception, the graph follows one of two paths:
        vqa_short: vqa_answer -> END
        full: evidence_retrieval -> generation -> END

    Args:
        brain: Shared VLM client passed to each node.

    Returns:
        A compiled LangGraph runnable.
    """
    graph = StateGraph(WorkflowState)

    # Register nodes with the shared Brain instance bound via partial.
    graph.add_node("skill_router",       partial(skill_router_node, brain=brain))
    graph.add_node("perception",         partial(perception_node, brain=brain))
    graph.add_node("evidence_retrieval", partial(evidence_retrieval_node, brain=brain))
    graph.add_node("generation",         partial(generation_node, brain=brain))
    graph.add_node("vqa_answer",         partial(vqa_answer_node, brain=brain))

    # Define the workflow edges.
    graph.add_edge(START, "skill_router")
    graph.add_edge("skill_router", "perception")

    # Select the pipeline after perception.
    graph.add_conditional_edges(
        "perception",
        _route_after_perception,
        {
            "vqa_answer": "vqa_answer",
            "evidence_retrieval": "evidence_retrieval",
        },
    )

    # Complete the full pipeline.
    graph.add_edge("evidence_retrieval", "generation")
    graph.add_edge("generation", END)

    # End the short VQA pipeline after the answer.
    graph.add_edge("vqa_answer", END)

    return graph.compile()
