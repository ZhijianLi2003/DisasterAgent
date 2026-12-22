"""Generate a cited disaster report in one or more stages.

For each entry in the skill's output_stages configuration, load the prompt
section, assemble the selected evidence, and ask the VLM to generate text.
Keep each stage's text in generation_outputs and the final text in report.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain

from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.state import WorkflowState
from disasteragent.terminal import ReportProgress


# ==================== Default stage for older skills ====================
DEFAULT_OUTPUT_STAGE = {
    "name": "default",
    "prompt_section": "generation",
    "experience_fields": {"include_description": True, "include_advice": False},
    "output_key": "report",
}


def _grounding_has_content(grounding_evidence: dict) -> bool:
    """Check for visual grounding evidence, including image paths and color descriptions."""
    if not grounding_evidence:
        return False
    return bool(
        grounding_evidence.get("pre_image")
        or grounding_evidence.get("post_image")
        or str(grounding_evidence.get("color_description", "")).strip()
    )


def _build_evidence_references(changing_evidence: list, threshold: float) -> str:
    """Build a list of evidence references from verified claims."""
    if not changing_evidence:
        return "(No verified claims available)"

    lines = []
    for idx, claim in enumerate(changing_evidence, 1):
        text = claim.get("text", "")
        conf = claim.get("confidence", 0.0)
        lines.append(f"[{idx}] {text} (confidence: {conf:.2f})")
    return "\n".join(lines)


def _build_grounding_desc_text(grounding_evidence: dict) -> str:
    """Explain the geometry and colors in the grounding annotations.

    Omit the outer heading and file paths. The images follow this text directly.
    """
    if not grounding_evidence:
        return "(No fine-grained assessment available)"

    lines = [
        "Grounding annotated images: buildings = axis-aligned bounding boxes; "
        "roads = polygon masks from segmentation.",
    ]
    color_desc = (grounding_evidence.get("color_description") or "").strip()
    if color_desc:
        lines.append(color_desc)

    if not color_desc and not grounding_evidence.get("pre_image") and not grounding_evidence.get("post_image"):
        return "(No fine-grained assessment available)"
    return "\n".join(lines)


def _build_experience_text(
    experience_evidence: list,
    *,
    include_description: bool = True,
    include_advice: bool = True,
) -> str:
    """Format the historical case fields selected by the stage's experience_fields."""
    if not experience_evidence or (not include_description and not include_advice):
        return ""

    lines = ["=== EXPERIENCE EVIDENCE (Historical Cases) ==="]
    for idx, case in enumerate(experience_evidence, 1):
        desc = (case.get("description") or "").strip()
        advice = (case.get("advice") or "").strip()
        similarity = case.get("similarity", 0.0)
        case_parts: list[str] = []
        if include_description and desc:
            case_parts.append(f"Description: {desc}")
        if include_advice and advice:
            case_parts.append(f"Recovery guidance (from similar case): {advice}")
        if case_parts:
            lines.append(
                f"[Case {idx}] (similarity: {similarity:.2f})\n" + "\n".join(case_parts)
            )

    lines.append("=== END OF EXPERIENCE EVIDENCE ===")
    if len(lines) == 2:
        return ""
    return "\n".join(lines)


def _build_previous_output_text(previous_output: str) -> str:
    """Format the previous stage's disaster report as context."""
    if not previous_output or not previous_output.strip():
        return ""
    
    lines = [
        "=== DISASTER REPORT (Generated from Previous Stage) ===",
        previous_output.strip(),
        "=== END OF DISASTER REPORT ===",
    ]
    return "\n".join(lines)


def _generate_single_stage(
    state: WorkflowState,
    brain: "Brain",
    skill,
    stage: dict,
    changing_evidence: list,
    grounding_evidence: dict,
    experience_evidence: list,
    confidence_threshold: float,
    previous_outputs: dict[str, str] | None = None,
    warn=logging.warning,
) -> str:
    """Run a single generation stage and return its text.

    Args:
        state: Current workflow state.
        brain: Shared VLM client.
        skill: Active skill instance.
        stage: Stage settings, including the prompt, evidence options, and output key.
        changing_evidence: Verified semantic change claims.
        grounding_evidence: Annotated images and color descriptions.
        experience_evidence: Retrieved historical disaster cases.
        confidence_threshold: Minimum confidence for a claim to be included.
        previous_outputs: Text from earlier stages, indexed by output key.

    Returns:
        The generated text.
    """
    from disasteragent.agent.brain import Brain as B

    stage_name = stage.get("name", "unknown")
    prompt_section = stage.get("prompt_section", "generation")
    exp_fields = stage.get("experience_fields", {})
    exp_inc_desc = exp_fields.get("include_description", True)
    exp_inc_adv = exp_fields.get("include_advice", False)
    
    # Read the evidence options for this stage.
    evidence_options = stage.get("evidence_options", {})
    use_grounding = evidence_options.get("use_grounding", True)
    use_changing = evidence_options.get("use_changing", True)
    use_experience = evidence_options.get("use_experience", True)
    use_previous_output = evidence_options.get("use_previous_output", False)
    previous_output_key = evidence_options.get("previous_output_key", "")

    # Load the prompt for this stage.
    try:
        gen_prompt = skill.get_prompt(prompt_section)
    except KeyError:
        warn(f"{stage_name}: missing prompt '{prompt_section}'; using 'generation'.")
        gen_prompt = skill.get_prompt("generation")

    # Format the enabled evidence sources.
    evidence_ref_text = ""
    if use_changing:
        evidence_ref_text = _build_evidence_references(changing_evidence, confidence_threshold)
    
    grounding_desc_body = ""
    if use_grounding:
        grounding_desc_body = _build_grounding_desc_text(grounding_evidence)
    
    experience_text = ""
    if use_experience:
        experience_text = _build_experience_text(
            experience_evidence,
            include_description=exp_inc_desc,
            include_advice=exp_inc_adv,
        )
    
    # Read the previous output if use_previous_output is enabled.
    previous_output_text = ""
    if use_previous_output and previous_outputs and previous_output_key:
        prev_output = previous_outputs.get(previous_output_key, "")
        if prev_output:
            previous_output_text = _build_previous_output_text(prev_output)

    # Assemble the multimodal request.
    pre_image_path = state.get("pre_image_path")
    post_image_path = state.get("post_image_path")

    content_parts = []

    if pre_image_path:
        content_parts.append(B.text("Pre-disaster image:"))
        content_parts.append(B.encode_image(pre_image_path))
        content_parts.append(B.text("Post-disaster image:"))
        content_parts.append(B.encode_image(post_image_path))
    else:
        content_parts.append(B.text("Post-disaster image:"))
        content_parts.append(B.encode_image(post_image_path))

    # Include the previous stage's disaster report if available.
    if previous_output_text.strip():
        content_parts.append(B.text("\n" + previous_output_text))

    # Add verified semantic change evidence if enabled.
    if use_changing and evidence_ref_text:
        verified_text = "\n".join([
            "=== VERIFIED EVIDENCE (Semantic-Changing References) ===",
            evidence_ref_text,
            "=== END OF EVIDENCE ===",
        ])
        content_parts.append(B.text(verified_text))

    # Add visual grounding evidence if enabled.
    if use_grounding:
        g_pre = grounding_evidence.get("pre_image")
        g_post = grounding_evidence.get("post_image")
        if g_pre or g_post:
            content_parts.append(B.text(
                "\n=== VISUAL GROUNDING EVIDENCE ===\n" + grounding_desc_body
            ))
            if g_pre:
                content_parts.append(B.text("Pre-disaster (annotated):"))
                content_parts.append(B.encode_image(g_pre))
            if g_post:
                content_parts.append(B.text("Post-disaster (annotated):"))
                content_parts.append(B.encode_image(g_post))
            content_parts.append(B.text("=== END OF VISUAL GROUNDING EVIDENCE ==="))

    # Append experience evidence if enabled.
    if use_experience and experience_text.strip():
        content_parts.append(B.text("\n" + experience_text))

    # Separate system_prompt from output_format.
    main_prompt_parts = re.split(r'^##\s+', gen_prompt, maxsplit=1, flags=re.MULTILINE)
    system_prompt = main_prompt_parts[0].strip()

    if len(main_prompt_parts) > 1:
        output_format_section = "## " + main_prompt_parts[1].strip()
        content_parts.append(B.text("\n" + output_format_section))

    # Ask Brain to generate the text.
    result = brain.chat_with_content(
        content_parts=content_parts,
        system_prompt=system_prompt,
    )

    return result


def generation_node(state: WorkflowState, brain: "Brain") -> dict:
    """Run the generation stages in the order specified by output_stages.

    Each stage can select its own prompt and fields from historical cases.
    """
    # 0. Load the skill configuration.
    skill = get_skill(state["skill_name"])
    generation_config = skill.get_stage_config("generation")
    evidence_config = skill.get_stage_config("evidence")
    semantic_change_config = evidence_config.get("semantic_change", {})
    confidence_threshold = semantic_change_config.get("confidence_threshold", 0.7)

    # Read output_stages or fall back to a single stage.
    output_stages = generation_config.get("output_stages", [])
    if not output_stages:
        # Keep the single-stage behavior for older skills without output_stages.
        exp_prompt_cfg = evidence_config.get("experience_in_prompt", {})
        output_stages = [{
            "name": "default",
            "prompt_section": "generation",
            "experience_fields": {
                "include_description": exp_prompt_cfg.get("include_description", True),
                "include_advice": exp_prompt_cfg.get("include_advice", False),
            },
            "output_key": "report",
        }]

    # 1. Gather the three types of evidence.
    changing_evidence = state.get("changing_evidence", [])
    grounding_evidence = state.get("grounding_evidence") or {}
    if not isinstance(grounding_evidence, dict):
        grounding_evidence = {}
    experience_evidence = state.get("experience_evidence", [])

    # 2. Check the required inputs.
    progress = ReportProgress(output_stages)
    post_image_path = state.get("post_image_path")
    if not post_image_path:
        progress.abort("Missing post-event image; report generation skipped.")
        return {
            "current_stage": "generation",
            "report": "",
            "generation_outputs": {},
            "errors": state.get("errors", []) + ["[generation] post_image_path is missing"],
        }

    # 3. Run the generation stages in order.
    generation_outputs: dict[str, str] = {}

    with progress:
        for idx, stage in enumerate(output_stages, 1):
            stage_name = stage.get("name", f"stage_{idx}")
            output_key = stage.get("output_key", stage_name)
            try:
                result = _generate_single_stage(
                    state=state,
                    brain=brain,
                    skill=skill,
                    stage=stage,
                    changing_evidence=changing_evidence,
                    grounding_evidence=grounding_evidence,
                    experience_evidence=experience_evidence,
                    confidence_threshold=confidence_threshold,
                    previous_outputs=generation_outputs,
                    warn=progress.notices.append,
                )
            except Exception as e:
                generation_outputs[output_key] = f"[ERROR] {e}"
                progress.advance(f"{stage_name}: {e}")
            else:
                generation_outputs[output_key] = result
                progress.advance(None if result.strip() else f"{stage_name}: empty response")

        return _save_report(
            state, generation_outputs, changing_evidence, confidence_threshold,
            warn=progress.notices.append,
        )


def _save_report(
    state: WorkflowState,
    generation_outputs: dict[str, str],
    changing_evidence: list,
    confidence_threshold: float,
    *,
    warn=logging.warning,
) -> dict:
    # 4. Build the reference list.
    references = [
        {"index": idx + 1, "text": c.get("text", ""), "confidence": c.get("confidence", 0.0)}
        for idx, c in enumerate(changing_evidence)
    ]

    # 5. Populate the report field for backward compatibility.
    # Use the stage output directly for a single stage.
    # Combine the outputs under separate headings for multiple stages.
    cited_claims = {}
    if len(generation_outputs) == 1:
        report = list(generation_outputs.values())[0]
    else:
        report_parts = []
        for key, content in generation_outputs.items():
            report_parts.append(f"=== {key.upper()} ===\n{content}")
        report = "\n\n".join(report_parts)

    # Both standalone captions and full reports cite the verified evidence.
    supports_references = "caption" in generation_outputs or "advice" in generation_outputs
    if supports_references and references:
        # Keep the original evidence numbers for both [1][2] and [1, 2].
        cited = {
            int(number)
            for group in re.findall(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]", report)
            for number in group.split(",")
        }
        # Keep the prompt's numbering: claim IDs may differ after confidence sorting.
        cited_claims = {
            index: claim for index, claim in enumerate(changing_evidence, 1)
            if index in cited
        }
        if cited_claims:
            lines = [
                f"[{number}] {' '.join(claim.get('text', '').split())}"
                for number, claim in cited_claims.items()
            ]
            report = report.rstrip("\r\n") + "\n\nReference:\n" + "\n".join(lines)

    # 6. Save the outputs.
    output_dir = Path(state.get("output_dir", "output/unknown"))
    output_dir.mkdir(parents=True, exist_ok=True)

    changing_dir = output_dir / "changing_evidence"
    changing_dir.mkdir(parents=True, exist_ok=True)

    # Save the final report.
    report_path = str(output_dir / "final_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Write separate files for stages that support standalone output.
    for key, content in generation_outputs.items():
        # Both report sections are already included in final_report.txt.
        if key in ("description", "advice"):
            continue
        stage_path = output_dir / f"{key}.txt"
        with open(stage_path, "w", encoding="utf-8") as f:
            f.write(content)

    # Save the evidence references.
    evidence_ref_text = _build_evidence_references(changing_evidence, confidence_threshold)
    evidence_path = str(changing_dir / "evidence_references.txt")
    with open(evidence_path, "w", encoding="utf-8") as f:
        f.write(evidence_ref_text)

    visual_reference = {}
    if supports_references and state.get("stpg") is not None:
        try:
            from .visual_reference import save_visual_references

            visual_reference = save_visual_references(state, cited_claims, output_dir, warn)
        except (ImportError, OSError) as exc:
            warn(f"Visual reference export unavailable: {exc}")

    return {
        "current_stage": "generation",
        "report": report,
        "generation_outputs": generation_outputs,
        "references": references,
        "visual_reference": visual_reference,
    }
