"""Generate and verify semantic change evidence.

The VLM uses the STPG perception brief to propose claims and cite graph
nodes and evolution edges. The evidence chain records these claims and
their references. A second pass checks each claim against the original
images and assigns a confidence score. Claims that meet the configured
threshold become changing_evidence.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from disasteragent.agent.brain import Brain

from disasteragent.agent.skill_router.skills import get_skill
from disasteragent.agent.state import WorkflowState
from disasteragent.STPG.EvidenceChain import EvidenceChain, EvidenceRefType


_REF_TYPE_MAP = {
    "evolution_edge": EvidenceRefType.EVOLUTION_EDGE,
    "pre_region": EvidenceRefType.PRE_REGION,
    "post_region": EvidenceRefType.POST_REGION,
}


def confidence_threshold(config: dict) -> float:
    return config.get("semantic_change", {}).get("confidence_threshold", 0.7)


def _build_evidence_chain(llm_json: dict, *, warn=logging.warning) -> EvidenceChain:
    """Parse the model's JSON response into an EvidenceChain."""
    chain = EvidenceChain()

    for claim_data in llm_json.get("claims", []):
        claim_id = chain.add_claim(
            text=claim_data["text"],
            claim_id=claim_data.get("claim_id"),
        )
        for ref_data in claim_data.get("evidence_refs", []):
            ref_type_str = ref_data["ref_type"]
            ref_type = _REF_TYPE_MAP.get(ref_type_str)
            if ref_type is None:
                warn(f"Skipped unknown evidence reference: {ref_type_str}")
                continue
            ev_id = chain.add_evidence_ref(
                ref_type=ref_type,
                ref_id=ref_data["ref_id"],
            )
            chain.link(claim_id, ev_id)

    return chain


def _reasoning_step(
    state: WorkflowState,
    brain: "Brain",
    *,
    warn=logging.warning,
) -> EvidenceChain:
    """Use the perception brief to generate claims and build an EvidenceChain."""
    evidence_brief = state.get("perception_brief", "")
    if not evidence_brief:
        warn("No perception brief; claim generation skipped.")
        return EvidenceChain()

    skill = get_skill(state["skill_name"])
    system_prompt = skill.get_prompt_section("evidence retrieval", "semantic change reasoning")

    user_prompt = (
        f"## Evidence Brief\n\n"
        f"{evidence_brief}\n\n"
        f"Please analyze the above Evidence Brief and generate your claims as a JSON object."
    )

    claims_json = brain.chat_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )

    return _build_evidence_chain(claims_json, warn=warn)


def _verification_step(
    state: WorkflowState,
    brain: "Brain",
    chain: EvidenceChain,
    *,
    on_verification=None,
    warn=logging.warning,
) -> EvidenceChain:
    """Ask the VLM to verify each claim independently against the original images."""
    unverified = chain.get_unverified_claims()
    if not unverified:
        return chain

    skill = get_skill(state["skill_name"])
    system_prompt = skill.get_prompt_section("evidence retrieval", "semantic change verification")

    pre_image_path = state.get("pre_image_path")
    post_image_path = state.get("post_image_path")

    if not post_image_path:
        warn("Missing post-event image; verification skipped.")
        return chain

    from agent.brain import Brain as B

    if on_verification:
        on_verification(unverified)
    for idx, claim in enumerate(unverified, 1):
        try:
            content_parts = []
            if pre_image_path:
                content_parts.append(B.text("Image 1 — PRE-DISASTER:"))
                content_parts.append(B.encode_image(pre_image_path))
                content_parts.append(B.text("Image 2 — POST-DISASTER:"))
                content_parts.append(B.encode_image(post_image_path))
            else:
                content_parts.append(B.text("POST-DISASTER image:"))
                content_parts.append(B.encode_image(post_image_path))

            user_text = (
                "Please verify the following claim by ONLY comparing "
                "what you see in the images.\n\n"
                f"[CLAIM]\n{claim.text}\n\n"
                "Assess whether this claim is true and provide your "
                "confidence score as JSON."
            )
            content_parts.append(B.text(user_text))

            result = brain.chat_with_content_json(
                content_parts=content_parts,
                system_prompt=system_prompt,
            )

            confidence = float(result.get("confidence", 0.5))
            chain.update_confidence(claim.id, confidence)

        except Exception as e:
            warn(f"Claim {idx:02d} verification failed: {e}")
            chain.update_confidence(claim.id, 0.0)
        if on_verification:
            on_verification(unverified)

    chain.verified = True
    return chain


def semantic_change_evidence_node(
    state: WorkflowState, brain: "Brain", *, on_verification=None, warn=logging.warning,
) -> dict:
    """Build and verify the evidence chain, then select high-confidence claims.

    This node combines the reasoning and verification stages.
    """
    stpg = state.get("stpg")
    if stpg is None:
        warn("STPG unavailable; semantic change skipped.")
        return {
            "evidence_chain": None,
            "changing_evidence": [],
        }

    # Step 1: Build the evidence chain from the model's claims.
    chain = _reasoning_step(state, brain, warn=warn)

    # Step 2: Verify the claims.
    chain = _verification_step(state, brain, chain, on_verification=on_verification, warn=warn)

    # Step 2.5: Add the disaster type claim with confidence 1.00.
    disaster_type = stpg.disaster_type
    if disaster_type:
        disaster_claim_id = chain.add_claim(
            text=f"The type of disaster that occurred in this area is: {disaster_type}.",
            claim_id="claim_disaster_type",
        )
        chain.update_confidence(disaster_claim_id, 1.00)

    # Step 3: Save the results in the changing_evidence directory.
    output_dir = Path(state.get("output_dir", "output/unknown"))
    evidence_dir = output_dir / "changing_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the perception brief.
    perception_brief = state.get("perception_brief", "")
    if perception_brief:
        brief_path = evidence_dir / "perception_brief.txt"
        with open(brief_path, "w", encoding="utf-8") as f:
            f.write(perception_brief)
    
    # Save the evidence chain.
    chain_path = str(evidence_dir / "evidence_chain.json")
    chain.save_json(chain_path)

    # Step 4: Select claims that meet the confidence threshold.
    skill = get_skill(state["skill_name"])
    evidence_config = skill.get_stage_config("evidence")
    threshold = confidence_threshold(evidence_config)

    changing_evidence = [
        c.to_dict()
        for c in chain.claims.values()
        if c.confidence is not None and c.confidence >= threshold
    ]
    changing_evidence.sort(key=lambda x: x.get("confidence", 0), reverse=True)

    return {
        "evidence_chain": chain,
        "changing_evidence": changing_evidence,
    }
