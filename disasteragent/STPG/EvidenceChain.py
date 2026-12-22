"""Represent the reasoning agent's claims and their supporting evidence.

An evidence chain links claims to regions and evolution edges in the STPG.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field
import json
import logging


# ============================================================
# Evidence reference types
# ============================================================

class EvidenceRefType(Enum):
    """Identify the kind of STPG element that provides evidence for a claim."""
    EVOLUTION_EDGE = "evolution_edge"    # Temporal evidence from an evolution edge
    PRE_REGION = "pre_region"            # Spatial evidence from a pre-event region
    POST_REGION = "post_region"          # Spatial evidence from a post-event region


# ============================================================
# Claim nodes
# ============================================================

@dataclass
class ClaimNode:
    """A verifiable statement from the reasoning agent.

    Each claim has a unique ID and a short statement that a vision-language
    model can check. The confidence score stays unset until the verification
    agent evaluates the claim.
    """
    id: str                                     # Unique claim ID, such as "claim_1"
    text: str                                   # Statement to verify
    confidence: Optional[float] = None          # Confidence assigned by the verification agent

    def to_dict(self) -> Dict[str, Any]:
        """Return the claim as a dictionary."""
        return {
            "id": self.id,
            "text": self.text,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ClaimNode:
        """Reconstruct a claim from a dictionary."""
        return cls(
            id=d["id"],
            text=d["text"],
            confidence=d.get("confidence"),
        )

    def describe(self) -> str:
        """Format the claim and its verification status for display."""
        conf_str = f"{self.confidence:.4f}" if self.confidence is not None else "pending verification"
        return f"[{self.id}] {self.text} (confidence={conf_str})"


# ============================================================
# Evidence reference nodes
# ============================================================

@dataclass
class EvidenceRefNode:
    """A reference to an STPG region or evolution edge.

    The pair (ref_type, ref_id) identifies the original graph element without
    copying its data. The reference has its own ID, such as "ev_1". An
    optional note explains how the referenced element supports a claim.
    """
    id: str                                     # Unique reference ID, such as "ev_1"
    ref_type: EvidenceRefType                   # Kind of graph element
    ref_id: str                                 # ID of the referenced region or evolution edge
    note: Optional[str] = None                  # Optional explanation of how the evidence supports the claim

    def to_dict(self) -> Dict[str, Any]:
        """Return the reference as a dictionary, omitting the note if absent."""
        d = {
            "id": self.id,
            "ref_type": self.ref_type.value,
            "ref_id": self.ref_id,
        }
        if self.note is not None:
            d["note"] = self.note
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> EvidenceRefNode:
        """Reconstruct an evidence reference from a dictionary."""
        return cls(
            id=d["id"],
            ref_type=EvidenceRefType(d["ref_type"]),
            ref_id=d["ref_id"],
            note=d.get("note"),
        )

    def describe(self) -> str:
        """Format the reference and its optional note for display."""
        note_str = f" | {self.note}" if self.note else ""
        return f"[{self.id}] {self.ref_type.value} → {self.ref_id}{note_str}"


# ============================================================
# Evidence chain
# ============================================================

class EvidenceChain:
    """Store claims, evidence references, and the links between them.

    The claims and evidence_refs dictionaries map node IDs to their nodes.
    Each link is a (claim_id, "supported_by", evidence_ref_id) triple.
    """

    def __init__(self):
        self.claims: Dict[str, ClaimNode] = {}
        self.evidence_refs: Dict[str, EvidenceRefNode] = {}
        self.links: List[Tuple[str, str, str]] = []     # (claim_id, "supported_by", evidence_ref_id)
        self.verified: bool = False                      # Chain verification status
        # Counters for automatically assigned IDs
        self._claim_counter = 0
        self._evidence_counter = 0

    def clear(self):
        """Remove all nodes and links and reset verification status and ID counters."""
        self.claims.clear()
        self.evidence_refs.clear()
        self.links.clear()
        self.verified = False
        self._claim_counter = 0
        self._evidence_counter = 0

    # --------------------------------
    # Add nodes
    # --------------------------------
    def add_claim(self, text: str, claim_id: str = None) -> str:
        """Add a claim and return its ID.

        The text is a short, verifiable statement. Supply claim_id to use a
        specific ID or omit it to generate one automatically.
        """
        if claim_id is None:
            self._claim_counter += 1
            claim_id = f"claim_{self._claim_counter}"
        
        claim = ClaimNode(id=claim_id, text=text)
        self.claims[claim_id] = claim
        return claim_id

    def add_evidence_ref(
        self,
        ref_type: EvidenceRefType,
        ref_id: str,
        note: str = None,
        evidence_id: str = None,
    ) -> str:
        """Add a reference to a graph element and return the reference ID.

        Use ref_type to select the element type and ref_id to identify the
        region or evolution edge. The optional note explains its relevance.
        Omit evidence_id to generate a new reference ID automatically.
        """
        if evidence_id is None:
            self._evidence_counter += 1
            evidence_id = f"ev_{self._evidence_counter}"
        
        ref = EvidenceRefNode(
            id=evidence_id,
            ref_type=ref_type,
            ref_id=ref_id,
            note=note,
        )
        self.evidence_refs[evidence_id] = ref
        return evidence_id

    # --------------------------------
    # Link claims to supporting evidence
    # --------------------------------
    def link(self, claim_id: str, evidence_id: str):
        """Record that the evidence identified by evidence_id supports claim_id."""
        self.links.append((claim_id, "supported_by", evidence_id))

    # --------------------------------
    # Queries
    # --------------------------------
    def get_evidence_for_claim(self, claim_id: str) -> List[EvidenceRefNode]:
        """Return all evidence references that support the given claim."""
        ev_ids = [link[2] for link in self.links if link[0] == claim_id]
        return [self.evidence_refs[eid] for eid in ev_ids if eid in self.evidence_refs]

    def get_claims_by_evidence(self, evidence_id: str) -> List[ClaimNode]:
        """Return all claims supported by the given evidence reference."""
        claim_ids = [link[0] for link in self.links if link[2] == evidence_id]
        return [self.claims[cid] for cid in claim_ids if cid in self.claims]

    def get_unverified_claims(self) -> List[ClaimNode]:
        """Return claims whose confidence score is still unset."""
        return [c for c in self.claims.values() if c.confidence is None]

    def update_confidence(self, claim_id: str, confidence: float):
        """Record the verification agent's confidence score for an existing claim.

        The expected score ranges from 0.0 to 1.0.
        """
        if claim_id in self.claims:
            self.claims[claim_id].confidence = confidence

    # --------------------------------
    # Serialization and deserialization
    # --------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Return the chain and its verification statistics as a dictionary."""
        return {
            "verified": self.verified,
            "claims": [c.to_dict() for c in self.claims.values()],
            "evidence_refs": [e.to_dict() for e in self.evidence_refs.values()],
            "links": [list(link) for link in self.links],
            "metadata": {
                "total_claims": len(self.claims),
                "total_evidence_refs": len(self.evidence_refs),
                "total_links": len(self.links),
                "verified_claims": sum(1 for c in self.claims.values() if c.confidence is not None),
                "unverified_claims": sum(1 for c in self.claims.values() if c.confidence is None),
            }
        }

    def save_json(self, filepath: str):
        """Save the evidence chain to a JSON file."""
        data = self.to_dict()
        json_str = json.dumps(data, ensure_ascii=False, indent=2)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(json_str)
        logging.getLogger(__name__).debug("Saved evidence chain to %s", filepath)

    @classmethod
    def load_json(cls, filepath: str) -> EvidenceChain:
        """Load an evidence chain from a JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        chain = cls()
        
        # Restore the verification status.
        chain.verified = data.get("verified", False)
        
        # Restore claims by ID.
        for claim_data in data["claims"]:
            claim = ClaimNode.from_dict(claim_data)
            chain.claims[claim.id] = claim
        
        # Restore evidence references by ID.
        for ref_data in data["evidence_refs"]:
            ref = EvidenceRefNode.from_dict(ref_data)
            chain.evidence_refs[ref.id] = ref
        
        # Restore the links as triples.
        chain.links = [tuple(link) for link in data["links"]]
        
        # Resume automatic numbering after the highest stored IDs.
        if chain.claims:
            max_claim = max(
                (int(cid.split("_")[1]) for cid in chain.claims if cid.startswith("claim_")),
                default=0
            )
            chain._claim_counter = max_claim
        if chain.evidence_refs:
            max_ev = max(
                (int(eid.split("_")[1]) for eid in chain.evidence_refs if eid.startswith("ev_")),
                default=0
            )
            chain._evidence_counter = max_ev
        
        print(
            f"  [Loaded] {filepath} "
            f"(claims={len(chain.claims)}, references={len(chain.evidence_refs)}, links={len(chain.links)})"
        )
        return chain

    # --------------------------------
    # Display
    # --------------------------------
    def show(self):
        """Print the claims, supporting evidence, and verification statistics."""
        print("=" * 60)
        print("Evidence Chain")
        print("=" * 60)
        
        # Show each claim with its supporting evidence.
        for claim in self.claims.values():
            print(f"  {claim.describe()}")
            evidences = self.get_evidence_for_claim(claim.id)
            if evidences:
                for ev in evidences:
                    print(f"    └── {ev.describe()}")
            else:
                print("    └── (No supporting evidence)")
        
        # Summary statistics
        verified = sum(1 for c in self.claims.values() if c.confidence is not None)
        total = len(self.claims)
        print("-" * 60)
        print(f"  Claims={total}  Evidence references={len(self.evidence_refs)}  Links={len(self.links)}")
        print(f"  Verified claims: {verified}/{total}")
        print("=" * 60)
