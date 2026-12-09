"""Local-model help with search terms: propose terms per concept block, and label mined phrases.

The model only returns JSON. Its proposals are candidates like any other: they go through the
same live validation and acceptance policy, and keep "llm" as their origin in the log.
"""

from __future__ import annotations

from typing import Any

from ..llm.backend import LLMBackend
from ..models import Protocol

RELS = ["synonym", "narrower", "acronym", "related", "broader", "unrelated"]

PROPOSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"terms": {"type": "array", "items": {
        "type": "object",
        "properties": {"block": {"type": "integer"}, "term": {"type": "string"},
                       "relation": {"type": "string", "enum": RELS[:-1]}, "why": {"type": "string"}},
        "required": ["block", "term", "relation"]}}},
    "required": ["terms"],
}

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "relation": {"type": "string", "enum": RELS}},
        "required": ["id", "relation"]}}},
    "required": ["labels"],
}

SYSTEM = (
    "You are an information specialist who builds search strategies for systematic reviews in machine learning "
    "and AI. A search strategy has concept blocks: terms inside a block are joined with OR, blocks with AND. "
    "Your job is recall without losing precision: give every way authors name a concept (synonyms, older and newer "
    "names, community jargon, spelling variants, acronyms, named attack or method families), and label each term's "
    "relation to the block: synonym (same concept), narrower (a specific kind of it), acronym, related (adjacent "
    "concept), broader (more general). Never invent terms nobody uses. Return JSON only."
)


def _blocks_text(blocks: list[list[str]]) -> str:
    return "\n".join(f"Block {i}: " + " OR ".join(b) for i, b in enumerate(blocks))


def propose(backend: LLMBackend, proto: Protocol, per_block: int = 12) -> list[dict[str, Any]]:
    user = (f"Review title: {proto.title}\nResearch questions:\n- " + "\n- ".join(proto.research_questions)
            + (f"\nDomain: {proto.domain}" if proto.domain else "")
            + f"\nCurrent concept blocks:\n{_blocks_text(proto.search_terms)}\n"
            f"Propose up to {per_block} additional terms per block that relevant papers use for that block's concept. "
            "Do not repeat existing terms or mere plural forms.")
    raw = backend.complete_json(SYSTEM, user, PROPOSE_SCHEMA)
    out = []
    for t in (raw.get("terms") or []) if isinstance(raw, dict) else []:
        if not isinstance(t, dict):
            continue
        b, term, rel = t.get("block"), str(t.get("term") or "").strip(), t.get("relation")
        if isinstance(b, int) and 0 <= b < len(proto.search_terms) and term and rel in RELS[:-1] and len(term) <= 80:
            out.append({"block": b, "term": term, "relation": rel, "why": str(t.get("why") or "")[:200]})
    return out


def judge(backend: LLMBackend, proto: Protocol, candidates: list[dict[str, Any]]) -> dict[int, str]:
    """Label mined phrases (by list index) with their relation to their block."""
    if not candidates:
        return {}
    lines = "\n".join(f"{i}. block {c['block']}: {c['term']}" for i, c in enumerate(candidates))
    user = (f"Review title: {proto.title}\nCurrent concept blocks:\n{_blocks_text(proto.search_terms)}\n"
            "These phrases were mined from abstracts of relevant papers that the current query misses. For each id, "
            "label its relation to the block it is listed under ('unrelated' if it does not name that concept):\n"
            f"{lines}")
    raw = backend.complete_json(SYSTEM, user, JUDGE_SCHEMA)
    out: dict[int, str] = {}
    for lab in (raw.get("labels") or []) if isinstance(raw, dict) else []:
        if isinstance(lab, dict) and isinstance(lab.get("id"), int) and lab.get("relation") in RELS:
            out[lab["id"]] = lab["relation"]
    return out
