"""Synthesis claims built from evidence entries; traceability checks for export."""

from __future__ import annotations

from typing import Any

from .db import Store
from .registry import add_dependency

TRACEABLE = ("auto_verified", "human_confirmed")


def add_claim(store: Store, text: str, evidence_ids: list[int], section: str | None = None) -> int:
    if not evidence_ids:
        raise ValueError("a synthesis claim must cite at least one evidence entry")
    for eid in evidence_ids:
        if store.get("evidence", eid) is None:
            raise ValueError(f"evidence {eid} does not exist")
    cid = store.insert("claim", text=text, evidence_ids=evidence_ids, section=section)
    add_dependency(store, evidence_ids, "claim", cid)
    store.audit("claim.add", "claim", cid, evidence_ids=evidence_ids)
    return cid


def approve_claim(store: Store, claim_id: int, reviewer: str) -> None:
    c = store.get("claim", claim_id)
    if c is None:
        raise ValueError(f"no claim {claim_id}")
    problems = claim_problems(store, c)
    if problems:
        raise ValueError("cannot approve: " + "; ".join(problems))
    store.update("claim", claim_id, approved=1, needs_review=0)
    store.audit("claim.approve", "claim", claim_id, actor=reviewer)


def claim_problems(store: Store, c: dict[str, Any], require_human: bool = False) -> list[str]:
    out = []
    for eid in c["evidence_ids"]:
        e = store.get("evidence", eid)
        if e is None:
            out.append(f"E{eid} missing")
            continue
        if not e.get("document_id") or not e.get("page"):
            out.append(f"E{eid} has no openable locator")
        ok = ("human_confirmed",) if require_human else TRACEABLE
        if e["status"] not in ok:
            out.append(f"E{eid} is {e['status']}")
    if c.get("needs_review"):
        out.append("depends on evidence that changed since approval")
    return out


def traceability(store: Store, require_human: bool = False) -> dict[str, Any]:
    """Share of approved claims whose every cited entry has a source + locator (+ verified status)."""
    claims = store.query("SELECT * FROM claim WHERE approved=1")
    bad = {c["id"]: claim_problems(store, c, require_human) for c in claims}
    bad = {k: v for k, v in bad.items() if v}
    n = len(claims)
    return {"approved_claims": n, "traceable": n - len(bad), "share": (n - len(bad)) / n if n else None, "problems": bad}
