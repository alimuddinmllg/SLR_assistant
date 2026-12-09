"""Evidence Registry: add, verify, confirm, correct, and propagate staleness.

Verification is mechanical and conservative: an entry is auto-verified only when its
value (and quote) can be found again at the stored locator in the stored document version.
"""

from __future__ import annotations

import re
from typing import Any

from .db import Store
from .models import EvidenceStatus

_NUM = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def normalize_ws(s: str) -> str:
    s = s.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl").replace("−", "-").replace("–", "-")
    s = re.sub(r"-\s*\n\s*", "", s)  # hyphenation across lines
    return re.sub(r"\s+", " ", s).strip().lower()


def add_evidence(store: Store, *, study_id: int | None, report_id: int | None, document_id: int | None,
                 kind: str, field: str, value: Any, extractor: str, page: int | None = None,
                 snippet: str | None = None, unit: str | None = None, table_id: int | None = None,
                 row_idx: int | None = None, col_idx: int | None = None, row_header: str | None = None,
                 col_header: str | None = None, conditions: dict[str, Any] | None = None,
                 status: str = EvidenceStatus.UNVERIFIED.value) -> int:
    sha = None
    if document_id:
        sha = store.scalar("SELECT sha256 FROM document WHERE id=?", (document_id,))
    eid = store.insert(
        "evidence", study_id=study_id, report_id=report_id, document_id=document_id, sha256=sha, kind=kind,
        field=field, value=None if value is None else str(value), unit=unit, page=page, table_id=table_id,
        row_idx=row_idx, col_idx=col_idx, row_header=row_header, col_header=col_header, snippet=snippet,
        conditions=conditions or {}, status=status, extractor=extractor,
    )
    return eid


def verify_evidence(store: Store, evidence_id: int) -> tuple[str, str]:
    """Re-locate the value and snippet at the locator. Returns (status, note)."""
    e = store.get("evidence", evidence_id)
    if e is None:
        raise ValueError(f"no evidence {evidence_id}")
    if e["status"] in (EvidenceStatus.HUMAN_CONFIRMED.value, EvidenceStatus.REJECTED.value) or e.get("verified_by"):
        return e["status"], e.get("verify_note") or ""
    status, note = _check(store, e)
    store.update("evidence", evidence_id, status=status, verify_note=note)
    return status, note


def _check(store: Store, e: dict[str, Any]) -> tuple[str, str]:
    if not e.get("document_id") or not e.get("page"):
        return EvidenceStatus.UNVERIFIED.value, "no document locator"
    doc = store.get("document", e["document_id"])
    if doc is None:
        return EvidenceStatus.REJECTED.value, "document missing"
    if e.get("sha256") and doc["sha256"] != e["sha256"]:
        return EvidenceStatus.STALE.value, "document version changed"
    if e.get("table_id") is not None:
        t = store.get("pdf_table", e["table_id"])
        if t is None or t["page_no"] != e["page"]:
            return EvidenceStatus.REJECTED.value, "table locator not found on page"
        try:
            cell = t["rows"][e["row_idx"]][e["col_idx"]]
        except (IndexError, TypeError):
            return EvidenceStatus.REJECTED.value, "row/column outside table"
        if not _value_in(e["value"], cell):
            return EvidenceStatus.REJECTED.value, f"cell holds {cell!r}, not {e['value']!r}"
        rh = t["rows"][e["row_idx"]][0] if t["rows"][e["row_idx"]] else ""
        if e.get("row_header") and normalize_ws(e["row_header"]) != normalize_ws(rh):
            return EvidenceStatus.REJECTED.value, "row header mismatch"
        return EvidenceStatus.AUTO_VERIFIED.value, "value matches table cell at locator"
    page = store.one("SELECT text FROM page WHERE document_id=? AND page_no=?", (e["document_id"], e["page"]))
    if page is None:
        return EvidenceStatus.REJECTED.value, "page not in document"
    ptext = normalize_ws(page["text"])
    if e.get("snippet"):
        snip = normalize_ws(e["snippet"])
        if snip not in ptext and snip.replace(" ", "") not in ptext.replace(" ", ""):
            # a sentence may cross the page break: accept if it starts or ends on the cited page
            nxt = store.one("SELECT text FROM page WHERE document_id=? AND page_no=?", (e["document_id"], e["page"] + 1))
            prv = store.one("SELECT text FROM page WHERE document_id=? AND page_no=?", (e["document_id"], e["page"] - 1))
            joined_next = ptext + " " + normalize_ws(nxt["text"]) if nxt else ""
            joined_prev = (normalize_ws(prv["text"]) + " " + ptext) if prv else ""
            if not ((joined_next and snip in joined_next and snip[:40] in ptext)
                    or (joined_prev and snip in joined_prev and snip[-40:] in ptext)):
                return EvidenceStatus.REJECTED.value, "snippet not found on cited page"
        if e.get("value") and e["kind"] == "metric" and not _value_in(e["value"], e["snippet"]):
            return EvidenceStatus.REJECTED.value, "value not present in snippet"
        return EvidenceStatus.AUTO_VERIFIED.value, "snippet found on cited page"
    return EvidenceStatus.UNVERIFIED.value, "no snippet to check"


def _value_in(value: str | None, text: str | None) -> bool:
    if value is None or text is None:
        return False
    try:
        v = float(str(value).replace(",", ""))
    except ValueError:
        return normalize_ws(str(value)) in normalize_ws(text)
    for m in _NUM.findall(text.replace(",", "")):
        try:
            if abs(float(m) - v) < 1e-9:
                return True
        except ValueError:
            continue
    return False


def confirm(store: Store, evidence_id: int, reviewer: str) -> None:
    e = store.get("evidence", evidence_id)
    if e is None:
        raise ValueError(f"no evidence {evidence_id}")
    store.update("evidence", evidence_id, status=EvidenceStatus.HUMAN_CONFIRMED.value, verified_by=reviewer)
    store.audit("evidence.confirm", "evidence", evidence_id, actor=reviewer)


def reject(store: Store, evidence_id: int, reviewer: str, reason: str) -> None:
    store.update("evidence", evidence_id, status=EvidenceStatus.REJECTED.value, verified_by=reviewer, verify_note=reason)
    flagged = mark_dependents(store, evidence_id)
    store.audit("evidence.reject", "evidence", evidence_id, actor=reviewer, reason=reason, flagged=flagged)


def correct(store: Store, evidence_id: int, reviewer: str, value: str | None = None,
            conditions: dict[str, Any] | None = None, note: str | None = None) -> list[str]:
    """Reviewer correction. Every table, narrative claim and gap card that depends on the entry
    is flagged for update (design summary, analysis step 4)."""
    e = store.get("evidence", evidence_id)
    if e is None:
        raise ValueError(f"no evidence {evidence_id}")
    upd: dict[str, Any] = {"status": EvidenceStatus.HUMAN_CONFIRMED.value, "verified_by": reviewer,
                           "verify_note": note or "corrected by reviewer"}
    if value is not None:
        upd["value"] = value
    if conditions:
        merged = dict(e.get("conditions") or {})
        merged.update(conditions)
        upd["conditions"] = merged
    store.update("evidence", evidence_id, **upd)
    flagged = mark_dependents(store, evidence_id)
    store.audit("evidence.correct", "evidence", evidence_id, actor=reviewer, old=e.get("value"), new=value,
                conditions=conditions, flagged=flagged)
    return flagged


def add_dependency(store: Store, evidence_ids: list[int], artifact: str, artifact_id: Any) -> None:
    for eid in evidence_ids:
        store.execute("INSERT OR IGNORE INTO dependency(evidence_id, artifact, artifact_id) VALUES (?,?,?)",
                      (eid, artifact, str(artifact_id)))


def mark_dependents(store: Store, evidence_id: int) -> list[str]:
    flagged = []
    for d in store.query("SELECT * FROM dependency WHERE evidence_id=?", (evidence_id,)):
        if d["artifact"] == "claim":
            store.execute("UPDATE claim SET needs_review=1 WHERE id=?", (int(d["artifact_id"]),))
        elif d["artifact"] == "gap_card":
            store.execute("UPDATE gap_card SET needs_review=1 WHERE id=?", (int(d["artifact_id"]),))
        flagged.append(f"{d['artifact']}:{d['artifact_id']}")
    return flagged


def mark_stale_for_report(store: Store, report_id: int, new_sha: str) -> int:
    rows = store.query("SELECT id FROM evidence WHERE report_id=? AND sha256 IS NOT NULL AND sha256 != ? "
                       "AND status != 'rejected'", (report_id, new_sha))
    for r in rows:
        store.update("evidence", r["id"], status=EvidenceStatus.STALE.value, verify_note="newer PDF version ingested")
        mark_dependents(store, r["id"])
    return len(rows)
