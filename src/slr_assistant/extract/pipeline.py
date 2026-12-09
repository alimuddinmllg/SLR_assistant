"""Per-paper evidence pipeline: tables + text metrics + facts (+ optional local LLM) -> registry -> verify."""

from __future__ import annotations

from typing import Any

from ..db import Store
from ..ingest import latest_document
from ..llm.backend import LLMBackend
from ..llm.extract import llm_extract
from ..registry import add_evidence, verify_evidence
from .facts import extract_facts
from .metrics import conditions_from_context, extract_table_metrics, extract_text_metrics, split_sentences

TEXT_METRIC_SECTIONS = ("abstract", "results", "experiments", "discussion", "conclusion")


def extract_report(store: Store, report_id: int, backend: LLMBackend | None = None,
                   replace: bool = True) -> dict[str, Any]:
    rep = store.get("report", report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    doc = latest_document(store, report_id)
    if doc is None:
        raise ValueError(f"report {report_id} has no ingested PDF")
    study_id, doc_id = rep["study_id"], doc["id"]
    if replace:
        # Re-extraction replaces machine entries for this document. Entries a reviewer touched, or that a
        # claim, gap card or human appraisal cites, are kept so no exported locator ever dangles.
        protected = {r["evidence_id"] for r in store.query("SELECT evidence_id FROM dependency")}
        for a in store.query("SELECT evidence_ids FROM appraisal WHERE study_id=? AND reviewer != 'auto'", (study_id,)):
            protected.update(a["evidence_ids"] or [])
        for e in store.query("SELECT id FROM evidence WHERE document_id=? AND verified_by IS NULL "
                             "AND status != 'human_confirmed'", (doc_id,)):
            if e["id"] not in protected:
                store.execute("DELETE FROM evidence WHERE id=?", (e["id"],))
    common = dict(study_id=study_id, report_id=report_id, document_id=doc_id)

    def add(**kw: Any) -> int:
        """Insert unless an identical entry (same locator and value) survives from an earlier run."""
        same = store.one(
            "SELECT id FROM evidence WHERE document_id=? AND kind=? AND field=? AND IFNULL(value,'')=? AND "
            "IFNULL(page,-1)=? AND IFNULL(table_id,-1)=? AND IFNULL(row_idx,-1)=? AND IFNULL(col_idx,-1)=? "
            "AND IFNULL(snippet,'')=?",
            (doc_id, kw["kind"], kw["field"], "" if kw.get("value") is None else str(kw["value"]),
             kw.get("page") if kw.get("page") is not None else -1,
             kw.get("table_id") if kw.get("table_id") is not None else -1,
             kw.get("row_idx") if kw.get("row_idx") is not None else -1,
             kw.get("col_idx") if kw.get("col_idx") is not None else -1, kw.get("snippet") or ""))
        if same:
            return int(same["id"])
        return add_evidence(store, **common, **kw)
    stats = {"table_metrics": 0, "text_metrics": 0, "facts": 0, "llm_facts": 0, "verified": 0, "rejected": 0}

    pages = {r["page_no"]: r["text"] for r in store.query(
        "SELECT page_no, text FROM page WHERE document_id=? ORDER BY page_no", (doc_id,))}
    sections = store.query("SELECT * FROM section WHERE document_id=? ORDER BY id", (doc_id,))
    paper_ctx = conditions_from_context(" ".join(s["text"][:4000] for s in sections
                                                 if s["name"] in ("abstract", "method", "data", "experiments")))
    ids: list[int] = []

    # 1. tables
    for t in store.query("SELECT * FROM pdf_table WHERE document_id=? ORDER BY page_no, idx", (doc_id,)):
        for m in extract_table_metrics(t):
            cond = {k: v for k, v in paper_ctx.items() if k in ("task", "eval_unit")}
            cond.update(m["conditions"])
            ids.append(add(kind="metric", field=m["field"], value=m["value"], unit=m["unit"],
                                    page=t["page_no"], table_id=t["id"], row_idx=m["row_idx"], col_idx=m["col_idx"],
                                    row_header=m["row_header"], col_header=m["col_header"],
                                    snippet=(t.get("caption") or "")[:600] or None, conditions=cond,
                                    extractor="rules:table"))
            stats["table_metrics"] += 1

    # 2. metrics stated in text
    from ..registry import normalize_ws
    from .facts import _locate
    norm_pages = {p: normalize_ws(t) for p, t in pages.items()}
    for s in sections:
        if s["name"] not in TEXT_METRIC_SECTIONS:
            continue
        for sent in split_sentences(s["text"]):
            for m in extract_text_metrics(sent):
                page = _locate(sent, norm_pages, s["page_start"], s["page_end"])
                cond = {k: v for k, v in paper_ctx.items() if k in ("task", "eval_unit")}
                cond.update(m["conditions"])
                cond["section"] = s["name"]
                ids.append(add(kind="metric", field=m["field"], value=m["value"],
                                        unit=m["unit"], page=page, snippet=sent[:600], conditions=cond,
                                        extractor="rules:text"))
                stats["text_metrics"] += 1

    # 3. methodological facts
    for f in extract_facts(sections, pages):
        ids.append(add(kind="fact", field=f["field"], value=f["value"], page=f["page"],
                                snippet=f["snippet"], conditions=f["conditions"], extractor="rules:facts"))
        stats["facts"] += 1

    # 4. optional local model for what rules may miss (verified before storing)
    if backend is not None:
        relevant = {p: t for p, t in pages.items() if store.scalar(
            "SELECT section FROM page WHERE document_id=? AND page_no=?", (doc_id, p)) != "references"}
        items, llm_stats = llm_extract(backend, relevant, "Extract dataset, split level, evaluation unit, leakage "
                                       "controls, baselines, thresholds, uncertainty reporting and artefact links.")
        for it in items:
            ids.append(add(kind="fact", field=it["field"], value=it["value"], page=it["page"],
                                    snippet=it["snippet"], conditions=it["conditions"],
                                    extractor=f"llm:{getattr(backend, 'name', 'model')}"))
            stats["llm_facts"] += 1
        stats["llm"] = llm_stats  # type: ignore[assignment]
        store.insert("ai_use", stage="extraction", tool="slr-assistant", model=getattr(backend, "name", "model"),
                     purpose="methodological fact extraction (quotes verified against source page)",
                     human_oversight="unverified items dropped; reviewer confirms before export")

    # 5. verify every entry at its locator
    for eid in ids:
        status, _ = verify_evidence(store, eid)
        if status == "auto_verified":
            stats["verified"] += 1
        elif status == "rejected":
            stats["rejected"] += 1
    store.audit("extract.report", "report", report_id, **{k: v for k, v in stats.items() if k != "llm"})  # type: ignore[arg-type]
    return stats
