"""Ingest a PDF for a report: parse once per content hash, store pages/sections/tables."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .db import Store
from .pdf.parser import ParsedDocument, parse_pdf, sha256_file
from .registry import mark_stale_for_report


def ingest_pdf(store: Store, report_id: int, path: str | Path, ocr: bool = False,
               library_dir: str | Path | None = None) -> dict[str, Any]:
    rep = store.get("report", report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    sha = sha256_file(path)
    existing = store.one("SELECT * FROM document WHERE report_id=? AND sha256=?", (report_id, sha))
    if existing:  # hash cache: identical bytes are never parsed twice
        return {"document_id": existing["id"], "cached": True, "parse_report": existing["parse_report"]}
    stored_path = Path(path)
    if library_dir:
        lib = Path(library_dir)
        lib.mkdir(parents=True, exist_ok=True)
        stored_path = lib / f"{sha[:16]}.pdf"
        if not stored_path.exists():
            shutil.copyfile(path, stored_path)
    parsed = parse_pdf(path, ocr=ocr)
    doc_id = store_parsed(store, report_id, parsed, str(stored_path))
    stale = mark_stale_for_report(store, report_id, sha)
    store.audit("document.ingest", "document", doc_id, report_id=report_id, sha256=sha, stale_marked=stale,
                hidden_spans=parsed.report["hidden_spans"], instruction_like=len(parsed.report["instruction_like"]))
    return {"document_id": doc_id, "cached": False, "parse_report": parsed.report, "stale_marked": stale}


def store_parsed(store: Store, report_id: int, parsed: ParsedDocument, path: str) -> int:
    doc_id = store.insert("document", report_id=report_id, sha256=parsed.sha256, path=path,
                          n_pages=parsed.n_pages, parse_report=parsed.report)
    page_section: dict[int, str] = {}
    for s in parsed.sections:
        for p in range(s.page_start, s.page_end + 1):
            page_section.setdefault(p, s.name)
    for i, text in enumerate(parsed.pages, start=1):
        store.conn.execute(
            "INSERT INTO page(document_id,page_no,text,section,needs_ocr,flags) VALUES (?,?,?,?,?,?)",
            (doc_id, i, text, page_section.get(i), int(i in parsed.report["needs_ocr_pages"]),
             json.dumps(parsed.page_flags[i - 1])),
        )
    for s in parsed.sections:
        store.conn.execute(
            "INSERT INTO section(document_id,name,heading,page_start,page_end,text) VALUES (?,?,?,?,?,?)",
            (doc_id, s.name, s.heading, s.page_start, s.page_end, s.text))
    store.conn.commit()
    for t in parsed.tables:
        store.insert("pdf_table", document_id=doc_id, page_no=t.page_no, idx=t.idx, caption=t.caption,
                     header=t.header, rows=t.rows, bbox=t.bbox)
    return doc_id


def latest_document(store: Store, report_id: int) -> dict[str, Any] | None:
    return store.one("SELECT * FROM document WHERE report_id=? ORDER BY id DESC LIMIT 1", (report_id,))
